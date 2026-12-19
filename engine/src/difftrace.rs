//! Differential trace (OPS15_TRACE=<dir>): one <seed>.jsonl per game with the events that diff/trace_bridge.mjs records for the
//! v042 reference, at the same points of the round loop. diff/compare_trace.py walks both files and stops at the first
//! difference. Recording only reads the match. Without the variable nothing here runs.
//!   OPS15_TRACE_BATTLES=0|1|2: live fights without digests / a digest per tick (default) / and every unit every 30 ticks
//!   OPS15_FORCE=<json>: command swaps the games under test do not reach by themselves (see `force`)
//!   OPS15_SCRIPT=<json>: the choices of a recorded reference game (see `script`)
//!   OPS15_TRACE_ONLY=card,end: only these events, to look for seeds
use crate::game::{CommandDraft, Game, Kind};
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};
use std::sync::OnceLock;

pub fn dir() -> Option<&'static str> {
    static D: OnceLock<Option<String>> = OnceLock::new();
    D.get_or_init(|| std::env::var("OPS15_TRACE").ok().filter(|s| !s.is_empty())).as_deref()
}
pub fn on() -> bool { dir().is_some() }
fn level() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| std::env::var("OPS15_TRACE_BATTLES").ok().and_then(|s| s.parse().ok()).unwrap_or(1))
}
thread_local! {
    static ROWS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static TIES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static SCORES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static FIELDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static STEP: Cell<usize> = const { Cell::new(0) };
    /// how many answers of `script` were used: 机变 cards, commands
    static USED: Cell<[usize; 2]> = const { Cell::new([0; 2]) };
}
/// OPS15_SCRIPT=<json {"<seed>": {"dec": [index], "card": [index], "gain": [row]}}>: a game the reference played with a random player
/// (js_trace.py --wild), so that the comparison leaves the trained network's habits. Only the three choices a policy makes come
/// from the file: the n-th decision, 机变 card and command (row: the target, or the last for waiting). The engine computes everything
/// else, the lists to choose from included, and those are compared like the rest.
fn script(seed: u32, kind: &str, n: usize) -> Option<usize> {
    static S: OnceLock<Value> = OnceLock::new();
    if !on() { return None; }
    let s = S.get_or_init(|| std::env::var("OPS15_SCRIPT").ok().filter(|s| !s.is_empty()).map(|p| serde_json::from_slice(&std::fs::read(p).expect("OPS15_SCRIPT")).expect("OPS15_SCRIPT")).unwrap_or(Value::Null));
    s.get(seed.to_string())?[kind][n].as_u64().map(|x| x as usize)
}
fn next_used(i: usize) -> usize { USED.with(|u| { let mut v = u.get(); v[i] += 1; u.set(v); v[i] - 1 }) }
/// the recorded answer to the command question with `rows` rows
pub fn script_command(seed: u32, rows: usize) -> Option<usize> {
    if !on() { return None; }
    script(seed, "gain", next_used(1)).filter(|&a| a < rows)
}
fn wants(ev: &str) -> bool {
    static W: OnceLock<Option<Vec<String>>> = OnceLock::new();
    W.get_or_init(|| std::env::var("OPS15_TRACE_ONLY").ok().filter(|s| !s.is_empty()).map(|s| s.split(',').map(|x| x.to_string()).collect())).as_ref().is_none_or(|w| w.iter().any(|x| x == ev))
}
/// OPS15_FOLLOW=<json { seed: [index of each decision] }>: the reference's choices. Two candidates whose scores are equal
/// bit for bit (two copies of one item, say) are no preference of the network: here the first is taken, the torch kernels
/// decide by rounding noise. Only such an exact tie takes the reference's index, so the comparison can go on behind it;
/// every one is listed in <dir>/<seed>.ties. Any other difference stays a difference.
pub fn follow(seed: u32, logits: &[f32], a: usize, cands: &[crate::econ::cands::Cand]) -> usize {
    static F: OnceLock<Option<std::collections::HashMap<String, Vec<usize>>>> = OnceLock::new();
    if !on() { return a; }
    let f = F.get_or_init(|| std::env::var("OPS15_FOLLOW").ok().filter(|s| !s.is_empty()).map(|p| serde_json::from_slice(&std::fs::read(p).expect("OPS15_FOLLOW")).expect("OPS15_FOLLOW")));
    let step = STEP.with(|s| s.get());
    if let Some(b) = script(seed, "dec", step) { return if b < logits.len() { b } else { a }; }
    let Some(&b) = f.as_ref().and_then(|m| m.get(&seed.to_string())).and_then(|v| v.get(step)) else { return a };
    if b == a || b >= logits.len() || logits[a].to_bits() != logits[b].to_bits() { return a; }
    TIES.with(|t| t.borrow_mut().push(json!({ "step": step, "own": a, "taken": b, "score": logits[a], "acts": [cands[a].act.json(), cands[b].act.json()],
        "same": cands[a].t == cands[b].t && cands[a].a == cands[b].a && cands[a].b == cands[b].b && cands[a].i == cands[b].i && cands[a].y == cands[b].y && cands[a].dyv() == cands[b].dyv() }).to_string()));
    b
}
/// OPS15_TRACE_SCORES=1: <dir>/<seed>.scores, one row per decision with a choice: [step, the network's scores, with the
/// preference added] (js_trace.py --scores writes the same of arena.py), to tell a rounding tie from a rule
pub fn scored() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| on() && std::env::var("OPS15_TRACE_SCORES").is_ok_and(|s| s == "1"))
}
pub fn scores(raw: &[f32], all: &[f32]) {
    if !scored() { return; }
    let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
    SCORES.with(|s| s.borrow_mut().push(json!([STEP.with(|s| s.get()), wide(raw), wide(all)]).to_string()));
}
pub fn push(v: Value) { if on() && wants(v["ev"].as_str().unwrap_or("")) { ROWS.with(|r| r.borrow_mut().push(v.to_string())); } }
/// a new game on this thread: the rows of an earlier one are gone
pub fn open(g: &Game) {
    if !on() { return; }
    ROWS.with(|r| r.borrow_mut().clear());
    TIES.with(|r| r.borrow_mut().clear());
    SCORES.with(|r| r.borrow_mut().clear());
    FIELDS.with(|r| r.borrow_mut().clear());
    STEP.with(|s| s.set(0));
    USED.with(|s| s.set([0; 2]));
    let d = g.d;
    let ids = |v: &[crate::data::BId]| v.iter().map(|b| d.bond(*b).id.clone()).collect::<Vec<_>>();
    push(json!({ "ev": "setup", "seed": g.seed, "stage": g.stage_id, "factions": g.setup.factions, "boss": g.boss_id, "hidden": g.setup.hidden_boss_id,
        "disabled": ids(&g.disabled_bonds), "staticOff": ids(&g.static_inactive_bonds), "banned": g.banned_chess.iter().map(|c| d.ch(*c).id.clone()).collect::<Vec<_>>(),
        "choice": g.bond_choice.as_ref().map(|(gr, p)| json!({ "groups": gr.iter().map(|x| ids(x)).collect::<Vec<_>>(), "picked": p })),
        "rng": [g.rng_setup.state(), g.rng_shop.state(), g.rng_waves.state(), g.rng_draft.state(), g.rng_bots.state(), g.rng_meta.state()] }));
}
/// the rows of this thread's game into <dir>/<seed>.jsonl (also after a panic: the rows up to it, and the message)
pub fn close(seed: u32, err: Option<&str>) {
    let Some(d) = dir() else { return };
    if let Some(e) = err { push(json!({ "ev": "error", "why": e })); }
    let text = ROWS.with(|r| std::mem::take(&mut *r.borrow_mut())).join("\n") + "\n";
    std::fs::create_dir_all(d).expect("OPS15_TRACE");
    std::fs::write(format!("{}/{}.jsonl", d, seed), text).expect("OPS15_TRACE");
    let ties = TIES.with(|r| std::mem::take(&mut *r.borrow_mut()));
    if !ties.is_empty() { std::fs::write(format!("{}/{}.ties", d, seed), ties.join("\n") + "\n").expect("OPS15_TRACE"); }
    let fields = FIELDS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    if !fields.is_empty() { std::fs::write(format!("{}/{}.field", d, seed), fields.join("\n") + "\n").expect("OPS15_TRACE"); }
    let scores = SCORES.with(|r| std::mem::take(&mut *r.borrow_mut()));
    if !scores.is_empty() { std::fs::write(format!("{}/{}.scores", d, seed), scores.join("\n") + "\n").expect("OPS15_TRACE"); }
}
/// an event with the whole match state
pub fn at(name: &str, g: &mut Game, more: Value) {
    if !on() || !wants(name) { return; }
    let mut o = Map::new();
    o.insert("ev".into(), json!(name)); o.insert("r".into(), json!(g.round));
    if let Value::Object(m) = more { o.extend(m); }
    o.insert("st".into(), g.state_json());
    push(Value::Object(o));
}
/// OPS15_FORCE=<json {"<seed>": [[round, "open"|"close", what], ...]}>, the file trace_bridge.mjs reads too: things the test
/// puts into the match at the same point of both engines. "open": when the shopping starts; "close": after the last command
/// call. what: "draw", a 投机骰子's real openSkillChangeDraft; a command effect id, a draft of that one card without the
/// roll; "chess:<id>" / "item:<id>", the piece as a reward; "use:<id>", 御守之力 on the first target whose id starts so, if
/// the command can be used and there is one. Only in a traced game
pub fn force(g: &mut Game, when: &str) {
    static F: OnceLock<Value> = OnceLock::new();
    if !on() { return; }
    let f = F.get_or_init(|| std::env::var("OPS15_FORCE").ok().filter(|s| !s.is_empty()).map(|p| serde_json::from_slice(&std::fs::read(p).expect("OPS15_FORCE")).expect("OPS15_FORCE")).unwrap_or(Value::Null));
    for x in f.get(g.seed.to_string()).and_then(|v| v.as_array()).into_iter().flatten() {
        if x[0].as_i64() != Some(g.round) || x[1] != when { continue; }
        let what = x[2].as_str().expect("OPS15_FORCE");
        if let Some(id) = what.strip_prefix("use:") {
            let to = if crate::gain::usable(g) { gain_targets(g).into_iter().find(|t| t[1].as_str().unwrap().starts_with(id)).map(|t| t[0].as_u64().unwrap() as u32) } else { None };
            if let Some(uid) = to { crate::gain::use_on(g, uid); }
            push(json!({ "ev": "force", "r": g.round, "at": when, "what": what, "got": to, "rng": g.rng_meta.state(), "uid": g.uid_seq }));
            continue;
        }
        let grant = match what.split_once(':') {
            Some(("chess", id)) => Some(g.acquire_chess(g.d.cid(id).expect("OPS15_FORCE: no such operator"), "reward", true, false)),
            Some(("item", id)) => Some(g.acquire_item(g.d.iid(id).expect("OPS15_FORCE: no such item"), "reward", false, false, true, false)),
            _ => None,
        };
        if let Some(uid) = grant {
            push(json!({ "ev": "force", "r": g.round, "at": when, "what": what, "got": uid, "rng": g.rng_meta.state(), "uid": g.uid_seq }));
            continue;
        }
        if what == "draw" { g.open_skill_change_draft("skill_change_1"); } else {
            let row = *g.d.commands.row_ix.get(what).expect("OPS15_FORCE: no such command row");
            let id = format!("command.{}", g.next_uid());
            g.command_drafts.push(CommandDraft { id, choice_id: "skill_change_1".into(), cards: vec![row] });
        }
        let cards = g.command_drafts.last().map(|c| c.cards.iter().map(|&i| g.d.commands.rows[i].effect_id.as_str()).collect::<Vec<_>>());
        push(json!({ "ev": "force", "r": g.round, "at": when, "what": what, "cards": cards, "rng": g.rng_meta.state(), "uid": g.uid_seq }));
    }
}
/// OPS15_TRACE_FIELD=1: <dir>/<seed>.field, the enemy model each rule layout planned on (trace_bridge.mjs `field`)
pub fn field(g: &Game) {
    static F: OnceLock<bool> = OnceLock::new();
    if !*F.get_or_init(|| on() && std::env::var("OPS15_TRACE_FIELD").is_ok_and(|s| s == "1")) { return; }
    let f = g.field_model();
    let key = |k: &crate::game::Key| format!("{},{}", k.0, k.1);
    let row = json!({ "r": g.round, "routes": f.routes.iter().map(|t| json!([t.n, t.fly, t.tiles.iter().map(key).collect::<Vec<_>>(), t.tile_time, t.hp, t.dwell])).collect::<Vec<_>>(),
        "armor": f.armor, "ground": f.ground.iter().map(|(k, v)| json!([key(k), v])).collect::<Vec<_>>(), "air": f.airflow.iter().map(|(k, d, _)| json!([key(k), d.as_str()])).collect::<Vec<_>>() });
    FIELDS.with(|r| r.borrow_mut().push(row.to_string()));
}
pub fn dec(g: &mut Game, phase: &str, cands: &[crate::econ::cands::Cand], a: usize) {
    if !on() { return; }
    let step = STEP.with(|s| { let v = s.get(); s.set(v + 1); v });
    let acts: Vec<Value> = cands.iter().map(|c| serde_json::from_str(&c.act.json()).unwrap()).collect();
    at("dec", g, json!({ "step": step, "phase": phase, "acts": acts, "a": a }));
}
/// the 机变 cards and the pick among them; returns the pick (the recorded one with `script`)
pub fn card(g: &Game, cards: &[Value], available: &[usize], own: usize) -> usize {
    if !on() { return own; }
    let a = script(g.seed, "card", next_used(0)).filter(|a| available.contains(a)).unwrap_or(own);
    let id = |c: &Value| c.get("id").filter(|x| !x.is_null()).or_else(|| c.get("effectId")).cloned().unwrap_or(Value::Null);
    push(json!({ "ev": "card", "r": g.round, "cards": cards.iter().map(id).collect::<Vec<_>>(), "kinds": cards.iter().map(|c| c["kind"].clone()).collect::<Vec<_>>(),
        "available": available, "a": a, "rng": g.rng_bots.state() }));
    a
}
/// the command targets a call sees (bandCommands.js commandView order: board Map order, then hand)
pub fn gain_targets(g: &Game) -> Vec<Value> {
    g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).filter(|p| p.kind == Kind::Chess && g.has_event(p.id, "SERVER_GAIN"))
        .map(|p| json!([p.uid, g.d.ch(p.id).id])).collect()
}

/// one live fight
#[derive(Default)]
pub struct Fight { ticks: usize, hashes: Vec<u32>, team: Vec<f64>, full: Map<String, Value> }
impl Fight {
    pub fn new() -> Option<Fight> { if on() { Some(Fight::default()) } else { None } }
    pub fn tick(&mut self, b: &crate::sim::Battle, team: Option<f64>) {
        self.ticks += 1;
        if level() > 0 { self.hashes.push(b.digest()); if let Some(t) = team { self.team.push(t); } }
        if level() > 1 && self.ticks % 30 == 0 { self.full.insert(self.ticks.to_string(), units(b)); }
    }
    pub fn close(self, b: &crate::sim::Battle, round: i64, spec: &Value, pp: &Value, pool: Option<(f64, f64)>) {
        push(json!({ "ev": "fight", "r": round, "kind": spec["kind"], "seed": spec["seed"], "spec": spec, "ticks": self.ticks, "hashes": self.hashes, "full": self.full, "team": self.team,
            "reason": b.reason, "errors": [], "end": units(b), "pool": pool.map(|p| json!([p.0, p.1])), "pp": pp }));
    }
}
/// every unit [id, kind, def, alive, deployed, x, y, hp, skill sp, [[buff key, stacks, seconds left]]]
pub fn units(b: &crate::sim::Battle) -> Value {
    Value::Array(b.units.iter().map(|u| {
        let sp = u.skill.as_ref().map(|s| Value::from(s.sp)).unwrap_or(Value::Null);
        let kind = match u.kind { crate::sim::Kind::Op => "op", crate::sim::Kind::Token => "token", crate::sim::Kind::Enemy => "enemy", crate::sim::Kind::Device => "device" };
        let buffs: Vec<Value> = u.buffs.iter().map(|x| { let x = x.borrow(); json!([x.key, x.stacks, if x.time_left.is_finite() { Value::from(x.time_left) } else { Value::Null }]) }).collect();
        json!([u.id, kind, u.def_id, if u.alive { 1 } else { 0 }, if u.deployed { 1 } else { 0 }, u.x, u.y, u.hp, sp, buffs])
    }).collect())
}
