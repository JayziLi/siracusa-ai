//! The OPS15 environment: one process that keeps the rules, the battle data and its worker threads loaded and plays games of the
//! 铃兰 (band_gain) + 叙拉古 seat for a trainer. `ops15_env serve` speaks the protocol below; rust_env.py is its client, and
//! docs/ops15/RUST_ENV.md the guide.
//!
//! What a game takes from its caller is a `Play`: the two policies' weights, the preference coefficients and, for a training game,
//! the sampling temperature. What it gives back is the record that the v042 chain (scripts/ops14/bridge.mjs) returns for the game
//! and, for a training game, what scripts/ops15/arena.py Player.game keeps of every decision (`Traj`).
use crate::data::BId;
use crate::econ::{attn::{self, AttnNet}, cands::{Act, Cand}, tokens::{Toks, TF, TI}};
use crate::env::{run_game, Cfg, Shared};
use crate::gain::{main_bond, Asked, Asker, Head, LAYERS};
use crate::game::{Game, Kind};
use crate::nprng::Pcg64;
use crate::ops15::Prior;
use half::{f16, slice::HalfFloatSliceExt};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, Read, Write};
use std::sync::{Arc, Condvar, Mutex};

fn num(k: &str, def: f64) -> f64 { std::env::var(k).ok().filter(|s| !s.is_empty()).map(|s| s.parse::<f64>().unwrap_or_else(|_| panic!("{}={} is no number", k, s))).unwrap_or(def) }
fn flag(k: &str) -> bool { std::env::var(k).map(|v| v == "1").unwrap_or(false) }

/// the seat's configuration from the process environment (prepare.py env()): real battles to the end of the match, the bring
/// decided by the policy, the placement generator
pub fn cfg(greedy: bool) -> Cfg {
    for (k, want) in [("ECON_MODE", "mode_single_20"), ("ECON_SCORE", "score7.mjs"), ("ECON_REAL", "1"), ("ECON_DIY", "1")] {
        let v = std::env::var(k).unwrap_or_default();
        if v != want && !(v.is_empty() && matches!(k, "ECON_MODE" | "ECON_SCORE")) { panic!("{}={:?}: the OPS15 environment needs {}", k, v, want); }
    }
    let band = std::env::var("ECON_BAND").unwrap_or_default();
    if !crate::env::ours(&band) { panic!("ECON_BAND={:?}: the OPS15 environment needs band_gain or band_damaztic", band); }
    let gen = crate::teach::GenCfg::from_env();
    assert!(gen.is_some(), "the OPS15 environment needs a placement generator (ECON_GEN_RS or ECON_GEN)");
    Cfg { greedy, phi: num("ECON_PHI", 0.5), no_hunt: std::env::var("ECON_NOHUNT").map(|v| v != "0").unwrap_or(true), hard_ban: num("ECON_HARDBAN", 0.0), salt: num("ECON_SALT", 0.0),
        trace: false, teach: None, teach_battles: false, real: true, real_scale: num("ECON_REAL_SCALE", 10.0),
        real_tb: ["linear", "inverse"].contains(&std::env::var("ECON_REAL_TB_MODE").unwrap_or_default().trim().to_lowercase().as_str()), pick: None, gen,
        l14: flag("ECON_LINEUP14"), diy: true, band, play: None, front: crate::front::Front::from_env(), bring: crate::diy::bring() }
}

/// one version of the trained weights
pub struct Agent { pub net: AttnNet, pub head: Head }
impl Agent {
    /// `spec` as attn/export.py writes it, its `tensors` naming the floats in order; 御守之力's layers among them as
    /// suzuran.<layer>.weight / .bias, the rest of `head` (the pieces) as it is
    pub fn new(name: &str, spec: &Value, f: &[f32], head: &Head) -> Result<Agent, String> {
        let ts = attn::tensors_of(name, spec, f)?;
        let net = AttnNet::from_parts(name, spec, f, &ts)?;
        if net.dyn_w != crate::econ::cands::dyn_w() { return Err(format!("{}: the net reads {} dyn features, the candidates carry {}", name, net.dyn_w, crate::econ::cands::dyn_w())); }
        let part = |l: &str, p: &str| ts.get(&format!("suzuran.{}.{}", l, p)).map(|(s, r)| (s.clone(), &f[r.clone()])).ok_or_else(|| format!("{}: no tensor suzuran.{}.{}", name, l, p));
        let mut layers = vec![];
        for l in LAYERS { let ((s, w), (_, b)) = (part(l, "weight")?, part(l, "bias")?); if s.len() != 2 { return Err(format!("{}: suzuran.{} is no matrix", name, l)); } layers.push((s[0], s[1], w, b)); }
        Ok(Agent { net, head: head.with(layers.try_into().ok().unwrap())? })
    }
}

/// what one game is played with
pub struct Play { pub agent: Arc<Agent>, pub prior: Arc<Prior>,
    /// None: the best action of both policies. Some(t): both sample as Player.game does in training, the economy's scores
    /// divided by t, and every decision is kept
    pub temp: Option<f64> }
impl std::fmt::Debug for Play { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "Play {{ temp: {:?} }}", self.temp) } }

/// the economy decisions of a training game with more than one candidate, as scripts/ops13/web.py data() and
/// Player.game make them: `n` tokens (ti, tf) and `k` candidates (ca = type, two pieces, item, hash, two token pointers; cd) each
#[derive(Default)]
pub struct Traj { n: Vec<u32>, k: Vec<u32>, rnd: Vec<i32>, a: Vec<i32>, lp: Vec<f32>, value: Vec<f32>, bias: Vec<f32>, ti: Vec<i16>, ca: Vec<i16>, tf: Vec<f16>, cd: Vec<f16> }
fn push16(to: &mut Vec<f16>, x: &[f32]) { let n = to.len(); to.resize(n + x.len(), f16::ZERO); to[n..].convert_from_f32_slice(x); }

/// one running game of the environment
pub struct Run { pub play: Arc<Play>, act: Option<Pcg64>, cmd: Option<Pcg64>, asked: Vec<Asked>, pub traj: Traj, pub log: Log }
impl Run {
    pub fn new(play: Arc<Play>, seed: u32) -> Run {
        let t = play.temp.is_some();
        Run { act: t.then(|| Pcg64::new(seed as u64 + 1000000007)), cmd: t.then(|| Pcg64::new(seed as u64 + 2000000011)), asked: vec![], traj: Traj::default(), log: Log::default(), play }
    }
    /// who answers for 御守之力
    pub fn asker(&mut self) -> Asker<'_> { Asker { head: &self.play.agent.head, rng: self.cmd.as_mut(), kept: self.play.temp.map(|_| &mut self.asked) } }
    /// Player.game's training step: the action and its log-probability at the temperature; None in a greedy game
    pub fn sample(&mut self, scores: &[f32]) -> Option<(usize, f32)> {
        let (t, rng) = (self.play.temp? as f32, self.act.as_mut()?);
        let m = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut lp: Vec<f32> = scores.iter().map(|s| (s - m) / t).collect();
        let z = (lp.iter().map(|x| (*x as f64).exp()).sum::<f64>() as f32).ln();
        let (mut a, mut top) = (0, f64::NEG_INFINITY);
        for (i, x) in lp.iter_mut().enumerate() {
            assert!(x.is_finite(), "a score that is no number");
            *x -= z;
            let v = *x as f64 + rng.gumbel();
            if v > top { (a, top) = (i, v); }
        }
        Some((a, lp[a]))
    }
    pub fn keep(&mut self, tok: &Toks, cands: &[Cand], raw: &[f32], scores: &[f32], a: usize, lp: f32, value: f32, round: i64) {
        self.log.decisions += 1;
        if self.play.temp.is_none() { return; }
        let t = &mut self.traj;
        t.n.push((tok.i.len() / TI) as u32); t.k.push(cands.len() as u32); t.rnd.push(round as i32);
        t.a.push(a as i32); t.lp.push(lp); t.value.push(value);
        t.bias.extend(scores.iter().zip(raw).map(|(s, r)| s - r));
        t.ti.extend_from_slice(&tok.i); push16(&mut t.tf, &tok.f);
        for (c, p) in cands.iter().zip(&tok.ptr) {
            t.ca.extend_from_slice(&[c.t as i16, c.a as i16, c.b as i16, c.i as i16, c.y as i16, p[0], p[1]]);
            push16(&mut t.cd, c.dyv());
        }
    }
}

impl Run {
    /// the record of the finished match (Log::finish), the kept decisions and the command's calls
    pub fn finish(self, g: &Game, seed: u32, team: Option<f64>, outcome: (bool, bool, bool)) -> (Value, Traj, Vec<Asked>) { (self.log.finish(g, seed, team, outcome), self.traj, self.asked) }
}

// ---------------------------------------------------------------------------------------------------------------
// the game's record

/// the units the v042 chain's observation has rows for (spgym.mjs MAX_UNITS)
const UNIT_ROWS: usize = 20;
fn jn(x: f64) -> Value { crate::teach::jn(x) }
/// Math.round(x * 10) / 10
fn tenth(x: f64) -> Value { jn((x * 10.0 + 0.5).floor() / 10.0) }
/// the v042 chain's record of a game: spgym.mjs infoOf and fightParts, upeval_ai.mjs's round log, gain_bridge.mjs's command log
/// (and with OPS15_REHEARSE roundLog[].rehearsal, crate::rehearse).
/// Left out are the gym's own reward terms and statistics (second, pack, packAlt, plan, phi, mergePart, forced, teach, eco) and
/// the reasons of refused actions (roundLog[].declined)
#[derive(Default)]
pub struct Log { pub decisions: usize, past: Vec<i64>, rounds: Vec<Value>, cur: Map<String, Value>, acts: i64, fails: i64, gains: Vec<Value>, losses: Vec<Value>, lv: Vec<Value>, leaks: Vec<Value>,
    round: i64, lp: f64, start_lp: f64, last_layers: f64, pub time: [Option<f64>; 2], pub pool: Option<(f64, f64)>, pub by: [Option<Vec<Value>>; 2], pub pick_ms: f64 }
impl Log {
    /// the last fight's line, as the next prep starts (None) or the match is over (its team LP, won, rounds passed)
    fn fight(&mut self, g: &Game, over: Option<(Option<f64>, bool, i64)>) {
        let now = match over { Some((team, _, _)) => team.unwrap_or(g.lp), None => g.lp }.max(0.0);
        let died = over.is_some_and(|(_, won, passed)| !won && passed < g.d.boss_round());
        let lost = (self.lp - if died { 0.0 } else { now }).max(0.0) / self.start_lp;
        self.lp = now;
        let usable: f64 = g.bonds.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(|b| b.active && !g.d.bond(i as BId).no_stack).map(|b| b.layers)).sum();
        self.gains.push(tenth(usable - self.last_layers));
        self.last_layers = usable;
        self.losses.push(tenth(lost * self.start_lp));
        self.lv.push(json!(g.shop.level));
        self.leaks.push(jn(g.stats.leaks));
    }
    /// the shopping is about to start
    pub fn prep(&mut self, g: &Game) {
        if self.round == 0 { self.lp = g.lp.max(0.0); self.start_lp = self.lp.max(1.0); } else { self.fight(g, None); }
        self.round = g.round;
        (self.acts, self.fails) = (0, 0);
        self.cur = Map::new();
        for (k, v) in [("r", json!(g.round)), ("boss", json!(g.wave.is_none())), ("lp", jn(g.lp)), ("funds", jn(g.funds)), ("lvl", json!(g.shop.level))] { self.cur.insert(k.into(), v); }
    }
    pub fn act(&mut self, ok: bool) { self.acts += 1; if !ok { self.fails += 1; } }
    /// one more field of the round's line, before `ready` closes it
    pub fn note(&mut self, k: &str, v: Value) { self.cur.insert(k.into(), v); }
    /// The v042 chain shows its caller the first 20 pieces of the seat and stops the process when an action points past them
    /// (ops14/bridge.mjs observation, "out-of-range pointer"). That is the width of its observation, no rule of the game, so
    /// the game goes on here; but the chain has no such game, and the record says so: `unitRows`, the rounds where it happened
    pub fn rows(&mut self, g: &Game, cands: &[Cand]) {
        let all = g.all_chess();
        if all.len() <= UNIT_ROWS || self.past.last() == Some(&g.round) { return; }
        let past = &all[UNIT_ROWS..];
        if cands.iter().any(|c| match c.act { Act::Sell(u) | Act::Field(u) | Act::Bench(u) | Act::Equip(_, u) => past.contains(&u), _ => false }) { self.past.push(g.round); }
    }
    /// the shopping is over: the command's answers so far and the funds left
    pub fn close(&mut self, g: &Game, gain: &[Value]) {
        let c = &mut self.cur;
        c.insert("acts".into(), json!(self.acts)); c.insert("fails".into(), json!(self.fails)); c.insert("band".into(), json!(g.band_id));
        let ev: Vec<Value> = gain.iter().filter(|e| e.get("phase").is_some()).map(|e| {
            let mut o = json!({ "phase": e["phase"], "effect": crate::gain::EFFECT, "used": e["used"], "choices": e["choices"] });
            if let Some(t) = e.get("target") { o["target"] = t.clone(); }
            o }).collect();
        let used = ev.iter().any(|e| e["used"] == true);
        c.insert("gain".into(), Value::Array(ev));
        if !used && g.command.as_ref().is_some_and(|c| c.swapped) {
            if let Some(r) = g.command_row() { c.insert("commandSwap".into(), json!({ "band": g.d.commands.bands[r.band].id, "effect": r.effect_id })); }
        }
        c.insert("endFunds".into(), jn(g.funds));
    }
    /// the board that fights: after the placement, before the round's prep-end effects
    pub fn ready(&mut self, g: &Game, full: bool, pick: Option<&Value>, ms: f64) {
        let d = g.d;
        let c = &mut self.cur;
        if full { c.insert("handFull".into(), json!(1)); }
        if let Some(p) = pick.and_then(|p| p.as_array()) {
            // the chain takes no game with a failed or replaced placement (web.mjs: rounds.some(r => r.pick?.[5]))
            assert!(p[1] != -1 && !crate::jsv::truthy(p.last()), "placement r{}: {}", g.round, Value::Array(p.clone()));
            c.insert("pick".into(), Value::Array(p[1..].to_vec()));
        }
        c.insert("pickMs".into(), json!(ms.round() as i64));
        c.insert("board".into(), g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|(k, p)|
            json!([d.ch(p.id).id, crate::game::key_str(*k), p.dir.unwrap_or(crate::game::Dir::Right).as_str(), p.items.iter().map(|i| d.it(i.id).id.as_str()).collect::<Vec<_>>()])).collect());
        c.insert("bonds".into(), Value::Object(d.bond_ids.iter().filter_map(|&b| g.bonds[b as usize].as_ref().filter(|s| s.active || s.layers != 0.0)
            .map(|s| (d.bond(b).id.clone(), json!([jn(s.count), s.tier, jn(s.layers), s.active as u8])))).collect()));
        c.insert("layers".into(), jn(g.bonds.iter().flatten().filter(|s| s.active).map(|s| s.layers).sum()));
        c.insert("cap".into(), json!(g.deploy_cap())); c.insert("fielded".into(), json!(g.deploy_count()));
        self.rounds.push(Value::Object(std::mem::take(c)));
    }
    /// the record of the finished match; `g` after the elimination of a seat that lost, `team` the leader rounds' LP,
    /// `outcome` (won, the Hidden Core reached, beaten)
    pub fn finish(mut self, g: &Game, seed: u32, team: Option<f64>, outcome: (bool, bool, bool)) -> Value {
        let d = g.d;
        let (won, hid, hcl) = outcome;
        let passed = if won { d.boss_round() + hcl as i64 } else { (g.round.min(d.boss_round()) - 1).max(0) };
        let team = team.map(|t| (t + 0.5).floor().max(0.0));
        self.fight(g, Some((team, won, passed)));
        assert_eq!(self.rounds.len(), self.gains.len(), "{}: rounds", seed);
        let order = |b: BId| d.bond_ids.iter().position(|x| *x == b).unwrap_or(99);
        let mut on: Vec<(BId, f64, i64, f64)> = g.bonds.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| s.active).map(|s| (i as BId, if d.no_layers(i as BId) { 0.0 } else { s.layers }, s.tier, s.count))).collect();
        on.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(order(a.0).cmp(&order(b.0))));
        let id = |b: &BId| d.bond(*b).id.as_str();
        let chess: Vec<_> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).collect();
        let mut sorted = chess.clone();
        sorted.sort_by_key(|x| (-(x.0 .0 as i64), x.0 .1));
        let groups = g.bond_choice.as_ref();
        let s = &g.stats;
        let round = |x: f64| jn((x + 0.5).floor());
        let mut z = json!({
            "cleared": won, "hiddenCore": if hid { json!(hcl) } else { Value::Null }, "rounds": passed, "hp": jn(team.unwrap_or(0.0)), "level": g.shop.level, "dpsRatio": 0,
            "elites": g.all_chess().into_iter().filter(|u| g.piece(*u).is_some_and(|p| d.ch(p.id).is_golden)).count(),
            "layers": on.iter().take(4).map(|x| jn(x.1)).collect::<Vec<_>>(), "gains": self.gains, "losses": self.losses, "band": g.band_id, "boss": g.boss_id, "seed": seed, "focus": main_bond(),
            "replay": 0, "fixed": 0, "template": null, "rhythmUps": 0, "stuck": false, "errors": [],
            "group": groups.and_then(|x| x.1), "groups": groups.map(|x| x.0.iter().map(|g| g.iter().map(id).collect::<Vec<_>>()).collect::<Vec<_>>()),
            "off": g.disabled_bonds.iter().filter(|b| !d.bond(**b).is_core).map(id).collect::<Vec<_>>(),
            "allLayers": g.layers.iter().filter(|x| x.1 > 0.0).map(|(b, v)| (d.bond(*b).id.clone(), jn(*v))).collect::<Map<_, _>>(),
            "lv": self.lv, "bonds": on.iter().map(|x| json!([id(&x.0), jn(x.1), x.2, jn(x.3)])).collect::<Vec<_>>(),
            "lineup": sorted.iter().map(|(_, p)| json!([d.ch(p.id).id, d.ch(p.id).is_golden as u8])).collect::<Vec<_>>(),
            "board": chess.iter().map(|(k, p)| json!([d.ch(p.id).id, crate::game::key_str(*k), p.dir.unwrap_or(crate::game::Dir::Right).as_str()])).collect::<Vec<_>>(),
            "stats": { "dmg": round(s.dmg_dealt), "boss": round(s.boss_damage), "kills": jn(s.kills), "leaks": jn(s.leaks), "gold": jn(s.gold), "refreshes": s.refreshes, "merges": s.merges },
            "bossTime": self.time[0], "hiddenTime": self.time[1], "hiddenBoss": g.setup.hidden_boss_id, "gateLayers": jn(g.hidden_layer_sum),
            "bossShare": self.pool.filter(|p| p.1 > 0.0).map(|p| jn(1.0 - p.0.max(0.0) / p.1)),
            "leaks12": self.leaks, "roundLog": self.rounds, "decisions": self.decisions,
        });
        // the leader's damage per piece, Final Assault and Hidden Core (teach.rs FinalOut.by); the v042 chain has no such field
        z["leaderBy"] = json!(self.by);
        if !self.past.is_empty() { z["unitRows"] = json!(self.past); }
        z
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the server
//
// stdin, one JSON line per request:
//   {"op":"net","id":…, <attn/export.py's spec with the suzuran tensors>,"bytes":4 × floats} and then the floats (little endian)
//   {"op":"drop","id":…}
//   {"op":"play","net":…,"prior":[…],"temp":null|t,"jobs":[[job id, seed], …]}
//   {"op":"quit"} (or the end of stdin)
// stdout, one JSON line per reply, then "bytes" bytes:
//   {"op":"ready",…} once every thread has the battle data, {"op":"net","id":…}
//   {"op":"game","job":…,"seed":…,"sec":…,"z":{…}, and with a temperature "steps","tokens","cands","calls","rows"}
//   {"op":"fail","job":…,"seed":…,"why":…}; {"op":"error","why":…} ends the process
// A game's bytes: u32 n, k; i32 round, action; f32 log-probability, value [steps each]; f32 bias [cands]; the command's calls:
// u32 rows, i32 row taken, f32 log-probability, i32 round, u32 at the start of the prep [calls each], f32 features [rows × width];
// i16 ti [tokens × 12]; i16 ca [cands × 7]; f16 tf [tokens × 32]; f16 cd [cands × 92].

struct Job { id: u64, seed: u32, play: Arc<Play> }
#[derive(Default)]
struct Queue { jobs: VecDeque<Job>, over: bool }
/// `inside`: the other end is in this very process (inside.rs). Its threads, to be waited for at the end
struct Server { sh: Shared, cfg: Cfg, queue: Mutex<Queue>, wake: Condvar, out: Mutex<std::fs::File>, inside: Option<Mutex<Vec<std::thread::JoinHandle<()>>>> }

fn raw<T: Copy>(to: &mut Vec<u8>, v: &[T]) { to.extend_from_slice(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }); }

impl Server {
    fn send(&self, head: Value, body: &[u8]) {
        let mut line = head.to_string().into_bytes();
        line.push(b'\n');
        line.extend_from_slice(body);
        // the reader is gone: nothing is left to do here
        if self.out.lock().unwrap().write_all(&line).is_err() { if self.inside.is_none() { crate::host::leave(1); } self.stop(); }
    }
    /// the threads end after the games that they are playing
    fn stop(&self) { let mut q = self.queue.lock().unwrap(); q.over = true; q.jobs.clear(); self.wake.notify_all(); }
    /// a game thread; `first`: one of those that the server starts with
    fn begin(self: &Arc<Server>, first: Option<Arc<std::sync::Barrier>>) {
        let s = self.clone();
        let h = std::thread::spawn(move || { if s.inside.is_some() { crate::host::behind(); } if let Some(up) = first { crate::env::sim_ctx(); up.wait(); } s.work(); });
        if let Some(l) = &self.inside { l.lock().unwrap().push(h); }
    }
    fn game(&self, j: &Job) -> (Value, Vec<u8>) {
        let t0 = std::time::Instant::now();
        let mut cfg = self.cfg.clone();
        cfg.greedy = j.play.temp.is_none();
        cfg.play = Some(j.play.clone());
        let tp = crate::tprof::start();
        let (z, t, calls) = run_game(&self.sh, &cfg, j.seed, None).env.expect("the environment's record");
        crate::tprof::stop(tp, crate::tprof::GAME);
        let mut head = json!({ "op": "game", "job": j.id, "seed": j.seed });
        let mut b = vec![];
        if j.play.temp.is_some() {
            b.reserve(t.ti.len() * 2 + t.tf.len() * 2 + t.ca.len() * 2 + t.cd.len() * 2 + t.bias.len() * 4 + t.n.len() * 24 + 65536);
            raw(&mut b, &t.n); raw(&mut b, &t.k); raw(&mut b, &t.rnd); raw(&mut b, &t.a); raw(&mut b, &t.lp); raw(&mut b, &t.value); raw(&mut b, &t.bias);
            let col = |f: &dyn Fn(&Asked) -> u32| calls.iter().map(f).collect::<Vec<u32>>();
            raw(&mut b, &col(&|c| c.rows.len() as u32)); raw(&mut b, &col(&|c| c.a as u32)); raw(&mut b, &col(&|c| c.lp.to_bits())); raw(&mut b, &col(&|c| c.r as u32)); raw(&mut b, &col(&|c| c.open as u32));
            for c in &calls { for r in &c.rows { raw(&mut b, r); } }
            raw(&mut b, &t.ti); raw(&mut b, &t.ca); raw(&mut b, &t.tf); raw(&mut b, &t.cd);
            for (k, v) in [("steps", t.n.len()), ("tokens", t.ti.len() / TI), ("cands", t.bias.len()), ("calls", calls.len()), ("rows", calls.iter().map(|c| c.rows.len()).sum())] { head[k] = json!(v); }
            debug_assert_eq!(t.tf.len(), t.ti.len() / TI * TF);
        }
        head["sec"] = json!(t0.elapsed().as_secs_f64());
        head["z"] = z;
        head["bytes"] = json!(b.len());
        (head, b)
    }
    fn work(self: Arc<Server>) {
        crate::sampler::register();
        let watch = crate::stats::on().is_some();
        loop {
            let w0 = std::time::Instant::now();
            let j = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if q.over { return; }
                    if let Some(j) = q.jobs.pop_front() { break j; }
                    q = self.wake.wait(q).unwrap();
                }
            };
            let (w1, c0) = (std::time::Instant::now(), if watch { crate::stats::thread_cpu() } else { 0 });
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.game(&j))) {
                Ok((h, b)) => {
                    let g = std::time::Instant::now();
                    self.send(h, &b);
                    if watch { crate::stats::game((w1 - w0).as_micros() as u64, (g - w1).as_micros() as u64, g.elapsed().as_micros() as u64, crate::stats::thread_cpu().saturating_sub(c0)); }
                }
                Err(e) => {
                    let why = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into());
                    crate::difftrace::close(j.seed, Some(&why));
                    self.send(json!({ "op": "fail", "job": j.id, "seed": j.seed, "why": why, "bytes": 0 }), &[]);
                    // the thread's caches may be half written: a new thread takes its place
                    self.begin(None);
                    return;
                }
            }
        }
    }
}

/// play for the process at the other end of stdin / stdout until it says quit or is gone
pub fn serve(threads: usize) -> Result<(), String> {
    let out = { use std::os::windows::io::{AsRawHandle, FromRawHandle}; unsafe { std::fs::File::from_raw_handle(std::io::stdout().as_raw_handle()) } };
    serve_on(std::io::stdin().lock(), out, threads, false)?;
    crate::host::leave(0)
}
/// the same over any two files; `inside` as in Server
pub fn serve_on(mut inp: impl BufRead, out: std::fs::File, threads: usize, inside: bool) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    // a seat at the card for every thread (one that fails is replaced while it still holds its own)
    if std::env::var_os("OPS15_GPU_SLOTS").is_none() { std::env::set_var("OPS15_GPU_SLOTS", (threads + 16).to_string()); }
    let sv = Arc::new(Server { sh: Shared::load(None), cfg: cfg(false), queue: Default::default(), wake: Condvar::new(), out: Mutex::new(out), inside: inside.then(Default::default) });
    let pieces = Head::load(&std::env::var("OPS15_GAIN").map_err(|_| "OPS15_GAIN is needed")?);
    crate::rehearse::opt();                                        // a mistake in the option stops the process here
    let up = Arc::new(std::sync::Barrier::new(threads + 1));
    for _ in 0..threads { sv.begin(Some(up.clone())); }
    up.wait();
    let watch = crate::stats::on().map(crate::stats::start);
    sv.send(json!({ "op": "ready", "threads": threads, "sec": t0.elapsed().as_secs_f64(), "width": pieces.width, "pid": std::process::id(), "bytes": 0 }), &[]);
    let end = requests(&sv, &mut inp, &pieces);
    if crate::tprof::on() { for (n, (s, calls, fights, ticks)) in crate::tprof::NAMES.iter().zip(crate::tprof::totals()) { if calls > 0 { crate::host::note(&format!("time: {:18} {:9.3} s {:8} calls {:7} fights {:10} ticks", n, s, calls, fights, ticks)); } } }
    if std::env::var_os("OPS15_GPU_STATS").is_some() { if let Some(c) = crate::gpu::card() { crate::host::note(&format!("card: {}", c.figures())); crate::host::note(&format!("split: {}", c.split_words())); } }
    sv.stop();
    if let Some(l) = &sv.inside { while let Some(h) = { let h = l.lock().unwrap().pop(); h } { let _ = h.join(); } }
    crate::stats::end(watch);
    end
}
/// what comes in, until quit or the end
fn requests(sv: &Arc<Server>, inp: &mut impl BufRead, pieces: &Head) -> Result<(), String> {
    let mut nets: HashMap<String, Arc<Agent>> = HashMap::new();
    let mut line = String::new();
    loop {
        line.clear();
        if inp.read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
        let m: Value = serde_json::from_str(&line).map_err(|e| format!("request: {}", e))?;
        let id = |k: &str| m[k].as_str().map(|s| s.to_string()).ok_or_else(|| format!("{}: no {}", m["op"], k));
        match m["op"].as_str() {
            Some("net") => {
                let mut b = vec![0u8; m["bytes"].as_u64().ok_or("net: no bytes")? as usize];
                inp.read_exact(&mut b).map_err(|e| e.to_string())?;
                let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let k = id("id")?;
                nets.insert(k.clone(), Arc::new(Agent::new(&k, &m, &f, pieces)?));
                sv.send(json!({ "op": "net", "id": k, "bytes": 0 }), &[]);
            }
            Some("drop") => { nets.remove(&id("id")?); }
            Some("play") => {
                let p: Vec<f64> = m["prior"].as_array().ok_or("play: no prior")?.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect();
                let temp = match &m["temp"] { Value::Null => None, t => Some(t.as_f64().filter(|t| *t > 0.0).ok_or("play: temp")?) };
                let k = id("net")?;
                let play = Arc::new(Play { agent: nets.get(&k).ok_or_else(|| format!("play: no net {}", k))?.clone(), prior: Arc::new(Prior::new(&p)?), temp });
                let jobs: Vec<Job> = m["jobs"].as_array().ok_or("play: no jobs")?.iter().map(|j| Some(Job { id: j[0].as_u64()?, seed: j[1].as_u64()?.try_into().ok().filter(|s| *s > 0)?, play: play.clone() })).collect::<Option<_>>().ok_or("play: jobs")?;
                sv.queue.lock().unwrap().jobs.extend(jobs);
                sv.wake.notify_all();
            }
            Some("quit") => break,
            o => return Err(format!("request {:?}", o)),
        }
    }
    Ok(())
}
