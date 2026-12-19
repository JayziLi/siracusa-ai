//! Who stands in front of 铃兰 (D50, D51). When a prep starts, her trait sets off the <获得时> traits of the operator on the tile in
//! front of her (the elite one: on the two tiles), as the board stood in the last fight. The placement generator lays the board out
//! for the fight alone, and the links of the prep (Game::auto_links / place_links) do not know her.
//!
//! `next_prep` is what a layout yields that way: layers per covenant, free refreshes, equipment. `adjust` (OPS15_FRONT) changes the
//! generator's layout as little as it can to make that better. Off, the engine plays as before, bit for bit.
//!
//! OPS15_FRONT=<last round>[:<steps>[:<share>]]
//!     last round   the rounds up to this one are adjusted: 13 all normal ones, 14 the Final Assault too. 0: none, only the record
//!     steps        how far it may go (default 4): 1 she turns; 2 a target changes places with whoever is in front of her; 3 she
//!                  changes places to stand behind a target, facing as before; 4 either of the two with a turn
//!     share        (default 0.5) what is enough: the first step (none at all included) that gets this part of the best in reach
use crate::data::{BId, Data};
use crate::effects::{bnum, ids, require_active_of, upgrade_give, upgrade_key};
use crate::game::*;
use crate::teach::{self, Plan};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Front { pub last: i64, pub steps: usize, pub share: f64 }
impl Front {
    pub fn from_env() -> Option<Front> {
        let v = std::env::var("OPS15_FRONT").ok().filter(|s| !s.trim().is_empty())?;
        Some(Front::parse(&v).unwrap_or_else(|| panic!("OPS15_FRONT={:?}: <last round 0 to 14>[:<steps 1 to 4>[:<share above 0, up to 1>]]", v)))
    }
    pub fn parse(v: &str) -> Option<Front> {
        let p: Vec<&str> = v.trim().split(':').collect();
        let f = Front { last: p[0].parse().ok()?, steps: p.get(1).map_or(Some(4), |x| x.parse().ok())?, share: p.get(2).map_or(Some(0.5), |x| x.parse().ok())? };
        (p.len() <= 3 && (0..=14).contains(&f.last) && (1..=4).contains(&f.steps) && f.share > 0.0 && f.share <= 1.0).then_some(f)
    }
}

/// what 铃兰 gets out of a layout when the next prep starts
#[derive(Clone, Debug, Default)]
pub struct Next {
    /// layers per covenant, whether it is active or not: the traits that say nothing of 已激活 give them all the same
    pub layers: Vec<(BId, f64)>,
    pub refresh: f64,
    /// equipment, by its tier
    pub gifts: f64,
    /// who sets off whom (uids), in the order of the game
    pub fired: Vec<(u32, u32)>,
}
impl Next {
    /// one number for a comparison: a layer counts 1, of a covenant that is not active half; a free refresh 4; equipment its tier
    pub fn worth(&self, g: &Game) -> f64 { self.layers.iter().map(|x| if g.bond_active(x.0) { x.1 } else { x.1 * 0.5 }).sum::<f64>() + 4.0 * self.refresh + self.gifts }
    pub fn json(&self, d: &Data) -> Value {
        let of = |k: &str| self.layers.iter().filter(|x| d.bond(x.0).id == k).map(|x| x.1).sum::<f64>();
        let (a, b, c) = (of("siracusaShip"), of("swiftShip"), of("preciShip"));
        let all: f64 = self.layers.iter().map(|x| x.1).sum();
        json!({ "siracusa": teach::jn(a), "swift": teach::jn(b), "preci": teach::jn(c), "other": teach::jn(all - a - b - c), "refresh": teach::jn(self.refresh), "gifts": teach::jn(self.gifts) })
    }
}

/// how many tiles in front of it the operator's trait reaches at the start of a prep (铃兰 1, elite 2; everybody else 0)
pub fn reach(d: &Data, id: u16) -> i32 {
    d.ch(id).garrisons.iter().filter_map(|x| d.garrison(x)).filter(|t| t.raw.get("eventType").and_then(|e| e.as_str()) == Some("SERVER_PREP_START")).map(|t| {
        let s = |k: &str| t.raw.get("bbStr").and_then(|b| b.get(k)).and_then(|x| x.as_str()).unwrap_or("");
        if !matches!(s("event"), "" | "SERVER_GAIN") { return 0; }
        match t.effect_key.as_str() { "SERVER_TRIGGER_ANOTHER" if s("scope") == "front" => 1, "SERVER_TRIGGER_FRONT_COUNT" => bnum(t.bb.get("count"), 1.0).min(8.0) as i32, _ => 0 }
    }).max().unwrap_or(0)
}

/// one operator's <获得时> traits going off once (effects.rs trigger_garrisons), added to `n`; `had`: the upgrade counters that moved
fn fire(g: &Game, p: &Piece, n: &mut Next, had: &mut Vec<(String, f64)>) {
    let d = g.d;
    let repeat = g.invest_repeat();
    for t in d.ch(p.id).garrisons.iter().filter_map(|x| d.garrison(x)) {
        if t.raw.get("eventType").and_then(|e| e.as_str()) != Some("SERVER_GAIN") { continue; }
        let none = Value::Null;
        let (bb, bbs, ra, key) = (&t.bb, t.raw.get("bbStr").unwrap_or(&none), require_active_of(&t.desc), t.effect_key.as_str());
        let named = || -> Vec<BId> { ids(bbs.get("bond")).iter().filter_map(|b| d.bid(b)).collect() };
        let mut add = |bonds: Vec<BId>, v: f64| for b in bonds {
            if d.no_layers(b) || (ra && !g.bond_active(b)) { continue; }
            let i = match n.layers.iter().position(|x| x.0 == b) { Some(i) => i, None => { n.layers.push((b, 0.0)); n.layers.len() - 1 } };
            n.layers[i].1 += crate::player::layer_gain_room(g.layers_of(b) + n.layers[i].1, v.floor());
        };
        for _ in 0..repeat {
            match key {
                "SERVER_ADD_BOND" => add(named(), bnum(bb.get("count"), 0.0)),
                "SERVER_ADD_BOND_CHESS_ALL" => add(crate::bonds::piece_bonds(d, p), bnum(bb.get("count"), 0.0)),
                "SERVER_ADD_BOND_METHOD" if bbs.get("add_method").and_then(|x| x.as_str()) == Some("shoplv") => {
                    let v = g.shop.level as f64 * bnum(bb.get("multi"), 1.0);
                    add(named(), if bb.get("max").is_some() { v.min(bnum(bb.get("max"), 0.0)) } else { v })
                }
                "SERVER_ADD_BOND_UPGRADE_LAYER" | "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" => {
                    let k = upgrade_key(d, p.id, key);
                    let i = match had.iter().position(|x| x.0 == k) { Some(i) => i, None => { let v = g.counter(&k); had.push((k, v)); had.len() - 1 } };
                    let give = upgrade_give(bb, had[i].1);
                    had[i].1 += 1.0;
                    if key == "SERVER_ADD_BOND_UPGRADE_LAYER" { add(named(), give) } else { n.refresh += give.trunc() }
                }
                "SERVER_GAIN_FREE_REFRESH_COUNT" => n.refresh += bnum(bb.get("count"), 1.0).trunc(),
                "SERVER_GAIN_EQUIP" => n.gifts += bnum(bb.get("count"), 1.0).min(10.0) * bbs.get("chess").and_then(|x| x.as_str()).and_then(|s| d.iid(s)).map_or(0.0, |i| bnum(d.it(i).raw.get("tier"), 1.0)),
                // one of several, or a special refresh: a small fixed value each
                "SERVER_POOL_EQUIP" | "SERVER_POOL_CHAR" | "SERVER_GAIN_RANDOM_EQUIP" | "SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR" => n.gifts += 2.0 * bnum(bb.get("count"), 1.0),
                // SERVER_SELF_SELL_PRICE_FIXED (温蒂, 铸铁): the price is fixed already, a second time changes nothing
                _ => {}
            }
        }
    }
}

/// What the layout `plan` yields through 铃兰 when the next prep starts, with the seat as it is now. The layers that 空弦 and her like
/// give for their neighbours at the end of this prep are teach::positional(g, plan, false), and not in here.
pub fn next_prep(g: &Game, plan: &Plan) -> Next {
    let piece = |u: u32| g.board.v.iter().map(|x| &x.1).find(|p| p.uid == u && p.kind == Kind::Chess);
    let mut src: Vec<(Key, Dir, u32, i32)> = plan.iter().filter_map(|&(u, k, dir)| { let n = reach(g.d, piece(u)?.id); (n > 0).then_some((k, dir, u, n)) }).collect();
    src.sort_by_key(|x| (-x.0 .0, x.0 .1));                        // Board::order
    let (mut n, mut had) = (Next::default(), vec![]);
    for (k, dir, u, reach) in src {
        for i in 1..=reach {
            let Some(p) = plan.iter().find(|x| x.1 == ahead(k, dir, i)).filter(|x| x.0 != u).and_then(|x| piece(x.0)) else { continue };
            if !g.has_event(p.id, "SERVER_GAIN") { continue; }
            n.fired.push((u, p.uid));
            fire(g, p, &mut n, &mut had);
        }
    }
    n
}
fn ahead(k: Key, d: Dir, n: i32) -> Key { let (a, b) = d.vec(); (k.0 + a * n, k.1 + b * n) }
fn far(a: Key, b: Key) -> i32 { (a.0 - b.0).abs() + (a.1 - b.1).abs() }
/// the plan with row `i` on tile `to`; whoever stands there takes its place. Both face as before
fn swapped(p: &Plan, i: usize, to: Key) -> Plan {
    let mut q = p.clone();
    if let Some(j) = p.iter().position(|x| x.1 == to) { q[j].1 = p[i].1; }
    q[i].1 = to;
    q
}

/// a changed layout: what it is worth, how far the pieces went, the layout
struct Try { total: f64, cost: i32, plan: Plan }

/// every layout that one step makes out of `cur` for the 铃兰 in row `i`
fn tries(g: &Game, cur: &Plan, i: usize, step: usize) -> Vec<(i32, Plan)> {
    let (_, at, dir) = cur[i];
    let id = |u: u32| g.board.v.iter().find(|x| x.1.uid == u && x.1.kind == Kind::Chess).map(|x| x.1.id);
    let n = id(cur[i].0).map_or(0, |c| reach(g.d, c));
    // a turn costs 1, all the way round 2
    let turns: Vec<(Dir, i32)> = [Dir::Right, Dir::Up, Dir::Down, Dir::Left].into_iter().filter(|d| *d != dir).map(|d| (d, if d == dir.opposite() { 2 } else { 1 })).collect();
    let mut out = vec![];
    if step == 1 { for (d, c) in turns { let mut p = cur.clone(); p[i].2 = d; out.push((c, p)); } return out; }
    let targets: Vec<usize> = (0..cur.len()).filter(|&j| j != i && id(cur[j].0).is_some_and(|c| g.has_event(c, "SERVER_GAIN"))).collect();
    for (d, c) in if step == 4 { turns } else { vec![(dir, 0)] } {
        let mut base = cur.clone();
        base[i].2 = d;
        for &j in &targets {
            for k in 1..=n {
                let to = ahead(at, d, k);
                if step != 3 && in_field(to.0, to.1) && cur[j].1 != to { out.push((c + far(cur[j].1, to), swapped(&base, j, to))); }
                let to = ahead(cur[j].1, d, -k);
                if step != 2 && in_field(to.0, to.1) && at != to { out.push((c + far(at, to), swapped(&base, i, to))); }
            }
        }
    }
    out
}

/// The layout as it stands, changed if the round is one of those and something is to be had; the round's record (None: no 铃兰 on the
/// board). Every layout is checked with the generator's own check (teach::gen_check).
pub fn adjust(g: &mut Game, c: &Front) -> Option<Value> {
    let start = crate::fachain::board_plan(g);
    let mut rows: Vec<(usize, Key)> = start.iter().enumerate().filter(|(_, x)| g.piece(x.0).is_some_and(|p| p.kind == Kind::Chess && reach(g.d, p.id) > 0)).map(|(i, x)| (i, x.1)).collect();
    if rows.is_empty() { return None; }
    rows.sort_by_key(|x| (-x.1 .0, x.1 .1));
    let own = |g: &Game, p: &Plan| teach::positional(g, p, false);
    let first = (next_prep(g, &start).worth(g), own(g, &start));
    let (mut cur, mut steps, mut best, mut illegal) = (start.clone(), vec![], first.0, 0);
    if g.round <= c.last {
        for &(i, _) in &rows {
            let (w0, p0) = (next_prep(g, &cur).worth(g), own(g, &cur));
            // the best of every step: more out of her, and not at a greater loss to her neighbours
            let mut found: Vec<Option<Try>> = vec![];
            for step in 1..=c.steps {
                let mut v: Vec<Try> = vec![];
                for (cost, plan) in tries(g, &cur, i, step) {
                    let w = next_prep(g, &plan).worth(g);
                    if w <= w0 { continue; }
                    let total = w + own(g, &plan) - p0;
                    if total > w0 { v.push(Try { total, cost, plan }); }
                }
                v.sort_by(|a, b| b.total.partial_cmp(&a.total).unwrap().then(a.cost.cmp(&b.cost)));
                let mut ok = None;
                for t in v { if teach::gen_check(g, teach::plan_out(&t.plan).as_array().unwrap()).is_none() { ok = Some(t); break; } illegal += 1; }
                found.push(ok);
            }
            let top = found.iter().flatten().map(|t| t.total).fold(w0, f64::max);
            best = best.max(top);
            if w0 >= c.share * top { steps.push(0); continue; }
            let k = found.iter().position(|t| t.as_ref().is_some_and(|t| t.total >= c.share * top)).unwrap();
            cur = found.swap_remove(k).unwrap().plan;
            steps.push(k + 1);
        }
    }
    let mut failed = false;
    if cur != start && !teach::apply_plan(g, &teach::plan_out(&cur), 8) {
        failed = true;
        teach::apply_plan(g, &teach::plan_out(&start), 8);
        cur = start.clone();
    }
    let name = |u: u32| g.piece(u).map_or("", |p| if p.kind == Kind::Chess { g.d.ch(p.id).id.as_str() } else { "token" });
    let spot = |x: &(u32, Key, Dir)| format!("{} {}", key_str(x.1), x.2.as_str());
    let front = |x: &(u32, Key, Dir)| (1..=g.piece(x.0).map_or(0, |p| reach(g.d, p.id))).map(|n| cur.iter().find(|y| y.1 == ahead(x.1, x.2, n)).map(|y| name(y.0))).collect::<Vec<_>>();
    let now = next_prep(g, &cur);
    let mut v = json!({ "steps": steps, "by": rows.iter().map(|r| json!([name(cur[r.0].0), spot(&cur[r.0]), front(&cur[r.0])])).collect::<Vec<_>>(),
        "worth": [teach::jn(first.0), teach::jn(now.worth(g)), teach::jn(best)], "own": [teach::jn(first.1), teach::jn(own(g, &cur))], "next": now.json(g.d),
        "moved": start.iter().zip(&cur).filter(|(a, b)| a != b).map(|(a, b)| json!([name(a.0), spot(a), spot(b)])).collect::<Vec<_>>() });
    if illegal > 0 { v["illegal"] = json!(illegal); }
    if failed { v["failed"] = json!(true); }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn setting() {
        assert_eq!(Front::parse("13"), Some(Front { last: 13, steps: 4, share: 0.5 }));
        assert_eq!(Front::parse("14:1:1"), Some(Front { last: 14, steps: 1, share: 1.0 }));
        for x in ["15", "-1", "13:0", "13:5", "13:2:0", "13:2:1.5", "13:2:0.5:1", "x", "13:"] { assert_eq!(Front::parse(x), None, "{x}"); }
    }
    #[test] fn swap() {
        let p: Plan = vec![(1, (9, 2), Dir::Up), (2, (9, 3), Dir::Left)];
        assert_eq!(swapped(&p, 0, (9, 3)), vec![(1, (9, 3), Dir::Up), (2, (9, 2), Dir::Left)]);
        assert_eq!(swapped(&p, 1, (10, 3)), vec![(1, (9, 2), Dir::Up), (2, (10, 3), Dir::Left)]);
    }
}
