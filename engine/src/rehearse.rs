//! OPS15_REHEARSE: the Hidden Core fought ahead of time. At the end of a prep the match is copied, the copy is taken for the Hidden
//! Core's round and fought with the code of the real leader fight (teach::final_field, play_boss_to). What comes out goes into the
//! round's line of the record (roundLog[].rehearsal), for a critic: how strong is this board now. Training games only.
//!
//! The match itself is left as it was: the copy owns its random streams, and the fight's seed follows from the match seed, the
//! round and the core. No input of the policy changes.
//!
//!   OPS15_REHEARSE="rounds=9-14;cores=own;limit=90;place=own"
//!     rounds  the rounds rehearsed, numbers and ranges separated by commas
//!     cores   own: the Hidden Core of this match (default). all: every core of the mode, one fight each
//!     when    end: as the prep ends, after its layout (default; field `rehearsal`). start: before the first decision of the prep, with
//!             the board as it came out of the last fight (field `opening`): what can be known of the board when the round is
//!             played. both
//!     limit   seconds of the battle clock (hiddenTime's) after which a fight is left where it stands (default: to its end)
//!     at      the seconds at which the share is read, separated by commas (default 30,60,90)
//!     place   own: the board stands as it fights this round (default). gen: it is laid out again on the leader field, with the
//!             layout and the placement generator of a real leader round (in the Hidden Core's own round it stands there already)
//!     seed    own (default). fight: the seed of the match's real leader field, for the test that a rehearsal of round 15 is the
//!             real fight
//!
//! One entry per core: core, share (of the leader pool removed, 0–1), win, sec (when the fight ended or was left), lp (the team LP
//! then), at (the share at the seconds of `at`: the last one once the fight is over, null past the limit).
use crate::econ::gains::Gains;
use crate::ev::{Ev, Hook};
use crate::game::*;
use crate::sim::{boss::BossPool, Battle, TICK};
use crate::teach::{self, jn, GenCfg, SimCtx};
use serde_json::{json, Value};

pub struct Opt { pub rounds: Vec<i64>, pub start: bool, pub end: bool, all: bool, stop: Option<usize>, at: Vec<usize>, gen: bool, real_seed: bool }
fn steps_of(sec: f64) -> usize { (sec / TICK).round() as usize }

fn parse(s: &str) -> Result<Opt, String> {
    let mut o = Opt { rounds: vec![], start: false, end: true, all: false, stop: None, at: [30.0, 60.0, 90.0].map(steps_of).to_vec(), gen: false, real_seed: false };
    let sec = |k: &str, v: &str| v.trim().parse::<f64>().ok().filter(|x| *x >= 1.0 && *x <= 3600.0).map(steps_of).ok_or_else(|| format!("{}: {}", k, v));
    let one_of = |v: &str, no: &str, yes: &str| if v == no { Ok(false) } else if v == yes { Ok(true) } else { Err(format!("{} is neither {} nor {}", v, no, yes)) };
    for part in s.split(';').map(|x| x.trim()).filter(|x| !x.is_empty()) {
        let (k, v) = part.split_once('=').map(|(k, v)| (k.trim(), v.trim())).ok_or_else(|| format!("{}: no value", part))?;
        match k {
            "rounds" => for x in v.split(',') {
                let (a, b) = x.split_once('-').unwrap_or((x, x));
                let n = |t: &str| t.trim().parse::<i64>().map_err(|_| format!("rounds: {}", x));
                let (a, b) = (n(a)?, n(b)?);
                if a < 1 || b < a { return Err(format!("rounds: {}", x)); }
                o.rounds.extend(a..=b);
            },
            "cores" => o.all = one_of(v, "own", "all")?,
            "when" => (o.start, o.end) = match v { "end" => (false, true), "start" => (true, false), "both" => (true, true), _ => return Err(format!("{} is neither end nor start nor both", v)) },
            "limit" => o.stop = Some(sec(k, v)?),
            "at" => o.at = v.split(',').map(|x| sec(k, x)).collect::<Result<_, _>>()?,
            "place" => o.gen = one_of(v, "own", "gen")?,
            "seed" => o.real_seed = one_of(v, "own", "fight")?,
            _ => return Err(format!("{}: no such option", k)),
        }
    }
    if o.rounds.is_empty() { return Err("no rounds".into()); }
    Ok(o)
}
pub fn opt() -> Option<&'static Opt> {
    static O: std::sync::OnceLock<Option<Opt>> = std::sync::OnceLock::new();
    O.get_or_init(|| std::env::var("OPS15_REHEARSE").ok().filter(|s| !s.trim().is_empty()).map(|s| parse(&s).unwrap_or_else(|e| panic!("OPS15_REHEARSE={}: {}", s, e)))).as_ref()
}

/// the rehearsals of one prep: `g` before its first decision (`start`) or after its layout, `lp` the team LP a leader fight would
/// start with
pub fn run(g: &Game, o: &Opt, start: bool, lp: f64, sim: &SimCtx, gn: &Gains, gc: Option<&GenCfg>) -> Value {
    let tp = crate::tprof::start();
    let cores: Vec<String> = if o.all { g.d.boss_weights(true).into_iter().map(|x| x.0).collect() } else { g.setup.hidden_boss_id.iter().cloned().collect() };
    let out = cores.into_iter().map(|c| fight(g.clone(), o, start, lp, sim, gn, gc, c)).collect();
    crate::tprof::stop(tp, crate::tprof::BOSS);
    Value::Array(out)
}

fn fight(mut g: Game, o: &Opt, start: bool, lp: f64, sim: &SimCtx, gn: &Gains, gc: Option<&GenCfg>, core: String) -> Value {
    let (now, r) = (g.round, g.d.hidden_round().expect("a mode with a Hidden Core"));
    g.round = r;
    g.setup.hidden_boss_id = Some(core.clone());
    if o.gen && (start || now != r) {
        // the board moves to the leader field: what may not stand there comes off, then everything is laid out as in the round loop
        let chosen: Vec<Piece> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.clone()).collect();
        g.wave = None;
        g.boss_wave = Some(crate::waves::build_boss_wave(g.d, &g.setup, r, &core, true));
        g.recompute();
        if !chosen.is_empty() { let plan = g.plan_layout(&chosen); g.lay_out(&chosen, &plan, gn); }
        // (a plan that the rules refuse leaves the layout above)
        if let Some(gc) = gc { if let Err(e) = teach::gen_pick_or_search(&mut g, gc) { panic!("rehearsal r{}: {}", now, e); } }
        if crate::bot::summon_place_on() { g.place_summons(); }
    }
    // the prep ends as in the round loop
    let _ = g.set_ready(true);
    if !g.ready { crate::gain::Prep::default().auto_pick(&mut g); g.resolve_stash(); let _ = g.set_ready(true); }
    g.resolve_stash();
    let mut ev = Ev { round: Some(r), ..Default::default() };
    g.dispatch(Hook::PrepEnd, &mut ev);
    g.ps_end_prep();
    g.phase = Phase::HiddenCore;
    let mut lp = crate::jsmath::max(0.0, lp);
    let seed = crate::rng::derive_seed(g.seed, &if o.real_seed { format!("b1:{}", r) } else { format!("{}:{}:{}", if start { "opening" } else { "rehearse" }, now, core) });
    let (spec, max_hp) = teach::final_field(&mut g, sim, true, lp, seed);
    let mut b = Battle::with_pool(sim.data.clone(), &spec, seed, "b1", Some(BossPool::credit(max_hp, max_hp)));
    b.boss_stat = g.stats.boss_damage;
    let left = |b: &Battle| b.shared_boss.as_ref().map(|p| p.hp()).unwrap_or(0.0);
    let share = |b: &Battle| crate::jsmath::fixed_num(1.0 - crate::jsmath::max(0.0, left(b)) / max_hp, 5);
    let (mut n, mut at) = (0usize, vec![None::<f64>; o.at.len()]);
    let (steps, _, _) = teach::play_boss_to(&mut b, &sim.data.raw["game"]["bossRules"], r, &mut lp, o.stop, &mut |b, _| {
        n += 1;
        if o.at.contains(&n) { let x = share(b); for (m, y) in o.at.iter().zip(at.iter_mut()) { if *m == n { *y = Some(x); } } }
    });
    crate::tprof::battle(crate::tprof::BOSS, steps);
    let end = share(&b);
    if b.finished { for x in at.iter_mut() { x.get_or_insert(end); } }
    json!({ "core": core, "share": jn(end), "win": left(&b) <= 0.0, "sec": jn(steps as f64 * TICK), "lp": jn(lp), "at": at.into_iter().map(|x| x.map(jn).unwrap_or(Value::Null)).collect::<Vec<_>>() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn options() {
        let o = parse("rounds=9-11,14; cores=all;limit=60;place=gen").unwrap();
        assert_eq!((o.rounds, o.all, o.stop, o.gen, o.real_seed), (vec![9, 10, 11, 14], true, Some(1800), true, false));
        let o = parse("rounds=15").unwrap();
        assert_eq!((o.rounds, o.all, o.stop, o.at, o.gen, o.real_seed), (vec![15], false, None, vec![900, 1800, 2700], false, false));
        assert_eq!((o.start, o.end), (false, true));
        assert_eq!(parse("rounds=15;at=120,45").unwrap().at, vec![3600, 1350]);
        let o = parse("rounds=15;when=both").unwrap();
        assert_eq!((o.start, o.end), (true, true));
        for bad in ["", "cores=own", "rounds=", "rounds=3-2", "rounds=9;cores=two", "rounds=9;limit=0", "rounds=9;limit=x", "rounds=9;what=1", "rounds=9;at=", "rounds=9;at=30,x", "rounds=9;when=x", "rounds"] { assert!(parse(bad).is_err(), "{}", bad); }
    }
}
