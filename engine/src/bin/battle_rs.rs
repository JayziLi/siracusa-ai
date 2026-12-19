//! Replays battle specs and records them as diff/battle_js.mjs does for the v042 reference (same cases, same output).
//!   battle_rs <simdata.json> <cases.jsonl> <out.jsonl> [threads] [probe]
//! A case: {name, spec, watch?: [first tick, last tick], plain?: true}. A panic (an unported kit's todo!) is reported as
//! `crash`, never skipped.
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::io::{BufRead, Write};
use std::rc::Rc;
use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
use stronghold_rs::sim::{boss::BossPool, defs::SimData, hooks::{Ctx, Owner}, Battle};

const EVENTS: [&str; 11] = ["damaged", "heal", "statusApplied", "skillStart", "skillEnd", "attack", "death", "deploy", "elementBurst", "dodge", "layerGain"];

fn watch(b: &mut Battle, t0: u64, t1: u64, out: &Rc<RefCell<Vec<Value>>>) {
    for name in EVENTS {
        let out = out.clone();
        b.on(name, Rc::new(move |bt: &mut Battle, c: &mut Ctx| {
            let t = bt.tick_count + 1;
            if t < t0 || t > t1 { return; }
            let mut o = Map::new();
            o.insert("ev".into(), json!(name)); o.insert("t".into(), json!(t));
            for (k, u) in [("unit", c.unit), ("source", c.source), ("credit", c.credit), ("target", c.target), ("killer", c.killer), ("attacker", c.attacker)] {
                if let Some(u) = u { o.insert(k.into(), json!(bt.units[u].id)); }
            }
            if !c.targets.is_empty() { o.insert("targets".into(), json!(c.targets.iter().map(|u| bt.units[*u].id).collect::<Vec<_>>())); }
            o.insert("amount".into(), json!(c.amount));
            if let Some(t) = &c.typ { o.insert("type".into(), t.into()); }
            if let Some(s) = &c.status { o.insert("status".into(), json!(s)); o.insert("duration".into(), if c.duration.is_finite() { json!(c.duration) } else { json!("inf") }); }
            if let Some(s) = &c.reason { o.insert("reason".into(), json!(s)); }
            if let Some(e) = c.extra.get("element") { o.insert("element".into(), e.clone()); }
            if let Some(d) = &c.info { if let Ok(d) = d.try_borrow() { o.insert("tags".into(), json!(d.tags)); } }
            out.borrow_mut().push(Value::Object(o));
        }), -100000.0, Owner::Tag("trace".into()), false);
    }
}

fn play(data: &Rc<SimData>, c: &Value) -> Value {
    let spec = &c["spec"];
    let boss = spec["kind"] != "normal";
    let seed = spec["seed"].as_u64().unwrap() as u32;
    let pool = if boss { let m = spec["boss"]["poolMax"].as_f64().unwrap(); Some(BossPool::credit(m, m)) } else { None };
    let mut b = Battle::with_pool(data.clone(), spec, seed, spec["fieldId"].as_str().unwrap_or("f"), pool);
    let ev = Rc::new(RefCell::new(vec![]));
    let range = c.get("watch").and_then(|x| x.as_array()).map(|a| (a[0].as_u64().unwrap(), a[1].as_u64().unwrap()));
    let plain = c["plain"] == true;
    if let Some((a, z)) = range { watch(&mut b, a, z, &ev); }
    let (mut ticks, mut hashes, mut full, mut team) = (0u64, vec![], Map::new(), vec![]);
    let mut note = |b: &Battle, lp: Option<f64>| {
        ticks += 1;
        hashes.push(b.digest());
        if let Some(x) = lp { team.push(x); }
        if (!plain && ticks % 30 == 0) || range.is_some_and(|(a, z)| ticks >= a && ticks <= z) { full.insert(ticks.to_string(), stronghold_rs::difftrace::units(b)); }
    };
    if boss {
        let mut lp = spec["players"][0]["lpForBoss"].as_f64().unwrap_or(f64::NAN);
        let br = data.raw["game"]["bossRules"].clone();
        stronghold_rs::teach::play_boss(&mut b, &br, spec["round"].as_i64().unwrap(), &mut lp, &mut |b, t| note(b, Some(t)));
    } else {
        let cap = (3700.0 / stronghold_rs::sim::TICK).ceil() as usize;
        let mut t = 0;
        while !b.finished && t < cap { b.step(); t += 1; note(&b, None); }
        if !b.finished { b.force_end("timeout"); }
    }
    let pid = spec["players"][0]["playerId"].as_str().unwrap();
    let pp = b.result.as_ref().and_then(|r| r["perPlayer"].get(pid)).cloned().unwrap_or(Value::Null);
    let pool = b.shared_boss.as_ref().map(|p| json!([p.hp(), p.max_hp()])).unwrap_or(Value::Null);
    let events = std::mem::take(&mut *ev.borrow_mut());
    json!({ "name": c["name"], "ticks": ticks, "hashes": hashes, "full": full, "team": team, "ev": events, "reason": b.reason, "errors": b.errors,
        "end": stronghold_rs::difftrace::units(&b), "pool": pool, "pp": pp })
}

fn main() {
    stronghold_rs::host::full_speed();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cases: Vec<Value> = std::io::BufReader::new(std::fs::File::open(&a[1]).expect("cases")).lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(&l).unwrap()).collect();
    let threads = a.get(3).and_then(|x| x.parse().ok()).unwrap_or(8usize).clamp(1, cases.len().max(1));
    if let Some(x) = a.get(4) { stronghold_rs::sim::unit::PROBE.store(x.parse().expect("probe"), Ordering::Relaxed); }
    let (next, out) = (AtomicUsize::new(0), Mutex::new(vec![None; cases.len()]));
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, || {
                let mut data = Rc::new(SimData::load(&a[0]));
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = cases.get(i) else { break };
                    let d = data.clone();
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| play(&d, c)));
                    let r = match r {
                        Ok(v) => v,
                        Err(e) => {
                            data = Rc::new(SimData::load(&a[0]));
                            let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into());
                            json!({ "name": c["name"], "crash": m })
                        }
                    };
                    out.lock().unwrap()[i] = Some(r.to_string());
                }
            }).unwrap();
        }
    });
    let mut f = std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(&a[2]).expect("out"));
    for r in out.into_inner().unwrap() { writeln!(f, "{}", r.unwrap()).unwrap(); }
}
