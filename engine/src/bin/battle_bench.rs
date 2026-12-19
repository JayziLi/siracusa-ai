//! Development only: battles played without the per-tick digests, for timing and profiling.
//!   battle_bench <simdata.json> <cases.jsonl> [repeats] [threads]
//! Prints the thread time a battle and a digest over the final states. OPS15_SAMPLE=<file> profiles it (sampler.rs).
use serde_json::Value;
use std::io::BufRead;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use stronghold_rs::sim::{boss::BossPool, defs::SimData, Battle};

extern "system" { fn GetCurrentThread() -> *mut std::ffi::c_void; fn GetThreadTimes(h: *mut std::ffi::c_void, a: *mut u64, b: *mut u64, k: *mut u64, u: *mut u64) -> i32; }
fn cpu() -> f64 { let (mut a, mut b, mut k, mut u) = (0, 0, 0, 0); unsafe { GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut k, &mut u); } (k + u) as f64 * 1e-7 }

fn play(data: &Rc<SimData>, c: &Value) -> (u64, u32) {
    let spec = &c["spec"];
    let boss = spec["kind"] != "normal";
    let seed = spec["seed"].as_u64().unwrap() as u32;
    let pool = if boss { let m = spec["boss"]["poolMax"].as_f64().unwrap(); Some(BossPool::credit(m, m)) } else { None };
    let mut b = Battle::with_pool(data.clone(), spec, seed, spec["fieldId"].as_str().unwrap_or("f"), pool);
    let mut ticks = 0u64;
    if boss {
        let mut lp = spec["players"][0]["lpForBoss"].as_f64().unwrap_or(f64::NAN);
        let br = &data.raw["game"]["bossRules"];
        stronghold_rs::teach::play_boss(&mut b, br, spec["round"].as_i64().unwrap(), &mut lp, &mut |_, _| ticks += 1);
    } else {
        let cap = (3700.0 / stronghold_rs::sim::TICK).ceil() as u64;
        while !b.finished && ticks < cap { b.step(); ticks += 1; }
        if !b.finished { b.force_end("timeout"); }
    }
    (ticks, b.digest())
}

fn main() {
    stronghold_rs::host::full_speed();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cases: Vec<Value> = std::io::BufReader::new(std::fs::File::open(&a[1]).expect("cases")).lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(&l).unwrap()).collect();
    let rep: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(1);
    let threads: usize = a.get(3).and_then(|x| x.parse().ok()).unwrap_or(1);
    let n = cases.len() * rep;
    let (next, sum, ticks) = (AtomicUsize::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let used = std::sync::Mutex::new(0.0);
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, || {
                let data = Rc::new(SimData::load(&a[0]));
                for c in cases.iter().take(40) { play(&data, c); }
                stronghold_rs::sampler::register();
                let t0 = cpu();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n { break; }
                    let k = i % cases.len();
                    let (t, d) = play(&data, &cases[k]);
                    ticks.fetch_add(t, Ordering::Relaxed);
                    sum.fetch_add((d as u64).wrapping_mul(2 * k as u64 + 1), Ordering::Relaxed);
                }
                stronghold_rs::sampler::unregister_all();
                *used.lock().unwrap() += cpu() - t0;
            }).unwrap();
        }
    });
    let (u, k) = (*used.lock().unwrap(), ticks.load(Ordering::Relaxed));
    println!("{{\"battles\":{},\"ticks\":{},\"digest\":\"{:016x}\",\"cpu\":{:.3},\"wall\":{:.3},\"us_per_tick\":{:.4}}}", n, k, sum.load(Ordering::Relaxed), u, t.elapsed().as_secs_f64(), 1e6 * u / k as f64);
    stronghold_rs::sampler::finish();
}
