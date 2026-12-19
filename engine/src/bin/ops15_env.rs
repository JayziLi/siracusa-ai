//! ops15_env serve [threads]: the environment for a trainer, games over stdin / stdout (ops15env.rs; the client is rust_env.py).
//! ops15_env net-check <net> <seed0> <games> [threads]: the packed forward of the economy net against the plain one on every
//! decision of real games (SH_TOK=1), and the time of both.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use stronghold_rs::econ::{attn, attn_plain, tokens::{TF, TI}};
use stronghold_rs::env::{run_game, Shared, Step};

fn net_check(a: &[String]) {
    let num = |i: usize, d: usize| a.get(i).map(|s| s.parse().expect("a number")).unwrap_or(d);
    let (net, seed0, games, threads) = (a[0].as_str(), num(1, 190180000) as u32, num(2, 8), num(3, 8));
    let (_, steps) = decisions(net, seed0, games, threads);
    let (fast, plain) = (attn::AttnNet::load(net), attn_plain::AttnNet::load(net));
    let (mut wf, mut wp) = (attn::AttnWork::default(), attn_plain::AttnWork::default());
    let (mut dl, mut dv, mut flips, mut twins, mut k, mut n) = (0f32, 0f32, 0usize, 0usize, 0usize, 0usize);
    let best = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    let mut t = [0f64; 2];
    for pass in 0..3 {
        for s in &steps {
            let tk = s.tok.as_ref().expect("SH_TOK=1 is needed");
            let t0 = Instant::now();
            let (lf, vf) = attn::forward_toks(&fast, &mut wf, tk, &s.cands);
            let t1 = Instant::now();
            let (lp, vp) = attn_plain::forward_toks(&plain, &mut wp, tk, &s.cands);
            let t2 = Instant::now();
            if pass > 0 { t[0] += (t1 - t0).as_secs_f64(); t[1] += (t2 - t1).as_secs_f64(); continue; }
            for (x, y) in lf.iter().zip(&lp) { dl = dl.max((x - y).abs()); }
            dv = dv.max((vf - vp).abs());
            flips += (best(&lf) != best(&lp)) as usize;
            k += s.cands.len();
            n += tk.i.len() / TI;
            // identical candidates must stay exact ties
            for i in 0..lf.len() { for j in 0..i {
                let (a, b) = (&s.cands[i], &s.cands[j]);
                let same = |p: i16, q: i16| p == q || (p >= 0 && q >= 0 && { let (p, q) = (p as usize, q as usize); tk.i[p * TI..(p + 1) * TI] == tk.i[q * TI..(q + 1) * TI] && tk.f[p * TF..(p + 1) * TF] == tk.f[q * TF..(q + 1) * TF] });
                if a.t == b.t && a.a == b.a && a.b == b.b && a.i == b.i && a.y == b.y && a.dy == b.dy && same(tk.ptr[i][0], tk.ptr[j][0]) && same(tk.ptr[i][1], tk.ptr[j][1]) { twins += 1; assert_eq!(lf[i].to_bits(), lf[j].to_bits(), "identical candidates with different scores"); }
            } }
        }
    }
    let m = steps.len().max(1) as f64;
    println!("{{\"decisions\":{},\"tokens\":{:.1},\"cands\":{:.1},\"max_dlogit\":{:.3e},\"max_dvalue\":{:.3e},\"other_choice\":{},\"identical_pairs\":{},\"packed_ms\":{:.4},\"plain_ms\":{:.4}}}",
        steps.len(), n as f64 / m, k as f64 / m, dl, dv, flips, twins, 500.0 * t[0] / m, 500.0 * t[1] / m);
}

/// the decisions of `games` greedy games with more than one candidate
fn decisions(net: &str, seed0: u32, games: usize, threads: usize) -> (Shared, Vec<Step>) {
    let cfg = stronghold_rs::ops15env::cfg(true);
    let sh = Shared::load(Some(net));
    let (next, steps) = (AtomicUsize::new(0), Mutex::new(Vec::<Step>::new()));
    std::thread::scope(|s| { for _ in 0..threads { s.spawn(|| loop {
        let i = next.fetch_add(1, Ordering::SeqCst);
        if i >= games { break; }
        let o = run_game(&sh, &cfg, seed0 + i as u32, None);
        assert!(o.err.is_none(), "{:?}", o.err);
        steps.lock().unwrap().extend(o.steps.into_iter().filter(|s| s.cands.len() > 1));
    }); } });
    (sh, steps.into_inner().unwrap())
}

/// gpu-check <net> [seed0] [games]: every decision of real games on the card and on the processor, bit for bit; then how many the
/// card answers per second to 1, 8, 32, 96 threads
fn gpu_check(a: &[String]) {
    let num = |i: usize, d: usize| a.get(i).map(|s| s.parse().expect("a number")).unwrap_or(d);
    let card = stronghold_rs::gpu::card().expect("OPS15_GPU=1 is needed");
    let (sh, steps) = decisions(&a[0], num(1, 190180000) as u32, num(2, 8), 16);
    let net = sh.attn.as_ref().unwrap();
    let mut w = attn::AttnWork::default();
    let (mut other, mut worst) = (0usize, 0f32);
    let t0 = Instant::now();
    for s in &steps {
        let tk = s.tok.as_ref().expect("SH_TOK=1 is needed");
        let (x, y) = (attn::forward_toks(net, &mut w, tk, &s.cands), attn::on_cpu(net, &mut w, tk, &s.cands));
        let same = x.1.to_bits() == y.1.to_bits() && x.0.iter().zip(&y.0).all(|(a, b)| a.to_bits() == b.to_bits());
        if !same { other += 1; for (a, b) in x.0.iter().zip(&y.0) { worst = worst.max((a - b).abs()); } worst = worst.max((x.1 - y.1).abs()); }
    }
    let mut sum: Vec<i64> = vec![];
    for s in steps.iter().take(400) { attn::forward_toks(net, &mut w, s.tok.as_ref().unwrap(), &s.cands); let m = stronghold_rs::gpu::marks(); sum.resize(m.len(), 0); for (a, b) in sum.iter_mut().zip(&m) { *a += b; } }
    if !sum.is_empty() { let n = steps.len().min(400) as i64; println!("mean cycles per stage {:?}, all {}", sum.iter().map(|x| x / n).collect::<Vec<_>>(), sum.iter().sum::<i64>() / n); }
    println!("{}: {} decisions, {} differ in some bit (largest difference {:.3e}), {:.2}s; launches, requests, not fitting {:?}", card.name(), steps.len(), other, worst, t0.elapsed().as_secs_f64(), card.seen);
    for threads in [1usize, 8, 32, 96, 160] {
        let (next, t0) = (AtomicUsize::new(0), Instant::now());
        let n = steps.len() * if threads == 1 { 1 } else { 6 };
        let launches = card.seen[0].load(Ordering::Relaxed);
        std::thread::scope(|s| { for _ in 0..threads { s.spawn(|| { let mut w = attn::AttnWork::default(); loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n { break; }
            let s = &steps[i % steps.len()];
            std::hint::black_box(attn::forward_toks(net, &mut w, s.tok.as_ref().unwrap(), &s.cands));
        } }); } });
        let t = t0.elapsed().as_secs_f64();
        println!("{:3} threads: {:.0} decisions/s, {:.3} ms each, {:.1} per launch", threads, n as f64 / t, 1e3 * t * threads as f64 / n as f64, n as f64 / (card.seen[0].load(Ordering::Relaxed) - launches) as f64);
    }
    if other > 0 { std::process::exit(1); }
}

/// gpu-gen-check <requests.jsonl> [n]: recorded placement requests on the card and on the processor (layouts and the bits of every
/// step's best value); then how many the card answers per second to 1, 8, 32, 96 threads
fn gpu_gen_check(a: &[String]) {
    let card = stronghold_rs::gpu::card().expect("OPS15_GPU=1 is needed");
    let g = stronghold_rs::gen::rs().expect("ECON_GEN_RS is needed");
    let n = a.get(1).map(|s| s.parse().expect("a number")).unwrap_or(usize::MAX);
    let all: Vec<serde_json::Value> = std::fs::read_to_string(&a[0]).expect("requests").lines().take(n).map(|l| serde_json::from_str(l).expect("a request")).collect();
    let (next, seen) = (AtomicUsize::new(0), Mutex::new((0usize, 0usize, 0usize)));
    std::thread::scope(|s| { for _ in 0..16 { s.spawn(|| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= all.len() { break; }
        if let Some((same, steps)) = g.card_check(&all[i]["state"]) {
            let mut s = seen.lock().unwrap();
            s.0 += 1; s.1 += !same as usize; s.2 += steps;
            if !same && s.1 <= 5 { println!("request {} differs", i); }
        }
    }); } });
    let (n, other, steps) = seen.into_inner().unwrap();
    println!("{}: {} of {} requests decoded on the card, {} differ; {:.2} steps; launches, requests, not fitting {:?}", card.name(), n, all.len(), other, steps as f64 / n.max(1) as f64, card.seen);
    let mut sum: Vec<i64> = vec![];
    for v in all.iter().take(100) { g.respond(v).expect("a reply"); let m = stronghold_rs::gpu::marks(); if m.len() > sum.len() { sum.resize(m.len(), 0); } for (a, b) in sum.iter_mut().zip(&m) { *a += b; } }
    if !sum.is_empty() { println!("cycles per stage, all of 100 requests {:?}, all {}", sum.iter().map(|x| x / 100).collect::<Vec<_>>(), sum.iter().sum::<i64>() / 100); }
    for threads in [1usize, 8, 32, 96] {
        let (next, t0) = (AtomicUsize::new(0), Instant::now());
        let n = all.len().min(if threads == 1 { 300 } else { 4000 });
        std::thread::scope(|s| { for _ in 0..threads { s.spawn(|| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n { break; }
            std::hint::black_box(g.respond(&all[i]).expect("a reply"));
        }); } });
        let t = t0.elapsed().as_secs_f64();
        println!("{:3} threads: {:.0} requests/s, {:.3} ms each", threads, n as f64 / t, 1e3 * t * threads as f64 / n as f64);
    }
    if other > 0 || n == 0 { std::process::exit(1); }
}

/// gen-check <requests.jsonl> [out.jsonl]: the packed placement decoder against the reference one on recorded requests
fn gen_check(a: &[String]) {
    let g = stronghold_rs::gen::rs().expect("ECON_GEN_RS is needed");
    let (mut n, mut differ, mut steps, mut tokens, mut entries, mut t) = (0, 0, 0, 0, 0, [0f64; 2]);
    let mut out = String::new();
    for l in std::fs::read_to_string(&a[0]).expect("requests").lines() {
        let v: serde_json::Value = serde_json::from_str(l).expect("a request");
        let Some((x, y, s, sec)) = g.check(&v["state"]) else { continue };
        n += 1; steps += s.steps; tokens += s.tokens; entries += s.entries;
        for i in 0..2 { t[i] += sec[i]; }
        if x != y { differ += 1; }
        let plan = g.respond(&v).expect("a reply")["plan"].take();
        out += &format!("{}\n", serde_json::json!({ "plan": plan, "lead": s.lead, "same": x == y }));
    }
    if let Some(p) = a.get(1) { std::fs::write(p, out).expect("output"); }
    let (m, k) = (n.max(1) as f64, steps.max(1) as f64);
    println!("{{\"requests\":{},\"other_layout\":{},\"steps\":{:.2},\"tokens\":{:.1},\"entries\":{:.0},\"plain_ms\":{:.3},\"packed_ms\":{:.3}}}", n, differ, k / m, tokens as f64 / k, entries as f64 / k, 1e3 * t[0] / m, 1e3 * t[1] / m);
}

fn main() {
    stronghold_rs::host::full_speed();
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("net-check") if a.len() > 1 => net_check(&a[1..]),
        Some("gen-check") if a.len() > 1 => gen_check(&a[1..]),
        Some("gpu-check") if a.len() > 1 => gpu_check(&a[1..]),
        Some("gpu-gen-check") if a.len() > 1 => gpu_gen_check(&a[1..]),
        Some("serve") => if let Err(e) = stronghold_rs::ops15env::serve(a.get(1).map(|s| s.parse().expect("threads")).unwrap_or(32)) {
            println!("{}", serde_json::json!({ "op": "error", "why": e, "bytes": 0 }));
            stronghold_rs::host::leave(1);
        },
        Some("gpu-probe") => stronghold_rs::gpu::probe().expect("gpu"),
        _ => { eprintln!("usage: ops15_env serve [threads] | net-check <net> [seed0] [games] [threads] | gen-check <requests.jsonl> [out.jsonl] | gpu-check <net> [seed0] [games] | gpu-gen-check <requests.jsonl> [n]"); std::process::exit(2); }
    }
}
