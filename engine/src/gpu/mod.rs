//! The networks on the graphics card: the same numbers as on the processor (gpu/kernel.cu), so where a forward ran can never
//! be seen in a game. `OPS15_GPU=1` switches it on; without it nothing here is touched.
//!
//! A game thread writes its request into its own slot of page-locked memory and sleeps. One dispatcher thread launches what has
//! come in, one block per request, and wakes the threads whose reply is there. A launch takes microseconds, so there is no
//! waiting for a fuller batch; more games than cores keep both sides busy.
pub mod cuda;

use crate::econ::{cands::Cand, nnk, tokens::{Toks, TF, TI}};
use cuda::{Dev, Gpu, Ptr};
use std::sync::{atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*}, Mutex, OnceLock};
use std::{thread::Thread, time::{Duration, Instant}};

/// threads of a block; slots (game threads that can ask); bytes of a slot's request, reply and workspace; kernels at a time
const T: u32 = 384;
/// OPS15_GPU_SLOTS; ops15env::serve asks for as many as it has threads
fn slots() -> usize { number("OPS15_GPU_SLOTS", 192).clamp(1, 1024) as usize }
fn number(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
#[link(name = "kernel32")]
extern "system" { fn GetCurrentThread() -> isize; fn SetThreadPriority(thread: isize, priority: i32) -> i32; }
const IN: usize = 512 << 10;
const OUT: usize = 8 << 10;
const WS: usize = 4 << 20;
const LAUNCH: usize = 128;
const STREAMS: usize = 32;
/// the economy net the kernel is built for: width, heads, layers, its dyn features
pub const ECONOMY: [usize; 4] = [128, 4, 3, 92];
/// the placement net the kernel is built for: width, heads, layers, the place head's width; floats of a request's rows
pub const PLACE: [usize; 4] = [192, 6, 4, 96];
pub const PLACE_ROWS: [usize; 4] = [48, 196, 464, 8];

// kernel.cu's structures
#[repr(C)] #[derive(Clone, Copy)] pub struct Mat { w: Dev, b: Dev, i: i32, o: i32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Norm { g: Dev, b: Dev }
#[repr(C)] #[derive(Clone, Copy)] pub struct Enc { pub ln1: Norm, pub qkv: Mat, pub out: Mat, pub ln2: Norm, pub f1: Mat, pub f2: Mat }
#[repr(C)] #[derive(Clone, Copy)] pub struct Economy { pub emb: Dev, pub temb: Dev, pub ta: Dev, pub tb: Dev, pub tc: Dev, pub ctemb: Dev, pub yemb: Dev, pub fproj: [Mat; 5], pub layers: [Enc; 3], pub ln: Norm,
    pub v1: Mat, pub v2: Mat, pub ldyn: Mat, pub q1: Mat, pub q2: Mat, pub qln: Norm, pub xq: Mat, pub xkv: Mat, pub xout: Mat, pub oln: Norm, pub o1: Mat, pub o2: Mat }
#[repr(C)] #[derive(Clone, Copy)] pub struct Place { pub piece: [Mat; 2], pub tile: [Mat; 2], pub glob: [Mat; 2], pub layers: [Enc; PLACE[2]], pub norm: Norm, pub head: [Mat; 2],
    pub pu: Mat, pub tv: Mat, pub gg: Mat, pub fr: Mat, pub bh: Mat, pub gc: Mat, pub ph_ln: Norm, pub ph2: Mat, pub ph4: Mat, pub typ: Dev, pub demb: Dev, pub dd: Dev }
#[repr(C)] pub struct PlaceHead { ticket: u32, sn: u32, nt: u32, pn: u32, pub prio: u32, pad: [u32; 3], pub at: [i8; 24], pub dir: [u8; 24], pub slot: [u8; 24], spare: [u8; 24], pub on: [u8; 128] }
#[repr(C)] struct Where { net: Dev, input: Dev, output: Dev, flag: Dev, ws: Dev, sizes: [u64; 3], slots: [u16; LAUNCH] }

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind { Economy, Place }
/// a turn at the card: launches as they come; none any more, the last ones run; the card is somebody else's
#[derive(Clone, Copy, PartialEq)]
enum Turn { Open, Last, Rest }
#[derive(Clone, Copy)]
struct Job { kind: Kind, net: Dev, slot: u16, ticket: u32, at: Instant }

pub struct Card { g: Gpu, kernels: [Ptr; 2], input: (*mut u8, Dev), output: (*mut u8, Dev), flags: (*mut u8, Dev), ws: Dev,
    queue: Mutex<Vec<Job>>, free: Mutex<Vec<u16>>, who: Vec<Mutex<Option<Thread>>>, dispatcher: OnceLock<Thread>, asleep: AtomicBool, fault: OnceLock<String>,
    /// launches, requests, requests that did not fit a slot
    pub seen: [AtomicU64; 3],
    /// µs that the launches took until their last answer, µs that the requests waited, per kind (economy, place); requests per kind
    pub time: [[AtomicU64; 3]; 2],
    /// OPS15_GPU_REST now, in µs; turns taken
    pub rest: AtomicU64, pub turns: AtomicU64,
    /// the stream of the nets' uploads; device memory of nets that are gone, for the next ones (freeing it would wait for all that the
    /// process has queued on the card)
    side: Ptr, spare: Mutex<Vec<(usize, Dev)>>,
    /// figures (stats.rs): per kind (economy, place) µs before the launch, from the launch to the answer, from the answer to the thread,
    /// and answers that a thread saw before the dispatcher; launch calls: how many, µs in them, those of 200 µs or more and their µs,
    /// those of 2 ms or more, the longest; µs with requests waiting and every stream busy, busy streams × µs, µs of all passes
    pub split: [[AtomicU64; 4]; 2], pub calls: [AtomicU64; 6], pub full: [AtomicU64; 3], seen_at: Vec<AtomicU64>, base: Instant }
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

/// the card of this process; None: OPS15_GPU is not 1. A card that is asked for and cannot be used is an error
static CARD: OnceLock<Option<&'static Card>> = OnceLock::new();
pub fn card() -> Option<&'static Card> {
    *CARD.get_or_init(|| std::env::var("OPS15_GPU").is_ok_and(|v| v == "1").then(|| Card::open().unwrap_or_else(|e| panic!("OPS15_GPU=1: {}", e))))
}

/// the card if it is open already: the figures must not open it
pub fn opened() -> Option<&'static Card> { CARD.get().copied().flatten() }

/// OPS15_GPU_MARKS=1: the kernels note the cycles of their stages, and marks reads those of this thread's last request
fn marks_on() -> bool { std::env::var("OPS15_GPU_MARKS").is_ok_and(|v| v == "1") }
pub fn marks() -> Vec<i64> {
    SEAT.with(|s| s.borrow().as_ref().filter(|_| marks_on()).map(|s| unsafe { let p = s.output().add(4096) as *const i64; (1..=(*p).clamp(0, 500)).map(|i| *p.add(i as usize)).collect() }).unwrap_or_default())
}

/// the kernel's machine code, from OPS15_GPU_CACHE if it was built before
fn cubin(arch: (i32, i32)) -> Result<Vec<u8>, String> {
    // OPS15_GPU_SOURCE: another text of the kernels (trying out a change without building the engine)
    let src = match std::env::var("OPS15_GPU_SOURCE") { Ok(f) if !f.is_empty() => std::fs::read_to_string(&f).map_err(|e| format!("{}: {}", f, e))?, _ => include_str!("kernel.cu").to_string() };
    let src = src.as_str();
    let mut opt: Vec<String> = ["--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false", "--restrict"].map(String::from).to_vec();
    let mut def = |k: &str, v: String| opt.push(format!("-D{}={}", k, v));
    let hex = |x: f32| format!("0x{:08x}u", x.to_bits());
    def("TEAM", T.to_string()); def("LAUNCH", LAUNCH.to_string()); def("ED", ECONOMY[0].to_string()); def("EH", ECONOMY[1].to_string());
    for (k, v) in ["PD", "PHEADS", "PL", "PH"].iter().zip(PLACE) { def(k, v.to_string()); }
    def("EXP_LO", hex(nnk::EXP_LO)); def("EXP_N", hex(nnk::EXP_N)); def("EXP_L1", hex(nnk::EXP_L[0])); def("EXP_L2", hex(nnk::EXP_L[1]));
    for (i, x) in nnk::EXP_P.iter().enumerate() { def(&format!("EXP_{}", i), hex(*x)); }
    def("GELU_S", hex(nnk::GELU_S)); def("GELU_P", hex(nnk::GELU_P)); def("NORM_EPS", hex(nnk::NORM_EPS));
    for (i, x) in nnk::GELU_A.iter().enumerate() { def(&format!("GELU_{}", i + 1), hex(*x)); }
    def("HEAD_SCALE", hex(1.0 / 32f32.sqrt()));
    if marks_on() { opt.push("-DMARKS".into()); }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in src.bytes().chain(opt.join(" ").bytes()).chain(format!("{:?}", arch).bytes()) { h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3); }
    let file = std::env::var("OPS15_GPU_CACHE").ok().filter(|s| !s.is_empty()).map(|d| std::path::Path::new(&d).join(format!("kernel-{:016x}.cubin", h)));
    if let Some(b) = file.as_ref().and_then(|f| std::fs::read(f).ok()) { return Ok(b); }
    let b = cuda::compile(&std::env::var("OPS15_NVRTC").map_err(|_| "OPS15_NVRTC (the path of nvrtc64_120_0.dll) is needed")?, src, arch, &opt)?;
    if let Some(f) = file {
        let t = f.with_extension(format!("{}", std::process::id()));
        let _ = std::fs::create_dir_all(f.parent().unwrap()).and_then(|_| std::fs::write(&t, &b)).and_then(|_| std::fs::rename(&t, &f));
    }
    Ok(b)
}

impl Card {
    fn open() -> Result<&'static Card, String> {
        // one hardware queue per stream (8 by default: kernels of streams that share one wait for each other)
        std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", STREAMS.to_string());
        let g = Gpu::open()?;
        g.enter()?;
        let m = g.module(&cubin(g.arch)?)?;
        // in the order of Kind
        let mut kernels = [std::ptr::null_mut(); 2];
        for (k, name) in kernels.iter_mut().zip(["economy", "place"]) {
            *k = g.function(m, name)?;
            let [most, shared, registers] = g.limits(*k);
            if marks_on() { eprintln!("kernel {}: {} registers, {} bytes shared, at most {} threads", name, registers, shared, most); }
            if most < T as i32 { return Err(format!("the kernel {}: its blocks hold {} threads ({} registers each), {} are needed", name, most, registers, T)); }
        }
        let n = slots();
        let (input, output, flags, ws) = (g.pinned(n * IN, false)?, g.pinned(n * OUT, false)?, g.pinned(n * 64, false)?, g.alloc(n * WS)?);
        unsafe { std::ptr::write_bytes(flags.0, 0, n * 64); }
        let side = g.stream(0)?;
        let c: &'static Card = Box::leak(Box::new(Card { g, kernels, input, output, flags, ws, queue: Default::default(), free: Mutex::new((0..n as u16).rev().collect()),
            who: (0..n).map(|_| Mutex::new(None)).collect(), dispatcher: OnceLock::new(), asleep: AtomicBool::new(false), fault: OnceLock::new(), seen: Default::default(), time: Default::default(), rest: AtomicU64::new(0), turns: AtomicU64::new(0), side, spare: Default::default(),
            split: Default::default(), calls: Default::default(), full: Default::default(), seen_at: (0..n).map(|_| AtomicU64::new(0)).collect(), base: Instant::now() }));
        let t = std::thread::Builder::new().name("gpu".into()).spawn(move || if let Err(e) = c.dispatch() {
            let _ = c.fault.set(e);
            for w in &c.who { if let Some(t) = &*w.lock().unwrap() { t.unpark(); } }
        }).map_err(|e| e.to_string())?;
        let _ = c.dispatcher.set(t.thread().clone());
        Ok(c)
    }
    pub fn name(&self) -> String { format!("{}, {} cores", self.g.name, self.g.cores) }
    fn flag(&self, slot: u16) -> &AtomicU32 { unsafe { &*(self.flags.0.add(slot as usize * 64) as *const AtomicU32) } }

    /// launches, requests and how long they took, in words
    pub fn figures(&self) -> String {
        let n = |x: &AtomicU64| x.load(Relaxed) as f64;
        let of = |k: usize| { let [a, b, c] = &self.time[k]; format!("{} requests, {:.0} us each", n(c), n(b) / n(c).max(1.0)) };
        format!("{} turns, {} launches of {:.1} requests, {:.0} us each; economy: {}; place: {}; {} not on the card", n(&self.turns), n(&self.seen[0]), n(&self.seen[1]) / n(&self.seen[0]).max(1.0),
            (n(&self.time[0][0]) + n(&self.time[1][0])) / n(&self.seen[0]).max(1.0), of(0), of(1), n(&self.seen[2]))
    }
    /// the figures as numbers (stats.rs)
    pub fn raw(&self) -> serde_json::Value {
        let v = |x: &[AtomicU64]| x.iter().map(|a| a.load(Relaxed)).collect::<Vec<u64>>();
        serde_json::json!({ "seen": v(&self.seen), "econ": [v(&self.time[0]), v(&self.split[0])], "place": [v(&self.time[1]), v(&self.split[1])], "calls": v(&self.calls), "full": v(&self.full) })
    }
    /// where the requests' time goes, in words
    pub fn split_words(&self) -> String {
        let n = |x: &AtomicU64| x.load(Relaxed) as f64;
        let k = |i: usize| { let c = n(&self.time[i][2]).max(1.0); let s = &self.split[i]; format!("before the launch {:.0}, launch to answer {:.0}, answer to thread {:.0} us each ({} early)", n(&s[0]) / c, n(&s[1]) / c, n(&s[2]) / c, n(&s[3])) };
        let (c, p) = (&self.calls, n(&self.full[2]).max(1.0));
        format!("economy: {}; place: {}; launch calls {:.1} us each, {} of 200 us or more ({:.0} ms in all), {} of 2 ms or more, the longest {} us; every stream busy while requests wait {:.1}% of the time, {:.1} streams busy on average",
            k(0), k(1), n(&c[1]) / n(&c[0]).max(1.0), n(&c[2]), n(&c[3]) / 1e3, n(&c[4]), n(&c[5]), 100.0 * n(&self.full[0]) / p, n(&self.full[1]) / p)
    }
    fn dispatch(&self) -> Result<(), String> {
        self.g.enter()?;
        // the game threads keep every core busy: who feeds them must not stand in their queue
        unsafe { SetThreadPriority(GetCurrentThread(), number("OPS15_GPU_TOP", 2) as i32); }
        // OPS15_GPU_GATHER: at least so many µs from one burst of launches to the next. A card that another process uses too changes
        // hands when nothing is queued: small launches without a pause would hold it all the time and fill a tenth of it
        let gather = Duration::from_micros(number("OPS15_GPU_GATHER", 0));
        let mut burst = Instant::now();
        // OPS15_GPU_REST: turns at the card instead. A placement runs for 6 ms on one block, and one after the other they would never
        // leave the card to anybody else. In a turn the placements go out together at its start, the economy's requests as they come
        // until those are back; then nothing for so many µs, which the other process has to itself
        self.rest.store(number("OPS15_GPU_REST", 0), Relaxed);
        let (start, least) = (Duration::from_micros(number("OPS15_GPU_START", 500)), Duration::from_micros(number("OPS15_GPU_TURN", 2000)));
        let mut turn_of = Turn::Open;
        let mut since = Instant::now();
        // OPS15_GPU_PRIORITY: of the streams among all of this process; -5 is the highest
        let first = std::env::var("OPS15_GPU_PRIORITY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let streams = (0..STREAMS).map(|_| self.g.stream(first)).collect::<Result<Vec<_>, _>>()?;
        let mut out: Vec<(Vec<(u16, u32, Instant)>, Instant, Kind)> = streams.iter().map(|_| (vec![], Instant::now(), Kind::Economy)).collect();
        let mut wait: Vec<Job> = vec![];
        let (mut idle, mut turn) = (0u32, 0u32);
        // the passes' figures (stats.rs), added up here and handed over now and then: ns with requests waiting and every stream busy,
        // busy streams × ns, ns of all passes
        let (mut mark, mut was, mut stuck, mut acc) = (Instant::now(), 0u64, false, [0u64; 3]);
        loop {
            let pass = Instant::now();
            let dt = pass.saturating_duration_since(mark).as_nanos() as u64;
            mark = pass;
            if stuck { acc[0] += dt; }
            acc[1] += was * dt;
            acc[2] += dt;
            wait.append(&mut self.queue.lock().unwrap());
            let mut busy = false;
            for (o, at, kind) in out.iter_mut() {
                if o.is_empty() { continue; }
                let time = &self.time[*kind as usize];
                let (split, launched) = (&self.split[*kind as usize], *at);
                o.retain(|&(s, t, asked)| {
                    let there = self.flag(s).load(Acquire) == t;
                    if there {
                        let now = Instant::now();
                        self.seen_at[s as usize].store(now.saturating_duration_since(self.base).as_nanos() as u64, Release);
                        if let Some(w) = &*self.who[s as usize].lock().unwrap() { w.unpark(); }
                        time[1].fetch_add(now.saturating_duration_since(asked).as_micros() as u64, Relaxed);
                        time[2].fetch_add(1, Relaxed);
                        split[1].fetch_add(now.saturating_duration_since(launched).as_micros() as u64, Relaxed);
                    }
                    !there
                });
                if o.is_empty() { time[0].fetch_add(at.elapsed().as_micros() as u64, Relaxed); }
                busy |= !o.is_empty();
            }
            busy |= !wait.is_empty();
            let now = gather.is_zero() || (!wait.is_empty() && burst.elapsed() >= gather);
            if now && !gather.is_zero() { burst = Instant::now(); }
            let rest = Duration::from_micros(self.rest.load(Relaxed));
            let placements = rest.is_zero() || {
                let there = |k: Option<Kind>| out.iter().any(|o| !o.0.is_empty() && k.is_none_or(|k| o.2 == k));
                match turn_of {
                    Turn::Open => if since.elapsed() >= least && !there(Some(Kind::Place)) { turn_of = Turn::Last; },
                    Turn::Last => if !there(None) { turn_of = Turn::Rest; since = Instant::now(); },
                    Turn::Rest => if since.elapsed() >= rest && !wait.is_empty() { turn_of = Turn::Open; since = Instant::now(); self.turns.fetch_add(1, Relaxed); },
                }
                turn_of == Turn::Open && since.elapsed() < start
            };
            let now = now && (rest.is_zero() || turn_of == Turn::Open);
            while let Some(&Job { kind, net, .. }) = wait.iter().find(|j| now && (placements || j.kind == Kind::Economy)) {
                let Some(i) = out.iter().position(|o| o.0.is_empty()) else { break };
                let mut w = Where { net, input: self.input.1, output: self.output.1, flag: self.flags.1, ws: self.ws, sizes: [IN as u64, OUT as u64, WS as u64], slots: [0; LAUNCH] };
                let o = &mut out[i];
                wait.retain(|j| { let mine = j.kind == kind && j.net == net && o.0.len() < LAUNCH; if mine { w.slots[o.0.len()] = j.slot; o.0.push((j.slot, j.ticket, j.at)); } !mine });
                let c0 = Instant::now();
                self.g.launch(self.kernels[kind as usize], o.0.len() as u32, T, streams[i], &w)?;
                (o.1, o.2) = (Instant::now(), kind);
                let call = o.1.saturating_duration_since(c0).as_micros() as u64;
                self.split[kind as usize][0].fetch_add(o.0.iter().map(|&(_, _, asked)| c0.saturating_duration_since(asked).as_micros() as u64).sum::<u64>(), Relaxed);
                let c = &self.calls;
                c[0].fetch_add(1, Relaxed);
                c[1].fetch_add(call, Relaxed);
                if call >= 200 { c[2].fetch_add(1, Relaxed); c[3].fetch_add(call, Relaxed); }
                if call >= 2000 { c[4].fetch_add(1, Relaxed); }
                c[5].fetch_max(call, Relaxed);
                self.seen[0].fetch_add(1, Relaxed);
                self.seen[1].fetch_add(o.0.len() as u64, Relaxed);
                busy = true;
            }
            was = out.iter().filter(|o| !o.0.is_empty()).count() as u64;
            stuck = !wait.is_empty() && was == STREAMS as u64;
            if turn % 1024 == 0 || !busy { for (a, b) in self.full.iter().zip(acc.iter_mut()) { a.fetch_add(*b / 1000, Relaxed); *b %= 1000; } }
            turn = turn.wrapping_add(1);
            if busy {
                idle = 0;
                // a kernel that died or hangs answers only here
                if turn % 4096 == 0 { for (i, o) in out.iter().enumerate() { if !o.0.is_empty() { self.g.done(streams[i])?; if o.1.elapsed().as_secs() > 20 { return Err("a kernel has not answered for 20 s".into()); } } } }
                std::hint::spin_loop();
            } else if idle < 20_000 { idle += 1; std::hint::spin_loop(); } else {
                self.asleep.store(true, SeqCst);
                if self.queue.lock().unwrap().is_empty() { std::thread::park_timeout(std::time::Duration::from_millis(50)); }
                self.asleep.store(false, SeqCst);
            }
        }
    }
    /// the request in this thread's slot is written: have it answered
    fn ask(&self, j: Job) {
        self.queue.lock().unwrap().push(j);
        if self.asleep.load(SeqCst) { if let Some(d) = self.dispatcher.get() { d.unpark(); } }
        while self.flag(j.slot).load(Acquire) != j.ticket {
            if let Some(e) = self.fault.get() { panic!("gpu: {}", e); }
            std::thread::park();
        }
        let ns = |t: Instant| t.saturating_duration_since(self.base).as_nanos() as u64;
        let (seen, now, asked, s) = (self.seen_at[j.slot as usize].load(Acquire), ns(Instant::now()), ns(j.at), &self.split[j.kind as usize]);
        if seen >= asked && now >= seen { s[2].fetch_add((now - seen) / 1000, Relaxed); } else { s[3].fetch_add(1, Relaxed); }
    }
}

/// a game thread's place at the card
struct Seat { card: &'static Card, slot: u16, ticket: u32, f: Vec<f32> }
impl Drop for Seat { fn drop(&mut self) { *self.card.who[self.slot as usize].lock().unwrap() = None; self.card.free.lock().unwrap().push(self.slot); } }
thread_local! { static SEAT: std::cell::RefCell<Option<Seat>> = const { std::cell::RefCell::new(None) }; }
impl Seat {
    fn with<R>(card: &'static Card, f: impl FnOnce(&mut Seat) -> R) -> Option<R> {
        SEAT.with(|s| {
            let mut s = s.borrow_mut();
            if s.is_none() {
                let slot = card.free.lock().unwrap().pop()?;
                *card.who[slot as usize].lock().unwrap() = Some(std::thread::current());
                let ticket = card.flag(slot).load(Acquire);
                *s = Some(Seat { card, slot, ticket, f: vec![] });
            }
            s.as_mut().map(f)
        })
    }
    fn input(&self) -> *mut u8 { unsafe { self.card.input.0.add(self.slot as usize * IN) } }
    fn output(&self) -> *const u8 { unsafe { self.card.output.0.add(self.slot as usize * OUT) } }
}

/// device memory under construction: the arrays of a net, its structure in front
pub struct Blob { card: &'static Card, base: Dev, b: Vec<u8>, room: usize }
impl Blob {
    /// `head` bytes are kept for the structure
    pub fn new(card: &'static Card, head: usize, room: usize) -> Result<Blob, String> {
        card.g.enter()?;
        let old = { let mut s = card.spare.lock().unwrap(); s.iter().position(|x| x.0 == room).map(|i| s.swap_remove(i).1) };
        Ok(Blob { card, base: match old { Some(p) => p, None => card.g.alloc(room)? }, b: vec![0; head.next_multiple_of(256)], room })
    }
    pub fn put(&mut self, v: &[f32]) -> Dev {
        let at = self.b.len();
        for x in v { self.b.extend_from_slice(&x.to_le_bytes()); }
        self.b.resize(self.b.len().next_multiple_of(256), 0);
        self.base + at as u64
    }
    pub fn mat(&mut self, m: &nnk::Mat) -> Mat { let (w, b, o) = m.table(); Mat { w: self.put(&w), b: self.put(&b), i: m.i as i32, o: o as i32 } }
    pub fn norm(&mut self, n: &nnk::Norm) -> Norm { Norm { g: self.put(&n.g), b: self.put(&n.b) } }
    pub fn layer(&mut self, l: &nnk::EncLayer) -> Enc { Enc { ln1: self.norm(&l.ln1), qkv: self.mat(&l.qkv), out: self.mat(&l.out), ln2: self.norm(&l.ln2), f1: self.mat(&l.f1), f2: self.mat(&l.f2) } }
    fn finish<H>(mut self, head: &H) -> Result<Held, String> {
        let h = unsafe { std::slice::from_raw_parts(head as *const H as *const u8, std::mem::size_of::<H>()) };
        self.b[..h.len()].copy_from_slice(h);
        let held = Held { card: self.card, at: self.base, room: self.room };
        if self.b.len() > self.room { return Err(format!("a net of {} bytes, {} were kept", self.b.len(), self.room)); }
        self.card.g.upload(self.base, &self.b, self.card.side)?;
        Ok(held)
    }
}
/// a net's device memory
struct Held { card: &'static Card, at: Dev, room: usize }
impl Drop for Held { fn drop(&mut self) { self.card.spare.lock().unwrap().push((self.room, self.at)); } }

/// an economy net on the card
pub struct EconomyNet { mem: Held, off: [[i32; TI]; 5] }
impl EconomyNet {
    pub fn new(b: Blob, head: &Economy, off: [[i32; TI]; 5]) -> Result<EconomyNet, String> { Ok(EconomyNet { mem: b.finish(head)?, off }) }
    /// attn.rs forward; None: the request is larger than a slot, or there are more threads than slots
    pub fn forward(&self, tk: &Toks, cands: &[Cand]) -> Option<(Vec<f32>, f32)> {
        let (n, k) = (tk.i.len() / TI, cands.len());
        let (ns, ks) = (n.next_multiple_of(4), k.next_multiple_of(4));
        let small = (n * 13 + k * 7).next_multiple_of(8);
        let bytes = 16 + small * 2 + (TF * ns + ECONOMY[3] * ks) * 4;
        // kernel.cu economy_block: the request, x and h; then a layer's room or the candidates'
        let (d, h) = (ECONOMY[0], ECONOMY[1]);
        let ws = bytes.next_multiple_of(64) + 4 * (2 * d * ns + (4 * d * ns + h * ns * ns + 4 * d * ns).max(8 * d * ks + 2 * d * ns + h * ns * ks).max((2 * d + 1 + 256 + 4) * 4));
        let card = self.mem.card;
        if bytes > IN || ws > WS || (k + 1) * 4 > 4096 || n == 0 || k == 0 { card.seen[2].fetch_add(1, Relaxed); return None; }
        Seat::with(card, |s| {
            s.ticket = s.ticket.wrapping_add(1).max(1);
            let p = s.input();
            unsafe {
                std::ptr::write(p as *mut [u32; 4], [s.ticket, n as u32, k as u32, 0]);
                let ids = std::slice::from_raw_parts_mut(p.add(16) as *mut u16, small);
                for (t, r) in ids.chunks_exact_mut(13).take(n).enumerate() {
                    let i = &tk.i[t * TI..(t + 1) * TI];
                    let ty = (i[0] as usize).min(4);
                    r[0] = ty as u16;
                    for c in 0..TI { let (o, v) = (self.off[ty][c], i[c]); r[1 + c] = if o >= 0 && v > 0 { (o + v as i32) as u16 } else { 0 }; }
                }
                for (r, (c, q)) in ids[n * 13..].chunks_exact_mut(7).zip(cands.iter().zip(&tk.ptr)) { r.copy_from_slice(&[c.a, c.b, c.i, c.t as u16, c.y as u16, q[0] as u16, q[1] as u16]); }
                let f = std::slice::from_raw_parts_mut(p.add(16 + small * 2) as *mut f32, TF * ns + ECONOMY[3] * ks);
                let (f, dy) = f.split_at_mut(TF * ns);
                let t = nnk::room(&mut s.f, (n * TF).max(ECONOMY[3]));
                nnk::symlog16(&tk.f[..n * TF], &mut t[..n * TF]);
                for (r, x) in t[..n * TF].chunks_exact(TF).enumerate() { for (j, v) in x.iter().enumerate() { f[j * ns + r] = *v; } }
                for (r, c) in cands.iter().enumerate() {
                    nnk::symlog16(&c.dy[..ECONOMY[3]], &mut t[..ECONOMY[3]]);
                    for (j, v) in t[..ECONOMY[3]].iter().enumerate() { dy[j * ks + r] = *v; }
                }
            }
            card.ask(Job { kind: Kind::Economy, net: self.mem.at, slot: s.slot, ticket: s.ticket, at: Instant::now() });
            let y = unsafe { std::slice::from_raw_parts(s.output() as *const f32, k + 1) };
            (y[..k].to_vec(), y[k])
        }).or_else(|| { card.seen[2].fetch_add(1, Relaxed); None })
    }
}

/// a placement request under construction, in the slot's memory (kernel.cu PlaceHead and what follows it)
pub struct PlaceAsk<'a> { pub head: &'a mut PlaceHead, pub near: &'a mut [u32], pub open: &'a mut [u32], pub fit: &'a mut [u32],
    pub tiles: &'a mut [f32], pub pieces: &'a mut [f32], pub glob: &'a mut [f32], pub geo: &'a mut [f32] }
/// the placement net on the card
pub struct PlaceNet { mem: Held }
impl PlaceNet {
    pub fn new(b: Blob, head: &Place) -> Result<PlaceNet, String> { Ok(PlaceNet { mem: b.finish(head)? }) }
    /// placenet.rs greedy_in: (tile, facing) per slot and the value of each step's choice, the request written by `fill`.
    /// `entries`: at most so many legal (piece, tile, facing) in a step. None: as for EconomyNet::forward
    pub fn decode(&self, sn: usize, nt: usize, pn: usize, entries: usize, fill: impl FnOnce(PlaceAsk)) -> Option<(Vec<(i32, i32)>, Vec<u32>)> {
        let card = self.mem.card;
        let [d, heads, _, dh] = PLACE;
        let [tile, piece, glob, geo] = PLACE_ROWS;
        let w = nt.div_ceil(8);
        let words = (nt * 4 + w + pn * w).next_multiple_of(4);
        let floats = [nt * tile, sn * piece, glob, pn * nt * 4 * geo];
        let bytes = std::mem::size_of::<PlaceHead>() + 4 * (words + floats.iter().sum::<usize>());
        // kernel.cu place_block: the request, x0, x, h, tv; then the rows to embed, a layer's room or the heads'
        let up = |n: usize| n.next_multiple_of(4);
        let (ns, s4, t4, p4, e4) = (up(1 + sn + nt), up(sn + 1), up(nt), up(pn), up(entries));
        let embed = (piece + 2 * d) * up(sn) + (tile + 2 * d + dh) * t4 + (glob + 2 * d) * 4;
        let layer = 8 * d * ns + heads * ns * ns;
        let heads = (3 * d + 4 + dh) * p4 + dh * 4 + 2 * dh * s4 + (2 * dh + 5) * e4;
        let ws = bytes.next_multiple_of(64) + 4 * (3 * d * ns + nt * dh + embed.max(layer).max(heads));
        if bytes > IN || ws > WS || sn > 24 || nt > 127 || pn == 0 || nt == 0 { card.seen[2].fetch_add(1, Relaxed); return None; }
        Seat::with(card, |s| {
            s.ticket = s.ticket.wrapping_add(1).max(1);
            unsafe {
                let p = s.input();
                let head = &mut *(p as *mut PlaceHead);
                (head.ticket, head.sn, head.nt, head.pn) = (s.ticket, sn as u32, nt as u32, pn as u32);
                let u = std::slice::from_raw_parts_mut(p.add(std::mem::size_of::<PlaceHead>()) as *mut u32, words);
                let f = std::slice::from_raw_parts_mut((u.as_mut_ptr() as *mut f32).add(words), floats.iter().sum());
                let (near, u) = u.split_at_mut(nt * 4);
                let (open, fit) = u.split_at_mut(w);
                let (tiles, f) = f.split_at_mut(floats[0]);
                let (pieces, f) = f.split_at_mut(floats[1]);
                let (glob, geo) = f.split_at_mut(floats[2]);
                fill(PlaceAsk { head, near, open, fit, tiles, pieces, glob, geo });
            }
            card.ask(Job { kind: Kind::Place, net: self.mem.at, slot: s.slot, ticket: s.ticket, at: Instant::now() });
            let y = unsafe { std::slice::from_raw_parts(s.output() as *const u32, 73) };
            ((0..sn).map(|i| (y[1 + i] as i32, y[25 + i] as i32)).collect(), y[49..49 + y[0] as usize].to_vec())
        }).or_else(|| { card.seen[2].fetch_add(1, Relaxed); None })
    }
}

/// how long a launch takes here: `ops15_env gpu-probe`
pub fn probe() -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let g = cuda::Gpu::open()?;
    let open = t0.elapsed().as_secs_f64();
    let src = r#"
struct A { int* out; unsigned long long n; };
extern "C" __global__ void work(A a) {
    int* out = a.out; unsigned long long n = a.n;
    float x = blockIdx.x * 1e-3f + threadIdx.x;
    for (int i = 0; i < (int)n; i++) x = fmaf(x, 0.999f, 1e-3f);
    __syncthreads();
    if (threadIdx.x == 0) { out[blockIdx.x * 2] = (int)x; __threadfence_system(); out[blockIdx.x * 2 + 1] += 1; }
}"#;
    let t0 = std::time::Instant::now();
    let cubin = cuda::compile(&std::env::var("OPS15_NVRTC").map_err(|_| "OPS15_NVRTC (nvrtc64_120_0.dll) is needed")?, src, g.arch, &["--fmad=false".into()])?;
    let compile = t0.elapsed().as_secs_f64();
    let m = g.module(&cubin)?;
    let f = g.function(m, "work")?;
    let (h, d) = g.pinned(65536, false)?;
    let streams = [g.stream(0)?, g.stream(0)?, g.stream(0)?];
    println!("{} arch {:?} cores {} open {:.2}s compile {:.2}s free {:?} MB", g.name, g.arch, g.cores, open, compile, g.memory().0 >> 20);
    let flag = |b: usize| unsafe { std::ptr::read_volatile((h as *const i32).add(b * 2 + 1)) };
    for blocks in [1u32, 16, 170, 512] { for n in [1u64, 100_000] {
        let (mut call, mut first, mut last, mut quiet) = (vec![], vec![], vec![], vec![]);
        for i in 0..400 {
            let s = streams[i % 3];
            let want = flag(0) + 1;
            let t = std::time::Instant::now();
            g.launch(f, blocks, 128, s, &(d, n))?;
            call.push(t.elapsed().as_secs_f64() * 1e6);
            while flag(0) < want { g.done(s)?; std::hint::spin_loop(); }
            first.push(t.elapsed().as_secs_f64() * 1e6);
            while !g.done(s)? { std::hint::spin_loop(); }
            last.push(t.elapsed().as_secs_f64() * 1e6);
        }
        // the same without asking the driver: does the launch leave by itself?
        for _ in 0..50 {
            let want = flag(0) + 1;
            let t = std::time::Instant::now();
            g.launch(f, blocks, 128, streams[0], &(d, n))?;
            while flag(0) < want && t.elapsed().as_secs_f64() < 0.05 { std::hint::spin_loop(); }
            quiet.push(t.elapsed().as_secs_f64() * 1e6);
            while !g.done(streams[0])? {}
        }
        let q = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); format!("{:.0}/{:.0}/{:.0}", v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1]) };
        println!("blocks {:4} loop {:6}: call {} first flag {} stream done {} without query {} us (median/95%/max)", blocks, n, q(&mut call), q(&mut first), q(&mut last), q(&mut quiet));
    } }
    Ok(())
}
