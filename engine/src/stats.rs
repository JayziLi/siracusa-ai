//! OPS15_STATS_MS=n: every n ms a line `stats {json}` in the log with running totals: where the game threads' time goes, what the
//! card's requests wait for, the processor of this process and of the machine. Figures only: no game changes.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// games; µs in games, handing their results over, waiting for a game; processor µs of the game threads; the longest hand-over;
/// hand-overs of 10 ms or more
pub static WORK: [AtomicU64; 7] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static STOP: AtomicBool = AtomicBool::new(false);

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn GetCurrentProcess() -> isize;
    fn GetThreadTimes(t: isize, created: *mut u64, ended: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetProcessTimes(p: isize, created: *mut u64, ended: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
}
/// processor µs of this thread so far
pub fn thread_cpu() -> u64 { let mut t = [0u64; 4]; unsafe { GetThreadTimes(GetCurrentThread(), &mut t[0], &mut t[1], &mut t[2], &mut t[3]); } (t[2] + t[3]) / 10 }
fn process_cpu() -> u64 { let mut t = [0u64; 4]; unsafe { GetProcessTimes(GetCurrentProcess(), &mut t[0], &mut t[1], &mut t[2], &mut t[3]); } (t[2] + t[3]) / 10 }
/// the machine, all logical processors: idle µs, busy µs
fn system() -> (u64, u64) { let mut t = [0u64; 3]; unsafe { GetSystemTimes(&mut t[0], &mut t[1], &mut t[2]); } (t[0] / 10, (t[1] + t[2]).saturating_sub(t[0]) / 10) }

/// the period in ms, if the figures are wanted
pub fn on() -> Option<u64> { std::env::var("OPS15_STATS_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|m| *m > 0) }
/// a game thread's game: µs that it waited for it, played it, handed it over; processor µs
pub fn game(wait: u64, game: u64, send: u64, cpu: u64) {
    WORK[0].fetch_add(1, Relaxed); WORK[1].fetch_add(game, Relaxed); WORK[2].fetch_add(send, Relaxed); WORK[3].fetch_add(wait, Relaxed); WORK[4].fetch_add(cpu, Relaxed);
    WORK[5].fetch_max(send, Relaxed);
    if send >= 10_000 { WORK[6].fetch_add(1, Relaxed); }
}
/// the thread that writes the line every `ms` until `end`
pub fn start(ms: u64) -> std::thread::JoinHandle<()> {
    STOP.store(false, SeqCst);
    std::thread::Builder::new().name("stats".into()).spawn(move || {
        let (t0, mut next) = (Instant::now(), 0u64);
        while !STOP.load(SeqCst) {
            if (t0.elapsed().as_millis() as u64) < next { std::thread::sleep(Duration::from_millis(2)); continue; }
            next += ms;
            crate::host::note(&format!("stats {}", line()));
        }
        crate::host::note(&format!("stats {}", line()));
    }).expect("the stats thread")
}
pub fn end(h: Option<std::thread::JoinHandle<()>>) { STOP.store(true, SeqCst); if let Some(h) = h { let _ = h.join(); } }
fn line() -> String {
    let unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
    let (idle, busy) = system();
    serde_json::json!({ "t": unix, "work": WORK.iter().map(|x| x.load(Relaxed)).collect::<Vec<u64>>(), "cpu": process_cpu(), "idle": idle, "busy": busy,
        "card": crate::gpu::opened().map(|c| c.raw()) }).to_string()
}
