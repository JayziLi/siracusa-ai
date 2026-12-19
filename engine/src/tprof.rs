//! SH_TPROF=1: where a run's time goes — wall nanoseconds, calls and battle ticks per bucket, summed over every worker
//! thread (the buckets nest nowhere: each is timed around a leaf call). sh_env prints the totals to stderr at the end.
//! Off by default; then every probe is one relaxed load.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

pub const NORMAL: usize = 0; // teacher evalNormal: the normal-round rehearsals
pub const BOSS: usize = 1; // teacher evalBoss: the leader-round rehearsals
pub const FWD: usize = 2; // the economy model's forward pass
pub const FINAL: usize = 3; // the live Final Assault / Hidden Core field (run_final)
pub const GAME: usize = 4; // a whole run_game (the rest of a game = GAME − the four above)
// the stages of an environment game, beside the buckets above
pub const CANDS: usize = 5;
pub const TOKENS: usize = 6;
pub const SCORE: usize = 7;
pub const APPLY: usize = 8;
pub const COMMAND: usize = 9;
pub const LAYOUT: usize = 10;
pub const GEN: usize = 11;
pub const START: usize = 12;
pub const SETTLE: usize = 13;
pub const RECORD: usize = 14;
pub const PREP_END: usize = 15;
pub const FIELD: usize = 16;
pub const KEEP: usize = 17;
const N: usize = 18;
pub const NAMES: [&str; N] = ["normal rehearsal", "boss rehearsal", "model forward", "live final field", "game total", "candidates", "tokens", "score", "apply", "command", "layout", "generator", "round start", "settle", "record", "prep end", "normal field", "keep"];

static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CALLS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static BATTLES: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static TICKS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static ON: AtomicU8 = AtomicU8::new(2); // 2 = not read yet

#[inline]
pub fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => { let v = std::env::var("SH_TPROF").map(|s| !s.is_empty() && s != "0").unwrap_or(false); ON.store(v as u8, Ordering::Relaxed); v }
    }
}
/// a running probe: `let p = tprof::start(); …; tprof::stop(p, BUCKET)`
#[inline] pub fn start() -> Option<Instant> { if on() { Some(Instant::now()) } else { None } }
#[inline] pub fn stop(t: Option<Instant>, k: usize) {
    if let Some(t) = t { NS[k].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed); CALLS[k].fetch_add(1, Ordering::Relaxed); }
}
#[inline] pub fn battle(k: usize, ticks: usize) { if on() { BATTLES[k].fetch_add(1, Ordering::Relaxed); TICKS[k].fetch_add(ticks as u64, Ordering::Relaxed); } }
/// (seconds, calls, battles, ticks) per bucket
pub fn totals() -> Vec<(f64, u64, u64, u64)> {
    (0..N).map(|k| (NS[k].load(Ordering::Relaxed) as f64 / 1e9, CALLS[k].load(Ordering::Relaxed), BATTLES[k].load(Ordering::Relaxed), TICKS[k].load(Ordering::Relaxed))).collect()
}
