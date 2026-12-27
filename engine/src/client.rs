//! OPS15_CLIENT=<seconds>: the clock and the enemies' way of the real client (D59), on top of SH_ENEMY_BUFFS (their HP and ATK).
//!
//! Two live games of 12-18 differ from v042 in two more things than the strength of the enemies:
//! - the operators land first; the wave, the fight's countdown and the deployment points start <seconds> later (measured 5.0 in round 1
//!   to 7.0 in round 13, on one map). Whatever counts from the landing (叙拉古's attack speed and 隐匿, skills) has that much less left;
//! - no effect makes the enemies faster. v042 gives them x1.3 from round 3 on.
//! AlphaArk keeps x1.3 because its replays of real rounds lose the right number of LP with it; they start the wave at once, and the two
//! errors cancel there.
//! Unset: every battle as before, bit for bit. The rule that rates bounties (bot.rs bot_scale) reads v042's table either way, as the
//! live player does.

/// the seconds, None = off
pub fn late_set() -> Option<f64> {
    static C: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("OPS15_CLIENT").ok().filter(|s| !s.trim().is_empty())?;
        let t = v.trim().parse::<f64>().ok().filter(|t| (0.0..=20.0).contains(t)).unwrap_or_else(|| panic!("OPS15_CLIENT={:?}: seconds, 0 to 20", v));
        assert!(std::env::var("SH_ENEMY_BUFFS").map(|s| !s.is_empty()).unwrap_or(false), "OPS15_CLIENT needs SH_ENEMY_BUFFS: the client's enemies are stronger too");
        Some(t)
    })
}
/// seconds from the landing of the operators to the start of the wave's clock
#[inline]
pub fn late() -> f64 { late_set().unwrap_or(0.0) }
/// is the enemies' move speed the client's (x1)?
#[inline]
pub fn on() -> bool { late_set().is_some() }
