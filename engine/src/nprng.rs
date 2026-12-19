//! numpy's `default_rng(seed)`: SeedSequence → PCG64 (XSL-RR), doubles from the top 53 bits; `random()` and `gumbel()`.
//! The placement generator's samples and the trainer's action sampling (scripts/ops15/arena.py Player.game) draw from it.

#[derive(Clone, Debug)]
pub struct Pcg64 { state: u128, inc: u128 }
impl Pcg64 {
    const MULT: u128 = 0x2360ED051FC65DA44385DF649FCCF645;
    fn step(&mut self) { self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc); }
    pub fn new(seed: u64) -> Pcg64 {
        // SeedSequence takes an integer as its 32-bit words, the low one first
        let w = if seed >> 32 == 0 { seed_seq(&[seed as u32], 8) } else { seed_seq(&[seed as u32, (seed >> 32) as u32], 8) };
        let v: Vec<u64> = (0..4).map(|i| w[2 * i] as u64 | ((w[2 * i + 1] as u64) << 32)).collect();
        let (s, i) = (((v[0] as u128) << 64) | v[1] as u128, ((v[2] as u128) << 64) | v[3] as u128);
        let mut r = Pcg64 { state: 0, inc: (i << 1) | 1 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }
    pub fn next_u64(&mut self) -> u64 { self.step(); let s = self.state; (((s >> 64) as u64) ^ (s as u64)).rotate_right((s >> 122) as u32) }
    pub fn next_f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0) }
    /// distributions.c random_gumbel(loc 0, scale 1); numpy takes the C runtime's `log`, this fdlibm's (the last bit may differ)
    pub fn gumbel(&mut self) -> f64 {
        loop {
            let u = 1.0 - self.next_f64();
            if u < 1.0 { return 0.0 - crate::jsmath::log(-crate::jsmath::log(u)); }
        }
    }
}
/// numpy SeedSequence(entropy).generate_state(n_words, uint32) (pool size 4, no spawn key)
pub fn seed_seq(entropy: &[u32], n_words: usize) -> Vec<u32> {
    const INIT_A: u32 = 0x43b0d7e5;
    const MULT_A: u32 = 0x931e8875;
    const INIT_B: u32 = 0x8b51f9dd;
    const MULT_B: u32 = 0x58f38ded;
    const MIX_L: u32 = 0xca01f9dd;
    const MIX_R: u32 = 0x4973f715;
    let mut hc = INIT_A;
    let mut hash = |v: u32| -> u32 { let mut v = v ^ hc; hc = hc.wrapping_mul(MULT_A); v = v.wrapping_mul(hc); v ^ (v >> 16) };
    let mix = |x: u32, y: u32| -> u32 { let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y)); r ^ (r >> 16) };
    let mut pool = [0u32; 4];
    for i in 0..4 { pool[i] = hash(*entropy.get(i).unwrap_or(&0)); }
    for s in 0..4 { for dst in 0..4 { if s != dst { let h = hash(pool[s]); pool[dst] = mix(pool[dst], h); } } }
    for &e in entropy.iter().skip(4) { for dst in 0..4 { let h = hash(e); pool[dst] = mix(pool[dst], h); } }
    let mut hb = INIT_B;
    (0..n_words).map(|i| { let mut v = pool[i % 4] ^ hb; hb = hb.wrapping_mul(MULT_B); v = v.wrapping_mul(hb); v ^ (v >> 16) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn random_is_numpys() {
        // numpy 2.4: np.random.default_rng(12345).random(4), default_rng(0).random(2)
        let mut r = Pcg64::new(12345);
        let v: Vec<f64> = (0..4).map(|_| r.next_f64()).collect();
        assert_eq!(v, vec![0.22733602246716966, 0.31675833970975287, 0.7973654573327341, 0.6762546707509746]);
        let mut r = Pcg64::new(0);
        assert_eq!((r.next_f64(), r.next_f64()), (0.6369616873214543, 0.2697867137638703));
    }
    #[test]
    fn gumbel_is_numpys() {
        // numpy 2.4: np.random.default_rng(seed).gumbel(size=5), a seed of two words last
        for (seed, want) in [(1190180007u64, [2.527322297688624, 2.3882733768538684, 0.575161344014023, -1.146487574239004, -0.5171697835135991]),
            (2190180011, [-0.22724450184757844, -0.4008322500613706, 0.2917231297785116, 1.737194599113337, -0.5690326601461309]),
            (4294967301, [-0.3975163610568048, 0.45217509647788, -0.17423398275549323, -0.5281226363899428, 0.25870093848000697])] {
            let mut r = Pcg64::new(seed);
            for w in want { let g = r.gumbel(); assert!((g - w).abs() < 4e-16 * (1.0 + w.abs()), "{} {} {}", seed, g, w); }
        }
    }
}
