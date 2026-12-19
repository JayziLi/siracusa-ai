//! The key hash of [`Map`](crate::Map) with `preserve_order` (an addition of this copy, see Cargo.toml).
//!
//! The keys are short field names and ids of trusted local data that are looked up millions of times a second, so a
//! multiply per 16 bytes takes the place of SipHash. No protection against chosen keys is offered.

use core::hash::{BuildHasherDefault, Hasher};

/// the state of the hash
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

/// the hash builder for maps with string keys
pub type KeyBuild = BuildHasherDefault<KeyHasher>;

const A: u64 = 0x2d35_8dcc_aa6c_78a5;
const B: u64 = 0x8bb8_4b93_962e_acc9;

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let r = u128::from(a) * u128::from(b);
    (r as u64) ^ ((r >> 64) as u64)
}
#[inline(always)]
fn word(s: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3], s[at + 4], s[at + 5], s[at + 6], s[at + 7]])
}
#[inline(always)]
fn half(s: &[u8], at: usize) -> u64 {
    u64::from(u32::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3]]))
}

impl Hasher for KeyHasher {
    #[inline]
    fn write(&mut self, s: &[u8]) {
        let n = s.len();
        let mut h = self.0;
        let (a, b) = if n >= 8 {
            let mut at = 0;
            while at + 16 < n {
                h = fold(word(s, at) ^ A ^ h, word(s, at + 8) ^ B);
                at += 16;
            }
            if n >= 16 { (word(s, n - 16), word(s, n - 8)) } else { (word(s, 0), word(s, n - 8)) }
        } else if n >= 4 {
            (half(s, 0), half(s, n - 4))
        } else if n > 0 {
            (u64::from(s[0]) | u64::from(s[n / 2]) << 8, u64::from(s[n - 1]))
        } else {
            (0, 0)
        };
        self.0 = fold(a ^ A ^ h, b ^ B ^ n as u64);
    }
    // a string ends with a write of 0xff
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(A);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = fold(i ^ A ^ self.0, B);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}
