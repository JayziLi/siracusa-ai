//! unit.mem / battle.mem / an ability's own state / the extra fields of an event: the JS kits' free-form objects.
//! Behaves like serde_json's preserve_order Map (insertion order, an overwritten value keeps its place, `remove` =
//! swap_remove), built for how the kits use it: a few names, nearly all literals of the program, read on every tick and
//! mostly absent. A literal name is held by reference (no allocation), an absent one is ruled out by one bit test, and a
//! present one is found by comparing integers: the first and the last eight bytes of a name and its length.
use serde_json::Value;
use std::borrow::Cow;

/// a name: a literal, or a string made at run time
pub type Key = Cow<'static, str>;

#[derive(Clone, Debug)]
struct Slot { a: u64, b: u64, key: Key, val: Value }
#[derive(Clone, Default, Debug)]
pub struct Mem {
    /// one bit per name ever stored (by a hash of the name): a clear bit means the name is not there
    seen: u64,
    slots: Vec<Slot>,
}

#[inline(always)]
fn word(s: &[u8], at: usize) -> u64 { u64::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3], s[at + 4], s[at + 5], s[at + 6], s[at + 7]]) }
#[inline(always)]
fn half(s: &[u8], at: usize) -> u64 { u32::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3]]) as u64 }
/// the first and the last eight bytes (overlapping in a shorter name): with the length they are the whole name up to 16
/// bytes. Folds to constants for a literal.
#[inline(always)]
fn ends(k: &str) -> (u64, u64) {
    let s = k.as_bytes();
    let n = s.len();
    if n >= 8 { (word(s, 0), word(s, n - 8)) }
    else if n >= 4 { (half(s, 0), half(s, n - 4)) }
    else if n > 0 { (s[0] as u64 | (s[n / 2] as u64) << 8, s[n - 1] as u64) }
    else { (0, 0) }
}
#[inline(always)]
fn bit(a: u64, b: u64, n: usize) -> u64 { 1 << ((a ^ b.rotate_left(23) ^ n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) }

impl Mem {
    #[inline] pub fn new() -> Self { Mem::default() }
    #[inline(always)]
    fn find(&self, k: &str) -> Option<usize> {
        let (a, b) = ends(k);
        if self.seen & bit(a, b, k.len()) == 0 { return None; }
        self.scan(a, b, k)
    }
    fn scan(&self, a: u64, b: u64, k: &str) -> Option<usize> {
        self.slots.iter().position(|s| s.a == a && s.b == b && s.key.len() == k.len() && (k.len() <= 16 || *s.key == *k))
    }
    #[inline(always)] pub fn get(&self, k: &str) -> Option<&Value> { match self.find(k) { Some(i) => Some(&self.slots[i].val), None => None } }
    #[inline(always)] pub fn get_mut(&mut self, k: &str) -> Option<&mut Value> { match self.find(k) { Some(i) => Some(&mut self.slots[i].val), None => None } }
    #[inline(always)] pub fn contains_key(&self, k: &str) -> bool { self.find(k).is_some() }
    #[inline(always)]
    pub fn insert(&mut self, k: Key, v: Value) -> Option<Value> {
        match self.find(&k) { Some(i) => Some(std::mem::replace(&mut self.slots[i].val, v)), None => { self.push(k, v); None } }
    }
    fn push(&mut self, key: Key, val: Value) {
        let (a, b) = ends(&key);
        self.seen |= bit(a, b, key.len());
        self.slots.push(Slot { a, b, key, val });
    }
    pub fn remove(&mut self, k: &str) -> Option<Value> { self.find(k).map(|i| self.slots.swap_remove(i).val) }
    /// the value of `k`, stored first when it is absent
    pub fn or_insert_with(&mut self, k: Key, f: impl FnOnce() -> Value) -> &mut Value {
        let i = match self.find(&k) { Some(i) => i, None => { self.push(k, f()); self.slots.len() - 1 } };
        &mut self.slots[i].val
    }
    #[inline] pub fn len(&self) -> usize { self.slots.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.slots.is_empty() }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> { self.slots.iter().map(|s| (&*s.key, &s.val)) }
    pub fn keys(&self) -> impl Iterator<Item = &str> { self.slots.iter().map(|s| &*s.key) }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// the same calls on this map and on the one it stands in for
    #[test]
    fn behaves_like_the_json_map() {
        let names: Vec<String> = (0..200).map(|i| { let s = "abcdefghijklmnopqrstuvwxyz0123456789"; format!("{}{}", &s[i % 7..i % 7 + i % 23], i % 61) }).collect();
        let (mut a, mut b) = (Mem::new(), serde_json::Map::new());
        let mut x = 1u64;
        for _ in 0..20000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let k = &names[(x >> 33) as usize % names.len()];
            match x >> 61 {
                0..=2 => assert_eq!(a.insert(k.clone().into(), x.into()), b.insert(k.clone(), x.into())),
                3 | 4 => assert_eq!(a.remove(k), b.swap_remove(k)),
                5 => assert_eq!(a.or_insert_with(k.clone().into(), || 7.into()), b.entry(k.clone()).or_insert_with(|| 7.into())),
                _ => { assert_eq!(a.get(k), b.get(k)); assert_eq!(a.contains_key(k), b.contains_key(k)); }
            }
        }
        assert!(a.len() == b.len() && a.iter().zip(&b).all(|(p, q)| p.0 == q.0 && p.1 == q.1));
    }
}
