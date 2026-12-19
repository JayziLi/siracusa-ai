//! server/match/bondsMeta.js computeBonds (+ pieceBonds with the official 变形同构体 pairing).
use crate::data::{BId, Data};
use crate::game::{BondState, Board, Kind, Piece};

/// shared/plugins/rules.js grantedBondsByMorph (official mode): a 变形同构体 (canGiveBond) worn with items that name a
/// giveBondId grants those bonds (≥ 2 items).
pub fn granted_bonds_by_morph(d: &Data, items: &[u16]) -> Vec<BId> { if items.len() < 2 { vec![] } else { granted(d, items.iter().copied()) } }
fn granted(d: &Data, items: impl Iterator<Item = u16> + Clone) -> Vec<BId> {
    let mut out = vec![];
    if !items.clone().any(|i| d.it(i).can_give) { return out; }
    for r in items.map(|i| d.it(i)) {
        if r.can_give { continue; }
        if let Some(b) = r.give_bond.as_deref().filter(|s| !s.is_empty()).and_then(|s| d.bid(s)) { if !out.contains(&b) { out.push(b); } }
    }
    out
}

/// pieceBonds(gd, piece): own bonds ∪ granted
pub fn piece_bonds(d: &Data, p: &Piece) -> Vec<BId> {
    let mut out = d.ch(p.id).bonds.clone();
    if p.items.len() > 1 { for b in granted(d, p.items.iter().map(|x| x.id)) { if !out.contains(&b) { out.push(b); } } }
    out
}
fn each_bond(d: &Data, p: &Piece, mut f: impl FnMut(BId)) {
    let own = &d.ch(p.id).bonds;
    for &b in own { f(b); }
    if p.items.len() > 1 { for b in granted(d, p.items.iter().map(|x| x.id)) { if !own.contains(&b) { f(b); } } }
}

/// (data.rs Fixed)
pub(crate) fn thresholds(bond: &crate::data::Bond) -> Vec<f64> {
    if !bond.thresholds.is_empty() {
        let mut t: Vec<f64> = bond.thresholds.iter().copied().filter(|x| x.is_finite()).collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        return t;
    }
    if let Some(a) = bond.raw.get("activeCount").and_then(|x| x.as_f64()) { if a.is_finite() { return vec![a]; } }
    vec![2.0]
}
pub fn thresholds_of(d: &Data, b: BId) -> &[f64] { &d.fixed().bonds[b as usize].thresholds }

pub fn tier_for(d: &Data, b: BId, count: f64) -> i64 {
    let f = &d.fixed().bonds[b as usize];
    match f.most {
        Some(max) => if count >= f.thresholds[0] && count <= max { 1 } else { 0 },
        None => f.thresholds.iter().filter(|&&n| count >= n).count() as i64,
    }
}

pub fn compute_bonds(d: &Data, board: &Board, hand: &[Option<Piece>], layers: &[(BId, f64)], bonus: &[(BId, i64)]) -> Vec<Option<BondState>> {
    let nb = d.bonds.len();
    let fx = d.fixed();
    // the different operators of each bond on the board (elite and normal of one count once; 协防干员 tells them apart), then
    // those that only the hand has for the bonds that count it
    let mut seen: Vec<(BId, u16)> = Vec::with_capacity(48);
    let mut forms: Vec<(u16, bool)> = vec![];
    let (mut on_board, mut with_hand) = ([0u16; 256], [0u16; 256]);
    let mut golden_on_board = 0i64;
    for (_, p) in &board.v {
        if p.kind != Kind::Chess { continue; }
        let rec = d.ch(p.id);
        let (base, golden) = (rec.base, rec.is_golden);
        if golden { golden_on_board += 1; }
        each_bond(d, p, |b| {
            if !seen.contains(&(b, base)) { seen.push((b, base)); on_board[b as usize] += 1; }
            if Some(b) == fx.deput && !forms.contains(&(base, golden)) { forms.push((base, golden)); }
        });
    }
    if fx.any_deck {
        for p in hand.iter().flatten() {
            if p.kind != Kind::Chess { continue; }
            let base = d.base_chess(p.id);
            each_bond(d, p, |b| if fx.bonds[b as usize].deck && !seen.contains(&(b, base)) { seen.push((b, base)); with_hand[b as usize] += 1; });
        }
    }
    let bonus_of = |b: BId| bonus.iter().find(|x| x.0 == b).map(|x| x.1).unwrap_or(0);
    // bondsMeta.js layersIn(ps, id, gd): 0 for a 规程 noStack bond (0.4.1)
    let layers_of = |b: BId| { if fx.bonds[b as usize].no_layers { return 0.0; } let v = layers.iter().find(|x| x.0 == b).map(|x| x.1).unwrap_or(0.0); if v.is_finite() && v > 0.0 { v } else { 0.0 } };
    let raw = |b: BId| -> Option<f64> {
        if d.mode_inactive_bonds.contains(&b) { return None; }
        let (f, bi) = (&fx.bonds[b as usize], b as usize);
        let count = if f.golden { golden_on_board } else if f.deck { (on_board[bi] + with_hand[bi]) as i64 } else { on_board[bi] as i64 };
        Some(0.max(count + bonus_of(b)) as f64)
    };
    let harmony_active = fx.mani.and_then(|h| raw(h).map(|c| tier_for(d, h, c) >= 1)).unwrap_or(false);
    let mut out: Vec<Option<BondState>> = vec![None; nb];
    for &b in &d.bond_ids {
        let r = match raw(b) { Some(r) => r, None => continue };
        let hb = if harmony_active && d.bond(b).is_core && on_board[b as usize] > 0 { 1.0 } else { 0.0 };
        let count = r + hb;
        let mut tier = tier_for(d, b, count);
        if Some(b) == fx.deput && tier >= 1 {
            let variants = forms.len() as f64 + bonus_of(b) as f64;
            let th = thresholds_of(d, b);
            let mut t = 1;
            for i in 1..th.len() { if variants >= th[i] { t = i as i64 + 1; } }
            tier = t;
        }
        out[b as usize] = Some(BondState { count, active: tier >= 1, tier, layers: layers_of(b), harmony: hb });
    }
    out
}
