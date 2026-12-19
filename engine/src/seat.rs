//! The seat's standing plan in the OPS13-OPS15 reference (v042/sp-gym-u/spgym.mjs `designate` and `smallsOf`, run with
//! --focus siracusaShip and SP_PACK = knowledge_packs_leth_doc.json). It is kept in `ps._botSelf` for the round it was made in,
//! and bot.js reads it like an advisor's plan: the main covenant of `bondPlan`, the pieces a full hand never gives up
//! (`planProtected`) and a weight in `pieceValue` (`planUnitWeight`). Outside a prep (the 机变 draft of the next round) there is no
//! plan, only the memory of the last focus (`_botFocusId`), which starts as the main.
//!
//! Another covenant: `seat_open` with its id. The packs of every main are here.
use crate::data::{BId, CId};
use crate::game::{Game, Kind, Piece};

/// knowledge_packs_leth_doc.json: the additional covenants that go with a main, best first, with their weights
const PACK_N: usize = 4;
const PACK_MIN: usize = 3;
const PACKS: [(&str, &[(&str, f64)]); 11] = [
    ("yanShip", &[("skillfulShip", 6.0), ("arcaneShip", 5.54), ("preciShip", 2.23)]),
    ("sargonShip", &[("preciShip", 5.9), ("arcaneShip", 3.78), ("skillfulShip", 1.95)]),
    ("victoriaShip", &[("arcaneShip", 4.65), ("skillfulShip", 4.5), ("preciShip", 1.52)]),
    ("kjeragShip", &[("preciShip", 4.9), ("skillfulShip", 4.5), ("arcaneShip", 3.78)]),
    ("egirShip", &[("skillfulShip", 4.5), ("arcaneShip", 1.8), ("preciShip", 1.22)]),
    ("siracusaShip", &[("preciShip", 5.9), ("arcaneShip", 3.78), ("skillfulShip", 0.45)]),
    ("kazimierzShip", &[("arcaneShip", 3.42), ("skillfulShip", 3.0), ("preciShip", 2.08)]),
    ("ursusShip", &[("arcaneShip", 5.04), ("skillfulShip", 4.5), ("preciShip", 0.73)]),
    ("iberiaShip", &[("preciShip", 4.9), ("skillfulShip", 4.5), ("arcaneShip", 4.42)]),
    ("lethaniaShip", &[("docShip", 6.64), ("arcaneShip", 5.64), ("preciShip", 4.0), ("visiShip", 3.0), ("skillfulShip", 1.72)]),
    ("*", &[("arcaneShip", 3.0), ("skillfulShip", 2.5), ("preciShip", 2.0)]),
];
/// bot.js PLAN_UNIT_SHARE and aiPlan.js planUnitWeight's 6 points per priority step
const UNIT_SHARE: f64 = 0.25;
const PRIORITY_POINTS: f64 = 6.0;

#[derive(Debug, Clone)]
pub struct Plan { pub round: i64, pub main: BId, /// (covenant, priority): the main 5, the additional ones 3
    pub bonds: Vec<(BId, f64)> }

impl<'d> Game<'d> {
    /// the seat's main covenant for the whole match (slot.wantMain; its first focus memory)
    pub fn seat_open(&mut self, main: &str) {
        let b = self.d.bid(main).expect("seat main");
        self.seat_main = Some(b);
        self.bot_focus_id = Some(b);
    }
    /// designate(slot, m, ps): the plan of the prep that starts now. A seat without a main has none
    pub fn designate(&mut self) {
        let Some(main) = self.seat_main else { return };
        assert!(!self.d.mode_inactive_bonds.contains(&main) && self.bond_playable(main), "the seat's main covenant is not in this match");
        let mut bonds = vec![(main, 5.0)];
        bonds.extend(self.smalls_of(main).into_iter().map(|b| (b, 3.0)));
        self.seat_plan = Some(Plan { round: self.round, main, bonds });
    }
    /// smallsOf(slot, m, ps): the pack's covenants that can light in this match, ordered by what the seat holds; the first
    /// PACK_MIN always, the further ones once the seat can light them
    fn smalls_of(&self, main: BId) -> Vec<BId> {
        let d = self.d;
        // distinct operators of every covenant in the match's pool (a 自选 slot's own record names no covenant)
        let mut seen: Vec<CId> = vec![];
        let mut pool = vec![0usize; d.bonds.len()];
        for &id in &self.pool.order {
            if self.pool.entries[id as usize].is_none() { continue; }
            let base = d.base_chess(id);
            if seen.contains(&base) { continue; }
            seen.push(base);
            for &b in &d.ch_raw(id).bonds { pool[b as usize] += 1; }
        }
        let any = pool.iter().any(|&n| n > 0);
        let need = |b: BId| d.bond(b).thresholds.first().copied().unwrap_or(2.0);
        let live = |b: BId| !d.bond(b).is_core && b != main && !d.mode_inactive_bonds.contains(&b) && self.bond_playable(b) && (!any || pool[b as usize] as f64 >= need(b));
        let key = d.bond(main).id.as_str();
        let pack = PACKS.iter().find(|p| p.0 == key).unwrap_or(&PACKS[PACKS.len() - 1]).1;
        let list: Vec<(BId, f64)> = pack.iter().filter_map(|&(id, w)| d.bid(id).map(|b| (b, w))).filter(|x| live(x.0)).collect();
        // the reference then takes the second covenant it drew for the leader; with every covenant of the pack out of the
        // match, which the bans of this mode cannot do
        assert!(!list.is_empty(), "no covenant of the seat's pack is in this match");
        let mut held = vec![0.0; d.bonds.len()];
        let mut count = vec![0usize; d.bonds.len()];
        seen.clear();
        for uid in self.all_chess() {
            let id = self.piece(uid).unwrap().id as CId;
            let base = d.base_chess(id);
            if seen.contains(&base) { continue; }
            seen.push(base);
            let own = &d.ch_raw(id).bonds;
            let n = if own.contains(&main) { 3.0 } else { 2.0 };
            for &b in own { held[b as usize] += n; count[b as usize] += 1; }
        }
        let mut ranked: Vec<(BId, f64)> = list.iter().map(|&(b, w)| (b, w + held[b as usize] + self.layers_of(b) / 25.0)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); // (stable: ties keep the pack's order)
        let mut out: Vec<BId> = vec![];
        for (b, _) in ranked {
            if out.len() >= PACK_N { break; }
            if out.len() < PACK_MIN || count[b as usize] as f64 >= need(b) || self.layers_of(b) > 0.0 { out.push(b); }
        }
        out
    }
    /// advisorPlan(m, ps): the plan while its round's prep runs
    pub fn plan(&self) -> Option<&Plan> { self.seat_plan.as_ref().filter(|p| p.round == self.round) }
    /// planProtected(m, ps, piece): without it an active tier of a planned covenant would drop
    pub fn plan_protected(&self, p: &Piece) -> bool {
        let Some(plan) = self.plan() else { return false };
        if p.kind != Kind::Chess { return false; }
        let own = crate::bonds::piece_bonds(self.d, p);
        if !plan.bonds.iter().any(|b| own.contains(&b.0)) { return false; }
        let before = self.compute_bonds();
        let mut board = self.board.clone();
        board.v.retain(|x| x.1.uid != p.uid);
        let hand: Vec<Option<Piece>> = self.hand.iter().filter(|x| x.as_ref().map(|x| x.uid) != Some(p.uid)).cloned().collect();
        let after = crate::bonds::compute_bonds(self.d, &board, &hand, &self.layers, &self.bond_count_bonus);
        plan.bonds.iter().any(|&(b, _)| own.contains(&b) && matches!((before[b as usize], after[b as usize]), (Some(x), Some(y)) if x.active && y.tier < x.tier))
    }
    /// PLAN_UNIT_SHARE × planUnitWeight(m, ps, id) of an owned piece
    pub fn plan_unit_weight(&self, c: CId) -> f64 {
        let Some(plan) = self.plan() else { return 0.0 };
        let d = self.d;
        let golden = d.ch(c).is_golden;
        // planCopyUseful: a copy that can still merge (an owned piece is never a first member)
        let useful = golden || (d.merge_count(d.base_chess(c)) > 1
            && !self.all_chess().iter().any(|&u| { let q = self.piece(u).unwrap().id as CId; d.ch(q).is_golden && d.base_chess(q) == d.base_chess(c) }));
        if !useful { return 0.0; }
        UNIT_SHARE * plan.bonds.iter().filter(|b| d.ch(c).bonds.contains(&b.0) && !d.mode_inactive_bonds.contains(&b.0)).map(|b| b.1 * PRIORITY_POINTS).sum::<f64>()
    }
}