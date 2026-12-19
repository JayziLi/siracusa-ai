//! 指挥官技能 of release 0.4.2 (server/match/bandCommands.js, bandCommandEffects.js, player/commands.js, bandProgress.js
//! and the prep hooks of sim/content/bands/meta.js that a command row carries): the rows of bands.json, the unlock chain,
//! the draft a 投机骰子 opens, the seat's random pick, and the passive rows' hooks.
//!
//! The seat opens with 铃兰 (band_gain, its one ACTIVE row is played by crate::gain). A dice may replace that row by any
//! offerable row of another strategy. The reference never asks the policy for another strategy's ACTIVE row, so those rows
//! are held but not used; their passive cost terms and every PASSIVE row work here. The battle side of a row is
//! sim/content/misc.rs (bands_install), sim/content/bonds.rs (bondEffectOverrides) and teach.rs (鸭爵's spawn swaps).
//!
//! A further opening strategy needs: its id in env::PORTED_BANDS, and, when its row is ACTIVE, a player like crate::gain
//! plus the row's commandPlan branch. Everything else (unlock chain, passives, draft) reads the table.
use crate::data::{BId, CId, IId};
use crate::effects::{bnum, modify_price};
use crate::ev::{Ev, Hook};
use crate::game::{Command, CommandDraft, CommandRecord, Game, Kind, Phase};
use crate::jsv::{self, Obj};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// the replacement map of bond effects (bonds.json effectId → effectId)
pub const REPLACE: &str = "auto_chess_effect_replace";
const GRANT: &str = "preparation_start_gain_chess_from_round";
const FROM_POOL: &str = "gain_band_skill_from_pool_in_prep";
/// 鸭爵's enemy swap (teach.rs duck_swaps)
pub const DUCK: &str = "round_start_all_player_change_enemy_2";
/// the buff keys with a hook in `band_meta` (bands/meta.js K) or `command_passive` (bandCommandEffects.js commandPassive)
const META: [&str; 12] = ["prep_finish_char_bond_add_layer", GRANT, "give_coin_in_round", "prep_start_gain_chess_from_pool_in_round", "shop_up_bond_refresh_once",
    "gain_bond_char_per_round", "round_buy_bond_char_price", "coin_carry_over", "buy_bond_char_gain_coin", "refresh_shop_count_gain_coin_bond_char_chess",
    // the same hooks under their older names
    "first_buy_in_round_char_price_change", "up_shop_next_refresh_must_present_bond_char"];
const PASSIVE: [&str; 9] = ["prep_start_random_equip_in_round", "skill_cost_round_grow_reset_on_use", "gain_bond_cnt_shop_up_discount", "skill_cost_reduce_on_buy_bond",
    "buy_bond_char_cnt_gain_equip", "n_round_refresh_cnt_gain_coin", "promote_char_extra_award", "promote_equip_extra_award", "sell_char_swap_shop_char"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty { Active, Passive, None }
/// the row's unlock condition (bandCommands.js isUnlocked); Never: any other type (`band_skill_load`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unlock { Round(f64), ShopLevel(f64), Gold(f64), Bond(Option<BId>, f64), Never }
#[derive(Debug, Clone)]
pub struct Buff { pub key: String, pub p: Obj }
#[derive(Debug, Clone)]
pub struct Row {
    pub effect_id: String,
    /// the owning strategy (index into Table::bands)
    pub band: usize,
    pub ty: Ty,
    pub cost: f64,
    pub unlock: Unlock,
    /// the upgrade row (`next`)
    pub next: Option<usize>,
    pub buffs: Vec<Buff>,
    /// a buff has an economy hook here (most rows have none: the dispatcher's band step ends at once)
    live: bool,
}
impl Row {
    pub fn has(&self, key: &str) -> bool { self.buffs.iter().any(|b| b.key == key) }
    /// `{ ...bb, ...bbStr }` of every buff with the key
    pub fn params<'a>(&'a self, key: &'a str) -> impl Iterator<Item = &'a Obj> + 'a { self.buffs.iter().filter(move |b| b.key == key).map(|b| &b.p) }
}
#[derive(Debug, Clone)]
pub struct Band { pub id: String, pub rows: Range<usize>, pub buffs: Vec<Buff> }
/// bands.json: the strategies in file order and their command rows, flattened (skillRows)
#[derive(Debug, Clone, Default)]
pub struct Table { pub rows: Vec<Row>, pub bands: Vec<Band>, pub row_ix: HashMap<String, usize>, pub band_ix: HashMap<String, usize> }

fn buffs_of(rec: &Value) -> Vec<Buff> {
    rec.get("buffs").and_then(|x| x.as_array()).map(|a| a.iter().filter(|b| b.is_object()).map(|b| {
        let mut p = b.get("bb").and_then(|x| x.as_object()).cloned().unwrap_or_default();
        for (k, v) in b.get("bbStr").and_then(|x| x.as_object()).into_iter().flatten() { p.insert(k.clone(), v.clone()); }
        Buff { key: b.get("key").and_then(|x| x.as_str()).unwrap_or("").to_string(), p }
    }).collect()).unwrap_or_default()
}

impl Table {
    pub fn load(bands: Option<&Value>, bond_ix: &crate::data::Map<String, BId>) -> Table {
        let mut t = Table::default();
        let Some(o) = bands.and_then(|x| x.as_object()) else { return t };
        let mut next: Vec<Option<String>> = vec![];
        for (id, b) in jsv::js_entries(o) {
            let start = t.rows.len();
            for s in b.get("skills").and_then(|x| x.as_array()).into_iter().flatten() {
                let effect_id = s["effectId"].as_str().expect("command row without effectId").to_string();
                let a = |i: usize| s.get("unlockParam").and_then(|x| x.get(i));
                let unlock = match s.get("unlockType").and_then(|x| x.as_str()) {
                    Some("band_skill_load_by_round") => Unlock::Round(jsv::to_number(a(0))),
                    Some("band_skill_load_by_shop_lv") => Unlock::ShopLevel(jsv::to_number(a(0))),
                    Some("band_skill_load_by_coin_cost") => Unlock::Gold(jsv::to_number(a(0))),
                    Some("band_skill_load_by_bond_act_count") => Unlock::Bond(a(0).and_then(|x| x.as_str()).and_then(|x| bond_ix.get(x).copied()), jsv::to_number(a(1))),
                    _ => Unlock::Never,
                };
                let ty = match s.get("type").and_then(|x| x.as_str()) { Some("ACTIVE") => Ty::Active, Some("PASSIVE") => Ty::Passive, _ => Ty::None };
                let buffs = buffs_of(s);
                let live = buffs.iter().any(|b| META.contains(&b.key.as_str()) || PASSIVE.contains(&b.key.as_str()));
                // JS finds a row by its effectId, the first in file order: one id, one row
                assert!(t.row_ix.insert(effect_id.clone(), t.rows.len()).is_none(), "duplicate command row {}", effect_id);
                next.push(s.get("next").and_then(|x| x.as_str()).filter(|x| !x.is_empty()).map(|x| x.to_string()));
                t.rows.push(Row { effect_id, band: t.bands.len(), ty, cost: jsv::to_number(s.get("cost")), unlock, next: None, buffs, live });
            }
            t.band_ix.insert(id.to_string(), t.bands.len());
            t.bands.push(Band { id: id.to_string(), rows: start..t.rows.len(), buffs: buffs_of(b) });
        }
        for (i, n) in next.into_iter().enumerate() { t.rows[i].next = n.and_then(|n| t.row_ix.get(&n).copied()); }
        t
    }
    pub fn band(&self, id: &str) -> Option<&Band> { self.band_ix.get(id).map(|&i| &self.bands[i]) }
    pub fn row(&self, effect_id: &str) -> Option<&Row> { self.row_ix.get(effect_id).map(|&i| &self.rows[i]) }
    /// draftStart: the row whose `next` chain the draft follows. A NONE round gate without a buff is skipped when the row
    /// behind it is the 转职 ACTIVE (凯瑟琳's R4 gate)
    fn draft_start(&self, rows: &Range<usize>) -> usize {
        let first = &self.rows[rows.start];
        if first.ty != Ty::None || !matches!(first.unlock, Unlock::Round(_)) || !first.buffs.is_empty() { return rows.start; }
        match first.next.filter(|n| rows.contains(n)) {
            Some(n) if self.rows[n].ty == Ty::Active && self.rows[n].has("skill_transform_char_up_tier") => n,
            _ => rows.start,
        }
    }
}

/// bands/meta.js int(v, d): trunc(num(v, d))
fn int(v: Option<&Value>, d: f64) -> f64 { bnum(v, d).trunc() }
/// timesOf(v, 1): at least once, at most the official `count` cap (bbCap('count'))
fn times(v: Option<&Value>) -> i64 { int(v, 1.0).clamp(1.0, 240.0) as i64 }

impl<'d> Game<'d> {
    // ======================================================================= the row in force
    /// commandSkill(ps)
    pub fn command_row(&self) -> Option<&'d Row> { self.command.as_ref().map(|c| &self.d.commands.rows[c.row]) }
    fn command_unlocked(&self, u: Unlock) -> bool {
        match u {
            Unlock::Round(a) => self.round as f64 >= a,
            Unlock::ShopLevel(a) => self.shop.level as f64 >= a,
            Unlock::Gold(a) => self.stats.gold >= a,
            Unlock::Bond(b, n) => b.and_then(|b| self.bonds[b as usize]).map(|s| s.count).unwrap_or(0.0) >= n,
            Unlock::Never => false,
        }
    }
    /// activate(ps, skill, { fresh }): the row in force; a drafted row starts a new record (in its old place when it had one)
    fn activate_command(&mut self, i: usize, fresh: bool) {
        let (row, round) = (&self.d.commands.rows[i], self.round);
        let new = || CommandRecord { effect_id: row.effect_id.clone(), current_cost: row.cost, used: 0, round, ready_round: 0, total_used: 0 };
        let c = self.command.as_mut().unwrap();
        c.row = i;
        c.current_effect_id = Some(row.effect_id.clone());
        match c.records.iter_mut().find(|r| r.effect_id == row.effect_id) {
            Some(r) => { if fresh { *r = new(); } if r.round != round { r.round = round; r.used = 0; } }
            None => c.records.push(new()),
        }
    }
    /// syncCommand(ps): the opening strategy's first row, then every unlocked upgrade. A use in this round carries over
    pub fn sync_command(&mut self) {
        let t = &self.d.commands;
        if self.command.as_ref().map(|c| c.band_id.as_str()) != self.band_id.as_deref() || self.command.is_none() {
            let rows = match self.band_id.as_deref().and_then(|b| t.band(b)) { Some(b) if !b.rows.is_empty() => b.rows.clone(), _ => { self.command = None; return; } };
            self.command = Some(Command { band_id: self.band_id.clone().unwrap(), current_effect_id: None, row: rows.start, records: vec![], swapped: false });
            self.activate_command(rows.start, false);
        }
        for _ in 0..74 {
            let row = &t.rows[self.command.as_ref().unwrap().row];
            let Some(next) = row.next else { break };
            if !self.command_unlocked(row.unlock) { break; }
            self.activate_command(next, false);
            let (round, id) = (self.round, &t.rows[next].effect_id);
            let rec = &mut self.command.as_mut().unwrap().records;
            let used = rec.iter().find(|r| r.effect_id == row.effect_id).filter(|r| r.round == round).map(|r| r.used);
            if let Some(u) = used { rec.iter_mut().find(|r| &r.effect_id == id).unwrap().used = u; }
        }
    }
    /// beginCommandPrep(ps)
    pub fn begin_command_prep(&mut self) {
        self.sync_command();
        let round = self.round;
        let Some(c) = self.command.as_mut() else { return };
        for st in c.records.iter_mut() { if st.round != round { st.round = round; st.used = 0; } }
        self.command_marks.retain(|m| jsv::truthy(m.get("persistent")) || m.get("round").and_then(|x| x.as_i64()) == Some(round));
    }
    /// keepsFunds(ps): 「资金可保留」 of the row in force
    pub fn keeps_funds(&self) -> bool { self.command_row().is_some_and(|r| r.has("coin_carry_over")) }
    /// commandBondOverrides(ps): the opening strategy's map, then the row's in force
    pub fn command_bond_overrides(&self) -> Obj {
        let mut out = Obj::new();
        let band = self.band_id.as_deref().and_then(|b| self.d.commands.band(b)).map(|b| b.buffs.as_slice()).unwrap_or(&[]);
        let row = self.command_row().map(|r| r.buffs.as_slice()).unwrap_or(&[]);
        for b in band.iter().chain(row) { if b.key == REPLACE { for (k, v) in &b.p { out.insert(k.clone(), v.clone()); } } }
        out
    }

    // ======================================================================= the draft
    /// roundGrantMissed(ps, buff): the prep start of the buff's round has passed
    fn grant_missed(&self, p: &Obj) -> bool {
        let (at, now) = (jsv::to_number(p.get("round")), self.round as f64);
        at.is_finite() && (now > at || (now == at && matches!(self.phase, Phase::Prep | Phase::Combat | Phase::Settle | Phase::FinalAssault | Phase::HiddenCore | Phase::Result)))
    }
    /// draftable(ps, row) (§37.429)
    fn draftable(&self, row: &Row) -> bool {
        if (row.ty == Ty::Passive && row.buffs.is_empty()) || row.has(FROM_POOL) { return false; }
        // only prep-start gifts, all of them past
        if row.has(GRANT) && row.buffs.iter().all(|b| b.key == GRANT || b.key == REPLACE) && row.params(GRANT).all(|p| self.grant_missed(p)) { return false; }
        if !row.has(REPLACE) { return true; }
        // a replaced bond effect is no reward by itself; 「获得盟约干员」 is, while the bond can be played
        let mut rest = row.buffs.iter().filter(|b| b.key != REPLACE).peekable();
        rest.peek().is_some() && rest.all(|b| b.key == "skill_gain_bond_char" && b.p.get("bond").and_then(|x| x.as_str()).and_then(|x| self.d.bid(x)).is_some_and(|x| self.bond_playable(x)))
    }
    /// poolRow(ps, band): the strategy's row a draft may offer now
    fn pool_row(&self, rows: &Range<usize>) -> Option<usize> {
        let t = &self.d.commands;
        if rows.is_empty() || rows.contains(&self.command.as_ref()?.row) { return None; }
        let mut cur = t.draft_start(rows);
        let mut seen: Vec<usize> = vec![];
        while let Some(next) = t.rows[cur].next.filter(|_| seen.len() < 74) {
            if seen.contains(&cur) { break; }
            seen.push(cur);
            if !self.command_unlocked(t.rows[cur].unlock) || seen.contains(&next) { break; }
            cur = next;
        }
        Some(cur).filter(|&c| t.rows[c].ty != Ty::None && self.draftable(&t.rows[c]))
    }
    /// openSkillChangeDraft(ps, choiceId): one row per other strategy, three (skill_change_1) or two of them at random
    pub fn open_skill_change_draft(&mut self, choice_id: &str) -> bool {
        let n = match choice_id { "skill_change_1" => 3, "skill_change_2" => 2, _ => return false };
        self.sync_command();
        if self.command.is_none() { return false; }
        let mut cards: Vec<usize> = self.d.commands.bands.iter().filter_map(|b| self.pool_row(&b.rows)).collect();
        self.rng_meta.shuffle(&mut cards);
        cards.truncate(n);
        if cards.is_empty() { return false; }
        let id = format!("command.{}", self.next_uid());
        self.command_drafts.push(CommandDraft { id, choice_id: choice_id.to_string(), cards });
        true
    }
    /// autoPickCommands() → pickCommandDraft: a uniform pick per queued draft. Returns the rows taken
    pub fn auto_pick_commands(&mut self) -> Vec<usize> {
        let mut out = vec![];
        for _ in 0..16 {
            if self.command_drafts.is_empty() { break; }
            let n = self.command_drafts[0].cards.len();
            let idx = self.rng_meta.int(n as f64) as usize;
            if self.gate().is_err() { break; }
            let row = self.command_drafts[0].cards[idx];
            self.activate_command(row, true);
            self.command.as_mut().unwrap().swapped = true;
            self.command_drafts.remove(0);
            self.sync_command();
            out.push(row);
        }
        out
    }

    // ======================================================================= the dispatcher's band step
    /// commandMetaHandler(ps): the row in force when the dispatch starts; its strategy hooks, then the command passives
    pub fn band_handler(&mut self, hook: Hook, ev: &mut Ev) {
        let Some(row) = self.command_row() else { return };
        if row.live {
            for (i, b) in row.buffs.iter().enumerate() {
                if row.buffs[..i].iter().any(|x| x.key == b.key) { continue; }
                self.band_meta(row, &b.key, hook, ev);
            }
            self.command_passive(row, hook, ev);
        }
        if hook == Hook::Price && ev.kind == Some("item") { modify_price(ev, -0.0); } // commandDiscounts: never bought here
        if hook == Hook::PrepStart {
            let t = &self.d.commands;
            for b in self.band_id.as_deref().and_then(|b| t.band(b)).map(|b| b.buffs.as_slice()).unwrap_or(&[]) {
                if b.key == FROM_POOL { let e = b.p.get("choice_event").and_then(|x| x.as_str()).unwrap_or(""); self.open_skill_change_draft(e); }
            }
        }
        if hook == Hook::PrepEnd { assert!(self.command_marks.is_empty(), "command marks have no port"); }
    }
    fn param_bond(&self, p: &Obj) -> BId { p.get("bond").and_then(|x| x.as_str()).and_then(|x| self.d.bid(x)).expect("command row without a known bond") }
    fn has_bond(&self, id: CId, b: BId) -> bool { self.d.ch(id).bonds.contains(&b) }
    /// shop positions with an operator still for sale
    fn chess_slots(&self) -> Vec<usize> { (0..self.shop.slots.len()).filter(|&i| matches!(&self.shop.slots[i], Some(s) if s.kind == Kind::Chess && !s.sold)).collect() }
    /// rollBond(ctx, bond): up to the 调度中心 level (规程 never falls back to any tier)
    fn roll_bond(&mut self, b: BId) -> Option<CId> { let lv = self.shop.level.max(1); self.roll_chess(lv, None, Some(b), None, false, &[]) }
    /// roundCounter(ctx, key): a lazily reset per-round counter in ps.counters
    fn round_counter(&mut self, key: &str) -> f64 {
        let r = format!("{}:r", key);
        if self.counter(&r) != self.round as f64 { self.set_counter(&r, self.round as f64); self.set_counter(key, 0.0); }
        self.counter(key)
    }
    /// ps.round[`command:key`]: the command module's per-round counters
    fn command_count(&self, key: &str) -> f64 { self.rc.extra.iter().find(|x| x.0.strip_prefix("command:") == Some(key)).map(|x| x.1).unwrap_or(0.0) }
    fn command_bump(&mut self, key: &str) -> f64 {
        let v = self.command_count(key) + 1.0;
        let k = format!("command:{}", key);
        match self.rc.extra.iter_mut().find(|x| x.0 == k) { Some(x) => x.1 = v, None => self.rc.extra.push((k, v)) }
        v
    }
    /// bands/meta.js grant(ctx, id, { type, requirePool, source: 'band' })
    fn band_grant(&mut self, id: &str, ty: Option<&str>, require_pool: bool) {
        let (chess, item) = (self.d.cid(id), self.d.iid(id));
        let (chess, item) = match ty { Some("char") => (chess, None), Some("equip") | Some("trap") => (None, item), _ => if item.is_some() { (None, item) } else { (chess, None) } };
        if let Some(i) = item { self.grant_item(i, require_pool, "band"); }
        if let Some(c) = chess { self.grant_chess(c, false, require_pool, "band"); }
    }
    /// bands/meta.js K[key] on `hook`
    fn band_meta(&mut self, row: &'d Row, key: &'d str, hook: Hook, ev: &mut Ev) {
        let d = self.d;
        let round = self.round as f64;
        let p = row.params(key).next().unwrap();
        match (key, hook) {
            // 行动预备 / …: one operator of every tier on the board adds layers to its active bonds
            ("prep_finish_char_bond_add_layer", Hook::PrepEnd) => {
                let n = int(p.get("layer"), 0.0);
                if n <= 0.0 { return; }
                let mut tiers: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
                for v in self.board_views() { if v.kind == Kind::Chess { tiers.entry(d.chess_tier(v.id)).or_default().push(v.uid); } }
                for list in tiers.into_values() {
                    let u = list[self.rng_meta.pick_idx(list.len()).unwrap()];
                    for b in self.meta_bonds_uid(u, None) { self.add_layers(b, n, true, "band"); }
                }
            }
            (GRANT, Hook::PrepStart) => for p in row.params(key) {
                let id = p.get("chess").filter(|x| !x.is_null()).or_else(|| p.get("chess_id")).and_then(|x| x.as_str()).unwrap_or("");
                if round != int(p.get("round"), -1.0) || id.is_empty() { continue; }
                for _ in 0..times(p.get("count")) { self.band_grant(id, p.get("type").and_then(|x| x.as_str()), false); }
            },
            ("give_coin_in_round", Hook::Income) => for p in row.params(key) { if round == int(p.get("round"), -1.0) { ev.income = int(p.get("coin"), 0.0).max(0.0); } },
            ("prep_start_gain_chess_from_pool_in_round", Hook::PrepStart) => for p in row.params(key) {
                if round != int(p.get("round"), -1.0) { continue; }
                for _ in 0..times(p.get("count")) {
                    match self.roll_pool(p.get("pool").and_then(|x| x.as_str()).unwrap_or("")) {
                        Some((Kind::Item, id, _)) => { self.grant_item(id, true, "band"); }
                        Some((_, id, _)) => { self.grant_chess(id, false, true, "band"); }
                        None => {}
                    }
                }
            },
            // 佩佩: after the listed levels the next refresh shows only operators of the bond
            ("shop_up_bond_refresh_once" | "up_shop_next_refresh_must_present_bond_char", Hook::LevelUp) => {
                let list = match p.get("lvlist") { Some(Value::String(s)) => s.clone(), Some(v) if !v.is_null() => v.to_string(), _ => String::new() };
                if list.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).any(|x| jsv::str_to_number(x) == ev.level as f64) { self.inc_counter("band:pepe:special", 1.0); }
            }
            ("shop_up_bond_refresh_once" | "up_shop_next_refresh_must_present_bond_char", Hook::Refresh) => {
                if self.counter("band:pepe:special") <= 0.0 { return; }
                self.inc_counter("band:pepe:special", -1.0);
                let b = self.param_bond(p);
                for i in self.chess_slots() {
                    if self.has_bond(self.shop.slots[i].as_ref().unwrap().id, b) { continue; }
                    let Some(id) = self.roll_bond(b) else { break };
                    self.set_shop_slot(i, Some((Kind::Chess, id, None, None)));
                }
            }
            ("gain_bond_char_per_round", Hook::RoundStart) => {
                let (r0, every) = (int(p.get("round"), 1.0), int(p.get("preround"), 1.0).max(1.0));
                if round < r0 || (round - r0) % every != 0.0 { return; }
                let b = self.param_bond(p);
                for _ in 0..times(p.get("count")) { if let Some(id) = self.roll_bond(b) { self.grant_chess(id, false, true, "band"); } }
            }
            // 白雪公主: the round's first operator of the bond costs `price`
            ("round_buy_bond_char_price" | "first_buy_in_round_char_price_change", Hook::Price | Hook::Buy) => {
                let b = self.param_bond(p);
                if ev.kind != Some("chess") || !self.has_bond(ev.slot.as_ref().unwrap().id, b) { return; }
                if hook == Hook::Buy { self.set_counter("band:sciurus:r", round); return; }
                if self.counter("band:sciurus:r") == round { return; }
                let v = (if ev.price.is_finite() { ev.price } else { 0.0 }).min(int(p.get("price"), 1.0));
                if v.is_finite() { ev.price = v.max(0.0); }
            }
            ("coin_carry_over", Hook::Income) => {
                let (cap, left) = (int(p.get("capital"), 0.0), self.funds);
                if cap <= 0.0 || left < cap { return; }
                let bonus = int(p.get("max"), f64::INFINITY).min((left / cap).floor() * int(p.get("interest"), 0.0));
                if bonus > 0.0 { ev.income = ev.income.trunc() + bonus; }
            }
            ("buy_bond_char_gain_coin", Hook::Buy) => {
                let b = self.param_bond(p);
                if ev.kind != Some("chess") || !self.has_bond(ev.slot.as_ref().unwrap().id, b) { return; }
                let add = int(p.get("count"), 1.0).min(int(p.get("max_count"), f64::INFINITY) - self.round_counter("band:mlynar"));
                if add <= 0.0 { return; }
                self.add_pending_funds(add);
                self.round_counter("band:mlynar");
                self.inc_counter("band:mlynar", add);
            }
            ("refresh_shop_count_gain_coin_bond_char_chess", Hook::Refresh) => {
                let every = int(p.get("refresh_count"), 0.0);
                if every <= 0.0 || self.rc.refreshes as f64 % every != 0.0 { return; }
                if self.round_counter("band:chiave") >= int(p.get("max_count"), f64::INFINITY) { return; }
                let b = self.param_bond(p);
                if let Some(id) = self.roll_bond(b) { if self.grant_chess(id, false, true, "band").is_some() { self.round_counter("band:chiave"); self.inc_counter("band:chiave", 1.0); } }
            }
            _ => {}
        }
    }
    /// bandCommandEffects.js commandPassive[hook](ps, s, ctx, ev)
    fn command_passive(&mut self, row: &'d Row, hook: Hook, ev: &mut Ev) {
        let round = self.round as f64;
        let key = || format!("band:{}", self.band_id.as_deref().unwrap_or(""));
        let source = if matches!(hook, Hook::PrepStart | Hook::Buy | Hook::Merge) { key() } else { String::new() };
        let cost = |g: &mut Self, by: f64| if let Some(st) = g.command.as_mut().and_then(|c| c.records.iter_mut().find(|r| r.effect_id == row.effect_id)) { st.current_cost = (st.current_cost - by).max(0.0); };
        let level = self.shop.level;
        match hook {
            Hook::PrepStart => for p in row.params("prep_start_random_equip_in_round") {
                if p.get("round").and_then(|x| x.as_f64()) != Some(round) { continue; }
                if let Some(id) = self.roll_item_id(None, Some(level), 6, 6, &[]) { self.grant_item(id, true, &source); }
            },
            Hook::PrepEnd => for p in row.params("skill_cost_round_grow_reset_on_use") { cost(self, bnum(p.get("delta"), 0.0)); },
            Hook::Gain if ev.kind == Some("chess") => for p in row.params("gain_bond_cnt_shop_up_discount") {
                let b = self.param_bond(p);
                if !self.has_bond(ev.piece.as_ref().unwrap().id, b) { continue; }
                if self.inc_counter(&format!("command:discount:{}", level), 1.0) == bnum(p.get("count"), 0.0) { self.shop.upgrade_price = (self.shop.upgrade_price - bnum(p.get("value"), 0.0)).max(0.0); }
            },
            Hook::Buy if ev.kind == Some("chess") => {
                let id = ev.slot.as_ref().unwrap().id;
                for p in row.params("skill_cost_reduce_on_buy_bond") { let b = self.param_bond(p); if self.has_bond(id, b) { cost(self, bnum(p.get("count"), 0.0)); } }
                for p in row.params("buy_bond_char_cnt_gain_equip") {
                    let b = self.param_bond(p);
                    if !self.has_bond(id, b) { continue; }
                    if self.inc_counter(&format!("command:buy:{}", row.effect_id), 1.0) % bnum(p.get("count"), 0.0) != 0.0 { continue; }
                    for _ in 0..bnum(p.get("count2"), 0.0) as i64 { if let Some(i) = self.roll_item_id(None, None, level, 6, &[]) { self.grant_item(i, true, &source); } }
                }
            }
            Hook::Refresh => for p in row.params("n_round_refresh_cnt_gain_coin") {
                if round % bnum(p.get("round"), 0.0) == 0.0 && self.rc.refreshes as f64 <= bnum(p.get("refresh_count"), 0.0) { self.add_funds(bnum(p.get("coin"), 0.0)); }
            },
            Hook::Merge if ev.kind == Some("chess") => for p in row.params("promote_char_extra_award") {
                if self.command_bump("promote") > bnum(p.get("n"), 0.0) { continue; }
                for _ in 0..bnum(p.get("count"), 0.0) as i64 { self.push_reward_offer("command", None, None, None, None); }
            },
            Hook::Merge if ev.kind == Some("item") => for p in row.params("promote_equip_extra_award") {
                if self.command_bump("equip") > bnum(p.get("n"), 0.0) { continue; }
                let mut ids: Vec<IId> = vec![];
                for _ in 0..bnum(p.get("count"), 0.0) as i64 { if let Some(i) = self.roll_item_id(None, None, (level + 1).min(6), 6, &ids) { ids.push(i); } }
                if ids.is_empty() { continue; }
                for _ in 0..bnum(p.get("select_count"), 0.0) as i64 { self.push_item_offer(&ids, &source, None, None, None); }
            },
            // 巫恋: the round's first normal operator sold trades places with one in the shop
            Hook::Sold => for p in row.params("sell_char_swap_shop_char") {
                let sold = ev.piece.as_ref().unwrap().id;
                if self.d.ch(sold).is_golden || self.command_count("swap") > 0.0 { continue; }
                let mut slots = self.chess_slots();
                self.rng_meta.shuffle(&mut slots);
                slots.truncate(bnum(p.get("count"), 0.0) as usize);
                if slots.is_empty() { continue; }
                self.command_bump("swap");
                for i in slots {
                    let id = self.shop.slots[i].as_ref().unwrap().id;
                    let frozen = self.shop.frozen;
                    self.set_shop_slot(i, Some((Kind::Chess, sold, None, Some(frozen))));
                    self.acquire_chess(id, "command", true, false);
                }
                ev.gain = 0.0;
            },
            _ => {}
        }
    }

    /// bandProgress.js bandProgressView(ps): the strategy's counter next to its icon. The battle input carries it; nothing in
    /// the battle reads it
    pub fn band_progress(&self) -> Option<Value> {
        let s = self.command_row()?;
        let jn = crate::teach::jn;
        let param = |k: &str| s.buffs.iter().find(|b| b.key == k).map(|b| &b.p);
        let round = self.round as f64;
        let count = |k: &str| self.counter(k).trunc().max(0.0);
        let round_count = |k: &str| if self.counters.get(&format!("{}:r", k)).and_then(|x| x.as_f64()) == Some(round) { count(k) } else { 0.0 };
        let pos = |v: Option<&Value>| v.and_then(|x| x.as_f64()).filter(|x| x.is_finite() && x.trunc() > 0.0).map(|x| x.trunc());
        let of = |a: f64, n: f64| json!({ "current": jn(a), "total": jn(n) });
        let capped = |ty: &str, a: f64, n: f64| json!({ "progressType": ty, "progress": of(a.min(n), n) });
        if let Some(p) = param("refresh_shop_count_gain_coin_bond_char_chess") {
            let (total, limit) = (pos(p.get("refresh_count"))?, pos(p.get("max_count")));
            let awarded = round_count("band:chiave");
            let cur = if limit.is_some_and(|l| awarded >= l) { total } else { self.rc.refreshes as f64 % total };
            let mut v = json!({ "progress": of(cur, total) });
            if let Some(l) = limit { v["roundProgress"] = of(awarded, l); }
            return Some(v);
        }
        if let Some(p) = param("gain_bond_cnt_shop_up_discount") {
            let n = pos(p.get("count"))?;
            return if self.shop.level < self.d.max_shop_level() { Some(capped("shop-discount", count(&format!("command:discount:{}", self.shop.level)), n)) } else { None };
        }
        if let Some(p) = param("buy_bond_char_cnt_gain_equip") { let n = pos(p.get("count"))?; return Some(json!({ "progressType": "purchase", "progress": of(count(&format!("command:buy:{}", s.effect_id)) % n, n) })); }
        if let Some(p) = param("n_round_refresh_cnt_gain_coin") {
            let n = pos(p.get("refresh_count"))?;
            return if round % bnum(p.get("round"), f64::NAN) == 0.0 { Some(capped("refresh-income", self.rc.refreshes as f64, n)) } else { None };
        }
        if let Some(p) = param("promote_char_extra_award") { return Some(capped("promotion", self.command_count("promote"), pos(p.get("n"))?)); }
        if let Some(p) = param("promote_equip_extra_award") { return Some(capped("equipment-merge", self.command_count("equip"), pos(p.get("n"))?)); }
        if param("sell_char_swap_shop_char").is_some() { return Some(capped("exchange", self.command_count("swap"), 1.0)); }
        if let (Some(_), Unlock::Gold(n)) = (s.next, s.unlock) { return if n.is_finite() && n.trunc() > 0.0 { Some(capped("spend", self.stats.gold, n.trunc())) } else { None }; }
        if let Some(p) = param("buy_bond_char_gain_coin") { return Some(json!({ "progressType": "income", "progress": of(round_count("band:mlynar"), pos(p.get("max_count"))?) })); }
        if param("round_buy_bond_char_price").is_some() { return Some(json!({ "progressType": "discount", "progress": of(if self.counters.get("band:sciurus:r").and_then(|x| x.as_f64()) == Some(round) { 1.0 } else { 0.0 }, 1.0) })); }
        if param("shop_up_bond_refresh_once").is_some() { return Some(json!({ "progressType": "special-refresh", "remaining": jn(count("band:pepe:special")) })); }
        None
    }
}
