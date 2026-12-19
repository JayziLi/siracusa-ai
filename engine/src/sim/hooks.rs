//! server/sim/battle/hooks.js: the hook bus (on / off / offOwner / emit), timers (after / every, run at each tick
//! start) and the callback depth guard. Content handlers are Rc closures; their state lives in captured RefCells.
use super::{Battle, UId};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

/// who registered a hook / timer (JS `opts.owner`: a unit or any other object)
#[derive(Clone, Debug, PartialEq)]
pub enum Owner { None, Unit(UId), Tag(Rc<str>) }

/// the event object handlers read and write (JS: a per-event plain object)
#[derive(Default, Clone)]
pub struct Ctx {
    pub unit: Option<UId>, pub source: Option<UId>, pub target: Option<UId>, pub killer: Option<UId>, pub victim: Option<UId>,
    pub enemy: Option<UId>, pub attacker: Option<UId>, pub credit: Option<UId>, pub targets: Vec<UId>, pub initial: bool, pub reason: Option<super::name::Name>,
    pub dying: bool, pub dt: f64, pub status: Option<super::name::Name>, pub duration: f64, pub value: Value, pub entered: bool,
    pub cancel: bool, pub stop_propagation: bool, pub keep: bool, pub is_skill: bool, pub amount: f64,
    pub info: Option<Rc<RefCell<super::attack::DamageInfo>>>, pub buff: Option<super::BuffRef>, pub result: Option<Value>,
    /// 'damaged': the damage type
    pub typ: Option<super::name::Name>,
    pub extra: super::mem::Mem,
    /// hpDamage ctx.transfers (attack/transfer.js reserveTransfer): the shares reserved from this hit
    pub transfers: Option<Rc<RefCell<super::attack::Transfers>>>,
}

pub type HookFn = Rc<dyn Fn(&mut Battle, &mut Ctx)>;
/// (what emit reads comes first)
#[repr(C)]
pub struct Hook { pub f: HookFn, pub removed: Cell<bool>, pub once: bool, pub priority: f64, pub owner: Owner, pub seq: u64, pub name: super::name::Name }
pub type HookRef = Rc<Hook>;

/// the hash of every map with string keys: hook names, memory fields and JSON records are looked up on each event
pub type FxBuild = serde_json::keyhash::KeyBuild;
pub const EVENTS: usize = 64;
/// the place of an event's list; inlined, so a constant name folds to a constant. A name that is not here has its list in
/// `Hooks::other`
#[inline(always)]
pub fn event(name: &str) -> Option<usize> {
    Some(match name {
        "tick" => 0, "deploy" => 1, "hit" => 2, "death" => 3, "damaged" => 4, "beforeAttack" => 5, "attack" => 6, "battleStart" => 7, "fatal" => 8, "heal" => 9,
        "kill" => 10, "skillStart" => 11, "beforeStatus" => 12, "elementHit" => 13, "elementBurst" => 14, "skillEnd" => 15, "statusApplied" => 16, "dodge" => 17,
        "blocked" => 18, "hpDamage" => 19, "modifierApplied" => 20, "damageOutput" => 21, "damageCalculate" => 22, "enemyLeak" => 23, "spGain" => 24, "enemySpawn" => 25,
        "dollSwap" => 26, "bondLayersChanged" => 27, "ammoUsed" => 28, "damageApplied" => 29, "lpLoss" => 30, "hpChanged" => 31, "merchantPay" => 32, "layerGain" => 33,
        "unblocked" => 34, "projectileStep" => 35, "enemyAttackStart" => 36, "battleEnd" => 37, "palsyTrigger" => 38, "damageApplying" => 39, "bardRegen" => 40,
        "boomerangCaught" => 41, "damageBeforeApply" => 42, "block" => 43, "dollSwitch" => 44, "damageCalculateTarget" => 45, "tempLayerChange" => 46, "summonKill" => 47,
        "tempLayerGain" => 48, "elementApplied" => 49, _ => return None,
    })
}
pub type HookList = Rc<Vec<HookRef>>;
/// the hook lists by event (never an empty one); a list is copy-on-write (emit iterates a snapshot by sharing the Rc — on /
/// off copy it only while an emit holds it)
pub struct Hooks { pub lists: [Option<HookList>; EVENTS], pub other: HashMap<String, HookList, FxBuild> }
impl Default for Hooks { fn default() -> Self { Hooks { lists: [const { None }; EVENTS], other: HashMap::default() } } }
impl Hooks {
    #[inline(always)] pub fn has(&self, name: &str) -> bool { match event(name) { Some(i) => self.lists[i].is_some(), None => self.other.contains_key(name) } }
    fn list(&mut self, name: &str) -> &mut HookList {
        match event(name) { Some(i) => self.lists[i].get_or_insert_with(Default::default), None => self.other.entry(name.to_string()).or_default() }
    }
    /// takes the hooks for which `f` says so out of every list and marks them removed
    pub fn drop_where(&mut self, f: impl Fn(&Hook) -> bool) {
        let take = |l: &mut HookList| {
            if !l.iter().any(|h| f(h)) { return false; }
            let l = Rc::make_mut(l);
            l.retain(|h| if f(h) { h.removed.set(true); false } else { true });
            l.is_empty()
        };
        for l in self.lists.iter_mut() { if l.as_mut().map(|l| take(l)).unwrap_or(false) { *l = None; } }
        self.other.retain(|_, l| !take(l));
    }
}

pub type SchedFn = Rc<dyn Fn(&mut Battle, &SchedRef)>;
pub struct SchedState { pub due: f64, pub cancelled: bool, pub count: u64 }
pub struct Sched { pub f: SchedFn, pub owner: Owner, pub interval: f64, pub seq: u64, pub holds_battle: bool, pub st: Rc<RefCell<SchedState>> }
pub type SchedRef = Rc<RefCell<SchedState>>;
/// run_scheduled's lists of one tick: (due, sequence, place) and what to call, empty between the ticks
pub type SchedScratch = (Vec<(f64, u64, usize)>, Vec<(SchedFn, f64, SchedRef)>);

impl Battle {
    /// on(name, fn, { priority, owner, once })
    pub fn on(&mut self, name: &str, f: HookFn, priority: f64, owner: Owner, once: bool) -> HookRef {
        self.hook_seq += 1;
        let h = Rc::new(Hook { name: super::name::Name::run(name), f, priority, owner, seq: self.hook_seq, removed: Cell::new(false), once });
        let list = Rc::make_mut(self.hooks.list(name));
        let mut i = list.len();
        while i > 0 && list[i - 1].priority < h.priority { i -= 1; }
        list.insert(i, h.clone());
        h
    }
    /// off(handle)
    pub fn off_handle(&mut self, h: &HookRef) {
        h.removed.set(true);
        if !self.hooks.has(&h.name) { return; }
        let rc = self.hooks.list(&h.name);
        if let Some(i) = rc.iter().position(|x| Rc::ptr_eq(x, h)) { Rc::make_mut(rc).remove(i); }
        if rc.is_empty() { match event(&h.name) { Some(i) => self.hooks.lists[i] = None, None => { self.hooks.other.remove(h.name.as_str()); } } }
    }
    /// offOwner(owner): every hook and scheduled callback registered with `owner`
    pub fn off_owner(&mut self, owner: &Owner) {
        self.hooks.drop_where(|h| &h.owner == owner);
        for s in &self.sched { if &s.owner == owner { s.st.borrow_mut().cancelled = true; } }
    }
    #[inline(always)] pub fn has_hook(&self, name: &str) -> bool { self.hooks.has(name) }
    /// emit(name, ctx): over a snapshot of the list (handlers may add / remove hooks); depth-guarded
    #[inline(always)]
    pub fn emit(&mut self, name: &str, ctx: &mut Ctx) {
        if self.lc_on { crate::layercap::note_event(self, name, ctx); }
        let list = match event(name) { Some(i) => self.hooks.lists[i].as_ref(), None => self.hooks.other.get(name) };
        let list = match list { Some(l) => Rc::clone(l), None => return };
        self.emit_list(list, name, ctx)
    }
    #[inline(never)]
    fn emit_list(&mut self, list: HookList, name: &str, ctx: &mut Ctx) {
        if self.emit_depth >= super::MAX_HOOK_DEPTH { self.handler_error(&format!("hookDepth:{}", name)); return; }
        self.emit_depth += 1;
        for h in list.iter() {
            if h.removed.get() { continue; }
            (h.f)(self, ctx);
            if h.once { self.off_handle(h); }
            if ctx.stop_propagation { break; }
        }
        self.emit_depth -= 1;
    }
    /// _safe(fn): a content callback inside the shared depth guard
    pub fn safe<R>(&mut self, label: &str, f: impl FnOnce(&mut Battle) -> R) -> Option<R> {
        if self.emit_depth >= super::MAX_HOOK_DEPTH { self.handler_error(&format!("hookDepth:{}", label)); return None; }
        self.emit_depth += 1;
        let r = f(self);
        self.emit_depth -= 1;
        Some(r)
    }
    /// after(seconds, fn, { owner, holdsBattle })
    pub fn after(&mut self, seconds: f64, f: SchedFn, owner: Owner, holds_battle: bool) -> SchedRef {
        self.sched_seq += 1;
        let st = Rc::new(RefCell::new(SchedState { due: self.time + crate::jsmath::max(0.0, if seconds.is_nan() { 0.0 } else { seconds }), cancelled: false, count: 0 }));
        self.sched.push(Sched { f, owner, interval: 0.0, seq: self.sched_seq, holds_battle, st: st.clone() });
        st
    }
    /// every(seconds, fn, { owner, immediate })
    pub fn every(&mut self, seconds: f64, f: SchedFn, owner: Owner, immediate: bool) -> SchedRef {
        let iv = crate::jsmath::max(super::TICK, if seconds.is_nan() || seconds == 0.0 { super::TICK } else { seconds });
        self.sched_seq += 1;
        let st = Rc::new(RefCell::new(SchedState { due: self.time + if immediate { 0.0 } else { iv }, cancelled: false, count: 0 }));
        self.sched.push(Sched { f, owner, interval: iv, seq: self.sched_seq, holds_battle: false, st: st.clone() });
        st
    }
    /// _runScheduled()
    #[inline(never)] pub fn run_scheduled(&mut self) {
        if self.sched.is_empty() { return; }
        let now = self.time + 1e-9;
        let mut cancelled = 0;
        let (mut due, mut entries) = std::mem::take(&mut self.sched_scratch);
        for (i, s) in self.sched.iter().enumerate() {
            let st = s.st.borrow();
            if st.cancelled { cancelled += 1; continue; }
            if st.due <= now { due.push((st.due, s.seq, i)); }
        }
        if due.is_empty() { self.sched_scratch = (due, entries); if cancelled > 0 { self.compact_due(); } return; }
        // (the sequence numbers differ: no two entries are equal)
        due.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        entries.extend(due.iter().map(|&(_, _, i)| (self.sched[i].f.clone(), self.sched[i].interval, self.sched[i].st.clone())));
        due.clear();
        for (f, interval, st) in entries.drain(..) {
            if st.borrow().cancelled { continue; }
            if interval > 0.0 {
                let mut n = 0;
                while st.borrow().due <= now && !st.borrow().cancelled && n < 8 {
                    n += 1;
                    st.borrow_mut().count += 1;
                    let s2 = st.clone();
                    self.safe("every", |b| f(b, &s2));
                    st.borrow_mut().due += interval;
                }
                if st.borrow().due <= now { st.borrow_mut().due = self.time + interval; }
            } else {
                st.borrow_mut().cancelled = true;
                let s2 = st.clone();
                self.safe("after", |b| f(b, &s2));
            }
        }
        self.sched_scratch = (due, entries);
        self.compact_due();
    }
    fn compact_due(&mut self) { self.sched.retain(|s| !s.st.borrow().cancelled); }
    pub fn has_pending_enemy_schedules(&self) -> bool { self.sched.iter().any(|s| !s.st.borrow().cancelled && s.holds_battle) }
}
