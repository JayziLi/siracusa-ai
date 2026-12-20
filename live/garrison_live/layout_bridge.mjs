// Persistent Node.js daemon for GarrisonLive (act3autochess@V3_1_1).
// Integrates BOTH:
//   1. Claude's placement mini-model (place_net1.json + SP_PLACE_K/SP_POS_TWIN/SP_HIDDEN_CHAIN/SP_POS_MORE)
//   2. Claude's exact garrisonFormula.js rules (formulaNext, moneyNext, formulaKeeps, formulaTrinkets, formulaWant, gainTarget)
//
// Commands (JSON-Lines over stdin/stdout):
//   {"cmd": "catalog"}
//   {"cmd": "preview", ...}
//   {"cmd": "formula_eval", ...}
//   {"cmd": "layout", ...}
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import readline from 'node:readline';

// Load env overrides from focus file (e.g. SP_PLACE_NET, SP_PLACE_K, SP_POS_TWIN, SP_HIDDEN_CHAIN)
// BEFORE importing bot.js so the placement mini-model initializes automatically!
const FOCUS_FILE = process.env.SP_FOCUS_FILE || '';
let focusTableLoaded = null;
if (FOCUS_FILE) {
  try {
    focusTableLoaded = JSON.parse(readFileSync(FOCUS_FILE, 'utf8'));
    if (focusTableLoaded?.env && typeof focusTableLoaded.env === 'object') {
      for (const [k, v] of Object.entries(focusTableLoaded.env)) {
        if (process.env[k] === undefined) process.env[k] = String(v);
      }
    }
  } catch { /* ignore */ }
}

process.env.SP_POS_MORE = process.env.SP_POS_MORE ?? '1';
process.env.SP_POS_TOL = process.env.SP_POS_TOL ?? '0.12';
process.env.SP_EVADE_TIMED = process.env.SP_EVADE_TIMED ?? '1';

const VERSION = process.env.ASP_SP_VERSION || 'act3autochess@V3_1_1';
const REPO = process.env.SP_REPO;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;

const quietLog = { info() {}, debug() {}, warn() {}, error() {}, log() {} };

const { getVersionData, setData, getData } = await import(R('server/data.js'));
const { DEFAULT_VERSION, versionById } = await import(R('shared/versions.js'));
const { rememberOfficialBounds } = await import(R('shared/plugins/officialBounds.js'));
if (!versionById(VERSION)) throw new RangeError(`Unknown version: ${VERSION}`);
if (VERSION !== DEFAULT_VERSION) {
  const d = getVersionData(VERSION, { log: quietLog });
  if (d.config?.version?.id !== VERSION) throw new Error(`Missing built data for ${VERSION}`);
  setData(d);
  rememberOfficialBounds(d);
}
const { Match } = await import(R('server/match/Match.js'));
const { Battle } = await import(R('server/sim/Battle.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
const { createBotPrepSteps } = await import(R('server/match/bot.js'));
const { pickRoundEntry } = await import(R('server/match/waves.js'));
const { createRng } = await import(R('server/sim/rng.js'));
const { bountyCard, tacticCard } = await import(R('server/match/choices.js'));

let gfMod = null;
try {
  gfMod = await import(R('server/match/garrisonFormula.js'));
} catch {
  gfMod = null;
}

const data = getData({ log: quietLog });

function previewVector(nextEnemies) {
  const out = new Array(12).fill(0);
  let n = 0, fly = 0, elite = 0, boss = 0, upper = 0, lower = 0, last = 0, hp = 0, atk = 0, def = 0, res = 0;
  const keys = new Set();
  for (const e of nextEnemies || []) {
    const k = e.count || 1;
    n += k;
    if (e.fly) fly += k;
    if (e.elite) elite += k;
    if (e.boss) boss = 1;
    if (e.gate === 'upper') upper += k;
    else lower += k;
    last = Math.max(last, e.t || 0);
    keys.add(e.enemyKey);
    const st = data.enemies?.[e.enemyKey]?.stats || data.enemies?.[e.enemyKey]?.attributes;
    if (st) {
      hp += k * (st.maxHp || 0);
      atk = Math.max(atk, st.atk || 0);
      def += k * (st.def || 0);
      res += k * (st.res ?? st.magicResistance ?? 0);
    }
  }
  out[0] = n / 60;
  out[1] = fly / 20;
  out[2] = elite / 10;
  out[3] = boss;
  out[4] = upper / 40;
  out[5] = lower / 40;
  out[6] = last / 120;
  out[7] = keys.size / 10;
  out[8] = Math.log10(1 + hp) / 7;
  out[9] = Math.log10(1 + atk) / 4;
  out[10] = n ? def / n / 1000 : 0;
  out[11] = n ? res / n / 100 : 0;
  return out;
}

/** every card a 机变 draft can show, with the texts the client prints on it */
function choiceList() {
  const { m } = getFormulaBaseMatch('mode_single_18');
  const cards = m.gd.choices?.cards || {};
  const plain = (t) => String(t || '').replace(/<[^>]*>/g, '');
  return [
    ...(cards.bounty || []).map((b) => ({ kind: 'bounty', id: b.effectId, name: b.name, desc: plain(b.desc), enemy: data.enemies?.[b.enemyKey]?.name ?? '', draft: b.draft !== false, rounds: bountyCard(m.gd, b).rounds })),
    ...(cards.tactic || []).map((t) => ({ kind: 'tactic', id: t.effectId, name: t.name, desc: plain(t.desc), draft: true })),
  ];
}

function buildCatalog() {
  const chessBase = Object.values(data.chess)
    .filter((x) => !x.isGolden)
    .sort((a, b) => (a.chessId < b.chessId ? -1 : 1));
  const bondIds = Object.keys(data.bonds);
  const itemBase = Object.values(data.items)
    .filter((x) => !x.isGolden)
    .sort((a, b) => (a.id < b.id ? -1 : 1));
  const bandIds = Object.keys(data.bands);
  const bossIds = Object.keys(data.bosses);
  const stageIds = Object.keys(data.stages);

  const chess = {};
  for (const [id, x] of Object.entries(data.chess)) {
    chess[id] = {
      id,
      baseId: x.baseId ?? id,
      name: x.name,
      tier: x.tier ?? x.level ?? 1,
      price: x.price ?? x.cost ?? (x.tier ?? 1),
      isGolden: !!x.isGolden,
      bonds: x.bonds || [],
      profession: x.profession || x.prof || '',
      mergeCount: x.mergeCount ?? 3,
      equipSlots: x.equipSlots ?? (x.isGolden ? 2 : 1),
    };
  }
  const bonds = {};
  for (const id of bondIds) {
    const b = data.bonds[id];
    bonds[id] = {
      id,
      name: b.name,
      isCore: !!b.isCore,
      thresholds: b.thresholds || [2],
    };
  }
  const items = {};
  for (const [id, x] of Object.entries(data.items)) {
    items[id] = {
      id,
      baseId: x.baseId ?? id,
      name: x.name,
      tier: x.tier ?? 1,
      price: x.price ?? x.cost ?? 1,
      isGolden: !!x.isGolden,
    };
  }
  const bands = {};
  for (const id of bandIds) {
    const b = data.bands[id];
    bands[id] = { id, name: b.name, effectName: b.effectName || '', sortId: b.sortId ?? 999 };
  }
  const bosses = {};
  for (const id of bossIds) bosses[id] = { id, name: data.bosses[id].name };
  const stages = {};
  for (const id of stageIds) {
    const st = data.stages[id];
    const norm = st.deployTiles?.normal || {};
    stages[id] = {
      id,
      name: st.name || id,
      melee: Array.isArray(norm.melee) ? norm.melee : [],
      ranged: Array.isArray(norm.rangedOnly) ? norm.rangedOnly : [],
    };
  }

  return {
    ok: true,
    version: VERSION,
    repo: REPO,
    placeNet: process.env.SP_PLACE_NET || '',
    enemyNames: [...new Set(Object.values(data.enemies || {}).map((e) => e?.name).filter(Boolean))],
    factionNames: Object.fromEntries(Object.entries(getFormulaBaseMatch('mode_single_18').m.gd.factions?.types || {}).map(([k, t]) => [k, t.name])),
    choiceCards: choiceList(),
    hasFormula: !!gfMod,
    chessOrder: chessBase.map((x) => x.chessId),
    bondOrder: bondIds,
    itemOrder: itemBase.map((x) => x.id),
    bandOrder: bandIds,
    bossOrder: bossIds,
    stageOrder: stageIds,
    chess,
    bonds,
    items,
    bands,
    bosses,
    stages,
  };
}

// Lightweight Match + PlayerState wrapper for fast (<2ms) garrisonFormula.js evaluation
let cachedEnv = null;
function getFormulaBaseMatch(modeId) {
  if (cachedEnv && cachedEnv.modeId === modeId) return cachedEnv;
  const sched = new VirtualScheduler();
  const m = new Match({
    roomCode: 'GFF',
    mode: 'solo',
    difficulty: data.config.modes[modeId].difficulty,
    modeId,
    version: VERSION,
    seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
    seed: 12345,
    data,
    log: quietLog,
    scheduler: sched,
    botRehearsal: 0,
    kitted: [],
    botStrategy: LEGACY_BOT,
    botStrategySeats: {},
    send: () => true,
    broadcast: () => {},
    onEnd: () => {},
  });
  m.start();
  const ps = m.players.get('ai_0');
  cachedEnv = { modeId, m, ps };
  return cachedEnv;
}

function evalFormula(req) {
  if (!gfMod) return { ok: false, error: 'garrisonFormula.js not available' };
  const modeId = req.mode && data.config?.modes?.[req.mode] ? req.mode : 'mode_single_18';
  const { m, ps } = getFormulaBaseMatch(modeId);

  const fCfg = req.formula ? Object.freeze({ ...gfMod.FORMULA_DEFAULTS, ...(typeof req.formula === 'object' ? req.formula : {}) }) : null;
  const mCfg = req.money ? Object.freeze({ ...gfMod.MONEY_DEFAULTS, ...(typeof req.money === 'object' ? req.money : {}) }) : null;
  const focus = req.focus || null;
  const ruled = fCfg && focus === fCfg.main ? fCfg : null;

  // Sync live state into ps/m
  m.round = Math.max(1, Number(req.round || 1));
  if (req.boss && data.bosses?.[req.boss]) m.bossId = req.boss;
  m.disabledBonds = Array.isArray(req.disabledBonds) ? [...req.disabledBonds] : [];
  ps.lp = Number(req.lp ?? 20);
  ps.funds = Number(req.funds ?? 0);
  if (req.bandId) ps.bandId = req.bandId;
  ps.shop.level = Math.max(1, Math.min(6, Number(req.shopLevel || 1)));
  ps.shop.freeRefreshes = Number(req.freeRefreshes || 0);
  ps.layers = { ...(req.layers || {}) };

  // Clear board/hand/temp and load live pieces & items
  for (const k of [...ps.board.keys()]) ps.board.delete(k);
  ps.hand.fill(null);
  if (Array.isArray(ps.temp)) ps.temp.fill(null);
  if (Array.isArray(ps.equipHand)) ps.equipHand.fill(null);

  const pieceByUid = new Map();
  const itemByUid = new Map();
  const reqPieces = req.pieces || [];
  let hIdx = 0;
  reqPieces.forEach((p, idx) => {
    const cid = typeof p === 'string' ? p : p.id;
    if (!data.chess?.[cid]) return;
    const obj = ps.newPiece('chess', cid);
    obj._liveIdx = idx;
    if (Array.isArray(p.item_ids)) {
      obj.items = p.item_ids.filter((iid) => data.items?.[iid]).map((iid) => ps.newPiece('item', iid));
    }
    pieceByUid.set(obj.uid, idx);
    if (p.at && Array.isArray(p.at) && p.at.length >= 2) {
      ps.board.set(`${p.at[0]},${p.at[1]}`, obj);
      obj.dir = p.at[2] || 'RIGHT';
    } else if (hIdx < ps.hand.length) {
      ps.hand[hIdx++] = obj;
    } else {
      ps.stow?.(obj);
    }
  });

  const reqItems = req.items || [];
  reqItems.forEach((iid, idx) => {
    if (!data.items?.[iid]) return;
    const obj = ps.newPiece('item', iid);
    obj._liveItemIdx = idx;
    itemByUid.set(obj.uid, idx);
    if (Array.isArray(ps.equipHand)) {
      const slot = ps.equipHand.findIndex((x) => x == null);
      if (slot >= 0) ps.equipHand[slot] = obj;
    } else if (hIdx < ps.hand.length) {
      ps.hand[hIdx++] = obj;
    } else {
      ps.stow?.(obj);
    }
  });

  // Load live shop & offer slots
  ps.shop.slots = (req.shopSlots || []).map((s) => {
    if (!s || s.sold) return null;
    return { kind: s.kind, id: s.id, price: Number(s.price ?? 0), basePrice: Number(s.price ?? 0), sold: false };
  });
  if (Array.isArray(req.offerSlots) && req.offerSlots.length) {
    const some = req.offerSlots.find((s) => s)?.id ?? Object.keys(data.chess)[0];
    ps.offers = [{ slots: req.offerSlots.map((s) => ({ kind: 'chess', id: s ? s.id : some, price: 0, sold: !s })) }];
  } else {
    ps.offers = [];
  }

  ps.recompute?.();

  let S = null;
  let keptIndices = [];
  let hiddenIndices = [];
  let wantOps = [];
  let action = null;
  let lateAction = null;
  let cmdTarget = null;
  let cmdTargetEnd = null;
  let cmdTargets = [];
  let cmdTargetsEnd = [];
  let investLit = false;

  if (ruled) {
    S = gfMod.formulaState(m, ps, ruled);
    investLit = !!S.investLit;
    const keptSet = gfMod.formulaKeeps(S);
    if (mCfg) for (const u of gfMod.moneyKeeps(m, ps, mCfg)) keptSet.add(u);
    keptIndices = [...keptSet].map((u) => pieceByUid.get(u)).filter((i) => i != null);
    if (ruled.hide > 0) {
      const hid = gfMod.formulaTrinkets(S);
      hiddenIndices = [...hid].map((u) => pieceByUid.get(u)).filter((i) => i != null);
    }
    if (ruled.plan > 0) {
      for (const x of Object.values(data.chess)) {
        if (!x.isGolden && gfMod.formulaWant(S, x.chessId) > 0) wantOps.push(x.chessId);
      }
    }
    // Evaluate Suzuran command targets (start-of-prep refresh vs end-of-prep layers) — ranked list of real <获得时> targets!
    if (ruled.cmd > 0 && req.commandUsable) {
      const validTargets = ps.allChess().filter((p) => {
        const rec = ps.gd.chess(p.id);
        return (rec?.garrisonIds || []).some((gid) => ps.gd.garrison(gid)?.eventType === 'SERVER_GAIN');
      });
      const scored = [];
      for (const vp of validTargets) {
        const fakeView = { usable: true, effectId: 'band_gain_cmd', targets: [{ uid: vp.uid }] };
        const t = gfMod.gainTarget(S, fakeView);
        if (t && t.value > 0) {
          const idx = pieceByUid.get(t.uid);
          if (idx != null) {
            scored.push({
              pieceIdx: idx,
              base: t.base,
              name: data.chess[t.base]?.name ?? t.base,
              refresh: !!t.refresh,
              value: t.value,
            });
          }
        }
      }
      scored.sort((a, b) => b.value - a.value);
      cmdTargetsEnd = scored;
      cmdTargets = scored.filter((x) => x.refresh);
      cmdTarget = cmdTargets[0] || null;
      cmdTargetEnd = cmdTargetsEnd[0] || null;
    }
  } else if (mCfg) {
    const keptSet = gfMod.moneyKeeps(m, ps, mCfg);
    keptIndices = [...keptSet].map((u) => pieceByUid.get(u)).filter((i) => i != null);
  }

  const translate = (x) => {
    if (!x || !x.intent) return null;
    const it = x.intent;
    const out = { t: it.t, why: x.why || '' };
    if (it.slot != null) out.slot = it.slot;
    if (it.idx != null) out.idx = it.idx;
    if (it.uid != null) out.pieceIdx = pieceByUid.get(it.uid) ?? -1;
    if (it.itemUid != null) out.itemIdx = itemByUid.get(it.itemUid) ?? -1;
    if (it.targetUid != null) out.targetIdx = pieceByUid.get(it.targetUid) ?? -1;
    return out;
  };

  const looking = ruled && Object.keys(ruled.invest || {}).length && S && S.investOn && !S.investLit && S.bondHeld.investShip.size < 3 ? S : null;
  const runNext = (last) => {
    const mon = mCfg && focus ? gfMod.moneyNext(m, ps, mCfg, focus, looking, last || !(ruled?.late > 0)) : null;
    const buy = ruled ? gfMod.formulaNext(m, ps, ruled, last) : null;
    return translate(last ? (buy || mon) : (mon || buy));
  };

  action = runNext(false);
  if (ruled?.late > 0) lateAction = runNext(true);

  return {
    ok: true,
    ruled: !!ruled,
    late: !!(ruled?.late > 0),
    investLit,
    action,
    lateAction,
    keptIndices,
    hiddenIndices,
    wantOps,
    cmdTarget,
    cmdTargetEnd,
    cmdTargets,
    cmdTargetsEnd,
    bonds: bondsView(ps),
  };
}

function bondsView(ps) {
  try {
    ps.recompute?.();
    return (ps.privateView?.()?.bonds || []).map((b) => ({ id: b.bondId, count: b.count || 0, tier: b.tier || 0, active: !!b.active, off: !!b.off, layers: b.layers || 0 }));
  } catch (e) {
    return { error: String(e?.message || e) };
  }
}

/** {kind, id} -> the card object the simulator's drafts use. */
function cardOf(gd, c) {
  if (!c) return null;
  const cards = gd.choices?.cards || {};
  if (c.kind === 'item') {
    const it = gd.item(c.id);
    return it ? { kind: 'item', id: c.id, name: it.name, desc: it.desc || '', tier: Number.isInteger(it.tier) ? it.tier : 1, price: 0 } : null;
  }
  if (c.kind === 'bounty') { const b = (cards.bounty || []).find((x) => x.effectId === c.id); return b ? bountyCard(gd, b) : null; }
  if (c.kind === 'tactic') { const t = (cards.tactic || []).find((x) => x.effectId === c.id); return t ? tacticCard(t) : null; }
  return null;
}

/** Every pick the official generator can make for a round: special entry x its normal x its elite. */
function possiblePicks(gd, round) {
  const half = round <= 7, out = [];
  const keys = (l) => { const k = (l || []).map((x) => (typeof x === 'string' ? x : x?.key)).filter((x) => x && gd.enemy(x)); return k.length ? k : [null]; };
  for (const e of Object.values(gd.factions?.entries || {})) {
    if (!!e.firstHalf !== half || !gd.enemy(e.key) || gd.inactiveEnemies.has(e.key)) continue;
    for (const normal of keys(e.N)) for (const elite of keys(e.E)) out.push({ type: e.type, key: e.key, normal, elite, fly: !!e.fly });
  }
  return out;
}
/** req.names = the enemy names on the client's list -> the pick whose simulated wave shows exactly those names. */
async function findWave(req) {
  const modeId = req.mode && data.config?.modes?.[req.mode] ? req.mode : 'mode_single_18';
  const { m } = getFormulaBaseMatch(modeId);
  const nameOf = (k) => (k ? data.enemies?.[k]?.name ?? k : null);
  const seen = new Set(req.names || []);
  const types = new Set([...(req.factions || []), 'SPECIAL']);
  const has = (k, w) => (k && seen.has(nameOf(k)) ? w : 0);
  const cands = possiblePicks(m.gd, req.round)
    .map((p) => ({ p, s: has(p.key, 3) + has(p.normal, 2) + has(p.elite, 2) + (types.has(p.type) ? 0.5 : 0) }))
    .sort((a, b) => b.s - a.s);
  let best = null;
  // 隐秘核心: which hidden leader it is shows in the names too
  let hiddenBoss = null, hits = 0;
  if (req.round === m.gd.hiddenRound && m.gd.hiddenRound !== m.gd.bossRound) {
    for (const id of Object.keys(data.bosses)) {
      const r = await runLayout({ ...req, cmd: 'preview', hiddenBoss: id });
      const n = (r.enemies || []).filter((e) => seen.has(e.name)).length;
      if (n > hits) { hits = n; hiddenBoss = id; }
    }
  }
  for (const { p, s } of cands.slice(0, 14)) {
    const r = await runLayout({ ...req, cmd: 'preview', pick: p, hiddenBoss });
    const got = new Set((r.enemies || []).map((e) => e.name));
    const both = [...got].filter((x) => seen.has(x)).length;
    const j = both / Math.max(1, new Set([...got, ...seen]).size);
    if (!best || j > best.match + 1e-9) best = { ok: true, pick: p, hiddenBoss, match: j, names: [...got], preview: r.preview, s };
    if (j === 1) break;
  }
  return best || { ok: false, error: 'no pick' };
}
/** Put the enemies seen in the real client (req.enemies = enemy keys) / the briefing's types (req.factions) into the match. */
function setRealWave(m, req, round) {
  const sched = m.factions?.schedule;
  if (!sched) return null;
  if (req.pick && typeof req.pick === 'object' && req.pick.key) {
    sched.picks[round] = { round, firstHalf: round <= 7, ...req.pick };
    return sched.picks[round];
  }
  if (Array.isArray(req.factions) && req.factions.length) {
    const cur = sched.picks[round];
    if (cur && cur.type !== 'SPECIAL' && !req.factions.includes(cur.type)) {
      const type = req.factions[round % req.factions.length];
      sched.picks[round] = pickRoundEntry(m.gd, createRng(1000 + round), type, round) || cur;
    }
  }
  return sched.picks[round];
}

// The layout half of the prep exactly as the simulator's garrison-rl bot runs it (botGarrisonRL.js LAYOUT_ONLY): the policy
// and the rules have shopped, so nothing is bought or sold here; arrange -> equip -> arrange with the rehearsal.
const noop = () => {};
// eslint-disable-next-line require-yield
const none = function* () { return null; };
const LAYOUT_ONLY = createBotPrepSteps({ sellJunk: noop, buyLoopSteps: none, levelUp: noop, planSpendSteps: none, spendDown: noop, maybeFreeze: noop });

/** The plan the layout works for: botGarrisonRL.js designate. */
function setPlan(m, ps, req, round) {
  if (!req.focus) return;
  const gd = ps.gd || m.gd;
  const bonds = [Object.freeze({ id: req.focus, priority: 5 })];
  const f = req.formula && gfMod ? Object.freeze({ ...gfMod.FORMULA_DEFAULTS, ...(typeof req.formula === 'object' ? req.formula : {}) }) : null;
  const money = req.money && gfMod ? Object.freeze({ ...gfMod.MONEY_DEFAULTS, ...(typeof req.money === 'object' ? req.money : {}) }) : null;
  const ruled = f && req.focus === f.main ? f : null;
  const S = ruled ? gfMod.formulaState(m, ps, ruled) : null;
  if (ruled && ruled.plan > 0) {
    for (const x of ['investShip', 'swiftShip', 'miraShip'].filter((id) => !gd.modeInactiveBonds.has(id))) {
      if (x !== 'swiftShip' || (ruled.planSwift > 0 && round >= ruled.planSwift)) bonds.push(Object.freeze({ id: x, priority: x === 'swiftShip' ? 3 : 0 }));
    }
    // 2026-12-09 (Claude): 远见 / 奥术 under the new rules (garrisonFormula.js formulaPlan, = sp-gym-s designate); off unless
    // the focus table's formula sets visi / arc
    if (typeof gfMod.formulaPlan === 'function') {
      try { for (const x of gfMod.formulaPlan(S)) if (bonds.length < 8 && !bonds.some((y) => y.id === x.id)) bonds.push(Object.freeze(x)); } catch { /* the plan without them */ }
    }
  } else for (const x of req.smalls || []) if (x && x !== req.focus && bonds.length < 8) bonds.push(Object.freeze({ id: x, priority: 3 }));
  const looking = !!(S && Object.keys(ruled.invest || {}).length && S.investOn && !S.investLit && S.bondHeld.investShip.size < 3);
  const keep = money ? { items: Object.freeze({ keep: Object.freeze(gfMod.heldItems(gd, round < money.hold && looking)) }) } : {};
  ps._botSelf = { round: m.round, plan: Object.freeze({ bonds: Object.freeze(bonds), ...keep }) };
  if (ruled || money) {
    const kept = ruled ? gfMod.formulaKeeps(S) : new Set();
    if (money) for (const u of gfMod.moneyKeeps(m, ps, money)) kept.add(u);
    ps._advisorBought = { round: m.round, uids: kept, refreshStart: ps.stats.refreshes };
  }
}

/** 潜能 / 练度 of the account's operators ({ [charId]: { potential 1-6, cultivate 0-3 } }); `all` = every operator not named. */
function accountOps(o) {
  if (!o) return null;
  const out = {};
  for (const x of Object.values(data.chess)) if (x.charId && !x.isDiy && (o[x.charId] || o.all)) out[x.charId] = { ...(o.all || {}), ...(o[x.charId] || {}) };
  return out;
}

async function runLayout(req) {
  const modeId = req.mode && data.config?.modes?.[req.mode] ? req.mode : 'mode_single_18';
  const targetRound = Math.max(1, Number(req.round || 1));
  let out = null, failed = null;
  let pcs = [], its = [], preview = null;

  const strategy = defineBotStrategy({
    id: 'glive',
    base: LEGACY_BOT,
    *prepBegin(m, ps, o) {
      if (req.rehearsal != null) m.botRehearsal = Number(req.rehearsal);
      // nothing of the simulated match's own past: only what the real client shows
      ps.bounties = [];
      for (const id of req.bounties || []) {
        const card = (m.gd.choices?.cards?.bounty || []).find((x) => x.effectId === id);
        if (card) m.addBounty(ps, card);
      }
      ps.funds = 0;
      ps.offers = [];
      ps._botFaHunt = m.round;
      ps.layers = { ...(req.layers || {}) };
      if (req.lp != null) ps.lp = Math.max(1, Number(req.lp));
      if (req.bandId && data.bands?.[req.bandId]) ps.bandId = req.bandId;
      if (req.shopLevel) ps.shop.level = Math.max(1, Math.min(6, Number(req.shopLevel)));
      const want = req.skills ? { ...(focusTableLoaded?.loadout || {}), ...req.skills } : focusTableLoaded?.loadout; // req.skills = the client's 调度手册
      if (want) {
        const lo = { ...(ps.loadout || {}) };
        for (const x of Object.values(data.chess)) if (!x.isGolden && want[x.name] && x.visible !== false && !x.isHidden && !x.isDiy) lo[x.chessId] = Object.freeze({ skill: want[x.name] - 1, module: null });
        ps.loadout = Object.freeze(lo);
      }
      if (req.ops) ps.ops = Object.freeze(accountOps(req.ops)); // a bot seat ignores seat.ops
      for (const k of [...ps.board.keys()]) ps.board.delete(k);
      ps.hand.fill(null);
      if (Array.isArray(ps.temp)) ps.temp.fill(null);
      if (Array.isArray(ps.equipHand)) ps.equipHand.fill(null);
      ps.invalidateDeployMap?.();
      ps._deployMap = null;
      if (Array.isArray(req.blocked) && req.blocked.length) {
        const dm = ps.deployMap();
        for (const k of req.blocked) dm.delete(k);
      }

      const reqs = (req.pieces || []).map((x) => (typeof x === 'string' ? { id: x } : x));
      pcs = reqs.map((x, i) => {
        const p = ps.newPiece('chess', x.id);
        p._req = i;
        p.items = (x.item_ids || []).filter((iid) => data.items?.[iid]).map((iid) => ps.newPiece('item', iid));
        return p;
      });
      let h = 0;
      pcs.forEach((p) => {
        if (h < ps.hand.length) ps.hand[h++] = p;
        else ps.stow(p);
      });
      if (Number.isInteger(req.deployCap)) ps.deployCapBonus = req.deployCap - ps.gd.deployCap;
      reqs.forEach((x, i) => { if (x.at) ps.move(pcs[i].uid, { area: 'board', row: x.at[0], col: x.at[1] }, x.at[2] || 'RIGHT'); });
      for (const t of req.tokens || []) {
        const tk = [...ps.hand, ...(ps.temp || [])].find((p) => p && p.kind === 'token' && p.id === t.id && p.ownerUid === pcs[t.i]?.uid);
        if (tk) ps.move(tk.uid, { area: 'board', row: t.row, col: t.col }, t.dir || 'RIGHT');
      }
      its = (req.items || []).filter((id) => data.items?.[id]).map((id, k) => {
        const p = ps.newPiece('item', id);
        p._item = k;
        ps.stow(p);
        return p;
      });
      ps.recompute?.();
      setPlan(m, ps, req, targetRound);

      if (req.cmd === 'pick_card') {
        const cards = (req.cards || []).map((c) => cardOf(m.gd, c));
        const avail = cards.map((c, i) => (c ? i : -1)).filter((i) => i >= 0);
        out = { ok: avail.length > 0, idx: avail.length ? LEGACY_BOT.pickCard(m, ps, cards, avail) : -1, cards: cards.map((c) => c && { kind: c.kind, id: c.id, name: c.name }) };
        return null;
      }
      const next = ps.privateView?.()?.nextEnemies || [];
      preview = previewVector(next);
      if (req.cmd === 'preview') {
        out = { ok: true, stage: m.stageId, round: m.round, preview, pick: m.factions?.schedule?.picks?.[m.round] ?? null,
          enemies: [...new Set(next.map((e) => e.enemyKey))].map((k) => ({ key: k, name: data.enemies?.[k]?.name ?? k })) };
        return null;
      }
      if (req.cmd === 'fight') return null; // the board stands as given: the battle itself is the answer
      return yield* LAYOUT_ONLY.prepBegin(m, ps, o);
    },
    *prepEnd(m, ps, job) {
      if (out || req.cmd === 'fight') return null;
      yield* LAYOUT_ONLY.prepEnd(m, ps, job);
      const equips = [], placed = [], hand = [], seen = new Set();
      for (const pc of ps.allChess()) {
        if (pc._req == null) continue;
        for (const it of pc.items || []) if (it._item != null) equips.push({ item: it._item, piece: pc._req });
      }
      for (const [key, p] of ps.board) {
        if (p.kind !== 'chess' || p._req == null) continue;
        const [row, col] = key.split(',').map(Number);
        placed.push({ i: p._req, id: p.id, row, col, dir: p.dir || 'RIGHT' });
        seen.add(p._req);
      }
      const tokens = [];
      for (const [key, p] of ps.board) {
        if (p.kind !== 'token') continue;
        const [row, col] = key.split(',').map(Number);
        tokens.push({ i: pcs.find((x) => x.uid === p.ownerUid)?._req ?? -1, id: p.id, name: data.tokens?.[p.id]?.name ?? p.id, row, col, dir: p.dir || 'RIGHT' });
      }
      for (const p of [...ps.hand, ...(ps.temp || [])]) if (p && p._req != null) { hand.push(p._req); seen.add(p._req); }
      out = { ok: true, stage: m.stageId, round: m.round, boss: m.bossId, placed, tokens, hand, sold: pcs.map((p) => p._req).filter((i) => !seen.has(i)), deployCap: ps.deployCap, equips, preview };
      return null;
    },
  });

  const sched = new VirtualScheduler();
  const m = new Match({
    roomCode: 'GLV',
    mode: 'solo',
    difficulty: data.config.modes[modeId].difficulty,
    modeId,
    version: VERSION,
    seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
    seed: req.seed ?? 12345,
    data,
    log: { ...quietLog, error: (...a) => { failed ??= a.map((x) => String(x?.stack || x)).join(' ').slice(0, 400); } },
    scheduler: sched,
    botRehearsal: 0,
    kitted: [],
    botStrategy: strategy,
    botStrategySeats: {},
    send: () => true,
    broadcast: () => {},
    onEnd: () => {},
  });
  const dress = () => {
    if (req.boss && data.bosses?.[req.boss]) m.bossId = req.boss;
    if (req.hiddenBoss && data.bosses?.[req.hiddenBoss]) m.hiddenBossId = req.hiddenBoss;
    if (req.stage && data.stages?.[req.stage]) {
      m.stageId = req.stage;
      m.stage = m.gd.stage(req.stage);
    }
    setRealWave(m, req, targetRound);
    if (Array.isArray(req.disabledBonds)) m.disabledBonds = [...req.disabledBonds];
  };
  let events = null;
  // a 狼群 / 指挥中心 the player left on the bench does not fight in the real client; the simulator would summon it anyway
  if (!Battle.prototype.__tac) {
    const tac = Battle.prototype.findTacticalPoint;
    Battle.prototype.findTacticalPoint = function (u) { return Battle.prototype.__noTac ? null : tac.call(this, u); };
    Battle.prototype.__tac = true;
  }
  Battle.prototype.__noTac = req.cmd === 'fight' && !!req.noTactical;
  // 访问团持盾者: in the real client the whole field counts as 封冻 (its white shield shows about 6 s after it spawns),
  // the simulator leaves the talent out: every 3 s DEF +10 % and RES +5, at most 10 times
  if (!Battle.prototype.__cold) {
    const sp = Battle.prototype.spawnEnemy;
    Battle.prototype.spawnEnemy = function (...q) {
      const e = sp.apply(this, q);
      const bb = e?.defId === 'enemy_1387_winshd' && Battle.prototype.__coldOn ? data.enemies?.[e.defId]?.talents?.bb : null;
      if (bb) {
        let n = 0;
        const tm = this.every(bb['ColdShield.interval'], () => {
          if (!e.alive || n >= bb['ColdShield.max_stack_cnt']) { tm.cancel(); return; }
          n++;
          this.addBuff(e, { key: 'live:coldShield', refresh: 'replace', persist: true, mods: { defFlat: e.base.def * bb['ColdShield.def'] * n, resFlat: bb['ColdShield.magic_resistance'] * n } });
        });
      }
      return e;
    };
    Battle.prototype.__cold = true;
  }
  Battle.prototype.__coldOn = req.coldShield !== false;
  if (req.cmd === 'fight' && req.timeline) {
    events = [];
    const seenB = new WeakSet();
    Battle.prototype.__log = (b, what, u, k) => {
      if (req.buffs && !seenB.has(b)) {
        seenB.add(b);
        events.push(['BUFFS', b.time, [...b.units].filter((x) => x.side === 'ally').map((x) => ({ name: x.def?.name, base: x.def?.stats, s: { hp: x.s?.maxHp, atk: x.s?.atk, def: x.s?.def, aspd: x.s?.aspd }, buffs: (x.buffs || []).map((q) => ({ key: q.key, mods: q.mods, stacks: q.stacks, flags: q.flags ? Object.keys(q.flags) : undefined })) }))]);
      }
      events.push([Math.round(b.time * 10) / 10, what, u.def?.name ?? u.name ?? u.enemyKey ?? u.defId ?? '?', u.side, k?.def?.name ?? k?.name ?? null, Math.round(u.s?.maxHp ?? 0), Math.round(u.s?.atk ?? 0), Math.round(u.s?.def ?? 0)]);
    };
    if (!Battle.prototype.__wrapped) {
      const { _remove: rm, leak: lk } = Battle.prototype;
      Battle.prototype._remove = function (u, why, k, ...a) { Battle.prototype.__log?.(this, why, u, k); return rm.call(this, u, why, k, ...a); };
      Battle.prototype.leak = function (e, ...a) { Battle.prototype.__log?.(this, 'LEAK', e, null); return lk.call(this, e, ...a); };
      Battle.prototype.__wrapped = true;
    }
  } else Battle.prototype.__log = null;
  if (req.cmd === 'fight') {
    const settle0 = m.settle;
    m.settle = function (...a) {
      const ps = [...m.players.values()][0];
      const r = m.lastResults?.get(ps.playerId) || {};
      const lp0 = ps.lp;
      const lk = (r.leaked || []).filter((l) => l && l.counted !== false);
      const ret = settle0.apply(m, a);
      if (m.round === targetRound && out == null) {
        out = { ok: true, round: m.round, leaks: lk.length, lost: lp0 - ps.lp, killed: r.killed ?? null, total: r.total ?? null, deaths: r.deaths ?? null,
          leaked: lk.map((l) => data.enemies?.[l.enemyKey]?.name ?? l.enemyKey), onBoard: ps.board.size, secs: r.seconds ?? r.time ?? null,
          stats: (r.unitStats || []).slice(0, 12), events };
      }
      return ret;
    };
    // the leader battles (R14, R15) end in _finishFinal: won, HP the leader has left, team life lost
    const trace = [];
    if (req.poolTrace) {
      const tick0 = m._bossTick;
      m._bossTick = function (runner) {
        const r = tick0.call(m, runner), t = runner.time, pool = m.bossPool;
        if (pool && t >= trace.length * req.poolTrace) {
          const bt = m.fields?.[0]?.battle, by = {};
          for (const u of bt?.units || []) if (u.side === 'ally') by[u.def?.name ?? u.defId] = (by[u.def?.name ?? u.defId] || 0) + Math.round(u.stats?.dmg ?? u.dmgDealt ?? 0);
          const lead = [...(bt?.units || [])].filter((u) => u.side === 'enemy' && (u.isBoss || u.boss || u.def?.boss)).map((u) => ({ n: u.def?.name ?? u.defId, pos: [u.x, u.y].map((v) => Math.round((v ?? 0) * 10) / 10), def: Math.round(u.s?.def ?? 0), res: Math.round(u.s?.res ?? 0) }));
          trace.push([Math.round(t), Math.round(pool.hp), pool.maxHp, Math.round(m.teamLp ?? 0), lead, by]);
        }
        return r;
      };
    }
    const final0 = m._finishFinal;
    m._finishFinal = function (hidden, resultOf) {
      const ps = [...m.players.values()][0];
      const pool = m.bossPool, left = pool ? Math.max(0, pool.hp) / Math.max(1, pool.maxHp) : null, over = m.overtimeApplied || 0, secs = m.fields?.[0]?.battle?.time ?? m.runner?.time ?? null;
      const ret = final0.call(m, hidden, resultOf);
      if (m.round === targetRound && out == null) {
        const r = m.lastResults?.get(ps.playerId) || {};
        const win = m._finalEnding ? m._finalEnding === 'cleared' : left === 0;
        const lk = (r.leaked || []).filter((l) => l && l.counted !== false);
        out = { ok: true, round: m.round, final: true, win, bossLeft: left, boss: m.round === m.gd.bossRound ? m.bossId : m.hiddenBossId, leaks: lk.length, lost: Math.round((ps.lpAtFinal ?? 0) - Math.max(0, m.teamLp ?? 0)), over,
          killed: r.killed ?? null, total: r.total ?? null, deaths: r.deaths ?? null, leaked: lk.map((l) => data.enemies?.[l.enemyKey]?.name ?? l.enemyKey), onBoard: ps.board.size, secs, ...(req.poolTrace ? { trace } : {}), stats: (r.unitStats || []).slice(0, 14), events };
      }
      return ret;
    };
  }
  dress();
  // straight to the asked round: no empty battles before it (they also ended every match at the leader, so round 15 never came)
  m.afterBattleCheck = () => {
    dress();
    m.startRound(targetRound, () => { if (m.round === m.gd.hiddenRound && m.gd.hiddenRound !== m.gd.bossRound && m.teamLp == null) m._openTeamLp(); });
  };
  m.start();
  let steps = 0;
  while (out == null && steps++ < 2e6) {
    if (!sched.runNext()) break;
  }
  m.dispose?.();
  return out || { ok: false, error: `layout did not complete (round ${m.round}) ${failed || ''}` };
}

async function handle(req) {
  if (req.cmd === 'catalog') return buildCatalog();
  if (req.cmd === 'formula_eval') return evalFormula(req);
  if (req.cmd === 'wave') return await findWave(req);
  return await runLayout(req);
}

const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  try {
    const res = await handle(JSON.parse(line));
    process.stdout.write(JSON.stringify(res) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(e?.stack || e).slice(0, 600) }) + '\n');
  }
}
