// SPDX-License-Identifier: GPL-3.0-or-later
// OPS15 Siracusa live bridge: wraps GarrisonLive's layout_bridge.mjs and adds:
//   - econ_encode: exact AlphaArk AttnNet tokenizer + candidate enumeration matching scripts/ops15/gain_bridge.mjs
//   - suzuran_obs: exact v042 commandView(ps) targets matching gain_policy.features()
//   - layout: AlphaArk greedy b placement + engine_v4 Suzuran front-tile adjustment (front_adjust.mjs)
//   - field / pick_card / catalog / preview / wave / fight: preserved with exact v042 rules
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';

const live = pathToFileURL(process.env.OPS15_LIVE_LAYOUT);
const alpha = new URL('../../../downloads/alpha-ark/training/demo/upeval_ai.mjs', import.meta.url);
const candidates = new URL('../econ/full/cands.mjs', alpha);
const attnMod = new URL('../econ/full/attn/attn.mjs', alpha);
const scoreMod = new URL('../econ/score7.mjs', alpha);
const frontMod = new URL('../rust_gain/front_js/front.mjs', import.meta.url);
const placesMod = new URL('./places.mjs', import.meta.url);
const placesSrc = await import(placesMod.href);
const port = Number(process.env.OPS12_PORT);
if (!Number.isInteger(port) || port <= 0 || port > 65535) throw Error('invalid placement port');

const read = (url) => readFileSync(url, 'utf8').replaceAll('\r', '');
function replace(s, key, value) {
  if (s.split(key).length !== 2) throw Error('OPS15 bridge pattern mismatch: ' + key);
  return s.replace(key, () => value);
}

function playerSource() {
  const src = read(alpha);
  function section(begin, end) {
    const i = src.indexOf(begin), j = src.indexOf(end, i);
    if (i < 0 || j <= i) throw Error('AlphaArk version mismatch: ' + begin);
    return src.slice(i, j);
  }
  const pre = replace(
    section('const DIRS =', '/**\n * @param'),
    'for (;;) {',
    'const deadline=Date.now()+25000;for(;;){if(Date.now()>deadline)throw Error("placement timeout");'
  );
  return [
    "import {Worker, MessageChannel, receiveMessageOnPort} from 'node:worker_threads';",
    pre,
    'const GEN_PORTS=[' + port + '], cfg={genMode:"b",genK:16};',
    'const tryDo=f=>{try{return C.okR(f())}catch{return false}};',
    'const C=await import(' + JSON.stringify(candidates.href) + ');',
    'const A=await import(' + JSON.stringify(attnMod.href) + ');',
    'const {scoreLineup}=await import(' + JSON.stringify(scoreMod.href) + ');',
    'const B=await import(' + JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/match/bot.js').href) + ');',
    'const {frontOf}=await import(' + JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/sim/dir.js').href) + ');',
    'const ops15Places=await import(' + JSON.stringify(placesMod.href) + ');',
    placesSrc.adapt(section('  const isBoss =', '  // ---- strategy hooks'), 'ops15Places'),
    'export {layoutOnly,genPick,genCheck,applyPlan,C,A,scoreLineup};',
  ].join('\n');
}

const OPS15_IMPORTS = `
import { layoutOnly as alphaLayout, genPick as alphaPick, genCheck as alphaCheck, applyPlan as alphaApply, C as AlphaC, A as AlphaA, scoreLineup as alphaScore } from ${JSON.stringify(alpha.href)};
import { parse as parseOps15Front, adjust as adjustOps15Front } from ${JSON.stringify(frontMod.href)};
import { commandView as v042CommandView, syncCommand as v042SyncCommand } from ${JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/match/bandCommands.js').href)};
import { SharedPool as V042SharedPool, bannedChessForBonds as v042BannedChessForBonds } from ${JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/match/pool.js').href)};
import { resolveTemp as v042ResolveTemp } from ${JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/match/bot.js').href)};
import { buildNormalWave as v042BuildNormalWave } from ${JSON.stringify(pathToFileURL(process.env.SP_REPO + '/server/match/waves.js').href)};
`;

const OPS15_BODY = `
const OPS15_FRONT_SPEC = process.env.OPS15_FRONT || '14';
const OPS15_BLIND = process.env.OPS15_BLIND !== '0';
const OPS15_NO_ITEM_SELL = process.env.ECON_NO_ITEM_SELL === '1';
const OPS15_OFFER_WAIT = process.env.ECON_OFFER_WAIT === '1';
// for a hidden core that is not known (chosen with cores.py, see README.md). Only the layout of round 15 may be told the real one.
const OPS15_PLACEHOLDER_HIDDEN = 'boss_15';
const OPS15_V = AlphaC.vocab(data);
const OPS15_TOK = await AlphaA.makeTokenizer({ REPO, C: AlphaC, V: OPS15_V });

function byUid(list, uid) {
  return list.map((_, i) => i).sort((a, b) => (uid(list[a]) ?? a) - (uid(list[b]) ?? b));
}

/** what selling an operator pays (v042 meta.sellPrice): fixed by its trait (温蒂, 铸铁), or grown prep by prep (海沫, 宴) as the ledger has it */
function setSell(ps, obj, p) {
  for (const gid of ps.gd.chess(p.promoted ? ps.gd.baseIdOf(obj.id) : obj.id)?.garrisonIds || []) {      // promoted in place: the price it was gained with
    const g = ps.gd.garrison(gid);
    if (g?.effectKey === 'SERVER_SELF_SELL_PRICE_FIXED') { Object.assign(obj.meta, { sellPrice: g.bb.price, sellBonus: 0, sellFixed: true }); return; }
  }
  if (Number.isFinite(p.sell)) Object.assign(obj.meta, { sellPrice: p.sell, sellBonus: p.sell_bonus || 0 });
}

/** who acts on whom (cands.mjs autoLinks, set at each layout): kept for the whole game, also after one of the two is gone */
function linksIn(req, sim) {
  return new Map((req.links || []).map((q) => q.map((u) => sim.get(u) ?? -1 - u)));
}
function linksOut(ps, sim) {
  const client = new Map([...sim].map(([u, s]) => [s, u]));
  return [...(ps._econLinks || [])].map((q) => q.map((s) => (s < 0 ? -1 - s : client.get(s))));
}

/** what an operator fights with: [skill and module, potential and cultivation] */
const kitOf = (ps, p) => { const c = ps.gd.chess(p.id); return [ps.loadoutFor(c) ?? null, ps.cultivationFor(c) ?? null]; };

/** the enemies that a layout was made for */
function waveOf(m, ps) {
  const g = m.wave ? null : m.bossGroupOf?.(ps), w = m.wave || g?.wave, n = {};
  for (const x of w?.spawns || []) n[x.enemyKey] = (n[x.enemyKey] || 0) + (x.count || 1);
  return { id: w?.templateId ?? null, side: g?.side ?? null, enemies: n, routes: (w?.routes || []).length };
}

/** The enemies of this round as the client has them. v042 only assumes their strength for solo 规程 (docs/DATA.md: not measured) and is
 *  far too low; the client sends the list of everything that makes them stronger every round, an effect once per time it was given. */
function ops15EnemyScale(m, round, ids) {
  let hp = 1, atk = 1, supplyHp = 1, speed = 1, aspdAdd = 0;
  for (const id of ids) {
    const fx = data.effects?.[id];
    if (!fx) throw Error('OPS15: unknown enemy effect ' + id);
    for (const { key, bb = {}, bbStr = {} } of fx.buffs || []) {
      if (key === 'enemy_attribute_mul') {
        atk *= bb.atk ?? 1;
        hp *= bb.max_hp ?? 1;
        if ((bbStr.enemy_exclude || '').includes('enemy_1196_msfyin')) supplyHp *= bb.max_hp ?? 1;
      } else if (key === 'enemy_attribute_add') aspdAdd += bb.attack_speed ?? 0;
      else if (key === 'env_gbuff_new' && bbStr.key === 'enemy_move_speed_mul') speed += bb.move_speed ?? 0;
      else throw Error('OPS15: unknown kind of enemy effect ' + id + ' ' + key);
    }
  }
  const row = { hp, atk, supplyHp, speed, aspdAdd, excludeEffect: 'aceffect_enemy_7' };
  const mode = { ...m.gd.mode, enemyScale: { ...m.gd.mode.enemyScale, [round]: row } };
  Object.defineProperty(m.gd, 'mode', { value: mode, configurable: true, writable: true });      // this match's game data only
  return row;
}

/** the end of this prep on the layout's own throw-away match: the sell prices that have grown */
function ops15After(m, ps, pcs) {
  m.dispatch(ps, 'onPrepEnd', { round: m.round });
  return { sell: pcs.map((p) => (Number.isFinite(p.meta?.sellPrice) ? [p.meta.sellPrice, p.meta.sellBonus || 0] : null)), kit: pcs.map((p) => kitOf(ps, p)) };
}

/** skills (the focus table), potentials and cultivation of training, for every state and not only for a layout: the rule that drafts a
 *  bounty looks at the range and the damage of whoever is fielded */
let ops15Skills = null;
function ops15Kit(ps, req) {
  if (!ops15Skills) {
    const want = focusTableLoaded?.loadout;
    if (!want) throw Error('OPS15: the focus table has no loadout');
    ops15Skills = Object.freeze(Object.fromEntries(Object.values(data.chess).filter((x) => !x.isGolden && want[x.name] && x.visible !== false && !x.isHidden && !x.isDiy)
      .map((x) => [x.chessId, Object.freeze({ skill: want[x.name] - 1, module: null })])));
  }
  ps.loadout = ops15Skills;
  if (req.ops) ps.ops = Object.freeze(accountOps(req.ops));
}

function ops15SyncMatch(req) {
  const modeId = req.mode && data.config?.modes?.[req.mode] ? req.mode : 'mode_single_20';
  const { m, ps } = getFormulaBaseMatch(modeId);
  const rnd = Math.max(1, Number(req.round || 1));
  m.round = rnd;
  // the match is one for the whole process: v042 keeps the routes of a wave under round+stage+template, which an earlier game can share
  m._botPath = m._botPathBody = null;
  m.phase = 'PREP';
  ps.ready = false;
  ps.alive = true;
  ops15Kit(ps, req);
  if (req.boss && data.bosses?.[req.boss]) m.bossId = req.boss;
  // no question of the shop, the command or the draft is ever told the hidden core
  m.hiddenBossId = OPS15_PLACEHOLDER_HIDDEN;
  if (req.stage && data.stages?.[req.stage]) {
    m.stageId = req.stage;
    m.stage = m.gd.stage(req.stage);
  }
  const drawn = Array.isArray(req.disabledBonds) ? [...req.disabledBonds].sort() : [];
  const banKey = drawn.join(',');
  if (m._ops15BanKey !== banKey) {
    const banned = v042BannedChessForBonds(m.gd, drawn, m.staticInactiveBonds || []);
    m.disabledBonds = drawn;
    m.bannedChess = banned;
    m.pool = new V042SharedPool(m.gd, { banned });
    m._econBanFeat = null;
    m._econBanKey = null;
    m._ops15BanKey = banKey;
  }
  const isLeaderRound = rnd === m.gd.bossRound || rnd === m.gd.hiddenRound;
  if (isLeaderRound) {
    m.wave = null;
    if (m._ops15BossRound !== rnd || m._ops15BossKey !== m.bossId + ':' + m.stageId) {
      try { m._planBossWaves?.(); } catch { /* ignore */ }
      m._ops15BossRound = rnd;
      m._ops15BossKey = m.bossId + ':' + m.stageId;
    }
  } else {
    const sched = m.factions?.schedule;
    m._ops15Picks ??= [...(sched?.picks || [])];                    // a round the client has not told yet: never what an earlier game had there
    if (sched && !req.pick) sched.picks[rnd] = m._ops15Picks[rnd];
    setRealWave(m, req, rnd);
    const pickKey = rnd + ':' + JSON.stringify(req.pick || m.factions?.schedule?.picks?.[rnd] || null);
    if (m._ops15WaveKey !== pickKey || !m.wave) {
      try {
        m.wave = v042BuildNormalWave(m.gd, createRng(1000 + rnd), m.factions, rnd);
      } catch {
        m.wave = { spawns: [] };
      }
      m._ops15WaveKey = pickKey;
    }
  }
  ps.lp = Math.max(1, Number(req.lp ?? 20));
  ps.funds = Math.max(0, Number(req.funds ?? 0));
  ps.bandId = req.bandId || 'band_gain';
  ps.layers = Object.fromEntries(Object.entries(req.layers || {}).filter(([, n]) => n));   // memory lists every bond, v042 only those with layers
  // Item 5: Restore persistent player counters (garrisonUpgradeKey, etc.)
  ps.counters = {};
  if (req.counters && typeof req.counters === 'object') {
    for (const [k, v] of Object.entries(req.counters)) {
      if (Number.isFinite(Number(v))) ps.counters[k] = Number(v);
    }
  }
  ps.shop.level = Math.max(1, Math.min(m.gd.maxShopLevel || 6, Number(req.shopLevel || 1)));
  if (req.upgradePrice != null) ps.shop.upgradePrice = Math.max(0, Number(req.upgradePrice));
  if (req.refreshPrice != null) ps.shop.refreshPrice = Math.max(0, Number(req.refreshPrice));
  ps.shop.freeRefreshes = Math.max(0, Number(req.freeRefreshes || 0));
  ps.shop.frozen = !!req.shopFrozen;
  if (Number.isInteger(req.deployCap)) ps.deployCapBonus = req.deployCap - ps.gd.deployCap;
  // Exact pool counts when provided (offline parity check) or refreshed from pieces
  if (req.poolCounts && typeof req.poolCounts === 'object' && m.pool?.counts) {
    for (const [k, v] of Object.entries(req.poolCounts)) {
      if (Number.isFinite(Number(v))) m.pool.counts.set(k, Number(v));
    }
  }

  // Bounties
  ps.bounties = [];
  for (const id of req.bounties || []) {
    const card = (m.gd.choices?.cards?.bounty || []).find((x) => x.effectId === id);
    if (card) m.addBounty(ps, card);
  }

  // Clear board, hand (bench 10 slots), temp (equipment row 5 slots + overflow), offers
  for (const k of [...ps.board.keys()]) ps.board.delete(k);
  ps.hand.fill(null);
  ps.temp = new Array(5).fill(null);
  ps._econLinks = new Map();
  ps.invalidateDeployMap?.();
  ps._deployMap = null;
  if (Array.isArray(req.blocked) && req.blocked.length) {
    const dm = ps.deployMap();
    for (const k of req.blocked) dm.delete(k);
  }

  // Reconstruct pieces preserving exact live mem_uid mapping, board cell/dir, bench slot, boughtRound, and equipped items
  const simUidToPiece = new Map();
  const memUidToSimUid = new Map();
  const simUidToMeta = new Map();
  const reqPieces = req.pieces || [];
  // uids in the order of the client's own, whatever the order of the list
  const made = new Map(byUid(reqPieces, (p) => p?.mem_uid).map((idx) => [idx, data.chess?.[reqPieces[idx]?.id] ? ps.newPiece('chess', reqPieces[idx].id) : null]));
  for (let idx = 0; idx < reqPieces.length; idx++) {
    const p = reqPieces[idx];
    const obj = made.get(idx);
    if (!obj) continue;
    obj._liveIdx = idx;
    obj._memUid = p.mem_uid ?? null;
    obj.boughtRound = Number.isInteger(p.bought) ? p.bought : rnd;
    setSell(ps, obj, p);
    obj.items = (p.item_ids || []).filter((iid) => data.items?.[iid]).map((iid) => ps.newPiece('item', iid));
    simUidToPiece.set(obj.uid, obj);
    if (p.mem_uid != null) memUidToSimUid.set(p.mem_uid, obj.uid);
    simUidToMeta.set(obj.uid, { idx, mem_uid: p.mem_uid ?? null, id: p.id, name: data.chess[p.id]?.name || p.id, loc: p.at ? 'board' : 'bench', slot: p.slot ?? null, at: p.at ?? null });
    if (p.at && Array.isArray(p.at) && p.at.length >= 2) {
      ps.board.set(p.at[0] + ',' + p.at[1], obj);
      obj.dir = p.at[2] || 'RIGHT';
    } else if (Number.isInteger(p.slot) && p.slot >= 0 && p.slot < ps.hand.length && ps.hand[p.slot] == null) {
      ps.hand[p.slot] = obj;
    } else {
      ps.temp.push(obj);       // no bench slot in memory: it waits outside the full bench, after the five places for equipment
    }
  }

  ps._econLinks = linksIn(req, memUidToSimUid);

  // Summons that wait on the bench (or stand on the field): they take a slot, and the handFree of the tokens counts it
  for (const t of req.tokens || []) {
    const owner = simUidToPiece.get(memUidToSimUid.get(t.owner));
    const kind = owner && ps.gd.placeableTokens(owner.id, ps.loadoutFor(ps.gd.chess(owner.id))).find((x) => !ps._tokenCountOf(owner.uid, x.tokenId));
    if (!kind) continue;
    const obj = ps.newPiece('token', kind.tokenId, { count: kind.count, ownerUid: owner.uid });
    if (t.at) { obj.dir = t.at[2] || 'RIGHT'; ps.board.set(t.at[0] + ',' + t.at[1], obj); }
    else if (Number.isInteger(t.slot) && t.slot >= 0 && ps.hand[t.slot] == null) ps.hand[t.slot] = obj;
    else ps.stow(obj, { allowTemp: true });
  }

  // Reconstruct unequipped hand items into ps.temp[0..4] (exact SH_ITEM_ROW=1 layout)
  const simItemUidToMeta = new Map();
  const reqItems = req.items || [];
  for (let idx = 0; idx < reqItems.length; idx++) {
    const it = reqItems[idx];
    const iid = typeof it === 'string' ? it : it?.id;
    if (!iid || !data.items?.[iid]) continue;
    const obj = ps.newPiece('item', iid);
    obj._liveItemIdx = idx;
    obj._memUid = typeof it === 'object' ? (it.mem_uid ?? null) : null;
    const slot = typeof it === 'object' && Number.isInteger(it.bag_slot) ? it.bag_slot : -1;
    if (Array.isArray(ps.temp)) {
      if (slot >= 0 && slot < 5 && ps.temp[slot] == null) ps.temp[slot] = obj;
      else {
        const freeT = ps.temp.findIndex((x, k) => k < 5 && x == null);
        if (freeT >= 0) ps.temp[freeT] = obj;
        else ps.temp.push(obj);
      }
    } else {
      ps.stow?.(obj);
    }
    simItemUidToMeta.set(obj.uid, { idx, mem_uid: obj._memUid, id: iid, name: data.items[iid]?.name || iid, bag_slot: slot });
  }

  // Reconstruct shop slots & free reward offers (v042 priceOf reads slot.basePrice). An empty slot is null; a card bought in this row
  // keeps its id and price with sold=true until the next refresh, as in v042 buy(): attn.mjs writes both into its token.
  const shopSlots = [];
  const shopIdxToMeta = [];
  for (const s of req.shopSlots || []) {
    const bp = Number(s?.price ?? 0);
    if (!s || !s.id) {
      shopSlots.push(null);
      shopIdxToMeta.push({ slot_idx: s?.slot_idx ?? null, x: s?.x ?? null, id: s?.id || '', kind: s?.kind || 'chess', price: bp, sold: true });
      continue;
    }
    const isItem = s.kind === 'item' ? !!data.items?.[s.id] : (!data.chess?.[s.id] && !!data.items?.[s.id]);
    const valid = isItem ? !!data.items?.[s.id] : !!data.chess?.[s.id];
    if (!valid) {
      shopSlots.push(null);
      shopIdxToMeta.push({ slot_idx: s?.slot_idx ?? null, x: s?.x ?? null, id: s?.id || '', kind: s?.kind || 'chess', price: bp, sold: true });
      continue;
    }
    const kind = isItem ? 'item' : 'chess';
    shopSlots.push({ kind, id: s.id, price: bp, basePrice: bp, sold: !!s.sold, frozen: !!s.frozen });
    shopIdxToMeta.push({ slot_idx: s.slot_idx ?? null, x: s.x ?? null, id: s.id, kind, price: bp, sold: !!s.sold, name: (isItem ? data.items?.[s.id]?.name : data.chess?.[s.id]?.name) || s.id });
  }
  ps.shop.slots = shopSlots;

  const offerSlots = (req.offers || []).filter((o) => o && o.id && (o.kind === 'item' ? !!data.items?.[o.id] : !!data.chess?.[o.id]));
  if (offerSlots.length) {
    ps.offers = [{
      slots: offerSlots.map((o) => ({
        kind: o.kind === 'item' ? 'item' : 'chess',
        id: o.id,
        price: 0,
        sold: !!o.sold,
      })),
    }];
  } else {
    ps.offers = [];
  }

  ps.recompute?.();
  // recompute pays what a bond owes for its layers (远见, 奇迹): the client has paid it long ago, its numbers stand
  ps.funds = Math.max(0, Number(req.funds ?? 0));
  ps.shop.freeRefreshes = Math.max(0, Number(req.freeRefreshes || 0));
  // the client shows the price after every discount; priceOf takes the discounts off basePrice once more
  for (const s of shopSlots) {
    if (!s) continue;
    const shown = s.price, table = s.kind === 'item' ? ps.gd.itemPrice(s.id) : ps.gd.chessPrice(s.id);
    for (const b of [table, shown, shown + 1, shown + 2, shown + 3]) { s.basePrice = b; if (ps.priceOf(s) === shown) break; }
    if (ps.priceOf(s) !== shown) throw Error('商店价格无法还原: ' + s.id + ' ' + shown);
  }
  return { m, ps, simUidToMeta, memUidToSimUid, simItemUidToMeta, shopIdxToMeta, offerSlots };
}

function ops15Phase(ps) {
  const o = ps.offers?.[0];
  if (!o) return 'econ';
  const open = (o.slots || []).filter((s) => s && !s.sold);
  const blocked = open.length > 0 && open.every((s) => ps.handSlot(s.kind) < 0);
  return OPS15_OFFER_WAIT && blocked ? 'econ' : 'offer';
}

function ops15EconEncode(req) {
  const { m, ps, simUidToMeta, memUidToSimUid, simItemUidToMeta, shopIdxToMeta, offerSlots } = ops15SyncMatch(req);
  const gd = ps.gd || m.gd;
  const phase = ops15Phase(ps);
  const fieldedNow = new Set((req.fieldedUids || []).map((u) => memUidToSimUid.get(u)).filter((u) => u != null));
  const benchedNow = new Set((req.benchedUids || []).map((u) => memUidToSimUid.get(u)).filter((u) => u != null));
  const ctx = AlphaC.context(m, ps);
  let cands = AlphaC.enumerate(m, ps, ctx, phase, {
    frozeThisPrep: !!req.frozeThisPrep,
    fielded: fieldedNow,
    benched: benchedNow,
    linked: new Set(),
  });
  if (OPS15_NO_ITEM_SELL && phase === 'econ') {
    cands = cands.filter((c) => !(c.act.kind === 'sell' && ps.find(c.act.uid)?.piece?.kind === 'item'));
  }
  // Exact OPS15 bridge.mjs filters (scripts/ops14/bridge.mjs line 51-52)
  const firstFiveItems = new Set((ps.itemCards?.() || []).slice(0, 5).map((i) => i.uid));
  cands = cands.filter(
    (c) =>
      c.act.kind !== 'link' &&
      (c.act.kind !== 'offer' || c.act.idx < 3) &&
      (c.act.kind !== 'equip' || firstFiveItems.has(c.act.item))
  );
  if (phase === 'offer' && cands.length === 0) {
    cands = [{ t: AlphaC.T.END, A: 0, B: 0, I: 0, Y: 0, dyn: new Float32Array(AlphaC.DYN), act: { kind: 'skipOffer' } }];
  }

  // Optional live-safety filters (only for actions whose drag/tap failed repeatedly or unconfirmed bench slot)
  const banActs = req.ban || {};
  const banBuySlots = new Set(banActs.buySlots || []);
  const banSellUids = new Set(banActs.sellUids || []);
  const banBenchUids = new Set(banActs.benchUids || []);
  const banFieldUids = new Set(banActs.fieldUids || []);
  const banEquipItemUids = new Set(banActs.equipItemUids || []);

  cands = cands.filter((c) => {
    const a = c.act;
    if (a.kind === 'refresh' && banActs.refresh) return false;
    if (a.kind === 'level' && banActs.upgrade) return false;
    if (a.kind === 'freeze' && banActs.freeze) return false;
    if (a.kind === 'buy') {
      const sm = shopIdxToMeta[a.idx];
      if (sm && banBuySlots.has(sm.slot_idx)) return false;
    }
    if (a.kind === 'sell') {
      const pm = simUidToMeta.get(a.uid);
      if (pm && banSellUids.has(pm.mem_uid)) return false;
    }
    if (a.kind === 'field') {
      const pm = simUidToMeta.get(a.uid);
      if (pm && banFieldUids.has(pm.mem_uid)) return false;
    }
    if (a.kind === 'bench') {
      const pm = simUidToMeta.get(a.uid);
      if (pm && banBenchUids.has(pm.mem_uid)) return false;
    }
    if (a.kind === 'equip') {
      const im = simItemUidToMeta.get(a.item);
      if (im && banEquipItemUids.has(im.mem_uid)) return false;
    }
    return true;
  });
  if (!cands.length) {
    cands = [{ t: AlphaC.T.END, A: 0, B: 0, I: 0, Y: 0, dyn: new Float32Array(AlphaC.DYN), act: { kind: phase === 'offer' ? 'skipOffer' : 'end' } }];
  }

  const st = {
    refreshes: Number(req.st?.refreshes || 0),
    buys: Number(req.st?.buys || 0),
    sells: Number(req.st?.sells || 0),
    steps: Number(req.st?.steps || 0),
  };
  const enemiesCount = Number.isFinite(Number(req.enemiesCount))
    ? Number(req.enemiesCount)
    : ((m.wave || m.bossGroupOf?.(ps)?.wave)?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
  // Item 4: Compute score at prep start, then ONLY recompute after successful field/bench/sell/equip/buy/offer (upeval_ai.mjs:281,307).
  const needScore = req.resetScore === true || req.scoreRecompute === true || !m._ops15Score || m._ops15Score.round !== m.round;
  let score = m._ops15Score?.score ?? null;
  if (needScore) {
    try {
      score = alphaScore(gd, ps, { round: m.round, enemies: enemiesCount, bossId: m.bossId, breakdown: false });
    } catch {
      score = req.resetScore || !m._ops15Score || m._ops15Score.round !== m.round ? null : score;
    }
    m._ops15Score = { round: m.round, score };
  }

  const tk = OPS15_TOK(m, ps, ctx, st, phase, score, cands);
  const n = tk.ti.length / 12;
  const k = cands.length;
  // Siracusa goal bit (identical to scripts/ops15/arena.py line 115)
  for (let i = 0; i < n; i++) {
    if (tk.ti[i * 12] === 3 && tk.ti[i * 12 + 1] === 6) tk.tf[i * 32 + 11] = 1.0;
  }
  // Blind hidden core (identical to scripts/ops15_scale/data.py::untold for X4/X5)
  if (OPS15_BLIND && n > 0 && tk.ti[0] === 0) {
    const hr = gd.hiddenRound;
    tk.ti[5] = hr != null && m.round >= hr ? 1 : 0;
  }

  const ca = new Int16Array(k * 7);
  const dyn = new Float32Array(k * 92);
  const acts = [];
  for (let i = 0; i < k; i++) {
    const c = cands[i];
    ca.set([c.t, c.A || 0, c.B || 0, c.I || 0, c.Y || 0, ...tk.ptr[i]], 7 * i);
    dyn.set(c.dyn, i * 92);
    const a = c.act;
    if (a.kind === 'buy') {
      const sm = shopIdxToMeta[a.idx] || {};
      acts.push({ kind: sm.kind === 'item' ? 'buy_item' : 'buy', shop_idx: a.idx, slot_idx: sm.slot_idx, x: sm.x, id: sm.id, price: sm.price, desc: '买 ' + (sm.name || sm.id) });
    } else if (a.kind === 'offer') {
      const om = offerSlots[a.idx] || {};
      const nm = (om.kind === 'item' ? data.items?.[om.id]?.name : data.chess?.[om.id]?.name) || om.id;
      acts.push({ kind: 'offer', offer_idx: a.idx, slot_idx: om.slot_idx ?? null, x: om.x ?? null, id: om.id, desc: '领取 ' + nm });
    } else if (a.kind === 'sell') {
      const pm = simUidToMeta.get(a.uid) || {};
      acts.push({ kind: 'sell', piece_idx: pm.idx, mem_uid: pm.mem_uid, id: pm.id, loc: pm.loc, desc: '出售 ' + (pm.name || pm.id) });
    } else if (a.kind === 'field') {
      const pm = simUidToMeta.get(a.uid) || {};
      acts.push({ kind: 'field', piece_idx: pm.idx, mem_uid: pm.mem_uid, id: pm.id, desc: '上场 ' + (pm.name || pm.id) });
    } else if (a.kind === 'bench') {
      const pm = simUidToMeta.get(a.uid) || {};
      acts.push({ kind: 'bench', piece_idx: pm.idx, mem_uid: pm.mem_uid, id: pm.id, desc: '下场 ' + (pm.name || pm.id) });
    } else if (a.kind === 'equip') {
      const im = simItemUidToMeta.get(a.item) || {};
      const pm = simUidToMeta.get(a.target) || {};
      acts.push({ kind: 'equip', item_idx: im.idx, item_uid: im.mem_uid, item_id: im.id, bag_slot: im.bag_slot, target_idx: pm.idx, target_uid: pm.mem_uid, target_id: pm.id, target_loc: pm.loc, desc: '装备 ' + (im.name || im.id) + ' → ' + (pm.name || pm.id) });
    } else if (a.kind === 'refresh') {
      acts.push({ kind: 'refresh', desc: '刷新商店' });
    } else if (a.kind === 'level') {
      acts.push({ kind: 'level', desc: '升级商店' });
    } else if (a.kind === 'freeze') {
      acts.push({ kind: 'freeze', desc: '冻结商店' });
    } else if (a.kind === 'skipOffer') {
      acts.push({ kind: 'skipOffer', desc: '跳过奖励' });
    } else {
      acts.push({ kind: 'end', desc: '结束采购' });
    }
  }

  const rawBuf = Buffer.concat([tk.ti, tk.tf, ca, dyn].map((v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength)));
  const investRepeat = typeof m.dispatcher?.investRepeat === 'function' ? m.dispatcher.investRepeat(ps) : 1;
  return { ok: true, phase, n, k, raw_b64: rawBuf.toString('base64'), acts, investRepeat, enemiesCount, scoreRecomputed: needScore };
}

/** the draft of three cards: v042's own rule on the whole state of the client (the trained player has no say in it either).
 *  The rule weighs a bounty against the round's enemies. The client lists those only once the draft is over, so without a pick the rule
 *  is asked for every wave the round can have and the card with the most weight of waves behind it is taken. */
function ops15PickCard(req) {
  const { m, ps } = ops15SyncMatch(req);
  const cards = (req.cards || []).map((c) => cardOf(m.gd, c));
  const avail = cards.map((c, i) => (c ? i : -1)).filter((i) => i >= 0);
  if (!avail.length) return { ok: false, idx: -1 };
  const own = m.rngBots, dice = req.dice ? [...req.dice] : avail.map(() => own.call(m));      // the rule adds up to half a point by dice (parity.py: the chain's)
  const ask = () => { const d = [...dice]; m.rngBots = () => d.shift() ?? 0; try { return LEGACY_BOT.pickCard(m, ps, cards, avail); } finally { m.rngBots = own; } };
  const votes = cards.map(() => 0);
  const bounty = cards.some((c) => c?.kind === 'bounty');
  if (req.pick || !m.wave || !bounty) votes[ask()] = 1;
  else {
    const sched = m.factions.schedule, kept = sched.picks[m.round], wave = m.wave;
    const picks = possiblePicks(m.gd, m.round), per = new Map(), types = new Set(), n = m.factions.length;
    for (const p of picks) { per.set(p.key, (per.get(p.key) || 0) + 1); if (p.type !== 'SPECIAL') types.add(p.type); }
    try {
      for (const p of picks) {
        sched.picks[m.round] = { round: m.round, firstHalf: m.round <= 7, ...p };
        m.wave = v042BuildNormalWave(m.gd, createRng(1000 + m.round), m.factions, m.round);
        m._botPath = null;
        const type = p.type === 'SPECIAL' ? Math.max(1, 15 - 3 * n) : 3 * n / types.size;          // three rounds of each of the game's types, the rest SPECIAL
        votes[ask()] += type * (m.gd.factions.entries?.[p.key]?.weight ?? 1) / per.get(p.key);
      }
    } finally { sched.picks[m.round] = kept; m.wave = wave; m._botPath = null; }
  }
  const all = votes.reduce((a, b) => a + b, 0);
  return { ok: true, idx: votes.indexOf(Math.max(...votes)), votes: votes.map((v) => Math.round(v / all * 1000) / 1000), cards: cards.map((c) => c && { kind: c.kind, id: c.id, name: c.name }) };
}

function ops15PrepScore(req) {
  const { m, ps } = ops15SyncMatch(req);
  const gd = ps.gd || m.gd;
  const enemiesCount = Number.isFinite(Number(req.enemiesCount))
    ? Number(req.enemiesCount)
    : ((m.wave || m.bossGroupOf?.(ps)?.wave)?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
  let score = null;
  try {
    score = alphaScore(gd, ps, { round: m.round, enemies: enemiesCount, bossId: m.bossId, breakdown: false });
  } catch {
    score = null;
  }
  m._ops15Score = { round: m.round, score };
  const investRepeat = typeof m.dispatcher?.investRepeat === 'function' ? m.dispatcher.investRepeat(ps) : 1;
  return { ok: true, round: m.round, enemiesCount, investRepeat };
}

function ops15SuzuranObs(req) {
  const { m, ps, simUidToMeta } = ops15SyncMatch(req);
  if (ps.bandId !== 'band_gain') return { ok: true, usable: false, reason: 'not_band_gain' };
  // gain_bridge.mjs asks "open" only in front of a shop decision, never while a reward offer is being chosen
  if (req.phase !== 'close' && ops15Phase(ps) === 'offer') return { ok: true, usable: false, reason: 'offer' };
  ps.command = null;
  v042SyncCommand(ps);
  const v = v042CommandView(ps);
  if (!v || v.bandId !== 'band_gain' || !v.usable || !v.targets?.length) {
    return { ok: true, usable: false, targets: [] };
  }
  const boardPieces = new Set(ps.board.values());
  const targets = [];
  const targetMeta = [];
  for (const t of v.targets) {
    const piece = ps.find(t.uid)?.piece;
    if (!piece) continue;
    const pm = simUidToMeta.get(t.uid) || {};
    targets.push({ id: piece.id, uid: pm.mem_uid ?? t.uid, field: boardPieces.has(piece) });
    targetMeta.push({ piece_idx: pm.idx, mem_uid: pm.mem_uid, id: piece.id, name: pm.name || piece.id, field: boardPieces.has(piece) });
  }
  const info = {
    r: m.round,
    phase: req.phase === 'close' ? 'close' : 'open',
    effect: v.effectId,
    targets,
    funds: ps.funds,
    level: ps.shop.level,
    layers: { ...ps.layers },
    lp: ps.lp,
    active: Object.keys(ps.bonds || {}).filter((k) => ps.bonds[k]?.active),
  };
  return { ok: true, usable: targets.length > 0, info, targetMeta };
}
`;

/** The clock of a battle: the wave, the countdown and the deployment points start `globalThis.ops15Late` seconds after the landing (the
 *  same three as in rust_gain/client_js/bridge.mjs). It is 0 for everything but a `fight` request that names it. */
const CLOCK = {
  '/server/sim/battle.js': ['(bossLike ? Infinity : 60) : tl;', '(bossLike ? Infinity : 60) : tl;\n    this.late = globalThis.ops15Late || 0;\n    this.timeLimit += this.late;'],
  '/server/sim/battle/spawns.js': ['time: Math.max(0, fin(s.time, 0)) + i * interval,', 'time: Math.max(0, fin(s.time, 0)) + (precount ? this.late : 0) + i * interval,'],
  '/server/sim/battle/lifecycle.js': ['        for (const ps of this.players) ps.dp = ', '        if (this.time >= this.late - 1e-9) for (const ps of this.players) ps.dp = '],
};

registerHooks({
  load(url, ctx, next) {
    const clock = Object.keys(CLOCK).find((x) => url.toLowerCase().endsWith(x));
    if (clock) return { format: 'module', shortCircuit: true, source: replace(read(new URL(url)), ...CLOCK[clock]) };
    if (url.endsWith('/training/econ/full/cands.mjs')) {
      let s = read(new URL(url));
      s = replace(
        s,
        "if (ps.handSlot(s.kind) < 0 && !(s.kind === 'chess' && ps.completesChessMerge?.(s.id))) return;",
        'if (ps.handSlot(s.kind) < 0) return;'
      );
      s = replace(
        s,
        'for (const [p, loc] of equipTargets) {',
        "for (const [p, loc] of equipTargets) { if(rec.baseId==='chess_item_5_04_e_a' && gd.isGolden(p.id))continue;"
      );
      return { format: 'module', shortCircuit: true, source: s };
    }
    if (url === alpha.href) return { format: 'module', shortCircuit: true, source: playerSource() };
    if (url !== live.href) return next(url, ctx);
    let s = read(live);
    s = replace(s, "placeNet: process.env.SP_PLACE_NET || '',", "placeNet: 'AlphaArk greedy b + front',");
    s = replace(
      s,
      'return yield* LAYOUT_ONLY.prepBegin(m, ps, o);',
      `
      const expected = reqs.filter(x => x.at).length;
      if (AlphaC.boardChess(ps).length !== expected) throw Error("未能还原实机在场阵容");
      // Item 5: Restore persistent player counters (garrisonUpgradeKey) for front.mjs!
      ps.counters = {};
      if (req.counters && typeof req.counters === 'object') {
        for (const [k, v] of Object.entries(req.counters)) {
          if (Number.isFinite(Number(v))) ps.counters[k] = Number(v);
        }
      }
      if (req.cmd === 'field') {
        const uid = pcs[req.index].uid;
        const moved = AlphaC.apply(m, ps, {act:{kind:'field',uid}});
        const pos = moved && ps.find(uid);
        out = {ok:true, cell:pos?.area === 'board' ? pos.key.split(',').map(Number) : null};
        return null;
      }
      if (!expected) throw Error("阵容为空，不提交准备");
      ps._econLinks = linksIn(req, new Map(reqs.map((x, i) => [x.uid, pcs[i].uid])));
      m.botRehearsal = 0;      // upeval_ai.mjs prepBegin: the start layout of the search is made without rehearsals
      const d = req.dice && [...req.dice], own = m.rngBots;        // parity.py only: the simulator's draws for this layout, then its own
      let drawn = 0;
      if (d) m.rngBots = () => { drawn++; return d.length ? d.shift() : own.call(m); };
      const stand = () => [...ps.board].map(([k, p]) => [p._req == null ? null : reqs[p._req].uid, k, p.dir]);
      const before = d && stand();
      yield* alphaLayout(m, ps);
      if (d) ps._parity = { drawn, before, start: stand() };
      ps._laidOut = true;
      return null;`
    );
    // the uids in the client's order and everybody in the bench slot where memory has them: equal operators are told apart by it
    s = replace(
      s,
      `pcs = reqs.map((x, i) => {
        const p = ps.newPiece('chess', x.id);`,
      `const firstMade = new Map(byUid(reqs, (x) => x.uid).map((i) => [i, ps.newPiece('chess', reqs[i].id)]));
      pcs = reqs.map((x, i) => {
        const p = firstMade.get(i);
        setSell(ps, p, x);`
    );
    s = replace(
      s,
      "reqs.forEach((x, i) => { if (x.at) ps.move(pcs[i].uid, { area: 'board', row: x.at[0], col: x.at[1] }, x.at[2] || 'RIGHT'); });",
      `reqs.forEach((x, i) => { if (x.at) ps.move(pcs[i].uid, { area: 'board', row: x.at[0], col: x.at[1] }, x.at[2] || 'RIGHT'); });
      if (reqs.every((x) => x.at || x.slot === null || Number.isInteger(x.slot))) {
        ps.hand.fill(null);
        ps.temp = new Array(5).fill(null);
        reqs.forEach((x, i) => { if (!x.at && x.slot !== null && ps.hand[x.slot] == null) ps.hand[x.slot] = pcs[i]; });
        for (const p of [...ps.board.values()]) if (p.kind === 'chess') ps.grantTokensFor(p);
        reqs.forEach((x, i) => { if (!x.at && x.slot === null) ps.temp.push(pcs[i]); });     // waits outside the full bench, after the five places for equipment
      }`
    );
    s = replace(
      s,
      'if (req.hiddenBoss && data.bosses?.[req.hiddenBoss]) m.hiddenBossId = req.hiddenBoss;',
      // cores.py compares stand-ins for the hidden core offline; nothing else sets this variable
      'm._ops15Unknown = !req.core; m.hiddenBossId = (process.env.OPS15_CORE_TEST === "1" && req._core) || req.core || OPS15_PLACEHOLDER_HIDDEN;'
    );
    s = replace(
      s,
      'if (req.round === m.gd.hiddenRound && m.gd.hiddenRound !== m.gd.bossRound) {',
      'if (false && req.round === m.gd.hiddenRound && m.gd.hiddenRound !== m.gd.bossRound) {'
    );
    s = replace(
      s,
      'yield* LAYOUT_ONLY.prepEnd(m, ps, job);',
      `
      // the match only logs what its bot throws and goes on: half a layout must not pass for a whole one
      if (!ps._laidOut) throw Error("起始布阵没有完成: " + failed);
      // upeval_ai.mjs prepEnd: when somebody waits outside a full bench, the simulator sells the weakest operator there before the final
      // placement. Who is gone is told as \`sold\`.
      ps._botFaHunt = m.round;
      v042ResolveTemp(m, ps);
      const result = alphaPick(m, ps);
      if (!result || result[6]) throw Error("AlphaArk 摆位失败 " + JSON.stringify(result));
      const frontSpec = req.front != null ? String(req.front) : OPS15_FRONT_SPEC;
      const frontSummary = frontSpec ? adjustOps15Front(m, ps, parseOps15Front(frontSpec), alphaCheck, alphaApply) : null;
      const roster = pcs.filter(p => ps.find(p.uid)?.area === 'board').map(p => p._req);
      const expected = req.pieces.flatMap((p,i) => p.at ? [i] : []);
      if (JSON.stringify(roster) !== JSON.stringify(expected)) throw Error("摆位改动了上场名单");`
    );
    // The battle that predict_fight asks for, as the client fights it: the refreshes of this prep (安洁莉娜 turns them into layers as it
    // ends), the wave and its clock `late` seconds behind the landing of the operators (CLOCK), and `enemyEffects`, what the client has given the enemies.
    // Nothing else sends these three: without them everything is v042's, as in training.
    s = replace(
      s,
      "if (req.cmd === 'fight') return null;",
      "if (req.cmd === 'fight') { if (Number.isFinite(req.refreshes)) ps.round.refreshes = req.refreshes; return null; }"
    );
    s = replace(
      s,
      '    onEnd: () => {},\n  });\n  const dress = () => {',
      '    onEnd: () => {},\n  });\n  if (req.enemyEffects) ops15EnemyScale(m, Number(req.round), req.enemyEffects);\n  const dress = () => {'
    );
    s = replace(
      s,
      'Battle.prototype.__coldOn = req.coldShield !== false;',
      `Battle.prototype.__coldOn = req.coldShield !== false;
  globalThis.ops15Late = req.cmd === 'fight' ? Number(req.late) || 0 : 0;`
    );
    s = replace(
      s,
      'sold: pcs.map((p) => p._req).filter((i) => !seen.has(i))',
      'sold: pcs.filter((p) => !ps.find(p.uid)).map((p) => p._req), placement: result, front: frontSummary, wave: waveOf(m, ps), ...(ps._parity ? { parity: ps._parity } : {}), links: linksOut(ps, new Map((req.pieces || []).map((x, i) => [x.uid, pcs[i].uid]))), after: ops15After(m, ps, pcs)'
    );
    // Summons that nobody has placed (狼群, 指挥中心, 樱桃三号): the simulator puts them on a tile of its own choice as the battle
    // starts, the client leaves them on the bench. The throw-away match of the layout goes on to that moment and tells the tiles.
    s = replace(
      s,
      'while (out == null && steps++ < 2e6) {',
      `const placed = [], spawn = Battle.prototype.spawnToken;
  const unplaced = () => req.cmd === 'layout' && out?.ok && !(m.fields?.[0]?.battle?.time > 0.2)
    && [...m.players.values()].some((ps) => [...ps.board.values()].some((p) => p.kind === 'chess' && ps.gd.placeableTokens(p.id, ps.loadoutFor(ps.gd.chess(p.id))).length));
  if (req.cmd === 'layout') Battle.prototype.spawnToken = function (owner, id, row, col, ...q) {
    const u = spawn.call(this, owner, id, row, col, ...q), p = pcs.find((x) => x.uid === owner?.uid);
    if (u && p && this.time <= 0.2) {
      const pos = [...m.players.values()][0].find(p.uid), [R, C] = pos.key.split(',').map(Number);     // the field has coordinates of its own
      if (p.dir !== owner.dir) throw Error('OPS15 summon: the field is mirrored');
      placed.push({ i: p._req, id, name: data.tokens?.[id]?.name ?? id, row: row + R - owner.homeR, col: col + C - owner.homeC, dir: u.dir });
    }
    return u;
  };
  try {
  while ((out == null || unplaced()) && steps++ < 2e6) {`
    );
    s = replace(
      s,
      `    if (!sched.runNext()) break;
  }
  m.dispose?.();`,
      `    if (!sched.runNext()) break;
  }
  } finally { Battle.prototype.spawnToken = spawn; }
  if (req.cmd === 'layout' && out?.ok) out.tokens = [...out.tokens, ...placed];
  m.dispose?.();`
    );
    s = replace(
      s,
      "if (req.cmd === 'wave') return await findWave(req);",
      "delete req.hiddenBoss;\n  if (req.core != null && !(req.cmd === 'layout' && Number(req.round) === 15 && data.bosses?.[req.core]?.hidden)) throw Error('OPS15: only the layout of round 15 may be told the hidden core');\n  if (req.cmd === 'wave') { const r = await findWave({ ...req, bounties: [] }); if (r && typeof r === 'object') r.hiddenBoss = null; return r; }\n  if (req.cmd === 'draft') return ops15PickCard(req);\n  if (req.cmd === 'prep_score') return ops15PrepScore(req);\n  if (req.cmd === 'econ_encode') return ops15EconEncode(req);\n  if (req.cmd === 'suzuran_obs') return ops15SuzuranObs(req);"
    );
    s = replace(
      s,
      "if (req.cmd === 'catalog') return buildCatalog();",
      "if (req.cmd === 'catalog') return { ...buildCatalog(), gains: Object.keys(data.chess).filter((id) => (data.chess[id].garrisonIds || []).some((x) => data.garrisons[x]?.eventType === 'SERVER_GAIN')) };"
    );
    s = replace(
      s,
      'const data = getData({ log: quietLog });',
      'const data = getData({ log: quietLog });\n' + OPS15_BODY
    );
    s = OPS15_IMPORTS + '\n' + s;
    return { format: 'module', shortCircuit: true, source: s };
  },
});

await import(live.href);
