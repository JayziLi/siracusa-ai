// SPDX-License-Identifier: GPL-3.0-or-later
// The game behind the make-believe client (client.py): whole v042 matches whose player is not a bot but whatever Python does, one command
// at a time. It answers every command with what the client's memory would show now. Nothing here knows the live player.
//
//   in   {run: seed}                                        out  {at: 'draft', cards, available, view}   {at: 'prep', view}   {at: 'done', ...}
//   in   {card: i}                                          (answer to a draft)
//   in   {do: 'buy'|'offer'|'sell'|'move'|..., ...}         out  {ok, why, view}
//   in   {do: 'ready'}                                      the fight; next comes a draft, a prep or the end
import { readSync, writeSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO, VERSION = process.env.ECON_VERSION;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
const quiet = { info() {}, debug() {}, warn() {}, error() {}, log() {} };
const { getVersionData, setData, getData } = await import(R('server/data.js'));
const { DEFAULT_VERSION } = await import(R('shared/versions.js'));
const { rememberOfficialBounds } = await import(R('shared/plugins/officialBounds.js'));
if (VERSION !== DEFAULT_VERSION) { const d = getVersionData(VERSION, { log: quiet }); setData(d); rememberOfficialBounds(d); }
const data = getData({ log: quiet });
const { Match } = await import(R('server/match/Match.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
const { PHASE } = await import(R('shared/constants.js'));
const { commandView } = await import(R('server/match/bandCommands.js'));

const kit = JSON.parse(process.env.WORLD_KIT);             // {skills: {chess id: 1-3}, ops: {char id: {...}}}
const loadout = {}, ops = {};
for (const x of Object.values(data.chess)) {
  if (!x.isGolden && kit.skills[x.chessId] != null && x.visible !== false && !x.isHidden && !x.isDiy) loadout[x.chessId] = Object.freeze({ skill: kit.skills[x.chessId] - 1, module: null });
  if (x.charId && !x.isDiy && (kit.ops[x.charId] || kit.ops.all)) ops[x.charId] = { ...(kit.ops.all || {}), ...(kit.ops[x.charId] || {}) };
}

let buf = '';
const chunk = Buffer.alloc(1 << 16);
function hear() {
  for (;;) {
    const nl = buf.indexOf('\n');
    if (nl >= 0) { const line = buf.slice(0, nl); buf = buf.slice(nl + 1); return JSON.parse(line); }
    const n = readSync(0, chunk, 0, chunk.length);
    if (!n) process.exit(0);
    buf += chunk.subarray(0, n).toString('utf8');
  }
}
function tell(o) {
  const b = Buffer.from(JSON.stringify(o) + '\n', 'utf8');
  for (let n = 0; n < b.length;) n += writeSync(1, b, n, b.length - n);
}

const FACING = { UP: 0, RIGHT: 1, DOWN: 2, LEFT: 3 };
/** the fields of mumu_bridge/protocol.py MatchState (parity_bridge.mjs has the same) */
function view(m, ps) {
  const units = [], tokens = [], items = [];
  const unit = (p, at) => {
    if (p.kind === 'token') { tokens.push({ uid: p.uid, id: p.id, owner: p.ownerUid, count: p.count || 1, place: ps._placementOf(p), ...at }); return; }
    if (p.kind === 'chess') units.push({ uid: p.uid, id: p.id, place: ps._placementOf(p), items: (p.items || []).map((x) => x.id), item_uids: (p.items || []).map((x) => x.uid), ...at });
  };
  for (const [k, p] of ps.board) { const [r, c] = k.split(',').map(Number); unit(p, { on: true, row: r - 7, col: c, facing: FACING[p.dir || 'RIGHT'] }); }
  ps.hand.forEach((p, i) => { if (p?.kind === 'item') items.push({ uid: p.uid, id: p.id, slot: -1, hand: i }); else if (p) unit(p, { on: false, slot: i }); });
  ps.temp.forEach((p, i) => { if (p?.kind === 'item') items.push({ uid: p.uid, id: p.id, slot: i < 5 ? i : -1 }); else if (p) unit(p, { on: false, slot: -1, over: i }); });
  let c = null; try { c = commandView(ps); } catch { /* none */ }
  const groups = new Map();
  for (const e of m.nextEnemiesFor(ps)) groups.set(e.enemyKey, (groups.get(e.enemyKey) || 0) + e.count);
  const spots = {};
  for (const [k, v] of ps.deployMap()) spots[k] = v;
  return {
    mode: m.gd.modeId ?? null, stage: m.stageId, boss: m.bossId, hidden: m.hiddenBossId, band: ps.bandId, banned: [...(m.disabledBonds || [])],
    round: m.round, lp: ps.lp, funds: ps.funds, level: ps.shop.level, maxLevel: m.gd.maxShopLevel, upgrade: Math.max(0, ps.shop.upgradePrice),
    refresh: ps.shop.refreshPrice ?? m.gd.refreshPrice ?? 1, free: ps.shop.freeRefreshes, frozen: !!ps.shop.frozen, cap: ps.deployCap,
    command: !!c?.usable && c.bandId === 'band_gain',
    shop: ps.shop.slots.map((s, i) => (s && !s.sold ? { i, kind: s.kind, id: s.id, price: ps.priceOf(s), frozen: !!s.frozen } : { i, sold: true, gone: !!s })),
    offers: (ps.offers || []).map((o) => ({ picks: o.picks ?? 1, taken: o.taken ?? 0, source: o.source ?? null,
      slots: o.slots.map((s, i) => (s && !s.sold ? { i, kind: s.kind, id: s.id, price: s.price || 0 } : { i, sold: true })) })),
    units, tokens, items, layers: { ...ps.layers }, bonds: Object.fromEntries(Object.entries(ps.bonds || {}).map(([b, v]) => [b, [v.count, v.tier, !!v.active]])),
    enemies: [...groups].map(([key, count]) => ({ key, count })), bounties: (ps.bounties || []).map((b) => b.effectId ?? b.id ?? null), spots,
  };
}

/** one touch of the player, as the server takes it */
function act(m, ps, q) {
  switch (q.do) {
    case 'view': return { ok: true };
    case 'buy': return ps.buy(q.idx);
    case 'offer': return ps.pickReward(q.idx);
    case 'refresh': return ps.refresh();
    case 'level': return ps.levelUp();
    case 'freeze': return ps.freeze();
    case 'sell': return ps.sell(q.uid);
    case 'equip': return ps.equip(q.item, q.uid);
    case 'move': return ps.move(q.uid, q.to, q.dir);
    case 'command': {
      const v = commandView(ps), t = v?.targets?.find((x) => x.uid === q.uid);
      if (!v?.usable || !t) return { ok: false, code: 'NO_TARGET' };
      return ps.useCommand(v.effectId, t);
    }
    default: throw Error('world: ' + JSON.stringify(q));
  }
}

function play(seed) {
  const sched = new VirtualScheduler();
  let over = null;
  const serve = (m, ps) => {
    tell({ at: 'prep', view: view(m, ps) });
    for (;;) {
      const q = hear();
      if (q.do === 'ready') return;
      let r;
      try { r = act(m, ps, q); } catch (e) { r = { ok: false, code: String(e?.message || e) }; }
      tell({ ok: !!r?.ok, why: r?.ok ? null : r?.code ?? r?.msg ?? 'refused', view: view(m, ps) });
    }
  };
  const strategy = defineBotStrategy({
    id: 'ops15-world', base: LEGACY_BOT,
    pickBand: () => 'band_gain',
    pickCard(m, ps, cards, available) {
      tell({ at: 'draft', cards: cards.map((c) => c && { kind: c.kind, id: c.effectId ?? c.id, name: c.name }), available: [...available], view: view(m, ps) });
      return hear().card;
    },
    * prepBegin(m, ps) { if (ps.alive && !ps.ready) { m.autoPickPersonalChoice?.(ps, 'bot'); ps.autoPickCommands?.(); serve(m, ps); } return null; },
    * prepEnd(m, ps) { if (ps.alive && !ps.ready) { m.autoPickPersonalChoice?.(ps, 'bot'); ps.setReady(true); if (!ps.ready) { ps.resolveTemp(); ps.setReady(true); } } },
  });
  const m = new Match({
    roomCode: 'LIVE', mode: 'solo', difficulty: data.config.modes.mode_single_20.difficulty, modeId: 'mode_single_20', version: VERSION,
    seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }], seed, data, log: quiet, scheduler: sched,
    botRehearsal: 0, kitted: [], botStrategy: strategy, botStrategySeats: {}, send: () => true, broadcast: () => {}, onEnd: (r) => { over = r; },
  });
  const ps = m.players.get('ai_0');
  m._diyChoice = () => [];
  m.pickBotBondGroup = function (p) {
    const ch = this.bondChoice; if (!ch || this.phase !== PHASE.INFO_CHECK) return;
    this.pickBondGroup(p, Math.max(0, ch.groups.findIndex((g) => g.includes('siracusaShip'))), this.setupRevision);
  };
  ps.loadout = Object.freeze(loadout); ps.ops = Object.freeze(ops);
  m.start();
  sched.runUntil(() => over);
  return { at: 'done', seed, round: m.round, lp: ps.lp, win: !!over && m.round >= 15 && ps.alive && ps.lp > 0, ended: !!over, layers: { ...ps.layers } };
}

for (;;) {
  const q = hear();
  if (q.run == null) continue;
  tell(play(q.run));
}
