// SPDX-License-Identifier: GPL-3.0-or-later
// Who stands in front of 铃兰, in v042 (D50): the rules of engine_v4/src/front.rs on the simulator's own match, seat and data. The
// payouts, the limits and the repeats are v042's own functions. Written for bridge.mjs; without OPS15_FRONT nothing here is used.
//
// When a prep starts, 铃兰's trait sets off the <获得时> traits of the operator on the tile in front of her (the elite one: on the two
// tiles), as the board stood in the last fight. `nextPrep` is what a layout yields that way; `adjust` changes the layout that the
// placement service gave as little as it can to make that better.
//
// OPS15_FRONT=<last round>[:<steps>[:<share>]], as in front.rs: 14 is what D50 confirmed; 0 changes nothing and only writes the record.
import {layerGainRoom} from '../../../../v042/Stronghold-Protocol/shared/constants.js';
import {garrisonUpgradeKey, nextGarrisonUpgrade} from '../../../../v042/Stronghold-Protocol/shared/garrisonUpgrades.js';
import {requireActiveOf} from '../../../../v042/Stronghold-Protocol/server/sim/content/garrisons/meta.js';
import {pieceBonds} from '../../../../v042/Stronghold-Protocol/server/match/bondsMeta.js';
import {inField} from '../../../../v042/Stronghold-Protocol/server/match/board.js';
import {dirVec} from '../../../../v042/Stronghold-Protocol/server/sim/dir.js';

const WAYS = ['RIGHT', 'UP', 'DOWN', 'LEFT'], BACK = {RIGHT: 'LEFT', LEFT: 'RIGHT', UP: 'DOWN', DOWN: 'UP'};
const num = (v, d = 0) => (typeof v === 'number' && Number.isFinite(v) ? v : typeof v === 'string' && v.trim() !== '' && Number.isFinite(+v) ? +v : d);
const ids = (s) => String(s ?? '').split(',').map((x) => x.trim()).filter(Boolean);
const tile = (k) => k.split(',').map(Number);
const far = (a, b) => { const [p, q] = [tile(a), tile(b)]; return Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]); };
const ahead = (k, d, n) => { const [r, c] = tile(k), [a, b] = dirVec(d); return `${r + a * n},${c + b * n}`; };
const inside = (k) => inField(...tile(k));

export function parse(v) {
  const p = v.trim().split(':'), [last, steps = '4', share = '0.5'] = p;
  const f = {last: Number(last), steps: Number(steps), share: Number(share)};
  if (p.length > 3 || p.some((x) => !/^\d+(\.\d+)?$/.test(x)) || !Number.isInteger(f.last) || f.last > 14 ||
      !Number.isInteger(f.steps) || f.steps < 1 || f.steps > 4 || !(f.share > 0 && f.share <= 1))
    throw Error(`OPS15_FRONT="${v}": <last round 0 to 14>[:<steps 1 to 4>[:<share above 0, up to 1>]]`);
  return f;
}

const gdOf = (m, ps) => ps.gd || m.gd;
const traits = (gd, id) => (gd.chess(id)?.garrisonIds || []).map((x) => gd.garrison(x)).filter(Boolean);
const gains = (gd, id) => traits(gd, id).some((g) => g.eventType === 'SERVER_GAIN');
const active = (ps, b) => !!ps.bonds?.[b]?.active;

/** how many tiles in front of it the operator's trait reaches at the start of a prep (铃兰 1, elite 2; everybody else 0) */
function reach(gd, id) {
  return Math.max(0, ...traits(gd, id).filter((g) => g.eventType === 'SERVER_PREP_START').map((g) => {
    const s = g.bbStr || {};
    if ((s.event || 'SERVER_GAIN') !== 'SERVER_GAIN') return 0;
    return g.effectKey === 'SERVER_TRIGGER_ANOTHER' && s.scope === 'front' ? 1
      : g.effectKey === 'SERVER_TRIGGER_FRONT_COUNT' ? Math.trunc(Math.min(8, num(g.bb?.count, 1))) : 0;
  }));
}

/** one operator's <获得时> traits going off once, added to `n`; `had`: the upgrade counters that moved */
function fire(m, ps, p, n, had) {
  const gd = gdOf(m, ps), repeat = m.dispatcher.investRepeat(ps);
  const add = (bonds, v, ra) => {
    for (const b of bonds) {
      if (!gd.bond(b) || (gd.regulationLayers && gd.bond(b).noStack) || (ra && !active(ps, b))) continue;
      const now = n.layers.get(b) ?? 0;
      n.layers.set(b, now + layerGainRoom((ps.layers[b] || 0) + now, Math.floor(v)));
    }
  };
  for (const g of traits(gd, p.id)) {
    if (g.eventType !== 'SERVER_GAIN') continue;
    const bb = g.bb || {}, s = g.bbStr || {}, ra = requireActiveOf(g);
    for (let i = 0; i < repeat; i++) {
      switch (g.effectKey) {
        case 'SERVER_ADD_BOND': add(ids(s.bond), num(bb.count), ra); break;
        case 'SERVER_ADD_BOND_CHESS_ALL': add(pieceBonds(gd, p, m.rules ?? null), num(bb.count), ra); break;
        case 'SERVER_ADD_BOND_METHOD': {
          if (s.add_method !== 'shoplv') break;
          const v = ps.shop.level * num(bb.multi, 1);
          add(ids(s.bond), 'max' in bb ? Math.min(v, num(bb.max)) : v, ra);
          break;
        }
        case 'SERVER_ADD_BOND_UPGRADE_LAYER': case 'SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT': {
          const k = garrisonUpgradeKey(g, gd.baseIdOf(p.id));
          const fired = had.get(k) ?? num(ps.counters[k]);
          const give = nextGarrisonUpgrade(bb, {fired});
          had.set(k, fired + 1);
          if (g.effectKey === 'SERVER_ADD_BOND_UPGRADE_LAYER') add(ids(s.bond), give, ra); else n.refresh += Math.trunc(give);
          break;
        }
        case 'SERVER_GAIN_FREE_REFRESH_COUNT': n.refresh += Math.trunc(num(bb.count, 1)); break;
        case 'SERVER_GAIN_EQUIP': n.gifts += Math.min(10, num(bb.count, 1)) * (gd.item(s.chess) ? num(gd.item(s.chess).tier, 1) : 0); break;
        // one of several, or a special refresh: a small fixed value each
        case 'SERVER_POOL_EQUIP': case 'SERVER_POOL_CHAR': case 'SERVER_GAIN_RANDOM_EQUIP': case 'SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR': n.gifts += 2 * num(bb.count, 1); break;
        default: break;        // a fixed selling price: a second time changes nothing
      }
    }
  }
}

const chessOf = (ps) => new Map([...ps.board.values()].filter((p) => p.kind === 'chess').map((p) => [p.uid, p]));

/** what the layout `plan` ([uid, tile, way], the whole board) yields through 铃兰 when the next prep starts, with the seat as it is now */
export function nextPrep(m, ps, plan) {
  const gd = gdOf(m, ps), who = chessOf(ps), at = new Map(plan.map((x) => [x[1], x]));
  const src = plan.map(([u, k, d]) => [u, k, d, who.has(u) ? reach(gd, who.get(u).id) : 0]).filter((x) => x[3] > 0);
  src.sort((a, b) => { const [p, q] = [tile(a[1]), tile(b[1])]; return q[0] - p[0] || p[1] - q[1]; });       // board.js boardOrder
  const n = {layers: new Map(), refresh: 0, gifts: 0}, had = new Map();
  for (const [u, k, d, far] of src) for (let i = 1; i <= far; i++) {
    const x = at.get(ahead(k, d, i)), p = x && x[0] !== u ? who.get(x[0]) : null;
    if (p && gains(gd, p.id)) fire(m, ps, p, n, had);
  }
  return n;
}
/** one number for a comparison: a layer counts 1, of a covenant that is not active half; a free refresh 4; equipment its tier */
export const worth = (ps, n) => [...n.layers].reduce((s, [b, v]) => s + (active(ps, b) ? v : v / 2), 0) + 4 * n.refresh + n.gifts;

/** the layers that 空弦 and her like give at the end of this prep for who stands where (engine/src/teach.rs positional, `triggers` false) */
export function own(m, ps, plan) {
  const gd = gdOf(m, ps), who = chessOf(ps), at = new Map();
  for (const [u, k, d] of plan) if (who.has(u)) at.set(k, [who.get(u), k, d]);
  const n = (p) => (gd.chess(p.id).bonds || []).filter((b) => active(ps, b)).length;
  const place = ([p, k, d], g, amount) => {
    const o = at.get(ahead(k, d, g.bbStr?.dir === 'behind' ? -1 : 1));
    return n(p) * amount + (o && o[0].uid !== p.uid ? n(o[0]) * amount : 0);
  };
  let total = 0;
  for (const x of at.values()) for (const g of traits(gd, x[0].id)) {
    const k = g.effectKey, count = Number(g.bb?.count) || 0;
    if (k === 'SERVER_ADD_BOND_POSITION') total += place(x, g, count);
    else if (k === 'SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE') total += place(x, g, (gd.chess(x[0].id).sellPrice || 1) * (Number(g.bb?.multi) || 1));
    else if (k === 'SERVER_FRONT_SAME_EFFECT_PREP_FIN' || k === 'SERVER_FRONT_SAME_EFFECT_PREP_START') {
      const o = at.get(ahead(x[1], x[2], 1));
      for (const h of o ? traits(gd, o[0].id) : []) {
        if (h.eventType !== (k.endsWith('FIN') ? 'SERVER_PREP_FIN' : 'SERVER_PREP_START')) continue;
        const c = Number(h.bb?.count) || 0;
        if (h.effectKey === 'SERVER_ADD_BOND') total += String(h.bbStr?.bond ?? '').split(',').filter((b) => b && active(ps, b)).length * c;
        else if (h.effectKey === 'SERVER_ADD_BOND_POSITION') total += place(x, h, c);
      }
    }
  }
  return total;
}

/** the plan with row `i` on tile `to`; whoever stands there takes its place. Both face as before */
function swapped(plan, i, to) {
  const q = plan.map((x) => [...x]), j = plan.findIndex((x) => x[1] === to);
  if (j >= 0) q[j][1] = plan[i][1];
  q[i][1] = to;
  return q;
}
/** every layout that one step makes out of `cur` for the 铃兰 in row `i`: [how far, plan] */
function tries(m, ps, cur, i, step) {
  const gd = gdOf(m, ps), who = chessOf(ps), [u, at, dir] = cur[i], n = reach(gd, who.get(u).id);
  const turns = WAYS.filter((d) => d !== dir).map((d) => [d, d === BACK[dir] ? 2 : 1]);
  const turned = (d) => cur.map((x, j) => (j === i ? [x[0], x[1], d] : [...x])), out = [];
  if (step === 1) return turns.map(([d, c]) => [c, turned(d)]);
  const targets = cur.map((x, j) => j).filter((j) => j !== i && who.has(cur[j][0]) && gains(gd, who.get(cur[j][0]).id));
  for (const [d, c] of step === 4 ? turns : [[dir, 0]]) {
    const base = turned(d);
    for (const j of targets) for (let k = 1; k <= n; k++) {
      const front = ahead(at, d, k), behind = ahead(cur[j][1], d, -k);
      if (step !== 3 && inside(front) && cur[j][1] !== front) out.push([c + far(cur[j][1], front), swapped(base, j, front)]);
      if (step !== 2 && inside(behind) && at !== behind) out.push([c + far(at, behind), swapped(base, i, behind)]);
    }
  }
  return out;
}

/**
 * The board as it stands, changed if the round is one of those and something is to be had. `check` and `apply`: the chain's own genCheck
 * and applyPlan (upeval_ai.mjs). → the round's record, the same as the engine writes; null without 铃兰 on the board
 */
export function adjust(m, ps, set, check, apply) {
  const gd = gdOf(m, ps), start = [...ps.board].map(([k, p]) => [p.uid, k, p.dir || 'RIGHT']), who = chessOf(ps);
  const rows = start.map((x, i) => i).filter((i) => who.has(start[i][0]) && reach(gd, who.get(start[i][0]).id) > 0);
  if (!rows.length) return null;
  rows.sort((a, b) => { const [p, q] = [tile(start[a][1]), tile(start[b][1])]; return q[0] - p[0] || p[1] - q[1]; });
  const value = (plan) => worth(ps, nextPrep(m, ps, plan)), same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const first = [value(start), own(m, ps, start)], steps = [];
  let cur = start, best = first[0], illegal = 0, failed = false;
  if (m.round <= set.last) for (const i of rows) {
    const w0 = value(cur), p0 = own(m, ps, cur), found = [];
    for (let step = 1; step <= set.steps; step++) {
      const v = [];
      // more out of her, and not at a greater loss to her neighbours
      for (const [cost, plan] of tries(m, ps, cur, i, step)) {
        const w = value(plan);
        if (w <= w0) continue;
        const total = w + own(m, ps, plan) - p0;
        if (total > w0) v.push({total, cost, plan});
      }
      v.sort((a, b) => b.total - a.total || a.cost - b.cost);
      const t = v.find((x) => !check(ps, x.plan) || (illegal++, false));
      found.push(t ?? null);
    }
    const top = Math.max(w0, ...found.filter(Boolean).map((t) => t.total));
    best = Math.max(best, top);
    if (w0 >= set.share * top) { steps.push(0); continue; }
    const k = found.findIndex((t) => t && t.total >= set.share * top);
    cur = found[k].plan;
    steps.push(k + 1);
  }
  if (!same(cur, start) && !apply(ps, cur)) { failed = true; apply(ps, start); cur = start; }
  const name = (u) => { const p = ps.find(u)?.piece; return !p ? '' : p.kind === 'chess' ? p.id : 'token'; };
  const spot = (x) => `${x[1]} ${x[2]}`, now = nextPrep(m, ps, cur);
  const of = (b) => now.layers.get(b) ?? 0, all = [...now.layers.values()].reduce((a, b) => a + b, 0);
  const [siracusa, swift, preci] = ['siracusaShip', 'swiftShip', 'preciShip'].map(of);
  const front = (x) => Array.from({length: reach(gd, who.get(x[0]).id)}, (_, n) => { const y = cur.find((z) => z[1] === ahead(x[1], x[2], n + 1)); return y ? name(y[0]) : null; });
  return {steps, by: rows.map((i) => [name(cur[i][0]), spot(cur[i]), front(cur[i])]),
    worth: [first[0], worth(ps, now), best], own: [first[1], own(m, ps, cur)],
    next: {siracusa, swift, preci, other: all - siracusa - swift - preci, refresh: now.refresh, gifts: now.gifts},
    moved: start.map((x, i) => [x, cur[i]]).filter(([a, b]) => !same(a, b)).map(([a, b]) => [name(a[0]), spot(a), spot(b)]),
    ...(illegal ? {illegal} : {}), ...(failed ? {failed} : {})};
}

// ---- what went off at the start of a prep, for the round's record (`frontGot`): v042's dispatcher is only watched
const BY = ['garrison:SERVER_TRIGGER_ANOTHER', 'garrison:SERVER_TRIGGER_FRONT_COUNT'];
const logs = new WeakMap();
export function watch(m) {
  const P = Object.getPrototypeOf(m.dispatcher);
  if (Object.hasOwn(P, 'ops15Watch')) return;
  Object.defineProperty(P, 'ops15Watch', {value: true});
  const {_call, triggerGarrisons} = P;
  let by = null;
  P._call = function (ps, key, handler, hook, source, ...rest) {
    const was = by;
    if (BY.includes(key) && source.kind === 'garrison') by = source.piece?.id ?? null;
    try { return _call.call(this, ps, key, handler, hook, source, ...rest); } finally { by = was; }
  };
  P.triggerGarrisons = function (ps, piece, event, o = {}) {
    if (this.preview || event !== 'SERVER_GAIN' || !BY.includes(o.triggeredBy)) return triggerGarrisons.call(this, ps, piece, event, o);
    const had = {...ps.layers}, free = ps.shop.freeRefreshes, seq = this.m.uidSeq, who = piece.id, one = by;
    const traits = triggerGarrisons.call(this, ps, piece, event, o);
    const layers = Object.fromEntries(Object.entries(ps.layers).map(([b, v]) => [b, v - (had[b] || 0)]).filter((x) => x[1]));
    const gifts = [...ps.hand, ...ps.temp].filter((p) => p && p.uid > seq).map((p) => (p.kind === 'item' ? p.id : 'chess'));
    if (!logs.has(ps)) logs.set(ps, []);
    logs.get(ps).push({by: one, who, traits, layers, refresh: ps.shop.freeRefreshes - free, gifts});
    return traits;
  };
}
/** the list since the last call, null if there is none */
export function taken(ps) { const v = logs.get(ps); logs.delete(ps); return v ?? null; }
