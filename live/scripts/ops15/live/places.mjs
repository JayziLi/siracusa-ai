// SPDX-License-Identifier: GPL-3.0-or-later
// Which weights lay the board out, and which hidden core they are told. Used by ops15_bridge.mjs (the live side) and by parity_bridge.mjs
// (the original chain), so that both do what the training engine does with ECON_GEN_RS_NORMAL, ECON_GEN_RS and OPS15_CORE_AS:
//   rounds 1-13   the weights "normal"
//   14 and 15     "told", taught with the real core, if model.json names it; otherwise "lead", which was taught for a stand-in:
//                 round 15 is then asked for as if boss_15 came. Only the question to the network; the start layout sees the real core.
// When the live side does not know the core (m._ops15Unknown), round 15 goes to "lead" with the stand-in, too.
import {buildBossWave} from '../../../v042/Stronghold-Protocol/server/match/waves.js';

export const STAND_IN = 'boss_15';
const NORMAL = Number(process.env.OPS12_PORT), LEAD = Number(process.env.OPS15_PORT_LEAD) || NORMAL, TOLD = Number(process.env.OPS15_PORT_TOLD) || 0;

const hiddenRound = (m) => m.round === m.gd.hiddenRound && m.round !== m.gd.bossRound;
/** does the network that is asked know the cores? */
const told = (m) => TOLD > 0 && !(hiddenRound(m) && m._ops15Unknown);

export const portOf = (m, boss) => (!boss ? NORMAL : told(m) ? TOLD : LEAD);

/** the state as genState makes it; in round 15 with the stand-in's id and wave for a network that does not know the cores */
export function stateOf(m, ps, boss, genState) {
  if (!boss || !hiddenRound(m) || told(m)) return genState(m, ps, boss);
  const core = m.hiddenBossId, group = m.bossGroupOf(ps);
  // the round's own enemies are drawn at the start of the match: nothing is drawn here
  const wave = buildBossWave(m.gd, () => { throw Error('places: the stand-in must not draw'); }, m.factions, m.round, {bossId: STAND_IN, solo: true});
  m.hiddenBossId = STAND_IN;
  m.bossGroupOf = () => ({...group, wave});          // in front of the prototype's
  try { return genState(m, ps, boss); } finally { delete m.bossGroupOf; m.hiddenBossId = core; }
}

/** the two lines of upeval_ai.mjs genPick that ask the server */
export function adapt(s, name) {
  for (const [a, b] of [
    ['const st = genState(m, ps, boss);', `const st = ${name}.stateOf(m, ps, boss, genState);`],
    ['postSync(GEN_PORTS[m.seed % GEN_PORTS.length], JSON.stringify(body))', `postSync(${name}.portOf(m, boss), JSON.stringify(body))`],
  ]) {
    if (s.split(a).length !== 2) throw Error('places adapter mismatch: ' + a);
    s = s.replace(a, () => b);
  }
  return s;
}
