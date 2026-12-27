//! SH_DEV_FIXES (2026-12-13): opt-in ports of small upstream gameplay fixes from the remake's dev branch (origin/dev
//! 8772b8fc, on top of our 0.4.1 base 3af8a386), found by an audit of upstream's commits (2026-12-13).
//! The value is `all` or a comma list of the short names below; unset or empty = every fix off, i.e. 0.4.1's behaviour
//! bit for bit (the training default). An unknown name panics, so a typo cannot silently leave a fix off.
//! Each call site's doc comment says what the upstream commit changed and what off means.

/// short names, in bit order
const NAMES: &[&str] = &["child", "thorns", "turbo", "comm", "brass", "silence", "kada",
    // reserved 2026-12-14 (every row of the audit except row 2) for the rest of the audit's rows, one group of ports each:
    // battle details (rows 12, 13, 14, 22, 25, 26, 27)
    "captain", "matrix", "precision", "rampage", "ursus", "haruka", "selfbind",
    // enemy kits (rows 16, 18, 19, 20, 23)
    "punish", "tumor", "direct", "spawner", "bountyfoes",
    // economy / bot / leader-fight bounties (rows 10, 15, 17, 28, 29)
    "bossbounty", "botr111", "garrison", "mostbond", "frozen",
    // operators (rows 4, 21, 24, 30)
    "mirror", "mephis", "undying", "jieyun",
    // the half of `child` that release 0.4.2 has (OPS15 D21)
    "rattle",
    // release 0.4.2's own changes that the audit above has no row for (OPS15 D21)
    "r042"];

/// `v042`: the rules of the released 0.4.2 (v042/Stronghold-Protocol), our JS reference. Release 0.4.2 sits between this
/// engine's base (0.4.1, 3af8a386) and upstream dev (8772b8fc), so neither "none" nor "all" is its rule set. Each switch was
/// read against the 0.4.2 sources (2026-12-16, OPS15 D21); paths under v042/Stronghold-Protocol/server:
/// - on: thorns (sim/content/garrisons/meta.js:672), haruka (sim/content/kits/ops/op-haruka.js:221), selfbind
///   (sim/content/bosses.js:168), jieyun (sim/content/kits/ops/ver-bdhkgt.js), mirror (sim/content/kits/ops/ver-caledo.js,
///   whose gauge is 凋亡 — see MIRROR), rattle (sim/content/enemies/regulation.js:51 replaceLater)
/// - off: the rest of child (regulation.js:645, 710, 730, 1317 keep countInTotal false), turbo, comm, brass, silence, kada,
///   captain and matrix (the released data files already carry both), precision, rampage, ursus, punish, tumor, direct,
///   spawner, bountyfoes, bossbounty, botr111, garrison, mostbond, frozen, undying
/// - neither: mephis (0.4.2's op-morphs.js is a third version of the kit: morphs.rs morphs_r042, under r042)
const V042: u32 = THORNS | HARUKA | SELFBIND | MIRROR | JIEYUN | RATTLE | R042;

/// `child`: death-rattle / summoned walking children count for leaks and kills by their own enemy record (upstream #1035
/// ad759774 + 94a24b42) — sim/content/ekits.rs
pub const CHILD: u32 = 1 << 0;
/// `thorns`: 棘刺's garrison_32 board sell-price layers go to each bond its bbStr.bond lists (upstream 811854b8) — effects.rs
pub const THORNS: u32 = 1 << 1;
/// `turbo`: 灵巧涡轮手套 stops stacking for the rest of the deployment once its holder takes real damage (upstream dd41b5e3)
/// — sim/content/items.rs
pub const TURBO: u32 = 1 << 2;
/// `comm`: 简易通讯机 draws another operator of the holder's first bond first, the holder's own operator only when none can
/// be had (upstream #1088, 296bcc21) — effects.rs
pub const COMM: u32 = 1 << 3;
/// `brass`: 管乐家 has no 10 s stun; while unblocked a stack every 0.5 s, on final ATK (upstream bef1a5a6 §37.504, 133201de
/// §37.508) — sim/content/ekits.rs
pub const BRASS: u32 = 1 << 4;
/// `silence`: the every-Nth-attack stun enemies (粉碎攻坚手 / 组长, 码头水手 / 水手长) keep counting attacks while silenced,
/// held at the trigger, and stun on the first attack after the silence (upstream 2642b104) — sim/content/ekits.rs
pub const SILENCE: u32 = 1 << 5;
/// `kada`: 卡达 S2's floating unit is back (the trait drone attaches again) as soon as the locked enemy is felled, not at the
/// skill's end (upstream bef1a5a6 §37.505) — sim/content/kits/cammou.rs
pub const KADA: u32 = 1 << 6;
// reserved (each group documents its bit at the call sites; row = the audit table's row)
/// `captain`: 乌萨斯突击者队长 and 联合政府军犬pro get their attack clip (upstream 0ab81746 enemies.json attackAnim, dur 1.167
/// / 1.067); the 队长's block weight 2 (1ce31fe6) is already on without the switch (audit row 12) — sim/defs.rs
pub const CAPTAIN: u32 = 1 << 7;
/// `matrix`: 矩兽 takes two block slots in its 最终攻势 fields (h07_11 / _s overrides blockCnt 2, upstream ce624082) until
/// its 【过载】 — teach.rs dev_overrides
pub const MATRIX: u32 = 1 << 8;
/// `precision`: 精准 tier 2's 「远程干员」 (ATK and DEF / RES ignore) also take the melee operators that may stand on a ranged
/// tile (温蒂, 歌蕾蒂娅, …), wherever they stand (upstream #1093 a6eef3d7 + 8772b8fc) — sim/content/bonds.rs
pub const PRECISION: u32 = 1 << 9;
/// `rampage`: 狂躁 as dev has it — 炎's fifth random element is 狂躁 (not necrosis), an operator's 狂躁 tick is a plain
/// NORMAL hit without the dot tag, its ramp steps on attacks only (upstream 7572afaa, 3fb192b2) — sim/attack.rs, bonds.rs
pub const RAMPAGE: u32 = 1 << 10;
/// `ursus`: 乌萨斯's damage cut turned into a bleed only at the 6-member tier (upstream 23a5d87a) — sim/content/bonds.rs
pub const URSUS: u32 = 1 << 11;
/// `haruka`: 遥 S2 skips only 汲取者之喙's lifesteal among her heals, not every self-heal (upstream f5135bb3) —
/// sim/content/kits/batch_b/haruka.rs
pub const HARUKA: u32 = 1 << 12;
/// `selfbind`: 规程's 械 / 茧 / 后兽 hold 自缚 (noMove + selfBound; 械 / 茧 also unblockable + noDisplace), so 克莱门莎's
/// cabin (and 余 S2) no longer move them (upstream f02c37d1 REGULATION_SELF_BOUND) — sim/content/bosses.rs
pub const SELFBIND: u32 = 1 << 13;
/// `punish`: 萨卡兹子裔责罚者 / 惩戒者's 【责罚】 replaces the charged attack turn when an ally is within 1.0: 100 % ATK phys + stun
/// on each ally there; silenced strikes still charge it (upstream 45f4a49c + the 责罚者 part of 2642b104, merged in ada7ab81)
/// — sim/content/ekits.rs
pub const PUNISH: u32 = 1 << 14;
/// `tumor`: 畸变恶性瘤 slows the unit blocking it to attack speed ×0.2 (a new aspdMul mod key, not stacking), ended on every
/// block release path (upstream dcdda806 + 260a5a2b) — sim/content/ekits.rs, unit.rs, queries.rs
pub const TUMOR: u32 = 1 << 15;
/// `direct`: 直击 by the official rules — 速射轻弩手 / 劲弩手, 重弩突袭者 and 马特奥的近卫 cast only unblocked, along the whole row /
/// column, 迷彩 ignored (马特奥's bombs 0.1 s apart, bursting in 1.1; 重弩 bolt speed 5); 无畏掷弹兵's bombs ignore 迷彩 (upstream
/// bef1a5a6 + 133201de §37.508) — sim/content/ekits.rs
pub const DIRECT: u32 = 1 << 16;
/// `spawner`: 元核 / 异光体孽生者 do not attack until their first damage (待命), then melee in 临战 at move ×(1 + 4) and skip a
/// WAIT checkpoint they stand at (upstream bef1a5a6 + 133201de §37.508) — sim/content/ekits.rs
pub const SPAWNER: u32 = 1 << 17;
/// `bountyfoes`: the bounty-card enemies — 泥岩 gains a whole +60 % ATK stack per attack before its hit (upstream bef1a5a6),
/// 炫目刀技厨师 gets its aura kit, ASPD +50 / RES +25 on the ground enemies within 2.5 (upstream 3fdb4754) — sim/content/ekits.rs
pub const BOUNTYFOES: u32 = 1 << 18;
/// `bossbounty`: a one-seat leader field (boss rehearsal and the field) inserts the bounties with battles left into the host
/// action like a normal round, its own units re-timed around them (withBounties via bossFieldSpawns; upstream 9b60d899) —
/// teach.rs
pub const BOSSBOUNTY: u32 = 1 << 19;
/// `botr111`: the bot's estimates (bountyKillChance = bounty card feature 45, the fieldModel behind the bot layout) read r111's
/// 规程20 enemy HP (as SH_ENEMY_BUFFS) instead of 0.4.1's (upstream 9c69c82b data); speed stays the sim's ×1.3 (kept on purpose) — bot.rs
pub const BOTR111: u32 = 1 << 20;
/// `garrison`: a granted 卫戍 trait stacks per granter — one more copy of the garrison id per other granter, each with its
/// own per-battle cap (upstream #1089, 296bcc21) — sim/content/garrisons.rs
pub const GARRISON: u32 = 1 << 21;
/// `mostbond`: SERVER_MOST_BOND skips the count-only bonds (绝技, BOARD_ALL_CHESS) on every trigger, 机械师's prep start
/// too (upstream f53a69e4) — effects.rs
pub const MOSTBOND: u32 = 1 << 22;
/// `frozen`: a frozen shop card keeps its position at the round's roll whatever its kind (upstream d8e567ad §37.477) —
/// player.rs
pub const FROZEN: u32 = 1 << 23;
/// `mirror`: 镜匠 runs upstream dev's kit (ver-caledo.js, 11ccc306 + 17d291a6): S2's cut is an injury buff and its 狂躁 fill
/// goes to the attacker, not to 镜匠; 工匠的素养 is an hpRegenRatio buff during his burst — sim/content/kits/ver4.rs. Without
/// `rampage` the gauge is 凋亡 (necrosis), as release 0.4.2 has it (the engine there has no 狂躁 gauge)
pub const MIRROR: u32 = 1 << 24;
/// `mephis`: 莫菲丝 runs upstream dev's kit (op-morphs.js, c8cbb3d9 → 9c69c82b): 卡尔顿 rebirth / stack / 降级 in place,
/// the crash a projectile, S1 a 49-frame cast clip (SkillSpec `cast`), 噩梦 only 无法行动, S3's frame-timed summons and
/// splash on any 卡尔顿 — sim/content/kits/morphs.rs, sim/skills.rs (cast), sim/ai.rs (cast)
pub const MEPHIS: u32 = 1 << 25;
/// `undying`: 不屈's stand-up is banked (free deploy, respawn timer 0, revivedBy) and done by the redeploy phase at cost 0,
/// no same-tick lock; 突袭 and 阿戈尔's start scan see it (upstream e0910eb6, 5e4c3fb4, 6ff591cf) — bonds.rs, deploy.rs
pub const UNDYING: u32 = 1 << 26;
/// `jieyun`: 截云 runs upstream dev's kit (ver-bdhkgt.js, 11ccc306): S2's wheel at once on the farthest tile of her range
/// ahead, pulsing from the cast; ART-Y a defIgnoreFlat stat; the first-deploy ATK skips a move — sim/content/kits/ver4.rs
pub const JIEYUN: u32 = 1 << 27;
/// `rattle`: the death replacements only (replaceLater), which count by their own enemy record like `child`'s; 饲育者's
/// weighted spawn, 巨岩蛛's SummonToken, 寄生者's nearby-death summon and 集养者's split stay uncounted (release 0.4.2)
/// — sim/content/ekits.rs
pub const RATTLE: u32 = 1 << 28;
/// `r042`: release 0.4.2 at the call sites where this engine otherwise has an older state (0.4.1) or, without a switch of its
/// own, a later one (upstream dev); § numbers are those of v042/Stronghold-Protocol/docs/history/0.4.0.md:
/// - §37.437 one 失重 per enemy, whoever put it there — sim/content/kits/batch_d/t5.rs (安洁莉娜)
/// - the Hidden Core's layer sum stays the one of the boss round's prep end, without the fight's own gains (0.4.2
///   server/match/finalAssault.js; the training teacher of this engine added them) — teach.rs finish_final
/// - 伊比利亚骨刺刀's arts hit is a plain hit that bond riders follow (§37.427), 忍冬's 追凶 answers ADDITION hits and is
///   none itself, 薇薇安娜's AFT-D rider carries the `dot` tag (upstream 517917c2 / febfd553 came later) — items.rs, k3.rs, op1.rs
/// - §37.435 克莱门莎's cabin: no giant units, riders held in exile — sim/content/kits/batch_b/clemnt.rs
/// - §37.442 械 / 茧 / 后兽 are self-bound leaders of the bot's field model too — bot.rs
pub const R042: u32 = 1 << 29;


fn mask() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("SH_DEV_FIXES").unwrap_or_default();
        let mut m = 0u32;
        for name in v.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            if name == "all" { m |= RATTLE - 1; continue; } // the audit's rows; rattle and r042 pin release 0.4.2
            if name == "v042" { m |= V042; continue; }
            match NAMES.iter().position(|n| *n == name) {
                Some(i) => m |= 1 << i,
                None => panic!("SH_DEV_FIXES: unknown fix {:?} (known: all, v042, {})", name, NAMES.join(", ")),
            }
        }
        m
    })
}

/// is the fix `bit` (CHILD, …) on
#[inline]
pub fn on(bit: u32) -> bool { mask() & bit != 0 }
