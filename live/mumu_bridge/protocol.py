"""Big-endian binary protocol parser for Arknights Garrison Protocol (act3autochess@V3_1_1).

Wire framing verified in MuMuNxDevice.exe live receive buffer:
    [uint32_be payload_len] [uint32_be cmd_id] [payload: payload_len bytes]

Verified opcodes:
    0x0002 (  2): Heartbeat (seq, server_ts)
    0x012c (300): Match Init (mode, stage, boss, hidden_boss, banned_bonds, squad, band, bond chess lists)
    0x012e (302): Full Round / Phase / Shop / Player State Sync (act, phase[3=PREP,4=BATTLE], round, hp, shop, units, items, placements, 26 bonds, deployCap)
    0x0136 (310): Phase / Timer Tick
    0x0148 (328): Placement + Bond Delta Update (after deploying / moving / retracting units)
    0x0162 (354): Player Runtime Snapshot (after Buy / Sell / Refresh / Upgrade / Freeze / Equip)
    0x016e (366): Trait / Bond Effect Trigger Notification
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Any

from .game_data import Catalogue


class ByteReader:
    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    @property
    def remaining(self) -> int:
        return len(self.data) - self.pos

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def u16(self) -> int:
        v = struct.unpack_from(">H", self.data, self.pos)[0]
        self.pos += 2
        return v

    def u32(self) -> int:
        v = struct.unpack_from(">I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def u64(self) -> int:
        v = struct.unpack_from(">Q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def str16(self) -> str:
        n = self.u16()
        s = self.data[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def skip(self, n: int) -> None:
        self.pos += n


@dataclass
class ShopSlot:
    slot_idx: int
    price: int
    num_id: int
    kind: str              # "chess" | "item" | "unknown"
    str_id: str
    name: str
    frozen: bool = False
    sold: bool = False


@dataclass
class UnitPiece:
    uid: int
    num_id: int
    chess_id: str
    name: str
    is_golden: bool = False
    on_board: bool = False
    pos: tuple[int, int] | None = None   # (wire_row, wire_col) when on_board (row >= 2)
    facing: int = 1                      # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
    bench_slot: int = -1                 # bench slot index (0=rightmost) when not on_board; -1 = unknown / no bench position (bench_index)
    items: list[str] = field(default_factory=list)
    item_uids: list[int] = field(default_factory=list)  # distinguish copies of the same equipment


def bench_index(row: int, col: int) -> int:
    """Bench slot of a placement record that is not on the board; -1 if it is no bench position.

    Off the board the two i16 (row, col) are one i32: minus the slot, 0 = rightmost. Checked 12-09 on the
    12-08 21:07 recording against its screen: (0, 0) = slot 0, (-1, -k) = slot k (k = 1..9), the same order as
    GarrisonLive's BENCH_SLOTS. The byte after the facing (slot_b) is 0 for every one of them (3 for a summon),
    so it is no slot index."""
    p = (row << 16) | (col & 0xFFFF)
    return -p if -9 <= p <= 0 else -1


@dataclass
class HandItem:
    uid: int
    num_id: int
    item_id: str
    name: str
    is_golden: bool = False
    bag_slot: int = -1                   # 0=rightmost, -1=no usable placement
    bag_wire: tuple[int, int, int] | None = None

    def set_bag_position(self, row: int, col: int, area: int) -> None:
        # The last byte identifies the area, not the slot. In the recorded
        # 0x0162 and 0x0148, the rightmost item is at (0, 0), area 1.
        self.bag_wire = (row, col, area)
        index = bench_index(row, col) if area == 1 else -1
        self.bag_slot = index if 0 <= index < 5 else -1


@dataclass
class BondState:
    bond_id: str
    ident: int
    count: int = 0
    layers: int = 0
    active: bool = False
    tier: int = 0
    disabled: bool = False


@dataclass
class EnemyPreview:
    enemy_key: str
    count: int = 1
    is_elite: bool = False
    is_boss: bool = False


@dataclass
class MatchState:
    # Match Init (0x012c)
    mode_id: str = ""
    stage_id: str = ""
    boss_id: str = ""
    hidden_boss_id: str = ""
    band_id: str = ""
    player_uid: str = ""
    banned_bonds: list[str] = field(default_factory=list)
    active_bond_pool: list[str] = field(default_factory=list)
    bond_pool_members: dict[str, list[int]] = field(default_factory=dict)
    squad_chess_ids: list[str] = field(default_factory=list)

    # Dynamic State (0x012e / 0x0162 / 0x0148)
    round_num: int = 0
    phase: int = 0            # 3 = PREP (休整期), 4 = BATTLE (战斗)
    act_num: int = 1
    phase_end_ts: int = 0
    start_lp: int = 0
    lp: int = 0
    shop_level: int = 1
    max_shop_level: int = 6
    funds: int = 0
    upgrade_price: int = 0
    refresh_price: int = 1
    free_refreshes: int = 0
    shop_frozen: bool = False
    deploy_cap: int = 8
    pending_funds: int = 0
    command_usable: bool = False

    shop_slots: list[ShopSlot] = field(default_factory=list)
    units: list[UnitPiece] = field(default_factory=list)
    hand_items: list[HandItem] = field(default_factory=list)
    offer_slots: list[ShopSlot] = field(default_factory=list)
    bonds: dict[str, BondState] = field(default_factory=dict)
    next_enemies: list[EnemyPreview] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    # Phase 2 only. Ordered by the explicit slot, cleared on the next round sync.
    choice_ids: tuple[str, ...] = ()

    # Bookkeeping for RL observation history
    round_buys: int = 0
    round_refreshes: int = 0
    round_actions: int = 0
    prev_round: int = 0
    prev_lp: int = 0
    lp_history: list[tuple[float, int]] = field(default_factory=list)
    last_cmd: int = 0
    last_hb_seq: int = -1
    packet_count: int = 0
    unknown_cmds: dict[int, int] = field(default_factory=dict)
    recent_unknown: list[tuple[int, bytes]] = field(default_factory=list)
    # The player block repeats the round even in a stand-alone shop update.
    # It does not tell us the phase, so it cannot make the match ready by itself.
    player_round: int = 0

    def state_fingerprint(self) -> tuple[Any, ...]:
        """Compact tuple that changes whenever shop/funds/units/items/round/phase changes."""
        return (
            self.round_num,
            self.phase,
            self.lp,
            self.shop_level,
            self.funds,
            self.upgrade_price,
            self.shop_frozen,
            tuple((s.slot_idx, s.num_id, s.price, s.sold, s.frozen) for s in self.shop_slots),
            tuple((u.uid, u.num_id, u.on_board, u.pos, u.bench_slot, tuple(u.items), tuple(u.item_uids)) for u in self.units),
            tuple((it.uid, it.num_id, it.bag_slot) for it in self.hand_items),
            tuple((o.slot_idx, o.num_id, o.sold) for o in self.offer_slots),
        )


class ProtocolDecoder:
    """Incrementally updates a MatchState from raw (cmd_id, payload) frames."""

    def __init__(self, cat: Catalogue, verbose: bool = False) -> None:
        self.cat = cat
        self.verbose = verbose
        self.state = MatchState()
        self.pending_sync: list[tuple[int, bytes]] = []
        for bid, rec in cat.bonds.items():
            self.state.bonds[bid] = BondState(bond_id=bid, ident=int(rec.get("identifier", 0)))

    def feed(self, cmd: int, payload: bytes) -> str | None:
        """Apply one frame to state. Returns a short event description if significant."""
        st = self.state
        st.packet_count += 1
        st.last_cmd = cmd

        # During a reconnect the regular RoundSync can be missing. Keep only
        # recent candidate player blocks in memory for the controller to verify.
        if cmd == 0x012C:
            self.pending_sync.clear()
        if not st.round_num and 200 <= len(payload) <= 0x20000 and b"\x00\x1a" in payload:
            self.pending_sync.append((cmd, payload))
            del self.pending_sync[:-4]

        if cmd == 0x0002:  # Heartbeat
            if len(payload) >= 4:
                st.last_hb_seq = struct.unpack_from(">I", payload, 0)[0]
            return None

        if cmd == 0x012C:  # Match Init
            self._parse_match_init(payload)
            return (
                f"MatchInit mode={st.mode_id} map={st.stage_id} "
                f"boss={self.cat.boss_name(st.boss_id)} band={self.cat.band_name(st.band_id)} "
                f"active_bonds={len(st.active_bond_pool)} squad={len(st.squad_chess_ids)}"
            )

        if cmd == 0x012E:  # Full Round / Phase / Shop / Player Sync
            self._parse_round_sync(payload)
            if st.round_num:
                self.pending_sync.clear()
            ph_name = {2: "CHOICE", 3: "PREP", 4: "BATTLE", 6: "BOSS_BATTLE"}.get(st.phase, f"P{st.phase}")
            return (
                f"RoundSync R{st.round_num} {ph_name} HP={st.lp} Lv{st.shop_level} "
                f"资金={st.funds} 升本={st.upgrade_price} 单位={len(st.units)}(上场{sum(u.on_board for u in st.units)}) "
                f"装备={len(st.hand_items)} 商店={[s.name for s in st.shop_slots if not s.sold]}"
            )

        if cmd == 0x0162:  # Player Runtime Snapshot after shop/unit action
            self._parse_player_op_snapshot(payload)
            return (
                f"PlayerSync HP={st.lp} Lv{st.shop_level} 资金={st.funds} 升本={st.upgrade_price} "
                f"单位={len(st.units)}(上场{sum(u.on_board for u in st.units)}) 装备={len(st.hand_items)} "
                f"商店={[s.name for s in st.shop_slots if not s.sold]}"
            )

        if cmd == 0x0132:  # Refresh shop / direct PlayerRuntimeData snapshot
            self._parse_refresh_snapshot(payload)
            return (
                f"RefreshSync HP={st.lp} Lv{st.shop_level} 资金={st.funds} 升本={st.upgrade_price} "
                f"单位={len(st.units)}(上场{sum(u.on_board for u in st.units)}) 装备={len(st.hand_items)} "
                f"商店={[s.name for s in st.shop_slots if not s.sold]}"
            )

        if cmd == 0x0148:  # Placement + Bond Delta Update
            self._parse_placement_update(payload)
            on_b = [(u.name, u.pos) for u in st.units if u.on_board]
            return f"PlaceUpdate 上场({len(on_b)}/{st.deploy_cap})={on_b}"

        if cmd in (0x0136, 0x016E):  # Timer tick / effect notification
            return None

        st.unknown_cmds[cmd] = st.unknown_cmds.get(cmd, 0) + 1
        st.recent_unknown.append((cmd, payload[:4096]))
        if len(st.recent_unknown) > 16:
            del st.recent_unknown[:-16]
        if self.verbose:
            print(f"  [proto] cmd=0x{cmd:04x} len={len(payload)} head={payload[:48].hex(' ')}")
        return f"UnhandledCmd 0x{cmd:04x} (len={len(payload)})"

    def _parse_match_init(self, payload: bytes) -> None:
        st = self.state
        r = ByteReader(payload)
        try:
            st.mode_id = r.str16()
            st.stage_id = r.str16()
            st.boss_id = r.str16()
            st.hidden_boss_id = r.str16()
        except Exception:
            pass

        # The 10 Ship strings right after hidden_boss_id are the BANNED/INACTIVE bonds
        ship_names = re.findall(rb"[a-z]+Ship", payload[:512])
        banned: list[str] = []
        for b in ship_names:
            s = b.decode("ascii")
            if s in self.cat.bonds and s not in banned:
                banned.append(s)
        if banned:
            st.banned_bonds = banned
            banned_set = set(banned)
            st.active_bond_pool = [bid for bid in self.cat.bond_ids if bid not in banned_set]
            for bid, bs in st.bonds.items():
                bs.disabled = bid in banned_set

        st.squad_chess_ids = [
            m.group().decode("ascii") for m in re.finditer(rb"chess_char_[0-9]+_[0-9]+_[a-z]", payload)
        ]

        m_band = re.search(rb"band_[a-z0-9_]+", payload)
        if m_band:
            st.band_id = m_band.group().decode("ascii")

        m_uid = re.search(rb"\x00\x09([0-9]{9})", payload[:1024])
        if m_uid:
            st.player_uid = m_uid.group(1).decode("ascii")

        tail_start = payload.find(b"ac_n_initial")
        if tail_start != -1:
            tail = payload[tail_start:]
            for m in re.finditer(rb"([a-z]+Ship)", tail):
                bname = m.group(1).decode("ascii")
                pos = m.end()
                if pos + 2 <= len(tail):
                    cnt = struct.unpack_from(">H", tail, pos)[0]
                    if 0 < cnt <= 40 and pos + 2 + 2 * cnt <= len(tail):
                        st.bond_pool_members[bname] = list(struct.unpack_from(f">{cnt}H", tail, pos + 2))

    def _apply_bond_record(self, rec_bytes: bytes) -> None:
        """Decode one 7-byte bond status record: [u8][u16 layers][u16 tmp][u8 ident][u8 on_board_count]."""
        st = self.state
        layers = struct.unpack_from(">H", rec_bytes, 1)[0]
        ident = rec_bytes[5]
        cnt = rec_bytes[6]
        binfo = self.cat.num_to_bond.get(ident)
        if not binfo:
            return
        bid = binfo["bondId"]
        bs = st.bonds[bid]
        bs.layers = layers
        bs.count = cnt
        ths = binfo.get("thresholds") or [1]
        tier = 0
        for t in ths:
            if cnt >= t:
                tier += 1
        bs.tier = tier
        bs.active = tier > 0

    def _parse_player_block(self, r: ByteReader, raw_payload: bytes) -> None:
        """Parse PlayerRuntimeData starting right at playerIndex byte (shared by 0x012e and 0x0162)."""
        st = self.state
        _p_idx = r.u8()
        hp = r.u16()
        player_round = r.u8()
        shop_level = r.u8()
        funds = r.u8()
        upgrade_cost = r.u8()
        refresh_cost = r.u8()
        _u0 = r.u8()
        free_refreshes = r.u8()
        _u1 = r.u8()
        _u2 = r.u8()

        slot_cnt = r.u8()
        slots: list[ShopSlot] = []
        if slot_cnt <= 12:
            for _ in range(slot_cnt):
                sidx = r.u8()
                price = r.u8()
                num_id = r.u16()
                sflag = r.u8()
                kind, rec = self.cat.resolve_num(num_id)
                if kind == "chess" and rec:
                    str_id = rec["chessId"]
                    name = self.cat.chess_name(str_id)
                elif kind == "item" and rec:
                    str_id = rec["id"]
                    name = self.cat.item_name(str_id)
                else:
                    str_id = f"id_{num_id}"
                    name = f"未知({num_id})"
                slots.append(
                    ShopSlot(
                        slot_idx=sidx,
                        price=price,
                        num_id=num_id,
                        kind=kind,
                        str_id=str_id,
                        name=name,
                        frozen=bool(sflag & 1),
                        sold=(num_id == 0),
                    )
                )

        # Owned chess units, item table (both equipped & unequipped), and placement records
        units: list[UnitPiece] = []
        raw_eq_uids: list[tuple[UnitPiece, list[int]]] = []
        all_items: list[HandItem] = []
        unit_by_uid: dict[int, UnitPiece] = {}
        item_by_uid: dict[int, HandItem] = {}

        if r.remaining >= 3:
            _flag = r.u8()  # 01 (or round number)
            chess_cnt = r.u16()
            if chess_cnt <= 40:
                for _ in range(chess_cnt):
                    if r.remaining < 11:
                        break
                    uid = r.u32()
                    eq_cnt = r.u16()
                    eq_uids: list[int] = []
                    if eq_cnt <= 6:
                        for _ in range(eq_cnt):
                            if r.remaining < 4:
                                break
                            eq_uids.append(r.u32())
                    if r.remaining < 5:
                        break
                    num_id = r.u16()
                    _u16_extra = r.u16()
                    _star = r.u8()
                    _, crec = self.cat.resolve_num(num_id)
                    cid = crec["chessId"] if crec else f"id_{num_id}"
                    u = UnitPiece(
                        uid=uid,
                        num_id=num_id,
                        chess_id=cid,
                        name=self.cat.chess_name(cid) if crec else cid,
                        is_golden=self.cat.is_golden_chess(cid) if crec else False,
                        items=[],
                        item_uids=eq_uids,
                    )
                    units.append(u)
                    unit_by_uid[uid] = u
                    if eq_uids:
                        raw_eq_uids.append((u, eq_uids))

        if r.remaining >= 2:
            item_cnt = r.u16()
            if item_cnt <= 20:
                for _ in range(item_cnt):
                    if r.remaining < 6:
                        break
                    uid = r.u32()
                    num_id = r.u16()
                    _, irec = self.cat.resolve_num(num_id)
                    iid = irec["id"] if irec else f"id_{num_id}"
                    it = HandItem(
                        uid=uid,
                        num_id=num_id,
                        item_id=iid,
                        name=self.cat.item_name(iid) if irec else iid,
                        is_golden=bool(irec.get("isGolden", False)) if irec else False,
                    )
                    all_items.append(it)
                    item_by_uid[uid] = it

        # 2-byte count field between item_table and placement_table (0x0000 in standard prep)
        if r.remaining >= 2:
            _extra_cnt = r.u16()

        # Resolve equipped item UIDs onto their owning units; remaining items are in the unequipped hand bag
        equipped_item_uids: set[int] = set()
        for u, eq_uids in raw_eq_uids:
            for euid in eq_uids:
                equipped_item_uids.add(euid)
                it_obj = item_by_uid.get(euid)
                if it_obj is not None:
                    u.items.append(it_obj.item_id)
        hand_items = [it for it in all_items if it.uid not in equipped_item_uids]

        if r.remaining >= 2:
            place_cnt = r.u16()
            if place_cnt <= 40:
                p_recs: list[tuple[int, int, int, int, int]] = []
                for _ in range(place_cnt):
                    if r.remaining < 10:
                        break
                    uid = r.u32()
                    row, col = struct.unpack_from(">hh", r.data, r.pos)
                    r.skip(4)
                    d_or_z = r.u8()
                    slot_b = r.u8()
                    p_recs.append((uid, row, col, d_or_z, slot_b))
                non3_uids = {uid for uid, _rw, _cl, _dz, sb in p_recs if sb != 3}
                for uid, row, col, d_or_z, slot_b in p_recs:
                    if uid in unit_by_uid:
                        u = unit_by_uid[uid]
                        # Summon tokens (e.g. 狼群) share owner's uid with slot_b == 3; never overwrite owner!
                        if slot_b == 3 and (uid in non3_uids or u.on_board or (2 <= row <= 5 and 0 <= col <= 15)):
                            continue
                        if 2 <= row <= 5 and 0 <= col <= 15:
                            u.on_board = True
                            u.pos = (row, col)
                            u.facing = d_or_z
                        elif not u.on_board:
                            u.on_board = False
                            u.pos = None
                            u.bench_slot = bench_index(row, col)
                    elif uid in item_by_uid:
                        item_by_uid[uid].set_bag_position(row, col, slot_b)

        st.lp = hp
        st.player_round = player_round
        st.shop_level = max(1, shop_level)
        st.funds = funds
        st.upgrade_price = upgrade_cost
        st.refresh_price = max(0, refresh_cost)
        st.free_refreshes = free_refreshes
        st.shop_frozen = bool(slots and all(s.frozen for s in slots if not s.sold))
        st.shop_slots = slots
        st.units = units
        st.hand_items = hand_items

        # Parse 26-bond table (`00 1a` followed by 26 * 7-byte records) & deployCap
        rest = raw_payload[r.pos :]
        bpos = rest.find(b"\x00\x1a")
        if bpos != -1 and bpos + 2 + 26 * 7 <= len(rest):
            boff = bpos + 2
            for i in range(26):
                self._apply_bond_record(rest[boff + 7 * i : boff + 7 * (i + 1)])
            cap_off = boff + 26 * 7
            # deployCap sits right after the 26 bond records (either +0 or +2 depending on zero pad)
            for delta in (0, 1, 2):
                if cap_off + delta < len(rest):
                    c = rest[cap_off + delta]
                    if 4 <= c <= 16:
                        st.deploy_cap = c
                        break

        st.effects = [m.group().decode("ascii") for m in re.finditer(rb"aceffect_[a-z0-9_]+", raw_payload)]
        # Parse strategy command usability from aceffect_band_* tail block:
        #   aceffect_band_97 [u8 unlocked] [u16 used_or_flag] [u8 max_uses] [u32 cost] [u8 usable] [u32 rem]
        m_b = re.search(rb"aceffect_band_[0-9]+", raw_payload)
        if m_b and m_b.end() + 13 <= len(raw_payload):
            tail_b = raw_payload[m_b.end() : m_b.end() + 13]
            used_cnt = struct.unpack_from(">H", tail_b, 1)[0]
            max_uses = tail_b[3]
            usable_flag = tail_b[8]
            st.command_usable = bool(tail_b[0] and usable_flag and (max_uses == 0 or used_cnt < max_uses))

    @staticmethod
    def _choice_ids(data: bytes) -> tuple[str, ...]:
        """Single-player draft header, then three (str16, slot, flags) entries."""
        if not data.startswith(b"\x00\x00\x01\x00\x03"):
            return ()
        cards = [""] * 3
        pos = 5
        for _ in range(3):
            size = int.from_bytes(data[pos:pos+2], "big")
            pos += 2
            if not 1 <= size <= 96 or pos + size + 2 > len(data):
                return ()
            key = data[pos:pos+size]
            pos += size
            slot, flags = data[pos:pos+2]
            pos += 2
            if (slot >= 3 or cards[slot] or flags or
                    not re.fullmatch(rb"[a-zA-Z0-9_]+", key)):
                return ()
            cards[slot] = key.decode("ascii")
        return tuple(cards)

    def _parse_round_sync(self, payload: bytes) -> None:
        st = self.state
        st.choice_ids = ()
        r = ByteReader(payload)
        try:
            act_num = r.u8()
            phase = r.u8()
            round_num = r.u8()
            end_ts = r.u64()
            r.skip(6)  # 00 01 01 00 01 01
            max_lp = r.u16()
            r.skip(1)  # 02 (prep) or 04 (battle)
            r.skip(8)  # 8 bytes

            enemies: list[EnemyPreview] = []
            if phase == 2:
                choice_ids = self._choice_ids(payload[r.pos:])
                # Phase 2 = Bounty / Tactical 3-choice screen: player block starts after 8x 0xff sentinel!
                ff8 = payload.find(b"\xff\xff\xff\xff\xff\xff\xff\xff", r.pos)
                if ff8 != -1 and ff8 + 12 < len(payload):
                    r.pos = ff8 + 8
                else:
                    # Fallback: locate playerCount=1 + playerIdx=1 + hp=max_lp
                    sig = struct.pack(">IBH", 1, 1, max_lp)
                    sp = payload.find(sig, r.pos)
                    if sp != -1:
                        r.pos = sp
            else:
                enemy_cnt = r.u8()
                if enemy_cnt <= 32:
                    for _ in range(enemy_cnt):
                        cnt = r.u8()
                        ekey = r.str16()
                        _flags = (r.u8(), r.u8(), r.u8())
                        enemies.append(EnemyPreview(enemy_key=ekey, count=max(1, cnt)))

            player_cnt = r.u32()
            if player_cnt >= 1 and r.remaining >= 14:
                self._parse_player_block(r, payload)

            if st.start_lp == 0:
                st.start_lp = max(1, max_lp or st.lp or 20)
                st.prev_lp = st.lp
                st.prev_round = round_num
            elif round_num != st.prev_round and round_num > 0:
                lost = max(0, st.prev_lp - st.lp) / max(1, st.start_lp)
                st.lp_history.append((lost, 0))
                st.prev_lp = st.lp
                st.prev_round = round_num
                st.round_buys = 0
                st.round_refreshes = 0
                st.round_actions = 0

            st.act_num = act_num
            st.phase = phase
            if phase == 2:
                st.choice_ids = choice_ids
            st.round_num = round_num
            st.phase_end_ts = end_ts
            if enemies:
                st.next_enemies = enemies
        except Exception as e:
            if self.verbose:
                print(f"  [proto] parse 0x012e warning: {e}")

    def _parse_player_op_snapshot(self, payload: bytes) -> None:
        """Parse cmd 0x0162: [u32 op_seq][u8 00][u16 player_cnt=1][PlayerRuntimeData]."""
        if len(payload) < 20:
            return
        r = ByteReader(payload)
        try:
            _op_seq = r.u32()
            _pad = r.u8()
            player_cnt = r.u16()
            if player_cnt >= 1 and r.remaining >= 14:
                self._parse_player_block(r, payload)
        except Exception as e:
            if self.verbose:
                print(f"  [proto] parse 0x0162 warning: {e}")

    def _parse_refresh_snapshot(self, payload: bytes) -> None:
        """Parse cmd 0x0132: starts directly at PlayerRuntimeData (playerIndex byte)."""
        if len(payload) < 14:
            return
        r = ByteReader(payload)
        try:
            self._parse_player_block(r, payload)
        except Exception as e:
            if self.verbose:
                print(f"  [proto] parse 0x0132 warning: {e}")

    def _parse_placement_update(self, payload: bytes) -> None:
        """Parse cmd 0x0148: [u8 playerIdx][u16 placeCnt][10B each][u16 bondCnt][7B each]."""
        st = self.state
        r = ByteReader(payload)
        try:
            _pidx = r.u8()
            cnt = r.u16()
            unit_by_uid = {u.uid: u for u in st.units}
            item_by_uid = {it.uid: it for it in st.hand_items}
            p_recs: list[tuple[int, int, int, int, int]] = []
            for _ in range(cnt):
                if r.remaining < 10:
                    break
                uid = r.u32()
                row, col = struct.unpack_from(">hh", r.data, r.pos)
                r.skip(4)
                d_or_z = r.u8()
                slot_b = r.u8()
                p_recs.append((uid, row, col, d_or_z, slot_b))
            non3_uids = {uid for uid, _rw, _cl, _dz, sb in p_recs if sb != 3}
            for uid, row, col, d_or_z, slot_b in p_recs:
                if uid in unit_by_uid:
                    u = unit_by_uid[uid]
                    # Summon tokens (e.g. 狼群) share owner's uid with slot_b == 3; do not overwrite owner's position!
                    if slot_b == 3 and (uid in non3_uids or u.on_board or (2 <= row <= 5 and 0 <= col <= 15)):
                        continue
                    if 2 <= row <= 5 and 0 <= col <= 15:
                        u.on_board = True
                        u.pos = (row, col)
                        u.facing = d_or_z
                    else:
                        u.on_board = False
                        u.pos = None
                        u.bench_slot = bench_index(row, col)
                elif uid in item_by_uid:
                    item_by_uid[uid].set_bag_position(row, col, slot_b)
            if r.remaining >= 2:
                bcnt = r.u16()
                for _ in range(bcnt):
                    if r.remaining < 7:
                        break
                    rec = payload[r.pos : r.pos + 7]
                    r.skip(7)
                    self._apply_bond_record(rec)
        except Exception as e:
            if self.verbose:
                print(f"  [proto] parse 0x0148 warning: {e}")
