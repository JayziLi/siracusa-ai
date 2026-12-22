"""A game that is already under way when the player connects.

Memory is a ring of the packets that came last. The one that opened the match (stage, leader, strategy, forbidden covenants) may have been
overwritten; then it comes from the player's own book (live_state.json), if that book is surely of this game. And after a reconnection the
packet that tells round and phase may be missing; then the numbers on the screen tell which prep it is.

What the human has bought, sold, moved or fought in the meantime does not matter: the book is made again from memory anyway."""
from copy import deepcopy
import time

from mumu_bridge import mem_reader, protocol
from runtime import BAND, MAIN
from summons import RecordingDecoder


class LiveTailer(mem_reader.MuMuStreamTailer):
    """Holds on to the buffer of the connection that is alive. The one of a connection that is over stays in memory with all it has received,
    and looks as good: on 12-21 the network broke in round 12, and the player went on with the old buffer, in which nothing ever changed. The
    server sends something every three seconds, so the buffer that gets it is the right one, and while none does there is no match."""
    WAIT = 8.

    def attach(self, wait_live_sec=0.):
        found = mem_reader.scan_live_match_buffers(self.pid)
        c = self._alive(found)
        if c is None:
            return None
        self.base_addr, self.sbuf_addr, self.ring_start, self.ring_size = c.addr, c.sbuf_addr, c.ring_start, c.ring_size
        self.ring_off = (c.addr - c.ring_start) % c.ring_size
        self.cursor, self.is_midmatch, self.last_heartbeat_seq, self.last_activity_ts, self._rx_buf = 0, c.is_midmatch, -1, time.time(), bytearray()
        return c

    def _alive(self, found):
        end = time.monotonic() + self.WAIT
        while found and time.monotonic() < end:
            for c in found:
                sb = mem_reader._parse_valid_sbuf(mem_reader.read_bytes(self.pid, c.sbuf_addr, mem_reader._SBUF_SIZE), c.sbuf_addr)
                if sb and (sb.sb_data, sb.sb_datalen) == (c.ring_start, c.ring_size) and sb.write_off != c.write_off:
                    return c
            time.sleep(.1)
        return None


def met(st, g, base_of):
    """how many operators in memory the book knows: the same uid for the same operator (a number is given once in a game)"""
    book = {p.get("mem_uid"): base_of(p["id"]) for p in g.get("pieces", [])}
    return sum(book.get(u.uid) == base_of(u.chess_id) for u in st.units)


def same_game(st, g, base_of):
    """Is g the book of the game that memory shows?"""
    if not g or g.get("result") or not g.get("info_seen") or not g.get("stage_seen") or st.round_num < g.get("round_done", 0):
        return False
    if st.stage_id and (st.stage_id, st.boss_id, st.band_id, set(st.banned_bonds)) != (
            g.get("stage_guess"), g.get("boss"), g.get("band_id"), set(g.get("disabled_bonds", []))):
        return False
    return met(st, g, base_of) > 0 or bool(st.stage_id) and len(g.get("pieces", [])) < 4


def opening(st, g, pid, base_of):
    """Does the state know how the game was opened? If memory has lost it, the book puts it back."""
    if st.mode_id:
        return True
    if not same_game(st, g, base_of) or g.get("focus") != MAIN or g.get("band_id") != BAND or MAIN in g.get("disabled_bonds", []):
        return False
    if g.get("pid") != pid and met(st, g, base_of) < min(3, len(st.units)):
        return False
    st.mode_id, st.stage_id, st.boss_id, st.band_id = "mode_single_20", g["stage_guess"], g["boss"], g["band_id"]
    st.hidden_boss_id = ""
    st.active_bond_pool, st.banned_bonds = list(g["active_cores"]), list(g["disabled_bonds"])
    return True


def prep_on_screen(dec, rnd, lp, gold):
    """Connected, but no packet has told round and phase. The screen shows a prep with these numbers: the state of the player that agrees
    with them, or None."""
    st = dec.state
    if st.round_num or st.phase or not rnd or not 1 <= rnd <= 30 or not lp or gold is None or not 0 <= gold < 256:
        return None
    if st.player_round:
        x = deepcopy(st)
    else:
        x = None
        for _, data in reversed(dec.pending_sync):
            hits = [p for level in range(1, 7) for p in _all(data, bytes([1, 0, lp, rnd, level, gold]))]
            if not hits:
                continue
            if len(hits) > 1 or not _has_bonds(dec, data[hits[0]:]):
                return None
            tmp = RecordingDecoder(dec.cat)
            tmp.state = deepcopy(st)
            tmp._parse_refresh_snapshot(data[hits[0]:])
            x = tmp.state
            break
    if x is None or (x.player_round, x.lp, x.funds) != (rnd, lp, gold):
        return None
    slots, bag = x.shop_slots, x.hand_items
    if (
        not slots or len({s.slot_idx for s in slots}) != len(slots) or len({q.bag_slot for q in bag}) != len(bag)
        or any(not 0 <= s.slot_idx < 6 or (not s.sold and s.kind not in ("chess", "item")) for s in slots)
    ):
        return None
    x.round_num, x.phase = x.player_round, 3
    x.start_lp, x.prev_round, x.prev_lp = max(lp, x.start_lp or 0), rnd, lp
    return x


def prep_in_memory(dec, lp=None, gold=None, least=1):
    """The same without the number of the round, which round 15 shows as "??" (12-20: nothing could have connected it again there). The packet
    tells it: the one block of a player in it, its covenants and its shop in order, that agrees with whatever can be read on the screen."""
    st = dec.state
    if st.player_round and st.player_round >= least and lp in (None, st.lp) and gold in (None, st.funds):
        return prep_on_screen(dec, st.player_round, st.lp, st.funds)
    for _, data in reversed(dec.pending_sync):
        found = {}
        for k in range(13, len(data) - 183):
            if data[k:k + 2] != b"\x00\x1a" or set(data[k + 7:k + 184:7]) != set(dec.cat.num_to_bond):
                continue
            for p in range(max(0, k - 4000), k - 5):
                one, zero, life, rnd, level, funds = data[p:p + 6]
                if one == 1 and zero == 0 and least <= rnd <= 30 and 1 <= level <= 6 and 0 < life <= 60 and lp in (None, life) and gold in (None, funds) and (rnd, life, funds) not in found:
                    found[rnd, life, funds] = prep_on_screen(dec, rnd, life, funds)
        good = [x for x in found.values() if x is not None and x.units]
        if good:
            return good[0] if len(good) == 1 else None
    return None


def _all(data, head):
    out, p = [], data.find(head)
    while p >= 0:
        out.append(p)
        p = data.find(head, p + 1)
    return out


def _has_bonds(dec, block):
    """the list of all 26 covenants follows: this is a whole player block and not six bytes that look like one"""
    return any(set(block[k + 7:k + 184:7]) == set(dec.cat.num_to_bond) for k in range(13, len(block) - 183) if block[k:k + 2] == b"\x00\x1a")


assert hasattr(protocol.ProtocolDecoder, "_parse_refresh_snapshot")
