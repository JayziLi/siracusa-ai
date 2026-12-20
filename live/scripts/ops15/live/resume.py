"""A game that is already under way when the player connects.

Memory is a ring of the packets that came last. The one that opened the match (stage, leader, strategy, forbidden covenants) may have been
overwritten; then it comes from the player's own book (live_state.json), if that book is surely of this game. And after a reconnection the
packet that tells round and phase may be missing; then the numbers on the screen tell which prep it is.

What the human has bought, sold, moved or fought in the meantime does not matter: the book is made again from memory anyway."""
from copy import deepcopy

from mumu_bridge import protocol
from runtime import BAND, MAIN
from summons import RecordingDecoder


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
