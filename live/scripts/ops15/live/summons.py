"""Summons (狼群 of 伺夜, 指挥中心 of 可露希尔, 樱桃三号 of 渡桥) on the real client, by memory only.

The simulator that trained the model puts a summon that nobody has placed on a tile of its own choice when the battle starts. The client
leaves it on the bench. So the layout bridge tells that tile, and board.py has the summon dragged there at the end of every prep. At
the start of the next prep it goes back to the bench, where the simulator keeps it while the model shops and lays out. Here is what
reads them.

The client lists a summon in its placement table under the uid of its owner with 3 in the last byte. mumu_bridge/protocol.py skips these
records; RecordingDecoder keeps them in state.summons. It also writes the frames it decodes to a file of this machine, so that
what the client really sends can be checked later. Nothing is written to the game.
"""
import inspect
import json
import re
import textwrap
import time

from mumu_bridge import protocol

FREEZE = 0x0140            # [player 1][1 frozen / 0 thawed]: the only answer to the 冻结 button, no shop comes with it (found on 12-18)
FRAMES = (0x012C, 0x012E, 0x0132, FREEZE, 0x0148, 0x0162, 0x016E)


def _with_summons(name, full):
    """The decoder's own method, with the records that it skips handed on."""
    src = textwrap.dedent(inspect.getsource(getattr(protocol.ProtocolDecoder, name)))
    key = "non3_uids = {uid for uid, _rw, _cl, _dz, sb in p_recs if sb != 3}"
    if src.count(key) != 1:
        raise RuntimeError(f"mumu_bridge/protocol.py 已变化，无法读取召唤物: {name}")
    out = {}
    exec(compile(src.replace(key, f"{key}; self.keep_summons(p_recs, {full})"), protocol.__file__, "exec"), vars(protocol) | {"__name__": "ops15_summons"}, out)
    return out[name]


class RecordingDecoder(protocol.ProtocolDecoder):
    folder = None            # where the frames go; None = nowhere
    _file = None

    _parse_player_block = _with_summons("_parse_player_block", True)
    _parse_placement_update = _with_summons("_parse_placement_update", False)

    def keep_summons(self, recs, full):
        have, now = {} if full else dict(getattr(self.state, "summons", None) or {}), {}
        for uid, row, col, facing, area in recs:
            if area == 3:
                on = 2 <= row <= 5 and 0 <= col <= 15
                q, rows = (on, row, col, facing, -1 if on else protocol.bench_index(row, col)), now.setdefault(uid, [])
                if q not in rows:
                    rows.append(q)
        self.state.summons = {**have, **now}

    def feed(self, cmd, payload):
        if self.folder is not None and cmd in FRAMES:
            try:
                if cmd == 0x012C or RecordingDecoder._file is None:
                    self.folder.mkdir(parents=True, exist_ok=True)
                    RecordingDecoder._file = self.folder / f"frames_{time.strftime('%m%d_%H%M%S')}.jsonl"
                with open(RecordingDecoder._file, "a", encoding="utf8") as f:
                    f.write(json.dumps([round(time.time(), 3), cmd, bytes(payload).hex()]) + "\n")
            except OSError:
                pass
        out = super().feed(cmd, payload)
        if cmd == 0x012E:        # only this one lists what has made the enemies stronger; state.effects is emptied of it by the next packet
            self.state.enemy_effects = (self.state.round_num, [m.decode("ascii") for m in re.findall(rb"aceffect_enemy_[a-z0-9_]+", bytes(payload))])
        if cmd == FREEZE and len(payload) == 2 and payload[0] == 1 and payload[1] in (0, 1):
            for s in self.state.shop_slots:
                if not s.sold:
                    s.frozen = bool(payload[1])
            self.state.shop_frozen = bool(payload[1] and any(not s.sold for s in self.state.shop_slots))
        return out


def listed(ms):
    """[(uid of the owner, on the board, memory row, column, facing, bench slot)]; a summon is gone when its owner leaves the board. An owner may
    have some on the board and the rest on the bench (全自动造型仪 of 罗比菈塔 comes three at a time)."""
    on = {u.uid for u in ms.units if u.on_board}
    return [(uid, *q) for uid, v in sorted((getattr(ms, "summons", None) or {}).items()) if uid in on for q in (v if isinstance(v, list) else [v])]
