"""What the make-believe client (trial/) needs: one model for all its processes, and the client's memory as the decoder would fill it."""
import contextlib
import ctypes
from multiprocessing.connection import Client, Listener
import os
import threading


def quiet():
    """Idle priority: this takes only what is left over."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = ctypes.c_void_p, ctypes.c_uint32
    k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def serve(hello, ask):
    """one model for all the processes of a run: each of its own would take 2.7 GB"""
    listen, lock = Listener(("127.0.0.1", 0), authkey=b"ops15"), threading.Lock()

    def one(c):
        with contextlib.suppress(EOFError, OSError):
            c.send(hello)
            while True:
                q = c.recv()
                with lock:
                    r = ask(q)
                c.send(r)

    def door():
        with contextlib.suppress(OSError):
            while True:
                threading.Thread(target=one, args=(listen.accept(),), daemon=True).start()
    threading.Thread(target=door, daemon=True).start()
    os.environ["OPS15_SHARED"] = str(listen.address[1])
    return listen


@contextlib.contextmanager
def shared():
    import runtime
    with Client(("127.0.0.1", int(os.environ["OPS15_SHARED"])), authkey=b"ops15") as c:
        def ask(q):
            c.send(q)
            return c.recv()
        hello = c.recv()
        os.environ.update(runtime.bridge_env(hello["places"], runtime.model_config()))
        yield hello, ask


_num = {}


def num(x):
    return _num.setdefault(x, len(_num) + 1)


def load(st, v, truth=None, phase=3):
    """MatchState as the decoder would fill it"""
    from mumu_bridge.protocol import BondState, EnemyPreview, HandItem, ShopSlot, UnitPiece
    st.mode_id, st.stage_id, st.boss_id, st.hidden_boss_id, st.band_id = "mode_single_20", v["stage"], v["boss"], v["hidden"], v["band"]
    st.banned_bonds = list(v["banned"])
    st.active_bond_pool = [b for b in st.bonds if b not in st.banned_bonds]
    st.round_num = st.player_round = v["round"]
    st.phase, st.lp, st.funds = phase, v["lp"], v["funds"]
    st.start_lp = st.start_lp or v["lp"]
    st.shop_level, st.max_shop_level, st.upgrade_price = v["level"], v["maxLevel"], v["upgrade"]
    st.refresh_price, st.free_refreshes, st.deploy_cap = v["refresh"], v["free"], v["cap"]
    st.command_usable = v["command"]
    if v["offers"]:               # the three cards stand where the shop was
        o = [s for s in v["offers"][0]["slots"] if not s.get("sold")]
        st.shop_slots = [ShopSlot(s["i"], 0, num(s["id"]), s["kind"], s["id"], s["id"]) for s in o]
        assert len(st.shop_slots) <= 6 and not any(s["price"] for s in o), o
    else:
        st.shop_slots = [ShopSlot(s["i"], 0, 0, "unknown", "id_0", "", False, True) if s.get("sold") else
                         ShopSlot(s["i"], s["price"], num(s["id"]), s["kind"], s["id"], s["id"], s["frozen"]) for s in v["shop"]]
    st.shop_frozen = bool(st.shop_slots and all(s.frozen for s in st.shop_slots if not s.sold))
    st.units = [UnitPiece(u["uid"], num(u["id"]), u["id"], u["id"], u["id"].endswith("_b"), u["on"],
                          (u["row"], u["col"]) if u["on"] else None, u.get("facing", 1), -1 if u["on"] else u["slot"],
                          list(u["items"]), list(u["item_uids"])) for u in sorted(v["units"], key=lambda u: u["uid"])]     # not the simulator's own order
    st.summons = {}
    for t in v["tokens"]:
        st.summons.setdefault(t["owner"], []).append((t["on"], t.get("row", -1), t.get("col", -1), t.get("facing", 1), -1 if t["on"] else t["slot"]))
    st.hand_items = [HandItem(x["uid"], num(x["id"]), x["id"], x["id"], bag_slot=x["slot"]) for x in v["items"]]
    for b, s in st.bonds.items():
        c, t, a = v["bonds"].get(b, (0, 0, False))
        st.bonds[b] = BondState(b, s.ident, c, int(v["layers"].get(b, 0)), a, t, b in st.banned_bonds)
    if phase != 2:                # the packets of a draft hold the three cards in the place of the enemies
        st.next_enemies = [EnemyPreview(e["key"], e["count"]) for e in v["enemies"]]
    st.choice_ids = ()
