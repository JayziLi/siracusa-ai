"""Strictly external, read-only memory reader for MuMuNxDevice.exe (libslirp TCP sbuf).

Architecture:
- MuMu 12's host-side NAT TCP stack (libslirp) stores each TCP connection's receive ring
  buffer with a 32-byte control header (`struct sbuf`):
      struct sbuf {
          uint32_t sb_cc;       // queued unread bytes
          uint32_t sb_datalen;  // ring buffer capacity in bytes (e.g. 131400 = 90 * 1460)
          char    *sb_wptr;     // exact committed write pointer inside [sb_data, sb_data + sb_datalen)
          char    *sb_rptr;     // exact read pointer inside [sb_data, sb_data + sb_datalen)
          char    *sb_data;     // ring buffer base pointer
      };
- Instead of guessing ring boundaries or parsing past the write frontier into stale bytes,
  we locate the live Garrison Protocol socket's `struct sbuf` once at attach time (~0.8s)
  and thereafter read ONLY the 32-byte `sbuf` header + the exact newly committed byte slice
  `[read_off, sb_wptr)` into a standard TCP stream accumulator (`bytearray`), framing
  `[uint32_be plen][uint32_be cmd][payload]` packets cleanly across arbitrary TCP splits
  and ring wrap-arounds.

Safety constraints:
- Strictly external read-only (`PROCESS_QUERY_INFORMATION | PROCESS_VM_READ`).
- Opens handle only for the duration of a single read/scan and closes immediately.
- Never writes, injects, hooks, modifies files, or touches network packets.
- Never touches the official PC client (Arknights.exe).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
import subprocess
import time
from dataclasses import dataclass

try:
    import numpy as _np
except Exception:
    _np = None

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
MEM_COMMIT = 0x1000
PAGE_GUARD = 0x100
PAGE_NOACCESS = 0x01
PAGE_READWRITE = 0x04

_SBUF_FMT = "<IIQQQ"  # sb_cc, sb_datalen, sb_wptr, sb_rptr, sb_data
_SBUF_SIZE = struct.calcsize(_SBUF_FMT)
_MIN_DATALEN = 4096
_MAX_DATALEN = 4 * 1024 * 1024

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
_k32.OpenProcess.restype = wt.HANDLE
_k32.CloseHandle.argtypes = [wt.HANDLE]
_k32.CloseHandle.restype = wt.BOOL
_k32.ReadProcessMemory.argtypes = [
    wt.HANDLE,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
_k32.ReadProcessMemory.restype = wt.BOOL


class _MBI(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD),
        ("PartitionId", wt.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


_k32.VirtualQueryEx.argtypes = [wt.HANDLE, ctypes.c_void_p, ctypes.POINTER(_MBI), ctypes.c_size_t]
_k32.VirtualQueryEx.restype = ctypes.c_size_t


def find_mumu_pid() -> int:
    """Locate the primary MuMuNxDevice.exe process (highest WorkingSet64)."""
    cmd = (
        "(Get-Process MuMuNxDevice -ErrorAction SilentlyContinue "
        "| Sort-Object WorkingSet64 -Descending | Select-Object -First 1).Id"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True).strip()
    if not out:
        raise RuntimeError("未检测到运行中的 MuMuNxDevice.exe 进程，请先启动 MuMu 模拟器。")
    return int(out)


def read_bytes(pid: int, addr: int, size: int) -> bytes:
    """Open handle, clamp to committed region boundary, read once (read-only), and close handle."""
    if size <= 0 or addr <= 0:
        return b""
    h = _k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        raise PermissionError(f"OpenProcess(READ) 失败 (PID={pid}, err={ctypes.get_last_error()})")
    try:
        mbi = _MBI()
        if not _k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi)):
            return b""
        if mbi.State != MEM_COMMIT or (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)):
            return b""
        region_end = (mbi.BaseAddress or 0) + mbi.RegionSize
        clamped = min(size, max(0, region_end - addr))
        if clamped <= 0:
            return b""
        buf = ctypes.create_string_buffer(clamped)
        nread = ctypes.c_size_t(0)
        ok = _k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, clamped, ctypes.byref(nread))
        if not ok or nread.value == 0:
            return b""
        return buf.raw[: nread.value]
    finally:
        _k32.CloseHandle(h)


def _read_ring_slice(pid: int, sb_data: int, sb_datalen: int, start_off: int, end_off: int) -> bytes:
    """Read the exact circular slice [start_off, end_off) inside [sb_data, sb_data + sb_datalen)."""
    start_off %= sb_datalen
    end_off %= sb_datalen
    if start_off == end_off:
        return b""
    if end_off > start_off:
        return read_bytes(pid, sb_data + start_off, end_off - start_off)
    part1 = read_bytes(pid, sb_data + start_off, sb_datalen - start_off)
    part2 = read_bytes(pid, sb_data, end_off) if end_off > 0 else b""
    return part1 + part2


@dataclass
class SbufState:
    addr: int        # Address of `struct sbuf`
    sb_cc: int
    sb_datalen: int
    sb_wptr: int
    sb_rptr: int
    sb_data: int

    @property
    def write_off(self) -> int:
        return (self.sb_wptr - self.sb_data) % self.sb_datalen

    @property
    def read_off(self) -> int:
        return (self.sb_rptr - self.sb_data) % self.sb_datalen


def _parse_valid_sbuf(raw: bytes | ctypes.Array, addr: int, offset: int = 0) -> SbufState | None:
    """Decode and verify all libslirp `struct sbuf` invariants (zero-copy via offset)."""
    if len(raw) - offset < _SBUF_SIZE:
        return None
    sb_cc, sb_datalen, sb_wptr, sb_rptr, sb_data = struct.unpack_from(_SBUF_FMT, raw, offset)
    if not (_MIN_DATALEN <= sb_datalen <= _MAX_DATALEN):
        return None
    if sb_data < 0x10000 or sb_data > 0x7FFFFFFFFFFF or (sb_data & 7) != 0:
        return None
    sb_end = sb_data + sb_datalen
    if not (sb_data <= sb_wptr <= sb_end and sb_data <= sb_rptr <= sb_end):
        return None
    if sb_cc > sb_datalen:
        return None
    if ((sb_wptr - sb_rptr) % sb_datalen) != (sb_cc % sb_datalen):
        return None
    return SbufState(
        addr=addr,
        sb_cc=sb_cc,
        sb_datalen=sb_datalen,
        sb_wptr=sb_wptr,
        sb_rptr=sb_rptr,
        sb_data=sb_data,
    )


@dataclass
class StreamCandidate:
    addr: int          # Anchor packet address (0x012c Match Init or latest intact 0x012e Round Sync)
    init_len: int      # Anchor payload length
    mode_id: str
    stage_id: str
    tail_packets: int  # Valid complete framed packets from anchor up to exact sb_wptr
    last_hb_seq: int   # Highest heartbeat seq observed up to exact sb_wptr
    tail_end: int      # Total valid framed bytes from anchor up to exact sb_wptr
    sbuf_addr: int = 0
    ring_start: int | None = None
    ring_size: int = 0
    write_off: int = 0
    is_midmatch: bool = False
    round_num: int = 0


def _list_rw_regions(h: wt.HANDLE, min_size: int = 4096) -> list[tuple[int, int]]:
    regions: list[tuple[int, int]] = []
    addr = 0
    mbi = _MBI()
    while _k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi)):
        if (
            mbi.State == MEM_COMMIT
            and mbi.Protect == PAGE_READWRITE
            and not (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS))
            and mbi.RegionSize >= min_size
        ):
            regions.append((mbi.BaseAddress or 0, int(mbi.RegionSize)))
        nxt = (mbi.BaseAddress or 0) + mbi.RegionSize
        if nxt <= addr:
            break
        addr = nxt
    return regions


def _validate_012c_header(data: bytes, hdr_pos: int) -> tuple[int, str, str] | None:
    if hdr_pos < 0 or hdr_pos + 32 > len(data):
        return None
    plen, cmd = struct.unpack_from(">II", data, hdr_pos)
    if cmd != 0x0000012C or not (256 <= plen <= 0x20000):
        return None
    p = hdr_pos + 8
    mlen = struct.unpack_from(">H", data, p)[0]
    if not (5 <= mlen <= 40) or p + 2 + mlen + 2 > len(data):
        return None
    try:
        mode_id = data[p + 2 : p + 2 + mlen].decode("ascii")
    except UnicodeDecodeError:
        return None
    if not mode_id.startswith("mode_"):
        return None
    p2 = p + 2 + mlen
    slen = struct.unpack_from(">H", data, p2)[0]
    if not (5 <= slen <= 40) or p2 + 2 + slen > len(data):
        return None
    try:
        stage_id = data[p2 + 2 : p2 + 2 + slen].decode("ascii")
    except UnicodeDecodeError:
        return None
    if "autochess" not in stage_id:
        return None
    return plen, mode_id, stage_id


def _find_protocol_anchors(h: wt.HANDLE, regions: list[tuple[int, int]]) -> tuple[list[tuple[int, int, str, str]], list[tuple[int, int, int]]]:
    """Single RW pass collecting candidate 0x012c Match Init and 0x012e Round Sync addresses."""
    CHUNK = 16 * 1024 * 1024
    buf = ctypes.create_string_buffer(CHUNK)
    nread = ctypes.c_size_t(0)
    anchors_12c: list[tuple[int, int, str, str]] = []
    anchors_12e: list[tuple[int, int, int]] = []
    seen_12c: set[int] = set()
    seen_12e: set[int] = set()

    for base, size in regions:
        if size < 32 * 1024:
            continue
        off = 0
        while off < size:
            to_read = min(CHUNK, size - off)
            if _k32.ReadProcessMemory(h, ctypes.c_void_p(base + off), buf, to_read, ctypes.byref(nread)) and nread.value > 32:
                data = ctypes.string_at(buf, nread.value)
                # 1. Scan 0x012c Match Init
                idx = 0
                while True:
                    pos = data.find(b"\x00\x00\x01\x2c\x00", idx)
                    if pos == -1:
                        break
                    if pos >= 4 and pos + 12 < len(data) and data[pos + 6 : pos + 11] == b"mode_":
                        res = _validate_012c_header(data, pos - 4)
                        if res:
                            abs_addr = base + off + pos - 4
                            if abs_addr not in seen_12c:
                                seen_12c.add(abs_addr)
                                anchors_12c.append((abs_addr, res[0], res[1], res[2]))
                    idx = pos + 4
                # 2. Scan 0x012e Round Sync (used when 0x012c was already overwritten by ring wrap)
                idx = 0
                while True:
                    pos = data.find(b"\x00\x00\x01\x2e", idx)
                    if pos == -1:
                        break
                    if pos >= 4 and pos + 16 < len(data):
                        plen = struct.unpack_from(">I", data, pos - 4)[0]
                        act, phase, rnd = data[pos + 4], data[pos + 5], data[pos + 6]
                        if 100 <= plen <= 0x20000 and 1 <= act <= 5 and phase in (2, 3, 4) and 1 <= rnd <= 30:
                            # Confirm Garrison Protocol 0x012e signature inside payload (eliminates random RW false hits)
                            end_p = min(len(data), pos + 4 + plen)
                            seg = data[pos + 4 : end_p]
                            if b"\x00\x1a" in seg or b"enemy_" in seg or b"aceffect_band_" in seg:
                                abs_addr = base + off + pos - 4
                                if abs_addr not in seen_12e:
                                    seen_12e.add(abs_addr)
                                    anchors_12e.append((abs_addr, plen, rnd))
                    idx = pos + 4
            off += to_read
    return anchors_12c, anchors_12e


def _locate_sbufs_for_addrs(
    h: wt.HANDLE,
    regions: list[tuple[int, int]],
    target_addrs: list[int],
) -> dict[int, SbufState]:
    """Vectorized RW scan locating every libslirp `struct sbuf` whose ring contains any target address."""
    if not target_addrs:
        return {}
    # Group target addresses into compact [min - 4MB, max] range envelopes for fast vectorized filtering
    sorted_t = sorted(set(target_addrs))
    ranges: list[tuple[int, int]] = []
    for t in sorted_t:
        lo = max(0x10000, t - _MAX_DATALEN)
        hi = t
        if ranges and lo <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
        else:
            ranges.append((lo, hi))

    CHUNK = 16 * 1024 * 1024
    buf = ctypes.create_string_buffer(CHUNK)
    nread = ctypes.c_size_t(0)
    sbufs: dict[int, SbufState] = {}  # keyed by sbuf_addr
    lo_arr = _np.array([r[0] for r in ranges], dtype=_np.uint64) if _np is not None else None
    hi_arr = _np.array([r[1] for r in ranges], dtype=_np.uint64) if _np is not None else None
    global_lo = ranges[0][0]
    global_hi = ranges[-1][1]

    for base, size in regions:
        off = 0
        while off < size:
            to_read = min(CHUNK, size - off)
            if _k32.ReadProcessMemory(h, ctypes.c_void_p(base + off), buf, to_read, ctypes.byref(nread)) and nread.value >= _SBUF_SIZE:
                n = nread.value & ~7
                if _np is not None:
                    arr = _np.frombuffer(buf, dtype=_np.uint64, count=n // 8)
                    sb_ptrs = arr[3:]
                    # Fast single-pass global envelope filter -> O(log M) binary search only on survivors
                    in_env = _np.flatnonzero((sb_ptrs >= global_lo) & (sb_ptrs <= global_hi))
                    if len(in_env) == 0:
                        cand_idxs = ()
                    elif len(ranges) == 1:
                        cand_idxs = in_env
                    else:
                        vals = sb_ptrs[in_env]
                        ridx = _np.searchsorted(hi_arr, vals, side="left")
                        ok_m = (ridx < len(lo_arr)) & (vals >= lo_arr[_np.minimum(ridx, len(lo_arr) - 1)])
                        cand_idxs = in_env[ok_m]
                else:
                    # Fast bytes.find fallback using unique 5-byte upper pointer prefixes (no 100M Python loop!)
                    data = ctypes.string_at(buf, n)
                    prefixes = sorted({struct.pack("<Q", v)[3:8] for lo, hi in ranges for v in (lo, hi)})
                    cand_set: set[int] = set()
                    for pfx in prefixes:
                        idx = 27
                        while True:
                            p = data.find(pfx, idx)
                            if p == -1:
                                break
                            sb_off = p - 3
                            if sb_off >= 24 and (sb_off & 7) == 0:
                                cand_set.add((sb_off - 24) // 8)
                            idx = p + 5
                    cand_idxs = sorted(cand_set)
                for k in cand_idxs:
                    sbuf_off = int(k) * 8
                    sbuf_addr = base + off + sbuf_off
                    if sbuf_addr in sbufs:
                        continue
                    sb = _parse_valid_sbuf(buf, sbuf_addr, offset=sbuf_off)
                    if sb is None:
                        continue
                    sb_end = sb.sb_data + sb.sb_datalen
                    if any(sb.sb_data <= t < sb_end for t in sorted_t):
                        sbufs[sbuf_addr] = sb
            off += to_read
    return sbufs


def _walk_committed_stream(stream: bytes) -> tuple[int, int, int, int, int]:
    """Walk framed packets strictly within the committed slice [anchor .. sb_wptr).

    Returns (packet_count, consumed_bytes, leftover_bytes, last_hb_seq, max_round).
    Because `stream` ends at the exact libslirp write pointer `sb_wptr`, every valid
    anchor produces a chain whose consumed bytes reach `len(stream)` (or leave only
    one incomplete TCP frame at the very tail).
    """
    pos = 0
    cnt = 0
    last_hb = -1
    max_rnd = 0
    n = len(stream)
    while pos + 8 <= n:
        plen, cmd = struct.unpack_from(">II", stream, pos)
        if plen == 0 or plen > 0x80000 or cmd == 0 or cmd > 0x2000:
            break
        if pos + 8 + plen > n:
            break
        cnt += 1
        if cmd == 0x0002 and plen >= 4:
            hb = struct.unpack_from(">I", stream, pos + 8)[0]
            if hb > last_hb:
                last_hb = hb
        elif cmd == 0x012E and plen >= 3:
            rnd = stream[pos + 10]
            if rnd > max_rnd:
                max_rnd = rnd
        pos += 8 + plen
    return cnt, pos, n - pos, last_hb, max_rnd


def scan_live_match_buffers(pid: int) -> list[StreamCandidate]:
    """Locate active Garrison Protocol libslirp `struct sbuf` receive buffers in MuMuNxDevice.exe."""
    h = _k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        raise PermissionError(f"OpenProcess(READ) 失败 (PID={pid}, err={ctypes.get_last_error()})")

    try:
        regions = _list_rw_regions(h, min_size=4096)
        anchors_12c, anchors_12e = _find_protocol_anchors(h, regions)
        target_addrs = [a[0] for a in anchors_12c] + [a[0] for a in anchors_12e]
        sbufs = _locate_sbufs_for_addrs(h, regions, target_addrs)
    finally:
        _k32.CloseHandle(h)

    cands: list[StreamCandidate] = []
    for sb in sbufs.values():
        rbuf = read_bytes(pid, sb.sb_data, sb.sb_datalen)
        if len(rbuf) < sb.sb_datalen:
            continue
        w_off = sb.write_off
        sb_end = sb.sb_data + sb.sb_datalen

        # Helper to extract the exact chronological byte slice [anchor_off .. w_off) modulo sb_datalen
        def _slice_to_wptr(anchor_addr: int) -> bytes:
            a_off = anchor_addr - sb.sb_data
            if a_off < w_off:
                return rbuf[a_off:w_off]
            if a_off > w_off:
                return rbuf[a_off:] + rbuf[:w_off]
            return b""

        # Prefer an intact 0x012c Match Init inside this sbuf whose packet chain aligns to exact sb_wptr
        chosen_cand: StreamCandidate | None = None
        my_12c = [a for a in anchors_12c if sb.sb_data <= a[0] < sb_end]
        for a_addr, plen, mode_id, stage_id in my_12c:
            stream = _slice_to_wptr(a_addr)
            cnt, consumed, leftover, lhb, max_rnd = _walk_committed_stream(stream)
            # An intact live anchor must walk cleanly to sb_wptr (leftover is 0 or a single partial tail frame)
            if cnt >= 1 and (leftover == 0 or (leftover < 8 or (leftover >= 8 and struct.unpack_from(">II", stream, consumed)[0] + 8 > leftover))):
                chosen_cand = StreamCandidate(
                    addr=a_addr,
                    init_len=plen,
                    mode_id=mode_id,
                    stage_id=stage_id,
                    tail_packets=cnt,
                    last_hb_seq=lhb,
                    tail_end=consumed,
                    sbuf_addr=sb.addr,
                    ring_start=sb.sb_data,
                    ring_size=sb.sb_datalen,
                    write_off=w_off,
                    is_midmatch=False,
                    round_num=max_rnd,
                )
                break

        # If 0x012c was already overwritten by ring wrap, pick the latest intact 0x012e aligning cleanly to sb_wptr
        if chosen_cand is None:
            my_12e = [a for a in anchors_12e if sb.sb_data <= a[0] < sb_end]
            # Sort by round descending (newest round sync first, then closest to w_off)
            my_12e.sort(key=lambda x: (x[2], -((w_off - (x[0] - sb.sb_data)) % sb.sb_datalen)), reverse=True)
            for a_addr, plen, rnd in my_12e:
                stream = _slice_to_wptr(a_addr)
                cnt, consumed, leftover, lhb, max_rnd = _walk_committed_stream(stream)
                if cnt >= 1 and (leftover == 0 or (leftover < 8 or (leftover >= 8 and struct.unpack_from(">II", stream, consumed)[0] + 8 > leftover))):
                    chosen_cand = StreamCandidate(
                        addr=a_addr,
                        init_len=plen,
                        mode_id="",
                        stage_id="",
                        tail_packets=cnt,
                        last_hb_seq=lhb,
                        tail_end=consumed,
                        sbuf_addr=sb.addr,
                        ring_start=sb.sb_data,
                        ring_size=sb.sb_datalen,
                        write_off=w_off,
                        is_midmatch=True,
                        round_num=max(rnd, max_rnd),
                    )
                    break

        if chosen_cand is not None:
            cands.append(chosen_cand)

    cands.sort(key=lambda c: (not c.is_midmatch, c.last_hb_seq, c.round_num, c.tail_packets), reverse=True)
    return cands


class MuMuStreamTailer:
    """Locks onto the live libslirp `struct sbuf` TCP receive ring and streams framed packets cleanly."""

    def __init__(self, pid: int | None = None, window_bytes: int = 512 * 1024) -> None:
        self.pid = pid or find_mumu_pid()
        self.window_bytes = window_bytes
        self.base_addr: int | None = None
        self.sbuf_addr: int = 0
        self.ring_start: int | None = None
        self.ring_size: int = 0
        self.ring_off: int = 0  # our consumer offset inside [0, ring_size), initialized to anchor then tracks sb_wptr
        self.cursor: int = 0    # cumulative committed bytes read
        self.is_midmatch: bool = False
        self.last_heartbeat_seq: int = -1
        self.last_activity_ts: float = 0.0
        self._rx_buf: bytearray = bytearray()

    def _read_sbuf(self) -> SbufState | None:
        if not self.sbuf_addr:
            return None
        raw = read_bytes(self.pid, self.sbuf_addr, _SBUF_SIZE)
        sb = _parse_valid_sbuf(raw, self.sbuf_addr)
        if sb is None:
            return None
        if self.ring_start is not None and (sb.sb_data != self.ring_start or sb.sb_datalen != self.ring_size):
            return None
        return sb

    def attach(self, wait_live_sec: float = 0.0) -> StreamCandidate | None:
        """Locate the active Garrison Protocol libslirp `struct sbuf` and initialize stream cursor at anchor."""
        cands = scan_live_match_buffers(self.pid)
        if not cands:
            return None

        if len(cands) > 1 and wait_live_sec > 0:
            time.sleep(wait_live_sec)
            best = cands[0]
            best_growth = -1
            for c in cands[:6]:
                raw = read_bytes(self.pid, c.sbuf_addr, _SBUF_SIZE)
                sb = _parse_valid_sbuf(raw, c.sbuf_addr)
                if sb is None or sb.sb_data != c.ring_start or sb.sb_datalen != c.ring_size:
                    continue
                growth = (sb.write_off - c.write_off) % sb.sb_datalen
                if growth > best_growth:
                    best_growth = growth
                    best = c
            chosen = best
        else:
            chosen = cands[0]

        self.base_addr = chosen.addr
        self.sbuf_addr = chosen.sbuf_addr
        self.ring_start = chosen.ring_start
        self.ring_size = chosen.ring_size
        self.ring_off = (chosen.addr - chosen.ring_start) % chosen.ring_size if chosen.ring_start is not None else 0
        self.cursor = 0
        self.is_midmatch = chosen.is_midmatch
        self.last_heartbeat_seq = -1
        self.last_activity_ts = time.time()
        self._rx_buf = bytearray()
        return chosen

    def poll_packets(self) -> list[tuple[int, int, bytes]]:
        """Read exact newly committed bytes [ring_off .. sb_wptr) and yield complete framed packets."""
        if self.base_addr is None or self.ring_start is None or self.ring_size <= 0:
            return []
        sb = self._read_sbuf()
        if sb is None:
            return []

        w_off = sb.write_off
        if w_off != self.ring_off:
            new_bytes = _read_ring_slice(self.pid, sb.sb_data, sb.sb_datalen, self.ring_off, w_off)
            if new_bytes:
                self._rx_buf.extend(new_bytes)
                self.ring_off = w_off
                self.last_activity_ts = time.time()

        out: list[tuple[int, int, bytes]] = []
        pos = 0
        buf_len = len(self._rx_buf)
        while pos + 8 <= buf_len:
            plen, cmd = struct.unpack_from(">II", self._rx_buf, pos)
            if plen == 0 or plen > 0x80000 or cmd == 0 or cmd > 0x2000:
                # Stream desync (e.g. process was paused long enough for sb_wptr to lap the entire ring)
                self._rx_buf.clear()
                self.base_addr = None
                return out
            if pos + 8 + plen > buf_len:
                # Incomplete TCP frame at the exact tail of sb_wptr -> retain in _rx_buf until next segment arrives
                break
            payload = bytes(self._rx_buf[pos + 8 : pos + 8 + plen])
            out.append((self.cursor, cmd, payload))
            if cmd == 0x0002 and plen >= 4:
                self.last_heartbeat_seq = struct.unpack_from(">I", payload, 0)[0]
            self.cursor += 8 + plen
            pos += 8 + plen
        if pos > 0:
            del self._rx_buf[:pos]
        return out

    def check_alive(self, max_idle_sec: float = 30.0) -> bool:
        """Deterministic liveness check against the live libslirp `struct sbuf` header."""
        if self.base_addr is None or self.ring_start is None:
            return False
        sb = self._read_sbuf()
        if sb is None:
            return False
        # Heartbeats arrive every 3s on an active match socket; >max_idle_sec with zero byte movement means socket closed/idle
        if self.last_activity_ts > 0 and (time.time() - self.last_activity_ts) > max_idle_sec:
            return False
        return True
