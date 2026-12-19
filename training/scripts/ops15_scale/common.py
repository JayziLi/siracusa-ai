"""OPS15 large-scale route (D34): paths, seed ranges, when to stop, when to make room for a game.

Nothing here writes to scripts/ops15, results/ops15/day or the one-off acceptance games. The old main line stays paused: its
stop.txt is left alone and read here as well, so a new pause by the user also stops this route."""
import ctypes, hashlib, json, os, sys, time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS15 = ROOT/'results/ops15'
HOME = OPS15/'scale'
sys.path[:0] = [p for p in (str(ROOT/'scripts/ops15_scale'), str(ROOT/'scripts/ops15/rust_gain'), str(ROOT/'scripts/ops15')) if p not in sys.path]

# first seed, how many. `track` follows progress, `gate` is for a promotion only, `cross` is played by both engines.
SEEDS = dict(track=(191_000_000, 4096), gate=(191_100_000, 8192), cross=(191_200_000, 1024), search=(191_300_000, 700_000), train=(192_000_000, 8_000_000))
D33_STOP = '1e318cf934300e511cca54fe7092a6601629fec036b72b37e254c5f6ae7ed117'
GAMES = ()      # programs that the card belongs to while they are in front
ALWAYS = ()     # or while they run at all


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.part')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding='utf8')
    tmp.replace(p)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seeds(kind, n=None, skip=0):
    """The seeds of a range, in order. The acceptance seeds are in none of them."""
    first, size = SEEDS[kind]
    n = size-skip if n is None else n
    if not 0 <= skip <= skip+n <= size:
        raise ValueError(('outside the range', kind, skip, n, size))
    return range(first+skip, first+skip+n)


def check_seeds():
    hold = set(read(OPS15/'protocol.json')['seeds'])
    spans = sorted(SEEDS.values())
    assert all(a+n <= b for (a, n), (b, _) in zip(spans, spans[1:])), 'ranges overlap'
    assert not any(a <= s < a+n for s in hold for a, n in spans), 'a range holds an acceptance seed'


def halt():
    """Why this route has to stop now, or None."""
    if (HOME/'stop.txt').exists():
        return 'results/ops15/scale/stop.txt'
    s = OPS15/'stop.txt'
    if not s.exists() or digest(s) != D33_STOP:
        return 'results/ops15/stop.txt is no longer the D33 one'
    for f in ('day/verdict.json', 'day/locked.json', 'day/delivery/locked.json'):
        if (OPS15/f).exists():
            return 'results/ops15/'+f
    return None


# ---- the user's games. Only names and window focus are looked at, never the memory of another process.
K = ctypes.WinDLL('kernel32', use_last_error=True)
U = ctypes.WinDLL('user32', use_last_error=True)
K.OpenProcess.restype = wintypes.HANDLE
K.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
K.CloseHandle.argtypes = (wintypes.HANDLE,)
K.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
K.GetCurrentProcess.restype = wintypes.HANDLE
K.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
K.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
K.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
U.GetForegroundWindow.restype = wintypes.HWND
U.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))


class Entry(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD), ('heap', ctypes.c_size_t), ('module', wintypes.DWORD),
                ('threads', wintypes.DWORD), ('parent', wintypes.DWORD), ('pri', ctypes.c_long), ('flags', wintypes.DWORD), ('exe', wintypes.WCHAR*260)]


K.Process32FirstW.argtypes = K.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))


def processes():
    """Executable names that run now, lower case."""
    h = K.CreateToolhelp32Snapshot(2, 0)
    if h in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    e, names = Entry(), set()
    e.size = ctypes.sizeof(Entry)
    ok = K.Process32FirstW(h, ctypes.byref(e))
    while ok:
        names.add(e.exe.lower())
        ok = K.Process32NextW(h, ctypes.byref(e))
    K.CloseHandle(h)
    return names


def front():
    """Full path of the program whose window has the focus, lower case, '' if unknown."""
    pid = wintypes.DWORD()
    w = U.GetForegroundWindow()
    if not w:
        return ''
    U.GetWindowThreadProcessId(w, ctypes.byref(pid))
    h = K.OpenProcess(0x1000, False, pid.value)
    if not h:
        return ''
    buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
    ok = K.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n))
    K.CloseHandle(h)
    return buf.value.lower() if ok else ''


def playing():
    """Why the graphics card has to be left to the user now, or None."""
    if (ROOT/'results/v2/PAUSE_GPU').exists():
        return 'PAUSE_GPU'
    names = processes()
    for g in ALWAYS:
        if g in names:
            return g
    f = front()
    if f.rsplit('\\', 1)[-1] in GAMES or '\\steamapps\\common\\' in f or f.endswith('-win64-shipping.exe'):
        return f.rsplit('\\', 1)[-1]
    return None


class Status(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('load', wintypes.DWORD)]+[(n, ctypes.c_uint64) for n in ('phys', 'freePhys', 'limit', 'free', 'virtual', 'freeVirtual', 'extended')]


def room():
    """Bytes that Windows can still promise to all programs together (its commit limit less what it has promised). The card's
    memory counts as well. When it runs out, any program may fail, the user's own ones too."""
    s = Status()
    s.size = ctypes.sizeof(s)
    return s.free if K.GlobalMemoryStatusEx(ctypes.byref(s)) else float('inf')


def polite():
    """Below the user's own programs; the engine started from here inherits it."""
    K.SetPriorityClass(K.GetCurrentProcess(), 0x4000)


def brisk():
    """Back to the usual priority: for a trainer that has started its engine below it and must not wait behind its 192 threads."""
    K.SetPriorityClass(K.GetCurrentProcess(), 0x20)


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S')


if __name__ == '__main__':
    check_seeds()
    print('halt:', halt(), '| playing:', playing(), '| front:', front())
