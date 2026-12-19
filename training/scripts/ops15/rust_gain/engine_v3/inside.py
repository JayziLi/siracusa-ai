"""The engine inside this process: the library ops15_env.dll in place of the program ops15_env.exe (docs/ops15/RUST_ENV.md).

    import inside                                  before the first use of the card: it prepares the card's queues
    inside.limit(2)                                at most two of the trainer's recorded steps wait on the card
    inside.start(arena, 'ops15_env.dll')           in place of RustArena.start(arena); everything after that is as before

A trainer and an engine in two processes get the card by turns, each half of the time while both want it, however little the
engine does there. Inside the trainer's process the engine's networks run in PyTorch's own context, beside the trainer's kernels.
That alone gains nothing: a trainer that hands over a whole round's steps at once fills the card's queue, and every call of the
engine waits for room in it. With `limit` both run together, and a round takes a fifth less (D42).
The games are the same, bit for bit. One engine at a time; a later one may follow when the first has ended."""
import atexit, collections, ctypes, msvcrt, os, subprocess, sys, threading, time, types, _winapi
from pathlib import Path
STREAMS = '32'
# a kernel waits for the others in its hardware queue; CUDA reads this once, at its start
LATE = 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized() and os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != STREAMS
os.environ.setdefault('CUDA_DEVICE_MAX_CONNECTIONS', STREAMS)
OURS = ('SH_', 'ECON_', 'OPS15_', 'OPS12_', 'SP_')


class Local:
    """What RustArena wants of subprocess.Popen: (program, 'serve', threads) is started as a library, with a pipe each way."""
    def __init__(self, args, env=None, stderr=None, bufsize=1 << 20, **_):
        dll, what, threads = args
        assert what == 'serve'
        gpu = env.get('OPS15_GPU') == '1'
        if gpu and (LATE or os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] != STREAMS):
            raise RuntimeError('import inside before the first use of the card (CUDA_DEVICE_MAX_CONNECTIONS=32)')
        # the engine reads its settings from the environment, some of them only when it first needs them: they stay
        want = {k: v for k, v in env.items() if k.startswith(OURS)}
        for k in [k for k in os.environ if k.startswith(OURS) and k not in want]:
            del os.environ[k]
        os.environ.update(want)
        if gpu:
            os.environ.setdefault('OPS15_GPU_SHARED', '1')
        self.lib = lib = ctypes.CDLL(str(dll))
        lib.ops15_start.argtypes, lib.ops15_start.restype, lib.ops15_state.restype = (ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_uint32, ctypes.c_wchar_p), ctypes.c_int32, ctypes.c_int32
        (inp, w), (r, out) = _winapi.CreatePipe(None, 0), _winapi.CreatePipe(None, bufsize)
        self.stdin, self.stdout = (os.fdopen(msvcrt.open_osfhandle(h, f), m, bufsize) for h, f, m in ((w, os.O_WRONLY, 'wb'), (r, os.O_RDONLY, 'rb')))
        self.pid, self.returncode, self.args = os.getpid(), None, args
        e = lib.ops15_start(inp, out, int(threads), getattr(stderr, 'name', None) or os.devnull)       # the library owns inp and out from here
        if e:
            raise RuntimeError(('the engine inside this process did not start', {1: 'one is running already', 2: 'no log'}.get(e, e)))
        # a process that ends in the middle of games: Windows would stop the game threads wherever they are, also inside the card's driver
        atexit.register(self.finish, 15)

    def poll(self):
        if self.returncode is None and (s := self.lib.ops15_state()) > 0:
            self.returncode = s-1
        return self.returncode

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic()+timeout
        while self.poll() is None:
            if end is not None and time.monotonic() > end:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(.01)
        return self.returncode

    def kill(self):
        """A library cannot be killed. It gets no more work, and whoever waits goes on."""
        if self.returncode is None:
            self.returncode = -9

    def finish(self, sec=5):
        """No more requests; the games under way are played to their end (a second or two) and then the engine's threads are gone."""
        def shut(f):
            try:
                f.close()
            except (OSError, ValueError):
                pass
        shut(self.stdin)
        for _ in range(2):
            try:
                self.wait(sec)
                break
            except subprocess.TimeoutExpired:       # nobody takes its answers: without a pipe it gives up
                t = threading.Thread(target=shut, args=(self.stdout,), daemon=True)
                t.start()
                t.join(sec)
        else:
            self.kill()
        if self.returncode != -9:
            shut(self.stdout)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.finish()
        atexit.unregister(self.finish)


STAND = types.SimpleNamespace(Popen=Local, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired)


def start(arena, dll):
    """RustArena.start with the library `dll`."""
    import rust_env
    types.FunctionType(rust_env.RustArena.start.__code__, {**vars(rust_env), 'ENGINE': Path(dll), 'subprocess': STAND}, 'start')(arena)


def limit(steps=2):
    """From now on a replay of a recorded step (torch.cuda.CUDAGraph, which is how update_v2 runs its steps) returns only when at most
    `steps` of them are unfinished on the card. The order of the steps and their results stay as they are. 0: as many as fit, as before."""
    import torch
    graph = torch.cuda.CUDAGraph
    plain = getattr(graph.replay, 'plain', graph.replay)
    if not steps:
        graph.replay = plain
        return
    under = collections.deque()

    def replay(self):
        plain(self)
        e = torch.cuda.Event()
        e.record()
        under.append(e)
        if len(under) > steps:
            under.popleft().synchronize()
    replay.plain = plain
    graph.replay = replay
