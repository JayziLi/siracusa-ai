//! The engine inside the trainer's process: a library (ops15_env.dll) in place of the program. The same server with the same requests
//! and replies over two pipes; what changes is that its networks can run in PyTorch's own context of the card (OPS15_GPU_SHARED=1).
//! Two processes get the card by turns, however little one of them does there; kernels of one context run side by side.
//! The games are the same, bit for bit. The client is inside.py.
use crate::host::note;
use std::fs::File;
use std::io::{BufReader, Write};
use std::sync::atomic::{AtomicI32, Ordering::SeqCst};

static STATE: AtomicI32 = AtomicI32::new(-1);

/// Starts the server on a thread of its own. Requests come from `input`, replies go to `output`: pipe handles, the server's own from
/// now on. Messages go to the file `log` (UTF-16, a zero at the end). 0: started; 1: one is running; 2: the log cannot be written.
/// The settings are the environment variables that the program has.
///
/// # Safety
/// `input` and `output` are open handles that nobody else uses, `log` is readable up to its zero.
#[no_mangle]
pub unsafe extern "C" fn ops15_start(input: isize, output: isize, threads: u32, log: *const u16) -> i32 {
    if STATE.compare_exchange(-1, 0, SeqCst, SeqCst).is_err() && STATE.compare_exchange(1, 0, SeqCst, SeqCst).is_err() && STATE.compare_exchange(2, 0, SeqCst, SeqCst).is_err() { return 1; }
    let n = (0..).take_while(|&i| *log.add(i) != 0).count();
    let path = String::from_utf16_lossy(std::slice::from_raw_parts(log, n));
    let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { STATE.store(2, SeqCst); return 2 };
    crate::host::log_to(Some(f));
    std::panic::set_hook(Box::new(|i| note(&format!("thread '{}' {}", std::thread::current().name().unwrap_or("?"), i))));
    crate::host::full_speed();
    let (inp, out) = { use std::os::windows::io::FromRawHandle; (File::from_raw_handle(input as _), File::from_raw_handle(output as _)) };
    std::thread::Builder::new().name("ops15".into()).spawn(move || {
        let mut last = out.try_clone();
        note(&format!("inside process {}: {} game threads, {}", std::process::id(), threads, if crate::pool_alloc::in_use() { "own memory lists" } else { "the system's heap" }));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::ops15env::serve_on(BufReader::with_capacity(1 << 20, inp), out, threads as usize, true)));
        let why = match r {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(e) => Some(e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into())),
        };
        if let (Some(e), Ok(f)) = (&why, &mut last) { note(e); let _ = f.write_all(format!("{}\n", serde_json::json!({ "op": "error", "why": e, "bytes": 0 })).as_bytes()); }
        STATE.store(if why.is_none() { 1 } else { 2 }, SeqCst);
        crate::host::log_to(None);
        // with the last handle the pipe ends, and the client knows
        drop(last);
    }).map_or(2, |_| 0)
}
/// -1: never started, 0: runs, 1: ended, 2: ended by an error
#[no_mangle]
pub extern "C" fn ops15_state() -> i32 { STATE.load(SeqCst) }
