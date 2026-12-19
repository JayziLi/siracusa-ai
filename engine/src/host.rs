//! How Windows treats this process, and how the process ends.
use std::io::Write;
use std::sync::Mutex;

static LOG: Mutex<Option<std::fs::File>> = Mutex::new(None);
/// where `note` writes from now on; None: to stderr
pub fn log_to(f: Option<std::fs::File>) { *LOG.lock().unwrap_or_else(|e| e.into_inner()) = f; }
/// a line for whoever looks into the log
pub fn note(s: &str) { match &mut *LOG.lock().unwrap_or_else(|e| e.into_inner()) { Some(f) => { let _ = writeln!(f, "{}", s); } None => eprintln!("{}", s) } }
/// This thread lets the others of its process go first: a game thread inside a trainer. `OPS15_WORK_PRIORITY`, -2 by default, is
/// what a process of the class below the normal one is against a normal one
pub fn behind() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" { fn GetCurrentThread() -> isize; fn SetThreadPriority(thread: isize, priority: i32) -> i32; }
        let p = std::env::var("OPS15_WORK_PRIORITY").ok().and_then(|v| v.parse().ok()).unwrap_or(-2);
        unsafe { SetThreadPriority(GetCurrentThread(), p); }
    }
}

/// End this process at once. The ordinary way kills the other threads wherever they stand and then runs the clean-up of every
/// library in this one, which can wait forever for a lock that a killed thread held; nothing here needs that clean-up.
/// `OPS15_EXIT=plain` takes the ordinary way (a test of the allocator's own precaution).
pub fn leave(code: i32) -> ! {
    let _ = (std::io::stdout().flush(), std::io::stderr().flush());
    #[cfg(windows)]
    if std::env::var("OPS15_EXIT").map_or(true, |v| v != "plain") {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
        }
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32); }
    }
    std::process::exit(code)
}

/// Windows takes a program without a window for background work. On a hybrid processor it then keeps all of its threads on the
/// efficiency cores (16 of the 32 logical processors of the i9-14900K) while the performance cores stand idle. This asks for the
/// treatment of an ordinary program. `OPS15_ECO=1` leaves the choice to Windows, e.g. while somebody works on the machine.
pub fn full_speed() {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct PowerThrottling { version: u32, control: u32, state: u32 }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessInformation(process: *mut std::ffi::c_void, class: i32, info: *const PowerThrottling, size: u32) -> i32;
        }
        if std::env::var("OPS15_ECO").map(|v| v == "1").unwrap_or(false) { return; }
        // ProcessPowerThrottling = 4; version 1; control: PROCESS_POWER_THROTTLING_EXECUTION_SPEED; state 0 = do not throttle.
        // A refusal costs speed only, the games stay the same
        let t = PowerThrottling { version: 1, control: 1, state: 0 };
        unsafe { SetProcessInformation(GetCurrentProcess(), 4, &t, std::mem::size_of::<PowerThrottling>() as u32); }
    }
}
