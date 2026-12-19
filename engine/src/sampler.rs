//! OPS15_SAMPLE=<file>: a sampling profiler for the worker threads (Windows x64, development only). Every millisecond each
//! registered thread is suspended for a moment and its call stack is unwound with the functions' unwind records; the addresses go
//! to the file at the end, after the list of loaded modules. bench/profile.py reads them with the exe's symbol table and the
//! DLLs' export tables. Without the variable nothing here runs.
#[cfg(all(windows, target_arch = "x86_64"))]
mod win {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    type H = *mut c_void;
    extern "system" {
        fn GetCurrentThread() -> H;
        fn GetCurrentProcess() -> H;
        fn DuplicateHandle(sp: H, s: H, tp: H, t: *mut H, access: u32, inherit: i32, options: u32) -> i32;
        fn SuspendThread(h: H) -> u32;
        fn ResumeThread(h: H) -> u32;
        fn GetThreadContext(h: H, c: *mut Context) -> i32;
        fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, history: H) -> H;
        fn GetCurrentThreadStackLimits(low: *mut u64, high: *mut u64);
        fn K32EnumProcessModules(p: H, m: *mut H, size: u32, need: *mut u32) -> i32;
        fn K32GetModuleInformation(p: H, m: H, i: *mut Info, size: u32) -> i32;
        fn K32GetModuleFileNameExW(p: H, m: H, name: *mut u16, size: u32) -> u32;
    }
    #[repr(C)]
    struct Info { base: u64, size: u32, entry: u64 }
    /// winnt.h CONTEXT: ContextFlags at 0x30, Rsp at 0x98, Rip at 0xF8
    #[repr(C, align(16))]
    struct Context([u64; 154]);
    const DEPTH: usize = 64;
    /// a thread and the bounds of its stack
    struct Handle(usize, u64, u64);
    static THREADS: Mutex<Vec<Handle>> = Mutex::new(Vec::new());
    static STOP: AtomicBool = AtomicBool::new(false);
    static RUN: OnceLock<Option<Mutex<Option<std::thread::JoinHandle<Vec<u64>>>>>> = OnceLock::new();

    fn started() -> bool {
        RUN.get_or_init(|| {
            std::env::var_os("OPS15_SAMPLE").filter(|v| !v.is_empty())?;
            Some(Mutex::new(Some(std::thread::spawn(sample))))
        }).is_some()
    }
    /// called once by each worker thread
    pub fn register() {
        if !started() { return; }
        let mut h: H = std::ptr::null_mut();
        let (mut low, mut high) = (0u64, 0u64);
        // SAFETY: duplicates this thread's pseudo handle (DUPLICATE_SAME_ACCESS) for the sampler; reads the stack's bounds
        let ok = unsafe { GetCurrentThreadStackLimits(&mut low, &mut high); DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mut h, 0, 0, 2) };
        if ok != 0 { THREADS.lock().unwrap().push(Handle(h as usize, low, high)); }
    }
    /// called by each worker thread before it ends: a finished thread must not be sampled
    pub fn unregister_all() { THREADS.lock().unwrap().clear(); }

    /// steps from a function to its caller by the function's unwind codes (x64 exception handling data, versions 1 and 2); every
    /// stack read stays inside low … high. RtlVirtualUnwind does the same without the bounds, and crashed on the rare sample that
    /// falls into an unusual place. Samples inside an epilogue (which this does not decode) may lose their callers.
    unsafe fn unwind(ctx: &mut Context, base: u64, f: *const u32, low: u64, high: u64) -> bool {
        const REG: usize = 0x78 / 8;
        const SP: usize = REG + 4;
        let read = |a: u64| if a >= low && a + 8 <= high && a & 7 == 0 { Some(*(a as *const u64)) } else { None };
        let mut off = (ctx.0[0xF8 / 8] - base) as u32 - *f;
        let mut info = *f.add(2);
        for _ in 0..8 {
            if info & 1 != 0 { return false; }
            let u = (base + info as u64) as *const u8;
            let (flags, count, fr) = (*u >> 3, *u.add(2) as usize, *u.add(3));
            let code = |i: usize| *(u.add(4) as *const u16).add(i);
            // the frame's base, from which registers are saved: the frame register once it is set, else the stack pointer
            let (mut i, mut set) = (0, false);
            while i < count { let c = code(i); let op = (c >> 8) & 15; if op == 3 && (c & 255) as u32 <= off { set = true; } i += slots(op, c >> 12); }
            let frame = if set { ctx.0[REG + (fr & 15) as usize].wrapping_sub((fr >> 4) as u64 * 16) } else { ctx.0[SP] };
            i = 0;
            while i < count {
                let c = code(i);
                let (op, arg) = ((c >> 8) & 15, c >> 12);
                if (c & 255) as u32 <= off || op == 6 || op == 7 {
                    match op {
                        0 => { let Some(v) = read(ctx.0[SP]) else { return false }; ctx.0[REG + arg as usize] = v; if arg != 4 { ctx.0[SP] += 8; } }
                        1 if arg == 0 => ctx.0[SP] = ctx.0[SP].wrapping_add(code(i + 1) as u64 * 8),
                        1 => ctx.0[SP] = ctx.0[SP].wrapping_add(code(i + 1) as u64 | (code(i + 2) as u64) << 16),
                        2 => ctx.0[SP] = ctx.0[SP].wrapping_add(arg as u64 * 8 + 8),
                        3 => ctx.0[SP] = frame,
                        4 => { let Some(v) = read(frame.wrapping_add(code(i + 1) as u64 * 8)) else { return false }; ctx.0[REG + arg as usize] = v; }
                        5 => { let Some(v) = read(frame.wrapping_add(code(i + 1) as u64 | (code(i + 2) as u64) << 16)) else { return false }; ctx.0[REG + arg as usize] = v; }
                        6..=9 => {}
                        _ => return false,
                    }
                }
                i += slots(op, arg);
            }
            if flags & 4 == 0 {
                let Some(v) = read(ctx.0[SP]) else { return false };
                ctx.0[0xF8 / 8] = v;
                ctx.0[SP] += 8;
                return true;
            }
            // chained: the rest of the prologue is another record's
            info = *(u.add(4) as *const u16).add((count + 1) & !1).cast::<u32>().add(2);
            off = u32::MAX;
        }
        false
    }
    fn slots(op: u16, arg: u16) -> usize { match op { 1 => if arg == 0 { 2 } else { 3 }, 4 | 8 => 2, 5 | 9 => 3, 7 => 3, _ => 1 } }

    fn sample() -> Vec<u64> {
        let mut out: Vec<u64> = Vec::with_capacity(1 << 25);
        let mut ctx = Box::new(Context([0; 154]));
        while !STOP.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_micros(900));
            let g = THREADS.lock().unwrap();
            for t in g.iter() {
                let h = t.0 as H;
                let mut pc = [0u64; DEPTH];
                let mut n = 0;
                // SAFETY: nothing here allocates between Suspend and Resume; the unwinder reads the suspended thread's stack
                unsafe {
                    if SuspendThread(h) == u32::MAX { continue; }
                    ctx.0[6] = 0x10_000B; // CONTEXT_AMD64 | CONTROL | INTEGER | FLOATING_POINT
                    if GetThreadContext(h, &mut *ctx) != 0 {
                        while n < DEPTH {
                            let (rip, sp) = (ctx.0[0xF8 / 8], ctx.0[0x98 / 8]);
                            if rip == 0 || sp & 7 != 0 || sp < t.1 || sp + 64 > t.2 { break; }
                            let mut base = 0u64;
                            let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
                            // only the innermost frame can be a function without an unwind record (a leaf: the return address is
                            // on top of the stack). The C runtime's hand-written stubs have none either and may have pushed
                            // registers: what is read then is no code address, and the walk ends at the next turn.
                            if f.is_null() && n > 0 { break; }
                            pc[n] = rip;
                            n += 1;
                            if f.is_null() {
                                ctx.0[0xF8 / 8] = *(sp as *const u64);
                                ctx.0[0x98 / 8] = sp + 8;
                            } else if !unwind(&mut ctx, base, f as *const u32, t.1, t.2) { break; }
                        }
                    }
                    ResumeThread(h);
                }
                if n > 0 && out.len() + DEPTH + 1 < out.capacity() { out.push(n as u64); out.extend_from_slice(&pc[..n]); }
            }
        }
        out
    }
    /// "<base> <size> <path>" of every module
    fn modules() -> String {
        let mut m = vec![std::ptr::null_mut(); 512];
        let mut need = 0u32;
        let mut s = String::new();
        // SAFETY: queries on this process with buffers of the stated sizes
        unsafe {
            let p = GetCurrentProcess();
            if K32EnumProcessModules(p, m.as_mut_ptr(), (m.len() * 8) as u32, &mut need) == 0 { return s; }
            for h in m.into_iter().take(need as usize / 8) {
                let mut i = Info { base: 0, size: 0, entry: 0 };
                let mut name = [0u16; 1024];
                if K32GetModuleInformation(p, h, &mut i, std::mem::size_of::<Info>() as u32) == 0 { continue; }
                let k = K32GetModuleFileNameExW(p, h, name.as_mut_ptr(), 1024) as usize;
                s += &format!("{} {} {}\n", i.base, i.size, String::from_utf16_lossy(&name[..k]));
            }
        }
        s
    }
    /// writes the samples; call it after the workers have joined
    pub fn finish() {
        let Some(Some(m)) = RUN.get() else { return };
        STOP.store(true, Ordering::Relaxed);
        if let Some(j) = m.lock().unwrap().take() {
            let v = j.join().unwrap_or_default();
            let mut bytes = modules().into_bytes();
            bytes.push(0);
            bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            let path = std::env::var_os("OPS15_SAMPLE").unwrap();
            if let Err(e) = std::fs::write(&path, bytes) { eprintln!("OPS15_SAMPLE: {}", e); }
        }
    }
}
#[cfg(all(windows, target_arch = "x86_64"))]
pub use win::{finish, register, unregister_all};
#[cfg(not(all(windows, target_arch = "x86_64")))]
mod other { pub fn register() {} pub fn unregister_all() {} pub fn finish() {} }
#[cfg(not(all(windows, target_arch = "x86_64")))]
pub use other::{finish, register, unregister_all};
