//! The CUDA driver (nvcuda.dll) and its run-time compiler (NVRTC), found with LoadLibrary: nothing is linked, so a machine
//! without them gets an error text. Only what gpu/mod.rs needs.
use std::ffi::{c_char, c_int, c_void, CStr, CString};

pub type Ptr = *mut c_void;
/// a device address
pub type Dev = u64;
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: isize, flags: u32) -> isize;
    fn GetProcAddress(module: isize, name: *const c_char) -> *const c_void;
    fn GetLastError() -> u32;
    fn SetDllDirectoryW(path: *const u16) -> i32;
}
fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain([0]).collect() }
fn lib(path: &str) -> Result<isize, String> {
    let m = unsafe { LoadLibraryExW(wide(path).as_ptr(), 0, 0) };
    if m == 0 { Err(format!("{}: cannot be loaded (error {})", path, unsafe { GetLastError() })) } else { Ok(m) }
}
macro_rules! api { ($name:ident { $($f:ident = $sym:literal ($($a:ty),*);)* }) => {
    #[derive(Clone, Copy)]
    pub struct $name { $(pub $f: unsafe extern "system" fn($($a),*) -> c_int,)* }
    impl $name { fn load(path: &str) -> Result<$name, String> {
        let m = lib(path)?;
        Ok($name { $($f: {
            let p = unsafe { GetProcAddress(m, concat!($sym, "\0").as_ptr() as *const c_char) };
            if p.is_null() { return Err(format!("{}: no {}", path, $sym)); }
            unsafe { std::mem::transmute::<*const c_void, unsafe extern "system" fn($($a),*) -> c_int>(p) }
        },)* })
    } }
} }
api!(Cu {
    init = "cuInit" (u32);
    version = "cuDriverGetVersion" (*mut c_int);
    device = "cuDeviceGet" (*mut c_int, c_int);
    name = "cuDeviceGetName" (*mut c_char, c_int, c_int);
    attribute = "cuDeviceGetAttribute" (*mut c_int, c_int, c_int);
    context = "cuCtxCreate_v2" (*mut Ptr, u32, c_int);
    primary = "cuDevicePrimaryCtxRetain" (*mut Ptr, c_int);
    current = "cuCtxSetCurrent" (Ptr);
    load = "cuModuleLoadDataEx" (*mut Ptr, *const c_void, u32, *mut c_int, *mut Ptr);
    function = "cuModuleGetFunction" (*mut Ptr, Ptr, *const c_char);
    fattribute = "cuFuncGetAttribute" (*mut c_int, c_int, Ptr);
    alloc = "cuMemAlloc_v2" (*mut Dev, usize);
    free = "cuMemFree_v2" (Dev);
    host = "cuMemHostAlloc" (*mut Ptr, usize, u32);
    host_dev = "cuMemHostGetDevicePointer_v2" (*mut Dev, Ptr, u32);
    to_dev = "cuMemcpyHtoD_v2" (Dev, *const c_void, usize);
    to_dev_async = "cuMemcpyHtoDAsync_v2" (Dev, *const c_void, usize, Ptr);
    to_host = "cuMemcpyDtoH_v2" (*mut c_void, Dev, usize);
    mem = "cuMemGetInfo_v2" (*mut usize, *mut usize);
    stream = "cuStreamCreateWithPriority" (*mut Ptr, u32, c_int);
    query = "cuStreamQuery" (Ptr);
    wait = "cuStreamSynchronize" (Ptr);
    launch = "cuLaunchKernel" (Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr);
    error = "cuGetErrorName" (c_int, *mut *const c_char);
});
api!(Rtc {
    create = "nvrtcCreateProgram" (*mut Ptr, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char);
    compile = "nvrtcCompileProgram" (Ptr, c_int, *const *const c_char);
    size = "nvrtcGetCUBINSize" (Ptr, *mut usize);
    cubin = "nvrtcGetCUBIN" (Ptr, *mut c_char);
    log_size = "nvrtcGetProgramLogSize" (Ptr, *mut usize);
    log = "nvrtcGetProgramLog" (Ptr, *mut c_char);
});

/// CUDA_ERROR_NOT_READY: the stream still works
const NOT_READY: c_int = 600;

/// a context of the first device
pub struct Gpu { pub cu: Cu, ctx: Ptr, pub name: String, pub arch: (i32, i32), pub cores: i32 }
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}
impl Gpu {
    pub fn open() -> Result<Gpu, String> {
        let cu = Cu::load("nvcuda.dll")?;
        let mut g = Gpu { cu, ctx: std::ptr::null_mut(), name: String::new(), arch: (0, 0), cores: 0 };
        unsafe {
            g.ok((cu.init)(0), "cuInit")?;
            let mut dev = 0;
            g.ok((cu.device)(&mut dev, 0), "cuDeviceGet")?;
            let mut b = [0 as c_char; 256];
            g.ok((cu.name)(b.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            g.name = CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned();
            let at = |k: c_int| -> Result<i32, String> { let mut v = 0; g.ok((cu.attribute)(&mut v, k, dev), "cuDeviceGetAttribute")?; Ok(v) };
            // COMPUTE_CAPABILITY_MAJOR / MINOR, MULTIPROCESSOR_COUNT
            let (arch, cores) = ((at(75)?, at(76)?), at(16)?);
            (g.arch, g.cores) = (arch, cores);
            let mut ctx = std::ptr::null_mut();
            // OPS15_GPU_SHARED=1, for the engine inside a trainer's process (inside.rs): the context that PyTorch works in. Kernels of
            // one context run side by side; two contexts get the card by turns, however little one of them does there
            if std::env::var("OPS15_GPU_SHARED").is_ok_and(|v| v == "1") { g.ok((cu.primary)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?; } else { g.ok((cu.context)(&mut ctx, 0, dev), "cuCtxCreate")?; }
            g.ctx = ctx;
        }
        Ok(g)
    }
    pub fn ok(&self, r: c_int, what: &str) -> Result<(), String> {
        if r == 0 { return Ok(()); }
        let mut p: *const c_char = std::ptr::null();
        let name = unsafe { (self.cu.error)(r, &mut p); if p.is_null() { "?".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() } };
        Err(format!("{}: {} ({})", what, name, r))
    }
    /// this thread works with the context from now on
    pub fn enter(&self) -> Result<(), String> { self.ok(unsafe { (self.cu.current)(self.ctx) }, "cuCtxSetCurrent") }
    /// (free, all) bytes of the device
    pub fn memory(&self) -> (usize, usize) { let (mut a, mut b) = (0, 0); unsafe { (self.cu.mem)(&mut a, &mut b) }; (a, b) }
    pub fn alloc(&self, bytes: usize) -> Result<Dev, String> { let mut p = 0; self.ok(unsafe { (self.cu.alloc)(&mut p, bytes) }, &format!("cuMemAlloc of {} MB", bytes >> 20))?; Ok(p) }
    /// on a stream: the plain copy would stand behind everything that a trainer in this process has queued
    pub fn upload(&self, p: Dev, b: &[u8], s: Ptr) -> Result<(), String> { self.ok(unsafe { (self.cu.to_dev_async)(p, b.as_ptr() as *const c_void, b.len(), s) }, "cuMemcpyHtoDAsync")?; self.ok(unsafe { (self.cu.wait)(s) }, "cuStreamSynchronize") }
    /// page-locked host memory that the device reads and writes: (this side's address, the device's). Write-combined memory is
    /// for what only the device reads
    pub fn pinned(&self, bytes: usize, write_only: bool) -> Result<(*mut u8, Dev), String> {
        let (mut h, mut d) = (std::ptr::null_mut(), 0);
        self.ok(unsafe { (self.cu.host)(&mut h, bytes, 2 | if write_only { 4 } else { 0 }) }, "cuMemHostAlloc")?;
        self.ok(unsafe { (self.cu.host_dev)(&mut d, h, 0) }, "cuMemHostGetDevicePointer")?;
        Ok((h as *mut u8, d))
    }
    /// a stream that waits for no other; `priority`: 0 as any, below 0 before the others
    pub fn stream(&self, priority: i32) -> Result<Ptr, String> { let mut s = std::ptr::null_mut(); self.ok(unsafe { (self.cu.stream)(&mut s, 1, priority) }, "cuStreamCreate")?; Ok(s) }
    /// has the stream finished everything? Asking also sends what the driver still holds back
    pub fn done(&self, s: Ptr) -> Result<bool, String> { match unsafe { (self.cu.query)(s) } { NOT_READY => Ok(false), r => self.ok(r, "cuStreamQuery").map(|_| true) } }
    pub fn module(&self, cubin: &[u8]) -> Result<Ptr, String> { let mut m = std::ptr::null_mut(); self.ok(unsafe { (self.cu.load)(&mut m, cubin.as_ptr() as *const c_void, 0, std::ptr::null_mut(), std::ptr::null_mut()) }, "cuModuleLoadData")?; Ok(m) }
    pub fn function(&self, m: Ptr, name: &str) -> Result<Ptr, String> { let (n, mut f) = (CString::new(name).unwrap(), std::ptr::null_mut()); self.ok(unsafe { (self.cu.function)(&mut f, m, n.as_ptr()) }, name)?; Ok(f) }
    /// the largest block the function can have, its shared bytes and registers
    pub fn limits(&self, f: Ptr) -> [i32; 3] { [0, 1, 4].map(|k| { let mut v = 0; unsafe { (self.cu.fattribute)(&mut v, k, f) }; v }) }
    /// `blocks` blocks of `threads` threads; the kernel's only argument is a structure, copied now
    pub fn launch<A>(&self, f: Ptr, blocks: u32, threads: u32, s: Ptr, arg: &A) -> Result<(), String> {
        let mut a = [arg as *const A as Ptr];
        self.ok(unsafe { (self.cu.launch)(f, blocks, 1, 1, threads, 1, 1, 0, s, a.as_mut_ptr(), std::ptr::null_mut()) }, "cuLaunchKernel")
    }
}

/// CUDA C++ source → the machine code of `arch`, by the NVRTC library at `path` (its builtins library lies beside it)
pub fn compile(path: &str, src: &str, arch: (i32, i32), options: &[String]) -> Result<Vec<u8>, String> {
    let dir = std::path::Path::new(path).parent().map(|p| p.to_string_lossy().replace('/', "\\")).unwrap_or_default();
    unsafe { SetDllDirectoryW(wide(&dir).as_ptr()); }
    let r = Rtc::load(&path.replace('/', "\\"));
    let out = r.and_then(|r| unsafe {
        let (s, name) = (CString::new(src).map_err(|e| e.to_string())?, CString::new("kernel.cu").unwrap());
        let mut p = std::ptr::null_mut();
        let e = (r.create)(&mut p, s.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null());
        if e != 0 { return Err(format!("nvrtcCreateProgram: {}", e)); }
        let o: Vec<CString> = std::iter::once(format!("--gpu-architecture=sm_{}{}", arch.0, arch.1)).chain(options.iter().cloned()).map(|x| CString::new(x).unwrap()).collect();
        let o: Vec<*const c_char> = o.iter().map(|x| x.as_ptr()).collect();
        let e = (r.compile)(p, o.len() as c_int, o.as_ptr());
        let mut n = 0;
        (r.log_size)(p, &mut n);
        let mut log = vec![0u8; n + 1];
        (r.log)(p, log.as_mut_ptr() as *mut c_char);
        let log = String::from_utf8_lossy(&log).trim_matches('\0').trim().to_string();
        if e != 0 { return Err(format!("nvrtcCompileProgram: {}\n{}", e, log)); }
        if !log.is_empty() { eprintln!("{}", log); }
        let mut n = 0;
        (r.size)(p, &mut n);
        let mut b = vec![0u8; n];
        (r.cubin)(p, b.as_mut_ptr() as *mut c_char);
        Ok(b)
    });
    unsafe { SetDllDirectoryW(std::ptr::null()); }
    out
}
