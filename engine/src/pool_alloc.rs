//! The process's allocator on Windows x64: per-thread free lists by size class over central lists (the tcmalloc scheme). The
//! Windows heap took a quarter of the running time of eight game threads, a part of it waiting for its locks.
//!
//! * Sizes up to 32 KB with an alignment up to 16 are rounded up to a class; everything else goes to the system heap.
//! * A thread allocates from and frees to its own lists without a lock. A list that grows past two batches gives one batch to
//!   the class's central list, an empty one takes a batch from there or carves new blocks from the thread's chunk. Memory freed
//!   by another thread than the one that allocated it therefore comes back into use.
//! * Chunks are never returned to the system: the process keeps its high-water mark.
//! * Windows ends a process by killing its other threads wherever they stand, also inside a central list's lock. The thread that
//!   is left then waits for no lock: it does without the central lists.
//!
//! The thread's lists are found through a Win32 TLS slot read straight from the thread block, as TlsGetValue does: gs:[0x1480 + 8·index]
//! for the first 64, which a program of its own gets; for later ones, as in a process that has loaded PyTorch, the array at
//! gs:[0x1780], which a thread has from its first TlsSetValue of such a slot on. This toolchain has no native thread-locals, and
//! std's substitute allocates.
#[cfg(all(windows, target_arch = "x86_64"))]
mod win {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::UnsafeCell;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const MAX: usize = 32 << 10;
    /// classes 1 … 64: multiples of 16 up to 1 KB; then eight steps per doubling up to 32 KB
    const CLASSES: usize = 65 + 5 * 8;
    const CHUNK: usize = 1 << 20;

    #[inline(always)]
    fn class_of(size: usize) -> usize {
        if size <= 1024 { return (size + 15) >> 4; }
        // size − 1 in [1024 · 2^e, 1024 · 2^(e+1))
        let s = size - 1;
        let e = (usize::BITS - 1 - s.leading_zeros()) as usize - 10;
        65 + e * 8 + ((s >> (e + 7)) & 7)
    }
    const fn class_size(c: usize) -> usize {
        if c <= 64 { return c * 16; }
        let (e, k) = ((c - 65) / 8, (c - 65) % 8);
        (1024 << e) + (k + 1) * (128 << e)
    }
    /// blocks moved at once between a thread and the central list
    const fn batch(c: usize) -> usize { let n = MAX / class_size(c); if n > 64 { 64 } else if n < 2 { 2 } else { n } }
    const fn tables() -> ([u32; CLASSES], [u32; CLASSES]) {
        let (mut s, mut b) = ([16u32; CLASSES], [64u32; CLASSES]);
        let mut c = 1;
        while c < CLASSES { s[c] = class_size(c) as u32; b[c] = batch(c) as u32; c += 1; }
        (s, b)
    }
    const T: ([u32; CLASSES], [u32; CLASSES]) = tables();
    static SIZE: [u32; CLASSES] = T.0;
    static BATCH: [u32; CLASSES] = T.1;

    /// a free block: the next one of its list. In a central list the first block of a batch also links the next batch, and the
    /// second one holds the batch's length in that place
    #[repr(C)]
    struct Free { next: *mut Free, batch: *mut Free }
    #[derive(Clone, Copy)]
    struct List { head: *mut Free, n: u32 }
    struct Cache { lists: [List; CLASSES], at: *mut u8, end: *mut u8, orphan: *mut Cache }

    struct Central { lock: AtomicBool, head: UnsafeCell<*mut Free> }
    // SAFETY: `head` is only touched between lock and unlock
    unsafe impl Sync for Central {}
    impl Central {
        const NEW: Central = Central { lock: AtomicBool::new(false), head: UnsafeCell::new(std::ptr::null_mut()) };
        #[inline]
        /// None: the process is ending and a killed thread holds the lock
        fn with<R>(&self, f: impl FnOnce(&mut *mut Free) -> R) -> Option<R> {
            let mut spins = 0u32;
            while self.lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
                spins += 1;
                if spins < 64 { std::hint::spin_loop(); continue; }
                if ending() { return None; }
                unsafe { SwitchToThread(); }
            }
            // SAFETY: the lock is held
            let r = f(unsafe { &mut *self.head.get() });
            self.lock.store(false, Ordering::Release);
            Some(r)
        }
    }
    static CENTRAL: [Central; CLASSES] = [Central::NEW; CLASSES];
    /// caches of ended threads, for new threads (a list linked by `orphan`)
    static ORPHANS: Central = Central::NEW;
    /// bytes taken from the system for small blocks
    static TAKEN: AtomicUsize = AtomicUsize::new(0);

    extern "system" {
        fn TlsAlloc() -> u32;
        fn TlsSetValue(i: u32, v: *mut c_void) -> i32;
        fn FlsAlloc(cb: Option<unsafe extern "system" fn(*mut c_void)>) -> u32;
        fn FlsSetValue(i: u32, v: *mut c_void) -> i32;
        fn SwitchToThread() -> i32;
        fn VirtualAlloc(at: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    }
    #[link(name = "ntdll")]
    extern "system" { fn RtlDllShutdownInProgress() -> u8; }
    /// the process is ending: no other thread runs any more
    fn ending() -> bool { unsafe { RtlDllShutdownInProgress() != 0 } }
    const UNSET: usize = 0;
    const BUSY: usize = 1;
    const OFF: usize = 2;
    /// the thread block's pointer to the slots from 64 on
    const MORE: usize = 0x1780;
    /// added to the offset of a slot among those
    const FAR: usize = 1 << 20;
    /// the TLS slot's offset in the thread block, FAR + its offset in the array of the later ones, or one of the states above
    static SLOT: AtomicUsize = AtomicUsize::new(UNSET);
    static FLS: AtomicUsize = AtomicUsize::new(usize::MAX);

    #[inline(always)]
    unsafe fn block_get(off: usize) -> *mut u8 {
        let p: *mut u8;
        std::arch::asm!("mov {p}, gs:[{o}]", p = out(reg) p, o = in(reg) off, options(nostack, preserves_flags, readonly));
        p
    }
    #[inline(always)]
    unsafe fn slot_get(off: usize) -> *mut Cache {
        if off < FAR { return block_get(off) as *mut Cache; }
        let more = block_get(MORE);
        if more.is_null() { std::ptr::null_mut() } else { *(more.add(off - FAR) as *mut *mut Cache) }
    }
    unsafe fn slot_set(off: usize, p: *mut Cache) {
        if off < FAR { std::arch::asm!("mov gs:[{o}], {p}", p = in(reg) p, o = in(reg) off, options(nostack, preserves_flags)); return; }
        // makes the array of a thread that has none, from the system's heap
        TlsSetValue(64 + ((off - FAR) / 8) as u32, p as *mut c_void);
    }

    /// this thread's cache (null: not available, use the system heap)
    #[inline(always)]
    unsafe fn cache() -> *mut Cache {
        let off = SLOT.load(Ordering::Acquire);
        if off > OFF { let c = slot_get(off); if !c.is_null() { return c; } }
        cache_slow(off)
    }
    #[cold]
    #[inline(never)]
    unsafe fn cache_slow(mut off: usize) -> *mut Cache {
        if off == UNSET {
            match SLOT.compare_exchange(UNSET, BUSY, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    let i = TlsAlloc();
                    off = if i < 64 { 0x1480 + 8 * i as usize } else if i < 64 + 1024 { FAR + 8 * (i as usize - 64) } else { OFF };
                    if off != OFF { let f = FlsAlloc(Some(thread_ends)); if f != u32::MAX { FLS.store(f as usize, Ordering::Release); } }
                    SLOT.store(off, Ordering::Release);
                }
                Err(o) => off = o,
            }
        }
        while off == BUSY { SwitchToThread(); off = SLOT.load(Ordering::Acquire); }
        if off == OFF { return std::ptr::null_mut(); }
        let mut c = ORPHANS.with(|h| { let c = *h as *mut Cache; if !c.is_null() { *h = (*c).orphan as *mut Free; } c }).unwrap_or(std::ptr::null_mut());
        if c.is_null() {
            c = System.alloc(Layout::new::<Cache>()) as *mut Cache;
            if c.is_null() { return c; }
            c.write(Cache { lists: [List { head: std::ptr::null_mut(), n: 0 }; CLASSES], at: std::ptr::null_mut(), end: std::ptr::null_mut(), orphan: std::ptr::null_mut() });
        }
        slot_set(off, c);
        let f = FLS.load(Ordering::Acquire);
        if f != usize::MAX { FlsSetValue(f as u32, c as *mut c_void); }
        c
    }
    /// a thread ends: its free blocks go to the central lists, its cache (with the rest of the chunk) to the next new thread
    unsafe extern "system" fn thread_ends(p: *mut c_void) {
        let c = p as *mut Cache;
        if c.is_null() || ending() { return; }
        let off = SLOT.load(Ordering::Acquire);
        if off > OFF && slot_get(off) == c { slot_set(off, std::ptr::null_mut()); }
        for (k, l) in (*c).lists.iter_mut().enumerate() {
            if !l.head.is_null() { give(k, l.head, l.n); }
            *l = List { head: std::ptr::null_mut(), n: 0 };
        }
        ORPHANS.with(|h| { (*c).orphan = *h as *mut Cache; *h = c as *mut Free; });
    }
    unsafe fn give(k: usize, first: *mut Free, n: u32) {
        let second = (*first).next;
        if !second.is_null() { (*second).batch = n as usize as *mut Free; }
        CENTRAL[k].with(|h| { (*first).batch = *h; *h = first; });
    }

    /// an empty list: a batch from the central list, or new blocks
    #[cold]
    #[inline(never)]
    unsafe fn refill(c: *mut Cache, k: usize) -> *mut u8 {
        let got = CENTRAL[k].with(|h| { let b = *h; if !b.is_null() { *h = (*b).batch; } b }).unwrap_or(std::ptr::null_mut());
        let l = &mut (*c).lists[k];
        if !got.is_null() {
            // (a batch from an ended thread can have any length)
            let second = (*got).next;
            *l = List { head: second, n: if second.is_null() { 0 } else { (*second).batch as usize as u32 - 1 } };
            return got as *mut u8;
        }
        let (size, want) = (SIZE[k] as usize, BATCH[k] as usize);
        if ((*c).end as usize) - ((*c).at as usize) < size {
            // MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE (what is left of the old chunk is less than one block of this class)
            let p = VirtualAlloc(std::ptr::null_mut(), CHUNK, 0x3000, 4) as *mut u8;
            if p.is_null() { return p; }
            TAKEN.fetch_add(CHUNK, Ordering::Relaxed);
            (*c).at = p;
            (*c).end = p.add(CHUNK);
        }
        let n = want.min(((*c).end as usize - (*c).at as usize) / size);
        let first = (*c).at;
        (*c).at = first.add(n * size);
        let mut head: *mut Free = std::ptr::null_mut();
        for i in (1..n).rev() { let p = first.add(i * size) as *mut Free; (*p).next = head; head = p; }
        *l = List { head, n: n as u32 - 1 };
        first
    }
    /// a full list: its first batch goes to the central list
    #[cold]
    #[inline(never)]
    unsafe fn spill(c: *mut Cache, k: usize) {
        let l = &mut (*c).lists[k];
        let first = l.head;
        let mut last = first;
        for _ in 1..BATCH[k] { last = (*last).next; }
        l.head = (*last).next;
        l.n -= BATCH[k];
        (*last).next = std::ptr::null_mut();
        give(k, first, BATCH[k]);
    }

    pub struct Pool;
    #[inline(always)]
    fn small(size: usize, align: usize) -> bool { size <= MAX && align <= 16 }
    // SAFETY: a block is at least as large as its class, blocks of a class never overlap (carved once from a chunk, then only
    // moved between lists), and the list links live in free blocks only. The class of a block follows from the layout, which the
    // caller passes unchanged.
    unsafe impl GlobalAlloc for Pool {
        #[inline]
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            if !small(l.size(), l.align()) { return System.alloc(l); }
            let c = cache();
            if c.is_null() { return System.alloc(Layout::from_size_align_unchecked(l.size(), 16)); }
            let k = class_of(l.size().max(1));
            let list = &mut *(*c).lists.as_mut_ptr().add(k);
            let p = list.head;
            if p.is_null() { return refill(c, k); }
            list.head = (*p).next;
            list.n -= 1;
            p as *mut u8
        }
        #[inline]
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            if !small(l.size(), l.align()) { return System.dealloc(p, l); }
            let c = cache();
            if c.is_null() { return System.dealloc(p, Layout::from_size_align_unchecked(l.size(), 16)); }
            let k = class_of(l.size().max(1));
            let list = &mut *(*c).lists.as_mut_ptr().add(k);
            let p = p as *mut Free;
            (*p).next = list.head;
            list.head = p;
            list.n += 1;
            if list.n >= 2 * *BATCH.get_unchecked(k) { spill(c, k); }
        }
        #[inline]
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            if !small(l.size(), l.align()) { return System.alloc_zeroed(l); }
            let p = self.alloc(l);
            if !p.is_null() { std::ptr::write_bytes(p, 0, l.size()); }
            p
        }
        #[inline]
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            let (a, b) = (small(l.size(), l.align()), small(size, l.align()));
            if !a && !b { return System.realloc(p, l, size); }
            if a && b && class_of(l.size().max(1)) == class_of(size.max(1)) { return p; }
            let q = self.alloc(Layout::from_size_align_unchecked(size, l.align()));
            if !q.is_null() { std::ptr::copy_nonoverlapping(p, q, l.size().min(size)); self.dealloc(p, l); }
            q
        }
    }
    /// whether the lists are in use: the thread block had room for the slot
    pub fn in_use() -> bool { SLOT.load(Ordering::Acquire) > OFF }
    /// bytes taken from the system for blocks up to 32 KB
    pub fn taken() -> usize { TAKEN.load(Ordering::Relaxed) }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn classes_cover_their_sizes() {
            let mut last = 0;
            for s in 1..=MAX {
                let c = class_of(s);
                assert!(c < CLASSES && class_size(c) >= s && class_size(c) % 16 == 0, "{}", s);
                assert!(s == 1 || c == last || (c == last + 1 && class_size(last) == s - 1), "{}", s);
                last = c;
            }
            assert_eq!((last, class_size(last)), (CLASSES - 1, MAX));
        }
        /// threads allocate, grow, shrink, hand over and free blocks with a pattern in them
        #[test]
        fn blocks_keep_their_contents_across_threads() {
            let before = taken();
            let (tx, rx) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
            let hs: Vec<_> = (0..6u64).map(|t| { let tx = tx.clone(); std::thread::spawn(move || {
                let mut s = t * 7919 + 1;
                let mut rnd = move |n: u64| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) % n };
                let mut live: Vec<Vec<u8>> = vec![];
                let ok = |v: &Vec<u8>| v.iter().enumerate().all(|(i, b)| *b == (v.len() as u8 ^ i as u8) || v.is_empty());
                let make = |n: usize| -> Vec<u8> { (0..n).map(|i| n as u8 ^ i as u8).collect() };
                for step in 0..60_000u64 {
                    match rnd(10) {
                        0..=5 => { let n = if rnd(50) == 0 { rnd(80_000) } else { rnd(700) }; live.push(make(n as usize)); }
                        6 if !live.is_empty() => { let i = rnd(live.len() as u64) as usize; assert!(ok(&live[i])); let n = live[i].len(); let m = n / 2; live[i].truncate(m); live[i].shrink_to_fit(); for (q, b) in live[i].iter().enumerate() { assert_eq!(*b, n as u8 ^ q as u8); } let v = make(m); live[i] = v; }
                        _ if !live.is_empty() => { let i = rnd(live.len() as u64) as usize; let v = live.swap_remove(i); assert!(ok(&v)); }
                        _ => {}
                    }
                    if step % 997 == 0 { tx.send(std::mem::take(&mut live)).unwrap(); }
                }
            }) }).collect();
            drop(tx);
            for v in rx { for x in v { assert!(x.iter().enumerate().all(|(i, b)| *b == (x.len() as u8 ^ i as u8))); } }
            for h in hs { h.join().unwrap(); }
            assert!(taken() - before < 400 << 20);
        }
        #[test]
        fn a_consumer_thread_does_not_make_the_process_grow() {
            // blocks allocated here and freed there, many times the lists' size
            let (tx, rx) = std::sync::mpsc::sync_channel::<Box<[u64; 32]>>(256);
            let h = std::thread::spawn(move || { let mut s = 0u64; for b in rx { s = s.wrapping_add(b[7]); } s });
            for i in 0..20_000u64 { tx.send(Box::new([i; 32])).unwrap(); }
            let mid = taken();
            for i in 0..400_000u64 { tx.send(Box::new([i; 32])).unwrap(); }
            drop(tx);
            h.join().unwrap();
            assert!(taken() - mid < 64 << 20, "{}", taken() - mid);
        }
    }
}
#[cfg(all(windows, target_arch = "x86_64"))]
pub use win::{in_use, taken, Pool};
#[cfg(all(windows, target_arch = "x86_64"))]
#[global_allocator]
static POOL: Pool = Pool;
