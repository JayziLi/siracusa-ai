//! float32 kernels of the in-process economy net (econ/attn.rs): packed matrix products, attention, softmax, GELU, layer norm.
//!
//! Every output row is the same chain of operations wherever the row stands in its batch: accumulators from zero, fused
//! multiply-adds over the inner dimension in ascending order, the bias last. Equal input rows therefore give equal bits, and an
//! exact tie between identical candidates (two copies of a card in the shop) stays a tie. The portable lanes do the same
//! operations as the AVX2 ones, so a CPU without AVX2 gives the same numbers, only slower.

/// 16 floats on a cache line: one weight row of a panel
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct P16(pub [f32; 16]);
impl P16 { pub const ZERO: P16 = P16([0.0; 16]); }

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod lane {
    use std::arch::x86_64::*;
    /// eight float lanes
    #[derive(Clone, Copy)]
    pub struct F8(__m256);
    #[allow(clippy::missing_safety_doc)]
    impl F8 {
        #[inline(always)] pub fn set(x: f32) -> F8 { unsafe { F8(_mm256_set1_ps(x)) } }
        #[inline(always)] pub unsafe fn load(p: *const f32) -> F8 { F8(_mm256_loadu_ps(p)) }
        #[inline(always)] pub unsafe fn splat(p: *const f32) -> F8 { F8(_mm256_broadcast_ss(&*p)) }
        #[inline(always)] pub unsafe fn store(self, p: *mut f32) { _mm256_storeu_ps(p, self.0) }
        #[inline(always)] pub fn add(self, o: F8) -> F8 { unsafe { F8(_mm256_add_ps(self.0, o.0)) } }
        #[inline(always)] pub fn sub(self, o: F8) -> F8 { unsafe { F8(_mm256_sub_ps(self.0, o.0)) } }
        #[inline(always)] pub fn mul(self, o: F8) -> F8 { unsafe { F8(_mm256_mul_ps(self.0, o.0)) } }
        #[inline(always)] pub fn div(self, o: F8) -> F8 { unsafe { F8(_mm256_div_ps(self.0, o.0)) } }
        /// self · b + c, rounded once
        #[inline(always)] pub fn fma(self, b: F8, c: F8) -> F8 { unsafe { F8(_mm256_fmadd_ps(self.0, b.0, c.0)) } }
        /// c − self · b, rounded once
        #[inline(always)] pub fn fnma(self, b: F8, c: F8) -> F8 { unsafe { F8(_mm256_fnmadd_ps(self.0, b.0, c.0)) } }
        /// the larger lane by lane (no NaN expected)
        #[inline(always)] pub fn max(self, o: F8) -> F8 { unsafe { F8(_mm256_max_ps(self.0, o.0)) } }
        #[inline(always)] pub fn abs(self) -> F8 { unsafe { F8(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0)) } }
        /// self with its sign flipped where s is negative
        #[inline(always)] pub fn xor_sign(self, s: F8) -> F8 { unsafe { F8(_mm256_xor_ps(self.0, _mm256_and_ps(s.0, _mm256_set1_ps(-0.0)))) } }
        /// to the nearest integer, ties to even
        #[inline(always)] pub fn round(self) -> F8 { unsafe { F8(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) } }
        /// 2^n of integral lanes −126 … 127
        #[inline(always)] pub fn pow2(self) -> F8 { unsafe { F8(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(self.0), _mm256_set1_epi32(127))))) } }
        #[inline(always)] pub fn to_array(self) -> [f32; 8] { let mut a = [0f32; 8]; unsafe { _mm256_storeu_ps(a.as_mut_ptr(), self.0) }; a }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
mod lane {
    /// eight float lanes, one at a time
    #[derive(Clone, Copy)]
    pub struct F8([f32; 8]);
    #[inline(always)] fn z(a: [f32; 8], b: [f32; 8], f: impl Fn(f32, f32) -> f32) -> F8 { let mut r = [0f32; 8]; for i in 0..8 { r[i] = f(a[i], b[i]); } F8(r) }
    #[allow(clippy::missing_safety_doc)]
    impl F8 {
        #[inline(always)] pub fn set(x: f32) -> F8 { F8([x; 8]) }
        #[inline(always)] pub unsafe fn load(p: *const f32) -> F8 { F8(std::ptr::read_unaligned(p as *const [f32; 8])) }
        #[inline(always)] pub unsafe fn splat(p: *const f32) -> F8 { F8([*p; 8]) }
        #[inline(always)] pub unsafe fn store(self, p: *mut f32) { std::ptr::write_unaligned(p as *mut [f32; 8], self.0) }
        #[inline(always)] pub fn add(self, o: F8) -> F8 { z(self.0, o.0, |a, b| a + b) }
        #[inline(always)] pub fn sub(self, o: F8) -> F8 { z(self.0, o.0, |a, b| a - b) }
        #[inline(always)] pub fn mul(self, o: F8) -> F8 { z(self.0, o.0, |a, b| a * b) }
        #[inline(always)] pub fn div(self, o: F8) -> F8 { z(self.0, o.0, |a, b| a / b) }
        #[inline(always)] pub fn fma(self, b: F8, c: F8) -> F8 { let mut r = [0f32; 8]; for i in 0..8 { r[i] = self.0[i].mul_add(b.0[i], c.0[i]); } F8(r) }
        #[inline(always)] pub fn fnma(self, b: F8, c: F8) -> F8 { let mut r = [0f32; 8]; for i in 0..8 { r[i] = (-self.0[i]).mul_add(b.0[i], c.0[i]); } F8(r) }
        #[inline(always)] pub fn max(self, o: F8) -> F8 { z(self.0, o.0, |a, b| if a > b { a } else { b }) }
        #[inline(always)] pub fn abs(self) -> F8 { F8(self.0.map(f32::abs)) }
        #[inline(always)] pub fn xor_sign(self, s: F8) -> F8 { z(self.0, s.0, |a, b| f32::from_bits(a.to_bits() ^ (b.to_bits() & 0x8000_0000))) }
        #[inline(always)] pub fn round(self) -> F8 { F8(self.0.map(f32::round_ties_even)) }
        #[inline(always)] pub fn pow2(self) -> F8 { F8(self.0.map(|n| f32::from_bits(((n as i32 + 127) as u32) << 23))) }
        #[inline(always)] pub fn to_array(self) -> [f32; 8] { self.0 }
    }
}
use lane::F8;

#[inline(always)]
fn hsum(v: F8) -> f32 { let a = v.to_array(); ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7])) }
#[inline(always)]
fn hmax(v: F8) -> f32 { let a = v.to_array(); let mut m = a[0]; for &x in &a[1..] { if x > m { m = x; } } m }

/// exp8's lower end, 1 / ln 2, ln 2 in two parts and the polynomial (Cephes expf); gelu8's 1 / √2 and the erf of
/// Abramowitz–Stegun 7.1.26 (p, a1 … a5); LayerNorm's eps. The graphics card's kernels are compiled with the same numbers
pub const EXP_LO: f32 = -87.3;
pub const EXP_N: f32 = std::f32::consts::LOG2_E;
pub const EXP_L: [f32; 2] = [0.693359375, -2.121_944_4e-4];
pub const EXP_P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5];
pub const GELU_S: f32 = std::f32::consts::FRAC_1_SQRT_2;
pub const GELU_P: f32 = 0.327_591_1;
pub const GELU_A: [f32; 5] = [0.254_829_6, -0.284_496_72, 1.421_413_8, -1.453_152, 1.061_405_4];
pub const NORM_EPS: f32 = 1e-5;

/// e^x to about one unit in the last place, x ≤ 88; below −87.3 the value there (1.2e-38, nothing in a float32 sum)
#[inline(always)]
fn exp8(x: F8) -> F8 {
    let x = x.max(F8::set(EXP_LO));
    let n = x.mul(F8::set(EXP_N)).round();
    // each product with a part of ln 2 fused
    let r = n.fnma(F8::set(EXP_L[0]), x);
    let r = n.fnma(F8::set(EXP_L[1]), r);
    let p = F8::set(EXP_P[0]);
    let p = p.fma(r, F8::set(EXP_P[1]));
    let p = p.fma(r, F8::set(EXP_P[2]));
    let p = p.fma(r, F8::set(EXP_P[3]));
    let p = p.fma(r, F8::set(EXP_P[4]));
    let p = p.fma(r, F8::set(EXP_P[5]));
    let p = p.fma(r.mul(r), r).add(F8::set(1.0));
    p.mul(n.pow2())
}
/// nn.GELU() as torch's vectorised CPU kernel: x · 0.5 · (1 + erf(x / √2)), erf by Abramowitz–Stegun 7.1.26
#[inline(always)]
fn gelu8(v: F8) -> F8 {
    let one = F8::set(1.0);
    let x = v.mul(F8::set(GELU_S));
    let t = one.div(x.abs().fma(F8::set(GELU_P), one));
    let r = F8::set(GELU_A[4]).fma(t, F8::set(GELU_A[3]));
    let r = r.fma(t, F8::set(GELU_A[2]));
    let r = r.fma(t, F8::set(GELU_A[1]));
    let r = r.fma(t, F8::set(GELU_A[0]));
    let e = exp8(x.mul(x).xor_sign(F8::set(-1.0)));
    let erf = e.mul(t).fnma(r, one).xor_sign(x);
    v.mul(F8::set(0.5)).mul(one.add(erf))
}
/// v ← gelu(v); the length is a multiple of 8
pub fn gelu(v: &mut [f32]) {
    assert!(v.len() % 8 == 0);
    for c in v.chunks_exact_mut(8) { unsafe { let p = c.as_mut_ptr(); gelu8(F8::load(p)).store(p); } }
}
/// sign(x) · ln(1 + |x|) of x rounded to half precision (the training samples are stored as float16: the net sees what it was
/// trained on), by a table over the 65536 halves
pub fn symlog16(x: &[f32], y: &mut [f32]) {
    static T: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let v: Vec<f32> = (0..=u16::MAX).map(|b| { let x = half::f16::from_bits(b).to_f32(); x.signum() * x.abs().ln_1p() }).collect();
        v.into_boxed_slice().try_into().unwrap()
    });
    assert_eq!(x.len(), y.len());
    let n = x.len();
    #[allow(unused_mut)]
    let mut i = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    while i + 8 <= n {
        use std::arch::x86_64::*;
        let mut h = [0u16; 8];
        unsafe { _mm_storeu_si128(h.as_mut_ptr() as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(x.as_ptr().add(i)))) };
        for (q, b) in h.iter().enumerate() { y[i + q] = t[*b as usize]; }
        i += 8;
    }
    for j in i..n { y[j] = t[half::f16::from_f32(x[j]).to_bits() as usize]; }
}
/// v ← max(v, 0)
pub fn relu(v: &mut [f32]) { for x in v.iter_mut() { *x = if *x > 0.0 { *x } else { 0.0 }; } }
/// (the largest x, ln Σ exp(x − largest)): log-softmax of the row is (x − first) − second
pub fn log_norm(x: &[f32]) -> (f32, f32) {
    let mut m = f32::NEG_INFINITY;
    for &v in x { if v > m { m = v; } }
    let mx = F8::set(m);
    let mut z = F8::set(0.0);
    let c = x.chunks_exact(8);
    let rest = c.remainder();
    for c in c { z = z.add(exp8(unsafe { F8::load(c.as_ptr()) }.sub(mx))); }
    if !rest.is_empty() {
        let mut t = [f32::NEG_INFINITY; 8];
        t[..rest.len()].copy_from_slice(rest);
        z = z.add(exp8(unsafe { F8::load(t.as_ptr()) }.sub(mx)));
    }
    (m, crate::jsmath::log(hsum(z) as f64) as f32)
}
/// the first n floats of a buffer that only grows (the contents are left over: every user writes before it reads)
pub fn room(v: &mut Vec<f32>, n: usize) -> &mut [f32] { if v.len() < n { v.resize(n, 0.0); } &mut v[..n] }
/// x ← x + y
pub fn add(x: &mut [f32], y: &[f32]) { assert_eq!(x.len(), y.len()); for (a, b) in x.iter_mut().zip(y) { *a += *b; } }

/// nn.LayerNorm (eps 1e-5) of each row of x; the width is a multiple of 16
pub struct Norm { pub g: Vec<f32>, pub b: Vec<f32> }
impl Norm {
    pub fn new(g: &[f32], b: &[f32]) -> Norm { assert!(g.len() % 16 == 0 && g.len() == b.len()); Norm { g: g.to_vec(), b: b.to_vec() } }
    pub fn apply(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        let d = self.g.len();
        assert!(x.len() >= rows * d && y.len() >= rows * d);
        let inv = 1.0 / d as f32;
        for r in 0..rows {
            unsafe {
                let (xp, yp) = (x.as_ptr().add(r * d), y.as_mut_ptr().add(r * d));
                let (mut s0, mut s1) = (F8::set(0.0), F8::set(0.0));
                let mut j = 0;
                while j < d { s0 = s0.add(F8::load(xp.add(j))); s1 = s1.add(F8::load(xp.add(j + 8))); j += 16; }
                let m = F8::set(hsum(s0.add(s1)) * inv);
                let (mut q0, mut q1) = (F8::set(0.0), F8::set(0.0));
                j = 0;
                while j < d {
                    let (a, b) = (F8::load(xp.add(j)).sub(m), F8::load(xp.add(j + 8)).sub(m));
                    q0 = a.fma(a, q0); q1 = b.fma(b, q1);
                    j += 16;
                }
                let s = F8::set(1.0 / (hsum(q0.add(q1)) * inv + NORM_EPS).sqrt());
                j = 0;
                while j < d {
                    F8::load(xp.add(j)).sub(m).mul(s).fma(F8::load(self.g.as_ptr().add(j)), F8::load(self.b.as_ptr().add(j))).store(yp.add(j));
                    j += 8;
                }
            }
        }
    }
}

/// R rows of x times one panel of 16 columns
#[inline(always)]
unsafe fn blk<const R: usize>(k: usize, x: *const f32, xs: usize, w: *const P16, b: *const P16, y: *mut f32, ys: usize) {
    let mut a = [[F8::set(0.0); 2]; R];
    for kk in 0..k {
        let wp = w.add(kk) as *const f32;
        let (w0, w1) = (F8::load(wp), F8::load(wp.add(8)));
        let xk = x.add(kk);
        let mut r = 0;
        while r < R {
            let v = F8::splat(xk.add(r * xs));
            a[r][0] = v.fma(w0, a[r][0]);
            a[r][1] = v.fma(w1, a[r][1]);
            r += 1;
        }
    }
    let mut r = 0;
    while r < R {
        let (mut v0, mut v1) = (a[r][0], a[r][1]);
        if !b.is_null() { let bp = b as *const f32; v0 = v0.add(F8::load(bp)); v1 = v1.add(F8::load(bp.add(8))); }
        let yr = y.add(r * ys);
        v0.store(yr);
        v1.store(yr.add(8));
        r += 1;
    }
}
/// y[r][c] = Σ_k x[r][k] · w[p][k][c] (+ b): rows of x every xs floats, rows of y every ys ≥ 16·np floats, np panels of k weight rows
unsafe fn gemm(k: usize, x: *const f32, xs: usize, rows: usize, w: *const P16, np: usize, b: *const P16, y: *mut f32, ys: usize) {
    for p in 0..np {
        let wp = w.add(p * k);
        let bp = if b.is_null() { b } else { b.add(p) };
        let yp = y.add(p * 16);
        let mut r = 0;
        while r + 6 <= rows { blk::<6>(k, x.add(r * xs), xs, wp, bp, yp.add(r * ys), ys); r += 6; }
        let (x, y) = (x.add(r * xs), yp.add(r * ys));
        match rows - r {
            1 => blk::<1>(k, x, xs, wp, bp, y, ys),
            2 => blk::<2>(k, x, xs, wp, bp, y, ys),
            3 => blk::<3>(k, x, xs, wp, bp, y, ys),
            4 => blk::<4>(k, x, xs, wp, bp, y, ys),
            5 => blk::<5>(k, x, xs, wp, bp, y, ys),
            _ => {}
        }
    }
}

/// a linear layer y = x · Wᵀ + b with the weights in panels of 16 output columns (the last one filled up with zero columns)
pub struct Mat { pub i: usize, pub o: usize, np: usize, w: Vec<P16>, b: Vec<P16> }
impl Mat {
    /// from torch's Linear: weight [o][i] restricted to the input columns `cols`, bias [o] or none (zeros)
    pub fn cols(w: &[f32], o: usize, i: usize, cols: std::ops::Range<usize>, b: Option<&[f32]>) -> Mat {
        assert_eq!(w.len(), o * i);
        Mat::from_fn(cols.len(), o, |c, k| w[c * i + cols.start + k], |c| b.map_or(0.0, |b| b[c]))
    }
    /// from the weight of output c and input k, and the bias of output c
    pub fn from_fn(i: usize, o: usize, w: impl Fn(usize, usize) -> f32, b: impl Fn(usize) -> f32) -> Mat {
        let np = o.div_ceil(16);
        let mut m = Mat { i, o, np, w: vec![P16::ZERO; np * i], b: vec![P16::ZERO; np] };
        for c in 0..o {
            for k in 0..i { m.w[c / 16 * i + k].0[c % 16] = w(c, k); }
            m.b[c / 16].0[c % 16] = b(c);
        }
        m
    }
    pub fn new(w: &[f32], o: usize, i: usize, b: Option<&[f32]>) -> Mat { Mat::cols(w, o, i, 0..i, b) }
    /// (the weights input by input, w[k · o' + c], and the bias; o' outputs: o rounded up to a multiple of 4 with zeros)
    pub fn table(&self) -> (Vec<f32>, Vec<f32>, usize) {
        let o = self.o.next_multiple_of(4);
        let mut w = vec![0f32; self.i * o];
        for k in 0..self.i { for c in 0..self.o { w[k * o + c] = self.w[c / 16 * self.i + k].0[c % 16]; } }
        (w, (0..o).map(|c| if c < self.o { self.b[c / 16].0[c % 16] } else { 0.0 }).collect(), o)
    }
    /// the stride of the output rows: o rounded up to whole panels
    pub fn stride(&self) -> usize { self.np * 16 }
    /// rows of x (every xs floats) → rows of y (every `stride()` floats)
    pub fn mul(&self, x: &[f32], xs: usize, rows: usize, y: &mut [f32]) {
        if rows == 0 { return; }
        assert!(xs >= self.i && x.len() >= (rows - 1) * xs + self.i && y.len() >= rows * self.stride());
        unsafe { gemm(self.i, x.as_ptr(), xs, rows, self.w.as_ptr(), self.np, self.b.as_ptr(), y.as_mut_ptr(), self.stride()) }
    }
}

/// buffers of `mha`
#[derive(Default)]
pub struct MhaWork { kt: Vec<P16>, vt: Vec<P16>, s: Vec<f32> }

/// rows of projected queries (or keys, values): the first float and the floats from one row to the next
#[derive(Clone, Copy)]
pub struct Rows<'a> { pub p: &'a [f32], pub stride: usize }

/// multi-head attention of nq query rows over nk key / value rows of width d, all already projected → o (nq × d)
pub fn mha(q: Rows, k: Rows, v: Rows, nq: usize, nk: usize, d: usize, heads: usize, o: &mut [f32], w: &mut MhaWork) {
    let hd = d / heads;
    assert!(hd % 16 == 0 && nq > 0 && nk > 0 && o.len() >= nq * d);
    for (r, n) in [(&q, nq), (&k, nk), (&v, nk)] { assert!(r.stride >= d && r.p.len() >= (n - 1) * r.stride + d); }
    let sc = 1.0 / (hd as f32).sqrt();
    let (kp, vp) = (nk.div_ceil(16), hd / 16);
    let ss = kp * 16;
    w.kt.clear(); w.kt.resize(kp * hd, P16::ZERO);
    w.vt.clear(); w.vt.resize(vp * nk, P16::ZERO);
    w.s.clear(); w.s.resize(nq * ss, 0.0);
    for h in 0..heads {
        // the keys as the columns of kp panels, the values as the rows of vp panels
        for j in 0..nk {
            let kj = &k.p[j * k.stride + h * hd..][..hd];
            let pan = &mut w.kt[j / 16 * hd..][..hd];
            for t in 0..hd { pan[t].0[j % 16] = kj[t]; }
            let vj = &v.p[j * v.stride + h * hd..][..hd];
            for p in 0..vp { w.vt[p * nk + j].0.copy_from_slice(&vj[p * 16..][..16]); }
        }
        unsafe {
            gemm(hd, q.p.as_ptr().add(h * hd), q.stride, nq, w.kt.as_ptr(), kp, std::ptr::null(), w.s.as_mut_ptr(), ss);
            for i in 0..nq { softmax(&mut w.s[i * ss..(i + 1) * ss], nk, sc); }
            gemm(nk, w.s.as_ptr(), ss, nq, w.vt.as_ptr(), vp, std::ptr::null(), o.as_mut_ptr().add(h * hd), d);
        }
    }
}
/// s ← softmax(s · sc) over its first n entries; the rest of the row (up to a multiple of 8) becomes ~0
#[inline(always)]
fn softmax(s: &mut [f32], n: usize, sc: f32) {
    for x in s[n..].iter_mut() { *x = f32::NEG_INFINITY; }
    unsafe {
        let p = s.as_mut_ptr();
        let m = s.len();
        let c = F8::set(sc);
        let mut mx = F8::set(f32::NEG_INFINITY);
        let mut j = 0;
        while j < m { let v = F8::load(p.add(j)).mul(c); v.store(p.add(j)); mx = mx.max(v); j += 8; }
        let mx = F8::set(hmax(mx));
        let mut z = F8::set(0.0);
        j = 0;
        while j < m { let v = exp8(F8::load(p.add(j)).sub(mx)); v.store(p.add(j)); z = z.add(v); j += 8; }
        let z = F8::set(hsum(z));
        j = 0;
        while j < m { F8::load(p.add(j)).div(z).store(p.add(j)); j += 8; }
    }
}

/// a pre-norm transformer layer (torch TransformerEncoderLayer, norm_first): x += out(attention(ln1 x)), x += f2(act(f1(ln2 x)))
pub struct EncLayer { pub ln1: Norm, pub qkv: Mat, pub out: Mat, pub ln2: Norm, pub f1: Mat, pub f2: Mat }
/// buffers of `EncLayer::run`
#[derive(Default)]
pub struct EncWork { pub a: Vec<f32>, pub p: Vec<f32>, pub z: Vec<f32>, pub f: Vec<f32>, pub m: MhaWork }
impl EncLayer {
    /// ln1 and the query / key / value rows (n × 3d) of n rows of x
    pub fn project(&self, x: &[f32], n: usize, d: usize, a: &mut Vec<f32>, p: &mut [f32]) { let a = room(a, n * d); self.ln1.apply(x, n, a); self.qkv.mul(a, d, n, p); }
    /// x (n × d) through the layer; `p`: its `project` rows when they are known already
    pub fn run(&self, x: &mut [f32], n: usize, d: usize, heads: usize, act: fn(&mut [f32]), p: Option<&[f32]>, w: &mut EncWork) {
        let known = p.is_some();
        if !known { let t = room(&mut w.p, n * 3 * d); self.project(x, n, d, &mut w.a, t); }
        let p = match p { Some(p) => p, None => &w.p[..n * 3 * d] };
        let a = room(&mut w.a, n * d);
        let r = |o: usize| Rows { p: &p[o * d..], stride: 3 * d };
        mha(r(0), r(1), r(2), n, n, d, heads, a, &mut w.m);
        let z = room(&mut w.z, n * d);
        self.out.mul(a, d, n, z);
        add(x, z);
        self.ln2.apply(x, n, a);
        let fw = self.f1.stride();
        let f = room(&mut w.f, n * fw);
        self.f1.mul(a, d, n, f);
        act(f);
        self.f2.mul(f, fw, n, z);
        add(x, z);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// a small deterministic generator (no model numbers involved)
    struct Lcg(u64);
    impl Lcg { fn f(&mut self) -> f32 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((self.0 >> 40) as f32 / 16777216.0 - 0.5) * 4.0 } }
    fn vecs(n: usize, seed: u64) -> Vec<f32> { let mut g = Lcg(seed); (0..n).map(|_| g.f()).collect() }

    #[test]
    fn exp_matches_f64() {
        let mut worst = 0f64;
        for i in 0..=80_000 {
            let x = -80.0 + i as f32 * 0.001;
            let y = exp8(F8::set(x)).to_array()[0] as f64;
            worst = worst.max((y / (x as f64).exp() - 1.0).abs());
        }
        assert!(worst < 2.5e-7, "{}", worst);
        assert_eq!(exp8(F8::set(0.0)).to_array()[0], 1.0);
        assert!(exp8(F8::set(f32::NEG_INFINITY)).to_array()[0] < 1.3e-38);
    }
    #[test]
    fn symlog_table_is_the_function_of_the_rounded_input() {
        let mut x = vecs(4099, 31);
        for (i, v) in x.iter_mut().enumerate() { *v *= [1.0, 30.0, 1e4, 1e-6][i % 4]; }
        x.extend([0.0, -0.0, 1.0, -1.0, 65504.0, 7e4, 1e-9]);
        let mut y = vec![0f32; x.len()];
        symlog16(&x, &mut y);
        for (a, b) in x.iter().zip(&y) { let h = half::f16::from_f32(*a).to_f32(); assert_eq!((h.signum() * h.abs().ln_1p()).to_bits(), b.to_bits(), "{}", a); }
    }
    #[test]
    fn gelu_matches_the_definition() {
        // erf by its series / continued fraction in f64 is overkill: the Abramowitz–Stegun bound is 1.5e-7 on erf
        let erf = |x: f64| { let t = 1.0 / (1.0 + 0.5 * x.abs()); let y = t * (-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp(); if x >= 0.0 { 1.0 - y } else { y - 1.0 } };
        for i in -800..=800 {
            let x = i as f32 * 0.01;
            let mut v = [x; 8];
            gelu(&mut v);
            let want = 0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2));
            assert!((v[0] as f64 - want).abs() < 2e-6, "{} {} {}", x, v[0], want);
        }
    }
    #[test]
    fn products_match_plain_sums_and_rows_do_not_depend_on_their_place() {
        for (o, i, rows) in [(128, 92, 13), (16, 7, 1), (1, 128, 35), (48, 160, 6), (40, 33, 11)] {
            let (w, b, x) = (vecs(o * i, 1), vecs(o, 2), vecs(rows * i, 3));
            let m = Mat::new(&w, o, i, Some(&b));
            let st = m.stride();
            let mut y = vec![0f32; rows * st];
            m.mul(&x, i, rows, &mut y);
            for r in 0..rows {
                for c in 0..o {
                    let mut a = 0f32;
                    for k in 0..i { a = x[r * i + k].mul_add(w[c * i + k], a); }
                    assert_eq!(y[r * st + c], a + b[c]);
                }
                let mut one = vec![0f32; st];
                m.mul(&x[r * i..(r + 1) * i], i, 1, &mut one);
                assert_eq!(&one[..], &y[r * st..(r + 1) * st]);
            }
        }
    }
    #[test]
    fn column_ranges_are_the_product_with_the_other_inputs_zero() {
        let (o, i) = (32, 20);
        let (w, b) = (vecs(o * i, 5), vecs(o, 6));
        let (all, part) = (Mat::new(&w, o, i, Some(&b)), Mat::cols(&w, o, i, 8..12, Some(&b)));
        let x = vecs(4, 7);
        let mut full = vec![0f32; i];
        full[8..12].copy_from_slice(&x);
        let (mut y0, mut y1) = (vec![0f32; 32], vec![0f32; 32]);
        all.mul(&full, i, 1, &mut y0);
        part.mul(&x, 4, 1, &mut y1);
        assert_eq!(y0, y1);
    }
    #[test]
    fn attention_matches_the_definition() {
        let (d, heads) = (64, 2);
        for (nq, nk) in [(1, 1), (5, 16), (9, 17), (35, 41)] {
            let (q, k, v) = (vecs(nq * d, 11), vecs(nk * d, 12), vecs(nk * d, 13));
            let mut o = vec![0f32; nq * d];
            let mut w = MhaWork::default();
            mha(Rows { p: &q, stride: d }, Rows { p: &k, stride: d }, Rows { p: &v, stride: d }, nq, nk, d, heads, &mut o, &mut w);
            let hd = d / heads;
            for h in 0..heads {
                for i in 0..nq {
                    let s: Vec<f64> = (0..nk).map(|j| (0..hd).map(|t| q[i * d + h * hd + t] as f64 * k[j * d + h * hd + t] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for t in 0..hd {
                        let want: f64 = (0..nk).map(|j| e[j] / z * v[j * d + h * hd + t] as f64).sum();
                        assert!((o[i * d + h * hd + t] as f64 - want).abs() < 1e-5);
                    }
                }
            }
            // the same query row alone gives the same bits
            let mut one = vec![0f32; d];
            mha(Rows { p: &q[(nq - 1) * d..], stride: d }, Rows { p: &k, stride: d }, Rows { p: &v, stride: d }, 1, nk, d, heads, &mut one, &mut w);
            assert_eq!(&one[..], &o[(nq - 1) * d..]);
        }
    }
    #[test]
    fn norm_matches_the_definition() {
        let d = 128;
        let (x, g, b) = (vecs(3 * d, 21), vecs(d, 22), vecs(d, 23));
        let mut y = vec![0f32; 3 * d];
        Norm::new(&g, &b).apply(&x, 3, &mut y);
        for r in 0..3 {
            let xr = &x[r * d..(r + 1) * d];
            let m = xr.iter().map(|&a| a as f64).sum::<f64>() / d as f64;
            let v = xr.iter().map(|&a| (a as f64 - m).powi(2)).sum::<f64>() / d as f64;
            for j in 0..d { assert!((y[r * d + j] as f64 - ((xr[j] as f64 - m) / (v + 1e-5).sqrt() * g[j] as f64 + b[j] as f64)).abs() < 2e-6); }
        }
    }
}
