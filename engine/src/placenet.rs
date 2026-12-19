//! The placement net's greedy decoding (serve_gen mode b) on the packed kernels of econ/nnk.rs. The same network, features,
//! legality and order of choice as `GenRs::step` / `decode`, which stay as the reference (`sh_env gen-check`) and for sampling.
//!
//! From one step to the next only the placed piece's token, the tile it took, the tiles in front of and behind it and the
//! global token change: their embeddings and their rows of the first layer's projections are redone, the others are kept. A row
//! does not depend on its batch, so keeping it gives the same bits as computing it again.
//!
//! With OPS15_GPU=1 the graphics card decodes (gpu/kernel.cu `place`): the same numbers.
use super::*;
use crate::econ::nnk::{self, room, EncLayer, EncWork, Mat, Norm};

/// the network of a bundle, packed
pub struct Fast { piece: (Mat, Mat), tile: (Mat, Mat), glob: (Mat, Mat), layers: Vec<EncLayer>, norm: Norm, head: (Mat, Mat), pu: Mat, tv: Mat, gg: Mat, fr: Mat, bh: Mat, gc: Mat, ph_ln: Norm, ph2: Mat, ph4: Mat,
    /// the same net on the graphics card (OPS15_GPU=1)
    card: Option<crate::gpu::PlaceNet> }

impl Packed {
    /// the weight of output c and input k
    fn at(&self, c: usize, k: usize) -> f32 { let full = self.np * 16; if c < full { self.data[c / 16 * self.k * 16 + k * 16 + c % 16] } else { self.data[full * self.k + k * (self.o - full) + c - full] } }
}
fn mat(l: &Lin) -> Mat { Mat::from_fn(l.w.k, l.w.o, |c, k| l.w.at(c, k), |c| l.b[c]) }
fn norm(l: &Ln) -> Norm { Norm::new(&l.g, &l.b) }

/// the buffers of a decoding thread
#[derive(Default)]
pub struct Work { x: Vec<f32>, x0: Vec<f32>, q0: Vec<f32>, tv: Vec<f32>, t: Vec<f32>, u: Vec<f32>, v: Vec<f32>, h: Vec<f32>, pu: Vec<f32>, fr: Vec<f32>, bh: Vec<f32>, f: Vec<f32>, z: Vec<f32>, y: Vec<f32>, e: EncWork }
thread_local! { static WORK: std::cell::RefCell<Work> = std::cell::RefCell::new(Work::default()); }

/// rows of the place head computed at once
const CHUNK: usize = 96;

impl Fast {
    pub fn new(n: &Net) -> Result<Fast, String> {
        let two = |p: &(Lin, Lin)| (mat(&p.0), mat(&p.1));
        let mut f = Fast { card: None, piece: two(&n.piece_in), tile: two(&n.tile_in), glob: two(&n.glob_in), head: two(&n.piece_head),
            layers: n.layers.iter().map(|l| EncLayer { ln1: norm(&l.ln1), qkv: mat(&l.qkv), out: mat(&l.out), ln2: norm(&l.ln2), f1: mat(&l.ff1), f2: mat(&l.ff2) }).collect(),
            norm: norm(&n.norm), pu: mat(&n.pu), tv: mat(&n.tv), gg: mat(&n.gg), fr: mat(&n.fr), bh: mat(&n.bh), gc: mat(&n.gc), ph_ln: norm(&n.ph_ln), ph2: mat(&n.ph2), ph4: mat(&n.ph4) };
        if let Some(c) = crate::gpu::card() { f.card = Some(f.upload(n, c)?); }
        Ok(f)
    }
    fn upload(&self, n: &Net, c: &'static crate::gpu::Card) -> Result<crate::gpu::PlaceNet, String> {
        use crate::gpu::{Blob, Place, PlaceNet, PLACE};
        let mine = ([n.d, n.heads, n.layers.len(), n.dh], self.piece.0.i, self.tile.0.i, self.glob.0.i, n.teremb.is_some());
        if mine != (PLACE, 195, 46, 463, false) { return Err(format!("the card's kernel is for a placement net of width, heads, layers, head width {:?}, inputs 195, 46, 463 and without terrain, not {:?}", PLACE, mine)); }
        let mut b = Blob::new(c, std::mem::size_of::<Place>(), 16 << 20)?;
        let mut two = |m: &(Mat, Mat)| [b.mat(&m.0), b.mat(&m.1)];
        let (piece, tile, glob, head) = (two(&self.piece), two(&self.tile), two(&self.glob), two(&self.head));
        let h = Place { piece, tile, glob, head, layers: std::array::from_fn(|i| b.layer(&self.layers[i])), norm: b.norm(&self.norm),
            pu: b.mat(&self.pu), tv: b.mat(&self.tv), gg: b.mat(&self.gg), fr: b.mat(&self.fr), bh: b.mat(&self.bh), gc: b.mat(&self.gc),
            ph_ln: b.norm(&self.ph_ln), ph2: b.mat(&self.ph2), ph4: b.mat(&self.ph4), typ: b.put(&n.typ), demb: b.put(&n.demb), dd: b.put(&n.dd) };
        PlaceNet::new(b, &h)
    }
}
/// y ← two.1(gelu(two.0(x))) for rows of x
fn mlp(two: &(Mat, Mat), x: &[f32], rows: usize, t: &mut Vec<f32>, y: &mut [f32]) {
    let s = two.0.stride();
    let t = room(t, rows * s);
    two.0.mul(x, two.0.i, rows, t);
    nnk::gelu(t);
    two.1.mul(t, s, rows, y);
}

/// what the decoding looked like (checks and benchmarks): steps, tokens, the smallest lead of a chosen entry over the next, the
/// bits of each step's best value
#[derive(Default, Clone, Debug)]
pub struct Seen { pub steps: usize, pub tokens: usize, pub entries: usize, pub lead: f32, pub best: Vec<u32> }

/// the board before the first step and what never changes
struct Start {
    cur_t: Vec<i32>, cur_d: Vec<i32>,
    /// per tile: the pieces on it, facing into it, with their back to it (nt: no deploy tile)
    occ: Vec<f32>, into: Vec<f32>, back: Vec<f32>,
    /// each fielded piece's entries (tile * 4 + facing) that its class and the summon rule allow
    fit: Vec<Vec<u32>>,
    /// per tile * 4 + facing the tiles in front and behind: by board-index arithmetic as model.py counts them, on the board only as
    /// its place head looks at them (nt: no deploy tile)
    ends: Vec<[usize; 2]>, next: Vec<[usize; 2]>,
}
impl Start {
    fn new(c: &Ctx) -> Start {
        let f = c.f;
        let (sn, nt, pn) = (f.sn, f.tiles.len(), f.fsl.len());
        let mut cur_t: Vec<i32> = (0..sn).map(|s| if f.kind[s] == K_TOKEN { f.tok[s] } else { -1 }).collect();
        let mut cur_d: Vec<i32> = (0..sn).map(|s| if f.kind[s] == K_TOKEN { f.tokd[s] } else { 0 }).collect();
        for (q, &s) in f.fsl.iter().enumerate() { if f.pinned[q] { cur_t[s] = f.ys[s]; cur_d[s] = f.ds[s]; } }
        let lut = |b: i32| if (0..G as i32).contains(&b) { c.lut[b as usize].min(nt) } else { nt };
        let (mut ends, mut next) = (Vec::with_capacity(nt * 4), Vec::with_capacity(nt * 4));
        for &b in &f.tiles { for v in DVEC {
            ends.push([lut((b / NC + v.0) * NC + b % NC + v.1), lut((b / NC - v.0) * NC + b % NC - v.1)]);
            let at = |s: i32| { let (r, q) = (b / NC + s * v.0, b % NC + s * v.1); if (0..NR).contains(&r) && (0..NC).contains(&q) { lut(r * NC + q) } else { nt } };
            next.push([at(1), at(-1)]);
        } }
        let (mut occ, mut into, mut back) = (vec![0f32; nt + 1], vec![0f32; nt + 1], vec![0f32; nt + 1]);
        for s in 0..sn { if cur_t[s] >= 0 { occ[cur_t[s] as usize] += 1.0; let [a, b] = ends[cur_t[s] as usize * 4 + cur_d[s].clamp(0, 3) as usize]; into[a] += 1.0; back[b] += 1.0; } }
        let fit = (0..pn).map(|p| (0..nt * 4).filter(|&td| {
            let (pc, tc) = (c.fpcls[p], f.tcls[td / 4]);
            ((pc == 1 && tc > 0) || (pc == 0 && tc == 1) || (pc == 2 && tc == 2)) && f.xm.as_ref().is_none_or(|x| x[p * nt * 4 + td])
        }).map(|td| td as u32).collect()).collect();
        Start { cur_t, cur_d, occ, into, back, fit, ends, next }
    }
}

impl GenRs {
    pub(super) fn greedy(&self, c: &Ctx, mut seen: Option<&mut Seen>) -> (Vec<i32>, Vec<i32>) {
        if let Some(r) = self.on_card(c, seen.as_deref_mut()) { return r; }
        WORK.with(|w| self.greedy_in(c, &mut w.borrow_mut(), seen))
    }

    /// the inputs of slot s standing on tile t (below 0: not on the board) in facing dd
    fn piece_row(&self, c: &Ctx, s: usize, t: i32, dd: i32, row: &mut [f32]) {
        let (n, f, on) = (&self.net, c.f, t >= 0);
        let (r, q, e) = if on { let b = f.tiles[t as usize]; (b / NC, b % NC, dd) } else { (NR, NC, 4) };
        let mut o = 0;
        let mut put = |v: &[f32]| { row[o..o + v.len()].copy_from_slice(v); o += v.len(); };
        put(&n.idemb[f.sid[s].min(n.nb - 1) * 32..][..32]);
        put(&f.sf[s * n.fs..(s + 1) * n.fs]);
        put(&n.kemb[f.kind[s] as usize * 8..][..8]);
        put(&n.pclsemb[f.pcls[s] as usize * 8..][..8]);
        put(&[if on { 1.0 } else { 0.0 }]);
        put(&n.remb[r as usize * 16..][..16]);
        put(&n.cemb[q as usize * 16..][..16]);
        put(&n.demb[e as usize * 8..][..8]);
        match f.fsl.iter().position(|&x| x == s) { Some(p) if on => put(&c.geo[((p * f.tiles.len() + t as usize) * 4 + dd as usize) * GEO..][..GEO]), _ => put(&[0.0; GEO]) }
    }
    /// the inputs of tile j; `count`: the pieces on it, facing into it, with their back to it
    fn tile_row(&self, c: &Ctx, j: usize, count: [f32; 3], row: &mut [f32]) {
        let (n, b) = (&self.net, c.f.tiles[j]);
        let rt = c.f.route[b as usize];
        row[..16].copy_from_slice(&n.remb[(b / NC) as usize * 16..][..16]);
        row[16..32].copy_from_slice(&n.cemb[(b % NC) as usize * 16..][..16]);
        row[32..40].copy_from_slice(&n.clsemb[c.f.tcls[j] as usize * 8..][..8]);
        row[40..46].copy_from_slice(&[rt[0] / 8.0, rt[1], rt[2] / 8.0, count[0], count[1], count[2]]);
    }
    /// the global token's inputs with `placed` fielded pieces on the board
    fn glob_row(&self, c: &Ctx, placed: usize, row: &mut [f32]) {
        let (n, f) = (&self.net, c.f);
        let mut o = 0;
        for v in [&f.gl[..], &f.ecnt[..], &n.semb[f.stage.min(15) * 16..][..16], &n.bemb[f.bossid.min(19) * 16..][..16], &[f.fsl.len() as f32 / 10.0, placed as f32 / 10.0]] { row[o..o + v.len()].copy_from_slice(v); o += v.len(); }
    }

    /// the decoding on the graphics card; None: no card, or the request does not fit there
    fn on_card(&self, c: &Ctx, seen: Option<&mut Seen>) -> Option<(Vec<i32>, Vec<i32>)> {
        let (card, f) = (self.fast.card.as_ref()?, c.f);
        let (sn, nt, pn) = (f.sn, f.tiles.len(), f.fsl.len());
        let b = Start::new(c);
        let [tile, piece, _, geo] = crate::gpu::PLACE_ROWS;
        let (at, best) = card.decode(sn, nt, pn, b.fit.iter().map(|x| x.len()).sum(), |q| {
            q.head.prio = (0..pn).filter(|&p| f.prio[p]).map(|p| 1u32 << p).sum();
            q.head.on[..=nt].fill(0);
            for s in 0..sn {
                (q.head.at[s], q.head.dir[s]) = (b.cur_t[s] as i8, b.cur_d[s] as u8);
                if b.cur_t[s] >= 0 { q.head.on[b.cur_t[s] as usize] = 1 + s as u8; }
                self.piece_row(c, s, b.cur_t[s], b.cur_d[s], &mut q.pieces[s * piece..][..piece]);
            }
            for (p, &s) in f.fsl.iter().enumerate() { q.head.slot[p] = s as u8; }
            for (x, (e, n)) in q.near.iter_mut().zip(b.ends.iter().zip(&b.next)) { *x = (e[0] | e[1] << 8 | n[0] << 16 | n[1] << 24) as u32; }
            q.open.fill(0);
            q.fit.fill(0);
            for j in 0..nt {
                if b.occ[j] < 0.5 { q.open[j / 8] |= 15 << (j % 8 * 4); }
                self.tile_row(c, j, [b.occ[j], b.into[j], b.back[j]], &mut q.tiles[j * tile..][..tile]);
            }
            for (row, e) in q.fit.chunks_exact_mut(nt.div_ceil(8)).zip(&b.fit) { for &td in e { row[td as usize / 32] |= 1 << (td % 32); } }
            // the kernel counts the placed pieces itself
            self.glob_row(c, 0, q.glob);
            for (g, x) in q.geo.chunks_exact_mut(geo).zip(c.geo.chunks_exact(GEO)) { g[..GEO].copy_from_slice(x); }
        })?;
        if let Some(s) = seen { s.steps = best.len(); s.best = best; }
        Some(at.into_iter().unzip())
    }
    /// the request of a state on the card and on the processor: (the same layout and bits, steps); None: no features, or no card
    pub fn card_check(&self, s: &Value) -> Option<(bool, usize)> {
        let f = self.tab.feats(s).ok()?;
        let c = self.ctx(&f);
        let (mut x, mut y) = (Seen::default(), Seen::default());
        let a = self.on_card(&c, Some(&mut x))?;
        let b = WORK.with(|w| self.greedy_in(&c, &mut w.borrow_mut(), Some(&mut y)));
        Some((a == b && x.best == y.best, y.steps))
    }
    fn greedy_in(&self, c: &Ctx, w: &mut Work, mut seen: Option<&mut Seen>) -> (Vec<i32>, Vec<i32>) {
        let (n, m, f) = (&self.net, &self.fast, c.f);
        let (d, dh, sn, nt, pn) = (n.d, n.dh, f.sn, f.tiles.len(), f.fsl.len());
        let nn = 1 + sn + nt;
        let Start { mut cur_t, mut cur_d, mut occ, mut into, mut back, fit, ends, next } = Start::new(c);
        // rows to compute: the slots and tiles that changed (all at first)
        let (mut slots, mut tiles): (Vec<usize>, Vec<usize>) = ((0..sn).collect(), (0..nt).collect());
        let x0 = room(&mut w.x0, nn * d);
        let q0 = room(&mut w.q0, nn * 3 * d);
        let tv = room(&mut w.tv, nt * dh);
        let mut gc = vec![0f32; m.gc.stride()];
        for _ in 0..pn {
            let left: Vec<bool> = f.fsl.iter().map(|&s| cur_t[s] < 0).collect();
            let mut sel: Vec<bool> = (0..pn).map(|p| left[p] && fit[p].iter().any(|&td| occ[td as usize / 4] < 0.5)).collect();
            if (0..pn).any(|p| sel[p] && f.prio[p]) { for p in 0..pn { sel[p] = sel[p] && f.prio[p]; } }
            let sp: Vec<usize> = (0..pn).filter(|&p| sel[p]).collect();
            if sp.is_empty() { break; }
            // ---- token embeddings: the pieces
            let pin = m.piece.0.i;
            let u = room(&mut w.u, slots.len().max(1) * pin);
            for (row, &s) in u.chunks_exact_mut(pin).zip(&slots) { self.piece_row(c, s, cur_t[s], cur_d[s], row); }
            let v = room(&mut w.v, slots.len().max(tiles.len()).max(1) * d);
            mlp(&m.piece, u, slots.len(), &mut w.t, v);
            for (r, &s) in slots.iter().enumerate() { let to = &mut x0[(1 + s) * d..(2 + s) * d]; to.copy_from_slice(&v[r * d..(r + 1) * d]); nnk::add(to, &n.typ[d..2 * d]); }
            // the tiles (the place head reads them before the type is added)
            let tin = m.tile.0.i;
            let u = room(&mut w.u, tiles.len().max(1) * tin);
            for (row, &j) in u.chunks_exact_mut(tin).zip(&tiles) { self.tile_row(c, j, [occ[j], into[j], back[j]], row); }
            mlp(&m.tile, u, tiles.len(), &mut w.t, v);
            if let Some(te) = &n.teremb { for (r, &j) in tiles.iter().enumerate() { nnk::add(&mut v[r * d..(r + 1) * d], &te[c.ter[j] * d..(c.ter[j] + 1) * d]); } }
            let u = room(&mut w.u, tiles.len().max(1) * m.tv.stride());
            m.tv.mul(v, d, tiles.len(), u);
            for (r, &j) in tiles.iter().enumerate() {
                tv[j * dh..(j + 1) * dh].copy_from_slice(&u[r * m.tv.stride()..][..dh]);
                let to = &mut x0[(1 + sn + j) * d..(2 + sn + j) * d];
                to.copy_from_slice(&v[r * d..(r + 1) * d]);
                nnk::add(to, &n.typ[2 * d..3 * d]);
            }
            // the global token
            let u = room(&mut w.u, m.glob.0.i);
            self.glob_row(c, left.iter().filter(|x| !**x).count(), u);
            mlp(&m.glob, u, 1, &mut w.t, &mut x0[..d]);
            nnk::add(&mut x0[..d], &n.typ[..d]);
            // ---- encoder; the first layer's projections of the changed rows
            let rows: Vec<usize> = std::iter::once(0).chain(slots.iter().map(|s| 1 + s)).chain(tiles.iter().map(|j| 1 + sn + j)).collect();
            let u = room(&mut w.u, rows.len() * d);
            for (r, &t) in rows.iter().enumerate() { u[r * d..(r + 1) * d].copy_from_slice(&x0[t * d..(t + 1) * d]); }
            let v = room(&mut w.v, rows.len() * 3 * d);
            m.layers[0].project(u, rows.len(), d, &mut w.e.a, v);
            for (r, &t) in rows.iter().enumerate() { q0[t * 3 * d..(t + 1) * 3 * d].copy_from_slice(&v[r * 3 * d..(r + 1) * 3 * d]); }
            let x = room(&mut w.x, nn * d);
            x.copy_from_slice(x0);
            for (i, l) in m.layers.iter().enumerate() { l.run(x, nn, d, n.heads, nnk::relu, if i == 0 { Some(&*q0) } else { None }, &mut w.e); }
            let h = room(&mut w.h, nn * d);
            m.norm.apply(x, nn, h);
            // ---- piece head over the selectable pieces
            let u = room(&mut w.u, sp.len() * 2 * d);
            for (q, &p) in sp.iter().enumerate() { let s = f.fsl[p]; u[q * 2 * d..][..d].copy_from_slice(&h[(1 + s) * d..(2 + s) * d]); u[q * 2 * d + d..][..d].copy_from_slice(&h[..d]); }
            let v = room(&mut w.v, sp.len() * 16);
            mlp(&m.head, u, sp.len(), &mut w.t, v);
            let plog: Vec<f32> = (0..sp.len()).map(|q| v[q * 16]).collect();
            let (pm, pz) = nnk::log_norm(&plog);
            // ---- place head over the legal entries of the selectable pieces
            let (ps, fs) = (m.pu.stride(), m.fr.stride());
            for (q, &p) in sp.iter().enumerate() { let s = f.fsl[p]; u[q * d..(q + 1) * d].copy_from_slice(&h[(1 + s) * d..(2 + s) * d]); }
            let pu = room(&mut w.pu, sp.len() * ps);
            m.pu.mul(u, d, sp.len(), pu);
            m.gc.mul(h, d, 1, &mut gc);
            // what stands in front / behind: the slots, then "nothing" (a zero token: the bias)
            let u = room(&mut w.u, (sn + 1) * d);
            u[..sn * d].copy_from_slice(&h[d..(1 + sn) * d]);
            u[sn * d..].fill(0.0);
            let (fr, bh) = (room(&mut w.fr, (sn + 1) * fs), room(&mut w.bh, (sn + 1) * fs));
            m.fr.mul(u, d, sn + 1, fr);
            m.bh.mul(u, d, sn + 1, bh);
            let mut slot_at = vec![sn; nt + 1];
            for s in 0..sn { if cur_t[s] >= 0 { slot_at[cur_t[s] as usize] = s; } }
            slot_at[nt] = sn;
            let (mut best, mut second, mut to) = (f32::NEG_INFINITY, f32::NEG_INFINITY, (0usize, 0u32));
            let mut entries = 0;
            for (q, &p) in sp.iter().enumerate() {
                let ent: Vec<u32> = fit[p].iter().copied().filter(|&td| occ[td as usize / 4] < 0.5).collect();
                let mut ll = vec![0f32; ent.len()];
                for (ci, es) in ent.chunks(CHUNK).enumerate() {
                    let r = es.len();
                    let (gs, hs) = (m.gg.stride(), m.ph2.stride());
                    let g = room(&mut w.t, r * (GEO + 2));
                    for (row, &td) in g.chunks_exact_mut(GEO + 2).zip(es) {
                        row[..GEO].copy_from_slice(&c.geo[(p * nt * 4 + td as usize) * GEO..][..GEO]);
                        let nb = next[td as usize];
                        row[GEO] = if slot_at[nb[0]] < sn { 1.0 } else { 0.0 };
                        row[GEO + 1] = if slot_at[nb[1]] < sn { 1.0 } else { 0.0 };
                    }
                    let y = room(&mut w.y, r * gs);
                    m.gg.mul(g, GEO + 2, r, y);
                    let z = room(&mut w.z, r * dh);
                    for (i, &td) in es.iter().enumerate() {
                        let (j, dd, nb) = (td as usize / 4, td as usize % 4, next[td as usize]);
                        let (a, b, g) = (&pu[q * ps..][..dh], &tv[j * dh..][..dh], &y[i * gs..][..dh]);
                        let (dd, fa, fb, gc) = (&n.dd[dd * dh..][..dh], &fr[slot_at[nb[0]] * fs..][..dh], &bh[slot_at[nb[1]] * fs..][..dh], &gc[..dh]);
                        let zr = &mut z[i * dh..(i + 1) * dh];
                        // model.forward's sum order: ((((pu + tv) + gg) + dd) + (fr + bh)) + gc
                        for e in 0..dh { zr[e] = a[e] + b[e] + g[e] + dd[e] + (fa[e] + fb[e]) + gc[e]; }
                    }
                    let zl = room(&mut w.f, r * dh);
                    m.ph_ln.apply(z, r, zl);
                    nnk::gelu(zl);
                    let y = room(&mut w.y, r * hs);
                    m.ph2.mul(zl, dh, r, y);
                    nnk::gelu(y);
                    let z = room(&mut w.z, r * 16);
                    m.ph4.mul(y, hs, r, z);
                    for i in 0..r { ll[ci * CHUNK + i] = z[i * 16]; }
                }
                entries += ent.len();
                let (lm, lz) = nnk::log_norm(&ll);
                let lp = (plog[q] - pm) - pz;
                for (&td, &l) in ent.iter().zip(&ll) {
                    let v = lp + ((l - lm) - lz);
                    if v > best { second = best; best = v; to = (p, td); } else if v > second { second = v; }
                }
            }
            if let Some(s) = seen.as_deref_mut() { if s.steps == 0 || best - second < s.lead { s.lead = best - second; } s.best.push((best + 0.0).to_bits()); s.steps += 1; s.tokens += nn; s.entries += entries; }
            // ---- place it
            let s = f.fsl[to.0];
            let (t, dd) = ((to.1 / 4) as i32, (to.1 % 4) as i32);
            cur_t[s] = t;
            cur_d[s] = dd;
            let [a, b] = ends[to.1 as usize];
            occ[t as usize] += 1.0; into[a] += 1.0; back[b] += 1.0;
            slots.clear(); slots.push(s);
            tiles.clear(); tiles.push(t as usize);
            for x in [a, b] { if x < nt && !tiles.contains(&x) { tiles.push(x); } }
        }
        (cur_t, cur_d)
    }

    /// both decoders on one request's state: (the reference's layout, this one's, what it saw, seconds of each); None: no features
    #[allow(clippy::type_complexity)]
    pub fn check(&self, s: &Value) -> Option<((Vec<i32>, Vec<i32>), (Vec<i32>, Vec<i32>), Seen, [f64; 2])> {
        let f = self.tab.feats(s).ok()?;
        let c = self.ctx(&f);
        let t0 = std::time::Instant::now();
        let a = self.decode_rows(&c, &[(true, vec![0.5; f.fsl.len() * 2])]).pop()?;
        let t1 = std::time::Instant::now();
        let mut seen = Seen::default();
        let b = self.greedy(&c, Some(&mut seen));
        Some((a, b, seen, [(t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()]))
    }
}
