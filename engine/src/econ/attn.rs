//! The economy net in process: the forward of stronghold-rl econ/full/attn/model.py AttnNet (exported by attn/export.py) — token
//! embeddings → pre-norm transformer → value and candidate logits — on the packed kernels of econ/nnk.rs.
//!
//! Weights: `<net>` (f32 LE) + `<net>.json` {"kind": "attn", config, "tensors": [[name, shape], …]}. Every int column goes
//! through the spec's `off` table (embedding row = off[type][column] + value; −1 = the net does not read the column): a net
//! exported before a section existed — 'hcboss' (global column 5), 'stage' (global column 6, SH_MAP_FEAT) — ignores that column,
//! and the float columns it never trained on are zeroed by attn/zero_inputs.py.
//!
//! Against the plain implementation (econ/attn_plain.rs, `sh_env net-check`) and PyTorch (`sh_env attn-check`) the logits agree
//! to float32 rounding. What is done once instead of per decision: a token type reads only its own 32 columns of `fproj`, and
//! the candidate's card / target / item terms (la · ch(a), lb · ch(b), li · it(i)) are tables over the embedding rows.
use super::cands::Cand;
use super::nnk::{self, room, EncLayer, EncWork, Mat, Norm, Rows};
use super::tokens::{Toks, TF, TI};
use serde_json::Value;

const NTYPE: usize = 5;

pub struct AttnNet {
    pub d: usize, pub heads: usize, pub dyn_w: usize,
    emb: Vec<f32>, temb: Vec<f32>, fproj: Vec<Mat>, off: [[i32; TI]; NTYPE],
    /// la · ch(a), lb · ch(b), li · it(i) by vocab value (row 0: none)
    ta: Vec<f32>, tb: Vec<f32>, tc: Vec<f32>,
    layers: Vec<EncLayer>, ln: Norm, v1: Mat, v2: Mat,
    ctemb: Vec<f32>, yemb: Vec<f32>, ldyn: Mat, q1: Mat, q2: Mat, qln: Norm,
    /// the cross-attention's query projection; its key and value projections side by side
    xq: Mat, xkv: Mat, xout: Mat,
    oln: Norm, o1: Mat, o2: Mat,
    /// the same net on the graphics card (OPS15_GPU=1)
    gpu: Option<crate::gpu::EconomyNet>,
}

/// name → (shape, its floats' range) of a spec's tensors, which lie one behind the other in spec order
pub type Tensors = std::collections::HashMap<String, (Vec<usize>, std::ops::Range<usize>)>;
pub fn tensors_of(path: &str, spec: &Value, f: &[f32]) -> Result<Tensors, String> {
    if let Some(i) = f.iter().position(|x| !x.is_finite()) { return Err(format!("{}: weight {} is {}", path, i, f[i])); }
    let mut at = 0usize;
    let mut ts = Tensors::default();
    for t in spec["tensors"].as_array().ok_or("attn spec: no tensors")? {
        let name = t[0].as_str().ok_or("attn spec: a tensor without a name")?.to_string();
        let shape: Vec<usize> = t[1].as_array().ok_or("attn spec: a tensor without a shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let n: usize = shape.iter().product::<usize>().max(1);
        if at + n > f.len() { return Err(format!("{}: too short for {}", path, name)); }
        ts.insert(name, (shape, at..at + n));
        at += n;
    }
    if at != f.len() { return Err(format!("{}: {} floats, the spec has {}", path, f.len(), at)); }
    Ok(ts)
}

#[derive(Default)]
pub struct AttnWork { x: Vec<f32>, c: Vec<f32>, z: Vec<f32>, f: Vec<f32>, h: Vec<f32>, q: Vec<f32>, dy: Vec<f32>, e: EncWork }

impl AttnNet {
    pub fn is_attn(path: &str) -> bool {
        std::fs::read_to_string(format!("{}.json", path)).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).map(|v| v["kind"] == "attn").unwrap_or(false)
    }
    pub fn load(path: &str) -> AttnNet { AttnNet::read(path).unwrap_or_else(|e| panic!("{}", e)) }
    pub fn read(path: &str) -> Result<AttnNet, String> {
        let spec = std::fs::read_to_string(format!("{}.json", path)).map_err(|e| format!("{}.json: {}", path, e))?;
        let spec: Value = serde_json::from_str(&spec).map_err(|e| format!("{}.json: {}", path, e))?;
        if spec["kind"] != "attn" { return Err(format!("{}.json: not an attention net", path)); }
        let buf = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
        if buf.len() % 4 != 0 { return Err(format!("{}: {} bytes are no float32 array", path, buf.len())); }
        let f: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        AttnNet::from_parts(path, &spec, &f, &tensors_of(path, &spec, &f)?)
    }
    /// the net of a spec and its tensors in memory (`tensors_of`); `path` names it in the messages
    pub fn from_parts(path: &str, spec: &Value, f: &[f32], ts: &Tensors) -> Result<AttnNet, String> {
        if spec["kind"] != "attn" { return Err(format!("{}: not an attention net", path)); }
        for need in ["emb.weight", "temb.weight", "fproj.weight", "xattn.in_proj_weight", "out.3.weight"] { if !ts.contains_key(need) { return Err(format!("{}: no tensor {}", path, need)); } }
        let g = |n: &str| -> (&[usize], &[f32]) { let (s, r) = ts.get(n).unwrap_or_else(|| panic!("attn net: no tensor {}", n)); (s, &f[r.clone()]) };
        let bias = |n: &str| ts.get(&format!("{}.bias", n)).map(|x| &f[x.1.clone()]);
        let lin = |n: &str| { let (s, w) = g(&format!("{}.weight", n)); Mat::new(w, s[0], s[1], bias(n)) };
        let ln = |n: &str| Norm::new(g(&format!("{}.weight", n)).1, g(&format!("{}.bias", n)).1);
        let u = |k: &str| spec[k].as_u64().unwrap_or_else(|| panic!("attn spec: no {}", k)) as usize;
        let (d, heads, nl) = (u("d"), u("heads"), u("layers"));
        assert!(d % 16 == 0 && d % heads == 0 && d / heads % 16 == 0, "attn net: width {} in {} heads", d, heads);
        let mut off = [[-1i32; TI]; NTYPE];
        for (t, row) in spec["off"].as_array().unwrap().iter().enumerate() { for (c, x) in row.as_array().unwrap().iter().enumerate() { off[t][c] = x.as_i64().unwrap() as i32; } }
        let layers = (0..nl).map(|l| {
            let p = format!("enc.layers.{}", l);
            EncLayer { ln1: ln(&format!("{}.norm1", p)), qkv: Mat::new(g(&format!("{}.self_attn.in_proj_weight", p)).1, 3 * d, d, Some(g(&format!("{}.self_attn.in_proj_bias", p)).1)),
                out: lin(&format!("{}.self_attn.out_proj", p)), ln2: ln(&format!("{}.norm2", p)), f1: lin(&format!("{}.linear1", p)), f2: lin(&format!("{}.linear2", p)) }
        }).collect();
        let emb = g("emb.weight").1.to_vec();
        // a linear layer of a candidate's embedding, for every value of the vocab section that starts at `sec`
        let table = |m: Mat, sec: usize| -> Vec<f32> {
            let rows = emb.len() / d - sec;
            let mut e = emb[sec * d..].to_vec();
            e[..d].fill(0.0);
            let mut y = vec![0f32; rows * d];
            assert_eq!((m.i, m.o), (d, d));
            m.mul(&e, d, rows, &mut y);
            y
        };
        let (cs, is) = (u("chess_off"), u("item_off"));
        let (fs, fw) = g("fproj.weight");
        assert_eq!(fs, [d, NTYPE * TF], "attn net: fproj");
        let (xw, xb) = (g("xattn.in_proj_weight").1, g("xattn.in_proj_bias").1);
        let mut net = AttnNet {
            d, heads, dyn_w: u("dyn"),
            ta: table(lin("la"), cs), tb: table(lin("lb"), cs), tc: table(lin("li"), is),
            temb: g("temb.weight").1.to_vec(), fproj: (0..NTYPE).map(|t| Mat::cols(fw, d, NTYPE * TF, t * TF..(t + 1) * TF, bias("fproj"))).collect(), off,
            layers, ln: ln("ln"), v1: lin("vhead.0"), v2: lin("vhead.2"),
            ctemb: g("ctemb.weight").1.to_vec(), yemb: g("yemb.weight").1.to_vec(), ldyn: lin("ldyn"), q1: lin("qmlp.0"), q2: lin("qmlp.2"), qln: ln("qln"),
            xq: Mat::new(&xw[..d * d], d, d, Some(&xb[..d])), xkv: Mat::new(&xw[d * d..], 2 * d, d, Some(&xb[d..])), xout: lin("xattn.out_proj"),
            oln: ln("out.0"), o1: lin("out.1"), o2: lin("out.3"), emb, gpu: None,
        };
        if let Some(c) = crate::gpu::card() { net.gpu = Some(net.upload(c)?); }
        Ok(net)
    }
    fn upload(&self, c: &'static crate::gpu::Card) -> Result<crate::gpu::EconomyNet, String> {
        use crate::gpu::{Blob, Economy, EconomyNet, ECONOMY};
        let mine = [self.d, self.heads, self.layers.len(), self.dyn_w];
        if mine != ECONOMY { return Err(format!("the card's kernel is for an economy net of width, heads, layers, dyn {:?}, not {:?}", ECONOMY, mine)); }
        let mut b = Blob::new(c, std::mem::size_of::<Economy>(), 8 << 20)?;
        let h = Economy {
            emb: b.put(&self.emb), temb: b.put(&self.temb), ta: b.put(&self.ta), tb: b.put(&self.tb), tc: b.put(&self.tc), ctemb: b.put(&self.ctemb), yemb: b.put(&self.yemb),
            fproj: std::array::from_fn(|i| b.mat(&self.fproj[i])), layers: std::array::from_fn(|i| b.layer(&self.layers[i])), ln: b.norm(&self.ln),
            v1: b.mat(&self.v1), v2: b.mat(&self.v2), ldyn: b.mat(&self.ldyn), q1: b.mat(&self.q1), q2: b.mat(&self.q2), qln: b.norm(&self.qln),
            xq: b.mat(&self.xq), xkv: b.mat(&self.xkv), xout: b.mat(&self.xout), oln: b.norm(&self.oln), o1: b.mat(&self.o1), o2: b.mat(&self.o2),
        };
        EconomyNet::new(b, &h, self.off)
    }

    /// (candidate logits, value) for one decision: its tokens (ids `ti` n × TI, features `tf` n × TF, pointers per
    /// candidate) and candidates
    pub fn forward(&self, w: &mut AttnWork, ti: &[i16], tf: &[f32], ptr: &[[i16; 2]], cands: &[Cand]) -> (Vec<f32>, f32) {
        let d = self.d;
        let n = ti.len() / TI;
        let row = |t: &'_ [f32], r: usize| -> std::ops::Range<usize> { debug_assert!((r + 1) * d <= t.len()); r * d..(r + 1) * d };
        let ty = |t: usize| (ti[t * TI] as usize).min(NTYPE - 1);
        // ---- token embeddings, then the float features through the type's columns of fproj (runs of one type together)
        let x = room(&mut w.x, n * d);
        for t in 0..n {
            let xr = &mut x[t * d..(t + 1) * d];
            let k = ty(t);
            xr.copy_from_slice(&self.temb[row(&self.temb, k)]);
            for c in 0..TI {
                let (o, v) = (self.off[k][c], ti[t * TI + c]);
                if o >= 0 && v > 0 { nnk::add(xr, &self.emb[row(&self.emb, (o + v as i32) as usize)]); }
            }
        }
        let z = room(&mut w.z, n * d);
        let f = room(&mut w.f, n * TF);
        nnk::symlog16(&tf[..n * TF], f);
        let mut t = 0;
        while t < n {
            let mut e = t + 1;
            while e < n && ty(e) == ty(t) { e += 1; }
            self.fproj[ty(t)].mul(&f[t * TF..e * TF], TF, e - t, &mut z[t * d..e * d]);
            t = e;
        }
        nnk::add(x, z);
        // ---- encoder (pre-norm)
        for l in &self.layers { l.run(x, n, d, self.heads, nnk::gelu, None, &mut w.e); }
        let h = room(&mut w.h, n * d);
        self.ln.apply(x, n, h);
        // ---- value: global ⊕ mean of the units ⊕ units / 10
        let mut vin = vec![0f32; 2 * d + 1];
        vin[..d].copy_from_slice(&h[..d]);
        let mut units = 0usize;
        for t in 0..n { if ti[t * TI] == 1 { nnk::add(&mut vin[d..2 * d], &h[t * d..(t + 1) * d]); units += 1; } }
        if units > 0 { for v in vin[d..2 * d].iter_mut() { *v /= units as f32; } }
        vin[2 * d] = units as f32 / 10.0;
        let f = room(&mut w.f, self.v1.stride());
        self.v1.mul(&vin, 2 * d + 1, 1, f);
        nnk::gelu(f);
        let mut vo = [0f32; 16];
        self.v2.mul(f, self.v1.stride(), 1, &mut vo);
        let value = vo[0];
        // ---- candidates
        let kc = cands.len();
        if kc == 0 { return (vec![], value); }
        let dw = self.dyn_w;
        let dy = room(&mut w.dy, kc * dw);
        for (j, c) in cands.iter().enumerate() { nnk::symlog16(&c.dy[..dw], &mut dy[j * dw..(j + 1) * dw]); }
        let z = room(&mut w.z, kc * d);
        self.ldyn.mul(dy, dw, kc, z);
        let p = room(&mut w.e.p, kc * 4 * d);
        for (j, c) in cands.iter().enumerate() {
            let r = &mut p[j * 4 * d..(j + 1) * 4 * d];
            let (ra, rb, rc) = (&self.ta[row(&self.ta, c.a as usize)], &self.tb[row(&self.tb, c.b as usize)], &self.tc[row(&self.tc, c.i as usize)]);
            let (rd, rt, ry) = (&z[j * d..(j + 1) * d], &self.ctemb[row(&self.ctemb, c.t as usize)], &self.yemb[row(&self.yemb, c.y as usize)]);
            for k in 0..d { r[k] = ra[k] + rb[k] + rc[k] + rd[k] + rt[k] + ry[k]; }
            for (s, q) in ptr[j].iter().enumerate() {
                let to = &mut r[(1 + s) * d..(2 + s) * d];
                if *q >= 0 { to.copy_from_slice(&h[*q as usize * d..(*q as usize + 1) * d]); } else { to.fill(0.0); }
            }
            r[3 * d..].copy_from_slice(&h[..d]);
        }
        let fw = self.q1.stride();
        let f = room(&mut w.f, kc * fw);
        self.q1.mul(p, 4 * d, kc, f);
        nnk::gelu(f);
        self.q2.mul(f, fw, kc, z);
        let q = room(&mut w.q, kc * d);
        self.qln.apply(z, kc, q);
        // cross-attention: queries from the candidates, keys / values from the tokens
        self.xq.mul(q, d, kc, z);
        let p = room(&mut w.e.p, n * 2 * d);
        self.xkv.mul(h, d, n, p);
        let c = room(&mut w.c, kc * d);
        nnk::mha(Rows { p: z, stride: d }, Rows { p, stride: 2 * d }, Rows { p: &p[d..], stride: 2 * d }, kc, n, d, self.heads, c, &mut w.e.m);
        self.xout.mul(c, d, kc, z);
        nnk::add(q, z);
        self.oln.apply(q, kc, z);
        let fw = self.o1.stride();
        let f = room(&mut w.f, kc * fw);
        self.o1.mul(z, d, kc, f);
        nnk::gelu(f);
        let o = room(&mut w.c, kc * self.o2.stride());
        self.o2.mul(f, fw, kc, o);
        ((0..kc).map(|j| o[j * self.o2.stride()]).collect(), value)
    }
}

/// forward on an SH_TOK token set (crate::econ::tokens::Toks), on the card if the net is there and the request fits
pub fn forward_toks(net: &AttnNet, w: &mut AttnWork, tk: &Toks, cands: &[Cand]) -> (Vec<f32>, f32) {
    if let Some(r) = net.gpu.as_ref().and_then(|g| g.forward(tk, cands)) { return r; }
    on_cpu(net, w, tk, cands)
}
pub fn on_cpu(net: &AttnNet, w: &mut AttnWork, tk: &Toks, cands: &[Cand]) -> (Vec<f32>, f32) { net.forward(w, &tk.i, &tk.f, &tk.ptr, cands) }
