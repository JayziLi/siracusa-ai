//! The economy env's static tables: cycle_dps2.json (TAB), zones.json (ZJ), full/vocab.json.
use crate::data::Data;
use serde_json::Value;
use crate::data::{CId, Map};


#[derive(Clone, Debug, Default)]
pub struct AspdCurve { pub levels: Vec<f64>, pub dps: Option<Vec<f64>>, pub aps: Option<Vec<f64>> }
#[derive(Clone, Debug, Default)]
pub struct OpTab {
    pub aps: f64,
    pub sps: f64,
    pub t: Map<String, Vec<f64>>,
    pub weak: Map<String, Vec<f64>>,
    pub aspd: Option<AspdCurve>,
    pub has: bool,
}
pub struct Vocab {
    pub chess: Vec<String>,
    pub items: Vec<String>,
    pub chess_static: Vec<Vec<f64>>,
    pub item_static: Vec<Vec<f64>>,
    pub cs: usize,
    pub is: usize,
    /// data chess id → vocab index (1-based, 0 = none)
    pub chess_idx: Vec<u16>,
    pub item_idx: Vec<u16>,
    /// another version's vocab: `hslot[idx]`, each kept operator's V3_1 slot of the 64-slot board hash (encodeExtra);
    /// None (V3_1): idx % 64
    pub hslot: Option<Vec<usize>>,
}
pub struct Tabs {
    pub mults: Vec<f64>,
    pub pairs: Vec<String>,
    pub ops: Map<String, OpTab>,
    pub zones: Value,
    pub vocab: Vocab,
    /// lg(t0) per pair and operator; NaN: a 自选 slot, whose key depends on the seat's pick
    lg0: Vec<Vec<f64>>,
}
fn arr(v: &Value) -> Vec<f64> { v.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()).unwrap_or_default() }
fn read(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(crate::version::econ_path(f)).unwrap()).unwrap() }

impl Tabs {
    pub fn load(d: &Data) -> Tabs {
        let t = read("cycle_dps2.json");
        let mut ops: Map<String, OpTab> = Map::default();
        for (k, o) in t["ops"].as_object().unwrap() {
            let mut op = OpTab { has: true, aps: o.get("aps").and_then(|x| x.as_f64()).unwrap_or(0.0), sps: o.get("sps").and_then(|x| x.as_f64()).unwrap_or(0.0), ..Default::default() };
            if let Some(tt) = o.get("t").and_then(|x| x.as_object()) { for (p, v) in tt { op.t.insert(p.clone(), arr(v)); } }
            if let Some(tt) = o.get("weak").and_then(|x| x.as_object()) { for (p, v) in tt { op.weak.insert(p.clone(), arr(v)); } }
            if let Some(a) = o.get("aspd").filter(|x| x.is_object()) {
                op.aspd = Some(AspdCurve { levels: arr(&a["levels"]), dps: a.get("dps").filter(|x| x.is_array()).map(arr), aps: a.get("aps").filter(|x| x.is_array()).map(arr) });
            }
            ops.insert(k.clone(), op);
        }
        let zones = read("zones.json");
        let v = read("full/vocab.json");
        let chess: Vec<String> = v["chess"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let items: Vec<String> = v["items"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let mut chess_idx = vec![0u16; d.chess.len()];
        for (i, id) in chess.iter().enumerate() { if let Some(c) = d.cid(id) { chess_idx[c as usize] = (i + 1) as u16; } }
        let mut item_idx = vec![0u16; d.items.len()];
        for (i, id) in items.iter().enumerate() { if let Some(c) = d.iid(id) { item_idx[c as usize] = (i + 1) as u16; } }
        let vocab = Vocab {
            chess_static: v["chessStatic"].as_array().unwrap().iter().map(arr).collect(),
            item_static: v["itemStatic"].as_array().unwrap().iter().map(arr).collect(),
            cs: v["CS"].as_u64().unwrap() as usize, is: v["IS"].as_u64().unwrap() as usize,
            chess, items, chess_idx, item_idx,
            hslot: v.get("hslot").and_then(|x| x.as_array()).map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect()),
        };
        let mut s = Tabs { mults: arr(&t["mults"]), pairs: t["pairs"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect(), ops, zones, vocab, lg0: vec![] };
        s.lg0 = s.pairs.iter().map(|p| d.chess.iter().map(|c| if c.is_diy || c.id.contains("_diy") { f64::NAN } else { super::cands::lg(s.t0(&c.id, p)) }).collect()).collect();
        s
    }
    /// lg(t0) of an operator for the pair of that place; None: look it up by its key
    #[inline]
    pub fn lg0(&self, pair: usize, c: CId) -> Option<f64> { self.lg0.get(pair).map(|r| r[c as usize]).filter(|x| !x.is_nan()) }
    /// TAB.ops[id]?.t?.[pair]?.[0] || 0
    pub fn t0(&self, id: &str, pair: &str) -> f64 { self.ops.get(id).and_then(|o| o.t.get(pair)).and_then(|r| r.first()).copied().filter(|x| *x != 0.0 && !x.is_nan()).unwrap_or(0.0) }
}
