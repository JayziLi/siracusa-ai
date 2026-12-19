//! OPS15 v042, band_gain. Per-prep state belongs to the game, never to a worker.
use crate::game::{Game, Kind};
use crate::nprng::Pcg64;
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,sync::{Arc,OnceLock}};

pub const EFFECT: &str = "aceffect_band_97";
/// the core covenant the seat plays for: the covenant group it takes, the standing plan (crate::seat), the covenant the preference and
/// the command's features ask about, the record's `focus`. 叙拉古, or OPS15_MAIN in a process made for another one, which then needs
/// its own assets (prepare.py) and weights
pub fn main_bond()->&'static str {
    static M:OnceLock<String>=OnceLock::new();
    M.get_or_init(||std::env::var("OPS15_MAIN").ok().filter(|s|!s.is_empty()).unwrap_or_else(||"siracusaShip".into()))
}
#[derive(Deserialize, Clone)]
struct Linear { w: Vec<Vec<f32>>, b: Vec<f32> }
impl Linear {
    fn apply(&self, input:&[f32], tanh:bool) -> Vec<f32> {
        assert_eq!(self.w.len(),self.b.len());
        self.w.iter().zip(&self.b).map(|(row,&bias)|{
            assert_eq!(row.len(),input.len());
            let v = row.iter().zip(input).fold(bias,|a,(w,x)| a+w*x);
            if tanh {v.tanh()} else {v}
        }).collect()
    }
}
#[derive(Deserialize)]
struct Meta { golden:bool, tier:f64, bonds:Vec<String>, hot:Vec<usize> }
/// 御守之力's policy (scripts/ops15/gain_policy.py CommandPolicy): the weights, and the features of every piece that may be a
/// target, which belong to the data version and are shared by all weights
#[derive(Deserialize, Clone)]
pub struct Head { pub width:usize, #[serde(deserialize_with="shared")] pieces:Arc<HashMap<String,Meta>>, layers:[Linear;4] }
fn shared<'de,D:serde::Deserializer<'de>>(d:D) -> Result<Arc<HashMap<String,Meta>>,D::Error> { Deserialize::deserialize(d).map(Arc::new) }
/// the state dict's names of the four linear layers (the value layer is the trainer's only)
pub const LAYERS:[&str;4]=["encode.0","encode.2","actor.0","actor.2"];
impl Head {
    pub fn load(path:&str)->Head { serde_json::from_slice(&std::fs::read(path).unwrap_or_else(|e|panic!("{path}: {e}"))).unwrap_or_else(|e|panic!("{path}: {e}")) }
    /// the same pieces with other weights: (rows, columns, weight, bias) per layer, in LAYERS' order
    pub fn with(&self,layers:[(usize,usize,&[f32],&[f32]);4])->Result<Head,String> {
        for ((r,c,w,b),old) in layers.iter().zip(&self.layers) {
            if (*r,*c)!=(old.w.len(),old.w[0].len()) || w.len()!=r*c || b.len()!=*r {return Err(format!("command policy: a layer of {r} x {c}"));}
            if w.iter().chain(b.iter()).any(|x|!x.is_finite()) {return Err("command policy: a weight that is no number".into());}
        }
        Ok(Head{width:self.width,pieces:self.pieces.clone(),layers:layers.map(|(_,c,w,b)|Linear{w:w.chunks(c).map(|x|x.to_vec()).collect(),b:b.to_vec()})})
    }
    fn logits(&self,rows:&[Vec<f32>])->Vec<f32>{
        let [a,b,c,d]=&self.layers;
        let h:Vec<_>=rows.iter().map(|x| b.apply(&a.apply(x,true),true)).collect();
        let avg:Vec<f32>=(0..32).map(|i| h.iter().map(|v|v[i]).sum::<f32>() / h.len() as f32).collect();
        h.into_iter().map(|mut x| {x.extend_from_slice(&avg); d.apply(&c.apply(&x,true),false)[0]}).collect()
    }
}
/// the head of a process that plays one set of weights (OPS15_GAIN)
fn policy()-> &'static Head {
    static NET:OnceLock<Head>=OnceLock::new();
    NET.get_or_init(||Head::load(&std::env::var("OPS15_GAIN").expect("missing OPS15_GAIN")))
}
/// torch.log_softmax of one row
fn log_softmax(x:&[f32])->Vec<f32> {
    assert!(x.iter().all(|v|v.is_finite()));
    let m=x.iter().fold(f32::NEG_INFINITY,|a,&b|a.max(b));
    let s=(x.iter().map(|v|((v-m) as f64).exp()).sum::<f64>() as f32).ln();
    x.iter().map(|v|v-m-s).collect()
}
fn first_max<T:PartialOrd+Copy>(v:&[T])->usize { (1..v.len()).fold(0,|b,i|if v[i]>v[b]{i}else{b}) }
/// the last row is waiting: 0, else 1 + the target's row
fn index_of(row:usize,n:usize)->usize { if row+1==n{0}else{row+1} }
/// bandCommands.js commandView: the command can be used now (the caller has seen that the row is 御守之力's)
pub fn usable(g:&Game)->bool {
    g.command.as_ref().is_some_and(|c|c.current_effect_id.as_deref()==Some(EFFECT) && c.records.iter().any(|r|r.effect_id==EFFECT && r.used==0)) && g.funds>=0.
}
/// bandCommands.js useCommand on one of the row's targets: that piece's <获得时> traits once more; how many went off
pub fn use_on(g:&mut Game,uid:u32)->i64 {
    assert!(g.spend(0.));
    let st=g.command.as_mut().unwrap().records.iter_mut().find(|r|r.effect_id==EFFECT).unwrap();
    st.used+=1;
    st.total_used+=1;
    let n=g.trigger_garrisons(uid,"SERVER_GAIN",None);
    g.after_spend(0.,"command");
    g.recompute();
    n
}
/// one answer of the command policy, as gain_policy.py keeps it: the feature rows, the row taken, its log-probability
pub struct Asked { pub rows:Vec<Vec<f32>>, pub a:usize, pub lp:f32, pub r:i64, pub open:bool }
/// who answers: the weights, and for a training game the sampler and the list of answers
pub struct Asker<'a> { pub head:&'a Head, pub rng:Option<&'a mut Pcg64>, pub kept:Option<&'a mut Vec<Asked>> }
#[derive(Default)]
pub struct Prep { opened:bool, used:bool, pub trace:Vec<Value> }
impl Prep {
    /// the seat's autoPickCommands (bridge.mjs: at the prep's start, and in scheduleBotPrep's `ready` for a dice used since)
    pub fn auto_pick(&mut self,g:&mut Game) {
        for i in g.auto_pick_commands() {
            let t=&g.d.commands;
            self.trace.push(json!({"swap":t.rows[i].effect_id,"owner":t.bands[t.rows[i].band].id}));
        }
    }
    /// the chance to use the command, when the shopping starts and when it ends (`who`: the process's own weights when None)
    pub fn ask(&mut self,g:&mut Game,close:bool,who:Option<Asker>) {
        let who=who.unwrap_or_else(||Asker{head:policy(),rng:None,kept:None});
        if !crate::difftrace::on() || (!close && self.opened) {return self.decide(g,close,who);}
        let usable=usable(g);
        let targets=if usable {crate::difftrace::gain_targets(g)} else {vec![]};
        let had=self.trace.len();
        self.decide(g,close,who);
        let e=self.trace.get(had);
        let row=g.command_row();
        let cost=g.command.as_ref().and_then(|c|c.records.iter().find(|r|Some(r.effect_id.as_str())==c.current_effect_id.as_deref()).map(|r|r.current_cost));
        crate::difftrace::push(json!({"ev":"gain","r":g.round,"phase":if close {"close"} else {"open"},"usable":usable,"targets":targets,
            "band":row.map(|r|g.d.commands.bands[r.band].id.as_str()),"effect":row.map(|r|r.effect_id.as_str()),"cost":cost,
            "asked":e.is_some(),"used":e.is_some_and(|e|e["used"]==true),"target":e.map(|e|e["target"].clone())}));
    }
    fn decide(&mut self,g:&mut Game,close:bool,who:Asker) {
        if self.used || (!close && self.opened) || g.band_id.as_deref()!=Some("band_gain"){return;}
        let c=g.command.as_ref().expect("missing band command");
        if c.current_effect_id.as_deref()!=Some(EFFECT) {assert!(c.swapped);return;}
        let rec=c.records.iter().find(|r| r.effect_id==EFFECT).unwrap();
        assert_eq!((rec.current_cost,rec.round),(0.0,g.round));
        if rec.used!=0 || g.funds<0.0 {return;}
        let targets:Vec<_>=g.board.v.iter().map(|(_,p)|(p,true)).chain(g.hand.iter().flatten().map(|p|(p,false)))
            .filter(|(p,_)|p.kind==Kind::Chess && g.has_event(p.id,"SERVER_GAIN"))
            .map(|(p,field)|(p.uid,g.d.ch(p.id).id.clone(),field)).collect();
        if targets.is_empty(){return;}
        self.opened=true;
        let net=who.head;
        let main=main_bond();
        let active:Vec<_>=g.bonds.iter().enumerate().filter_map(|(i,x)|x.as_ref().filter(|s|s.active).map(|_|g.d.bond(i as _).id.as_str())).collect();
        let layers:HashMap<_,_>=g.layers.iter().map(|&(b,v)|(g.d.bond(b).id.as_str(),v)).collect();
        let count=|k:&str|*layers.get(k).unwrap_or(&0.);
        let mut base=vec![0f32;net.width];
        base[..7].copy_from_slice(&[(g.round as f64/15.)as f32,(!close) as u8 as f32,(g.shop.level as f64/5.)as f32,
            (g.funds/20.)as f32,(g.lp/20.)as f32,active.contains(&main)as u8 as f32,(count(main)/150.)as f32]);
        let mut rows=vec![base;targets.len()+1];
        rows.last_mut().unwrap()[7]=1.;
        for (x,(_,id,field)) in rows.iter_mut().zip(&targets) {
            let m=&net.pieces[id];
            x[8..14].copy_from_slice(&[*field as u8 as f32,m.golden as u8 as f32,(m.tier/6.)as f32,
                m.bonds.iter().any(|b|b==main)as u8 as f32,(m.bonds.iter().filter(|b|active.contains(&b.as_str())).count()as f64/3.)as f32,
                (m.bonds.iter().map(|b|count(b)).sum::<f64>()/300.)as f32]);
            for &i in &m.hot {x[i]=1.;}
        }
        let raw=net.logits(&rows);
        let scores=log_softmax(&raw);
        let row=match who.rng {
            None=>first_max(&scores),
            Some(r)=>first_max(&scores.iter().map(|&s|s as f64+r.gumbel()).collect::<Vec<_>>()),
        };
        let row=crate::difftrace::script_command(g.seed,rows.len()).unwrap_or(row);
        let index=index_of(row,rows.len());
        let mut ev=json!({"phase":if close {"close"} else {"open"},"index":index,"choices":targets.len(),"used":index!=0});
        if std::env::var_os("OPS15_AUDIT").is_some() {
            ev["observation"]=json!({"r":g.round,"phase":ev["phase"],"active":active,"layers":layers,"lp":g.lp,"level":g.shop.level,
                "funds":g.funds,"targets":targets.iter().map(|(u,k,f)|json!({"uid":u,"id":k,"field":f})).collect::<Vec<_>>()});
            ev["scores"]=json!(raw);
        }
        if index!=0 {
            let (uid,id,_)=&targets[index-1];
            self.used=true;
            ev["target"]=json!(id);
            ev["triggers"]=json!(use_on(g,*uid));
        }
        self.trace.push(ev);
        if let Some(k)=who.kept {k.push(Asked{rows,a:row,lp:scores[row],r:g.round,open:!close});}
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn action(x:&[f32])->usize {index_of(first_max(&log_softmax(x)),x.len())}
    #[test] fn wait_last_and_first_tie() {
        assert_eq!(action(&[1.,2.,3.]),0);
        assert_eq!(action(&[1.,1.,1.]),1);
        assert_eq!(action(&[0.,4.,4.]),2);
    }
    #[test] #[should_panic] fn reject_nonfinite(){action(&[1.,f32::NAN]);}
    #[test] fn log_softmax_sums_to_one() {
        let y=log_softmax(&[0.3,-2.,7.5,7.5]);
        assert!((y.iter().map(|v|v.exp()).sum::<f32>()-1.).abs()<1e-6);
        assert_eq!(y[2].to_bits(),y[3].to_bits());
    }
}
