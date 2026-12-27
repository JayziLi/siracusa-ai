//! The action preference of scripts/ops15/arena.py (`Player.game`, `preference`, `mentor_prior`): state-dependent terms added to the
//! network's scores. The caller gives the coefficients; nothing is selected here.
use crate::{game::{Game,Kind,Loc},econ::cands::{Act,Cand}};
use std::sync::OnceLock;
use serde::Deserialize;

/// what does not depend on the coefficients: 叙拉古's ten operators in arena.py's order, the other core covenants
#[derive(Deserialize, Clone)]
struct Static { family:[String;10], rivals:Vec<String> }
/// The coefficients `p` in one of the lengths arena.py takes:
/// 1: that times AlphaArk's SH_CORE_BIAS table; 12: the covenant's terms; 22: and one per operator; 189: and the mentor's tempo
#[derive(Clone)]
pub struct Prior { p:Vec<f64>, st:Static }
impl Prior {
    pub fn new(p:&[f64])->Result<Prior,String> {
        static ST:OnceLock<Static>=OnceLock::new();
        if !matches!(p.len(),1|12|22|189) || p.iter().any(|x|!x.is_finite()) {return Err(format!("a preference of {} coefficients",p.len()));}
        let st=ST.get_or_init(||serde_json::from_slice(&std::fs::read(std::env::var("OPS15_PRIOR").expect("OPS15_PRIOR required")).unwrap()).unwrap());
        Ok(Prior{p:p.to_vec(),st:st.clone()})
    }
    /// the coefficients of the OPS15_PRIOR file (a process that plays one set of them)
    fn from_env()->&'static Prior {
        static P:OnceLock<Prior>=OnceLock::new();
        P.get_or_init(||{
            #[derive(Deserialize)] struct File { params:Vec<f64> }
            let f:File=serde_json::from_slice(&std::fs::read(std::env::var("OPS15_PRIOR").expect("OPS15_PRIOR required")).unwrap()).unwrap();
            Prior::new(&f.params).unwrap()
        })
    }
}
pub fn valid(g:&Game,c:&Cand)->bool{
    match c.act {
        Act::Link(..)=>false,
        Act::Offer(i)=>i<3,
        Act::Equip(i,t)=>{
            let Some(it)=g.hand.iter().chain(&g.temp).flatten().filter(|p|p.kind==Kind::Item).take(5).find(|p|p.uid==i) else {return false};
            !(g.d.it(g.d.it(it.id).base).id=="chess_item_5_04_e_a" && g.piece(t).is_some_and(|p|g.d.ch(p.id).is_golden))
        }
        _=>true
    }
}
/// `s[j]+=w` of a float32 array and a Python float: the term is rounded first (numpy 2)
fn add(s:&mut f32,w:f64) {*s+=w as f32;}
pub fn prior(g:&Game,cands:&[Cand],scores:&mut [f32],with:Option<&Prior>) {
    let cfg=with.unwrap_or_else(||Prior::from_env());
    let p=&cfg.p[..];
    let d=g.d;
    let sir=d.bid(crate::gain::main_bond()).expect("the seat's main covenant");
    // arena.py reads the covenants of the static chess table, where a 自选 slot has none: d.ch would give the brought
    // operator's own (first seen in 190180066 r12, where an own pick made 炎 a threat for this side only)
    let bonds=|id:crate::data::CId|&d.chess[id as usize].bonds;
    // the operator a candidate is about: (arena.py's action code, the operator, on the board)
    let about=|act:&Act|->Option<(u8,crate::data::CId,bool)> {
        match *act {
            Act::Buy(i)=>g.shop.slots[i].as_ref().filter(|s|s.kind==Kind::Chess).map(|s|(0,s.id,false)),
            Act::Offer(i)=>Some(&g.offers[0].slots[i]).filter(|s|s.kind==Kind::Chess).map(|s|(5,s.id,false)),
            Act::Sell(u)|Act::Bench(u)|Act::Field(u)=>{
                let s=g.piece(u).filter(|s|s.kind==Kind::Chess)?;
                let a=match act {Act::Sell(_)=>1,Act::Bench(_)=>12,_=>11};
                Some((a,s.id,matches!(g.find(u),Some(Loc::Board(_)))))
            }
            _=>None
        }
    };
    if p.len()==1 {
        for (cand,score) in cands.iter().zip(scores) {
            let Some((a,id,_))=about(&cand.act) else {continue};
            // OPS15_PRIOR_ON=diy (tests of the 自选 pieces, vic/compare.py --on diy): the brought operators in the covenant's place
            static DIY:OnceLock<bool>=OnceLock::new();
            let on=if *DIY.get_or_init(||std::env::var("OPS15_PRIOR_ON").is_ok_and(|v|v=="diy")) {d.chess[id as usize].is_diy} else {bonds(d.base_chess(id)).contains(&sir)};
            if on {add(score,match a {1=>-1.,11=>0.5,12=>0.,_=>1.}*p[0]);}
        }
        return;
    }
    let places=d.places(&cfg.st.family);
    let family=|id:crate::data::CId|match places {
        Some(t) if !d.chess[id as usize].is_diy=>Some(t[id as usize] as usize).filter(|&i|i<255),
        _=>cfg.st.family.iter().position(|k|k==&d.ch(id).id),
    };
    // operator, how many of it, how many on the board
    let mut all:Vec<(crate::data::CId,usize,usize)>=Vec::with_capacity(24);
    let mut elite=Vec::new();
    let mut count=|p:&crate::game::Piece,on:usize| {
        if p.kind!=Kind::Chess {return;}
        let id=d.base_chess(p.id);
        match all.iter_mut().find(|x|x.0==id) {Some(x)=>{x.1+=1;x.2+=on;},None=>all.push((id,1,on))}
        if d.ch(p.id).is_golden {elite.push(id);}
    };
    for (_,p) in &g.board.v {count(p,1);}
    for p in g.hand.iter().chain(&g.temp).flatten() {count(p,0);}
    let have_of=|a:crate::data::CId|all.iter().find(|x|x.0==a).map(|x|(x.1,x.2)).unwrap_or((0,0));
    if p.len()>22 {
        // mentor_prior: the round's shop level and how often the mentor fielded each of the ten
        let (force,tempo)=(p[22],p[23]);
        let row=&p[24+(g.round as usize-1)*11..][..11];
        for (cand,score) in cands.iter().zip(scores.iter_mut()) {
            if cand.act==Act::Level && (g.shop.level as f64)<row[0] {add(score,tempo);}
            let Some((act,id,_))=about(&cand.act) else {continue};
            let a=d.base_chess(id);
            let w=force*family(a).map(|i|row[1+i]).unwrap_or(0.);
            let (h,b)=have_of(a);
            match act {
                0|5 if !elite.contains(&a)=>add(score,w*if h==0 {1.}else if h==2 {0.48}else{0.22}),
                11 if b==0=>add(score,0.82*w),
                1 if h==1=>*score-=(0.67*w) as f32,
                12 if b==1=>*score-=(0.37*w) as f32,
                _=>{}
            }
        }
    }
    let strength=((g.round as f64-p[6]+1.)/p[7].max(1.)).clamp(0.,1.);
    if strength==0. {return;}
    let field=all.iter().filter(|x|x.2>0 && family(x.0).is_some()).count();
    let have=all.iter().filter(|x|family(x.0).is_some()).count();
    let reserve=field!=have && field<3 && all.iter().map(|x|x.2).sum::<usize>()>=g.deploy_cap() as usize;
    let pressure=((g.round-11)as f64/3.).max(0.)*p[8];
    let layer=|b:u8|g.bonds[b as usize].as_ref().map(|x|x.layers)
        .or_else(||g.layers.iter().find(|x|x.0==b).map(|x|x.1)).unwrap_or(0.);
    let ours=layer(sir);
    let mut threat=Vec::new();
    let mut competing=Vec::new();
    for k in &cfg.st.rivals {
        let Some(b)=d.bid(k) else {continue;};
        let count=all.iter().filter(|x|x.2>0 && bonds(x.0).contains(&b)).count();
        if count>=2 && layer(b)>=ours {threat.push(b);}
        if count>=3 && layer(b)>ours {competing.push(b);}
    }
    for (cand,score) in cands.iter().zip(scores) {
        if cand.act==Act::Level {add(score,p[11]*strength);continue;}
        let Some((act,id,on))=about(&cand.act) else {continue};
        let a=d.base_chess(id);
        let (h,b)=have_of(a);
        let rival=bonds(a).iter().any(|k|threat.contains(k));
        let mut w=0.;
        if let Some(i)=family(a) {
            let unit=p.get(12+i).copied().unwrap_or(0.);
            match act {
                0|5=>if h==0 {w=if have<3 {p[0]+pressure+unit}else{p[5]+unit}} else if !elite.contains(&a){w=p[4]+0.33*unit;},
                11 if b==0=>w=if field<3 {p[2]+pressure+unit}else{p[5]+unit},
                1|12 if (act==1 && h==1 && have<=3)||(on && b==1 && field<=3)=>w=-(p[1]+pressure+unit),
                _=>{}
            }
            if matches!(act,0|5|11)&&b==0&&rival {w-=p[9]*0.48;}
        } else if matches!(act,1|12)&&on {
            if reserve {w+=if act==12 {p[3]+pressure*0.4}else{p[10]};}
            if b==1 && bonds(a).iter().any(|k|competing.contains(k)) {w+=p[9]*if act==12 {1.}else{0.76};}
        } else if act==11 && b==0 && rival {w-=p[9];}
        else if matches!(act,0|5)&&h==0 && rival {w-=0.32*p[9];}
        add(score,strength*w);
    }
}
