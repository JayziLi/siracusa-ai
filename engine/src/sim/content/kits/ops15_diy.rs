//! The v042 default bot stock uses S1 without an optional module. Never pick a
//! different skill for a missing kit. Validate the form before installing it.
use super::{allies_for, give_sp, module_bb, num, rec_bb, selected_skill_id, skill_rec, stat_buff, talent_bb, up};
use super::batch_b::{force_attack, install_aura_fn};
use super::batch_d::{grid_v, mods5, on5, on_default_skill, t5::add_ammo, while_on};
use crate::sim::{Battle, attack::{DmgOpts,HealOpts}, content::{Kit,ProfileOv},
    hooks::{Ctx,Owner,SchedRef}, queries::TargetRule, skills::{SkillCtx,SkillSpec,Targeting},
    status::StatusOpts, unit::*};
use std::{cell::{Cell,RefCell},rc::Rc,collections::HashSet};
use serde_json::{Value,json};
fn parts(b:&Battle,u:UId,id:&str)->(Value,Value,Value,Value) {
    assert_eq!(selected_skill_id(b,u).as_deref(),Some(id),"unsupported DIY skill");
    let raw=&b.units[u].def.op().raw;
    let sk=skill_rec(raw,id).unwrap();
    (rec_bb(Some(&sk)),talent_bb(raw,0),talent_bb(raw,1),sk)
}
fn active(b:&Battle,u:UId)->bool {b.units[u].skill.as_ref().is_some_and(|s|s.active)}
fn timed(duration:f64,mods:Mods)->SkillSpec {
    SkillSpec{kind:Some("duration".into()),activate_on_deploy:true,duration:Some(duration),
        sp_cost:Some(0.),sp_type:Some("none".into()),trigger_rule:Some("NEVER".into()),mods:Some(mods),..Default::default()}
}
pub fn chen(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,sk)=parts(b,u,"skchr_chen_1");
    let stun=num(bb.get("stun"),0.);
    let skill=SkillSpec{kind:Some(if num(sk.get("maxChargeTime"),1.)>1.{"charges"}else{"instant"}.into()),
        attack:Some(ProfileOv{hits:Some(1.),atk_scale:Some(num(bb.get("atk_scale"),1.)),..Default::default()}),
        on_hit:Some(Rc::new(move |b:&mut Battle,c:&mut SkillCtx| {
            if let Some(t)=c.target.filter(|&v|b.units[v].alive && b.units[v].side==Side::Enemy && stun>0.) {
                b.apply_status(t,"stun",StatusOpts{duration:Some(stun),source:Some(c.unit),..Default::default()});
            }
        })),..Default::default()};
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            let iv=num(t0.get("interval"),0.);
            let n=num(t0.get("sp"),0.);
            if iv<=0.||n<=0.{return;}
            b.on("deploy",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.unit!=Some(u){return;}
                let seq=b.units[u].deploy_seq;
                b.every(iv,Rc::new(move |b:&mut Battle,sc:&SchedRef|{
                    if !up(b,u)||seq!=b.units[u].deploy_seq{sc.borrow_mut().cancelled=true;return;}
                    for a in allies_for(b,u){
                        if b.units[a].skill.as_ref().is_some_and(|s| !s.no_skill && matches!(s.sp_type.as_str(),"attack"|"hurt")){
                            give_sp(b,a,n,"talent");
                        }
                    }
                }),Owner::Unit(u),false);
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|stat_buff(b,u,"talent:chen:knife",vec![("atkPct".into(),num(t1.get("atk"),0.)),("defPct".into(),num(t1.get("def"),0.)),("dodgePhys".into(),num(t1.get("prob"),0.))]))
    ],..Default::default()}
}
pub fn texas(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,sk)=parts(b,u,"skchr_texas2_1");
    let skill=timed(num(sk.get("duration"),11.),vec![("atkPct".into(),num(t0.get("atk"),0.2)+num(bb.get("atk"),0.))]);
    let sil=num(bb.get("attack@silence"),5.);
    let dur=num(bb.get("attack@texas2_s_1[dot].duration"),sil);
    let dot=num(bb.get("attack@texas2_s_1[dot].dot_damage"),260.);
    let iv=num(bb.get("attack@texas2_s_1[dot].interval"),1.).max(0.1);
    let hp=num(t0.get("hp_ratio"),1.);
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            b.on("death",Rc::new(move |b:&mut Battle,c:&mut Ctx| {
                if c.unit==Some(u) { b.units[u].mem.insert("texasKilled".into(),json!(false)); }
            }),0.,Owner::Unit(u),false);
            b.on("kill",Rc::new(move |b:&mut Battle,c:&mut Ctx| {
                if c.killer!=Some(u)|| !b.units[u].alive || !c.victim.is_some_and(|t|b.units[t].side==Side::Enemy) || crate::jsv::truthy(b.units[u].mem.get("texasKilled")){return;}
                b.units[u].mem.insert("texasKilled".into(),json!(true));
                b.remove_buff_key(u,"texas2:swordplay");
                let heal=b.units[u].s().max_hp*hp;
                b.heal(u,u,heal,HealOpts{self_:true,..Default::default()});
                b.skill_end(u,"recast"); b.skill_activate(u,"kill",true);
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|{
            let aspd=num(t1.get("attack_speed"),8.);
            let taken=1.-num(t1.get("damage_resistance"),0.25);
            b.on("deploy",Rc::new(move |b:&mut Battle,c:&mut Ctx| {
                if c.unit!=Some(u)||crate::jsv::truthy(b.units[u].mem.get("texasKilled")) {return;}
                let mut bs=BuffSpec::new("texas2:swordplay");
                bs.mods=Some(vec![("aspd".into(),aspd),("dmgTakenMul".into(),taken)]);b.add_buff(u,bs);
            }),0.,Owner::Unit(u),false);
        })],
        install:Some(Rc::new(move |b,u|{
            b.on("damaged",Rc::new(move |b:&mut Battle,c:&mut Ctx| {
                let Some(t)=c.target else{return;};
                if c.source!=Some(u)||!c.info.as_ref().is_some_and(|d|d.borrow().is_attack) ||
                    !b.units[t].alive || b.units[t].side!=Side::Enemy || !active(b,u){return;}
                b.apply_status(t,"silence",StatusOpts{duration:Some(sil),source:Some(u),..Default::default()});
                let mut bs=BuffSpec::new(&format!("texas2:drizzleDot:{}",b.units[u].id));
                bs.duration=Some(dur+1e-6);bs.interval=iv;bs.source=Some(u);bs.refresh=Some(Refresh::Extend);
                bs.on_tick=Some(Rc::new(move |b:&mut Battle,t:UId,_bf:&BuffRef,_dt:f64|{
                    b.deal_damage(Some(u),t,DmgOpts{amount:dot,typ:"arts".into(),is_skill:true,tags:vec!["skill".into(),"dot".into()],..Default::default()});
                }));
                b.add_buff(t,bs);
            }),0.,Owner::Unit(u),false);
        })),..Default::default()}
}
pub fn crosly(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,sk)=parts(b,u,"skchr_crosly_1");
    let dodge=num(bb.get("prob"),0.);
    let skill=timed(num(sk.get("duration"),10.),vec![("atkPct".into(),num(bb.get("atk"),0.)),("dodgePhys".into(),dodge),("dodgeArts".into(),dodge)]);
    let phys=num(t0.get("damage_hitrate_physical"),0.).abs();
    let arts=num(t0.get("damage_hitrate_magical"),0.).abs();
    let scale=num(t1.get("damage_scale"),1.);
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            // Each enemy's one attack shares the same smoke roll across its hits.
            if b.ally_units.iter().any(|&k|b.units[k].mem.contains_key("ops15Smoke")) {return;}
            b.units[u].mem.insert("ops15Smoke".into(),json!(true));
            let last=RefCell::new(std::collections::HashMap::<UId,(u64,bool)>::new());
            b.on("hit",Rc::new(move |b:&mut Battle,c:&mut Ctx| {
                let (Some(e),Some(info))=(c.source,&c.info) else{return;};
                if b.units[e].side!=Side::Enemy||b.units[e].is_flying(){return;}
                let (id,rate)={let d=info.borrow();if !d.is_attack || d.cancel{return;}
                    (d.attack_id,match d.typ.as_str(){"phys"=>phys,"arts"=>arts,_=>return})};
                let prev=last.borrow().get(&e).copied().filter(|v|v.0==id && id!=0);
                let miss=if let Some((_,x))=prev{x}else{
                    let in_area=b.ally_units.clone().into_iter().any(|a|{
                        if selected_skill_id(b,a).as_deref()!=Some("skchr_crosly_1") || !up(b,a)||!active(b,a){return false;}
                        let (r,c)=(b.units[a].tile_r,b.units[a].tile_c);
                        b.can_target_enemy(Some(a),e,Some(TargetRule{ground_only:true,..Default::default()})) &&
                        (r-1..=r+1).any(|i|(c-1..=c+1).any(|j|b.body_in_range_tile(e,i,j)))
                    });
                    let x=in_area && rate>0. && b.rng.chance(rate.min(1.));
                    if id!=0 {last.borrow_mut().insert(e,(id,x));} x
                };
                if miss {let mut d=info.borrow_mut();d.cancel=true;d.missed=true;c.stop_propagation=true;}
            }),280.,Owner::None,false);
        }),
        Rc::new(move |b,u|{
            let hurt=Rc::new(RefCell::new(HashSet::new()));
            let h=hurt.clone();
            b.on("deploy",Rc::new(move |_,c:&mut Ctx|{if c.unit==Some(u){h.borrow_mut().clear();}}),10.,Owner::Unit(u),false);
            let h=hurt.clone();
            b.on("damaged",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.target!=Some(u){return;}
                let (Some(e),Some(info))=(c.source,&c.info) else{return;};
                let d=info.borrow();
                if b.units[e].side==Side::Enemy && d.typ!="element" && !d.tags.iter().any(|t|matches!(t.as_str(),"dot"|"periodic"|"hpLoss")){h.borrow_mut().insert(e);}
            }),0.,Owner::Unit(u),false);
            b.on("hit",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.source!=Some(u){return;}
                let (Some(e),Some(info))=(c.target,&c.info) else{return;};
                if b.units[e].side==Side::Enemy && !b.units[e].is_flying() && !hurt.borrow().contains(&e) && info.borrow().typ=="phys"{info.borrow_mut().mul*=scale;}
            }),0.,Owner::Unit(u),false);
        })
    ],..Default::default()}
}

/// The five kits below port one skill each: the default bring never gives a module or another skill (every one of the 126
/// possible ban draws with the goal bond open was enumerated with v042's own _diyChoice, see docs/ops15/DECISIONS.md D21).
fn no_module(b:&Battle,u:UId) {
    let raw=&b.units[u].def.op().raw;
    assert!(module_bb(raw).as_object().is_some_and(|m|m.is_empty()),"unsupported DIY module");
}
fn release(b:&mut Battle,c:&mut SkillCtx) {b.release_blocked(c.unit);}

/// ops/op-huang.js with S1
pub fn huang(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,_)=parts(b,u,"skchr_huang_1");
    no_module(b,u);
    let skill=SkillSpec{kind:Some("instant".into()),attack:Some(ProfileOv{atk_scale:Some(num(bb.get("atk_scale"),1.)),..Default::default()}),..Default::default()};
    let trig=num(t0.get("hp_ratio"),0.25);
    let heal=num(t0.get("huang_t_1[heal].hp_ratio"),0.5);
    let floor=num(t0.get("huang_t_1[lock].min_hp_ratio"),0.5);
    let dur=num(t0.get("huang_t_1[lock].duration"),6.);
    let res_at=num(t1.get("huang_t_2.interval"),num(t1.get("interval"),15.));
    let res=(-num(t1.get("huang_t_2.one_minus_status_resistance"),num(t1.get("one_minus_status_resistance"),0.))).max(0.).min(0.95);
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            // (undying while the heal is unspent, the time the HP floor ends)
            let st=Rc::new(Cell::new((false,f64::NEG_INFINITY)));
            let s=st.clone();
            b.on("deploy",Rc::new(move |_,c:&mut Ctx|{if c.unit==Some(u){s.set((true,f64::NEG_INFINITY));}}),0.,Owner::Unit(u),false);
            let s=st.clone();
            b.on("fatal",Rc::new(move |_,c:&mut Ctx|{
                if c.unit==Some(u) && !crate::jsv::truthy(c.extra.get("prevented")) && s.get().0 {c.extra.insert("prevented".into(),true.into());}
            }),0.,Owner::Unit(u),false);
            let s=st.clone();
            b.on("hpDamage",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.target!=Some(u)||!(b.time<s.get().1)||!(floor>0.){return;}
                let room=crate::jsmath::max(0.,b.units[u].hp-floor*b.units[u].s().max_hp);
                c.amount=crate::jsmath::min(c.amount,room);
            }),0.,Owner::Unit(u),false);
            b.on("damaged",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.target!=Some(u)||!up(b,u)||!st.get().0||!(b.units[u].hp_ratio()<=trig+1e-9){return;}
                st.set((false,b.time+dur));
                let amount=b.units[u].s().max_hp*heal;
                b.heal(u,u,amount,HealOpts{self_:true,..Default::default()});
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|{
            b.on("deploy",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.unit!=Some(u)||!(res>0.){return;}
                let seq=b.units[u].deploy_seq;
                b.after(res_at,Rc::new(move |b:&mut Battle,_:&SchedRef|{
                    if up(b,u)&&b.units[u].deploy_seq==seq{b.apply_status(u,"resist",StatusOpts{value:Some(res),source:Some(u),..Default::default()});}
                }),Owner::Unit(u),false);
            }),0.,Owner::Unit(u),false);
        })
    ],..Default::default()}
}

/// ver-diy.js char_1020_reed2 (chess_char_6_08-reed2.js) with S1. Her fire explosions and the burn tick belong to S3: with
/// S1's blackboard their scale is 0 and both stop at once.
pub fn reed(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,_)=parts(b,u,"skcom_quickattack[3]");
    no_module(b,u);
    assert!(bb.get("talent@aoe_scale").is_none()&&bb.get("talent@prob").is_none());
    // A DIY record flags its first skill as the default one, so the burn lasts as long as a running S1.
    let to_end=on_default_skill(&b.units[u].def.op().raw);
    let skill=SkillSpec{kind:Some("duration".into()),mods:Some(vec![("atkPct".into(),num(bb.get("atk"),0.)),("aspd".into(),num(bb.get("attack_speed"),0.))]),..Default::default()};
    let prob=num(t0.get("prob"),0.);
    let atk=num(t0.get("atk"),0.);
    let fragile=num(t0.get("damage_scale"),1.)-1.;
    let lasts=num(t0.get("duration"),6.);
    let share=num(t1.get("scale"),0.);
    let boost=num(t1.get("heal_scale"),1.);
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            b.on("damaged",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                let Some(t)=c.target else{return;};
                if c.source!=Some(u)||b.units[t].side!=Side::Enemy||!b.units[t].alive {return;}
                if c.info.as_ref().is_some_and(|d|{let d=d.borrow();d.typ=="element"||d.tags.iter().any(|x|x=="scorch")}){return;}
                if !(prob>=1.||(prob>0.&&b.rng.next()<prob)){return;}
                let left=b.units[u].skill.as_ref().filter(|s|to_end&&s.active).map(|s|crate::jsmath::max(0.1,s.time_left));
                let dur=left.unwrap_or(lasts);
                let mut bs=BuffSpec::new("reed2:scorch");
                bs.duration=Some(dur);bs.refresh=Some(Refresh::Extend);bs.visible=true;bs.source=Some(u);
                if atk!=0.{bs.mods=Some(vec![("atkPct".into(),atk)]);}
                b.add_buff(t,bs);
                if fragile>0.&&b.units[t].alive{b.apply_status(t,"artsFragile",StatusOpts{duration:Some(dur),value:Some(fragile),source:Some(u),..Default::default()});}
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|{
            b.on("heal",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.source!=Some(u)||c.target==Some(u){return;}
                if boost!=1.{c.amount*=boost;}
                if share>0.&&c.amount>0.{b.heal(u,u,c.amount*share,HealOpts{self_:true,..Default::default()});}
            }),0.,Owner::Unit(u),false);
        })
    ],..Default::default()}
}

/// ver-diy.js char_1026_gvial2 with S1. borrowTierKits takes S1 from the tier-4 file and the talents from the file of the
/// slot's own tier: chess_char_5_18 in a tier-5 slot, else the first part, chess_char_4_23.
pub fn gvial(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,_)=parts(b,u,"skchr_gvial2_1");
    no_module(b,u);
    let tier=b.units[u].def.op().v.get("tier").and_then(|x|x.as_i64());
    assert!(matches!(tier,Some(5|6)),"DIY tier");
    let lifesteal=num(bb.get("heal_scale"),0.3);
    let skill=SkillSpec{kind:Some("duration".into()),mods:Some(vec![("atkPct".into(),num(bb.get("atk"),0.))]),
        on_hit:Some(Rc::new(move |b:&mut Battle,c:&mut SkillCtx|{
            if c.dealt>0.&&b.units[c.unit].alive{b.heal(c.unit,c.unit,c.dealt*lifesteal,HealOpts{self_:true,..Default::default()});}
        })),..Default::default()};
    let axe=move |b:&Battle,u:UId,d:(f64,f64)|{
        let extra=b.units[u].blocking.len().saturating_sub(1) as f64;
        (extra,vec![(crate::sim::unit::ModKey::from("atkPct"),num(t0.get("atk"),d.0)+num(t0.get("atk_add"),d.1)*extra),("defPct".into(),num(t0.get("def"),d.0)+num(t0.get("def_add"),d.1)*extra)])
    };
    let first:Rc<dyn Fn(&mut Battle,UId)>=if tier==Some(5) {
        Rc::new(move |b:&mut Battle,u:UId|{
            let seen=Rc::new(Cell::new(None));
            let axe=axe.clone();
            let s=seen.clone();
            let apply:Rc<dyn Fn(&mut Battle)>=Rc::new(move |b:&mut Battle|{
                let (extra,m)=axe(b,u,(0.,0.));
                if s.get()==Some(extra)&&b.units[u].find_buff("gvial2:axe").is_some(){return;}
                s.set(Some(extra));
                let mut bs=BuffSpec::new("gvial2:axe");
                bs.mods=Some(m.into_iter().filter(|(_,v)|*v!=0.).collect());
                b.add_buff(u,bs);
            });
            let a=apply.clone();
            b.on("deploy",Rc::new(move |b:&mut Battle,c:&mut Ctx|{if c.unit==Some(u){seen.set(None);a(b);}}),0.,Owner::Unit(u),false);
            while_on(b,u,0.2,apply);
        })
    } else {
        Rc::new(move |b:&mut Battle,u:UId|{
            let axe=axe.clone();
            b.every(0.1,Rc::new(move |b:&mut Battle,_:&SchedRef|{
                if !up(b,u){return;}
                let (_,m)=axe(b,u,(0.1,0.04));
                if b.units[u].find_buff("gvial:t1").is_some_and(|x|x.borrow().mods.as_ref()==Some(&m)){return;}
                let mut bs=BuffSpec::new("gvial:t1");bs.mods=Some(m);
                b.add_buff(u,bs);
            }),Owner::Unit(u),false);
        })
    };
    let half=num(t1.get("hp_ratio"),0.5);
    let (low,high)=if tier==Some(5){(num(t1.get("heal_scale_2"),1.),num(t1.get("heal_scale_1"),1.))}else{(num(t1.get("heal_scale_2"),1.4),num(t1.get("heal_scale_1"),1.2))};
    Kit{skill:Some(Rc::new(skill)),talents:vec![first,
        Rc::new(move |b,u|{
            b.on("heal",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.target==Some(u){c.amount*=if b.units[u].hp_ratio()<half{low}else{high};}
            }),0.,Owner::Unit(u),false);
        })
    ],..Default::default()}
}

/// ver-diy.js char_1032_excu2 (chess_char_5_01-excu2.js) with S1
pub fn excu(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,sk)=parts(b,u,"skchr_excu2_1");
    no_module(b,u);
    let skill=SkillSpec{kind:Some("ammo".into()),ammo:num(bb.get("attack@trigger_time"),8.),
        mods:Some(mods5(&[("atkPct",num(bb.get("atk"),0.)),("defIgnoreFlat",num(bb.get("def_penetrate_fixed"),0.))])),
        targeting:grid_v(sk.get("rangeGrid").filter(|x|!x.is_null())).map(|g|Targeting{range_grid:Some(g),..Default::default()}),..Default::default()};
    let prob=num(t0.get("prob"),0.);
    let per=num(t0.get("prob_add"),0.);
    let cap=num(t1.get("add_count_max_stack"),4.);
    let each=num(t1.get("add_count"),1.);
    Kit{skill:Some(Rc::new(skill)),talents:vec![
        Rc::new(move |b,u|{
            let spent=Rc::new(Cell::new(0.));
            for ev in ["skillStart","skillEnd"] {
                let s=spent.clone();
                b.on(ev,Rc::new(move |_,c:&mut Ctx|{if c.unit==Some(u){s.set(0.);}}),0.,Owner::Unit(u),false);
            }
            let s=spent.clone();
            b.on("ammoUsed",Rc::new(move |_,c:&mut Ctx|{if c.unit==Some(u){s.set(s.get()+1.);}}),0.,Owner::Unit(u),false);
            let extra=Rc::new(Cell::new(false));
            b.on("attack",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.attacker!=Some(u)||extra.get()||!on5(b,u){return;}
                let p=prob+if active(b,u){per*spent.get()}else{0.};
                if !(p>0.)||!b.rng.chance(p.min(1.)){return;}
                let dep=b.units[u].deploy_seq;
                let extra=extra.clone();
                b.after(0.,Rc::new(move |b:&mut Battle,_:&SchedRef|{
                    if !on5(b,u)||b.units[u].deploy_seq!=dep||!b.units[u].can_act()||b.units[u].s().flags.has("disarm"){return;}
                    extra.set(true);
                    force_attack(b,u,None,true);
                    extra.set(false);
                }),Owner::Unit(u),false);
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|{
            b.on("skillStart",Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                if c.unit!=Some(u)||!b.units[u].skill.as_ref().is_some_and(|s|s.kind=="ammo"){return;}
                let n=b.ally_units.iter().filter(|&&a|{
                    let x=&b.units[a];
                    x.alive&&x.deployed&&x.kind==Kind::Op&&{
                        let d=x.def.op();
                        d.bonds.iter().any(|k|k=="lateranoShip")||d.raw.get("nationId").and_then(|n|n.as_str())==Some("laterano")
                    }
                }).count() as f64;
                let stacks=crate::jsmath::min(cap,n);
                if stacks>0.{add_ammo(b,u,stacks*each);}
            }),0.,Owner::Unit(u),false);
        })
    ],..Default::default()}
}

/// ops/op-aglna2.js with S1. The refused control statuses and the flight belong to S2 and S3.
pub fn aglna(b:&mut Battle,u:UId)->Kit {
    let (bb,t0,t1,sk)=parts(b,u,"skchr_aglna2_1");
    no_module(b,u);
    const FLY:TargetRule=TargetRule{can_hit_fly:true,ground_only:false,hit_sleep:false,doll_hits_fly:false};
    let skill=SkillSpec{kind:Some("duration".into()),activate_on_deploy:true,sp_cost:Some(0.),sp_type:Some("none".into()),trigger_rule:Some("NEVER".into()),
        mods:Some(vec![("atkPct".into(),num(bb.get("atk"),0.))]),flags:Some(Flags::of(&["liftoff","blockFly"])),
        targeting:Some(Targeting{range_grid:grid_v(sk.get("rangeGrid").filter(|x|!x.is_null())),
            max_targets:Some(crate::jsmath::max(1.,num(bb.get("attack@max_target"),1.).floor())),..Default::default()}),
        on_start:Some(Rc::new(release)),on_end:Some(Rc::new(release)),..Default::default()};
    let (hi,lo,mass)=(num(t0.get("atk_scale_hi"),0.),num(t0.get("atk_scale_lo"),0.),num(t0.get("mass_level"),3.));
    let (atk,regen)=(num(t1.get("atk"),0.),num(t1.get("hp_recovery_per_sec_by_max_hp_ratio"),0.));
    Kit{skill:Some(Rc::new(skill)),trait_:Some(ProfileOv{block_fly:Some(false),..Default::default()}),talents:vec![
        Rc::new(move |b,u|{
            b.remove_buff_key(u,"trait:skywalker");
            // Every output of hers that is not itself an addition or continuous damage, also a dodged one.
            for ev in ["damaged","dodge"] {
                b.on(ev,Rc::new(move |b:&mut Battle,c:&mut Ctx|{
                    let (Some(t),Some(info))=(c.target,&c.info) else{return;};
                    if c.source!=Some(u)||!up(b,u)||b.units[t].side!=Side::Enemy||!b.units[t].alive||!b.has_hp(t){return;}
                    {
                        let d=info.borrow();
                        if matches!(d.typ.as_str(),"element"|"elemental")||d.attack_type=="ADDITION"||d.tags.iter().any(|x|x=="aglna2:extra"||x=="dot"){return;}
                    }
                    let s=if b.units[t].weight()<=mass{hi}else{lo};
                    if s>0.{
                        let amount=b.units[u].s().atk*s;
                        b.deal_damage_req(Some(u),Some(u),t,DmgOpts{amount,typ:"arts".into(),attack_type:Some("ADDITION".into()),tags:vec!["talent".into(),"aglna2:extra".into()],..Default::default()},None);
                    }
                }),0.,Owner::Unit(u),false);
            }
            let key=format!("aglna2:weightless:{}",b.units[u].id);
            b.on("tick",Rc::new(move |b:&mut Battle,_:&mut Ctx|{
                let on=up(b,u)&&b.units[u].s().flags.has("liftoff");
                let inside=if on{let keys=b.units[u].range_keys.clone();b.enemies_in_keys(&keys,Some(u),Some(FLY))}else{vec![]};
                let mut i=0;
                while i<b.enemies.len(){
                    let e=b.enemies[i];i+=1;
                    let mine=b.units[e].find_buff(&key);
                    let want=on&&b.units[e].alive&&inside.contains(&e)&&!b.units[e].buffs.iter().any(|x|{let x=x.borrow();x.status.as_deref()==Some("weightless")&&x.key!=key});
                    match mine {
                        None if want=>{
                            let mut bs=BuffSpec::new(&key);
                            bs.status=Some("weightless".into());bs.visible=true;bs.mods=Some(vec![("massFlat".into(),-1.)]);bs.source=Some(u);
                            b.add_buff(e,bs);
                        }
                        Some(m) if !want=>{b.remove_buff(e,&m);}
                        _=>{}
                    }
                }
            }),0.,Owner::Unit(u),false);
        }),
        Rc::new(move |b,u|{
            if !(atk>0.)&&!(regen>0.){return;}
            install_aura_fn(b,u,"talent:aglna2:dance",atk,0.2,Rc::new(|b:&mut Battle,a:UId|b.units[a].kind==Kind::Op&&b.units[a].s().flags.has("liftoff")),
                Rc::new(move |b:&mut Battle,a:UId|{
                    let mut m:Mods=vec![("atkPct".into(),atk)];
                    if regen>0.&&!b.units[a].blocking.is_empty(){m.push(("hpRegenRatio".into(),regen));}
                    m
                }));
        })
    ],..Default::default()}
}