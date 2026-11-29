"""True nested engine partitions; outer engines excluded from every inner fitting call."""
from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,hashlib,subprocess,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_generalization_study import controls,checks
from run_takeover_study import record,metadata,scalar_points
from run_c_efficient_recovery import build
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.c_shallow_health import fit_shallow_health,enable_shallow_health,PRESETS
from zhixun.c_health_projection import fit_health_projection,KEY as HEALTH
from zhixun.c_health_route import attach_health_route,KEY as ROUTE
from zhixun.generalization_readout import enable_readout
import copy

def plain_head(model):
    m=copy.deepcopy(model);m.meta.pop(HEALTH,None);m.meta.pop(ROUTE,None)
    if hasattr(m,"health_booster"):delattr(m,"health_booster")
    return enable_readout(m)
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr=load_dataset(ROOT/'data/C/train.jsonl',official,'C');tg=metadata('C','train');ts=stages('C',rows('C','train'));outer_keys=set();inner_assignment={}
    for source in np.unique(ts):
        keys=sorted(set(tg[ts==source]),key=lambda k:hashlib.sha256(('DG-phase7-outer-20261129/'+k).encode()).digest())
        outer_keys.update(keys[::5]);development=[k for k in keys if k not in outer_keys]
        development.sort(key=lambda k:hashlib.sha256(('DG-phase7-inner-20261129/'+k).encode()).digest())
        for i,k in enumerate(development):inner_assignment[k]=i%4
    outer=np.array([k in outer_keys for k in tg]);inner=np.array([inner_assignment.get(k,-1) for k in tg]);cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'c-study-phase8-shallow-health-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/c_shallow_health.py'),'data':verify_inputs('C',ROOT),'recipes':PRESETS,'sampler_control':json.loads((ROOT/'configs/research_phase6_20261129.json').read_text(encoding='utf-8'))['selected_sampler'],
      'comparison':'phase7 current health route [10,20] versus four 480/640 shallow-tree health heads with smaller learning steps and comparable leaf budgets; same native Adam ancestry and unchanged prediction architecture',
      'selection':'reused phase7 outer split; outer20percent engines excluded from ALL inner training/tuning; inner folds0/1 among remaining engines; freeze2; outer confirmation; public opens only if both inner and outer gates pass',
      'adoption_conditions':'each inner fold AND outer AND public: RMSE strictly lower; MAE,NASA,near<50 RMSE/P95,worst condition/source,long-life nonregression; no source RMSE regression beyond0.5percent',
      'scope':'reused original training devices with a new nested partition; not a new real-device dataset','outer_engines':sorted(outer_keys),'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'sampler_calls':0}
    cached=ROOT/'artifacts/c-study-robust-nested-20261129T014902';prior=json.loads((cached/'registration.json').read_text(encoding='utf-8'));assert prior['outer_engines']==sorted(outer_keys) and prior['data']==config['data']
    prior_cv=json.loads((cached/'C-nested-inner-training-selection/result.json').read_text(encoding='utf-8'))
    for f in (0,1):
        fit_mask=(inner>=0)&(inner!=f);assert prior_cv['folds'][f]['fit_engines']==sorted(set(tg[fit_mask]))
    config['native_parent_cache']=str(cached.relative_to(ROOT));config['native_parent_sha256']={str(f):digest(cached/f'C-nested-inner-training-selection/fold{f}_native_parent.npz') for f in (0,1)};config['native_parent_sha256']['outer']=digest(cached/'C-nested-outer-confirmation/native_parent.npz')
    write_json(study/'registration.json',config);shutil.copy2(Path(__file__),study/'registered_script.py');shutil.copy2(ROOT/'src/zhixun/c_shallow_health.py',study/'registered_model.py');print('STUDY',study,flush=True)
    def select(folder,rec):
        folds=[];passed={n:[] for n in PRESETS};scores={n:[] for n in PRESETS}
        for f in (0,1):
            held_mask=inner==f;fit_mask=(inner>=0)&~held_mask;fit,held=subset(tr,fit_mask),subset(tr,held_mask)
            assert not set(tg[fit_mask])&outer_keys and not set(tg[held_mask])&outer_keys and not set(tg[fit_mask])&set(tg[held_mask])
            base=load_model(ROOT/f'artifacts/c-study-robust-nested-20261129T014902/C-nested-inner-training-selection/fold{f}_native_parent.npz');base.save(folder/f'fold{f}_native_parent.npz');old_head,_,_=build(base,fit,dict(trees=240,min_leaf=100));reference=attach_health_route(fit_health_projection(old_head,fit.x,fit.y,tg[fit_mask],preset='health-random')[0],[10,20]);ref=measured('C',reference,held,tg[held_mask],ts[held_mask]);candidates={};rec.log(f,scalar_points(ref,f'fold{f}/reference'))
            for n in PRESETS:
                start=time.process_time();m,info=fit_shallow_health(old_head,fit.x,fit.y,tg[fit_mask],preset=n);cost=time.process_time()-start;v=measured('C',m,held,tg[held_mask],ts[held_mask]);g=checks('C',ref,v);passed[n].append(g['pass']);scores[n].append(v['overall']['rmse']/ref['overall']['rmse']+.1*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']))
                candidates[n]={'metrics':v,'gate':g,'fit':info,'cpu_seconds':cost};rec.log(f,{**scalar_points(v,f'fold{f}/{n}'),f'fold{f}/{n}/fit_cpu':cost});print('INNER',f,n,v['overall']['rmse'],'NASA',v['overall']['nasa_reference_sum'],'PASS',g['pass'],flush=True)
            folds.append({'fold':f,'reference':ref,'candidates':candidates,'fit_engines':sorted(set(tg[fit_mask])),'held_engines':sorted(set(tg[held_mask]))});write_json(folder/'fold_progress.json',folds)
        ranking=sorted(PRESETS,key=lambda n:(not all(passed[n]),float(np.mean(scores[n]))));frozen=ranking[:2];write_json(folder/'frozen_before_outer.json',frozen)
        return {'folds':folds,'ranking':ranking,'frozen':frozen,'gates':{n:all(v) for n,v in passed.items()}}
    selected=record(study,'C-shallow-health-inner-selection',config,select);write_json(study/'frozen_recipes.json',selected['frozen'])
    def confirmation(folder,rec):
        fit,held=subset(tr,~outer),subset(tr,outer);base=load_model(ROOT/'artifacts/c-study-robust-nested-20261129T014902/C-nested-outer-confirmation/native_parent.npz');base.save(folder/'native_parent.npz');old_head,_,_=build(base,fit,dict(trees=240,min_leaf=100));reference=attach_health_route(fit_health_projection(old_head,fit.x,fit.y,tg[~outer],preset='health-random')[0],[10,20]);ref=measured('C',reference,held,tg[outer],ts[outer]);rec.log(0,scalar_points(ref,'reference'));results={}
        for i,n in enumerate(selected['frozen']):
            m,info=fit_shallow_health(old_head,fit.x,fit.y,tg[~outer],preset=n);p=folder/(n+'.npz');m.save(p);restored=enable_shallow_health(load_model(p));np.testing.assert_array_equal(m.predict(held.x),restored.predict(held.x));v=measured('C',restored,held,tg[outer],ts[outer]);g=checks('C',ref,v);rec.log(i+1,scalar_points(v,n));results[n]={'metrics':v,'gate':g,'fit':info,'checkpoint_sha256':digest(p)};print('OUTER',n,v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidates':results,'held_engines':sorted(outer_keys)}
    outer_result=record(study,'C-shallow-health-outer-confirmation',{**config,'frozen':selected['frozen']},confirmation)
    eligible=[n for n in selected['frozen'] if selected['gates'][n] and outer_result['candidates'][n]['gate']['pass']]
    write_json(study/'public_opening_decision.json',{'eligible':eligible,'public_opened':bool(eligible),'reason':'inner_and_outer_required_before_reusing_public'})
    for n in eligible:
        def public(folder,rec,n=n):
            va=load_dataset(ROOT/'data/C/validation.jsonl',official,'C');verify_split(tr,va);vg=metadata('C','validation');vs=stages('C',rows('C','validation'));parent=load_model(ROOT/'artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz');ref=measured('C',parent,va,vg,vs);m,info=fit_shallow_health(plain_head(parent),tr.x,tr.y,tg,preset=n);m.save(folder/'checkpoint.npz');restored=enable_shallow_health(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('C',m,va,vg,vs);g=checks('C',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'C-'+n+'-fixed-public',{**config,'frozen':n},public)
    print('COMPLETE',study,'PUBLIC_ELIGIBLE',eligible,flush=True)
if __name__=='__main__':main()
