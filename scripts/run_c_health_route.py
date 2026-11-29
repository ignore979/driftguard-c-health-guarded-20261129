"""Fit binary condition mask on training OOF; repeat development confirmation; gated public."""
from pathlib import Path
from datetime import UTC,datetime
import sys,os,json,subprocess,itertools,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_takeover_study import record,metadata,scalar_points
from run_generalization_study import checks
from run_stage_calibration import aggregate
from run_c_efficient_recovery import build
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.contest_next_runtime import load_model
from zhixun.c_health_projection import fit_health_projection,HealthProjectionModel
from zhixun.c_health_route import attach_health_route,enable_health_route
from zhixun.c_round_model import OPERATING_SETTING
def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr=load_dataset(ROOT/'data/C/train.jsonl',official,'C');tg=metadata('C','train');ts=stages('C',rows('C','train'));cache=ROOT/'artifacts/c-study-robust-nested-20261129T014902';prior=json.loads((cache/'registration.json').read_text(encoding='utf-8'));outer_keys=set(prior['outer_engines']);outer=np.array([k in outer_keys for k in tg]);assignment={}
    for source in np.unique(ts):
        keys=sorted(set(tg[(ts==source)&~outer]),key=lambda k:__import__('hashlib').sha256(('DG-phase7-inner-20261129/'+k).encode()).digest())
        for i,k in enumerate(keys):assignment[k]=i%4
    inner=np.array([assignment.get(k,-1) for k in tg]);cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));study=ROOT/'artifacts'/f'c-study-health-route-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    data=verify_inputs('C',ROOT);assert data==prior['data'];cv_prior=json.loads((cache/'C-nested-inner-training-selection/result.json').read_text(encoding='utf-8'))
    for i in (0,1):assert cv_prior['folds'][i]['fit_engines']==sorted(set(tg[(inner>=0)&(inner!=i)]))
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/c_health_route.py'),'health_model_source_sha256':digest(ROOT/'src/zhixun/c_health_projection.py'),'data':data,
      'comparison':'confirmed head versus health-random head with one of64 binary operating-condition masks; fixed existing Sampler not called','sampler_control':json.loads((ROOT/'configs/research_phase6_20261129.json').read_text(encoding='utf-8'))['selected_sampler'],'sampler_calls':0,
      'selection':'refit health-random on inner fitting engines only; select two masks on OOF0/1; outer engine confirmation; public only after all train-side gates pass','adoption_conditions':'strict RMSE; MAE,NASA,near<50 RMSE/P95,worst source/condition,long-life nonregression; every inner and outer and public gate',
      'scope':'reused phase7 development folds; outer excludes every inner fitting call but has been inspected in preceding research; not a new unbiased device population','native_parent_cache':str(cache.relative_to(ROOT)),'outer_engines':sorted(outer_keys),'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'per_row_executed_final_heads':1,'unknown_condition_fallback':'confirmed_parent'}
    write_json(study/'registration.json',config);shutil.copy2(Path(__file__),study/'registered_script.py');shutil.copy2(ROOT/'src/zhixun/c_health_route.py',study/'registered_model.py');print('STUDY',study,flush=True)
    def selection(folder,rec):
        panels=[]
        for i in (0,1):
            mask=inner==i;fitmask=(inner>=0)&~mask;fit,held=subset(tr,fitmask),subset(tr,mask);base=load_model(cache/f'C-nested-inner-training-selection/fold{i}_native_parent.npz');old,_,_=build(base,fit,dict(trees=240,min_leaf=100));new,info=fit_health_projection(old,fit.x,fit.y,tg[fitmask],preset='health-random');a,b=old.predict(held.x),new.predict(held.x);reg=np.rint(held.x[:,official.meta['paths'].index(OPERATING_SETTING)]).astype(int);ref=aggregate('C',a,held,tg[mask],ts[mask],official);panels.append({'data':held,'groups':tg[mask],'sources':ts[mask],'a':a,'b':b,'regime':reg,'reference':ref});new.save(folder/f'fold{i}_health.npz');np.savez_compressed(folder/f'fold{i}_predictions.npz',y=held.y,old=a,new=b,regime=reg);rec.log(i,scalar_points(ref,f'fold{i}/reference'))
        candidates=[];regimes=(0,10,20,25,35,42)
        for bits in itertools.product((0,1),repeat=6):
            conditions=[g for g,b in zip(regimes,bits) if b];stats=[];gates=[]
            for p in panels:
                v=aggregate('C',np.where(np.isin(p['regime'],conditions),p['b'],p['a']),p['data'],p['groups'],p['sources'],official);gates.append(checks('C',p['reference'],v));stats.append(v)
            candidates.append({'conditions':conditions,'pass':all(g['pass'] for g in gates),'gates':gates,'metrics':stats,'violations':sum(sum(not v for v in g['checks'].values()) for g in gates),'score':sum(v['overall']['rmse']/p['reference']['overall']['rmse'] for v,p in zip(stats,panels))})
        candidates.sort(key=lambda r:(not r['pass'],r['violations'],r['score']));frozen=candidates[:2];write_json(folder/'all_masks.json',candidates);write_json(folder/'frozen_before_outer.json',frozen)
        for i,r in enumerate(frozen):rec.log(10+i,{'selection/pass':int(r['pass']),'selection/violations':r['violations'],'selection/score':r['score']});print('FROZEN',r['conditions'],'PASS',r['pass'],flush=True)
        return {'frozen':frozen,'mask_count':64,'passing_masks':sum(r['pass'] for r in candidates)}
    selected=record(study,'C-binary-health-route-selection',config,selection);write_json(study/'frozen_recipes.json',selected['frozen'])
    def confirm(folder,rec):
        fit,held=subset(tr,~outer),subset(tr,outer);base=load_model(cache/'C-nested-outer-confirmation/native_parent.npz');old,_,_=build(base,fit,dict(trees=240,min_leaf=100));new,_=fit_health_projection(old,fit.x,fit.y,tg[~outer],preset='health-random');ref=measured('C',old,held,tg[outer],ts[outer]);results={};rec.log(0,scalar_points(ref,'reference'))
        for i,r in enumerate(selected['frozen']):
            model=attach_health_route(new,r['conditions']);p=folder/f'mask{i}.npz';model.save(p);restored=enable_health_route(load_model(p));np.testing.assert_array_equal(model.predict(held.x),restored.predict(held.x));v=measured('C',restored,held,tg[outer],ts[outer]);g=checks('C',ref,v);results[str(i)]={'candidate':v,'gate':g,'conditions':r['conditions'],'checkpoint_sha256':digest(p)};rec.log(i+1,scalar_points(v,f'mask{i}'));print('CONFIRM',r['conditions'],v['overall'],'PASS',g,flush=True)
        return {'reference':ref,'candidates':results}
    confirmation=record(study,'C-binary-health-route-outer',config,confirm);eligible=[i for i,r in enumerate(selected['frozen']) if r['pass'] and confirmation['candidates'][str(i)]['gate']['pass']];write_json(study/'public_opening_decision.json',{'eligible':eligible,'public_opened':bool(eligible)})
    for i in eligible:
        r=selected['frozen'][i]
        def public(folder,rec,r=r):
            va=load_dataset(ROOT/'data/C/validation.jsonl',official,'C');verify_split(tr,va);vg=metadata('C','validation');vs=stages('C',rows('C','validation'));old=load_model(ROOT/cfg['selected_checkpoints']['C']);ref=measured('C',old,va,vg,vs);new,_=fit_health_projection(old,tr.x,tr.y,tg,preset='health-random');model=attach_health_route(new,r['conditions']);model.save(folder/'checkpoint.npz');restored=enable_health_route(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(model.predict(va.x),restored.predict(va.x));v=measured('C',restored,va,vg,vs);g=checks('C',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',r['conditions'],v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'conditions':r['conditions'],'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,f'C-binary-health-mask{i}-public',{**config,'frozen_conditions':r['conditions']},public)
    print('COMPLETE',study,'PUBLIC_ELIGIBLE',eligible,flush=True)
if __name__=='__main__':main()
