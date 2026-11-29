"""Frozen one-interval head selection on engine-held OOF, then outer and fixed public."""
from pathlib import Path
from datetime import UTC,datetime
import sys,os,json,hashlib,subprocess,copy,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured
from run_takeover_study import record,metadata,scalar_points
from run_generalization_study import checks
from run_stage_calibration import aggregate
from run_c_efficient_recovery import build
from zhixun.contest_next_runtime import load_model
from zhixun.c_health_projection import fit_health_projection,KEY as HEALTH,HealthProjectionModel
from zhixun.c_health_route import attach_health_route
from zhixun.c_interval_health_route import attach_interval_route,enable_interval_route,selected_mask
from zhixun.generalization_readout import base_predict,GeneralizationReadoutModel
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
BOUNDS=(0.,50.,100.,150.,200.,250.,None)
RULES={f'condition{k}-lo{lo}-hi{hi}':{'condition':k,'lower':lo,'upper':hi} for k in (0,10,20,25,35,42) for i,lo in enumerate(BOUNDS[:-1]) for hi in BOUNDS[i+1:]}

def predictions(model,data):
    base=base_predict(model,data.x);regime=np.rint(data.x[:,model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    old=GeneralizationReadoutModel.predict(model,data.x);new=HealthProjectionModel.predict(model,data.x)
    current=np.where(np.isin(regime,[10,20]),new,old)
    np.testing.assert_array_equal(current,model.predict(data.x))
    return {'base':base,'regime':regime,'old':old,'new':new,'current':current}

def routed(p,rule):return np.where(selected_mask(p['regime'],p['base'],rule),p['new'],p['old'])

def main():
    official=load_model(ROOT/'data/C/checkpoint.npz');tr=load_dataset(ROOT/'data/C/train.jsonl',official,'C');tg=metadata('C','train');ts=stages('C',rows('C','train'))
    cache=ROOT/'artifacts/c-study-robust-nested-20261129T014902';prior=json.loads((cache/'registration.json').read_text(encoding='utf-8'));outer_keys=set(prior['outer_engines']);outer=np.array([g in outer_keys for g in tg]);assignment={}
    for source in np.unique(ts):
        keys=sorted(set(tg[(ts==source)&~outer]),key=lambda k:hashlib.sha256(('DG-phase7-inner-20261129/'+k).encode()).digest())
        for i,k in enumerate(keys):assignment[k]=i%4
    inner=np.array([assignment.get(k,-1) for k in tg]);prior_cv=json.loads((cache/'C-nested-inner-training-selection/result.json').read_text(encoding='utf-8'))
    study=ROOT/'artifacts'/f'c-study-phase8-interval-route-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'C','seed':42,'data':verify_inputs('C',ROOT),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/c_interval_health_route.py'),'health_source_sha256':digest(ROOT/'src/zhixun/c_health_projection.py'),'rules':RULES,'comparison':'phase7 health route [10,20] vs one train-selected condition/native-prediction-interval reversal; identical native and both fitted RUL heads','selection':'126 interval rules evaluated in two inner engine folds excluding all outer engines; freeze2 before outer; public opens only for inner AND outer pass','adoption_conditions':'strict RMSE improvement; MAE,NASA,near<50 RMSE/P95,worst condition/source,long-life nonregression; no source regression beyond0.5%; at least80 changed rows in each training-held fold','scope':'reused development training and public panels; historical outer devices not a new unbiased population','outer_engines':sorted(outer_keys),'native_parent_cache':str(cache.relative_to(ROOT)),'native_parent_sha256':{str(i):digest(cache/f'C-nested-inner-training-selection/fold{i}_native_parent.npz') for i in (0,1)},'sampler_control':json.loads((ROOT/'configs/phase7_sampler_reference.json').read_text(encoding='utf-8'))['sampler_checkpoint_path'],'sampler_calls':0,'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'per_row_executed_final_heads':1}
    assert config['data']==prior['data']
    write_json(study/'registration.json',config);shutil.copy2(Path(__file__),study/'registered_script.py');shutil.copy2(ROOT/'src/zhixun/c_interval_health_route.py',study/'registered_model.py');print('STUDY',study,flush=True)
    def select(folder,rec):
        evidence=[];passed={n:[] for n in RULES};scores={n:[] for n in RULES};costs=[]
        for f in (0,1):
            held_mask=inner==f;fit_mask=(inner>=0)&~held_mask;fit,held=subset(tr,fit_mask),subset(tr,held_mask)
            assert prior_cv['folds'][f]['fit_engines']==sorted(set(tg[fit_mask])) and not(set(tg[fit_mask])&outer_keys) and not(set(tg[fit_mask])&set(tg[held_mask]))
            native=load_model(cache/f'C-nested-inner-training-selection/fold{f}_native_parent.npz');old,_,_=build(native,fit,dict(trees=240,min_leaf=100));start=time.process_time();model=attach_health_route(fit_health_projection(old,fit.x,fit.y,tg[fit_mask],preset='health-random')[0],[10,20]);costs.append(time.process_time()-start)
            p=predictions(model,held);ref=aggregate('C',p['current'],held,tg[held_mask],ts[held_mask],official);arms={};rec.log(f,scalar_points(ref,f'fold{f}/reference'));model.save(folder/f'fold{f}_heads.npz')
            for j,(n,rule) in enumerate(RULES.items()):
                prediction=routed(p,rule);count=int(np.sum(prediction!=p['current']));v=aggregate('C',prediction,held,tg[held_mask],ts[held_mask],official);g=checks('C',ref,v);g['checks']['support_at_least80']=count>=80;g['pass']=all(g['checks'].values());passed[n].append(g['pass']);score=v['overall']['rmse']/ref['overall']['rmse']+.1*np.log1p(v['overall']['nasa_reference_sum']/ref['overall']['nasa_reference_sum']);scores[n].append(float(score));arms[n]={'metrics':v,'gate':g,'changed_rows':count}
                rec.log(f*len(RULES)+j+10,{f'{n}/rmse':v['overall']['rmse'],f'{n}/NASA':v['overall']['nasa_reference_sum'],f'{n}/pass':int(g['pass']),f'{n}/changed_rows':count})
            evidence.append({'fold':f,'reference':ref,'candidates':arms,'fit_engines':sorted(set(tg[fit_mask])),'held_engines':sorted(set(tg[held_mask]))});write_json(folder/'fold_progress.json',evidence);np.savez_compressed(folder/f'fold{f}_predictions.npz',**p,y=held.y)
            print('INNER',f,'PASSING',sum(passed[n][-1] for n in RULES),flush=True)
        ranking=sorted(RULES,key=lambda n:(not all(passed[n]),float(np.mean(scores[n]))));frozen=ranking[:2];write_json(folder/'frozen_before_outer.json',frozen)
        print('FROZEN',[(n,all(passed[n])) for n in frozen],flush=True)
        return {'folds':evidence,'ranking':ranking,'frozen':frozen,'gates':{n:all(v) for n,v in passed.items()},'health_fit_cpu_seconds':costs}
    selected=record(study,'C-interval-route-inner-selection',config,select)
    def confirm(folder,rec):
        fit,held=subset(tr,~outer),subset(tr,outer);native=load_model(cache/'C-nested-outer-confirmation/native_parent.npz');old,_,_=build(native,fit,dict(trees=240,min_leaf=100));parent=attach_health_route(fit_health_projection(old,fit.x,fit.y,tg[~outer],preset='health-random')[0],[10,20]);ref=measured('C',parent,held,tg[outer],ts[outer]);rec.log(0,scalar_points(ref,'reference'));results={}
        for i,n in enumerate(selected['frozen']):
            m=attach_interval_route(parent,RULES[n]);m.save(folder/f'rule{i}.npz');restored=enable_interval_route(load_model(folder/f'rule{i}.npz'));np.testing.assert_array_equal(m.predict(held.x),restored.predict(held.x));v=measured('C',restored,held,tg[outer],ts[outer]);g=checks('C',ref,v);results[n]={'metrics':v,'gate':g,'checkpoint_sha256':digest(folder/f'rule{i}.npz')};rec.log(i+1,scalar_points(v,n));print('OUTER',n,v['overall'],'PASS',g['pass'],flush=True)
        return {'reference':ref,'candidates':results,'held_engines':sorted(outer_keys)}
    confirmed=record(study,'C-interval-route-outer-confirmation',{**config,'frozen':selected['frozen']},confirm);eligible=[n for n in selected['frozen'] if selected['gates'][n] and confirmed['candidates'][n]['gate']['pass']];write_json(study/'public_opening_decision.json',{'eligible':eligible,'public_opened':bool(eligible)})
    for n in eligible:
        def public(folder,rec,n=n):
            va=load_dataset(ROOT/'data/C/validation.jsonl',official,'C');verify_split(tr,va);vg=metadata('C','validation');vs=stages('C',rows('C','validation'));parent=load_model(ROOT/'artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz');ref=measured('C',parent,va,vg,vs);m=attach_interval_route(parent,RULES[n]);m.save(folder/'checkpoint.npz');restored=enable_interval_route(load_model(folder/'checkpoint.npz'));np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('C',restored,va,vg,vs);g=checks('C',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g['pass'],flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'rule':RULES[n],'fit':'rule frozen only from training-device OOF; original two head weights reused','selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'C-'+n+'-public',{**config,'frozen_rule':RULES[n]},public)
    print('COMPLETE',study,'PUBLIC_ELIGIBLE',eligible,flush=True)
if __name__=='__main__':main()
