"""Nested held-bearing teachers avoid introducing outer-bearing labels into training."""
from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,hashlib,subprocess,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,subset,measured,cold_parent
from run_takeover_study import record,metadata,scalar_points
from run_generalization_study import checks
from run_stage_calibration import aggregate
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset,verify_split,verify_inputs,write_json,digest
from zhixun.b_deployed_readout import RECIPES,fit_deployed_readout
def teachers(data,groups,official,excluded,folder):
    if set(groups)&set(excluded):raise ValueError('Teacher input contains the outer held bearing')
    predictions=np.zeros(len(data.y));evidence=[]
    for i,key in enumerate(np.unique(groups)):
        held=groups==key;fit=subset(data,~held);assert not set(groups[~held])&({key}|set(excluded))
        model=cold_parent('B',official,fit);predictions[held]=model.predict(data.x[held]);p=folder/f'teacher{i}.npz';model.save(p)
        evidence.append({'inner_held_bearing':key,'fit_bearings':sorted(set(groups[~held])),'excluded_outer_bearings':list(excluded),'checkpoint_sha256':digest(p),'rmse':float(np.sqrt(np.mean((predictions[held]-data.y[held])**2)))})
    np.savez_compressed(folder/'teacher_predictions.npz',y=data.y,prediction=predictions,groups=groups)
    return predictions,evidence
def reuse_teachers(i,data,groups,outer,folder):
    origin=ROOT/'artifacts/b-study-crossfit-readout-20261129T015118/B-nested-teacher-nine-bearing-CV';path=origin/f'fold{i}_teachers/teacher_predictions.npz'
    evidence=json.loads((origin/'result.json').read_text(encoding='utf-8'))['folds'][i]
    assert evidence['held_bearing']==outer and all(outer not in row['fit_bearings'] for row in evidence['teacher_evidence'])
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(a['y'],data.y);np.testing.assert_array_equal(a['groups'],groups);pred=a['prediction'].copy()
    write_json(folder/'cache_reuse.json',{'path':str(path.relative_to(ROOT)),'sha256':digest(path),'teacher_training_repeated':False})
    return pred,evidence['teacher_evidence']

def main():
    official=load_model(ROOT/'data/B/checkpoint.npz');tr=load_dataset(ROOT/'data/B/train.jsonl',official,'B');tg=metadata('B','train');ts=stages('B',rows('B','train'));cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    cached=ROOT/'artifacts/b-study-generalization-20261126T135751/B-train-CV';prior=json.loads((cached/'result.json').read_text(encoding='utf-8'));study=ROOT/'artifacts'/f'b-study-deployed-readout-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'B','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/b_deployed_readout.py'),'data':verify_inputs('B',ROOT),'recipes':RECIPES,
      'comparison':'confirmed native+safety parent; actual safety-adjusted output loss, asymmetric near-failure and long-life weights, with cached nested teachers and no additional inference model',
      'selection':'all9 outer held bearings; each teacher fits only the remaining fitting bearings excluding its inner held bearing AND outer held bearing; freeze top2 before public; public opens only if full LOBO gates pass',
      'adoption_conditions':'strict RMSE gain, MAE,worst bearing,near<100 RMSE/P95,long-life nonregression, no bearing RMS deterioration beyond0.5percent; same public gates',
      'sampler_control':json.loads((ROOT/'configs/research_phase6_20261129.json').read_text(encoding='utf-8'))['selected_sampler'],'sampler_calls':0,'teacher_scope':'same validated nested teachers reused by hash; not new annotations','teacher_cache':'artifacts/b-study-crossfit-readout-20261129T015118','public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0}
    write_json(study/'registration.json',config);shutil.copy2(Path(__file__),study/'registered_script.py');shutil.copy2(ROOT/'src/zhixun/b_deployed_readout.py',study/'registered_model.py');print('STUDY',study,flush=True)
    def cv(folder,rec):
        pred={n:np.zeros(len(tr.y)) for n in ('reference',*RECIPES)};folds=[]
        for i,key in enumerate(np.unique(tg)):
            mask=tg==key;fit,held=subset(tr,~mask),subset(tr,mask);assert prior['folds'][i]['held_groups']==[key]
            base=load_model(cached/f'fold_{i}_parent.npz');pred['reference'][mask]=base.predict(held.x);tf=folder/f'fold{i}_teachers';tf.mkdir();teacher,evidence=reuse_teachers(i,fit,tg[~mask],key,tf);fits={}
            for n,r in RECIPES.items():
                m,info=fit_deployed_readout(base,fit.x,fit.y,teacher,**r);pred[n][mask]=m.predict(held.x);rmse=float(np.sqrt(np.mean((pred[n][mask]-held.y)**2)));fits[n]={'fit':info,'rmse':rmse};rec.log(i,{f'{n}/{key}/rmse':rmse});print('LOBO',key,n,rmse,flush=True)
            folds.append({'fold':i,'held_bearing':key,'teacher_evidence':evidence,'fits':fits});write_json(folder/'fold_progress.json',folds)
        stats={n:aggregate('B',p,tr,tg,ts,official) for n,p in pred.items()};gates={n:checks('B',stats['reference'],stats[n]) for n in RECIPES};ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],stats[n]['overall']['rmse']+.2*stats[n]['stage_summary']['worst_main']));frozen=ranking[:2]
        for i,(n,v) in enumerate(stats.items()):rec.log(50+i,scalar_points(v,n))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**pred);write_json(folder/'frozen_before_public.json',frozen);print('RANK',[(n,gates[n]['pass'],stats[n]['overall']['rmse']) for n in ranking],flush=True)
        return {'metrics':stats,'gates':gates,'ranking':ranking,'frozen':frozen,'folds':folds}
    selected=record(study,'B-deployed-output-nine-bearing-CV',config,cv);write_json(study/'frozen_recipes.json',selected['frozen']);eligible=[n for n in selected['frozen'] if selected['gates'][n]['pass']];write_json(study/'public_opening_decision.json',{'eligible':eligible,'public_opened':bool(eligible)})
    for n in eligible:
        def public(folder,rec,n=n):
            va=load_dataset(ROOT/'data/B/validation.jsonl',official,'B');verify_split(tr,va);vg=metadata('B','validation');vs=stages('B',rows('B','validation'));base=load_model(ROOT/cfg['selected_checkpoints']['B']);ref=measured('B',base,va,vg,vs);tf=folder/'teachers';tf.mkdir();teacher,evidence=teachers(tr,tg,official,[],tf);m,info=fit_deployed_readout(base,tr.x,tr.y,teacher,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('B',restored,va,vg,vs);g=checks('B',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'teacher_evidence':evidence,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'B-'+n+'-fixed-public',{**config,'frozen':n},public)
    print('COMPLETE',study,'PUBLIC_ELIGIBLE',eligible,flush=True)
if __name__=='__main__':main()
