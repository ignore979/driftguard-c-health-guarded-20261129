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
from zhixun.b_group_minimax import RECIPES,fit_group_minimax
def main():
    official=load_model(ROOT/'data/B/checkpoint.npz');tr=load_dataset(ROOT/'data/B/train.jsonl',official,'B');tg=metadata('B','train');ts=stages('B',rows('B','train'));cfg=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))
    cached=ROOT/'artifacts/b-study-generalization-20261126T135751/B-train-CV';prior=json.loads((cached/'result.json').read_text(encoding='utf-8'));study=ROOT/'artifacts'/f'b-study-phase8-minimax-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    config={'task':'B','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'model_source_sha256':digest(ROOT/'src/zhixun/b_group_minimax.py'),'data':verify_inputs('B',ROOT),'recipes':RECIPES,
      'comparison':'confirmed native+safety parent; smooth maximum normalized per-bearing training risk; asymmetric near-failure loss; original native output layer with no added inference model',
      'selection':'all9 outer held bearings; each native output-layer fit excludes its outer held bearing; freeze top2 before public; public opens only if full LOBO gates pass',
      'adoption_conditions':'strict RMSE gain, MAE,worst bearing,near<100 RMSE/P95,long-life nonregression, no bearing RMS deterioration beyond0.5percent; same public gates',
      'sampler_control':json.loads((ROOT/'configs/research_phase6_20261129.json').read_text(encoding='utf-8'))['selected_sampler'],'sampler_calls':0,'teacher_scope':'no teachers used; fold-specific native parent provenance preserved','public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0}
    write_json(study/'registration.json',config);shutil.copy2(Path(__file__),study/'registered_script.py');shutil.copy2(ROOT/'src/zhixun/b_group_minimax.py',study/'registered_model.py');print('STUDY',study,flush=True)
    def cv(folder,rec):
        pred={n:np.zeros(len(tr.y)) for n in ('reference',*RECIPES)};folds=[]
        for i,key in enumerate(np.unique(tg)):
            mask=tg==key;fit,held=subset(tr,~mask),subset(tr,mask);assert prior['folds'][i]['held_groups']==[key]
            base=load_model(cached/f'fold_{i}_parent.npz');pred['reference'][mask]=base.predict(held.x);evidence=[];fits={}
            for n,r in RECIPES.items():
                m,info=fit_group_minimax(base,fit.x,fit.y,tg[~mask],**r);pred[n][mask]=m.predict(held.x);rmse=float(np.sqrt(np.mean((pred[n][mask]-held.y)**2)));fits[n]={'fit':info,'rmse':rmse};rec.log(i,{f'{n}/{key}/rmse':rmse});print('LOBO',key,n,rmse,flush=True)
            folds.append({'fold':i,'held_bearing':key,'teacher_evidence':evidence,'fits':fits});write_json(folder/'fold_progress.json',folds)
        stats={n:aggregate('B',p,tr,tg,ts,official) for n,p in pred.items()};gates={n:checks('B',stats['reference'],stats[n]) for n in RECIPES};ranking=sorted(RECIPES,key=lambda n:(not gates[n]['pass'],stats[n]['overall']['rmse']+.2*stats[n]['stage_summary']['worst_main']));frozen=ranking[:2]
        for i,(n,v) in enumerate(stats.items()):rec.log(50+i,scalar_points(v,n))
        np.savez_compressed(folder/'oof_predictions.npz',y=tr.y,**pred);write_json(folder/'frozen_before_public.json',frozen);print('RANK',[(n,gates[n]['pass'],stats[n]['overall']['rmse']) for n in ranking],flush=True)
        return {'metrics':stats,'gates':gates,'ranking':ranking,'frozen':frozen,'folds':folds}
    selected=record(study,'B-minimax-output-nine-bearing-CV',config,cv);write_json(study/'frozen_recipes.json',selected['frozen']);eligible=[n for n in selected['frozen'] if selected['gates'][n]['pass']];write_json(study/'public_opening_decision.json',{'eligible':eligible,'public_opened':bool(eligible)})
    for n in eligible:
        def public(folder,rec,n=n):
            va=load_dataset(ROOT/'data/B/validation.jsonl',official,'B');verify_split(tr,va);vg=metadata('B','validation');vs=stages('B',rows('B','validation'));base=load_model(ROOT/cfg['selected_checkpoints']['B']);ref=measured('B',base,va,vg,vs);evidence=[];m,info=fit_group_minimax(base,tr.x,tr.y,tg,**RECIPES[n]);m.save(folder/'checkpoint.npz');restored=load_model(folder/'checkpoint.npz');np.testing.assert_array_equal(m.predict(va.x),restored.predict(va.x));v=measured('B',restored,va,vg,vs);g=checks('B',ref,v);rec.log(0,scalar_points(ref,'reference'));rec.log(1,{**scalar_points(v,'candidate'),'decision/adopted':int(g['pass'])});print('PUBLIC',n,v['overall'],'PASS',g,flush=True)
            return {'reference':ref,'candidate':v,'gate':g,'fit':info,'teacher_evidence':evidence,'selected':'candidate' if g['pass'] else 'parent','checkpoint_sha256':digest(folder/'checkpoint.npz')}
        record(study,'B-'+n+'-fixed-public',{**config,'frozen':n},public)
    print('COMPLETE',study,'PUBLIC_ELIGIBLE',eligible,flush=True)
if __name__=='__main__':main()
