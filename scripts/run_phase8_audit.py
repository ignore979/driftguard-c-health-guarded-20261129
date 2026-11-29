"""Registered fixed public baselines, invalid-control audit, and exact CPU-cache comparison."""
from pathlib import Path
from datetime import UTC,datetime
import sys,os,time,json,copy,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from run_phase2_models import rows,stages,measured
from run_takeover_study import record,metadata,scalar_points
from zhixun.contest_next_runtime import load_model
from zhixun.prediction_runtime import load_prediction_model
from zhixun.data import load_dataset,verify_inputs,verify_split,write_json,digest
from zhixun.c_cached_health import enable_cached_health
from zhixun.a_gas_runtime import HEAD_KEY
from zhixun.c_round_model import OPERATING_SETTING

def main():
    study=ROOT/'artifacts'/f'abc-study-phase8-audit-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    selected=json.loads((ROOT/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'))['selected_checkpoints'];selected['C']='artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz'
    config={'seed':42,'source_sha256':digest(Path(__file__)),'cache_source_sha256':digest(ROOT/'src/zhixun/c_cached_health.py'),'probe_source_sha256':digest(ROOT/'scripts/phase8_cold_probe.py'),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'comparison':'official checkpoint and current phase7 fixed-public baselines; old guard-control audit; exact C cached-decoder prediction and CPU comparison','scope':'fixed authorized public; no new hidden/platform/formal evaluation','sampler_control':json.loads((ROOT/'configs/phase7_sampler_reference.json').read_text(encoding='utf-8'))['sampler_checkpoint_path'],'sampler_calls':0,'public_fit_rows':0,'hidden_fit_rows':0,'new_annotations':0,'cache_adoption_conditions':'all23049 outputs bitwise identical, checkpoint bytes unchanged; warm per-case CPU median at least5percent lower, cold CPU median no more3percent higher; no metric regressions','selected_checkpoints':selected}
    write_json(study/'registration.json',config);print('STUDY',study,flush=True)
    loaded={}
    for task in 'ABC':
        official=load_model(ROOT/f'data/{task}/checkpoint.npz');tr,va=[load_dataset(ROOT/f'data/{task}/{s}.jsonl',official,task) for s in ('train','validation')];verify_split(tr,va);g=metadata(task,'validation');st=stages(task,rows(task,'validation'));current=load_model(ROOT/selected[task]);loaded[task]=(official,current,va,g,st)
        def baseline(folder,rec,task=task,official=official,current=current,va=va,g=g,st=st):
            result={}
            for i,(name,model) in enumerate((('official_start',official),('retained_phase7',current))):
                start=time.process_time();v=measured(task,model,va,g,st);v['batch_predict_and_metrics_cpu_seconds']=time.process_time()-start;result[name]=v;rec.log(i,scalar_points(v,name))
            print('BASELINE',task,result['retained_phase7']['overall'],flush=True)
            return result
        record(study,task+'-official-vs-retained-public',{**config,'task':task,'data':verify_inputs(task,ROOT)},baseline)
    def control_audit(folder,rec):
        parent=loaded['A'][1];items=[]
        for prefix in ('a-study-phase8-guarded-qda-','a-study-phase8-toluene-qda-fixed-'):
            for top in (ROOT/'artifacts').glob(prefix+'*'):
                for p in top.glob('*/checkpoint.npz'):
                    candidate=load_model(p);result=json.loads((p.parent/'result.json').read_text(encoding='utf-8'));changed=candidate.meta[HEAD_KEY]!=parent.meta[HEAD_KEY];items.append({'checkpoint':str(p.relative_to(ROOT)),'sha256':digest(p),'claimed_parent_readout_changed':changed,'original_selected':result['selected'],'interpretation':'invalid evidence for exact-parent-preserving strategy; original measured complete-candidate metrics remain real and failed adoption'})
        if not items or not all(x['claimed_parent_readout_changed'] and x['original_selected']=='parent' for x in items):raise ValueError('Unexpected old guard audit state')
        rec.log(0,{'audit/invalid_parent_preservation_runs':len(items),'audit/bad_candidates_deployed':0,'audit/fixed_in_separate_state_guard':1})
        return {'findings':items,'original_logs_preserved':True,'fix':'gas_frozen_qda_guard.py keeps parent head/calibration and proposal head in separate metadata; invariant tests and actual replays retained','selected':'retain_phase7'}
    record(study,'A-parent-control-implementation-audit',{**config,'task':'A','data':verify_inputs('A',ROOT)},control_audit)
    def cache_trial(folder,rec):
        official,current,va,g,st=loaded['C'];old=load_prediction_model(ROOT/selected['C']);new=enable_cached_health(copy.deepcopy(old));before=old.predict(va.x);after=new.predict(va.x)
        np.testing.assert_array_equal(before,after);metrics=measured('C',new,va,g,st);regimes=np.rint(va.x[:,current.meta['paths'].index(OPERATING_SETTING)]).astype(int);cases={}
        for case in (0,20):
            available=np.flatnonzero(regimes==case);ix=np.random.default_rng(42).choice(available,size=min(384,len(available)),replace=False);warm={'reference':[],'cached':[]};models={'reference':old,'cached':new}
            for repeat in range(8):
                order=('reference','cached') if repeat%2==0 else ('cached','reference')
                for mode in order:
                    start=time.process_time_ns()
                    for i in ix:models[mode].predict(va.x[i:i+1])
                    warm[mode].append((time.process_time_ns()-start)/1e9)
            rowfile=folder/f'condition{case}.npy';np.save(rowfile,va.x[ix[:1]],allow_pickle=False);cold={'reference':[],'cached':[]}
            for repeat in range(6):
                order=('reference','cached') if repeat%2==0 else ('cached','reference')
                for mode in order:
                    p=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'scripts/phase8_cold_probe.py'),str(ROOT/selected['C']),str(rowfile),mode],cwd=ROOT,capture_output=True,encoding='utf-8',timeout=45,check=True);value=json.loads(p.stdout);np.testing.assert_allclose(value['value'],before[ix[0]],rtol=0,atol=1e-12);cold[mode].append(value)
            a=float(np.median(warm['reference']));b=float(np.median(warm['cached']));ca=float(np.median([x['cpu_seconds'] for x in cold['reference']]));cb=float(np.median([x['cpu_seconds'] for x in cold['cached']]));cases[str(case)]={'warm':warm,'warm_rows_per_repeat':len(ix),'warm_cpu_reference_median':a,'warm_cpu_cached_median':b,'warm_CPU_reduction_percent':100*(1-b/a),'cold':cold,'cold_CPU_reference_median':ca,'cold_CPU_cached_median':cb,'cold_CPU_change_percent':100*(cb/ca-1)}
            rec.log(case,{f'condition{case}/warm_CPU_reduction_percent':100*(1-b/a),f'condition{case}/cold_CPU_change_percent':100*(cb/ca-1)});print('RESOURCE',case,'WARM_REDUCTION',100*(1-b/a),'COLD_CHANGE',100*(cb/ca-1),flush=True)
        gate={'all_public_bitwise_identical':bool(np.array_equal(before,after)),'warm_each_case_reduced5percent':all(c['warm_CPU_reduction_percent']>=5 for c in cases.values()),'cold_each_case_within3percent':all(c['cold_CPU_change_percent']<=3 for c in cases.values())};passed=all(gate.values());rec.log(99,{**scalar_points(metrics,'candidate'),'decision/adopted':int(passed)})
        return {'current':measured('C',old,va,g,st),'candidate':metrics,'cases':cases,'gate':{'pass':passed,'checks':gate},'selected':'cached_decoder' if passed else 'original_decoder','checkpoint_sha256_unchanged':digest(ROOT/selected['C']),'scope':'Windows host CPU, warm one-row cached-process and cold fresh-process; not Linux/platform total CPU; no quality gain claimed'}
    record(study,'C-exact-prediction-cache-resource',{**config,'task':'C','data':verify_inputs('C',ROOT)},cache_trial)
    write_json(ROOT/'artifacts/phase8-audit-pointer.json',{'study':str(study.relative_to(ROOT))});print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
