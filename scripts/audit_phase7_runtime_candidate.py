from pathlib import Path
from datetime import UTC,datetime
import os,sys,json,copy,subprocess,time,shutil
r=Path.cwd();sys.path[:0]=[str(r/'src'),str(r/'scripts'),str(r/'.research-deps')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from zhixun.contest_next_runtime import load_model
from zhixun.generalization_readout import GeneralizationReadoutModel
from zhixun.data import load_dataset,verify_inputs,write_json,digest
from zhixun.c_model import c_metrics
from run_phase2_models import measured,rows,stages
from run_takeover_study import record,metadata,scalar_points
from run_generalization_study import checks
def main():
    study=r/'artifacts'/f'abc-study-phase7-runtime-audit-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir();paths={'linux':'artifacts/c-study-sdk-20261129T021204-ecbc/C-docker-fixture','sampler_windows':'artifacts/c-study-sdk-20261129T021248-2487/C-sampler'};official=load_model(r/'data/C/checkpoint.npz');data=load_dataset(r/'data/C/validation.jsonl',official,'C');groups=metadata('C','validation');phase=stages('C',rows('C','validation'))
    config={'task':'C','seed':42,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':digest(Path(__file__)),'data':verify_inputs('C',r),'sources':paths,'comparison':'Linux new SDK and Windows real-Sampler runs are separately scoped; exact-ancestry confirmed readout versus routed health readout; no fitting in this audit','adoption_conditions':'Linux current-checkpoint AND same-ancestry quality gates; report resource changes; independent trial image only','resource_scope':'six alternating fresh Python processes per model and regime0/20 inside same Linux image with sources and checkpoints on tmpfs; wall includes child startup; not platform total CPU','new_annotations':0,'sampler_training_in_this_round':False}
    def operation(folder,rec):
        metrics={};newmodel=None
        confirmed=load_model(r/'artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture/checkpoint.npz');reference=measured('C',confirmed,data,groups,phase);rec.log(0,scalar_points(reference,'current_confirmed'))
        for i,(name,p) in enumerate(paths.items()):
            source=r/p;d=json.loads((source/'result.json').read_text(encoding='utf-8'));m=load_model(source/'checkpoint.npz');v=measured('C',m,data,groups,phase);old=copy.deepcopy(m);old.meta.pop('dg_c_health_projection_v1');old.meta.pop('dg_c_binary_health_route_v1');del old.health_booster;old.__class__=GeneralizationReadoutModel;a=measured('C',old,data,groups,phase);g=checks('C',a,v)
            for field in ('params','first','second'):
                for key,value in getattr(m,field).items():np.testing.assert_array_equal(value,getattr(old,field)[key])
            valid=correct=consistent=0;tokens={'input':0,'output':0};cpu=wall=0.
            for row in d['rounds']:
                response=json.loads(row['model_response']);expected='candidate' if row['eligible'] and row['host_vote']!='reject' else 'parent';valid+=int(set(response)=={'select','reason'});correct+=int(response['select']==expected);text=response['reason'].lower();consistent+=int(not(response['select']=='candidate' and ('checks failed' in text or 'retain parent' in text)))
                call=row['sampler_call'];tokens['input']+=call.get('input_tokens',0);tokens['output']+=call.get('output_tokens',0);cpu+=row.get('resources',{}).get('cpu_seconds',0);wall+=row['elapsed_seconds']
            metrics[name]={'actual_selected':v,'same_native_base_head':a,'same_native_gate':g,'versus_retained_Linux_checkpoint_gate':checks('C',reference,v) if name=='linux' else 'not_cross_abi_gate','selected_rounds':d['selected_rounds'],'decisions':{'rows':len(d['rounds']),'valid':valid,'correct':correct,'reason_consistent':consistent},'model_tokens':tokens,'round_cpu_seconds':cpu,'round_wall_seconds':wall,'source_result_sha256':digest(source/'result.json')};rec.log(i+1,{**scalar_points(v,name+'/new'),**scalar_points(a,name+'/same_native_old'),**scalar_points(tokens,name+'/tokens')})
            if name=='linux':
                newmodel=m
                for label,obj in [('base',old),('new',m)]:
                    target=folder/label;target.mkdir();obj.save(target/'checkpoint.npz')
        selected=metrics['linux'];release=selected['same_native_gate']['pass'] and selected['versus_retained_Linux_checkpoint_gate']['pass'];print('LINUX_QUALITY_PASS',release,flush=True)
        rawrows=rows('C','validation');setting=newmodel.meta['paths'].index('[["key","settings"],["index",0]]');regime=np.rint(data.x[:,setting]).astype(int);cases={str(k):{'task':'regression','inputs':rawrows[int(np.flatnonzero(regime==k)[0])]['inputs']} for k in (0,20)};write_json(folder/'cases.json',cases)
        worker="""import json,time,sys
t=time.process_time();w=time.perf_counter()
from types import SimpleNamespace
from zhixun.prediction_runtime import predict
row=json.loads(open('/tmp/data/cases.json',encoding='utf-8').read())[sys.argv[2]]
answer=predict(SimpleNamespace(**row),'/tmp/data/'+sys.argv[1])
print(json.dumps({'cpu_seconds':time.process_time()-t,'wall_seconds':time.perf_counter()-w,'answer':answer}))
"""
        (folder/'worker.py').write_text(worker,encoding='utf-8')
        parent="""import os,sys,json,subprocess,shutil,time
os.makedirs('/tmp/data',exist_ok=True)
for n in ('base','new'):shutil.copytree('/audit/'+n,'/tmp/data/'+n)
shutil.copy2('/audit/cases.json','/tmp/data/cases.json');shutil.copy2('/audit/worker.py','/tmp/worker.py')
results={}
for case in ('0','20'):
 results[case]={n:[] for n in ('base','new')}
 for block in range(6):
  for model in (('base','new') if block%2==0 else ('new','base')):
   start=time.perf_counter();p=subprocess.run([sys.executable,'-B','/tmp/worker.py',model,case],capture_output=True,text=True,check=True);row=json.loads(p.stdout);row['child_total_wall_seconds']=time.perf_counter()-start;results[case][model].append(row)
print(json.dumps(results))
"""
        (folder/'cold_driver.py').write_text(parent,encoding='utf-8');tag='driftguard-c-health-route:20261129'
        cmd=['docker','run','--rm','--read-only','--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--tmpfs','/tmp:rw,nosuid,size=128m','--mount',f'type=bind,source={folder.resolve()},target=/audit,readonly','--entrypoint','python3',tag,'/audit/cold_driver.py']
        observed=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',timeout=180,check=True);cold=json.loads(observed.stdout);write_json(folder/'cold_results.json',cold);summary={}
        for case,models in cold.items():
            summary[case]={n:{key:float(np.median([row[key] for row in values])) for key in ('cpu_seconds','wall_seconds','child_total_wall_seconds')} for n,values in models.items()}
            rec.log(20+int(case),scalar_points(summary[case],'regime'+case))
        return {'scope':config,'metrics':metrics,'retained_checkpoint_metrics':reference,'cold_prediction':summary,'linux_quality_pass':release,'production_adopted':False,'trial_candidate_verified':release,'resource_scope':config['resource_scope']}
    result=record(study,'C-runtime-quality-and-cold-resource',config,operation);write_json(r/'artifacts/phase7-runtime-audit-pointer.json',{'study':str(study.relative_to(r))});print('COMPLETE',study,flush=True)
if __name__=='__main__':main()
