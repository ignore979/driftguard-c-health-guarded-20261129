"""Complete C proposals from a separately confirmed native search trajectory."""
import time
import os
import re
import hashlib
import json
from pathlib import Path
import numpy as np
from zhixun.c_boost_runtime import fit_bounded_boost
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.generalization_readout import fit_readout,enable_readout,KEY
from zhixun.data import digest,write_json

def complete_candidate(raw,training,index,deadline,*,state=None,panel_revision='',raw_sha=''):
    if KEY in raw.meta:raise ValueError('C raw search unexpectedly contains a deployed readout')
    folder=checkpoint=receipt_file=None;cache_key='';recovery=''
    if state is not None:
        folder=state/'c-complete-proposal';folder.mkdir(exist_ok=True)
        checkpoint=folder/'checkpoint.npz';receipt_file=folder/'receipt.json'
        if folder.is_symlink() or checkpoint.is_symlink() or receipt_file.is_symlink():raise ValueError('Symlinked proposal cache')
        signature=hashlib.sha256(np.ascontiguousarray(training.x).tobytes());signature.update(np.ascontiguousarray(training.y).tobytes())
        # Fitting consumes training rows and the native parent only. A changed
        # public panel requires fresh evaluation, not refitting the same proposal.
        # This cache never stores an adoption decision or public measurements.
        identity={'raw_sha':raw_sha,'training_sha':signature.hexdigest(),
                  'kind':'final' if index==10 else 'early','source':digest(Path(__file__)),
                  'fit_sources':{name:digest(Path(__file__).parent/name) for name in
                                 ('generalization_readout.py','c_boost_runtime.py',
                                  'c_risk_calibration.py','phase2_models.py','vendor/model.py')}}
        if os.environ.get('DRIFTGUARD_C_HEALTH_ROUTE')=='1':
            identity['health_route']={'conditions':[10,20],'sources':{name:digest(Path(__file__).parent/name) for name in ('c_health_projection.py','c_health_route.py','c_robust_single_head.py')}}
        cache_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        if checkpoint.exists() and receipt_file.exists():
            saved=json.loads(receipt_file.read_text(encoding='utf-8'))
            if saved.get('cache_key')==cache_key:
                try:
                    if digest(checkpoint)!=saved['checkpoint_sha256']:raise ValueError('Proposal cache hash mismatch')
                    from zhixun.vendor.model import Model
                    from zhixun.c_boost_runtime import enable_bounded_boost
                    restored=enable_readout(enable_bounded_boost(Model.load(checkpoint)))
                    if 'dg_c_binary_health_route_v1' in restored.meta:
                        from zhixun.c_health_route import enable_health_route
                        restored=enable_health_route(restored)
                except (ValueError,KeyError,OSError) as exc:recovery=type(exc).__name__
                else:
                    return restored,{**saved['report'],'cache_hit':True,'cache_key':cache_key,
                                     'role':'unselected_proposal_revalidated_by_actual_round_gate',
                                     'requested_panel_revision':panel_revision,'requires_current_panel_gate':True}
    model=raw;report={'strategy':'train_only_generalization_readout','source':'separately_confirmed_native_CPU_search',
                      'validation_fit_rows':0,'complete_candidate_gate_required':True}
    if index==10:
        model,report['legacy_final_residual']=fit_bounded_boost(model,training.x,training.y,deadline=deadline)
        report['train_only_risk_calibration']=risk_calibrate(model,training.x,training.y,deadline)
    model,report['readout_fit']=fit_readout(model,training.x,training.y,feature_mode='condition',target='residual',
                                         share=.5,deadline=deadline)
    model.meta[KEY]['up_ceiling']=250.
    model.meta[KEY]['construction_stage']='final_with_control' if index==10 else 'early'
    report['positive_action_ceiling']=250.
    if index==10 and os.environ.get('DRIFTGUARD_C_HEALTH_ROUTE')=='1':
        parsed=[re.fullmatch(r'(fd00[1-4])_(?:train|test)_u([0-9]+)_c([0-9]+)',str(identity),re.IGNORECASE) for identity in training.ids]
        if not all(parsed):
            report['health_route']={'result':'unsupported_training_group_ids_retained_base','training_ids_used_at_prediction':False}
        else:
            groups=np.array([m.group(1).upper()+'/'+str(int(m.group(2))) for m in parsed])
            from zhixun.c_health_projection import fit_health_projection
            from zhixun.c_health_route import attach_health_route
            try:
                projected,health_info=fit_health_projection(model,training.x,training.y,groups,preset='health-random',deadline=deadline)
            except TimeoutError:
                report['health_route']={'result':'deadline_retained_completed_base','training_ids_used_at_prediction':False}
            else:
                model=attach_health_route(projected,[10,20])
                report['health_route']={'result':'candidate_requires_actual_round_gate','new_head_conditions':[10,20],'fit':health_info,'training_ids_used_for_group_weights_only':True,'training_ids_used_at_prediction':False}
    report.update(cache_hit=False,cache_key=cache_key,cache_recovery=recovery,requested_panel_revision=panel_revision,requires_current_panel_gate=True)
    if checkpoint is not None:
        pending=folder/'checkpoint.pending';model.save(pending);pending.replace(checkpoint)
        write_json(receipt_file,{'cache_key':cache_key,'checkpoint_sha256':digest(checkpoint),'report':report,
                                'role':'unselected_proposal_only_no_deployment_authorization'})
    return model,report
