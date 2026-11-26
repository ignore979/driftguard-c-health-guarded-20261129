"""Complete C proposals from a separately confirmed native search trajectory."""
import time
from zhixun.c_boost_runtime import fit_bounded_boost
from zhixun.c_risk_calibration import risk_calibrate
from zhixun.generalization_readout import fit_readout,KEY

def complete_candidate(raw,training,index,deadline):
    if KEY in raw.meta:raise ValueError('C raw search unexpectedly contains a deployed readout')
    model=raw;report={'strategy':'train_only_generalization_readout','source':'separately_confirmed_native_CPU_search',
                      'validation_fit_rows':0,'complete_candidate_gate_required':True}
    if index==10:
        model,report['legacy_final_residual']=fit_bounded_boost(model,training.x,training.y,deadline=deadline)
        report['train_only_risk_calibration']=risk_calibrate(model,training.x,training.y,deadline)
    model,report['readout_fit']=fit_readout(model,training.x,training.y,feature_mode='condition',target='residual',
                                         share=.5,deadline=deadline)
    model.meta[KEY]['up_ceiling']=250.
    report['positive_action_ceiling']=250.
    return model,report
