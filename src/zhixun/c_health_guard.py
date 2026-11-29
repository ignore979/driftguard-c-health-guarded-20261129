"""Require a new health head to beat its same-round complete base before publication."""
import copy
import numpy as np
from zhixun.generalization_readout import GeneralizationReadoutModel
from zhixun.c_health_route import KEY as ROUTE
from zhixun.c_health_projection import KEY as HEALTH
def choose_health_or_complete_base(model,panel,measure):
    if ROUTE not in model.meta:return model,{'result':'not_applicable'}
    base=copy.deepcopy(model);base.meta.pop(ROUTE);base.meta.pop(HEALTH)
    if hasattr(base,'health_booster'):del base.health_booster
    base.__class__=GeneralizationReadoutModel
    _,old=measure('C',base,panel);_,new=measure('C',model,panel);a,b=old['overall'],new['overall']
    checks={'rmse_strict':b['rmse']<a['rmse']-1e-9,'mae_not_worse':b['mae']<=a['mae']+1e-9,'NASA_not_worse':b['nasa_reference_sum']<=a['nasa_reference_sum']}
    near_old=old.get('lifetime',{}).get('0-50');near_new=new.get('lifetime',{}).get('0-50');checks['near_evidence_present']=near_old is not None and near_new is not None
    if checks['near_evidence_present']:
        for key in ('rmse','overestimate_p95'):checks['near_'+key]=near_new[key]<=near_old[key]+1e-9
    ca,cb=old.get('conditions',{}),new.get('conditions',{});checks['condition_evidence_present']=bool(ca) and set(ca)==set(cb)
    if checks['condition_evidence_present']:
        va=np.array([ca[k]['rmse'] for k in ca]);vb=np.array([cb[k]['rmse'] for k in ca]);checks['worst_condition_not_worse']=float(vb.max())<=float(va.max())+1e-9;checks['mean_condition_not_worse']=float(vb.mean())<=float(va.mean())+1e-9;checks['each_condition_within_half_percent']=bool(np.all(vb<=va*1.005+1e-9))
    la,lb=old.get('long_life'),new.get('long_life')
    if la is not None or lb is not None:checks['long_life_not_worse']=la is not None and lb is not None and lb['rmse']<=la['rmse']+1e-9
    use=all(checks.values())
    return (model if use else base),{'result':'new_health_selected' if use else 'complete_base_retained','checks':checks,'old_complete_metrics':old,'new_health_metrics':new,'scope':'same actual public panel and native state; evaluation only; no validation fitting','requires_host_and_fixed_sampler_approval':True}
