"""One fixed train-only QDA proposal from the confirmed parent; public risk gates precede host choice."""
import time
import numpy as np
from zhixun.gas_current_qda import fit_current_qda

def guarded_qda_candidate(parent,standard,training,panel,measure,deadline):
    info={'strategy':'fixed_current_Toluene_QDA_same_round_guard','alpha':.15,'shrinkage':.5,'toluene_only':True,'seed':42,'native_Adam_steps_added':0}
    if time.monotonic()>=deadline:return standard,{**info,'result':'deadline_retained_standard'}
    counts=np.bincount(training.y,minlength=6)
    if np.any(counts<3):return standard,{**info,'result':'insufficient_class_support_retained_standard','class_support':counts.tolist()}
    proposal,fit=fit_current_qda(parent,training.x,training.y,alpha=.15,toluene_only=True)
    a,ad=measure('A',parent,panel);b,bd=measure('A',proposal,panel);c,cd=measure('A',standard,panel)
    labels=parent.meta['classes'];tol='Toluene'
    checks={'macro_f1_strict':b['macro_f1']>a['macro_f1']+1e-12,'accuracy_not_worse':b['accuracy']>=a['accuracy'],'Toluene_has_public_support':ad[tol]['support']>0,'Toluene_precision_not_worse':bd[tol]['precision']>=ad[tol]['precision'],'Toluene_recall_not_worse':bd[tol]['recall']>=ad[tol]['recall'],'worst_present_class_F1_not_worse':min(bd[k]['f1'] for k in labels if ad[k]['support']>0)>=min(ad[k]['f1'] for k in labels if ad[k]['support']>0)}
    for k in labels:
        if ad[k]['recall']>0:checks['positive_recall_'+k]=bd[k]['recall']>0
    standard_eligible=c['macro_f1']>a['macro_f1']+1e-12 and c['accuracy']>=a['accuracy']
    if standard_eligible:checks['not_worse_than_eligible_standard_F1']=b['macro_f1']>=c['macro_f1'];checks['not_worse_than_eligible_standard_accuracy']=b['accuracy']>=c['accuracy']
    passed=all(checks.values())
    return (proposal if passed else standard),{**info,'fit':fit,'checks':checks,'reference':a,'candidate':b,'standard_candidate':c,'public_class_support':{k:ad[k]['support'] for k in labels},'result':'new_QDA_selected' if passed else 'standard_retained','host_and_Sampler_still_required':True}
