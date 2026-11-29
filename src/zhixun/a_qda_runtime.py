"""One fixed train-only QDA proposal from the complete same-round A candidate."""
import time
import numpy as np
from zhixun.gas_current_qda import fit_current_qda
from zhixun.a_gas_runtime import HEAD_KEY

def guarded_qda_candidate(parent,standard,training,panel,measure,deadline):
    info={'strategy':'score_aligned_early_Toluene_QDA_guard','alpha':.15,'shrinkage':.5,'toluene_only':True,'seed':42,'native_Adam_steps_added':0,'score_alignment':'apply at first complete gas head instead of waiting until round10'}
    if time.monotonic()>=deadline:return standard,{**info,'result':'deadline_retained_standard'}
    counts=np.bincount(training.y,minlength=6)
    if np.any(counts<3):return standard,{**info,'result':'insufficient_class_support_retained_standard','class_support':counts.tolist()}
    if HEAD_KEY not in standard.meta:return standard,{**info,'result':'standard_has_no_complete_gas_head'}
    proposal,fit=fit_current_qda(standard,training.x,training.y,alpha=.15,toluene_only=True)
    a,ad=measure('A',parent,panel);b,bd=measure('A',proposal,panel);c,cd=measure('A',standard,panel)
    labels=parent.meta['classes'];tol='Toluene'
    checks={'macro_f1_strict_vs_parent':b['macro_f1']>a['macro_f1']+1e-12,'macro_f1_strict_vs_standard':b['macro_f1']>c['macro_f1']+1e-12,'accuracy_not_worse_vs_parent':b['accuracy']>=a['accuracy'],'accuracy_not_worse_vs_standard':b['accuracy']>=c['accuracy'],'Toluene_has_public_support':cd[tol]['support']>0,'Toluene_precision_not_worse_vs_standard':bd[tol]['precision']>=cd[tol]['precision'],'Toluene_recall_not_worse_vs_standard':bd[tol]['recall']>=cd[tol]['recall'],'worst_present_class_F1_not_worse_vs_standard':min(bd[k]['f1'] for k in labels if cd[k]['support']>0)>=min(cd[k]['f1'] for k in labels if cd[k]['support']>0)}
    for k in labels:
        if cd[k]['recall']>0:checks['positive_recall_'+k]=bd[k]['recall']>0
    passed=all(checks.values())
    return (proposal if passed else standard),{**info,'fit':fit,'checks':checks,'parent_reference':a,'candidate':b,'standard_candidate':c,'public_class_support':{k:cd[k]['support'] for k in labels},'result':'early_QDA_selected' if passed else 'standard_retained','host_and_Sampler_still_required':True}
