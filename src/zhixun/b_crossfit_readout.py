"""Distill nested held-bearing teachers into the unchanged native B output layer."""
import copy
import numpy as np
RECIPES={
 'readout-only':dict(mixture=0.,penalty=.1,step=.25),
 'teacher10':dict(mixture=.1,penalty=.1,step=.25),
 'teacher25':dict(mixture=.25,penalty=.1,step=.25),
 'teacher25-conservative':dict(mixture=.25,penalty=.4,step=.25),
 'teacher25-strong':dict(mixture=.25,penalty=.1,step=.5)}
def fit_crossfit_readout(parent,x,y,teacher,*,mixture=.25,penalty=.1,step=.25):
    if parent.meta.get('profile')!='B' or teacher.shape!=y.shape or x.shape!=(len(y),len(parent.mean)) or not len(y) or not np.isfinite(teacher).all() or not np.isfinite(y).all() or np.any(y<0) or not 0<=mixture<=.5 or penalty<=0 or not 0<step<=1:raise ValueError('Invalid crossfit readout')
    target=np.where(y<100,y,y+mixture*np.clip(teacher-y,-250,250));hidden,raw=parent.forward(parent.normalized(x));design=np.c_[hidden,np.ones(len(x))]
    residual=(target-parent.meta['target_mean'])/parent.meta['target_scale']-raw[:,0];weights=np.where(y<100,4.,1.);weights/=weights.sum()
    gram=(design.T*weights)@design;regularization=np.eye(design.shape[1])*penalty;regularization[-1,-1]=penalty*.01
    delta=np.linalg.solve(gram+regularization,design.T@(weights*residual));m=copy.deepcopy(parent)
    m.params['w2'][:,0]+=step*delta[:-1];m.params['b2'][0]+=step*delta[-1];m.validate()
    m.meta['dg_b_crossfit_readout_v1']={'mixture':mixture,'penalty':penalty,'step':step,'teacher_error_clip_minutes':250.,'true_near_labels_retained':True,'seed':42}
    return m,{'strategy':'nested_teacher_native_output_ridge','mixture':mixture,'penalty':penalty,'step':step,'fit_rows':len(y),'teacher_clip':250.,'target_change_mean_abs_minutes':float(np.mean(abs(target-y))),'near_target_change_max':float(np.max(abs(target[y<100]-y[y<100]))) if np.any(y<100) else 0.,'hidden_scaler_optimizer_preserved':True,'optimizer_steps_added':0,'solver':'positive_definite_anchored_weighted_ridge','inference_heads_added':0}
