"""Class-balanced cross entropy anchored at the established train-only ridge head."""
import numpy as np
from zhixun.gas_gain_scheme import fit_gain_scheme,gain_views
from zhixun.a_gas_runtime import HEAD_KEY,_shape,enable_gas_head
from zhixun.stage_calibration import enable_calibration
KEY='dg_a_anchored_logistic_v1'
def anchored_loss_gradient(flat,design,target,weights,reference,penalty,smoothing):
    w=flat.reshape(reference.shape);logits=design@w;high=logits.max(axis=1,keepdims=True);exp=np.exp(logits-high);prob=exp/exp.sum(axis=1,keepdims=True)
    t=np.eye(6)[target]*(1-smoothing)+smoothing/6
    logprob=logits-high-np.log(exp.sum(axis=1,keepdims=True));diff=w-reference
    regularizer=np.ones_like(w);regularizer[-1]=.01
    loss=-np.sum(weights[:,None]*t*logprob)+penalty*.5*np.sum(regularizer*diff**2)
    gradient=design.T@(weights[:,None]*(prob-t))+penalty*regularizer*diff
    return float(loss),gradient.ravel()
def fit_anchor_logistic(parent,x,y,*,penalty=.02,smoothing=.05,group_size=1):
    if penalty not in (.002,.02,.2) or smoothing not in (0.,.05) or group_size not in (1,16):raise ValueError('Invalid anchored logistic configuration')
    noise=.04 if group_size==1 else .02
    model,info=fit_gain_scheme(parent,x,y,noise=noise,group_size=group_size,symmetric=True,share=.85);p=model.meta[HEAD_KEY]
    ax,ay=gain_views(x,y,noise=noise,group_size=group_size,symmetric=True)
    z=np.c_[np.clip((_shape(ax,np.asarray(p['scale']))-np.asarray(p['center']))/np.asarray(p['spread']),-8,8),np.ones(len(ax))]
    reference=np.asarray(p['coefficients'])/p['temperature'];weights=1/np.bincount(ay,minlength=6)[ay];weights/=weights.sum()
    from scipy.optimize import minimize
    result=minimize(anchored_loss_gradient,reference.ravel(),args=(z,ay,weights,reference,penalty,smoothing),method='L-BFGS-B',jac=True,options={'maxiter':150,'ftol':1e-10,'gtol':1e-6})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():raise ValueError('Nonfinite logistic optimization')
    p['coefficients']=result.x.reshape(reference.shape).tolist();p['temperature']=1.
    model.meta[KEY]={'penalty':penalty,'smoothing':smoothing,'group_size':group_size,'seed':42,'solver_iterations':int(result.nit),'solver_converged':bool(result.success)}
    enable_gas_head(model);enable_calibration(model)
    return model,{**info,'strategy':'class_balanced_cross_entropy_with_ridge_function_anchor',**model.meta[KEY],'objective':float(result.fun),'native_parameters_scaler_adam_preserved':True}
