"""Minimize smooth worst relative held-bearing proxy risk through the native output layer."""
import copy
import numpy as np
from zhixun.stage_calibration import SAFETY_KEY
from zhixun.phase2_models import physical_features
RECIPES={f'minimax-t{t}-near{a}':dict(temperature=t,asymmetry=a) for t in (1.,4.,12.) for a in (4.,16.)}

def group_objective(delta,design,raw,y,scale,mean,risk,group_index,reference,temperature,asymmetry,penalty):
    native=(raw+design@delta)*scale+mean;positive=np.maximum(native,0);pred=positive-risk*np.maximum(positive-100,0)
    error=(pred-y)/scale;weights=np.where((y<100)&(error>0),asymmetry,1.)
    slope=np.where(native>0,np.where(native>100,1-risk,1.),0.)
    count=np.bincount(group_index);mse=np.bincount(group_index,weights=weights*error**2)/count
    relative=mse/reference;v=temperature*relative;maximum=v.max();exp=np.exp(v-maximum);mix=exp/exp.sum()
    value=(maximum+np.log(exp.mean()))/temperature+np.dot(penalty,delta**2)
    row=2*mix[group_index]/reference[group_index]/count[group_index]*weights*error*slope
    return float(value),design.T@row+2*penalty*delta

def fit_group_minimax(parent,x,y,groups,*,temperature=4.,asymmetry=4.):
    if (temperature,asymmetry) not in [(r['temperature'],r['asymmetry']) for r in RECIPES.values()] or parent.meta.get('profile')!='B' or len(groups)!=len(y) or SAFETY_KEY not in parent.meta:raise ValueError('Invalid minimax input')
    hidden,output=parent.forward(parent.normalized(x));design=np.c_[hidden,np.ones(len(x))];raw=output[:,0];scale=parent.meta['target_scale'];mean=parent.meta['target_mean'];p=parent.meta[SAFETY_KEY]
    q=parent.failure_booster.predict(physical_features(parent,x),num_threads=1);risk=p['strength']*np.clip((q-p['threshold'])/(1-p['threshold']),0,1)
    keys,index=np.unique(groups,return_inverse=True);error=(parent.predict(x)-y)/scale
    reference=np.maximum(np.bincount(index,weights=error**2)/np.bincount(index),.0025)
    penalty=np.full(design.shape[1],.2);penalty[-1]=.002
    from scipy.optimize import minimize
    result=minimize(group_objective,np.zeros(design.shape[1]),args=(design,raw,y,scale,mean,risk,index,reference,temperature,asymmetry,penalty),method='L-BFGS-B',jac=True,options={'maxiter':120,'ftol':1e-12,'gtol':1e-7})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():raise ValueError('Nonfinite minimax result')
    model=copy.deepcopy(parent);step=.25;model.params['w2'][:,0]+=step*result.x[:-1];model.params['b2'][0]+=step*result.x[-1];model.validate()
    info={'strategy':'smooth_max_relative_bearing_risk_native_readout','temperature':temperature,'asymmetry':asymmetry,'seed':42,'step':step,'train_bearings':keys.tolist(),'fit_rows':len(y),'iterations':int(result.nit),'converged':bool(result.success),'objective':float(result.fun),'inference_heads_added':0,'hidden_scaler_Adam_preserved':True}
    model.meta['dg_b_group_minimax_v1']=info
    return model,info
