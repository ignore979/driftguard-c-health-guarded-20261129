"""Optimize B's actual safety-adjusted output with asymmetric near-failure loss."""
import copy
import numpy as np
from zhixun.stage_calibration import SAFETY_KEY
from zhixun.phase2_models import physical_features
RECIPES={f'deployed-a{a}-long{l}':dict(mixture=.25,penalty=.1,step=.25,asymmetry=a,long_weight=l) for a in (8.,16.,32.) for l in (1.,2.)}
RECIPES['deployed-no-teacher']=dict(mixture=0.,penalty=.1,step=.25,asymmetry=16.,long_weight=1.)
def fit_deployed_readout(parent,x,y,teacher,*,mixture=.25,penalty=.1,step=.25,asymmetry=16.,long_weight=1.):
    if parent.meta.get('profile')!='B' or SAFETY_KEY not in parent.meta or teacher.shape!=y.shape or x.shape!=(len(y),len(parent.mean)) or not len(y) or not np.isfinite(teacher).all() or not np.isfinite(y).all() or np.any(y<0) or not 0<=mixture<=.5 or penalty<=0 or not 0<step<=1 or asymmetry<1 or long_weight<1:raise ValueError('Invalid deployed B readout')
    hidden,raw=parent.forward(parent.normalized(x));design=np.c_[hidden,np.ones(len(x))];scale=parent.meta['target_scale'];mean=parent.meta['target_mean'];p=parent.meta[SAFETY_KEY]
    q=parent.failure_booster.predict(physical_features(parent,x),num_threads=1);risk=p['strength']*np.clip((q-p['threshold'])/(1-p['threshold']),0,1)
    target=np.where(y<100,y,y+mixture*np.clip(teacher-y,-250,250));base_weight=np.where(y>1000,long_weight,1.);base_weight/=base_weight.sum();regularization=np.full(design.shape[1],penalty);regularization[-1]*=.01
    def evaluate(delta):
        native=(raw[:,0]+design@delta)*scale+mean;positive=np.maximum(native,0);pred=positive-risk*np.maximum(positive-100,0);error=(pred-target)/scale
        weight=base_weight*np.where((y<100)&(error>0),asymmetry,1.);slope=np.where(native>0,np.where(native>100,1-risk,1.),0.)
        return float(np.dot(weight,error**2)+np.dot(regularization,delta**2)),error,weight,slope
    delta=np.zeros(design.shape[1]);trace=[]
    for _ in range(20):
        cost,error,weight,slope=evaluate(delta);trace.append(cost);gradient=design.T@(weight*error*slope)+regularization*delta
        if np.max(abs(gradient))<1e-9:break
        hessian=(design.T*(weight*slope*slope))@design+np.diag(regularization);direction=-np.linalg.solve(hessian,gradient)
        for exponent in range(20):
            eta=.5**exponent;candidate=delta+eta*direction
            if evaluate(candidate)[0]<=cost+1e-4*eta*2*np.dot(gradient,direction):delta=candidate;break
        else:break
    model=copy.deepcopy(parent);model.params['w2'][:,0]+=step*delta[:-1];model.params['b2'][0]+=step*delta[-1];model.validate()
    config={'mixture':mixture,'penalty':penalty,'step':step,'asymmetry':asymmetry,'long_weight':long_weight,'seed':42};model.meta['dg_b_deployed_readout_v1']=config
    return model,{'strategy':'actual_safety_output_asymmetric_native_readout','fit_rows':len(y),**config,'solver_iterations':len(trace),'objective_trace':trace,'native_hidden_scaler_optimizer_preserved':True,'optimizer_steps_added':0,'inference_heads_added':0,'near_targets_unchanged':True}
