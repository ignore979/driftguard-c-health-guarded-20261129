"""Delete all augmented views of an original training row before estimating its reliability."""
import numpy as np
from zhixun.gas_gain_scheme import fit_gain_scheme,gain_views
from zhixun.a_gas_runtime import HEAD_KEY,_shape,enable_gas_head
from zhixun.stage_calibration import enable_calibration

def block_deleted_residual(design,target,weight,penalty,groups):
    inverse=np.linalg.inv((design.T*weight)@design+penalty)
    coef=inverse@(design.T*weight)@target
    residual=target-design@coef;out=np.empty_like(residual)
    for key in np.unique(groups):
        ix=np.flatnonzero(groups==key);z=design[ix];w=weight[ix]
        hat=(z@inverse@z.T)*w[None,:]
        out[ix]=np.linalg.solve(np.eye(len(ix))-hat,residual[ix])
    return out

def fit_press_ridge(parent,x,y,*,amount=.25,group_size=1):
    if amount not in (.25,.5) or group_size not in (1,16):raise ValueError('Invalid PRESS recipe')
    noise=.04 if group_size==1 else .02
    model,info=fit_gain_scheme(parent,x,y,noise=noise,group_size=group_size,symmetric=True,share=.85)
    ax,ay=gain_views(x,y,noise=noise,group_size=group_size,symmetric=True)
    p=model.meta[HEAD_KEY];z=np.c_[np.clip((_shape(ax,np.asarray(p['scale']))-p['center'])/p['spread'],-8,8),np.ones(len(ax))]
    target=np.eye(6)[ay];weight=1/np.bincount(ay,minlength=6)[ay];penalty=np.eye(129)*.03;penalty[-1,-1]=1e-8
    groups=np.tile(np.arange(len(y)),len(ay)//len(y))
    residual=block_deleted_residual(z,target,weight,penalty,groups)
    error=np.sqrt(np.mean(np.sum(residual.reshape(-1,len(y),6)**2,axis=2),axis=0))
    reliability=np.empty(len(y))
    for c in range(6):
        mask=y==c;threshold=max(1.5*float(np.median(error[mask])),1e-6)
        reliability[mask]=(1-amount)+amount*np.minimum(1.,threshold/np.maximum(error[mask],1e-12))
        reliability[mask]/=reliability[mask].mean()
    weight*=np.tile(reliability,len(ay)//len(y))
    coef=np.linalg.solve((z.T*weight)@z+penalty,(z.T*weight)@target)
    logits=np.sort(z@coef,axis=1);p['coefficients']=coef.tolist();p['temperature']=max(float(np.median(logits[:,-1]-logits[:,-2]))/5,1e-6)
    details={'amount':amount,'group_size':group_size,'seed':42,'original_rows':len(y),'augmented_rows':len(ay),'minimum_reliability':float(reliability.min()),'maximum_deleted_error':float(error.max()),'all_original_views_deleted_together':True}
    model.meta['dg_a_block_press_v1']=details
    enable_gas_head(model);enable_calibration(model)
    return model,{**info,**details,'strategy':'class_balanced_block_deleted_PRESS_reliability','inference_heads_added':0,'native_state_preserved':True}
