"""Repeating feature-position ablations; fitted scale encodes the ordinary inference map."""
import copy
import numpy as np
from zhixun.stage_calibration import fit_gas_calibration,enable_calibration
from zhixun.a_gas_runtime import HEAD_KEY,_shape,enable_gas_head
KEY='dg_a_position_ablation_v1'
def fit_position_ablation(parent,x,y,*,drop_positions=(0,)):
    if x.shape!=(len(y),128) or not len(y) or not np.isfinite(x).all() or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=6)) or np.any(np.bincount(y,minlength=6)<3) or not isinstance(drop_positions,(tuple,list)) or len(set(drop_positions))!=len(drop_positions) or any(type(k) is not int or not 0<=k<8 for k in drop_positions) or len(drop_positions)==8:raise ValueError('Invalid feature-position ablation')
    model,info=fit_gas_calibration(parent,x,y,noise=.04,share=.85,toluene_penalty=1.)
    if not drop_positions:return model,{**info,'drop_positions':[]}
    rng=np.random.default_rng(42);ax=np.concatenate([x]+[x*np.exp(rng.normal(0,.04,128)) for _ in range(6)]);ay=np.tile(y,7);mask=np.isin(np.arange(128)%8,drop_positions)
    old=model.meta[HEAD_KEY];scale=np.asarray(old['scale']).copy();scale[mask]=1e100
    relative=_shape(ax,scale);center=np.median(relative,axis=0);spread=np.maximum(relative.std(axis=0),1e-6);design=np.c_[np.clip((relative-center)/spread,-8,8),np.ones(len(ax))];design[:,np.flatnonzero(mask)]=0.
    counts=np.bincount(ay,minlength=6);weighted=design.T/counts[ay];penalty=np.eye(129)*.03;penalty[-1,-1]=1e-8;coef=np.linalg.solve(weighted@design+penalty,weighted@np.eye(6)[ay]);coef[np.flatnonzero(mask)]=0.
    logits=np.sort(design@coef,axis=1);temperature=max(float(np.median(logits[:,-1]-logits[:,-2]))/5,1e-6)
    model.meta[HEAD_KEY]={**old,'scale':scale.tolist(),'center':center.tolist(),'spread':spread.tolist(),'coefficients':coef.tolist(),'temperature':temperature};model.meta[KEY]={'drop_positions':list(drop_positions),'period':8,'seed':42,'real_fit_rows':len(y)};enable_gas_head(model);enable_calibration(model)
    return model,{**info,'strategy':'training_only_repeating_position_ablation','drop_positions':list(drop_positions),'kept_features':int((~mask).sum()),'semantics':'mathematical repeating-position hypothesis, not validated sensor semantics','native_parameters_scaler_Adam_preserved':True}
