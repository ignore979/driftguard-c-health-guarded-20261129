"""One deployed-loss readout with anchor distillation and engine-wise smooth tail risk."""
import base64,copy,hashlib,zlib
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import enable_bounded_boost
from zhixun.generalization_readout import KEY,LIMIT,features,correction,enable_readout
PRESETS={
 'shallow-anchor':dict(leaves=15,leaf=300,l2=80.,extra=False,bagging=1.,anchor=.5,tail=0.),
 'shallow-random':dict(leaves=15,leaf=300,l2=80.,extra=True,bagging=.8,anchor=.5,tail=0.),
 'wide-smooth':dict(leaves=31,leaf=800,l2=160.,extra=False,bagging=.8,anchor=.5,tail=0.),
 'shallow-smooth':dict(leaves=15,leaf=800,l2=160.,extra=True,bagging=.8,anchor=.5,tail=0.),
 'shallow-tail01':dict(leaves=15,leaf=300,l2=80.,extra=False,bagging=1.,anchor=.5,tail=.01),
 'shallow-tail05':dict(leaves=15,leaf=300,l2=80.,extra=False,bagging=1.,anchor=.5,tail=.05)}

def engine_tail_derivatives(error,group_index,group_count):
    """Exact gradient and diagonal Hessian of mean-engine logsumexp NASA exponents."""
    exponent=np.where(error>0,error/10,-error/13);slope=np.where(error>0,.1,-1/13)
    maxima=np.full(group_count,-np.inf);np.maximum.at(maxima,group_index,exponent)
    unnormalized=np.exp(exponent-maxima[group_index]);sums=np.bincount(group_index,weights=unnormalized,minlength=group_count)
    prob=unnormalized/sums[group_index];ratio=len(error)/group_count
    return ratio*prob*slope,ratio*prob*(1-prob)*slope*slope

def fit_robust_head(parent,x,y,groups,*,preset='shallow-anchor'):
    if parent.meta.get('profile')!='C' or KEY not in parent.meta or preset not in PRESETS or x.shape!=(len(y),len(parent.mean)) or len(groups)!=len(y) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Invalid robust single-head training')
    recipe=PRESETS[preset];teacher=parent.predict(x);base=copy.deepcopy(parent);base.meta.pop(KEY);del base.generalization_booster;base.__class__=Model;enable_bounded_boost(base)
    p={'task':'C','feature_mode':'condition','target':'residual','share':.5,'guard_near':False,'cap':None,'up_ceiling':250.,'construction_stage':'final_with_control'}
    from zhixun.c_round_model import OPERATING_SETTING
    col=base.meta['paths'].index(OPERATING_SETTING);regime=np.rint(x[:,col]).astype(int)
    def spec(a):return {'center':np.median(a,axis=0).tolist(),'scale':np.maximum(a.std(axis=0),1e-6).tolist()}
    p['conditions']={str(g):spec(x[regime==g]) for g in np.unique(regime)};p['fallback']=spec(x)
    before=base.predict(x);z=features(base,x,p,before);unique,group_index=np.unique(groups,return_inverse=True);target_scale=max(float(base.meta['target_scale']),1.)
    def objective(raw,dataset):
        predicted=correction(before,raw,p);error=predicted-y
        gradient=2*(error+recipe['anchor']*(predicted-teacher));hessian=np.full(len(y),2*(1+recipe['anchor']))
        if recipe['tail']:
            tg,th=engine_tail_derivatives(error,group_index,len(unique));gradient+=recipe['tail']*target_scale**2*tg;hessian+=recipe['tail']*target_scale**2*th
        derivative=np.where((raw<=np.maximum(250-before,0)/.5)&(before+.5*raw>=0),.5,0.)
        return gradient*derivative,np.maximum(hessian*derivative*derivative,1e-6)
    import lightgbm as lgb
    settings={'objective':objective,'verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':recipe['leaves'],'max_depth':6,'min_data_in_leaf':recipe['leaf'],'learning_rate':.05,'lambda_l2':recipe['l2'],'max_bin':127,'extra_trees':recipe['extra'],'feature_fraction':.9 if recipe['bagging']<1 else 1.,'bagging_fraction':recipe['bagging'],'bagging_freq':1 if recipe['bagging']<1 else 0}
    booster=lgb.train(settings,lgb.Dataset(z,label=y),num_boost_round=240);native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Robust readout exceeds state budget')
    p.update(state=base64.b64encode(zlib.compress(native)).decode(),sha256=hashlib.sha256(native).hexdigest(),robust_single_head_v1={'preset':preset,**recipe})
    base.meta[KEY]=p
    return enable_readout(base),{'strategy':'single_head_deployed_MSE_anchor_and_mean_engine_logsumexp_NASA','preset':preset,**recipe,'fit_rows':len(y),'fit_engines':len(unique),'seed':42,'trees':booster.num_trees(),'inference_boosters_added':0,'native_parameters_scaler_adam_preserved':True,'NASA_evaluation_unclipped':True}
