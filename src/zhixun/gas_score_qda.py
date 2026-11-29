"""Small class-conditional covariance model in six train-only ridge score coordinates."""
import numpy as np
from zhixun.gas_gain_scheme import fit_gain_scheme,gain_views
from zhixun.a_gas_runtime import HEAD_KEY,_shape
from zhixun.stage_calibration import CalibratedGasModel
KEY='dg_a_score_qda_v1'

def score_features(model,x):
    p=model.meta[HEAD_KEY];z=np.clip((_shape(x,np.asarray(p['scale']))-p['center'])/p['spread'],-8,8)
    return z@np.asarray(p['coefficients'])[:-1]+np.asarray(p['coefficients'])[-1]

def qda_logits(z,p):
    return np.column_stack([-.5*np.einsum('ij,jk,ik->i',z-np.asarray(m),np.asarray(inv),z-np.asarray(m))-.5*ld for m,inv,ld in zip(p['means'],p['precisions'],p['logdet'])])

class ScoreQDAModel(CalibratedGasModel):
    def predict(self,x):
        base=CalibratedGasModel.predict(self,x)
        if not len(x):return base
        p=self.meta[KEY];logits=(1-p['alpha'])*np.log(np.maximum(base,1e-300))+p['alpha']*qda_logits(score_features(self,x),p)/p['temperature']
        logits-=logits.max(axis=1,keepdims=True);prob=np.exp(logits);return prob/prob.sum(axis=1,keepdims=True)

def enable_score_qda(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if model.meta.get('profile')!='A' or np.asarray(p['means']).shape!=(6,6) or np.asarray(p['precisions']).shape!=(6,6,6) or not 0<p['alpha']<=.2 or not np.isfinite(p['temperature']) or p['temperature']<=0:raise ValueError('Invalid score QDA schema')
    for a in ('means','precisions','logdet'):
        if not np.isfinite(np.asarray(p[a])).all():raise ValueError('Nonfinite QDA state')
    model.__class__=ScoreQDAModel;return model

def fit_score_qda(parent,x,y,*,alpha=.05,shrinkage=.5):
    if alpha not in (.05,.15) or shrinkage not in (.5,.9):raise ValueError('Invalid QDA recipe')
    model,info=fit_gain_scheme(parent,x,y,noise=.04,group_size=1,symmetric=True,share=.85)
    ax,ay=gain_views(x,y,noise=.04,group_size=1,symmetric=True);z=score_features(model,ax)
    means=np.stack([z[ay==c].mean(axis=0) for c in range(6)]);covs=[np.cov(z[ay==c],rowvar=False,bias=True) for c in range(6)];common=sum(covs)/6;floor=max(float(np.trace(common))/6*1e-3,1e-6)
    inverses=[];logdet=[]
    for cov in covs:
        cov=(1-shrinkage)*cov+shrinkage*common+np.eye(6)*floor
        sign,ld=np.linalg.slogdet(cov)
        if sign<=0:raise ValueError('Nonpositive QDA covariance')
        inverses.append(np.linalg.inv(cov).tolist());logdet.append(float(ld))
    p={'means':means.tolist(),'precisions':inverses,'logdet':logdet,'alpha':alpha,'shrinkage':shrinkage,'seed':42}
    margins=np.sort(qda_logits(z,p),axis=1);p['temperature']=max(float(np.median(margins[:,-1]-margins[:,-2]))/5,1e-6);model.meta[KEY]=p
    return enable_score_qda(model),{**info,'strategy':'six_dimensional_shrunk_class_covariance','alpha':alpha,'shrinkage':shrinkage,'seed':42,'fit_rows':len(y),'public_fit_rows':0,'native_and_robust_head_preserved':True}
