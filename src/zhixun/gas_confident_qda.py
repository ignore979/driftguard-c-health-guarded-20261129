"""Require weak parent confidence and strong independent contrary evidence for Toluene."""
import numpy as np
from zhixun.gas_frozen_qda_guard import fit_frozen_qda,enable_frozen_qda,FrozenQDAModel
from zhixun.stage_calibration import CalibratedGasModel
KEY='dg_a_confident_qda_v1'

class ConfidentQDAModel(FrozenQDAModel):
    def predict(self,x):
        base=CalibratedGasModel.predict(self,x)
        if not len(x):return base
        t=self.meta['classes'].index('Toluene');p=self.meta[KEY]
        margin=np.log(np.maximum(base[:,t],1e-300))-np.log(np.maximum(np.max(np.delete(base,t,axis=1),axis=1),1e-300))
        potential=(base.argmax(axis=1)==t)&(margin<=p['parent_cap'])
        if not np.any(potential):return base
        proposal=self.qda_proposal.predict(x[potential]);evidence=np.log(np.maximum(np.max(np.delete(proposal,t,axis=1),axis=1),1e-300))-np.log(np.maximum(proposal[:,t],1e-300))
        allow=(proposal.argmax(axis=1)!=t)&(evidence>=p['proposal_margin']);out=base.copy();out[np.flatnonzero(potential)[allow]]=proposal[allow];return out

def enable_confident_qda(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if set(p)!={'parent_cap','proposal_margin'} or not np.isfinite([p['parent_cap'],p['proposal_margin']]).all() or not 0<p['parent_cap']<=20 or not 0<=p['proposal_margin']<=10:raise ValueError('Invalid confidence guard')
    enable_frozen_qda(model);model.__class__=ConfidentQDAModel;return model

def fit_confident_qda(parent,x,y,*,parent_cap=2.,proposal_margin=.5):
    model,info=fit_frozen_qda(parent,x,y,alpha=.15,ethanol_edge=False);model.meta[KEY]={'parent_cap':parent_cap,'proposal_margin':proposal_margin}
    return enable_confident_qda(model),{**info,'strategy':'fixed_parent_Toluene_confidence_gate_with_separate_QDA_evidence','parent_cap':parent_cap,'proposal_margin':proposal_margin}
