"""Confine quadratic contrary evidence to preregistered gas confusion edges."""
import numpy as np
from zhixun.gas_score_qda import fit_score_qda,enable_score_qda,ScoreQDAModel
from zhixun.stage_calibration import CalibratedGasModel
KEY='dg_a_guarded_score_qda_v1'

class GuardedQDAModel(ScoreQDAModel):
    def predict(self,x):
        base=CalibratedGasModel.predict(self,x)
        if not len(x):return base
        classes=self.meta['classes'];tol=classes.index('Toluene');aldehyde=classes.index('Acetaldehyde');ethanol=classes.index('Ethanol')
        labels=base.argmax(axis=1);potential=labels==tol
        if self.meta[KEY]['ethanol_edge']:potential|=labels==aldehyde
        if not np.any(potential):return base
        proposal=ScoreQDAModel.predict(self,x[potential]);old=labels[potential];new=proposal.argmax(axis=1)
        allow=((old==tol)&(new!=tol))
        if self.meta[KEY]['ethanol_edge']:allow|=(old==aldehyde)&(new==ethanol)
        out=base.copy();idx=np.flatnonzero(potential)[allow];out[idx]=proposal[allow];return out

def enable_guarded_qda(model):
    if KEY not in model.meta:return model
    if set(model.meta[KEY])!={'ethanol_edge'} or type(model.meta[KEY]['ethanol_edge']) is not bool:raise ValueError('Invalid QDA edge guard')
    enable_score_qda(model);model.__class__=GuardedQDAModel;return model

def fit_guarded_qda(parent,x,y,*,alpha=.05,ethanol_edge=False):
    if type(ethanol_edge) is not bool:raise ValueError('Invalid QDA edge recipe')
    model,info=fit_score_qda(parent,x,y,alpha=alpha,shrinkage=.5);model.meta[KEY]={'ethanol_edge':ethanol_edge}
    return enable_guarded_qda(model),{**info,'strategy':'score_covariance_evidence_restricted_to_registered_confusions','ethanol_edge':ethanol_edge,'other_parent_class_calls_preserved':True}
