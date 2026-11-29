"""Keep the exact confirmed gas readout; contrary QDA evidence has separate serialized state."""
import copy
import numpy as np
from zhixun.a_gas_runtime import HEAD_KEY,enable_gas_head
from zhixun.stage_calibration import GAS_KEY,CalibratedGasModel,enable_calibration
from zhixun.gas_score_qda import KEY as QDA,fit_score_qda,enable_score_qda
KEY='dg_a_frozen_qda_guard_v1'

class FrozenQDAModel(CalibratedGasModel):
    def predict(self,x):
        base=CalibratedGasModel.predict(self,x)
        if not len(x):return base
        classes=self.meta['classes'];tol=classes.index('Toluene');ald=classes.index('Acetaldehyde');eth=classes.index('Ethanol')
        labels=base.argmax(axis=1);potential=labels==tol
        if self.meta[KEY]['ethanol_edge']:potential|=labels==ald
        if not np.any(potential):return base
        proposal=self.qda_proposal.predict(x[potential]);old=labels[potential];new=proposal.argmax(axis=1);allow=(old==tol)&(new!=tol)
        if self.meta[KEY]['ethanol_edge']:allow|=(old==ald)&(new==eth)
        out=base.copy();out[np.flatnonzero(potential)[allow]]=proposal[allow];return out

def enable_frozen_qda(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if set(p)!={'ethanol_edge','proposal_head','proposal_calibration','proposal_qda'} or type(p['ethanol_edge']) is not bool:raise ValueError('Invalid frozen-parent guard')
    # Exclude an existing runtime-only proposal before cloning, including repeated enable calls.
    if hasattr(model,'qda_proposal'):del model.qda_proposal
    proposal=copy.deepcopy(model);proposal.meta.pop(KEY);proposal.meta[HEAD_KEY]=copy.deepcopy(p['proposal_head']);proposal.meta[GAS_KEY]=copy.deepcopy(p['proposal_calibration']);proposal.meta[QDA]=copy.deepcopy(p['proposal_qda'])
    enable_gas_head(proposal);enable_calibration(proposal);enable_score_qda(proposal)
    model.qda_proposal=proposal;model.__class__=FrozenQDAModel;return model

def fit_frozen_qda(parent,x,y,*,alpha=.15,ethanol_edge=False):
    if type(ethanol_edge) is not bool:raise ValueError('Invalid edge guard')
    proposal,info=fit_score_qda(parent,x,y,alpha=alpha,shrinkage=.5)
    model=copy.deepcopy(parent);model.meta[KEY]={'ethanol_edge':ethanol_edge,'proposal_head':copy.deepcopy(proposal.meta[HEAD_KEY]),'proposal_calibration':copy.deepcopy(proposal.meta[GAS_KEY]),'proposal_qda':copy.deepcopy(proposal.meta[QDA])}
    return enable_frozen_qda(model),{**info,'strategy':'exact_parent_scores_with_separate_quadratic_contrary_head','ethanol_edge':ethanol_edge,'parent_head_and_calibration_bitwise_preserved':True,'public_fit_rows':0}
