"""Train-only gain and signed-offset batch views in the standard gas head format."""
import copy
import numpy as np
from zhixun.a_gas_runtime import fit_gas_head
from zhixun.stage_calibration import GAS_KEY,enable_calibration
KEY='dg_a_affine_augmentation_v1'
def fit_affine_augmentation(parent,x,y,*,offset_noise=.015,group_size=1):
    if x.shape!=(len(y),128) or not len(y) or not np.isfinite(x).all() or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=6)) or np.any(np.bincount(y,minlength=6)<3) or offset_noise not in (0.,.005,.015,.04) or group_size not in (1,8):raise ValueError('Invalid affine gas fit')
    gain_rng=np.random.default_rng(42);bias_rng=np.random.default_rng(63621);scale=np.maximum(np.median(abs(x),axis=0),1e-8);views=[x];offsets=[]
    for _ in range(3):
        v=np.repeat(bias_rng.normal(0,offset_noise,128//group_size),group_size)*scale;offsets.extend((v,-v))
    for i in range(6):views.append(x*np.exp(gain_rng.normal(0,.04,128))+offsets[i])
    ax=np.concatenate(views);ay=np.tile(y,7);model=copy.deepcopy(parent);model,head=fit_gas_head(model,ax,ay)
    bias=np.zeros(6);bias[parent.meta['classes'].index('Toluene')]=-1.
    model.meta[GAS_KEY]={'share':.85,'bias':bias.tolist(),'noise':.04,'toluene_penalty':1.,'seed':42}
    model.meta[KEY]={'offset_noise':offset_noise,'group_size':group_size,'offset_seed':63621,'gain_seed':42}
    return enable_calibration(model),{'strategy':'train_only_gain_and_antithetic_additive_offset','fit_rows':len(y),'derived_rows':len(ay),**model.meta[KEY],'native_parameters_scaler_adam_preserved':True,'head':head,'grouping_scope':'synthetic calibration correlation proxy, not validated sensor grouping'}
