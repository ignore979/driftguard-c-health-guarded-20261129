"""One frozen condition/native-prediction interval reverses the existing health route."""
import copy
import numpy as np
from zhixun.c_health_projection import KEY as HEALTH,expanded_features
from zhixun.c_health_route import RoutedHealthModel,enable_health_route
from zhixun.generalization_readout import KEY as OLD,features,base_predict,correction
from zhixun.c_round_model import OPERATING_SETTING
KEY='dg_c_interval_health_route_v1'

def selected_mask(regime,base,rule):
    selected=np.isin(regime,[10,20]);flip=(regime==rule['condition'])&(base>=rule['lower'])
    if rule['upper'] is not None:flip&=base<rule['upper']
    return selected^flip

class IntervalHealthModel(RoutedHealthModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        regime=np.rint(x[:,self.meta['paths'].index(OPERATING_SETTING)]).astype(int);selected=selected_mask(regime,base,self.meta[KEY]);out=np.empty_like(base)
        if np.any(selected):
            p=self.meta[HEALTH];out[selected]=correction(base[selected],self.health_booster.predict(expanded_features(self,x[selected],p,base[selected]),num_threads=1),p['head'])
        if np.any(~selected):
            p=self.meta[OLD];out[~selected]=correction(base[~selected],self.generalization_booster.predict(features(self,x[~selected],p,base[~selected]),num_threads=1),p)
        if not np.isfinite(out).all():raise ValueError('Nonfinite interval output')
        return out

def enable_interval_route(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY]
    if set(p)!={'condition','lower','upper'} or p['condition'] not in (0,10,20,25,35,42) or not np.isfinite(p['lower']) or p['lower']<0 or (p['upper'] is not None and (not np.isfinite(p['upper']) or p['upper']<=p['lower'])):raise ValueError('Invalid interval rule')
    enable_health_route(model);model.__class__=IntervalHealthModel;return model

def attach_interval_route(model,rule):
    m=copy.deepcopy(model);m.meta[KEY]=copy.deepcopy(rule);return enable_interval_route(m)
