"""Binary condition routes: one final RUL head executed for each input row."""
import copy
import numpy as np
from zhixun.c_health_projection import KEY as HEALTH,enable_health_projection,expanded_features,HealthProjectionModel
from zhixun.generalization_readout import KEY as OLD,features,base_predict,correction
from zhixun.c_round_model import OPERATING_SETTING
KEY='dg_c_binary_health_route_v1'
class RoutedHealthModel(HealthProjectionModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        regime=np.rint(x[:,self.meta['paths'].index(OPERATING_SETTING)]).astype(int);selected=np.isin(regime,self.meta[KEY]['new_head_conditions']);out=np.empty_like(base)
        if np.any(selected):
            p=self.meta[HEALTH];raw=self.health_booster.predict(expanded_features(self,x[selected],p,base[selected]),num_threads=1);out[selected]=correction(base[selected],raw,p['head'])
        if np.any(~selected):
            p=self.meta[OLD];raw=self.generalization_booster.predict(features(self,x[~selected],p,base[~selected]),num_threads=1);out[~selected]=correction(base[~selected],raw,p)
        if not np.isfinite(out).all():raise ValueError('Invalid routed health output')
        return out
def enable_health_route(model):
    if KEY not in model.meta:return model
    conditions=model.meta[KEY]['new_head_conditions']
    if not isinstance(conditions,list) or len(set(conditions))!=len(conditions) or any(type(k) is not int or k not in (0,10,20,25,35,42) for k in conditions):raise ValueError('Invalid binary health route')
    enable_health_projection(model);model.__class__=RoutedHealthModel;return model
def attach_health_route(model,conditions):
    m=copy.deepcopy(model);m.meta[KEY]={'new_head_conditions':list(conditions),'unknown_condition':'confirmed_head','scope':'binary mask fitted on train OOF only','seed':42}
    return enable_health_route(m)
