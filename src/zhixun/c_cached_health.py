"""Cache immutable decoded normalizers; arithmetic and serialized predictor weights unchanged."""
import numpy as np
from zhixun.c_health_route import KEY as ROUTE,RoutedHealthModel,enable_health_route
from zhixun.c_health_projection import KEY as HEALTH
from zhixun.generalization_readout import KEY as OLD,base_predict,correction
from zhixun.phase2_models import physical_features
from zhixun.c_round_model import OPERATING_SETTING

def decoded_readout(p):
    def arrays(s):return np.asarray(s['center']),np.asarray(s['scale'])
    return {str(k):arrays(s) for k,s in p['conditions'].items()},arrays(p['fallback'])

def readout_features(model,x,p,base,cache):
    z=physical_features(model,x);regime=np.rint(x[:,model.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    if len(x)==1:
        center,scale=cache[0].get(str(regime[0]),cache[1]);normalized=(x-center)/scale
        z=np.column_stack((z,np.clip(normalized,-100,100)))
        return np.ascontiguousarray(np.column_stack((z,base/model.meta['target_scale'])),dtype=np.float32)
    normalized=np.zeros_like(x)
    for k in np.unique(regime):
        center,scale=cache[0].get(str(k),cache[1]);mask=regime==k;normalized[mask]=(x[mask]-center)/scale
    z=np.column_stack((z,np.clip(normalized,-100,100)))
    return np.ascontiguousarray(np.column_stack((z,base/model.meta['target_scale'])),dtype=np.float32)

def decoded_health(p):
    def arrays(s):return tuple(np.asarray(s[k]) for k in ('center','scale','whitener','coefficients','prototypes'))
    return {str(k):arrays(s) for k,s in p['conditions'].items()},arrays(p['fallback'])

def projected_features(model,x,p,base):
    sensor=x[:,p['sensor_indices']];regime=np.rint(x[:,model.meta['paths'].index(OPERATING_SETTING)]).astype(int);width=len(p['sensor_indices']) if p['white'] else 0;cache=model._health_arrays
    if len(x)==1:
        center,scale,matrix,coef,prototypes=cache[0].get(str(regime[0]),cache[1]);z=np.clip((sensor-center)/scale,-20,20);white=z@matrix;linear=np.c_[z,np.ones(1)]@coef
        distances=np.column_stack([np.mean(((z-prototype)@matrix)**2,axis=1) for prototype in prototypes])
        out=np.column_stack((white,linear,distances)) if p['white'] else np.column_stack((linear,distances))
        return np.ascontiguousarray(np.column_stack((readout_features(model,x,p['head'],base,model._health_readout_arrays),out)),dtype=np.float32)
    out=np.zeros((len(x),width+6))
    for k in np.unique(regime):
        center,scale,matrix,coef,prototypes=cache[0].get(str(k),cache[1]);mask=regime==k;z=np.clip((sensor[mask]-center)/scale,-20,20);white=z@matrix;linear=np.c_[z,np.ones(len(z))]@coef
        distances=np.column_stack([np.mean(((z-prototype)@matrix)**2,axis=1) for prototype in prototypes])
        out[mask]=np.column_stack((white,linear,distances)) if p['white'] else np.column_stack((linear,distances))
    return np.ascontiguousarray(np.column_stack((readout_features(model,x,p['head'],base,model._health_readout_arrays),out)),dtype=np.float32)

class CachedHealthModel(RoutedHealthModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        if len(x)==1:
            regime=int(np.rint(x[0,self._health_setting_column]))
            if regime in self._health_conditions:
                p=self.meta[HEALTH];raw=self.health_booster.predict(projected_features(self,x,p,base),num_threads=1);out=correction(base,raw,p['head'])
            else:
                p=self.meta[OLD];raw=self.generalization_booster.predict(readout_features(self,x,p,base,self._old_readout_arrays),num_threads=1);out=correction(base,raw,p)
            if not np.isfinite(out).all():raise ValueError('Invalid cached health output')
            return out
        regime=np.rint(x[:,self._health_setting_column]).astype(int);selected=np.isin(regime,self.meta[ROUTE]['new_head_conditions']);out=np.empty_like(base)
        if np.any(selected):
            p=self.meta[HEALTH];raw=self.health_booster.predict(projected_features(self,x[selected],p,base[selected]),num_threads=1);out[selected]=correction(base[selected],raw,p['head'])
        if np.any(~selected):
            p=self.meta[OLD];raw=self.generalization_booster.predict(readout_features(self,x[~selected],p,base[~selected],self._old_readout_arrays),num_threads=1);out[~selected]=correction(base[~selected],raw,p)
        if not np.isfinite(out).all():raise ValueError('Invalid cached health output')
        return out

def enable_cached_health(model):
    if ROUTE not in model.meta:return model
    if not isinstance(model,RoutedHealthModel):enable_health_route(model)
    if model.meta[OLD]['feature_mode']!='condition' or model.meta[HEALTH]['head']['feature_mode']!='condition':raise ValueError('Cached health requires validated condition heads')
    model._health_arrays=decoded_health(model.meta[HEALTH]);model._old_readout_arrays=decoded_readout(model.meta[OLD]);model._health_readout_arrays=decoded_readout(model.meta[HEALTH]['head']);model._health_setting_column=model.meta['paths'].index(OPERATING_SETTING);model._health_conditions=frozenset(model.meta[ROUTE]['new_head_conditions']);model.__class__=CachedHealthModel;return model
