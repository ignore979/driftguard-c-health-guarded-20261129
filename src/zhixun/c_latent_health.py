"""Train-only condition health coordinates, whitened sensors, and one executed RUL head."""
import base64,copy,hashlib,zlib,math,time
import numpy as np
from zhixun.generalization_readout import KEY as READOUT,LIMIT,features,correction,base_predict,GeneralizationReadoutModel
from zhixun.c_round_model import OPERATING_SETTING
from zhixun.c_robust_single_head import engine_tail_derivatives
KEY='dg_c_latent_health_projection_v1'
PRESETS={f'latent{k}-anchor{a}':dict(anchor=a,tail=0.,leaf=300,leaves=15,white=True,extra=True,latent=k) for k in (8,16) for a in (.5,1.)}

def health_features(model,x,p):
    sensor=x[:,p['sensor_indices']];regime=np.rint(x[:,model.meta['paths'].index(OPERATING_SETTING)]).astype(int);width=len(p['sensor_indices']) if p['white'] else 0
    out=np.zeros((len(x),width+6))
    for k in np.unique(regime):
        s=p['conditions'].get(str(k),p['fallback']);mask=regime==k;z=np.clip((sensor[mask]-np.array(s['center']))/np.array(s['scale']),-20,20)
        matrix=np.array(s['whitener']);white=z@matrix;linear=np.c_[z,np.ones(len(z))]@np.array(s['coefficients'])
        distances=np.column_stack([np.mean(((z-np.array(center))@matrix)**2,axis=1) for center in s['prototypes']])
        out[mask]=np.column_stack((white,linear,distances)) if p['white'] else np.column_stack((linear,distances))
    hidden=model.forward(model.normalized(x))[0]
    latent=((hidden-np.asarray(p['latent_center']))@np.asarray(p['latent_projection']))/np.asarray(p['latent_scale'])
    return np.ascontiguousarray(np.column_stack((out,np.clip(latent,-20,20))),dtype=np.float32)
def expanded_features(model,x,p,base):return np.ascontiguousarray(np.column_stack((features(model,x,p['head'],base),health_features(model,x,p))),dtype=np.float32)
class HealthProjectionModel(GeneralizationReadoutModel):
    def predict(self,x):
        base=base_predict(self,x)
        if not len(base):return base
        p=self.meta[KEY];regime=np.rint(x[:,self.meta['paths'].index(OPERATING_SETTING)]).astype(int);selected=np.isin(regime,[10,20]);out=np.empty_like(base)
        if np.any(selected):
            raw=self.health_booster.predict(expanded_features(self,x[selected],p,base[selected]),num_threads=1);out[selected]=correction(base[selected],raw,p['head'])
        if np.any(~selected):
            q=self.meta[READOUT];raw=self.generalization_booster.predict(features(self,x[~selected],q,base[~selected]),num_threads=1);out[~selected]=correction(base[~selected],raw,q)
        if not np.isfinite(out).all():raise ValueError('Invalid latent health prediction')
        return out
def enable_latent_health(model):
    if KEY not in model.meta:return model
    p=model.meta[KEY];head=p['head'];indices=[i for i,v in enumerate(model.meta['paths']) if '"sensors"' in v]
    if model.meta.get('profile')!='C' or p['sensor_indices']!=indices or not indices or type(p['white']) is not bool or len(head['state'])>LIMIT:raise ValueError('Invalid health projection schema')
    n=len(indices)
    hidden=model.meta['hidden'];dimension=p['latent_dimensions']
    if dimension not in (8,16):raise ValueError('Invalid latent feature budget')
    for name,shape in [('latent_center',(hidden,)),('latent_projection',(hidden,dimension)),('latent_scale',(dimension,))]:
        a=np.asarray(p[name])
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid latent projection state')
    if np.any(np.asarray(p['latent_scale'])<=0):raise ValueError('Invalid latent scale')
    for s in [p['fallback'],*p['conditions'].values()]:
        for key,shape in [('center',(n,)),('scale',(n,)),('whitener',(n,n)),('coefficients',(n+1,3)),('prototypes',(3,n))]:
            a=np.asarray(s[key])
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid health projection dimensions')
        if np.any(np.asarray(s['scale'])<1e-6):raise ValueError('Invalid health scale')
    decoder=zlib.decompressobj();native=decoder.decompress(base64.b64decode(head['state'],validate=True),LIMIT+1)
    if len(native)>LIMIT or not decoder.eof or decoder.unused_data or hashlib.sha256(native).hexdigest()!=head['sha256']:raise ValueError('Health head digest mismatch')
    import lightgbm as lgb
    booster=lgb.Booster(model_str=native.decode());x=np.zeros((1,len(model.mean)));base=base_predict(model,x)
    if booster.num_feature()!=expanded_features(model,x,p,base).shape[1] or not 1<=booster.num_trees()<=240:raise ValueError('Health head architecture mismatch')
    model.health_booster=booster;model.__class__=HealthProjectionModel;return model
def fit_latent_health(parent,x,y,groups,*,preset='health-anchor',deadline=math.inf):
    if parent.meta.get('profile')!='C' or READOUT not in parent.meta or KEY in parent.meta or preset not in PRESETS or x.shape!=(len(y),len(parent.mean)) or len(groups)!=len(y) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Invalid health fitting data')
    def budget(_=None):
        if time.monotonic()>=deadline:raise TimeoutError('Health readout training deadline elapsed')
    budget()
    recipe=PRESETS[preset];model=copy.deepcopy(parent);sensor_indices=[i for i,v in enumerate(parent.meta['paths']) if '"sensors"' in v];sensor=x[:,sensor_indices];regime=np.rint(x[:,parent.meta['paths'].index(OPERATING_SETTING)]).astype(int)
    _,group_index,counts=np.unique(groups,return_inverse=True,return_counts=True);weight=.25+.75*len(y)/(len(counts)*counts[group_index]);scale_target=max(float(parent.meta['target_scale']),1.)
    def spec(mask):
        a=sensor[mask];label=y[mask];w=weight[mask];w=w/w.sum();center=np.median(a,axis=0);scale=np.maximum(a.std(axis=0),1e-6);z=np.clip((a-center)/scale,-20,20);cov=(z.T*w)@z;cov=.9*cov+.1*np.eye(len(scale));eig,vec=np.linalg.eigh(cov);whitener=(vec/np.sqrt(np.maximum(eig,1e-6)))@vec.T
        design=np.c_[z,np.ones(len(z))];target=np.column_stack((label/scale_target,np.log1p(label)/5,(label<50).astype(float)));gram=(design.T*w)@design;penalty=np.eye(len(scale)+1)*.1;penalty[-1,-1]=1e-5;coef=np.linalg.solve(gram+penalty,(design.T*w)@target)
        bins=[label<50,(label>=50)&(label<150),label>=150];proto=[np.average(z[m],axis=0,weights=w[m]).tolist() if np.any(m) else np.zeros(len(scale)).tolist() for m in bins]
        return {'center':center.tolist(),'scale':scale.tolist(),'whitener':whitener.tolist(),'coefficients':coef.tolist(),'prototypes':proto}
    head=copy.deepcopy(parent.meta[READOUT]);head.pop('state');head.pop('sha256');p={'sensor_indices':sensor_indices,'white':recipe['white'],'conditions':{str(k):spec(regime==k) for k in np.unique(regime)},'fallback':spec(np.ones(len(y),bool)),'head':head,'preset':preset}
    hidden=parent.forward(parent.normalized(x))[0];center=hidden.mean(axis=0);centered=hidden-center;cov=centered.T@centered/len(y);eigen,vectors=np.linalg.eigh(cov);k=recipe['latent'];projection=vectors[:,-k:];latent_scale=np.maximum(np.sqrt(np.maximum(eigen[-k:],0)),1e-6)
    p.update(latent_dimensions=k,latent_center=center.tolist(),latent_projection=projection.tolist(),latent_scale=latent_scale.tolist())
    before=base_predict(parent,x);teacher=parent.predict(x);z=expanded_features(parent,x,p,before)
    def objective(raw,dataset):
        pred=correction(before,raw,head);error=pred-y;g=2*(error+recipe['anchor']*(pred-teacher));h=np.full(len(y),2*(1+recipe['anchor']))
        if recipe['tail']:
            tg,th=engine_tail_derivatives(error,group_index,len(counts));g+=recipe['tail']*scale_target**2*tg;h+=recipe['tail']*scale_target**2*th
        d=np.where((raw<=np.maximum(250-before,0)/.5)&(before+.5*raw>=0),.5,0.)
        return g*d,np.maximum(h*d*d,1e-6)
    import lightgbm as lgb
    booster=lgb.train({'objective':objective,'verbosity':-1,'seed':42,'num_threads':1,'deterministic':True,'force_col_wise':True,'num_leaves':recipe['leaves'],'max_depth':6,'min_data_in_leaf':recipe['leaf'],'learning_rate':.05,'lambda_l2':80.,'max_bin':127,'extra_trees':recipe['extra']},lgb.Dataset(z,label=y),num_boost_round=240,callbacks=[budget])
    native=booster.model_to_string().encode()
    if len(native)>LIMIT:raise ValueError('Health head exceeds size budget')
    head.update(state=base64.b64encode(zlib.compress(native)).decode(),sha256=hashlib.sha256(native).hexdigest());model.meta[KEY]=p
    return enable_latent_health(model),{'strategy':'native_hidden_PCA_and_health_coordinates_train_only_single_route_head','preset':preset,**recipe,'fit_rows':len(y),'fit_engines':len(counts),'seed':42,'feature_count':z.shape[1],'executed_final_RUL_heads':1,'retained_old_head_is_ancestry_only':True,'native_parameters_scaler_Adam_preserved':True}
