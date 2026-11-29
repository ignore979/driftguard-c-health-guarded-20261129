from pathlib import Path
import sys,time,json
r=Path(__file__).resolve().parents[1];sys.path[:0]=[str(r/'src'),str(r/'.research-deps')]
start=time.process_time();wall=time.perf_counter()
import numpy as np
from zhixun.prediction_runtime import load_prediction_model
model=load_prediction_model(sys.argv[1]);x=np.load(sys.argv[2],allow_pickle=False)
if sys.argv[3]=='cached':
    from zhixun.c_cached_health import enable_cached_health
    model=enable_cached_health(model)
value=model.predict(x)
if value.shape!=(1,) or not np.isfinite(value).all():raise ValueError('Invalid cold prediction')
print(json.dumps({'cpu_seconds':time.process_time()-start,'wall_seconds':time.perf_counter()-wall,'value':float(value[0])}))
