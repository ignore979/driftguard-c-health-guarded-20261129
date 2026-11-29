from pathlib import Path
import copy,json,math,os,unittest
from unittest.mock import patch
import numpy as np
from zhixun.contest_next_runtime import load_model,measurements
from zhixun.prediction_runtime import load_prediction_model
from zhixun.data import load_dataset
from zhixun.a_gas_runtime import HEAD_KEY
from zhixun.stage_calibration import GAS_KEY
from zhixun.gas_current_qda import KEY,enable_current_qda
from zhixun.a_qda_runtime import guarded_qda_candidate
from zhixun.c_cached_health import CachedHealthModel,enable_cached_health
from zhixun.c_round_model import OPERATING_SETTING

class ProductionOptins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=Path.cwd();cls.root=r;cfg=json.loads((r/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));cls.parent_file=r/cfg['selected_checkpoints']['A'];cls.c_file=r/'artifacts/c-study-sdk-20261129T022949-492a/C-docker-sampler/checkpoint.npz';cls.a_file=r/'artifacts/a-study-phase8-current-toluene-20261129T053816/A-current-Toluene-only-a0.15/checkpoint.npz'
        if not all(p.exists() for p in (cls.parent_file,cls.c_file,cls.a_file)):raise unittest.SkipTest('Local registered checkpoints required')
    def test_current_qda_keeps_parent_state_and_non_Toluene_calls(self):
        parent=load_model(self.parent_file);candidate=load_model(self.a_file);data=load_dataset(self.root/'data/A/validation.jsonl',parent,'A');a=parent.predict(data.x);b=candidate.predict(data.x)
        self.assertEqual(parent.meta[HEAD_KEY],candidate.meta[HEAD_KEY]);self.assertEqual(parent.meta[GAS_KEY],candidate.meta[GAS_KEY])
        for k in parent.params:np.testing.assert_array_equal(parent.params[k],candidate.params[k])
        mask=a.argmax(axis=1)!=parent.meta['classes'].index('Toluene');np.testing.assert_array_equal(a[mask],b[mask]);np.testing.assert_array_equal(load_prediction_model(self.a_file).predict(data.x),b)
    def test_current_qda_rejects_malformed_covariance_state(self):
        for change in ('shape','indefinite','nonfinite','scope'):
            m=load_model(self.a_file)
            if change=='shape':m.meta[KEY]['logdet']=[]
            if change=='indefinite':m.meta[KEY]['precisions'][0]=(-np.eye(6)).tolist()
            if change=='nonfinite':m.meta[KEY]['means'][0][0]=float('nan')
            if change=='scope':m.meta[KEY]['toluene_only']='false'
            with self.assertRaises(ValueError):enable_current_qda(m)
    def test_runtime_guard_deadline_and_actual_public_acceptance(self):
        parent=load_model(self.parent_file);train=load_dataset(self.root/'data/A/train.jsonl',parent,'A');panel=load_dataset(self.root/'data/A/validation.jsonl',parent,'A')
        kept,info=guarded_qda_candidate(parent,parent,train,panel,measurements,-math.inf);self.assertIs(kept,parent);self.assertEqual(info['result'],'deadline_retained_standard')
        proposed,info=guarded_qda_candidate(parent,parent,train,panel,measurements,math.inf);self.assertEqual(info['result'],'early_QDA_selected');self.assertTrue(all(info['checks'].values()));self.assertGreater(info['candidate']['macro_f1'],info['parent_reference']['macro_f1'])
    def test_cached_C_arithmetic_unknown_conditions_and_empty_input(self):
        old=load_model(self.c_file);data=load_dataset(self.root/'data/C/validation.jsonl',old,'C');x=data.x[::13];new=enable_cached_health(copy.deepcopy(old));np.testing.assert_array_equal(old.predict(x),new.predict(x))
        for row in x[:24]:np.testing.assert_array_equal(old.predict(row[None]),new.predict(row[None]))
        unknown=x[:4].copy();unknown[:,old.meta['paths'].index(OPERATING_SETTING)]=99;np.testing.assert_array_equal(old.predict(unknown),new.predict(unknown));self.assertEqual(new.predict(x[:0]).shape,(0,));self.assertEqual(old.meta,new.meta)
    def test_cached_C_loader_default_off_and_opt_in(self):
        with patch.dict(os.environ,{'DRIFTGUARD_C_CACHED_HEALTH':'0'}):old=load_prediction_model(self.c_file)
        with patch.dict(os.environ,{'DRIFTGUARD_C_CACHED_HEALTH':'1'}):new=load_prediction_model(self.c_file)
        self.assertNotIsInstance(old,CachedHealthModel);self.assertIsInstance(new,CachedHealthModel)

if __name__=='__main__':unittest.main()
