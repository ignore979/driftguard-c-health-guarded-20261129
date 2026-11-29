from pathlib import Path
import unittest,json,copy,tempfile,numpy as np
from zhixun.contest_next_runtime import load_model
from zhixun.data import load_dataset
from zhixun.a_gas_runtime import HEAD_KEY
from zhixun.stage_calibration import GAS_KEY
from zhixun.gas_frozen_qda_guard import fit_frozen_qda,enable_frozen_qda

class FrozenGuardInvariants(unittest.TestCase):
    def test_actual_parent_preservation_and_roundtrip(self):
        r=Path.cwd();cfg=json.loads((r/'configs/enterprise_generalization_20261126.json').read_text(encoding='utf-8'));parent=load_model(r/cfg['selected_checkpoints']['A']);data=load_dataset(r/'data/A/train.jsonl',parent,'A');before=parent.predict(data.x);model,_=fit_frozen_qda(parent,data.x,data.y,alpha=.15,ethanol_edge=False)
        self.assertEqual(model.meta[HEAD_KEY],parent.meta[HEAD_KEY]);self.assertEqual(model.meta[GAS_KEY],parent.meta[GAS_KEY])
        for key in parent.params:np.testing.assert_array_equal(model.params[key],parent.params[key])
        pred=model.predict(data.x);mask=before.argmax(axis=1)!=parent.meta['classes'].index('Toluene');np.testing.assert_array_equal(pred[mask],before[mask]);np.testing.assert_array_equal(parent.predict(data.x),before)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.npz';model.save(path);restored=enable_frozen_qda(load_model(path));np.testing.assert_array_equal(pred,restored.predict(data.x));np.testing.assert_array_equal(pred,enable_frozen_qda(restored).predict(data.x))

if __name__=='__main__':unittest.main()
