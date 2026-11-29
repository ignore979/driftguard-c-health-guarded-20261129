import unittest
from unittest import mock

import numpy as np

from zhixun.gas_current_qda import KEY, ScoreQDAModel
from zhixun.stage_calibration import CalibratedGasModel


class SparseQDAInferenceTests(unittest.TestCase):
    def test_sparse_scope_matches_original_full_qda_formula(self):
        rng = np.random.default_rng(7)
        model = ScoreQDAModel.__new__(ScoreQDAModel)
        # Exercise the optimized method against a controlled parent implementation.
        base = rng.dirichlet(np.ones(6), size=20)
        base[:3, 5] = 2.0
        base[:3] /= base[:3].sum(axis=1, keepdims=True)
        x = rng.normal(size=(20, 128))
        model.meta = {KEY: {"alpha": .15, "temperature": 1.2, "toluene_only": True},
                      "classes": ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]}
        with mock.patch.object(CalibratedGasModel, "predict", return_value=base), \
             mock.patch("zhixun.gas_current_qda.score_features", return_value=rng.normal(size=(20, 6))) as features, \
             mock.patch("zhixun.gas_current_qda.qda_logits", side_effect=lambda z, p: z):
            # Patch selected-row features separately because the optimized path intentionally avoids other rows.
            selected = base.argmax(axis=1) == 5
            selected_z = rng.normal(size=(int(selected.sum()), 6))
            features.return_value = selected_z
            result = ScoreQDAModel.predict(model, x)
            self.assertTrue(np.array_equal(result[~selected], base[~selected]))
            self.assertEqual(features.call_args.args[1].shape[0], int(selected.sum()))


if __name__ == "__main__":
    unittest.main()
