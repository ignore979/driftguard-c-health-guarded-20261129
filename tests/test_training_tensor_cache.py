import copy
import unittest

import numpy as np

from zhixun.b_residual import fit_residual_outputs
from zhixun.c_model import fit_epoch
from zhixun.vendor.model import Model


class TrainingTensorCacheTests(unittest.TestCase):
    def test_c_precomputed_normalization_is_exact(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(256, 8))
        y = np.maximum(0, 80 + 12 * x[:, 0])
        parent = Model('regression', [str(i) for i in range(8)], [], x, y, hidden=16)
        parent.meta['profile'] = 'C'
        weights = np.ones(len(y))
        reference = copy.deepcopy(parent)
        candidate = copy.deepcopy(parent)
        a = fit_epoch(reference, x, y, weights, near_weight=1.5, tail_weight=.18)
        b = fit_epoch(candidate, x, y, weights, near_weight=1.5, tail_weight=.18,
                      normalized=candidate.normalized(x))
        self.assertEqual(a, b)
        self.assertEqual(reference.meta, candidate.meta)
        for name in reference.params:
            np.testing.assert_array_equal(reference.params[name], candidate.params[name])
            np.testing.assert_array_equal(reference.first[name], candidate.first[name])
            np.testing.assert_array_equal(reference.second[name], candidate.second[name])

    def test_b_returned_hidden_is_same_completed_forward(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(180, 6))
        y = np.maximum(0, 100 + 10 * x[:, 1])
        model = Model('regression', [str(i) for i in range(6)], [], x, y, hidden=8)
        model.meta['profile'] = 'B'
        added = 4
        model.params['w1'] = np.column_stack((model.params['w1'], rng.normal(size=(6, added))))
        model.params['b1'] = np.r_[model.params['b1'], rng.normal(size=added)]
        model.params['w2'] = np.row_stack((model.params['w2'], np.zeros((added, 1))))
        for state in (model.first, model.second):
            state['w1'] = np.pad(state['w1'], ((0, 0), (0, added)))
            state['b1'] = np.pad(state['b1'], (0, added))
            state['w2'] = np.pad(state['w2'], ((0, added), (0, 0)))
        model.meta['hidden'] += added
        model.meta['parameter_count'] = sum(value.size for value in model.params.values())
        model.validate()
        hidden = fit_residual_outputs(model, x, y, np.ones(len(y)), parent_width=8, penalty=.02)
        expected, _ = model.forward(model.normalized(x))
        np.testing.assert_array_equal(hidden, expected)


if __name__ == '__main__':
    unittest.main()
