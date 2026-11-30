import copy
import os
import unittest
from unittest.mock import patch

from zhixun.contest_next_runtime import decision


class BMetricFirstPriorTests(unittest.TestCase):
    @staticmethod
    def panel(rmse, mae, near_rmse, p95=50.):
        return {
            'overall': {'rows': 100, 'rmse': rmse, 'mae': mae,
                        'overestimate_p95': p95},
            'near_failure': {'rows': 20, 'rmse': near_rmse,
                             'overestimate_p95': p95},
        }

    def test_metric_first_prior_allows_bounded_near_rmse_tradeoff(self):
        origin=self.panel(540.,430.,200.)
        parent=copy.deepcopy(origin)
        candidate=self.panel(525.,420.,207.)
        with patch.dict(os.environ,{'DRIFTGUARD_B_HEALTHY_PRIOR':'1',
                                    'DRIFTGUARD_B_FAILURE_SAFETY':'1'}):
            allowed,reasons=decision('B',origin,origin['overall'],candidate['overall'],
                                     parent,candidate)
        self.assertTrue(allowed);self.assertEqual(reasons,[])

    def test_near_risk_above_registered_tolerance_is_rejected(self):
        origin=self.panel(540.,430.,200.)
        candidate=self.panel(525.,420.,209.)
        with patch.dict(os.environ,{'DRIFTGUARD_B_HEALTHY_PRIOR':'1'}):
            allowed,reasons=decision('B',origin,origin['overall'],candidate['overall'],
                                     origin,candidate)
        self.assertFalse(allowed)
        self.assertIn('near_failure_rmse_within_four_percent_of_origin',reasons)


if __name__=='__main__':
    unittest.main()
