import unittest

from zhixun.objective_score import (
    ResourceCost,
    benefit,
    mean_performance_score,
    package_recovery_score,
    package_stability_score,
    resource_points,
    stage_gain,
    worst_stage_score,
)


class ObjectiveScoreTests(unittest.TestCase):
    def test_gain_directions_and_negative_mean_cancellation(self):
        self.assertEqual(stage_gain("A", 0.6, 0.5, 0.7), 0.5)
        self.assertEqual(stage_gain("B", 75.0, 100.0, 50.0), 0.5)
        gains = {"A": [0.8, 0.4], "B": [0.3], "C": [-0.1]}
        self.assertAlmostEqual(mean_performance_score(gains), 15 * (0.6 + 0.3 + 0) / 3)
        self.assertAlmostEqual(worst_stage_score(gains), 5 * (0.4 + 0.3 + 0) / 3)

    def test_recovery_first_second_and_missing(self):
        self.assertEqual(package_recovery_score("A", [0.8, 0.71, 0.75], [1]), 2.5)
        self.assertEqual(package_recovery_score("B", [90.0, 101.0, 99.0], [1]), 2.5)
        self.assertEqual(package_recovery_score("C", [90.0, 120.0], [1]), 0.0)
        self.assertEqual(package_recovery_score("A", [0.5], []), 5.0)

    def test_stability_and_resources(self):
        self.assertEqual(package_stability_score("A", [(0.8, 0.76)]), 5.0)
        self.assertEqual(package_stability_score("B", [(100.0, 100.0 / 0.95)]), 5.0)
        gains = {"A": [0.6], "B": [0.3], "C": [-0.1]}
        self.assertAlmostEqual(benefit(gains), 0.8 / 3)
        self.assertEqual(ResourceCost(3600, settled_tokens=1_000_000, released_labels=1000).value(), 3.0)
        self.assertEqual(resource_points(0.1, 10.0, []), 5.0)
        self.assertEqual(resource_points(0.0, 10.0, [1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
