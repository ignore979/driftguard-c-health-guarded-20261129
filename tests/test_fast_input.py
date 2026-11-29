import math
import unittest

import numpy as np

from zhixun.fast_input import CompiledInputSchema
from zhixun.vendor.data import flatten


class FastInputTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {"settings": [10.0, 2.5], "sensors": {"a": [1, 2], "b": 3.0}}
        self.paths, self.expected = flatten(self.inputs)
        self.schema = CompiledInputSchema(self.paths)

    def test_matches_strict_flatten_order(self):
        np.testing.assert_array_equal(self.schema.values(self.inputs), self.expected)

    def test_rejects_schema_and_numeric_changes(self):
        cases = [
            {**self.inputs, "extra": 1},
            {"settings": [10.0], "sensors": self.inputs["sensors"]},
            {"settings": [10.0, True], "sensors": self.inputs["sensors"]},
            {"settings": [10.0, math.nan], "sensors": self.inputs["sensors"]},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.schema.values(value)


if __name__ == "__main__":
    unittest.main()
