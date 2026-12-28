import unittest

import numpy as np
import pandas as pd

from stocksense.hypotheses import cluster_interval, cost


class HypothesisTests(unittest.TestCase):
    def test_constant_paired_effect(self):
        rows = pd.DataFrame({"city_id": [1, 1, 1], "store_id": [2, 2, 3]})
        result = cluster_interval(rows, [-2., -2., -2.], seed=42, reps=200)
        self.assertEqual(result["estimate"], -2.)
        self.assertEqual(result["ci95"], [-2., -2.])
        self.assertEqual(result["stores"], 2)

    def test_cost_asymmetry(self):
        np.testing.assert_array_equal(cost([4, 4], [3, 5], 4, 1), [4, 1])


if __name__ == "__main__":
    unittest.main()
