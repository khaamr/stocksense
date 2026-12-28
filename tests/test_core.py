import unittest

import numpy as np
import pandas as pd

from stocksense.features import build_features
from stocksense.forecast import metrics
from stocksense.inventory import compile_simulator, evaluate, reference


def fixture():
    return pd.DataFrame({
        "city_id": [1] * 4, "store_id": [1] * 4, "product_id": [2] * 4,
        "third_category_id": [3] * 4, "dt": ["2025-01-01", "2025-01-02", "2025-01-08", "2025-01-09"],
        "sale_amount": [8., 4., 10., 50.], "stock_hour6_22_cnt": [0, 8, 0, 0],
        "discount": [1.] * 4, "activity_flag": [0] * 4, "holiday_flag": [0] * 4,
        "avg_temperature": [20.] * 4, "split": ["train"] * 4,
    })


class CoreTests(unittest.TestCase):
    def test_recovery_and_calendar_lag(self):
        rows = build_features(fixture())
        self.assertAlmostEqual(rows.iloc[1].recovered_demand, 8.)
        self.assertAlmostEqual(rows.iloc[2].raw_lag7, 8.)
        self.assertAlmostEqual(rows.iloc[2].recovered_lag7, 8.)
        self.assertEqual(rows.iloc[0].history_count, 0)

    def test_no_current_or_future_leakage(self):
        data = fixture()
        before = build_features(data)
        data.loc[2:, "sale_amount"] = 10000.
        data.loc[2:, "stock_hour6_22_cnt"] = 16
        after = build_features(data)
        for column in ["raw_mean28", "recovered_mean28", "category_prior", "raw_lag7",
                       "recovered_lag7", "stockout_mean28"]:
            np.testing.assert_allclose(before.loc[:2, column], after.loc[:2, column], equal_nan=True)

    def test_metrics_and_zero_demand(self):
        self.assertAlmostEqual(metrics([1, 3], [2, 2])["wape"], .5)
        self.assertIsNone(metrics([0], [1])["wape"])

    def test_cpp_matches_python(self):
        exe = compile_simulator()
        orders, demand = [1., 5., 0.], [3., 2., 4.]
        actual = evaluate(exe, orders, demand, 4., 1.)
        expected = reference(orders, demand, 4., 1.)
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key], places=9)


if __name__ == "__main__":
    unittest.main()
