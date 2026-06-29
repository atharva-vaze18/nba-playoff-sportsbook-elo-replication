#!/usr/bin/env python3
"""Regression tests for the exact common-benchmark verification outputs."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from identification_utils import ROOT, holm_adjust


OUT = ROOT / "outputs"


class CommonBenchmarkVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(OUT / "common_benchmark_sample.csv")
        cls.models = pd.read_csv(OUT / "common_benchmark_regressions.csv")
        cls.pairs = pd.read_csv(OUT / "common_benchmark_pairwise_tests.csv")
        cls.placebo = pd.read_csv(OUT / "future_qualification_placebo_inference.csv")

    def test_common_sample_counts_and_pairs(self):
        self.assertEqual(len(self.sample), 17070)
        self.assertEqual(self.sample.game_key.nunique(), 8535)
        playoff = self.sample[self.sample.is_playoff.astype(bool)]
        self.assertEqual(len(playoff), 1082)
        self.assertEqual(playoff.game_key.nunique(), 541)
        self.assertEqual(playoff.series_cluster.nunique(), 99)
        self.assertTrue((self.sample.groupby("game_key").size() == 2).all())

    def test_probabilities_are_complementary(self):
        for column in [
            "market_prob", "paine_probability", "fte_probability", "rolling_probability"
        ]:
            deviation = (self.sample.groupby("game_key")[column].sum() - 1.0).abs().max()
            self.assertLessEqual(deviation, 1e-10, column)

    def test_common_coefficients_are_positive(self):
        expected = {
            "Paine Elo": 13.756038553365562,
            "Archived FiveThirtyEight": 13.127458505325803,
            "Prespecified rolling logit": 8.247608847869806,
        }
        observed = self.models.set_index("benchmark").estimate_pct.to_dict()
        self.assertEqual(set(observed), set(expected))
        for benchmark, value in expected.items():
            self.assertAlmostEqual(observed[benchmark], value, places=10)
            self.assertGreater(observed[benchmark], 0)

    def test_pairwise_differences_equal_model_contrasts(self):
        estimates = self.models.set_index("benchmark").estimate_pct.to_dict()
        for row in self.pairs.itertuples(index=False):
            expected = estimates[row.first_benchmark] - estimates[row.second_benchmark]
            self.assertAlmostEqual(row.difference_pct, expected, places=10)

    def test_three_horizon_holm_adjustment(self):
        ordered = self.placebo.sort_values("horizon_seasons")
        adjusted = holm_adjust(ordered.raw_wild_bootstrap_p.tolist())
        np.testing.assert_allclose(adjusted, ordered.holm_adjusted_wild_p, atol=1e-12)
        self.assertAlmostEqual(ordered.iloc[-1].holm_adjusted_wild_p, 0.060, places=12)


if __name__ == "__main__":
    unittest.main()
