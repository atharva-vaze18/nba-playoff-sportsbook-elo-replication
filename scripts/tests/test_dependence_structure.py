import unittest

import numpy as np
import pandas as pd

from identification_utils import ROOT


OUT = ROOT / "outputs" / "final_audit"


class DependenceStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(OUT / "canonical_analysis_team_games.csv")
        cls.clustered = pd.read_csv(OUT / "dependence_cluster_comparison.csv")

    def test_every_game_has_two_distinct_perspectives(self):
        grouped = self.data.groupby("game_key")
        self.assertTrue((grouped.size() == 2).all())
        self.assertTrue((grouped.franchise.nunique() == 2).all())
        self.assertEqual(self.data.duplicated(["game_key", "franchise"]).sum(), 0)

    def test_probabilities_outcomes_and_gaps_are_complements(self):
        grouped = self.data.groupby("game_key")
        self.assertLess((grouped.market_prob.sum() - 1).abs().max(), 1e-12)
        self.assertLess((grouped.elo_prob.sum() - 1).abs().max(), 1e-12)
        self.assertLess(grouped.gap.sum().abs().max(), 1e-12)
        self.assertLess((grouped.won_float.sum() - 1).abs().max(), 1e-12)

    def test_playoff_series_identifier_matches_within_game(self):
        self.assertTrue(
            (self.data.groupby("game_key").series_cluster.nunique(dropna=False) == 1).all()
        )

    def test_clustering_changes_only_covariance(self):
        ranges = self.clustered.groupby("model").estimate_pct.agg(np.ptp)
        self.assertLess(ranges.max(), 1e-9)

    def test_one_row_dataset_has_one_record_per_game(self):
        games = pd.read_csv(OUT / "one_row_per_game_analysis_dataset.csv")
        self.assertEqual(len(games), self.data.game_key.nunique())
        self.assertFalse(games.game_id.duplicated().any())


if __name__ == "__main__":
    unittest.main()
