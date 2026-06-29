#!/usr/bin/env python3
"""Unit tests for mechanical dynasty transition boundaries."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("transitions", SCRIPTS / "02_dynasty_transitions.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DynastyTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        finals = pd.read_csv(SCRIPTS.parents[0] / "data" / "manual" / "nba_finals_history.csv")
        cls.table = MODULE.build_mechanical_classification(finals).set_index(["franchise", "season_end"])

    def status(self, franchise, season):
        try:
            return bool(self.table.loc[(franchise, season), "qualifies"])
        except KeyError:
            return False

    def test_lakers_enter_only_after_completed_2010_finals(self):
        self.assertFalse(self.status("LAL", 2010))
        self.assertTrue(self.status("LAL", 2011))

    def test_heat_enter_only_after_completed_2013_finals(self):
        self.assertFalse(self.status("MIA", 2013))
        self.assertTrue(self.status("MIA", 2014))

    def test_warriors_and_cavaliers_enter_in_2018(self):
        for franchise in ["GSW", "CLE"]:
            self.assertFalse(self.status(franchise, 2017))
            self.assertTrue(self.status(franchise, 2018))

    def test_warriors_lose_status_when_window_no_longer_qualifies(self):
        self.assertTrue(self.status("GSW", 2021))
        self.assertFalse(self.status("GSW", 2022))


if __name__ == "__main__":
    unittest.main()
