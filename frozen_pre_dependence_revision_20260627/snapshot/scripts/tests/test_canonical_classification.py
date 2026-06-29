#!/usr/bin/env python3
"""Boundary tests for the canonical seven-year rule with four-year recency gate."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("reconcile", SCRIPTS / "08_reconcile_classification.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


class CanonicalClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = module.build_table().set_index(["franchise", "season_end"])

    def status(self, franchise, season):
        return bool(self.table.loc[(franchise, season), "canonical"])

    def test_published_map_matches_canonical_everywhere(self):
        self.assertTrue((self.table.published_map == self.table.canonical).all())

    def test_lakers_boundaries(self):
        self.assertFalse(self.status("LAL", 2009))
        self.assertTrue(self.status("LAL", 2010))
        self.assertTrue(self.status("LAL", 2014))
        self.assertFalse(self.status("LAL", 2015))

    def test_heat_boundaries(self):
        self.assertFalse(self.status("MIA", 2012))
        self.assertTrue(self.status("MIA", 2013))
        self.assertTrue(self.status("MIA", 2017))
        self.assertFalse(self.status("MIA", 2018))

    def test_cavaliers_and_warriors_boundaries(self):
        self.assertFalse(self.status("CLE", 2017))
        self.assertTrue(self.status("CLE", 2018))
        self.assertFalse(self.status("CLE", 2021))
        self.assertFalse(self.status("GSW", 2017))
        self.assertTrue(self.status("GSW", 2018))
        self.assertTrue(self.status("GSW", 2025))


if __name__ == "__main__":
    unittest.main()
