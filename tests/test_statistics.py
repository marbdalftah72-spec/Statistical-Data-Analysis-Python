"""Tests for the statistical primitives (standard library unittest)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from statistical_engine import (benjamini_hochberg, bootstrap_ci, chi_square,
                                cohens_d, compute_summary_statistics, mann_whitney,
                                welch_ttest)


class TestSummary(unittest.TestCase):
    def test_known_series(self):
        s = compute_summary_statistics(pd.Series([1, 2, 3, 4, 5]))
        self.assertEqual(s.n, 5)
        self.assertAlmostEqual(s.mean, 3.0)
        self.assertAlmostEqual(s.median, 3.0)
        self.assertAlmostEqual(s.std_dev, np.std([1, 2, 3, 4, 5], ddof=1))
        self.assertAlmostEqual(s.iqr, 2.0)          # 25th = 2, 75th = 4
        self.assertAlmostEqual(s.skewness, 0.0, places=6)

    def test_nan_values_are_dropped(self):
        s = compute_summary_statistics(pd.Series([1.0, np.nan, 3.0]))
        self.assertEqual(s.n, 2)
        self.assertAlmostEqual(s.mean, 2.0)

    def test_too_short_series_has_no_shapiro(self):
        s = compute_summary_statistics(pd.Series([1.0, 2.0]))
        self.assertIsNone(s.shapiro_p)


class TestEffectSizeAndTests(unittest.TestCase):
    def test_cohens_d_is_zero_for_identical_groups(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(cohens_d(a, a), 0.0)

    def test_cohens_d_sign_follows_the_direction(self):
        low = np.array([1.0, 2.0, 3.0, 4.0])
        high = low + 5
        self.assertGreater(cohens_d(high, low), 0)
        self.assertLess(cohens_d(low, high), 0)

    def test_welch_of_a_sample_with_itself_is_not_significant(self):
        a = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
        res = welch_ttest(a, a)
        self.assertAlmostEqual(res["t"], 0.0)
        self.assertGreater(res["p"], 0.99)
        self.assertAlmostEqual(res["diff"], 0.0)
        self.assertLess(res["ci_low"], 0.0)
        self.assertGreater(res["ci_high"], 0.0)

    def test_welch_detects_a_large_shift(self):
        rng = np.random.default_rng(0)
        a = rng.normal(10, 1, 200)
        b = rng.normal(20, 1, 200)
        res = welch_ttest(a, b)
        self.assertLess(res["p"], 1e-20)
        self.assertAlmostEqual(res["diff"], -10, delta=0.5)
        self.assertLess(res["cohens_d"], -5)

    def test_mann_whitney_is_significant_for_a_clean_separation(self):
        a = np.arange(1, 51, dtype=float)
        b = np.arange(101, 151, dtype=float)
        self.assertLess(mann_whitney(a, b)["p"], 1e-10)


class TestChiSquare(unittest.TestCase):
    def test_independent_table_is_not_significant(self):
        table = pd.DataFrame([[50, 50], [50, 50]])
        self.assertGreater(chi_square(table)["p"], 0.99)

    def test_strong_association_is_significant(self):
        table = pd.DataFrame([[90, 10], [10, 90]])
        res = chi_square(table)
        self.assertLess(res["p"], 1e-20)
        self.assertEqual(res["dof"], 1)

    def test_chi_square_reports_the_smallest_expected_count(self):
        table = pd.DataFrame([[80, 20], [30, 70]])
        self.assertGreater(chi_square(table)["min_expected"], 0)


class TestResamplingAndMultiplicity(unittest.TestCase):
    def test_bootstrap_interval_brackets_the_mean(self):
        rng = np.random.default_rng(1)
        data = rng.normal(5, 1, 300)
        low, high = bootstrap_ci(data, n_boot=500)
        self.assertLess(low, data.mean())
        self.assertGreater(high, data.mean())
        self.assertLess(high - low, 1.0)

    def test_benjamini_hochberg_never_lowers_a_p_value(self):
        raw = [0.001, 0.02, 0.04, 0.5]
        adj = benjamini_hochberg(raw)
        for r, a in zip(raw, adj):
            self.assertGreaterEqual(a, r - 1e-12)
        self.assertTrue(all(x <= 1.0 for x in adj))

    def test_benjamini_hochberg_matches_the_textbook_example(self):
        # p = 0.01, 0.02, 0.03, 0.04 with m = 4 -> 0.04, 0.04, 0.04, 0.04
        adj = benjamini_hochberg([0.01, 0.02, 0.03, 0.04])
        for value in adj:
            self.assertAlmostEqual(value, 0.04, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
