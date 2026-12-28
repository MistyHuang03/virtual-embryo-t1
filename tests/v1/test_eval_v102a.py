"""Boundary tests for the independent E9.5 source-abundance tiers."""
import unittest
import numpy as np
from embryo_dynamics.eval_v102a import health_gates


class HealthTests(unittest.TestCase):
    def evaluate(self, key=None, ix=0, value=None, ess=600.):
        a = dict(source_mass=np.array([.005, .002, 0.]), source_weighted=np.array([.002, .0008, 0.]),
                 endpoint_soft=np.array([.001, .00005, .75]), old_soft=np.array([.28, .0002, .5]))
        if key:
            a[key][ix] = value
        return health_gates(**a, ess=ess)

    def test_inclusive_edges_and_absent_type(self):
        gates, rows = self.evaluate()
        self.assertTrue(all(gates.values()))
        self.assertEqual(list(rows), [0, 1])
        self.assertEqual(rows[0]["tier"], "regular")
        self.assertEqual(rows[1]["tier"], "ultrarare")

    def test_regular_soft_and_source_floor(self):
        for key, gate in (("endpoint_soft", "soft_floor"), ("source_weighted", "source_floor")):
            with self.subTest(key=key):
                gates, rows = self.evaluate(key, 0, .000999)
                self.assertFalse(gates["all_types"])
                self.assertFalse(rows[0]["checks"][gate])

    def test_retention_applies_to_both_tiers(self):
        for ix, value in ((0, .00199), (1, .000799)):
            with self.subTest(ix=ix):
                gates, rows = self.evaluate("source_weighted", ix, value)
                self.assertFalse(gates["all_types"])
                self.assertFalse(rows[ix]["checks"]["retention"])

    def test_rare_absolute_floor(self):
        gates, rows = self.evaluate("endpoint_soft", 1, .000049)
        self.assertFalse(gates["all_types"])
        self.assertFalse(rows[1]["checks"]["rare_soft_floor"])

    def test_rare_relative_release_floor(self):
        gates, rows = self.evaluate("old_soft", 1, .000201)
        self.assertFalse(gates["all_types"])
        self.assertTrue(rows[1]["checks"]["rare_soft_floor"])
        self.assertFalse(rows[1]["checks"]["rare_vs_release"])

    def test_ess_floor(self):
        self.assertFalse(self.evaluate(ess=599.99)[0]["ess"])

    def test_caps_and_finite(self):
        for ix in (0, 1):
            for key, gate in (("source_weighted", "source_cap"), ("endpoint_soft", "soft_cap")):
                for value in (.40001, np.inf, np.nan):
                    with self.subTest(ix=ix, key=key, value=value):
                        self.assertFalse(self.evaluate(key, ix, value)[1][ix]["checks"][gate])
                self.assertTrue(self.evaluate(key, ix, .40)[1][ix]["checks"][gate])

