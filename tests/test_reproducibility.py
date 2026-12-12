"""Regression tests: headline numbers of the paper must be reproduced by the code."""
import unittest

from src import baselines, process_data as pdta, robustness


class TestPaperNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.log, _, cls.t = pdta.run()

    def est(self, key):
        row = self.t[self.t.test.str.contains(key, regex=False)]
        return row.iloc[0]

    def test_sample(self):
        self.assertEqual(len(self.d), 300)
        self.assertEqual(self.log.attrs["exclusion_rate"], 0.0)
        self.assertEqual(int(self.d.device.sum()), 277)
        self.assertEqual(int(self.d.good_sleep.sum()), 159)

    def test_rq1(self):
        r = self.est("Fisher exact")
        self.assertAlmostEqual(r.estimate, 1.04, places=2)
        self.assertAlmostEqual(r.ci_low, 0.44, places=2)
        self.assertAlmostEqual(r.ci_high, 2.43, places=2)

    def test_rq3_stress(self):
        r = self.est("Logistic OR, good sleep quality: stress level")
        self.assertAlmostEqual(r.estimate, 0.76, places=2)
        self.assertLess(r.p_value, 0.002)

    def test_baseline_ordering(self):
        c = baselines.compare_rq3(self.d)
        ll = dict(zip(c.model.str[:2], c.cv_logloss))
        self.assertLess(ll["M2"], ll["M0"])      # stress-only beats the baseline
        self.assertGreater(ll["M1"], ll["M0"])   # device-only does not

    def test_detectable_effect(self):
        e = robustness.detectable_effect(self.d).iloc[0]
        self.assertAlmostEqual(e.min_detectable_diff_pp, 29, delta=1)


if __name__ == "__main__":
    unittest.main()
