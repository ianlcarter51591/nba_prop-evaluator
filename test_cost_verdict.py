"""Dec 14 cost verdict: every Over skips, Unders within -160 are 1/4-unit entertainment bets, in both sports."""
import unittest

import numpy as np
import pandas as pd

import verdict


class TestCostVerdict(unittest.TestCase):
    def setUp(self) -> None:
        self.saved, verdict.MODE = verdict.MODE, "cost"

    def tearDown(self) -> None:
        verdict.MODE = self.saved

    def test_levels(self) -> None:
        self.assertEqual(verdict.verdict("Over", -110, "Agrees", 1.0, 5.0)["level"], verdict.SKIP)   # Pinnacle no longer matters
        self.assertEqual(verdict.verdict("Yes", 150, "Agrees", 1.0, 5.0)["level"], verdict.SKIP)
        self.assertEqual(verdict.verdict("Under", -120, "Disagrees", 4.0, -3.0)["level"], verdict.UNDER)
        self.assertEqual(verdict.verdict("Under", 105, None, None)["level"], verdict.UNDER)
        self.assertEqual(verdict.verdict("Under", -175, "Agrees", 1.0)["level"], verdict.SKIP)
        self.assertEqual(verdict.verdict("Under", -160, "Agrees", 1.0)["level"], verdict.UNDER)

    def test_sport_cost_text_and_column(self) -> None:
        self.assertIn("-8%", verdict.verdict("Over", -110, None, None, sport="NFL")["why"])
        self.assertIn("-2%", verdict.verdict("Under", -110, None, None, sport="NBA")["why"])
        col = verdict.column(pd.Series(["Over", "Under", "Under"]), pd.Series([-110, -115, -200]), pd.Series(["Agrees"] * 3),
                             pd.Series([1.0] * 3), pd.Series([np.nan] * 3))
        self.assertEqual(col.tolist(), [verdict.SKIP, verdict.UNDER, verdict.SKIP])


class TestBoostedParlay(unittest.TestCase):
    def test_market_chance_and_boost(self) -> None:
        import parlay as pl
        legs = [pl.Leg(f"P{i} Under 20.5 Points", p_model=0.70, odds=-115, p_market=0.52, game=f"G{i}") for i in range(3)]
        plain = pl.evaluate(legs)
        self.assertAlmostEqual(plain["p_joint"], 0.52 ** 3, places=6)               # market chance, not the model's 70%
        self.assertLess(plain["ev_pct"], 0)
        boosted = pl.evaluate(legs, boost_pct=30)
        d = pl.to_decimal(-115) ** 3
        self.assertAlmostEqual(boosted["ev_pct"], 100 * (0.52 ** 3 * (1 + 1.3 * (d - 1)) - 1), places=4)
        self.assertGreater(boosted["ev_pct"], 0)
        self.assertEqual(boosted["verdict"], "PLAY")
        self.assertEqual(boosted["over_legs"], [])
        model = pl.evaluate(legs, use_market=False)
        self.assertAlmostEqual(model["p_joint"], 0.70 ** 3, places=6)
        mixed = pl.evaluate([pl.Leg("A Over 5.5 Rebounds", 0.6, -110, None, "G1"), legs[0]])
        self.assertIn("your chance", mixed["prob_source"])
        self.assertEqual(mixed["over_legs"], ["A Over 5.5 Rebounds"])


if __name__ == "__main__":
    unittest.main()
