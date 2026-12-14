"""Tests for the plain BET / STRONG BET / FADE / PASS verdict."""
import unittest

import numpy as np
import pandas as pd

import verdict as v



def setUpModule() -> None:          # these tests check the older Pinnacle rule (verdict.MODE = "pinnacle")
    import verdict as _v
    _v._SAVED_MODE, _v.MODE = _v.MODE, "pinnacle"


def tearDownModule() -> None:
    import verdict as _v
    _v.MODE = getattr(_v, "_SAVED_MODE", "cost")

class TestVerdict(unittest.TestCase):
    def test_levels(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.8, -3.0)["level"], v.PASS)                # no calibrated edge (Dec 11)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 2.5, -3.0)["level"], v.PASS)                # 2.5 is inside the gap rule
        self.assertEqual(v.verdict("Under", -135, "Agrees", -2.0, 1.2)["level"], v.STRONG)          # + calibrated EV
        self.assertEqual(v.verdict("Over", -110, "Agrees", 3.4, 2.0)["level"], v.FADE)              # gap too big
        self.assertEqual(v.verdict("Over", 125, "Agrees", 1.0, 5.0)["level"], v.FADE)               # plus money beats everything
        self.assertEqual(v.verdict("Over", -110, "Disagrees", -2.0, None)["level"], v.FADE)
        self.assertEqual(v.verdict("Over", -110, "Flat", 0.3, None)["level"], v.FADE)
        self.assertEqual(v.verdict("Over", -110, None, None, None)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -110, "No Pinnacle", None, None)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -110, "Different line", None, None)["level"], v.PASS)
        self.assertIn("Don't flip", v.verdict("Over", -110, "Disagrees", -2.0)["why"])
        self.assertEqual(v.verdict("Under", -130, "Agrees", 1.0)["headline"], "⏸️ PASS: Pinnacle agrees, no calibrated edge")
        self.assertEqual(v.verdict("Under", -130, "Agrees", 1.0, 0.8)["headline"], "⭐ STRONG BET: Under at -130")

    def test_nba_calibrated_ev(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        # The raw model edge no longer decides anything in NBA: only the calibrated EV does.
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, None, "Points", model_edge=9.0)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, -0.5, "Points", model_edge=12.0)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, 3.0, "Points", model_edge=3.0)["level"], v.STRONG)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, 3.0, "Points", model_edge=22.0)["level"], v.STRONG)  # no 15-pt cap
        self.assertIn("tracking only", v.verdict("Over", -120, "Agrees", 1.5, -2.0, "Points")["why"])
        self.assertEqual(v.verdict("Over", -120, "Disagrees", -1.5, None, "Points", model_edge=9.0)["level"], v.FADE)  # rule first
        self.assertEqual(v.verdict("Over", -120, "Agrees", 3.0, None, "Points", model_edge=9.0)["level"], v.FADE)     # gap first
        self.assertEqual(v.verdict("Under", -110, "Agrees", 1.0, None, "Rushing Yards", "NFL", model_edge=25.0)["level"], v.LEAN)  # NFL: no tiers
        d = pd.DataFrame({"SIDE": ["Over"] * 3, "ODDS": [-110] * 3, "PIN": ["Agrees"] * 3, "GAP": [1.0] * 3, "EV": [2.0, -1.0, None]})
        self.assertEqual(list(v.column(d["SIDE"], d["ODDS"], d["PIN"], d["GAP"], d["EV"], sport="NBA")), [v.STRONG, v.PASS, v.PASS])

    def test_calibrated_ev(self):
        dec = 1.0 + 100.0 / 110.0
        self.assertAlmostEqual(float(v.calibrated_ev(60.0, 50.0, -110, w=1.0)[0]), 100 * (0.60 * dec - 1), places=3)   # pure model
        self.assertAlmostEqual(float(v.calibrated_ev(60.0, 50.0, -110, w=0.0)[0]), 100 * (0.50 * dec - 1), places=3)   # pure market
        mid = float(v.calibrated_ev(60.0, 50.0, -110, w=0.05)[0])
        self.assertTrue(100 * (0.50 * dec - 1) < mid < 100 * (0.51 * dec - 1))          # a 10-pt model lean barely moves it at w=0.05
        self.assertTrue(np.isnan(v.calibrated_ev(None, 50.0, -110)[0]))
        out = v.calibrated_ev(pd.Series([60.0, 55.0]), pd.Series([50.0, 50.0]), pd.Series([-110, 50]))
        self.assertEqual(len(out), 2)
        self.assertTrue(np.isnan(out[1]))                                                 # +50 isn't valid American odds

    def test_nfl_rule(self):
        nfl = lambda *a, **k: v.verdict(*a, sport="NFL", **k)
        lean = nfl("Under", -115, "Agrees", 4.2, None, "Rushing Yards")
        self.assertEqual(lean["level"], v.LEAN)                                          # agrees = LEAN, never BET, in NFL
        self.assertIn("unproven", lean["headline"])
        self.assertEqual(nfl("Over", -110, "Agrees", 1.0, 3.0, "Receiving Yards", model_edge=9.0)["level"], v.LEAN)   # fade removed
        self.assertEqual(nfl("Over", 140, "Agrees", 1.0, None, "Receptions")["level"], v.LEAN)                       # plus money not faded
        self.assertEqual(nfl("Over", -110, "Disagrees", -2.0, None, "Receptions")["level"], v.FADE)                  # lost both weeks
        self.assertEqual(nfl("Over", -110, "Flat", 0.2, None, "Receptions")["level"], v.PASS)
        self.assertEqual(nfl("Over", -110, None, None, None, "Receptions")["level"], v.PASS)
        self.assertEqual(v.verdict("Under", -115, "Agrees", 4.2, None, "Rebounds", "NBA")["level"], v.FADE)          # NBA unchanged
        self.assertEqual(v.verdict("Over", 140, "Agrees", 1.0, None, "Points", "NBA")["level"], v.FADE)
        self.assertIsNone(v.gap_cap("NFL"))
        self.assertEqual(v.gap_cap("NBA"), 2.5)
        calls = []
        st = type("St", (), {nm: (lambda n_: (lambda *a, **k: calls.append(n_)))(nm) for nm in ("success", "error", "warning", "info")})()
        v.render(st, lean)
        self.assertEqual(calls[-1], "info")

    def test_column_and_render(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        d = pd.DataFrame({"SIDE": ["Over", "Under"], "ODDS": [-110, 140], "PIN": ["Agrees", "Agrees"], "PIN_GAP": [1.0, 1.0], "EV": [-1, 3]})
        self.assertEqual(list(v.column(d["SIDE"], d["ODDS"], d["PIN"], d["PIN_GAP"], d["EV"])), [v.PASS, v.FADE])
        calls = []
        st = type("St", (), {nm: (lambda n_: (lambda *a, **k: calls.append(n_)))(nm) for nm in ("success", "error", "warning")})()
        for want, args in (("success", ("Over", -110, "Agrees", 1.0, 2.0)), ("error", ("Over", 120, "Agrees", 1.0)),
                           ("warning", ("Over", -110, None, None))):
            v.render(st, v.verdict(*args))
            self.assertEqual(calls[-1], want)


if __name__ == "__main__":
    unittest.main()
