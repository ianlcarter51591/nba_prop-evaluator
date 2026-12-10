"""Tests for the plain BET / STRONG BET / FADE / PASS verdict."""
import unittest

import pandas as pd

import verdict as v


class TestVerdict(unittest.TestCase):
    def test_levels(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.8, -3.0)["level"], v.BET)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 2.5, -3.0)["level"], v.BET)                 # 2.5 is inside the rule
        self.assertEqual(v.verdict("Under", -135, "Agrees", -2.0, 1.2)["level"], v.STRONG)          # + blended EV
        self.assertEqual(v.verdict("Over", -110, "Agrees", 3.4, 2.0)["level"], v.FADE)              # gap too big
        self.assertEqual(v.verdict("Over", 125, "Agrees", 1.0, 5.0)["level"], v.FADE)               # plus money beats everything
        self.assertEqual(v.verdict("Over", -110, "Disagrees", -2.0, None)["level"], v.FADE)
        self.assertEqual(v.verdict("Over", -110, "Flat", 0.3, None)["level"], v.FADE)
        self.assertEqual(v.verdict("Over", -110, None, None, None)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -110, "No Pinnacle", None, None)["level"], v.PASS)
        self.assertEqual(v.verdict("Over", -110, "Different line", None, None)["level"], v.PASS)
        self.assertIn("Don't flip", v.verdict("Over", -110, "Disagrees", -2.0)["why"])
        self.assertEqual(v.verdict("Under", -130, "Agrees", 1.0)["headline"], "✅ BET: Under at -130")

    def test_nba_model_edge_tiers(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, None, "Points", model_edge=9.0)["level"], v.STRONG)
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, None, "Points", model_edge=15.0)["level"], v.STRONG)   # 15 is inside
        self.assertEqual(v.verdict("Over", -120, "Agrees", 1.5, 3.0, "Points", model_edge=3.0)["level"], v.BET)       # small lean
        far = v.verdict("Over", -120, "Agrees", 1.5, 3.0, "Points", model_edge=22.0)
        self.assertEqual(far["level"], v.PASS)
        self.assertIn("missing news", far["why"])
        self.assertEqual(v.verdict("Over", -120, "Disagrees", -1.5, None, "Points", model_edge=9.0)["level"], v.FADE)  # rule first
        self.assertEqual(v.verdict("Over", -120, "Agrees", 3.0, None, "Points", model_edge=9.0)["level"], v.FADE)     # gap first
        self.assertEqual(v.verdict("Under", -110, "Agrees", 1.0, None, "Rushing Yards", "NFL", model_edge=25.0)["level"], v.LEAN)  # NFL: no tiers
        d = pd.DataFrame({"SIDE": ["Over"] * 3, "ODDS": [-110] * 3, "PIN": ["Agrees"] * 3, "GAP": [1.0] * 3, "E": [9.0, 2.0, 20.0]})
        self.assertEqual(list(v.column(d["SIDE"], d["ODDS"], d["PIN"], d["GAP"], pd.Series([None] * 3), model_edge=d["E"], sport="NBA")),
                         [v.STRONG, v.BET, v.PASS])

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
        self.assertEqual(list(v.column(d["SIDE"], d["ODDS"], d["PIN"], d["PIN_GAP"], d["EV"])), [v.BET, v.FADE])
        calls = []
        st = type("St", (), {nm: (lambda n_: (lambda *a, **k: calls.append(n_)))(nm) for nm in ("success", "error", "warning")})()
        for want, args in (("success", ("Over", -110, "Agrees", 1.0)), ("error", ("Over", 120, "Agrees", 1.0)),
                           ("warning", ("Over", -110, None, None))):
            v.render(st, v.verdict(*args))
            self.assertEqual(calls[-1], want)


if __name__ == "__main__":
    unittest.main()
