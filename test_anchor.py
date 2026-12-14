"""anchor.py: signals, offset fit, walk-forward selection (keeps a real signal, drops noise), live view."""
import unittest

import numpy as np
import pandas as pd

import anchor as an


def synthetic(n: int = 1500, real: float = 0.6, seed: int = 0) -> pd.DataFrame:
    """Market chance + one real signal (L5_VS_LINE) + noise signals; outcomes drawn from the true model."""
    r = np.random.default_rng(seed)
    days = pd.date_range("2026-10-20", periods=30).strftime("%Y-%m-%d")
    d = pd.DataFrame({"PROP_ID": [f"p{i}" for i in range(n)], "DAY": r.choice(days, n), "LINE": 10.5,
                      "P_MKT": r.uniform(0.35, 0.65, n), "L5_VS_LINE": r.normal(0, 1, n), "HIT_L10": r.normal(0, 1, n),
                      "USAGE_TREND": r.normal(0, 1, n), "OVER_LEAN": 1.0, "OVER": -110, "UNDER": -110})
    p = an._sig(an._logit(d["P_MKT"].to_numpy()) + real * d["L5_VS_LINE"].to_numpy())
    d["ACTUAL"] = np.where(r.uniform(size=n) < p, 12.0, 9.0)
    return d


class TestSignals(unittest.TestCase):
    def test_features_point_in_time(self) -> None:
        logs = pd.DataFrame({"DATE": [f"2026-11-{d:02d}" for d in range(1, 11)], "MINUTES": [30] * 7 + [36] * 3,
                             "POINTS": [10] * 7 + [20] * 3, "SEASON": "current", "OPPONENT": "vs BOS"})
        f = an.features(logs, "POINTS", "MINUTES", 14.5, "2026-11-11")
        self.assertGreater(f["L5_VS_LINE"], 0)                                 # median of last 5 = 20 > 14.5
        self.assertAlmostEqual(f["HIT_L10"], 0.3 - 0.5)
        self.assertGreater(f["USAGE_TREND"], 0)
        self.assertEqual((f["REST"], f["B2B"]), (1.0, 1.0))
        self.assertTrue(np.isnan(an.features(logs.head(2), "POINTS", "MINUTES", 14.5, "2026-11-03")["L5_VS_LINE"]))

    def test_nfl_logs_no_dates(self) -> None:
        logs = pd.DataFrame({"SEASON_TAG": ["prior"] * 5 + ["current"] * 4, "RECEPTIONS": [3, 3, 3, 3, 3, 6, 6, 7, 7],
                             "TARGETS": [4] * 5 + [6, 7, 9, 10]})
        f = an.features(logs, "RECEPTIONS", "TARGETS", 5.5, None, cur_col="SEASON_TAG", date_col=None)
        self.assertGreater(f["SEASON_VS_LINE"], 0)                             # this season's 6.5 average > 5.5
        self.assertAlmostEqual(f["N_GAMES"], np.log1p(4))
        self.assertTrue(np.isnan(f["REST"]))
        self.assertGreater(f["USAGE_TREND"], 0)

    def test_market_prefers_pinnacle(self) -> None:
        p = pd.DataFrame({"PIN_P_OVER": [60.0, np.nan], "DK_P_OVER": [50.0, 45.0]})
        self.assertEqual(an.market_p_over(p).round(2).tolist(), [0.60, 0.45])


class TestFit(unittest.TestCase):
    def test_tiny_signal_rejected_as_luck(self) -> None:
        af, tab, _r = an.fit(synthetic(n=900, real=0.03, seed=5), "NFL", "now", candidates=["L5_VS_LINE", "HIT_L10"])
        self.assertEqual(af.signals, [])
        self.assertFalse(tab["KEPT"].any() if not tab.empty else False)

    def test_keeps_real_signal_drops_noise(self) -> None:
        af, tab, rep = an.fit(synthetic(), "NFL", "now", candidates=["OVER_LEAN", "L5_VS_LINE", "HIT_L10", "USAGE_TREND"])
        self.assertIn("L5_VS_LINE", af.signals)
        self.assertNotIn("HIT_L10", af.signals)
        self.assertNotIn("USAGE_TREND", af.signals)
        self.assertGreater(af.gain, 2 * af.se)
        self.assertLess(af.anchored_ll, af.market_ll)
        self.assertGreater(af.beta[af.signals.index("L5_VS_LINE")], 0)
        bets = an.test_bets(rep["frame"], rep["pred"])
        self.assertGreater(bets["BETS"].iloc[0], 0)

    def test_pure_noise_keeps_nothing(self) -> None:
        af, _tab, _rep = an.fit(synthetic(real=0.0, seed=3), "NFL", "now", candidates=["L5_VS_LINE", "HIT_L10", "USAGE_TREND"])
        self.assertEqual(af.signals, [])
        p = af.predict(pd.DataFrame([{"L5_VS_LINE": 2.0}]), [0.55])
        self.assertAlmostEqual(float(p[0]), 0.55, places=6)                    # no signal: the market itself

    def test_json_round_trip_and_live_view(self) -> None:
        af, _t, _r = an.fit(synthetic(), "NFL", "now", candidates=["L5_VS_LINE"])
        back = an.AnchorFit.from_json(af.to_json())
        self.assertEqual(back.signals, af.signals)
        v = an.anchored_view(back, {"L5_VS_LINE": 2.0}, 0.50, -110, -110, 10.5, sd=3.0)
        self.assertGreater(v["p_over"], 0.5)
        self.assertEqual(v["best"], "Over")
        self.assertGreater(v["mu"], 10.5)
        flat = an.anchored_view(None, {}, 0.50, -110, -110, 10.5)
        self.assertFalse(flat["edge"])                                          # market alone: both sides -EV at -110
        self.assertIsNone(an.AnchorFit.from_json("not json"))

    def test_build_resumes(self) -> None:
        props = pd.DataFrame({"PROP_ID": ["a", "b", "c"], "DAY": "2026-11-01", "GAME": "X @ Y", "PLAYER": ["A", "B", "C"],
                              "STAT": ["Points", "Points", "ANYTIME TOUCHDOWN SCORER"], "LINE": 10.5, "OVER": -110, "UNDER": -110,
                              "PIN_P_OVER": 55.0, "DK_P_OVER": 50.0, "ACTUAL": [12, np.nan, 1]})
        calls = []
        fn = lambda r: (calls.append(r["PROP_ID"]), {"L5_VS_LINE": 1.0})[1]
        first = an.build(props, fn)
        self.assertEqual(calls, ["a"])                                          # ungraded and TD props skipped
        props.loc[1, "ACTUAL"] = 8
        second = an.build(props, fn, done=first)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(sorted(second["PROP_ID"]), ["a", "b"])
        self.assertAlmostEqual(second.set_index("PROP_ID").loc["a", "P_MKT"], 0.55)


if __name__ == "__main__":
    unittest.main()
