"""Tests for the shot-based shadow models (Points and 3-Pointers Made)."""
import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

import shadow_models as sm
from test_integration import CLEAN_INJ, ALLOWED, load_app


class TestMath(unittest.TestCase):
    def test_shrunk_pct(self):
        self.assertAlmostEqual(sm.shrunk_pct(0, 0, 0, 0, "3")[0], 0.36)
        self.assertAlmostEqual(sm.shrunk_pct(0, 0, 0, 0, "FT")[0], 0.78)
        hot, _ = sm.shrunk_pct(15, 25, 120, 330, "3")                       # 60% on 25 tries, 36% last year
        self.assertTrue(0.36 < hot < 0.42)                                   # a hot stretch barely moves it
        steady, n = sm.shrunk_pct(150, 400, 160, 400, "3")
        self.assertAlmostEqual(steady, (150 + 250 * ((160 + 36) / 500)) / 650)
        self.assertEqual(n, 650)
        two, _ = sm.shrunk_pct(60, 100, 0, 0, "2")                           # twos settle faster (K 150)
        self.assertAlmostEqual(two, (60 + 150 * 0.54) / 250)

    def test_threes_draws(self):
        att = np.full(20000, 6.0)
        m = sm.makes_from_attempts(att, 0.40, 10000)
        self.assertAlmostEqual(m.mean(), 2.4, places=1)
        self.assertGreater(sm.makes_from_attempts(att, 0.40, 50).std(), m.std())     # unsure % -> wider
        s = sm.summarize(m, 2.5, attempts=6.0)
        self.assertAlmostEqual(s["p_over"] + s["p_under"], 100.0)
        self.assertEqual(s["attempts"], 6.0)

    def test_points_mean_and_three_heavy_is_wider(self):
        mins = np.full(40000, 30.0)
        pct = {"2": (0.54, 1e6), "3": (0.36, 1e6), "FT": (0.80, 1e6)}
        inside = sm.simulate_points(mins, 30.0, 12.0, 1.0, 4.0, 0.15, pct)["points"]
        deep = sm.simulate_points(mins, 30.0, 12.0, 11.0, 4.0, 0.15, pct)["points"]
        self.assertAlmostEqual(inside.mean(), 2 * 11 * 0.54 + 3 * 1 * 0.36 + 4 * 0.80, delta=0.2)
        self.assertAlmostEqual(deep.mean(), 2 * 1 * 0.54 + 3 * 11 * 0.36 + 4 * 0.80, delta=0.2)
        self.assertGreater(deep.std() / deep.mean(), inside.std() / inside.mean())    # threes make scoring lumpier
        self.assertAlmostEqual(sm.usage_cv(0.30, 15.0), np.sqrt(0.09 - 1 / 15))
        self.assertEqual(sm.usage_cv(0.1, 15.0), sm.CV_U_MIN)


class TestCompare(unittest.TestCase):
    def frame(self, stat, n=200):
        rng = np.random.default_rng(0)
        actual = rng.poisson(12, n).astype(float)
        return pd.DataFrame({"STATUS": "Graded", "STAT": stat, "LINE": 12.5, "ACTUAL": actual, "P_OVER": 45.0,
                             "SHADOW_P_OVER": np.where(actual > 12.5, 70.0, 30.0), "PM_OVER": 44.0, "MU": 12.0, "SHADOW_MU": 12.0})

    def test_points_and_threes_kept_apart(self):
        d = pd.concat([self.frame("Points"), self.frame("Pts + Reb", 50), self.frame("3-Pointers Made", 30)], ignore_index=True)
        pts = sm.compare(d, "POINTS").set_index("MODEL")
        self.assertEqual(pts.at["Current model", "PROPS"], 200)                     # combos left out
        self.assertLess(pts.at["Shot-based shadow", "LOG_LOSS"], pts.at["Current model", "LOG_LOSS"])
        self.assertEqual(sm.compare(d, "3-POINT")["PROPS"].max(), 30)
        calls = []
        st = type("St", (), {})()
        for nm in ("markdown", "caption", "dataframe", "success", "info"):
            setattr(st, nm, (lambda n_: (lambda *a, **k: calls.append(n_)))(nm))
        sm.render(st, d)
        self.assertNotIn("success", calls)                                           # both stats switched: tables + notes only
        self.assertIn("caption", calls)                                              # threes: only 30 so far
        self.assertIsNone(sm.compare(d.drop(columns=["SHADOW_P_OVER"]), "POINTS"))


class TestInApp(unittest.TestCase):
    def logs(self, app, three_share=0.4):
        rng = np.random.default_rng(1)
        rows = []
        for season, n, start in (("prior", 40, "2025-12-01"), ("current", 12, "2026-10-25")):
            for d in pd.date_range(start, periods=n, freq="2D"):
                fga = float(rng.poisson(14))
                tpa = float(rng.binomial(int(fga), three_share))
                fta = float(rng.poisson(4))
                tpm, twm, ftm = float(rng.binomial(int(tpa), 0.37)), float(rng.binomial(int(fga - tpa), 0.53)), float(rng.binomial(int(fta), 0.8))
                row = {"DATE": d.strftime("%Y-%m-%d"), "OPPONENT": "vs. BOS", "MINUTES": 32.0, "SEASON": season}
                for col in app.STAT_COL.values():
                    row[col] = 5.0
                row.update({"FGA": fga, "3PA": tpa, "FTA": fta, "FGM": tpm + twm, "FTM": ftm, "3-POINTERS MADE": tpm,
                            "POINTS": 2 * twm + 3 * tpm + ftm})
                rows.append(row)
        return pd.DataFrame(rows)

    def evaluate(self, app, logs, stat, line):
        allowed = ALLOWED(1.0)
        with patch.object(app, "fetch_player_logs", return_value=(logs, None)), \
             patch.object(app, "load_team_scoring", return_value=pd.DataFrame()), \
             patch.object(app, "opp_multiplier", return_value=(1.0, None)), \
             patch.object(app, "load_team_game_dates", return_value=[]), \
             patch.object(app, "load_team_abbr_meta", return_value=[("2", "Boston Celtics", "BOS")]), \
             patch.object(app, "load_opp_allowed", return_value=allowed), \
             patch.object(app, "load_opp_allowed_recent", return_value=allowed), \
             patch.object(app, "injury_adjustment", return_value=dict(CLEAN_INJ)), \
             patch.object(app, "opp_position_detail", return_value=None):
            return app.evaluate_nba_prop("Test Player", stat, line, -110, -110, "Boston Celtics", date(2026, 11, 7))

    def test_points_now_live_shot_model(self):
        app = load_app()
        logs = self.logs(app)
        res = self.evaluate(app, logs, "Points", 17.5)
        self.assertNotIn("error", res)
        self.assertIsNone(res["shadow"])                                            # points are now the live shot-based model
        pm = res["points_model"]
        self.assertAlmostEqual(pm["three_share"], 40.0, delta=6.0)
        self.assertAlmostEqual(res["mu"], logs["POINTS"].mean(), delta=2.0)
        self.assertTrue(any(w.startswith("🎯 Points model") for w in res["warnings"]))
        old_logs = self.evaluate(app, logs.drop(columns=["FGM", "FTM"]), "Points", 17.5)   # old cached logs: falls back to per-minute
        self.assertIsNone(old_logs["points_model"])
        app.POINTS_SHOT_MODEL = False
        try:
            old = self.evaluate(app, logs, "Points", 17.5)
            self.assertIsNone(old["points_model"])
            self.assertIsNotNone(old["shadow"])                                     # switched off: back to a shadow test
        finally:
            app.POINTS_SHOT_MODEL = True

    def test_threes_shadow_and_other_stats_none(self):
        app = load_app()
        logs = self.logs(app)
        res = self.evaluate(app, logs, "3-Pointers Made", 2.5)
        self.assertIsNone(res["shadow"])                                                   # threes are now the live shot-based model
        self.assertAlmostEqual(res["threes_model"]["attempts"], logs["3PA"].mean(), delta=1.0)
        self.assertAlmostEqual(res["mu"], res["threes_model"]["attempts"] * res["threes_model"]["pct"] / 100, delta=0.3)
        self.assertTrue(any(w.startswith("🎯 Threes model") for w in res["warnings"]))
        app.THREES_SHOT_MODEL = False
        try:
            old = self.evaluate(app, logs, "3-Pointers Made", 2.5)
            self.assertIsNone(old["threes_model"])
        finally:
            app.THREES_SHOT_MODEL = True
        self.assertIsNone(self.evaluate(app, logs, "Rebounds", 4.5)["shadow"])


class TestRookieFlag(TestInApp):
    def test_rookie_warning_and_snapshot(self):
        app = load_app()
        logs = self.logs(app)
        cur = logs[logs["SEASON"] == "current"].copy()
        cur.loc[cur.index[-5:], "POINTS"] += 10                                            # last 5 games well above his average
        res = self.evaluate(app, cur, "Points", 17.5)
        self.assertNotIn("error", res)
        self.assertTrue(res["rookie"])
        self.assertGreater(res["recent5"], res["season_avg"])
        w = [x for x in res["warnings"] if x.startswith("🆕")]
        self.assertEqual(len(w), 1)
        self.assertIn("trending up", w[0])
        import snapshots
        row = snapshots.make_row(res, {}, "Points", 17.5, -110, -110, "test", "now", "2026-11-07")
        self.assertEqual(row["ROOKIE"], "Y")
        vet = self.evaluate(app, logs, "Points", 17.5)
        self.assertFalse(vet["rookie"])
        self.assertFalse(any(x.startswith("🆕") for x in vet["warnings"]))
        import prop_review as rv
        d = pd.DataFrame([{"GAME_DATE": "2026-11-17", "STATUS": "Graded", "STAT": "Points", "SHOWN_SIDE": "Under", "LINE": 20.5,
                           "OVER_ODDS": -110, "UNDER_ODDS": -110, "ACTUAL": 15, "SHOWN_RESULT": "Hit", "ROOKIE": r, "TIER_SHOWN": "", "FAV": ""}
                          for r in ("Y", "")])
        self.assertEqual(rv.day_counts(d, "2026-11-17", "GAME_DATE", "Rookies (no last season)")["hits"], 1)


if __name__ == "__main__":
    unittest.main()
