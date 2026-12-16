"""Tests for minutes_backtest: formula parity with the app, planted role drops and planted blowout losses are found."""
import unittest

import numpy as np
import pandas as pd

import minutes_backtest as mb


def _frame(seed: int = 0, n_players: int = 60, n_games: int = 60, drop_at: int = 30, drop: float = 0.0,
           blowout_loss: float = 0.0) -> pd.DataFrame:
    """Synthetic backtest frame: 2 seasons per player, optional permanent minutes drop and blowout minute loss."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        base = rng.uniform(22, 36)
        for season in (2025, 2026):
            dates = pd.date_range(f"{season - 1}-10-25", periods=n_games, freq="2D").strftime("%Y-%m-%d")
            margin = np.abs(rng.normal(0, 12.5, n_games))
            m = base + rng.normal(0, 3, n_games)
            if season == 2026 and drop and pid % 2 == 0:
                m[drop_at:] -= drop
            m = m - blowout_loss * (margin >= 20) * (base >= 28)
            rows += [{"PID": str(pid), "SEASON": season, "DATE": d, "X_MINUTES": float(x), "MARGIN": float(g)}
                     for d, x, g in zip(dates, m, margin)]
    return pd.DataFrame(rows)


class TestPredictions(unittest.TestCase):
    def test_formula_matches_app(self) -> None:
        f = _frame(n_players=2, n_games=20)
        p = mb.predictions(f, decay=0.8, window=10, n0=2.0)
        r = p[(p["PID"] == "0") & (p["SEASON"] == 2026)].iloc[7]
        hist = f[(f["PID"] == "0") & (f["SEASON"] == 2026)].sort_values("DATE")["X_MINUTES"].to_numpy()
        n = int(r["N"])
        last = hist[:n][-10:]
        w = 0.8 ** np.arange(len(last))[::-1]
        ewma = float((w * last).sum() / w.sum())
        m20 = float(f[(f["PID"] == "0") & (f["SEASON"] == 2025)].sort_values("DATE")["X_MINUTES"].tail(20).mean())
        self.assertAlmostEqual(r["PRED"], (n * ewma + 2.0 * m20) / (n + 2.0), places=9)
        self.assertAlmostEqual(r["LAST3"], float(hist[n - 3:n].mean()), places=9)

    def test_needs_five_games(self) -> None:
        p = mb.predictions(_frame(n_players=3, n_games=12), 0.8, 10, 2.0)
        self.assertTrue((p["N"] >= mb.MIN_GAMES).all())


class TestFastChange(unittest.TestCase):
    def test_finds_planted_drop(self) -> None:
        rep = mb.report(_frame(seed=1, drop=9.0), 0.8, 10, 2.0)
        drop_rows = rep["fast"][rep["fast"]["DIRECTION"].isin(["drop", "both"])]
        self.assertTrue(drop_rows["REAL"].any())
        self.assertGreater(float(drop_rows["GAIN_MIN"].max()), 0)

    def test_no_rule_when_noise(self) -> None:
        rep = mb.report(_frame(seed=2), 0.8, 10, 2.0)
        self.assertFalse(bool((rep["fast"]["REAL"] & (rep["fast"]["GAIN_MIN"] > 0.05)).any()))


class TestBlowout(unittest.TestCase):
    def test_finds_planted_starter_loss(self) -> None:
        rep = mb.report(_frame(seed=3, blowout_loss=6.0), 0.8, 10, 2.0)
        bt = rep["blowout"]
        st20 = bt[(bt["ROLE"] == "Starter 28+") & (bt["MARGIN"] == "20+")]["RESID_MIN"].iloc[0]
        st0 = bt[(bt["ROLE"] == "Starter 28+") & (bt["MARGIN"] == "0-9")]["RESID_MIN"].iloc[0]
        self.assertLess(st20 - st0, -4.0)
        sp = rep["spread"].set_index("ROLE")
        self.assertLess(sp.loc["Starter 28+", "SPREAD_15"], sp.loc["Starter 28+", "SPREAD_0"])

    def test_margin_probs(self) -> None:
        for s in (0.0, 7.0, 15.0):
            p = mb.margin_probs(s)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
            self.assertTrue((p >= 0).all())
        self.assertGreater(mb.margin_probs(15.0)[-1], mb.margin_probs(0.0)[-1])

    def test_missing_margins(self) -> None:
        f = _frame(n_players=10, n_games=30).drop(columns="MARGIN")
        rep = mb.report(f, 0.8, 10, 2.0)
        self.assertTrue(rep["blowout"].empty)
        self.assertTrue(rep["spread"].empty)
        self.assertTrue(mb.verdict_lines(rep))


if __name__ == "__main__":
    unittest.main()


class TestMethods(unittest.TestCase):
    def test_capped_resists_one_short_game(self) -> None:
        f = _frame(n_players=1, n_games=20)
        g = f[f["SEASON"] == 2026].index
        f.loc[g, "X_MINUTES"] = 32.0
        f.loc[g[10], "X_MINUTES"] = 12.0                         # one foul-trouble night
        p = mb.predictions(f, 0.8, 10, 2.0)
        r = p[(p["SEASON"] == 2026) & (p["N"] == 11)].iloc[0]
        self.assertGreater(r["PRED_MED"], 30.0)                   # median ignores the 12
        self.assertLess(r["PRED"], r["PRED_CAP"])                  # current EWMA dips the most
        self.assertGreater(r["PRED"], 0)
        cap_ewma_drop = 32.0 - r["PRED_CAP"]
        self.assertLess(cap_ewma_drop, 32.0 - r["PRED"])

    def test_method_table(self) -> None:
        rep = mb.report(_frame(seed=4, drop=9.0), 0.8, 10, 2.0)
        m = rep["methods"]
        self.assertEqual(list(m["METHOD"]), [x[1] for x in mb.METHODS])
        self.assertAlmostEqual(float(m.iloc[0]["GAIN_VS_CURRENT"]), 0.0, places=12)
        self.assertGreater(int(m.iloc[0]["N_AFTER_DROP"]), 0)
        self.assertTrue(any("Minutes method" in x for x in mb.verdict_lines(rep)))
