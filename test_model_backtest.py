"""Tests for model_backtest: Pinnacle flag rebuild, evaluation loop, verdicts, grading tables, page, and the real model with as_of."""
import unittest
from typing import Any, Dict, Mapping
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import model_backtest as mb


def props() -> pd.DataFrame:
    return pd.DataFrame({
        "PROP_ID": ["a", "b", "c", "d", "e"], "DAY": ["2026-10-21"] * 5, "GAME": ["X @ Y"] * 5,
        "PLAYER": ["P1", "P2", "P3", "P4", "P5"], "STAT": ["Points", "Rebounds", "Points", "3-Pointers Made", "Points"],
        "LINE": [20.5, 7.5, 15.5, 1.5, 10.5], "OVER": [-110, -120, -110, -140, -110], "UNDER": [-110, 100, -110, 110, -110],
        "PIN_STATUS": ["Same line", "Converted line", "Same line", "Same line", "No Pinnacle"],
        "GAP_OVER": [2.0, 1.5, -3.0, 0.5, np.nan], "FAV_SIDE": ["Over", "Over", "Under", "Over", ""],
        "ACTUAL": [25.0, 9.0, 12.0, 1.0, 8.0],
    })


def fake_eval(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Model leans Over by 8 pts on P1, Over by 3 on P2, Over by 20 on P3, Under by 6 on P4; P5 fails."""
    lean = {"P1": ("Over", 58.0), "P2": ("Over", 57.0), "P3": ("Over", 70.0), "P4": ("Under", 50.0)}
    if row["PLAYER"] == "P5":
        return {"error": "no logs"}
    side, p = lean[row["PLAYER"]]
    other = "Under" if side == "Over" else "Over"
    mkt = 50.0 if row["PLAYER"] != "P4" else 44.0
    return {"sides": {side: {"odds": row[side.upper()], "p_model": p, "p_market": mkt, "edge_pp": p - mkt, "ev_pct": 5.0},
                      other: {"odds": row[other.upper()], "p_model": 100 - p, "p_market": 100 - mkt, "edge_pp": mkt - p, "ev_pct": -9.0}}}



def setUpModule() -> None:          # these tests check the older Pinnacle rule (verdict.MODE = "pinnacle")
    import verdict as _v
    _v._SAVED_MODE, _v.MODE = _v.MODE, "pinnacle"


def tearDownModule() -> None:
    import verdict as _v
    _v.MODE = getattr(_v, "_SAVED_MODE", "cost")

class TestFlags(unittest.TestCase):
    def test_pin_flag(self) -> None:
        p = props()
        flag, gap = mb.pin_flag(pd.Series(["Over", "Over", "Over", "Under", "Over"]), p["GAP_OVER"], p["PIN_STATUS"])
        self.assertEqual(list(flag), ["Agrees", "Flat", "Disagrees", "Flat", "No Pinnacle"])     # converted needs 2 pts
        self.assertEqual(gap.iloc[3], -0.5)
        self.assertTrue(np.isnan(gap.iloc[4]))


class TestPipeline(unittest.TestCase):
    def results(self) -> pd.DataFrame:
        return mb.evaluate_rows(props(), fake_eval)

    def test_evaluate_rows_and_errors(self) -> None:
        r = self.results()
        self.assertEqual(len(r), 5)
        self.assertEqual(r.loc[r["PROP_ID"] == "e", "ERROR"].iloc[0], "no logs")
        self.assertEqual(r.loc[r["PROP_ID"] == "a", "SIDE"].iloc[0], "Over")

    def test_save_called_in_chunks(self) -> None:
        calls = []
        with patch.object(mb, "CHUNK_SAVE", 2):
            mb.evaluate_rows(props(), fake_eval, save=lambda d: calls.append(len(d)))
        self.assertEqual(calls, [2, 4])

    def test_verdicts_rebuilt(self) -> None:
        d = mb.with_verdicts(self.results(), props()).set_index("PROP_ID")
        self.assertEqual(d.loc["a", "VERDICT"], "⏸️ PASS")                 # Pinnacle agrees by 2, but an 8-pt raw edge isn't a calibrated edge
        self.assertEqual(d.loc["b", "VERDICT"], "🚫 FADE")                  # converted 1.5 = Flat
        self.assertEqual(d.loc["c", "VERDICT"], "🚫 FADE")                  # Pinnacle disagrees with the Over
        self.assertNotIn("e", d.index)                                     # model error dropped

    def test_report_tables(self) -> None:
        tabs = mb.report(mb.with_verdicts(self.results(), props()))
        v = tabs["verdict"].set_index("VERDICT")
        self.assertEqual(int(v.loc["⏸️ PASS", "W"]), 1)
        self.assertNotIn("⭐ STRONG BET", v.index)
        self.assertEqual(int(tabs["edge"]["PICKS"].sum()), 3)                # P4 Under is plus money: outside -160..-100
        self.assertIn("AVG_MODEL_%", tabs["calibration"].columns)
        self.assertEqual(set(tabs["edge_pin"]["FLAG"]), {"Agrees", "Flat", "Disagrees"})

    def test_round_trip(self) -> None:
        r = self.results()
        back = mb.from_text(mb.to_text(r))
        self.assertEqual(list(back["PROP_ID"]), list(r["PROP_ID"]))
        self.assertTrue(mb.from_text("").empty)


class TestRender(unittest.TestCase):
    def st(self) -> MagicMock:
        st = MagicMock()
        st.session_state = {}
        st.columns.side_effect = lambda n: [st] * n
        st.checkbox.return_value = False
        st.number_input.side_effect = lambda label, lo, hi, val, step, **k: val
        return st

    def test_no_props(self) -> None:
        st = self.st()
        mb.render(st, pd.DataFrame(), fake_eval, lambda n: None, lambda n, t, f: None)
        st.info.assert_called()

    def test_run_and_save(self) -> None:
        st, saved = self.st(), {}
        st.button.side_effect = lambda label, **k: label.startswith("▶️")
        mb.render(st, props(), fake_eval, lambda n: saved.get(n), lambda n, t, f: saved.__setitem__(n, t))
        self.assertEqual(len(mb.from_text(saved["model_backtest_nba.csv"])), 4)     # P5 has no Pinnacle price: not run
        self.assertTrue(st.dataframe.called)


class TestRealModel(unittest.TestCase):
    """The app's real evaluate_nba_prop through the backtest adapter, with synthetic logs."""

    @classmethod
    def setUpClass(cls) -> None:
        import test_integration as ti
        cls.ti = ti
        cls.app = ti.load_app()
        cls.app.st.session_state.update({"adj_inj": True, "adj_opp": True, "adj_vegas": True, "adj_absorb": 1.0, "adj_out": "",
                                         "adj_q": "", "adj_in": "", "n0_rate": 10, "n0_min": 10})

    def test_as_of_cuts_future_games(self) -> None:
        logs = self.ti.synthetic_logs(self.app)
        logs.loc[logs["DATE"] >= "2026-11-01", "POINTS"] = 60.0           # games after Nov 1 are huge: must not leak backwards
        row = {"PLAYER": "Test Player", "STAT": "Points", "LINE": 25.5, "OVER": -110, "UNDER": -110, "DAY": "2026-10-31"}
        with patch.object(self.app, "fetch_player_logs", return_value=(logs, None)):
            early = self.app._model_backtest_eval(row)
            late = self.app._model_backtest_eval({**row, "DAY": "2026-11-20"})
        self.assertNotIn("error", early)
        self.assertLess(early["mean"], 40.0)
        self.assertGreater(late["mean"], early["mean"] + 5.0)

    def test_no_games_before(self) -> None:
        with patch.object(self.app, "fetch_player_logs", return_value=(self.ti.synthetic_logs(self.app), None)):
            r = self.app._model_backtest_eval({"PLAYER": "Test Player", "STAT": "Points", "LINE": 20.5, "OVER": -110,
                                              "UNDER": -110, "DAY": "2025-01-01"})
        self.assertIn("error", r)


class TestCompare(unittest.TestCase):
    def test_w_fit_finds_an_informative_model(self) -> None:
        rng = np.random.default_rng(0)
        n = 600
        true = rng.uniform(0.3, 0.7, n)
        y = (rng.uniform(size=n) < true).astype(float)
        pr = pd.DataFrame({"PROP_ID": [f"p{i}" for i in range(n)], "DAY": "2026-10-21", "GAME": "X", "PLAYER": "P", "STAT": "Points",
                           "LINE": 10.5, "OVER": -110, "UNDER": -110, "PIN_STATUS": "Same line", "GAP_OVER": 0.0, "FAV_SIDE": "Over",
                           "ACTUAL": np.where(y == 1, 12.0, 9.0)})
        market = 0.5 + 0.5 * (true - 0.5)                                     # the market knows half of the truth
        def res(p_over: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame({"PROP_ID": pr["PROP_ID"], "SIDE": "Over", "ODDS": -110, "P_MODEL": 100 * p_over, "P_MARKET": 100 * market,
                                 "EDGE": 100 * p_over - 50, "EV_PCT": 0.0, "ERROR": ""})
        n = 3000
        true = rng.uniform(0.2, 0.8, n)
        y = (rng.uniform(size=n) < true).astype(float)
        market = 0.5 + 0.5 * (true - 0.5)
        pr = pr.iloc[:0].reindex(range(n)).assign(PROP_ID=[f"p{i}" for i in range(n)], DAY="2026-10-21", GAME="X", PLAYER="P",
                                                  STAT="Points", LINE=10.5, OVER=-110, UNDER=-110, PIN_STATUS="Same line",
                                                  GAP_OVER=0.0, FAV_SIDE="Over", ACTUAL=np.where(y == 1, 12.0, 9.0))
        t = mb.compare({"Informed": res(true), "Noise": res(rng.uniform(0.2, 0.8, n))}, pr).set_index("VARIANT")
        self.assertGreater(t.loc["Informed", "W_FIT"], 0.5)                  # knows the truth: earns weight
        self.assertLessEqual(t.loc["Noise", "W_FIT"], 0.1)                   # pure noise: ~0
        self.assertLess(t.loc["Informed", "LOGLOSS_BEST"], t.loc["Informed", "LOGLOSS_MARKET"])
        self.assertEqual(int(t.loc["Informed", "PROPS"]), n)

    def test_compare_uses_common_props_only(self) -> None:
        r1 = mb.evaluate_rows(props(), fake_eval)
        r2 = r1[r1["PROP_ID"].isin(["a", "b"])]
        t = mb.compare({"A": r1, "B": r2}, props())
        self.assertEqual(list(t["PROPS"]), [2, 2])

    def test_file_names(self) -> None:
        self.assertEqual(mb.file_for("Core model", True), "model_backtest_nba.csv")
        self.assertEqual(mb.file_for("Core + opponent & back-to-back", False), "model_backtest_nba_core___opponent___back_to_back.csv")


class TestVariantsPage(unittest.TestCase):
    def test_two_variants_saved_separately_and_compared(self) -> None:
        st, saved = MagicMock(), {}
        st.session_state = {}
        st.columns.side_effect = lambda n: [st] * n
        st.checkbox.return_value = False
        st.number_input.side_effect = lambda label, lo, hi, val, step, **k: val
        st.radio.side_effect = lambda label, opts, **k: opts[1]
        st.button.side_effect = lambda label, **k: label.startswith("▶️")
        evs = {"Core model": fake_eval, "With opp": fake_eval}
        mb.render(st, props(), evs, lambda n: saved.get(n), lambda n, t, f: saved.__setitem__(n, t))
        self.assertIn("model_backtest_nba_with_opp.csv", saved)
        self.assertNotIn("model_backtest_nba.csv", saved)                       # only the chosen version ran
        saved["model_backtest_nba.csv"] = saved["model_backtest_nba_with_opp.csv"]
        st2 = MagicMock()
        st2.session_state = {}
        st2.columns.side_effect = lambda n: [st2] * n
        st2.checkbox.return_value = False
        st2.button.return_value = False
        st2.number_input.side_effect = lambda label, lo, hi, val, step, **k: val
        st2.radio.side_effect = lambda label, opts, **k: opts[0]
        mb.render(st2, props(), evs, lambda n: saved.get(n), lambda n, t, f: saved.__setitem__(n, t))
        shown = [c.args[0] for c in st2.dataframe.call_args_list]
        self.assertTrue(any(isinstance(x, pd.DataFrame) and "W_FIT" in x.columns for x in shown))


class TestPointInTime(unittest.TestCase):
    """The opponent tables used by the backtest only see games BEFORE the game day."""

    @classmethod
    def setUpClass(cls) -> None:
        import test_integration as ti
        cls.app = ti.load_app()
        cls.app.st.session_state.update({"adj_inj": True, "adj_opp": True, "adj_vegas": True, "adj_absorb": 1.0, "adj_out": "",
                                         "adj_q": "", "adj_in": "", "n0_rate": 10, "n0_min": 10})

    def league(self) -> pd.DataFrame:
        rows = []
        for i, d in enumerate(pd.date_range("2026-10-21", periods=20, freq="D").strftime("%Y-%m-%d")):
            for k, pid in enumerate(("p1", "p2", "p3", "p4")):
                opp = "BOS" if (i + k) % 2 == 0 else "NYK"                           # everyone faces both teams
                pts = 40.0 if (d >= "2026-11-01" and opp == "BOS") else 20.0        # BOS collapses after Nov 1 (the future)
                row = {c: 5.0 for c in self.app.STAT_COL.values()}
                row.update({"PID": pid, "DATE": d, "POINTS": pts, "MINUTES": 30.0, "OPPONENT": f"vs. {opp}", "OPP": opp})
                rows.append(row)
        return pd.DataFrame(rows)

    def test_opp_allowed_asof_ignores_future_games(self) -> None:
        with patch.object(self.app, "load_league_games", return_value=self.league()):
            early = self.app.load_opp_allowed_asof("2026-10-31")
            late = self.app.load_opp_allowed_asof("2026-11-10")
        self.assertAlmostEqual(float(early.loc["BOS", "POINTS"]), float(early.loc["NYK", "POINTS"]), places=6)   # no hint of the future
        self.assertGreater(float(late.loc["BOS", "POINTS"]), float(late.loc["NYK", "POINTS"]))

    def test_team_scoring_asof(self) -> None:
        res = pd.DataFrame({"DATE": ["2026-10-22", "2026-10-25", "2026-11-03"], "PF": [100.0, 110.0, 150.0], "PA": [90.0, 95.0, 80.0]})
        with patch.object(self.app, "load_team_meta", return_value=[("1", "Boston Celtics"), ("2", "New York Knicks")]), \
             patch.object(self.app, "_team_results", return_value=res):
            t = self.app.load_team_scoring_asof("2026-11-01")
        self.assertEqual(int(t.loc["Boston Celtics", "GAMES"]), 2)
        self.assertEqual(float(t.loc["Boston Celtics", "PF"]), 210.0)

    def test_opponent_on_and_variant_eval(self) -> None:
        import test_integration as ti
        logs = ti.synthetic_logs(self.app)
        day = logs.loc[logs["SEASON"] == "current", "DATE"].iloc[5]
        meta = [("1", "Boston Celtics", "BOS"), ("2", "New York Knicks", "NY")]
        with patch.object(self.app, "fetch_player_logs", return_value=(logs, None)), \
             patch.object(self.app, "load_team_abbr_meta", return_value=meta):
            self.assertEqual(self.app.opponent_on("Test Player", day), "Boston Celtics")
            self.assertIsNone(self.app.opponent_on("Test Player", "2026-12-25"))
        seen = {}
        def allowed_asof(as_of: str) -> pd.DataFrame:
            seen["as_of"] = as_of
            return ti.ALLOWED(1.15)
        patches = [patch.object(self.app, "fetch_player_logs", return_value=(logs, None)),
                   patch.object(self.app, "load_team_abbr_meta", return_value=meta),
                   patch.object(self.app, "load_team_scoring_asof", side_effect=lambda a: (_ for _ in ()).throw(ValueError("none"))),
                   patch.object(self.app, "load_opp_allowed_asof", side_effect=allowed_asof),
                   patch.object(self.app, "load_opp_allowed", side_effect=AssertionError("today's table used in a backtest")),
                   patch.object(self.app, "load_team_game_dates", return_value=[]),
                   patch.object(self.app, "position_rank_status", side_effect=AssertionError("today's ranks used"))]
        for p in patches:
            p.start()
        try:
            r = self.app._model_backtest_eval_opp({"PLAYER": "Test Player", "STAT": "Points", "LINE": 25.5, "OVER": -110,
                                                   "UNDER": -110, "DAY": day})
        finally:
            for p in patches:
                p.stop()
        self.assertNotIn("error", r)
        self.assertEqual(seen["as_of"], day)
        self.assertEqual(r["opp_detail"]["abbr"], "BOS")


class TestVegasVariant(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import test_integration as ti
        cls.ti = ti
        cls.app = ti.load_app()
        cls.app.st.session_state.update({"adj_inj": True, "adj_opp": True, "adj_vegas": True, "adj_absorb": 1.0, "adj_out": "",
                                         "adj_q": "", "adj_in": "", "n0_rate": 10, "n0_min": 10})

    def run_variant(self, espn: Any, hist: Any = None) -> Dict[str, Any]:
        ti, app = self.ti, self.app
        logs = ti.synthetic_logs(app)
        day = logs.loc[logs["SEASON"] == "current", "DATE"].iloc[5]
        meta = [("1", "Boston Celtics", "BOS"), ("2", "Dallas Mavericks", "DAL")]
        scoring = pd.DataFrame({"PF": [550.0, 560.0], "PA": [540.0, 545.0], "GAMES": [5, 5]}, index=["Boston Celtics", "Dallas Mavericks"])
        patches = [patch.object(app, "fetch_player_logs", return_value=(logs, None)),
                   patch.object(app, "load_team_abbr_meta", return_value=meta),
                   patch.object(app, "load_team_scoring_asof", return_value=scoring),
                   patch.object(app, "load_team_scoring", side_effect=AssertionError("today's scoring used in a backtest")),
                   patch.object(app, "load_opp_allowed_asof", return_value=ti.ALLOWED(1.0)),
                   patch.object(app, "load_team_game_dates", return_value=[]),
                   patch.object(app, "fetch_game_lines", return_value=espn),
                   patch.object(app, "historical_game_lines", side_effect=hist or (lambda d, k: {}))]
        for p in patches:
            p.start()
        try:
            return app._model_backtest_eval_vegas({"PLAYER": "Test Player", "STAT": "Points", "LINE": 25.5, "OVER": -110,
                                                    "UNDER": -110, "DAY": day, "GAME": "Dallas Mavericks @ Boston Celtics"})
        finally:
            for p in patches:
                p.stop()

    def test_espn_lines_used(self) -> None:
        r = self.run_variant({"total": 240.0, "home_spread": -4.0, "home": "celtics", "away": "mavericks"})
        self.assertNotIn("error", r)
        self.assertIsNotNone(r["vegas"])
        self.assertEqual(r["vegas"]["team"], "mavericks")
        rows = mb.evaluate_rows(pd.DataFrame([{"PROP_ID": "x", **{k: 0 for k in ()}}]), lambda _r: r)
        self.assertEqual(int(rows["VEGAS"].iloc[0]), 1)

    def test_historical_fallback_when_espn_has_none(self) -> None:
        calls = []
        def hist(day: str, key: str) -> Dict[str, Any]:
            calls.append(day)
            return {"Dallas Mavericks @ Boston Celtics": {"total": 210.0, "home_spread": -2.0, "home": "celtics", "away": "mavericks"}}
        r = self.run_variant(None, hist)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(r["vegas"]["total"], 210.0)

    def test_no_lines_anywhere_still_evaluates(self) -> None:
        r = self.run_variant(None)
        self.assertNotIn("error", r)
        self.assertIsNone(r["vegas"])

    def test_historical_parser(self) -> None:
        payload = {"data": [{"home_team": "Boston Celtics", "away_team": "Dallas Mavericks", "bookmakers": [{"markets": [
            {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "point": -6.5}, {"name": "Dallas Mavericks", "point": 6.5}]},
            {"key": "totals", "outcomes": [{"name": "Over", "point": 228.5}, {"name": "Under", "point": 228.5}]}]}]}]}
        resp = MagicMock(status_code=200, headers={"x-requests-last": "20"})
        resp.json.return_value = payload
        fn = getattr(self.app.historical_game_lines, "__wrapped__", self.app.historical_game_lines)
        with patch.object(self.app.requests, "get", return_value=resp) as g:
            out = fn("2026-10-21", "key")
        self.assertEqual(g.call_args.kwargs["params"]["date"], "2026-10-21T16:00:00Z")
        line = out["Dallas Mavericks @ Boston Celtics"]
        self.assertEqual((line["total"], line["home_spread"]), (228.5, -6.5))
        bad = MagicMock(status_code=401, headers={})
        with patch.object(self.app.requests, "get", return_value=bad):
            with self.assertRaises(ValueError):
                fn("2026-10-21", "key")


if __name__ == "__main__":
    unittest.main()
