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


if __name__ == "__main__":
    unittest.main()
