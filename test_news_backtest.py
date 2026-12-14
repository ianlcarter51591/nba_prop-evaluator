"""Tests for news_backtest: regulars, new vs known absences, prop flags, grading and the page (synthetic data, no network)."""
import unittest
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import news_backtest as nb

ROSTERS = {"1": [("a", "Star Guard"), ("b", "Role Wing"), ("c", "Big Man"), ("d", "Bench One"), ("e", "Bench Two"), ("f", "Bench Three"),
                 ("l", "Bench Four"), ("m", "Bench Five")],
           "2": [("g", "Other Star"), ("h", "Other Two"), ("i", "Other Three"), ("j", "Other Four"), ("k", "Other Five")]}
TEAMS = {"1": "Boston Celtics", "2": "New York Knicks"}


def league() -> pd.DataFrame:
    """Team 1 plays every 2 days from Oct 21. Star Guard (34 mpg) misses Nov 2 (NEW) and Nov 4 (KNOWN). Big Man (12 mpg) misses Nov 2:
    not a regular. Team 2 never misses anyone."""
    rows: List[Dict[str, Any]] = []
    for day in pd.date_range("2026-10-21", "2026-11-04", freq="2D").strftime("%Y-%m-%d"):
        for pid, mins in (("a", 34), ("b", 28), ("c", 12), ("d", 20), ("e", 18), ("f", 15), ("l", 14), ("m", 11)):
            if (pid == "a" and day in ("2026-11-02", "2026-11-04")) or (pid == "c" and day == "2026-11-02"):
                continue
            rows.append({"PID": pid, "DATE": day, "MINUTES": float(mins)})
        for pid in "ghijk":
            rows.append({"PID": pid, "DATE": day, "MINUTES": 30.0})
    return pd.DataFrame(rows)


def props() -> pd.DataFrame:
    rows = []
    for day, actual in (("2026-11-02", 25.0), ("2026-11-04", 16.0), ("2026-10-31", 12.0)):
        rows.append({"PROP_ID": f"{day}|b", "DAY": day, "PLAYER": "Role Wing", "STAT": "Points", "LINE": 14.5, "OVER": -115,
                     "UNDER": -105, "ACTUAL": actual})
    rows.append({"PROP_ID": "x", "DAY": "2026-11-02", "PLAYER": "Other Star", "STAT": "Points", "LINE": 20.5, "OVER": -110,
                 "UNDER": -110, "ACTUAL": 22.0})
    rows.append({"PROP_ID": "y", "DAY": "2026-11-02", "PLAYER": "Nobody Known", "STAT": "Points", "LINE": 5.5, "OVER": -110,
                 "UNDER": -110, "ACTUAL": 7.0})
    return pd.DataFrame(rows)


class TestAbsences(unittest.TestCase):
    def setUp(self) -> None:
        self.roster = nb.roster_frame(ROSTERS, TEAMS)

    def test_new_then_known(self) -> None:
        a = nb.absences(league(), self.roster, ["2026-10-31", "2026-11-02", "2026-11-04"]).set_index(["TEAM", "DATE"])
        self.assertEqual(a.loc[("Boston Celtics", "2026-11-02"), "NEW"], "Star Guard")
        self.assertAlmostEqual(a.loc[("Boston Celtics", "2026-11-02"), "NEW_MIN"], 34.0)
        self.assertEqual(a.loc[("Boston Celtics", "2026-11-04"), "NEW"], "")
        self.assertEqual(a.loc[("Boston Celtics", "2026-11-04"), "KNOWN"], "Star Guard")
        self.assertEqual(a.loc[("Boston Celtics", "2026-10-31"), "NEW"], "")
        self.assertNotIn("Big Man", a.loc[("Boston Celtics", "2026-11-02"), "NEW"])          # 12 mpg isn't a regular
        self.assertEqual(a.loc[("New York Knicks", "2026-11-02"), "NEW"], "")

    def test_no_look_ahead_in_regular_status(self) -> None:
        lg = league()
        lg.loc[(lg["PID"] == "d") & (lg["DATE"] >= "2026-11-03"), "MINUTES"] = 40.0       # future minutes must not matter
        lg = lg[~((lg["PID"] == "d") & (lg["DATE"] == "2026-11-02"))]
        a = nb.absences(lg, self.roster, ["2026-11-02"]).set_index("TEAM")
        self.assertNotIn("Bench One", a.loc["Boston Celtics", "NEW"])                      # 20 mpg BEFORE Nov 2: not a regular

    def test_flags_and_groups(self) -> None:
        a = nb.absences(league(), self.roster, ["2026-10-31", "2026-11-02", "2026-11-04"])
        f = nb.flag_props(props(), self.roster, a).set_index("PROP_ID")
        self.assertEqual(f.loc["2026-11-02|b", "GROUP"], "New absence 30+ min")
        self.assertEqual(f.loc["2026-11-04|b", "GROUP"], "Known absences only")
        self.assertEqual(f.loc["2026-10-31|b", "GROUP"], "Full roster")
        self.assertEqual(f.loc["x", "GROUP"], "Full roster")
        self.assertNotIn("y", f.index)                                                      # no team match: left out


class TestGrading(unittest.TestCase):
    def test_both_sides_and_summary(self) -> None:
        roster = nb.roster_frame(ROSTERS, TEAMS)
        tabs = nb.run(props(), league(), roster)
        gs = tabs["group_side"].set_index(["GROUP", "SIDE"])
        self.assertEqual(int(gs.loc[("New absence 30+ min", "Over"), "W"]), 1)
        self.assertEqual(int(gs.loc[("New absence 30+ min", "Under"), "W"]), 0)
        self.assertAlmostEqual(float(gs.loc[("New absence 30+ min", "Over"), "UNITS"]), round(100 / 115, 2), places=2)
        self.assertEqual(int(tabs["matched"]["WITH_TEAM"].iloc[0]), 4)
        self.assertEqual(set(tabs["stat"]["SIDE"]), {"Over", "Under"})

    def test_bad_prices_and_pushes_dropped(self) -> None:
        p = pd.DataFrame([{"PROP_ID": "z", "DAY": "d", "PLAYER": "P", "STAT": "Points", "LINE": 10.0, "OVER": 150, "UNDER": -200,
                           "ACTUAL": 12.0, "GROUP": "Full roster", "TEAM": "T"},
                          {"PROP_ID": "w", "DAY": "d", "PLAYER": "Q", "STAT": "Points", "LINE": 10.0, "OVER": -110, "UNDER": -110,
                           "ACTUAL": 10.0, "GROUP": "Full roster", "TEAM": "T"}])
        self.assertTrue(nb.both_sides(p).empty)


class TestRender(unittest.TestCase):
    def test_page(self) -> None:
        st = MagicMock()
        st.session_state = {}
        st.button.return_value = True
        nb.render(st, props(), league, lambda: nb.roster_frame(ROSTERS, TEAMS))
        self.assertIn("nbt_tabs", st.session_state)
        self.assertTrue(st.dataframe.called)

    def test_no_props(self) -> None:
        st = MagicMock()
        st.session_state = {}
        nb.render(st, pd.DataFrame(), league, lambda: pd.DataFrame())
        st.info.assert_called()


if __name__ == "__main__":
    unittest.main()
