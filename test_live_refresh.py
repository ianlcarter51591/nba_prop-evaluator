"""Tests for refreshing one evaluated prop's price (shared helpers)."""
import unittest

import pandas as pd

import live_refresh as lr

NOW = pd.Timestamp("2026-11-29T20:00:00Z")
EVENTS = pd.DataFrame({"id": ["a", "b", "c"], "home_team": ["Kansas City Chiefs", "Sacramento Kings", "Kansas City Chiefs"],
                       "away_team": ["Buffalo Bills", "Memphis Grizzlies", "Denver Broncos"],
                       "commence_time": ["2026-11-29T21:25:00Z", "2026-11-30T03:00:00Z", "2026-12-06T18:00:00Z"]})


class TestHelpers(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(lr.team_token("KC"), "chiefs")
        self.assertEqual(lr.team_token("Portland Trail Blazers"), "blazers")
        self.assertEqual(lr.team_token(None), "")

    def test_find_event(self):
        self.assertEqual(lr.find_event(EVENTS, ["KC"], now=NOW)["id"], "a")                       # soonest Chiefs game
        self.assertEqual(lr.find_event(EVENTS, ["KC", "DEN"], "2026-12-06", now=NOW)["id"], "c")   # the day picks the game
        g = lr.find_event(EVENTS, ["Memphis Grizzlies"], now=NOW)
        self.assertEqual((g["id"], g["started"]), ("b", False))
        self.assertTrue(lr.find_event(EVENTS, ["KC"], now=NOW + pd.Timedelta(hours=2))["started"])   # in progress
        self.assertIsNone(lr.find_event(EVENTS, ["Lakers"], now=NOW))
        self.assertIsNone(lr.find_event(EVENTS, [None, ""], now=NOW))
        nba = EVENTS.rename(columns={"home_team": "home", "away_team": "away", "commence_time": "commence"})
        self.assertEqual(lr.find_event(nba, ["Sacramento Kings"], now=NOW)["id"], "b")

    def test_row_and_movement(self):
        s = pd.DataFrame({"Player": ["Darius Acuff Jr.", "X"], "Line": [24.5, 10.5], "Over": [-115, -110], "Under": [-105, -110]})
        row = lr.find_row(s, "Darius Acuff")
        self.assertEqual(row["Line"], 24.5)
        self.assertIsNone(lr.find_row(s, "Nobody"))
        self.assertEqual(lr.movement({"line": 24.5, "over": -110, "under": -110}, {"Line": 25.5, "Over": -125, "Under": -105}),
                         "Line 24.5 → 25.5 · Over -110 → -125 · Under -110 → -105")
        self.assertEqual(lr.movement({"line": 24.5, "over": -115, "under": -105}, row), "No change since your evaluation")


if __name__ == "__main__":
    unittest.main()
