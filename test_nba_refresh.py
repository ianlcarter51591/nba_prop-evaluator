"""The NBA Evaluate tab's refresh button: fresh price, queued re-evaluation, live and error messages."""
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from test_integration import load_app

EVENTS = pd.DataFrame({"id": ["g1"], "home": ["Sacramento Kings"], "away": ["Memphis Grizzlies"], "label": ["x"],
                       "game_date": ["2026-11-29"], "commence": ["2026-11-30T03:00:00Z"]})
BOARD = pd.DataFrame({"Player": ["Darius Acuff Jr."] * 4, "Line": [25.5, 25.5, 26.5, 26.5], "Price": [-115, -105, -110, -110],
                      "Outcome": ["Over", "Under", "Over", "Under"], "Book": ["draftkings", "draftkings", "pinnacle", "pinnacle"], "Link": ""})


class TestRefresh(unittest.TestCase):
    def setUp(self):
        self.app = load_app()
        ss = self.app.st.session_state
        ss.clear()
        ss["last_ctx"] = {"player": "Darius Acuff Jr.", "stat": "Points", "line": 24.5, "over": -110, "under": -110,
                          "opponent": "Memphis Grizzlies", "game_date": date(2026, 11, 29)}
        ss["last_res"] = {"player_name": "Darius Acuff Jr."}

    def run_refresh(self, now, board=BOARD, err=None):
        a = self.app
        with patch.object(a, "_secret", return_value="key"), patch.object(a, "list_nba_events", return_value=(EVENTS, None)), \
             patch.object(a, "fetch_nba_prop_board", return_value=(board, err)) as fb, \
             patch.object(a, "player_team_name", return_value="Sacramento Kings"), \
             patch.object(a.live_refresh.pd.Timestamp, "now", return_value=now), \
             patch.object(a, "_queue_open", return_value="ok") as q:
            a.odds_credits.BOARDS.clear() if hasattr(a.odds_credits.BOARDS, "clear") else None
            a.refresh_prop()
        return fb, q

    def test_pregame(self):
        fb, q = self.run_refresh(pd.Timestamp("2026-11-29T20:00:00Z"))
        self.assertEqual(fb.call_args[0][:2], ("g1", "player_points"))
        self.assertEqual(q.call_args[0][:5], ("Darius Acuff Jr.", "Points", 25.5, -115, -105))
        lvl, msg = self.app.st.session_state["refresh_msg"]
        self.assertEqual(lvl, "success")
        self.assertIn("Line 24.5 → 25.5 · Over -110 → -115 · Under -110 → -105", msg)
        self.assertFalse(self.app.st.session_state["pin_summary"].empty)

    def test_live_and_errors(self):
        _, q0 = self.run_refresh(pd.Timestamp("2026-11-30T04:00:00Z"))
        self.assertFalse(q0.called)
        self.assertIn("LIVE price", self.app.st.session_state["refresh_msg"][1])
        self.assertIn("Not re-evaluated", self.app.st.session_state["refresh_msg"][1])
        _, q = self.run_refresh(pd.Timestamp("2026-11-29T20:00:00Z"), pd.DataFrame(), "Odds API Error (401): bad key")
        self.assertFalse(q.called)
        self.assertEqual(self.app.st.session_state["refresh_msg"][0], "error")


if __name__ == "__main__":
    unittest.main()


class TestLiveSnapshotGuard(unittest.TestCase):
    def test_live_board_game_not_snapshotted(self):
        app = load_app()
        ss = app.st.session_state
        ss.clear()
        ss.update(board_teams=["Memphis Grizzlies", "Sacramento Kings"], n0_rate=6, n0_min=2,
                  board_commence=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)).isoformat())
        ctx = {"opponent": "Memphis Grizzlies", "in_game": True, "game_date": date(2026, 11, 29), "spread": None}
        with patch.object(app, "evaluate_nba_prop", return_value={"player_name": "X"}), \
             patch.object(app, "_adj_cfg", return_value={}), patch.object(app, "record_snapshot") as rec:
            res = app.evaluate_in_context("X", "Points", 20.5, -110, -110, ctx)
        self.assertTrue(res["context"]["started"])
        self.assertTrue(rec.call_args[0][1]["started"])                           # record_snapshot is told, and returns early
        ss["board_commence"] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=2)).isoformat()
        with patch.object(app, "evaluate_nba_prop", return_value={"player_name": "X"}), patch.object(app, "_adj_cfg", return_value={}), \
             patch.object(app, "record_snapshot"):
            self.assertFalse(app.evaluate_in_context("X", "Points", 20.5, -110, -110, ctx)["context"]["started"])
        before = dict(ss)
        app.record_snapshot({"player_name": "X"}, {"started": True}, "Points", 20.5, -110, -110, "evaluate")
        self.assertNotIn("snapshots", set(ss) - set(before))
        self.assertTrue(ss.get("snap_live_skipped"))
