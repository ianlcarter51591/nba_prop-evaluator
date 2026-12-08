"""DraftKings links on the NBA board, snapshots and parlay slip. Run: python -m unittest -v test_bet_links"""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

import bet_links as bl
import parlay as pl
import shared_ui as ui
from test_integration import load_app

SLIP = "https://sportsbook.draftkings.com/addToBetslip?marketId=1&selectionId=2"
PAYLOAD = {"bookmakers": [{"key": "draftkings", "link": "https://sportsbook.draftkings.com/event/9", "markets": [
    {"key": "player_points", "link": None, "outcomes": [
        {"name": "Over", "description": "A Guard", "price": -115, "point": 22.5, "link": SLIP},
        {"name": "Under", "description": "A Guard", "price": -105, "point": 22.5}]}]}]}


def resp(status=200, payload=None):
    m = MagicMock()
    m.status_code, m.headers, m.text = status, {}, "err"
    m.json.return_value = payload
    return m


class TestBoardLinks(unittest.TestCase):
    def test_board_asks_for_links_and_summary_carries_them(self):
        app = load_app()
        with patch.object(app.requests, "get", return_value=resp(payload=PAYLOAD)) as get:
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY")
        self.assertIsNone(err)
        self.assertEqual(get.call_args[1]["params"]["includeLinks"], "true")
        s = app.summarize_board(board).iloc[0]
        self.assertEqual((s["OverLink"], s["UnderLink"]), (SLIP, "https://sportsbook.draftkings.com/event/9"))

    def test_retries_without_links_when_refused(self):
        app = load_app()
        with patch.object(app.requests, "get", side_effect=[resp(status=422), resp(payload=PAYLOAD)]) as get:
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY")
        self.assertIsNone(err)
        self.assertEqual(get.call_count, 2)
        self.assertNotIn("includeLinks", get.call_args[1]["params"])


PIN_PAYLOAD = {"bookmakers": [PAYLOAD["bookmakers"][0], {"key": "pinnacle", "title": "Pinnacle", "markets": [
    {"key": "player_points", "outcomes": [
        {"name": "Over", "description": "A Guard", "price": -125, "point": 22.5},
        {"name": "Under", "description": "A Guard", "price": 105, "point": 22.5}]}]}]}


class TestPinnacleBoard(unittest.TestCase):
    def test_one_request_for_both_books_and_dk_board_stays_dk_only(self):
        import pin_check
        app = load_app()
        with patch.object(app.requests, "get", return_value=resp(payload=PIN_PAYLOAD)) as get:
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY", True)
        self.assertIsNone(err)
        import consensus
        books = get.call_args[1]["params"]["bookmakers"].split(",")
        self.assertEqual(books[:2], ["draftkings", "pinnacle"])
        self.assertEqual(len(books), 10)                                              # 10 books = still 1 credit per market
        self.assertEqual(books, list(consensus.CONSENSUS_BOOKS))
        dk, pin = pin_check.split(board, "Book")
        self.assertEqual((len(dk), len(pin)), (2, 2))
        self.assertEqual(app.summarize_board(dk).iloc[0]["Over"], -115)            # DraftKings price, not Pinnacle's
        ps = app.summarize_board(pin).iloc[0]
        self.assertEqual((ps["Over"], ps["Under"]), (-125, 105))
        self.assertEqual(pin_check.for_player(app.summarize_board(pin), "A Guard", 22.5, -115, -105, "Over")["FLAG"], "Agrees")

    def test_book_key_refused_falls_back_to_dk_and_pinnacle(self):
        app = load_app()
        with patch.object(app.requests, "get", side_effect=[resp(status=422), resp(status=422), resp(payload=PIN_PAYLOAD)]) as get:
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY", True)
        self.assertIsNone(err)
        self.assertEqual(get.call_count, 3)
        self.assertEqual(get.call_args[1]["params"]["bookmakers"], "draftkings,pinnacle")

    def test_default_is_dk_only_and_missing_pinnacle_is_fine(self):
        app = load_app()
        with patch.object(app.requests, "get", return_value=resp(payload=PAYLOAD)) as get:
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY")
        self.assertEqual(get.call_args[1]["params"]["bookmakers"], "draftkings")
        with patch.object(app.requests, "get", return_value=resp(payload=PAYLOAD)):
            board, err = app.fetch_nba_prop_board("e1", "player_points", "KEY", True)      # Pinnacle asked for but not returned
        self.assertIsNone(err)
        self.assertEqual(set(board["Book"]), {"draftkings"})

    def test_snapshot_keeps_the_flag_and_by_pin_groups_results(self):
        import snapshots as sn
        res = {"player_name": "A Guard", "sides": {"Over": {"p_model": 60, "p_market": 52}, "Under": {"p_model": 40, "p_market": 48}}, "six_point": {"best": "Over"}}
        row = sn.make_row(res, {}, "Points", 22.5, -115, -105, "evaluate", "now", "2026-11-14", pin={"FLAG": "Agrees", "PIN_LINE": 22.5, "PIN_P_SIDE": 54.0, "DK_P_SIDE": 51.0, "PIN_EV": 1.2})
        self.assertEqual((row["PIN_FLAG"], row["PIN_P_SIDE"]), ("Agrees", 54.0))
        self.assertEqual(sn.make_row(res, {}, "Points", 22.5, -115, -105, "evaluate", "now", "2026-11-14")["PIN_FLAG"], "")
        d = sn.normalize(pd.DataFrame([{**row, "STATUS": "Graded", "SHOWN_RESULT": "Hit"}, {**row, "SNAP_ID": "b", "PIN_FLAG": "Disagrees", "STATUS": "Graded", "SHOWN_RESULT": "Miss"},
                                       {**row, "SNAP_ID": "c", "PIN_FLAG": "", "STATUS": "Graded", "SHOWN_RESULT": "Hit"}]))
        out = sn.by_pin(d).set_index("PINNACLE")
        self.assertEqual(out.loc["Agrees", "HIT_%"], 100.0)
        self.assertEqual(out.loc["Disagrees", "HIT_%"], 0.0)
        self.assertIn("Not checked", out.index)


class TestSnapshotToSlip(unittest.TestCase):
    def test_links_travel_from_snapshot_to_leg_and_slip(self):
        import snapshots as sn
        res = {"player_name": "A Guard", "sides": {"Over": {"p_model": 60, "p_market": 52}, "Under": {"p_model": 40, "p_market": 48}}}
        row = sn.make_row(res, {"opponent": "BOS", "game": "g"}, "Points", 22.5, -115, -105, "scan", "now", "2026-11-13", links=(SLIP, ""))
        pool = pl.legs_from_snapshots(sn.normalize(pd.DataFrame([row])))
        over, under = (pool[pool["LABEL"].str.contains(s)].iloc[0] for s in ("Over", "Under"))
        self.assertEqual((over["LINK"], under["LINK"]), (SLIP, ""))
        st = MagicMock()
        st.session_state = {}
        ui.add_leg(st, over["LABEL"], 0.6, -115, 0.52, "g", over["LINK"])
        ui.add_leg(st, under["LABEL"], 0.4, -105, 0.48, "g", under["LINK"])
        calls = []
        st.markdown.side_effect = lambda s, *a, **k: calls.append(s)
        ui.render_slip(st, st.session_state["parlay_legs"])
        text = "\n".join(calls)
        self.assertIn(SLIP, text)
        self.assertIn(bl.DK_HOME, text)

    def test_remember_and_lookup_links_in_the_app(self):
        app = load_app()
        app.remember_links(pd.DataFrame([{"Player": "A Guard", "Line": 22.5, "Over": -115, "Under": -105, "OverLink": SLIP, "UnderLink": ""}]), "Points")
        self.assertEqual(app.links_for("a guard", "POINTS", 22.5), (SLIP, ""))
        self.assertEqual(app.links_for("Nobody", "POINTS", 22.5), ("", ""))


class TestPlaceBet(unittest.TestCase):
    def run_ui(self, links, best="Over"):
        st = MagicMock()
        st.columns.return_value = [MagicMock(), MagicMock()]
        ui.render_place_bet(st, "A Player", "Points", 22.5, {"Over": -115.0, "Under": -105.0}, links, best)
        return st

    def test_one_button_per_linked_side_with_best_side_primary(self):
        st = self.run_ui((SLIP, "https://sportsbook.draftkings.com/event/9"))
        calls = {c.args[0]: c.kwargs for c in st.link_button.call_args_list}
        self.assertEqual(len(calls), 2)
        over = next(k for k in calls if k.startswith("Place Bet: Over 22.5 Points (-115)"))
        under = next(k for k in calls if k.startswith("Place Bet: Under"))
        self.assertEqual((calls[over]["type"], calls[under]["type"]), ("primary", "secondary"))
        self.assertEqual(st.link_button.call_args_list[0].args[1], SLIP)

    def test_side_without_link_gets_a_note_not_a_button(self):
        st = self.run_ui((SLIP, ""), best="Under")
        self.assertEqual(st.link_button.call_count, 1)

    def test_no_links_tells_you_how_to_get_one(self):
        st = self.run_ui(("", ""))
        self.assertEqual(st.link_button.call_count, 0)
        self.assertTrue(any("No DraftKings link" in str(c) for c in st.caption.call_args_list))


if __name__ == "__main__":
    unittest.main()
