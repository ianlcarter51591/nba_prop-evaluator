"""Tests for odds_backtest: parsing, gap, credit guard, resume, grading, results and the page (no network)."""
import unittest
from datetime import date
from typing import Any, Dict, List, Mapping, Tuple
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import odds_backtest as ob

SPORT = ob.Sport(name="NBA", sport_key="basketball_nba",
                 markets={"Points": "player_points", "Rebounds": "player_rebounds", "3-Pointers Made": "player_threes"},
                 default_markets=("Points", "Rebounds"), default_start=date(2026, 10, 21), default_end=date(2026, 10, 22),
                 default_cap=4000)


def _o(player: str, side: str, line: float, price: float) -> Dict[str, Any]:
    return {"name": side, "description": player, "point": line, "price": price}


def game_payload() -> Dict[str, Any]:
    return {"timestamp": "2026-10-21T21:00:00Z", "data": {"bookmakers": [
        {"key": "draftkings", "markets": [
            {"key": "player_points", "outcomes": [_o("Big Gap", "Over", 20.5, -110), _o("Big Gap", "Under", 20.5, -110),
                                                  _o("Small", "Over", 10.5, -115), _o("Small", "Under", 10.5, -105),
                                                  _o("Alt Line", "Over", 30.5, +250), _o("Alt Line", "Under", 30.5, -350),
                                                  _o("Alt Line", "Over", 25.5, -110), _o("Alt Line", "Under", 25.5, -110),
                                                  _o("No Pin", "Over", 8.5, -110), _o("No Pin", "Under", 8.5, -110)]},
            {"key": "player_rebounds", "outcomes": [_o("Big Gap", "Over", 6.5, -120), _o("Big Gap", "Under", 6.5, +100)]}]},
        {"key": "pinnacle", "markets": [
            {"key": "player_points", "outcomes": [_o("Big Gap", "Over", 20.5, -150), _o("Big Gap", "Under", 20.5, +130),
                                                  _o("Small", "Over", 10.5, -110), _o("Small", "Under", 10.5, -110),
                                                  _o("Alt Line", "Over", 25.5, +105), _o("Alt Line", "Under", 25.5, -125)]},
            {"key": "player_rebounds", "outcomes": [_o("Big Gap", "Over", 7.5, -110), _o("Big Gap", "Under", 7.5, -110)]}]},
    ]}}


class FakeAPI:
    """Two days, two games on day 1, one on day 2. Charges like The Odds API and records every call."""

    def __init__(self, fail_status: int = 200) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.fail_status = fail_status

    def __call__(self, url: str, params: Mapping[str, Any]) -> Tuple[int, Any, Mapping[str, Any]]:
        self.calls.append((url, dict(params)))
        if self.fail_status != 200:
            return self.fail_status, {"message": "Historical data is only available on paid usage plans"}, {}
        if url.endswith("/events"):
            day = str(params["date"])[:10]
            data = {"2026-10-21": [{"id": "g1", "home_team": "BOS", "away_team": "NYK", "commence_time": "2026-10-21T23:30:00Z"},
                                   {"id": "g2", "home_team": "LAL", "away_team": "GSW", "commence_time": "2026-10-22T02:00:00Z"},
                                   {"id": "x", "home_team": "A", "away_team": "B", "commence_time": "2026-10-23T00:00:00Z"}],
                    "2026-10-22": [{"id": "g3", "home_team": "MIA", "away_team": "CHI", "commence_time": "2026-10-22T23:00:00Z"}]}.get(day, [])
            return 200, {"data": data}, {"x-requests-last": "1", "x-requests-remaining": "19999"}
        n = len(str(params["markets"]).split(","))
        return 200, game_payload(), {"x-requests-last": str(10 * n), "x-requests-remaining": "19900"}


class TestParse(unittest.TestCase):
    def test_outcomes_and_main_line(self) -> None:
        o = ob.outcomes(game_payload(), {v: k for k, v in SPORT.markets.items()})
        alt = o[(o["BOOK"] == "draftkings") & (o["PLAYER"] == "Alt Line")]
        self.assertEqual(alt.loc[alt["MAIN"], "LINE"].tolist(), [25.5])          # the balanced line is the main one

    def test_pair_gap_and_side(self) -> None:
        p = ob.pair(ob.outcomes(game_payload(), {v: k for k, v in SPORT.markets.items()})).set_index(["PLAYER", "STAT"])
        big = p.loc[("Big Gap", "Points")]
        self.assertEqual(big["PIN_STATUS"], "Same line")
        self.assertEqual(big["FAV_SIDE"], "Over")
        self.assertGreater(big["GAP"], 5.0)
        self.assertEqual(big["FAV_ODDS"], -110)
        small = p.loc[("Small", "Points")]
        self.assertLess(small["GAP"], 2.5)
        self.assertEqual(small["FAV_SIDE"], "Under")                          # DK shades the Over (-115): Pinnacle's 50% favors Under
        self.assertEqual(p.loc[("Big Gap", "Rebounds")]["PIN_STATUS"], "Converted line")
        self.assertEqual(p.loc[("No Pin", "Points")]["FAV_SIDE"], "")


class TestRunner(unittest.TestCase):
    def run_once(self, api: FakeAPI, store: ob.Store, batch: int = 1000, cap: int = 4000) -> ob.BatchReport:
        saves: List[int] = []
        return ob.run_batch(SPORT, store, "k", date(2026, 10, 21), date(2026, 10, 22), ["Points", "Rebounds"], batch, cap,
                            lambda s: saves.append(s.spent), get=api)

    def test_full_run_costs_and_filters_days(self) -> None:
        api, store = FakeAPI(), ob.Store.empty()
        rep = self.run_once(api, store)
        self.assertEqual(rep.games, 3)                                         # 'x' starts on 10/22 ET? no: 10/23 00:00Z = 10/22 8 PM ET
        self.assertEqual(store.spent, 2 + 3 * 20)
        self.assertIn("finished", rep.stopped)
        snap_params = [p for u, p in api.calls if u.endswith("/odds")]
        self.assertEqual(snap_params[0]["date"], "2026-10-21T21:30:00Z")        # 2 hours before tip
        self.assertEqual(snap_params[0]["bookmakers"], "draftkings,pinnacle")

    def test_batch_budget_and_resume_without_refetch(self) -> None:
        api, store = FakeAPI(), ob.Store.empty()
        rep = self.run_once(api, store, batch=25)
        self.assertEqual((rep.games, rep.spent), (1, 21))                       # listing (1) + one game (20); next game won't fit
        self.assertIn("Batch budget", rep.stopped)
        saved = ob.Store.from_text(*store.to_text())
        rep2 = self.run_once(api, saved)
        fetched = [p for u, p in api.calls if u.endswith("/odds")]
        self.assertEqual(len(fetched), 3)                                        # nothing fetched twice
        self.assertEqual(saved.spent, 2 + 3 * 20)
        self.assertEqual(rep2.games, 2)

    def test_new_market_fetches_only_that_market(self) -> None:
        api, store = FakeAPI(), ob.Store.empty()
        self.run_once(api, store)
        before = len(store.props)
        saved = ob.Store.from_text(*store.to_text())
        saved.log["MARKETS"] = np.nan                                             # a save from before MARKETS existed
        self.assertEqual(saved.pending_games(["Points", "Rebounds"]).shape[0], 0)  # known from the saved props
        rep = ob.run_batch(SPORT, saved, "k", date(2026, 10, 21), date(2026, 10, 22), ["Points", "3-Pointers Made"], 1000, 4000,
                           lambda s: None, get=api)
        self.assertEqual(rep.games, 3)
        self.assertEqual(rep.spent, 3 * 10)                                       # 3-Pointers only, 10 credits a game
        last = [p for u, p in api.calls if u.endswith("/odds")][-1]
        self.assertEqual(last["markets"], "player_threes")
        self.assertEqual(len(saved.props), before)                                # payload has no threes: nothing duplicated
        self.assertEqual(saved.props["PROP_ID"].duplicated().sum(), 0)
        self.assertEqual(saved.empty_games(), 0)
        rep2 = ob.run_batch(SPORT, saved, "k", date(2026, 10, 21), date(2026, 10, 22), ["Points", "3-Pointers Made"], 1000, 4000,
                            lambda s: None, get=api)
        self.assertEqual((rep2.games, rep2.spent), (0, 0))                       # asked once = done, even with 0 props

    def test_total_cap(self) -> None:
        api, store = FakeAPI(), ob.Store.empty()
        rep = self.run_once(api, store, cap=30)
        self.assertLessEqual(store.spent, 30)
        self.assertIn("Total cap", rep.stopped)

    def test_free_plan_refusal(self) -> None:
        rep = self.run_once(FakeAPI(fail_status=401), ob.Store.empty())
        self.assertTrue(rep.errors)
        self.assertIn("PAID", rep.stopped)


class TestGradeAndReport(unittest.TestCase):
    def store(self) -> ob.Store:
        s = ob.Store.empty()
        ob.run_batch(SPORT, s, "k", date(2026, 10, 21), date(2026, 10, 21), ["Points", "Rebounds"], 1000, 4000, lambda _: None,
                     get=FakeAPI())
        return s

    def test_grade_and_tables(self) -> None:
        s = self.store()
        actual = {"Big Gap|Points": 25.0, "Small|Points": 9.0, "Alt Line|Points": 25.5, "Big Gap|Rebounds": 6.0}

        def grade_fn(part: pd.DataFrame) -> pd.Series:
            keys = part["PLAYER"] + "|" + part["STAT"]
            return pd.Series(keys.map(actual).to_numpy(), index=part["PROP_ID"])

        n = ob.grade(s, grade_fn, "2026-12-11", chunk_players=1)
        self.assertEqual(n, 2 * 4)                                               # 2 games x 4 priced props
        d = ob.results(s.props)
        big = d[(d["PLAYER"] == "Big Gap") & (d["STAT"] == "Points")].iloc[0]
        self.assertEqual((big["WIN"], round(big["UNITS"], 3)), (1, round(100 / 110, 3)))
        alt = d[d["PLAYER"] == "Alt Line"].iloc[0]
        self.assertEqual(alt["PUSH"], 1)
        t = ob.report(s.props)["gap"]
        self.assertEqual(int(t["PICKS"].sum()), 8)
        self.assertTrue(set(t["GAP_BUCKET"].astype(str)) <= set(ob.GAP_LABELS))
        self.assertIn("NEEDED_%", t.columns)

    def test_grade_skips_today_and_errors(self) -> None:
        s = self.store()
        self.assertEqual(ob.grade(s, lambda p: pd.Series(1.0, index=p["PROP_ID"]), "2026-10-21"), 0)     # not before today
        self.assertEqual(ob.grade(s, lambda p: (_ for _ in ()).throw(RuntimeError("x")), "2026-12-11"), 0)


class TestRender(unittest.TestCase):
    def st(self) -> MagicMock:
        st = MagicMock()
        st.session_state = {}
        st.columns.side_effect = lambda n: [st] * n
        st.button.return_value = False
        st.checkbox.return_value = False
        st.date_input.side_effect = lambda label, value, **k: value
        st.multiselect.side_effect = lambda label, opts, default, **k: list(default)
        st.number_input.side_effect = lambda label, lo, hi, val, step, **k: val
        return st

    def test_empty_page(self) -> None:
        st = self.st()
        ob.render(st, SPORT, "k", lambda p: pd.Series(dtype=float), "2026-12-11", lambda n: None, lambda n, t, f: None)
        st.info.assert_called()

    def test_run_button_saves(self) -> None:
        st, saved = self.st(), {}
        st.button.side_effect = lambda label, **k: label.startswith("▶️")
        api = FakeAPI()
        orig = ob.http_get
        ob.http_get = api
        try:
            ob.render(st, SPORT, "k", lambda p: pd.Series(dtype=float), "2026-12-11", lambda n: saved.get(n),
                      lambda n, t, f: saved.__setitem__(n, t))
        finally:
            ob.http_get = orig
        self.assertIn("odds_backtest_nba_props.csv", saved)
        self.assertEqual(ob.Store.from_text(saved["odds_backtest_nba_log.csv"], saved["odds_backtest_nba_props.csv"]).spent, 62)


if __name__ == "__main__":
    unittest.main()
