"""stale_backtest: early fetch only for missing (game, market), moves at the late line, stale grading."""
import unittest
from datetime import date
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

import odds_backtest as ob
import stale_backtest as sb

SPORT = ob.Sport(name="NBA", sport_key="basketball_nba", markets={"Points": "player_points", "Rebounds": "player_rebounds"},
                 default_markets=("Points",), default_start=date(2026, 10, 21), default_end=date(2026, 10, 21), default_cap=1000)


def _o(p: str, side: str, line: float, price: float) -> Dict[str, Any]:
    return {"name": side, "description": p, "point": line, "price": price}


def early_payload() -> Dict[str, Any]:
    """8 hours out: everyone at 50/50 on both books."""
    dk = [_o(n, s, 20.5, -110) for n in ("Stale Guy", "Follow Guy", "Quiet Guy") for s in ("Over", "Under")]
    return {"data": {"bookmakers": [{"key": "draftkings", "markets": [{"key": "player_points", "outcomes": dk}]},
                                    {"key": "pinnacle", "markets": [{"key": "player_points", "outcomes": dk}]}]}}


class FakeAPI:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def __call__(self, url: str, params: Mapping[str, Any]) -> Tuple[int, Any, Mapping[str, Any]]:
        self.calls.append((url, dict(params)))
        n = len(str(params["markets"]).split(","))
        return 200, early_payload(), {"x-requests-last": str(10 * n)}


def late_store() -> ob.Store:
    """2 hours out: Pinnacle moved all three toward the Over by about 10 points; DK moved only for Follow Guy."""
    log = pd.DataFrame([{"KIND": "found", "DAY": "2026-10-21", "EVENT_ID": "g1", "GAME": "A @ B", "COMMENCE": "2026-10-21T23:30:00Z"}],
                       columns=ob.LOG_COLS)
    rows = [("Stale Guy", -110, -110, 60.0, 50.0, 25), ("Follow Guy", -150, 120, 60.0, 59.0, 18), ("Quiet Guy", -110, -110, 50.5, 50.0, 25)]
    props = pd.DataFrame([{"PROP_ID": f"g1|{n}|Points", "DAY": "2026-10-21", "EVENT_ID": "g1", "GAME": "A @ B", "PLAYER": n, "STAT": "Points",
                           "LINE": 20.5, "OVER": o, "UNDER": u, "PIN_LINE": 20.5, "PIN_OVER": -150, "PIN_UNDER": 130, "PIN_STATUS": "Same line",
                           "PIN_P_OVER": pp, "DK_P_OVER": dp, "ACTUAL": a} for n, o, u, pp, dp, a in rows]).reindex(columns=ob.PROP_COLS)
    return ob.Store(log, props)


class TestStale(unittest.TestCase):
    def run_it(self, store: sb.StaleStore, api: FakeAPI, labels: List[str]) -> ob.BatchReport:
        return sb.run_batch(SPORT, late_store(), store, "k", labels, "2026-10-21", "2026-10-21", 8.0, 1000, 3000, lambda s: None, get=api)

    def test_fetch_once_per_market_and_time(self) -> None:
        api, store = FakeAPI(), sb.StaleStore()
        rep = self.run_it(store, api, ["Points"])
        self.assertEqual((rep.games, rep.spent), (1, 10))
        self.assertEqual(api.calls[0][1]["date"], "2026-10-21T15:30:00Z")      # 8 hours before 23:30Z
        back = sb.StaleStore.from_text(*store.to_text())
        rep2 = self.run_it(back, api, ["Points"])
        self.assertEqual((rep2.games, rep2.spent), (0, 0))
        self.assertEqual(len(api.calls), 1)

    def test_moves_and_report(self) -> None:
        store = sb.StaleStore()
        self.run_it(store, FakeAPI(), ["Points"])
        m = sb.moves(late_store().props, store.early).set_index("PLAYER")
        self.assertAlmostEqual(m.loc["Stale Guy", "PIN_MOVE"], 10.0, places=1)
        self.assertAlmostEqual(m.loc["Stale Guy", "DK_MOVE"], 0.0, places=1)
        self.assertEqual(m.loc["Stale Guy", "DK_STATUS"], "Stale (DK didn't follow)")
        self.assertEqual(m.loc["Follow Guy", "DK_STATUS"], "DK followed")
        self.assertEqual(m.loc["Stale Guy", "SIDE"], "Over")
        tabs = sb.report(m.reset_index())
        st_ = tabs["status"].set_index("DK_STATUS")
        self.assertEqual(st_.loc["Stale (DK didn't follow)", "PICKS"], 1)       # Quiet Guy moved < 2: not a bet
        self.assertEqual(st_.loc["Stale (DK didn't follow)", "W"], 1)
        self.assertEqual(st_.loc["DK followed", "L"], 1)
        self.assertEqual(int(tabs["stale_move"]["PICKS"].sum()), 1)

    def test_no_late_data(self) -> None:
        self.assertTrue(sb.moves(pd.DataFrame(), pd.DataFrame()).empty)
        self.assertTrue(sb.report(pd.DataFrame())["status"].empty)


if __name__ == "__main__":
    unittest.main()
