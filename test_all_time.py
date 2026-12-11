"""Tests for the 📈 All-time panel in prop_review: totals, break-even, period filter, group table and render."""
import unittest
from typing import Any, Dict, List

import pandas as pd

import prop_review as pr


def _row(day: str, player: str, side: str, result: str, over: float = -110.0, under: float = -110.0,
         placed: str = "", placed_odds: float = float("nan"), line: float = 10.5, actual: float = 12.0) -> Dict[str, Any]:
    return {"GAME_DATE": day, "PLAYER": player, "STAT": "Points", "SHOWN_SIDE": side, "SHOWN_RESULT": result, "STATUS": "Graded",
            "OVER_ODDS": over, "UNDER_ODDS": under, "LINE": line, "ACTUAL": actual, "PLACED_KIND": "Solo" if placed else "",
            "PLACED_SIDE": placed, "PLACED_ODDS": placed_odds}


SNAPS = pd.DataFrame([
    _row("2026-11-20", "A", "Over", "Hit"),
    _row("2026-11-20", "B", "Over", "Miss", actual=8.0),
    _row("2026-12-01", "C", "Under", "Hit", under=-120.0, actual=8.0),
    _row("2026-12-01", "D", "Under", "Push", actual=10.5, line=10.5),
    _row("2026-12-02", "E", "Over", "Hit", placed="Over", placed_odds=-125.0),
    _row("2026-12-02", "F", "Over", "Miss", placed="Over", placed_odds=-110.0, actual=9.0),
    {**_row("2026-12-11", "G", "Over", "Hit"), "STATUS": "Graded"},          # today: excluded
])


class TestAllTime(unittest.TestCase):
    def test_totals_and_money(self) -> None:
        c = pr.all_time(SNAPS, "GAME_DATE", "2026-12-11", "All props")
        self.assertEqual((c["hits"], c["misses"], c["pushes"]), (3, 2, 1))
        self.assertAlmostEqual(c["win_pct"], 60.0)
        expected_units = 100 / 110 - 1 + 100 / 120 + 0 + 100 / 110 - 1
        self.assertAlmostEqual(c["units"], expected_units, places=6)
        self.assertEqual((c["days"], c["since"]), (3, "2026-11-20"))
        self.assertGreater(c["price_be_pct"], 52.0)

    def test_period_start(self) -> None:
        c = pr.all_time(SNAPS, "GAME_DATE", "2026-12-11", "All props", start="2026-11-29")
        self.assertEqual((c["hits"], c["misses"], c["since"]), (2, 1, "2026-12-01"))

    def test_placed_bets_graded_on_your_side_and_price(self) -> None:
        c = pr.all_time(SNAPS, "GAME_DATE", "2026-12-11", "Placed bets")
        self.assertEqual((c["hits"], c["misses"]), (1, 1))
        self.assertAlmostEqual(c["units"], 100 / 125 - 1, places=6)

    def test_empty(self) -> None:
        self.assertIsNone(pr.all_time(pd.DataFrame(), "GAME_DATE", "2026-12-11")["win_pct"])
        self.assertIsNone(pr.all_time(None, "GAME_DATE", "2026-12-11")["win_pct"])

    def test_table(self) -> None:
        t = pr.all_time_table(SNAPS, "GAME_DATE", "2026-12-11", groups=("All props", "Placed bets", "Placed parlay legs"))
        self.assertEqual(list(t["GROUP"]), ["All props", "Placed bets"])          # no parlay legs -> row left out
        self.assertEqual(int(t.loc[0, "PICKS"]), 6)
        self.assertEqual(list(t.columns), ["GROUP", "PICKS", "W", "L", "P", "WIN_%", "NEEDED_%", "UNITS", "ROI_%", "SINCE"])


class FakeCol:
    def __init__(self, log: List[Any]) -> None:
        self.log = log

    def metric(self, label: str, value: str, delta: str = "") -> None:
        self.log.append(("metric", label, value, delta))


class FakeSt(FakeCol):
    def markdown(self, x: str, **k: Any) -> None:
        self.log.append(("md", x))

    def caption(self, x: str) -> None:
        self.log.append(("cap", x))

    def radio(self, label: str, opts: List[str], **k: Any) -> str:
        return opts[1]

    def columns(self, n: int) -> List[FakeCol]:
        return [FakeCol(self.log) for _ in range(n)]

    def dataframe(self, df: pd.DataFrame, **k: Any) -> None:
        self.log.append(("df", len(df)))


class TestRender(unittest.TestCase):
    def test_render_since_rule(self) -> None:
        log: List[Any] = []
        pr.render_all_time(FakeSt(log), SNAPS, "GAME_DATE", "2026-12-11", "All props")
        metrics = [x for x in log if x[0] == "metric"]
        self.assertEqual(metrics[0][2], "66.7%")                 # since Nov 29: 2-1
        self.assertEqual(metrics[1][2], "2-1-1")
        self.assertTrue(any(x[0] == "df" for x in log))


if __name__ == "__main__":
    unittest.main()
