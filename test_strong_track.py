"""STRONG tracker: running record per prop-day across Best Picks scans, and Daily results grading at the first-shown price."""
import unittest

import numpy as np
import pandas as pd

try:
    import snapshots as sn
    DATE_COL = "GAME_DATE"
except ImportError:                     # the NFL repo's copy
    import nfl_snapshots as sn
    DATE_COL = "GAMEDAY"
import strong_track as tr
import verdict


def snap(player: str, line: float, ts: str, status: str = "Pending", actual: float = np.nan) -> dict:
    return {"SNAP_ID": f"{player}-{line}-{ts}", "TS_ET": ts, "GAME_DATE": "2026-12-04", "GAMEDAY": "2026-12-04", "SEASON": 2026, "GAME_KEY": "2026-W13", "PLAYER": player, "STAT": "Rebounds",
            "LINE": line, "OVER_ODDS": -120, "UNDER_ODDS": -110, "SHOWN_SIDE": "Under", "STATUS": status, "ACTUAL": actual}


def scan(player: str, line: float, v: str, odds: float = -110) -> pd.DataFrame:
    return pd.DataFrame([{"PLAYER": player, "STAT": "Rebounds", "LINE": line, "SIDE": "Under", "ODDS": odds, "VERDICT": v}])


class TestStrongTrack(unittest.TestCase):
    def setUp(self) -> None:
        verdict.SPORT = "NBA"

    def test_stayed_dropped_and_back(self) -> None:
        d = sn.normalize(pd.DataFrame([snap("A", 8.5, "2026-12-04 07:05")]))
        d = tr.update(d, scan("A", 8.5, verdict.STRONG), "2026-12-04 07:05")
        self.assertEqual(d["TRK_STATE"].iloc[0], tr.ONE)
        d = tr.update(d, scan("A", 8.5, verdict.STRONG), "2026-12-04 11:00")
        r = d.iloc[0]
        self.assertEqual((r["TRK_STATE"], r["TRK_SCANS"], r["TRK_TOP_SCANS"], r["TRK_FIRST_TS"]), (tr.STAYED, 2, 2, "2026-12-04 07:05"))
        d = tr.update(d, scan("A", 8.5, verdict.BET), "2026-12-04 15:00")
        self.assertEqual(d["TRK_STATE"].iloc[0], tr.DROPPED)
        d = tr.update(d, scan("A", 8.5, verdict.STRONG), "2026-12-04 18:00")
        self.assertEqual(d["TRK_STATE"].iloc[0], tr.BACK)

    def test_never_top_has_no_state(self) -> None:
        d = tr.update(sn.normalize(pd.DataFrame([snap("A", 8.5, "t1")])), scan("A", 8.5, verdict.BET), "2026-12-04 07:05")
        self.assertEqual((d["TRK_STATE"].iloc[0], d["TRK_FIRST_TS"].iloc[0]), ("", ""))

    def test_line_move_keeps_first_bet_and_survives_upsert(self) -> None:
        d = sn.normalize(pd.DataFrame([snap("A", 8.5, "2026-12-04 07:05")]))
        d = tr.update(d, scan("A", 8.5, verdict.STRONG, -107), "2026-12-04 07:05")
        d = sn.upsert(d, [snap("A", 7.5, "2026-12-04 11:00")])              # the line moved: a new snapshot row
        d = tr.update(d, scan("A", 7.5, verdict.BET, -130), "2026-12-04 11:00")
        new = d[d["LINE"] == 7.5].iloc[0]
        self.assertEqual((new["TRK_STATE"], new["TRK_LINE"], new["TRK_ODDS"]), (tr.DROPPED, 8.5, -107))
        d = sn.upsert(d, [snap("A", 7.5, "2026-12-04 12:00")])              # same line re-evaluated: tracker carried over
        self.assertEqual(d[d["LINE"] == 7.5]["TRK_STATE"].iloc[-1], tr.DROPPED)

    def test_graded_once_at_first_price(self) -> None:
        d = sn.normalize(pd.DataFrame([snap("A", 8.5, "2026-12-04 07:05")]))
        d = tr.update(d, scan("A", 8.5, verdict.STRONG, -107), "2026-12-04 07:05")
        d = sn.upsert(d, [snap("A", 7.5, "2026-12-04 11:00")])
        d = tr.update(d, scan("A", 7.5, verdict.BET), "2026-12-04 11:00")
        d.loc[:, "STATUS"], d.loc[:, "ACTUAL"] = "Graded", 8.0                # 8 < 8.5 wins the early bet, loses at 7.5
        t = tr.as_tracked(d, "all")
        self.assertEqual(len(t), 1)
        self.assertEqual((t["SHOWN_RESULT"].iloc[0], t["LINE"].iloc[0]), ("Hit", 8.5))
        s = tr.summary(d).set_index("GROUP")
        self.assertAlmostEqual(s.loc["All tracked", "UNITS"], round(100 / 107, 2))
        self.assertIn(tr.DROPPED, s.index)

    def test_labels(self) -> None:
        d = sn.normalize(pd.DataFrame([snap("A", 8.5, "2026-12-04 07:05")]))
        rows = scan("A", 8.5, verdict.STRONG)
        d = tr.update(tr.update(d, rows, "2026-12-04 07:05"), rows, "2026-12-04 11:00")
        self.assertEqual(tr.labels(d, rows).iloc[0], "⭐ since 7:05 AM · 2/2 scans")
        self.assertEqual(tr.labels(d, scan("A", 8.5, verdict.BET)).iloc[0], "")

    def test_nfl_tracks_lean(self) -> None:
        verdict.SPORT = "NFL"
        d = tr.update(sn.normalize(pd.DataFrame([snap("A", 8.5, "t")])), scan("A", 8.5, verdict.LEAN), "2026-12-04 07:05")
        self.assertEqual(d["TRK_STATE"].iloc[0], tr.ONE)
        verdict.SPORT = "NBA"

    def test_daily_filter(self) -> None:
        import prop_review as pr
        d = sn.normalize(pd.DataFrame([snap("A", 8.5, "2026-12-04 07:05"), snap("B", 5.5, "2026-12-04 07:05")]))
        d = tr.update(d, pd.concat([scan("A", 8.5, verdict.STRONG), scan("B", 5.5, verdict.BET)]), "2026-12-04 07:05")
        d.loc[:, "STATUS"], d.loc[:, "ACTUAL"] = "Graded", 9.0
        c = pr.day_counts(d, "2026-12-04", DATE_COL, "⭐ Tracker: every STRONG, bet when first shown")
        self.assertEqual((c["hits"], c["misses"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
