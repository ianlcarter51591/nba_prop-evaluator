"""snapshots.py: row building, upsert rules, grading, miss reasons, tier summary, persistence."""
import os
import tempfile
import unittest
from typing import Any, Dict

import pandas as pd

import snapshots as sn

STAT_COLS = {"3-Pointers Made": "3-POINTERS MADE", "Points": "POINTS"}


def six(over: int, under: int, best: str, ev: str) -> Dict[str, Any]:
    def side(name: str, score: int) -> Dict[str, Any]:
        checks = [{"key": f"c{i}", "label": f"Check {i}", "passed": i < score, "detail": "", "verified": True} for i in range(6)]
        return {"side": name, "score": score, "tier": "SHARP" if score == 6 else "LEAN" if score == 5 else "PASS", "checks": checks}
    return {"Over": side("Over", over), "Under": side("Under", under), "best": best, "ev_side": ev}


def res(name="Brice Sensabaugh", mu=2.1, mins=26.0, p_over=64.0, best="Over", o=5, u=3) -> Dict[str, Any]:
    return {"player_name": name, "mu": mu, "mean": mu, "proj_minutes": mins, "raw_avg": 1.9, "opp_mult": 1.01,
            "injury": {"minutes_extra": 2.0}, "sides": {"Over": {"p_model": p_over}, "Under": {"p_model": 100 - p_over}},
            "six_point": six(o, u, best, best)}


def row(r=None, line=1.5, day="2026-11-10", source="scan", stat="3-Pointers Made"):
    return sn.make_row(r or res(), {"opponent": "Miami Heat"}, stat, line, -120, 100, source, "2026-11-10 17:00", day)


def logs(player_vals: Dict[str, Any]):
    def fetch(name):
        v = player_vals.get(name)
        return (v, None) if v is not None else (pd.DataFrame(), "no logs")
    return fetch


class TestRow(unittest.TestCase):
    def test_fields(self):
        r = row()
        self.assertEqual((r["PLAYER"], r["SHOWN_SIDE"], r["TIER_SHOWN"], r["SIX_OVER"], r["SIX_UNDER"]), ("Brice Sensabaugh", "Over", "LEAN", 5, 3))
        self.assertEqual(r["FAILED_OVER"], "Check 5")
        self.assertEqual(r["FAILED_UNDER"], "Check 3; Check 4; Check 5")
        self.assertEqual((r["PROJ_MIN"], r["P_OVER"], r["P_UNDER"], r["MIN_EXTRA"]), (26.0, 64.0, 36.0, 2.0))

    def test_missing_six_point_is_safe(self):
        r = res(); r["six_point"] = None
        out = row(r)
        self.assertEqual((out["SHOWN_SIDE"], out["FAILED_OVER"]), ("", ""))


class TestUpsert(unittest.TestCase):
    def test_same_key_replaced_by_newest_pending(self):
        a = sn.upsert(pd.DataFrame(), [row(res(mins=26))])
        b = sn.upsert(a, [row(res(mins=18))])
        self.assertEqual(len(b), 1)
        self.assertEqual(float(b["PROJ_MIN"].iloc[0]), 18.0)

    def test_different_line_kept_separately(self):
        a = sn.upsert(pd.DataFrame(), [row(line=1.5), row(line=2.5)])
        self.assertEqual(len(a), 2)

    def test_did_not_play_becomes_void(self):
        a = sn.upsert(pd.DataFrame(), [row()])                                    # game on 2026-11-10
        log = pd.DataFrame({"DATE": ["2026-11-08", "2026-11-13"], "3-POINTERS MADE": [2, 3], "MINUTES": [20, 22]})
        g, n, _ = sn.grade(a, logs({"Brice Sensabaugh": log}), STAT_COLS, "2026-11-14")
        self.assertEqual((n, g["STATUS"].iloc[0]), (0, "Void"))                   # sat out the 10th, played the 13th
        early = pd.DataFrame({"DATE": ["2026-11-08"], "3-POINTERS MADE": [2], "MINUTES": [20]})
        g2, _, _ = sn.grade(a, logs({"Brice Sensabaugh": early}), STAT_COLS, "2026-11-11")
        self.assertEqual(g2["STATUS"].iloc[0], "Pending")                         # log not updated yet: keep waiting

    def test_graded_row_is_never_overwritten(self):
        a = sn.upsert(pd.DataFrame(), [row()])
        g, n, _ = sn.grade(a, logs({"Brice Sensabaugh": pd.DataFrame({"DATE": ["2026-11-10"], "3-POINTERS MADE": [1], "MINUTES": [14]})}),
                           STAT_COLS, "2026-11-11")
        self.assertEqual(n, 1)
        again = sn.upsert(g, [row(res(mins=30))])
        self.assertEqual(len(again), 1)
        self.assertEqual(again["STATUS"].iloc[0], "Graded")
        self.assertEqual(float(again["PROJ_MIN"].iloc[0]), 26.0)


class TestGrading(unittest.TestCase):
    def grade_one(self, actual, minutes, **kw):
        a = sn.upsert(pd.DataFrame(), [row(**kw)])
        g, n, notes = sn.grade(a, logs({"Brice Sensabaugh": pd.DataFrame({"DATE": ["2026-11-10"], "3-POINTERS MADE": [actual], "MINUTES": [minutes]})}),
                               STAT_COLS, "2026-11-11")
        return g.iloc[0], n, notes

    def test_sensabaugh_case_is_a_minutes_miss(self):
        r, n, _ = self.grade_one(1, 14)
        self.assertEqual((n, r["SHOWN_RESULT"], r["STATUS"]), (1, "Miss", "Graded"))
        self.assertAlmostEqual(r["MIN_ERR"], -12.0)
        self.assertAlmostEqual(r["MIN_ERR_PCT"], -12 / 26)
        self.assertAlmostEqual(r["STAT_ERR"], 1 - 2.1)
        self.assertTrue(r["WHY"].startswith("Minutes miss: played fewer"))

    def test_normal_minutes_miss_is_variance(self):
        r, _, _ = self.grade_one(1, 25)
        self.assertEqual((r["SHOWN_RESULT"], r["WHY"]), ("Miss", "Minutes as projected: shooting / usage variance"))

    def test_hit_and_push(self):
        self.assertEqual(self.grade_one(3, 28)[0]["SHOWN_RESULT"], "Hit")
        self.assertEqual(self.grade_one(2, 28, line=2.0)[0]["SHOWN_RESULT"], "Push")

    def test_under_side(self):
        r = res(best="Under", o=3, u=5)
        out, _, _ = self.grade_one(1, 14, r=r)
        self.assertEqual(out["SHOWN_RESULT"], "Hit")

    def test_future_game_stays_pending(self):
        a = sn.upsert(pd.DataFrame(), [row(day="2026-11-12")])
        g, n, _ = sn.grade(a, logs({}), STAT_COLS, "2026-11-11")
        self.assertEqual((n, g["STATUS"].iloc[0]), (0, "Pending"))

    def test_next_utc_date_fallback_and_missing_game(self):
        a = sn.upsert(pd.DataFrame(), [row()])
        g, n, _ = sn.grade(a, logs({"Brice Sensabaugh": pd.DataFrame({"DATE": ["2026-11-11"], "3-POINTERS MADE": [0], "MINUTES": [9]})}),
                           STAT_COLS, "2026-11-12")
        self.assertEqual((n, g["ACTUAL"].iloc[0]), (1, 0.0))
        g2, n2, notes = sn.grade(a, logs({}), STAT_COLS, "2026-11-12")
        self.assertEqual((n2, g2["STATUS"].iloc[0]), (0, "Pending"))
        self.assertTrue(notes)

    def test_fetch_exception_does_not_stop_others(self):
        a = sn.upsert(pd.DataFrame(), [row(), row(res(name="Other Guy"))])

        def fetch(name):
            if name == "Brice Sensabaugh":
                raise RuntimeError("boom")
            return pd.DataFrame({"DATE": ["2026-11-10"], "3-POINTERS MADE": [2], "MINUTES": [30]}), None
        g, n, notes = sn.grade(a, fetch, STAT_COLS, "2026-11-11")
        self.assertEqual(n, 1)
        self.assertTrue(any("boom" in x for x in notes))


class TestNflStyle(unittest.TestCase):
    """NFL: no minutes, logs carry SEASON + WEEK and a 'Wk 9' label instead of an ISO date."""
    NFL_COLS = {"PASSING YARDS": "PASSING YARDS", "RUSHING YARDS": "RUSHING YARDS"}

    def nrow(self, name="Josh Allen", stat="PASSING YARDS", line=249.5, season=2026, week=9, day="2026-11-09"):
        r = {"player_name": name, "mu": 262.0, "mean": 262.0, "raw_avg": 255.0, "six_point": six(5, 3, "Over", "Over"),
             "sides": {"Over": {"p_model": 58.0}, "Under": {"p_model": 42.0}}}
        return sn.make_row(r, {"opponent": "MIA"}, stat, line, -115, -105, "scan", "2026-11-08 12:00", day, season=season, week=week)

    def logs(self, wk, yds, season=2026):
        return pd.DataFrame({"SEASON": [season], "WEEK": [wk], "DATE": [f"Wk {wk}"], "PASSING YARDS": [yds], "RUSHING YARDS": [10.0]})

    def test_week_match_grades_without_minutes(self):
        a = sn.upsert(pd.DataFrame(), [self.nrow()])
        g, n, _ = sn.grade(a, logs({"Josh Allen": self.logs(9, 201.0)}), self.NFL_COLS, "2026-11-10")
        r = g.iloc[0]
        self.assertEqual((n, r["STATUS"], r["SHOWN_RESULT"]), (1, "Graded", "Miss"))
        self.assertEqual(r["WHY"], "Missed: actual 201.0 vs projected 262.0")
        self.assertTrue(pd.isna(r["ACTUAL_MIN"]))
        self.assertAlmostEqual(r["STAT_ERR"], 201.0 - 262.0)

    def test_wrong_week_or_season_not_matched(self):
        a = sn.upsert(pd.DataFrame(), [self.nrow()])
        lg = pd.concat([self.logs(8, 300.0), self.logs(9, 300.0, season=2025)])
        g, n, _ = sn.grade(a, logs({"Josh Allen": lg}), self.NFL_COLS, "2026-11-10")
        self.assertEqual((n, g["STATUS"].iloc[0]), (0, "Pending"))

    def test_week_row_grades_even_if_no_date_known(self):
        a = sn.upsert(pd.DataFrame(), [self.nrow(day="")])
        g, n, _ = sn.grade(a, logs({"Josh Allen": self.logs(9, 300.0)}), self.NFL_COLS, "2026-11-10")
        self.assertEqual((n, g["SHOWN_RESULT"].iloc[0], g["WHY"].iloc[0]), (1, "Hit", "Hit"))

    def test_undated_weekless_rows_stay_pending_and_dont_collide_across_days(self):
        r1 = self.nrow(week=None, day="")
        r2 = dict(self.nrow(week=None, day=""), TS_ET="2026-11-15 12:00")
        a = sn.upsert(pd.DataFrame(), [r1])
        self.assertEqual(len(sn.upsert(a, [r2])), 2)                       # a later day is a different evaluation
        g, n, _ = sn.grade(a, logs({"Josh Allen": self.logs(9, 300.0)}), self.NFL_COLS, "2026-11-20")
        self.assertEqual(n, 0)

    def test_new_week_same_line_not_swallowed_by_graded_old_week(self):
        a = sn.upsert(pd.DataFrame(), [self.nrow(week=9)])
        g, _, _ = sn.grade(a, logs({"Josh Allen": self.logs(9, 300.0)}), self.NFL_COLS, "2026-11-10")
        both = sn.upsert(g, [self.nrow(week=10, day="2026-11-16")])
        self.assertEqual(sorted(both["WEEK"]), [9.0, 10.0])
        self.assertEqual(sorted(both["STATUS"]), ["Graded", "Pending"])


class TestSummary(unittest.TestCase):
    def test_by_tier(self):
        rows = [row(res(name=f"P{i}", o=5), line=1.5) for i in range(4)] + [row(res(name="Q", o=6), line=1.5)]
        a = sn.upsert(pd.DataFrame(), rows)
        data = {f"P{i}": pd.DataFrame({"DATE": ["2026-11-10"], "3-POINTERS MADE": [v], "MINUTES": [m]})
                for i, (v, m) in enumerate([(3, 28), (1, 14), (1, 27), (2, 30)])}
        data["Q"] = pd.DataFrame({"DATE": ["2026-11-10"], "3-POINTERS MADE": [4], "MINUTES": [30]})
        g, n, _ = sn.grade(a, logs(data), STAT_COLS, "2026-11-11")
        t = sn.by_tier(g).set_index("TIER")
        self.assertEqual(n, 5)
        self.assertEqual((int(t.loc["LEAN", "PICKS"]), t.loc["LEAN", "HIT_%"]), (4, 50.0))
        self.assertEqual(t.loc["LEAN", "MINUTES_MISSES_%_OF_MISSES"], 50.0)   # 1 of 2 misses was minutes
        self.assertEqual(t.loc["SHARP", "HIT_%"], 100.0)


class TestPersistence(unittest.TestCase):
    def test_roundtrip(self):
        a = sn.upsert(pd.DataFrame(), [row()])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.csv")
            sn.save(a, p)
            b = sn.load(p)
        self.assertEqual(len(b), 1)
        self.assertEqual(float(b["PROJ_MIN"].iloc[0]), 26.0)

    def test_missing_file_gives_empty(self):
        self.assertTrue(sn.load("/nonexistent/x.csv").empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
