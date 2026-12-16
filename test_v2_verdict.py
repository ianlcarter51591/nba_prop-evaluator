"""Tests for v2_verdict: each gate, side choice, median shrink, inputs from a result, snapshot fields."""
import unittest

import numpy as np
import pandas as pd

import v2_verdict as v2


def _row(**kw):
    base = {"LINE": 20.5, "OVER_ODDS": -110, "UNDER_ODDS": -110, "CONS_P_OVER": 45.0, "CONS_N": 6, "STAT": "Points",
            "V2_MED": 20.0, "V2_FLAGS": "", "INJ_NEW": ""}
    base.update(kw)
    return base


class TestGates(unittest.TestCase):
    def test_under_passes_on_price(self) -> None:
        r = v2.one(20.5, -110, -110, 45.0, 6, "Points", 20.0)
        self.assertTrue(r["V2_PASS"])
        self.assertEqual(r["V2_SIDE"], "Under")
        self.assertAlmostEqual(r["V2_EV"], (0.55 * (1 + 100 / 110) - 1) * 100, places=6)
        self.assertTrue(r["V2"].startswith("🧪 ✅ Under"))

    def test_over_needs_three_percent(self) -> None:
        r = v2.one(20.5, -110, -110, 54.0, 6, "Points", 21.0)     # Over EV = +3.1%
        self.assertTrue(r["V2_PASS"])
        self.assertEqual(r["V2_SIDE"], "Over")
        r = v2.one(20.5, -110, -110, 53.5, 6, "Points", 21.0)     # Over EV = +2.1%: not enough for an Over
        self.assertFalse(r["V2_PASS"])
        self.assertIn("price", r["V2_FAIL"])

    def test_no_books(self) -> None:
        r = v2.one(20.5, -110, -110, None, 0, "Points", 20.0)
        self.assertFalse(r["V2_PASS"])
        self.assertTrue(r["V2"].startswith("🧪 —"))

    def test_juice(self) -> None:
        r = v2.one(1.5, 140, -175, 25.0, 6, "3-Pointers Made", 1.0)   # Under fair 75%: EV +17.9% but -175 is too expensive
        self.assertFalse(r["V2_PASS"])
        self.assertIn("juice", r["V2_FAIL"])

    def test_median_blocks_under(self) -> None:
        r = v2.one(20.5, -110, -110, 45.0, 6, "Points", 23.0)          # median 23 > 20.5 + 1.025
        self.assertFalse(r["V2_PASS"])
        self.assertIn("median", r["V2_FAIL"])
        self.assertTrue(v2.one(20.5, -110, -110, 45.0, 6, "Points", 21.5)["V2_PASS"])   # within tolerance

    def test_minutes_flags(self) -> None:
        self.assertIn("role change", v2.one(20.5, -110, -110, 45.0, 6, "Points", 20.0, "role")["V2_FAIL"])
        self.assertTrue(v2.one(20.5, -110, -110, 45.0, 6, "Points", 20.0, "blowout;shaky")["V2_PASS"])   # Under unaffected
        r = v2.one(20.5, -110, -110, 56.0, 6, "Points", 21.0, "blowout")
        self.assertFalse(r["V2_PASS"])
        self.assertIn("blowout risk", r["V2_FAIL"])

    def test_exotic_needs_more(self) -> None:
        self.assertFalse(v2.one(30.5, -110, -110, 47.0, 6, "Pts + Reb + Ast", 30.0)["V2_PASS"])   # Under +1.3% < 3%
        self.assertTrue(v2.one(30.5, -110, -110, 45.0, 6, "Pts + Reb + Ast", 30.0)["V2_PASS"])    # Under +5.0%

    def test_news_tag(self) -> None:
        self.assertIn("⚡", v2.one(20.5, -110, -110, 45.0, 6, "Points", 20.0, news="Jokic")["V2"])

    def test_vectorised_matches_one(self) -> None:
        rows = [_row(), _row(CONS_P_OVER=56.0, V2_MED=21.0), _row(CONS_N=0, CONS_P_OVER=np.nan), _row(V2_FLAGS="status")]
        a = v2.assess(pd.DataFrame(rows))
        for i, r in enumerate(rows):
            b = v2.one(r["LINE"], r["OVER_ODDS"], r["UNDER_ODDS"], r["CONS_P_OVER"], r["CONS_N"], r["STAT"], r["V2_MED"], r["V2_FLAGS"])
            self.assertEqual(a.iloc[i]["V2"], b["V2"])
        self.assertEqual(list(a["V2_PASS"]), [True, True, False, False])

    def test_empty(self) -> None:
        self.assertEqual(list(v2.assess(pd.DataFrame(columns=["LINE"])).columns), v2.OUT_COLS)


class TestInputs(unittest.TestCase):
    def test_shrunk_median(self) -> None:
        self.assertAlmostEqual(v2.shrunk_median([10] * 10, [20] * 30), (10 * 10 + 5 * 20) / 15)
        self.assertEqual(v2.shrunk_median([], [7, 8, 9]), 8.0)
        self.assertIsNone(v2.shrunk_median([], []))

    def test_from_nba_result(self) -> None:
        res = {"gamelog_details": [{"stat_value": v} for v in (10, 12, 14)], "season_log": [{"stat": v} for v in (10, 12, 14)],
               "role_shift": None, "injury": {"self_status": "Questionable"}, "proj_minutes": 32.0,
               "minutes_range": {"sd": 8.0}, "game_spread": 12.5}
        out = v2.inputs_from_result(res)
        self.assertEqual(out["V2_MED"], 12.0)
        self.assertEqual(set(out["V2_FLAGS"].split(";")), {"status", "shaky"})      # no blowout gate (Dec 16 backtest)

    def test_from_nfl_result(self) -> None:
        res = {"gamelog_details": [{"stat_value": 50.0}], "season_log": [], "inj": {"self_status": "Probable"}, "role_shift": {"n0": 1}}
        out = v2.inputs_from_result(res)
        self.assertEqual(out["V2_FLAGS"], "role")
        self.assertEqual(out["V2_MED"], 50.0)

    def test_snapshot_fields(self) -> None:
        res = {"gamelog_details": [{"stat_value": 20.0}], "season_log": [{"stat": 20.0}]}
        f = v2.snapshot_fields(res, "Points", 20.5, -110, -110, {"CONS_P_OVER": 45.0, "CONS_N": 5})
        self.assertEqual(f["V2_SIDE"], "Under")
        self.assertEqual(f["V2_FAIL"], "")
        f = v2.snapshot_fields(res, "Points", 20.5, -110, -110, None)
        self.assertEqual(f["V2_SIDE"], "")
        self.assertEqual(f["V2_FAIL"], "no books")


if __name__ == "__main__":
    unittest.main()


class TestBestPicks(unittest.TestCase):
    def _rows(self):
        import best_picks
        base = {"PLAYER": "A", "POS": "G", "STAT": "Points", "LINE": 20.5, "GAME": "X @ Y", "P_MODEL": 55.0, "P_MARKET": 50.0,
                "EDGE_PP": 5.0, "EV_%": 4.0, "SIX": 5, "OPP": "Y", "OPP_RANK": 3, "N_TEAMS": 30, "PIN": "Agrees",
                "CONS_N": 6, "V2_FLAGS": "", "V2_MED": 20.0}
        a = {**base, "SIDE": "Over", "ODDS": -110, "OVER_ODDS": -110, "UNDER_ODDS": -110, "CONS_P_OVER": 44.0}
        b = {**base, "PLAYER": "B", "SIDE": "Over", "ODDS": -110, "OVER_ODDS": -110, "UNDER_ODDS": -110, "CONS_P_OVER": 50.0}
        c = {**base, "PLAYER": "C", "SIDE": "Under", "ODDS": -110}            # older scan: no Over/Under prices
        return best_picks, [a, b, c]

    def test_rank_and_view(self) -> None:
        bp, rows = self._rows()
        r = bp.rank_picks(rows, min_edge=-1e9).set_index("PLAYER")
        self.assertTrue(r.loc["A", "V2_PASS"])
        self.assertEqual(r.loc["A", "V2_SIDE"], "Under")
        self.assertFalse(r.loc["B", "V2_PASS"])
        self.assertEqual(r.loc["C", "V2"], "🧪 rescan")
        v = bp.v2_passes(rows)
        self.assertEqual(list(v["PLAYER"]), ["A"])
        self.assertEqual(v.iloc[0]["SIDE"], "Under")
        shown = bp.display(v, extra=("V2_EV",))
        self.assertIn("V2", shown.columns)
        self.assertTrue(shown.iloc[0]["PICK"].startswith("A Under"))
        self.assertEqual(shown.iloc[0]["V2_EV"], f"{(0.56 * (1 + 100 / 110) - 1) * 100:+.1f}%")
        self.assertIn(bp.VIEW_V2, bp.VIEWS)


class TestReview(unittest.TestCase):
    def test_v2_filters_regrade_on_v2_side(self) -> None:
        import prop_review
        d = pd.DataFrame([
            {"PLAYER": "A", "STATUS": "Graded", "ACTUAL": 18.0, "LINE": 20.5, "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Miss",
             "OVER_ODDS": -110, "UNDER_ODDS": -120, "V2_SIDE": "Under", "V2_FAIL": ""},
            {"PLAYER": "B", "STATUS": "Graded", "ACTUAL": 25.0, "LINE": 20.5, "SHOWN_SIDE": "Under", "SHOWN_RESULT": "Miss",
             "OVER_ODDS": -110, "UNDER_ODDS": -110, "V2_SIDE": "Over", "V2_FAIL": ""},
            {"PLAYER": "C", "STATUS": "Graded", "ACTUAL": 25.0, "LINE": 20.5, "SHOWN_SIDE": "Under", "SHOWN_RESULT": "Miss",
             "OVER_ODDS": -110, "UNDER_ODDS": -110, "V2_SIDE": "Under", "V2_FAIL": "price"},
        ])
        allp = prop_review._filter_picks(d, prop_review.V2_FILTERS[0]).set_index("PLAYER")
        self.assertEqual(list(allp.index), ["A", "B"])
        self.assertEqual(allp.loc["A", "SHOWN_RESULT"], "Hit")
        self.assertEqual(allp.loc["A", "UNDER_ODDS"], -120)
        self.assertEqual(allp.loc["B", "SHOWN_RESULT"], "Hit")
        self.assertEqual(list(prop_review._filter_picks(d, prop_review.V2_FILTERS[1])["PLAYER"]), ["A"])
        self.assertEqual(list(prop_review._filter_picks(d, prop_review.V2_FILTERS[2])["PLAYER"]), ["B"])
        self.assertTrue(prop_review._filter_picks(d.drop(columns=["V2_SIDE"]), prop_review.V2_FILTERS[0]).empty)


class TestHeadToHead(unittest.TestCase):
    def _snaps(self, n_days: int = 6) -> pd.DataFrame:
        rows = []
        for k in range(n_days):
            day = f"2026-12-{17 + k:02d}"
            for i in range(10):
                act = 25.0 if i % 2 else 15.0                         # odd rows go Over 20.5, even rows Under
                rows.append({"GAME_DATE": day, "PLAYER": f"P{i}", "STAT": "Points", "LINE": 20.5, "OVER_ODDS": -110.0,
                             "UNDER_ODDS": -110.0, "STATUS": "Graded", "ACTUAL": act, "SHOWN_SIDE": "Over",
                             "SHOWN_RESULT": "Hit" if act > 20.5 else "Miss", "TIER_SHOWN": "SHARP" if i < 4 else "",
                             "P_OVER": 60.0, "P_UNDER": 40.0, "PM_OVER": 50.0, "PM_UNDER": 50.0,
                             "V2_SIDE": "Under" if i < 6 else "", "V2_FAIL": "" if i < 6 else "price",
                             "PLACED_KIND": "Solo" if i == 0 else "", "PLACED_SIDE": "Under" if i == 0 else "", "PLACED_ODDS": -120.0 if i == 0 else np.nan})
        rows.append({**rows[0], "GAME_DATE": "2026-12-16", "PLAYER": "OLD"})   # before the start date: ignored
        return pd.DataFrame(rows)

    def test_table(self) -> None:
        import prop_review as pr
        t = pr.head_to_head(self._snaps(), "GAME_DATE", "2026-12-30").set_index("CONTESTANT")
        self.assertEqual(int(t.loc["v1 (current model)", "PICKS"]), 24)          # 4 SHARP rows x 6 days, Over side
        self.assertEqual(int(t.loc["v1 (current model)", "W"]), 12)
        self.assertEqual(int(t.loc["v2 (market gates)", "PICKS"]), 36)
        self.assertEqual(int(t.loc["v2 (market gates)", "W"]), 18)               # rows 0,2,4 go Under
        self.assertEqual(int(t.loc["You (placed bets)", "W"]), 6)
        self.assertAlmostEqual(float(t.loc["You (placed bets)", "ROI_%"]), round(100 * 100 / 120, 1))
        self.assertIn("Too close", pr.h2h_call(t.reset_index()))

    def test_empty(self) -> None:
        import prop_review as pr
        t = pr.head_to_head(None, "GAME_DATE", "2026-12-30")
        self.assertEqual(len(t), 3)
        self.assertIn("Not enough", pr.h2h_call(t))
