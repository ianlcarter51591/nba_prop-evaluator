"""Tests for prop_review.py (market blend, calibration, closing-line value, daily results) and the blend in best_picks.py.
Identical copy in the NBA and NFL apps."""
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import best_picks as bp
import prop_review as rv

try:
    import plotly.graph_objects  # noqa: F401
except ImportError:                      # the chart library isn't installed where the tests run: stand it in
    import sys
    import types
    _go = types.ModuleType("plotly.graph_objects")
    _go.Figure = _go.Pie = lambda *a, **k: MagicMock()
    sys.modules.setdefault("plotly", types.ModuleType("plotly"))
    sys.modules["plotly.graph_objects"] = _go


# ---------------- market blend + calibration ----------------
def snaps(model_noise, n=800, seed=0, status="Graded"):
    """Synthetic graded snapshots: the market is close to the truth; the model has extra noise `model_noise`."""
    rng = np.random.default_rng(seed)
    true = rng.uniform(0.3, 0.7, n)
    y = rng.uniform(size=n) < true
    pk = np.clip(true + rng.normal(0, 0.03, n), 0.05, 0.95)
    pm = np.clip(true + rng.normal(0, model_noise, n), 0.05, 0.95)
    return pd.DataFrame({"STATUS": status, "ACTUAL": np.where(y, 12.0, 9.0), "LINE": 10.5, "P_OVER": pm * 100, "P_UNDER": (1 - pm) * 100,
                         "PM_OVER": pk * 100, "PM_UNDER": (1 - pk) * 100})



def setUpModule() -> None:          # these tests check the older Pinnacle rule (verdict.MODE = "pinnacle")
    import verdict as _v
    _v._SAVED_MODE, _v.MODE = _v.MODE, "pinnacle"


def tearDownModule() -> None:
    import verdict as _v
    _v.MODE = getattr(_v, "_SAVED_MODE", "cost")

class TestBlend(unittest.TestCase):
    def test_endpoints_and_scale(self):
        self.assertAlmostEqual(float(rv.blend(0.6, 0.5, 1.0)), 0.6)
        self.assertAlmostEqual(float(rv.blend(0.6, 0.5, 0.0)), 0.5)
        self.assertAlmostEqual(float(rv.blend(60.0, 50.0, 1.0)), 60.0)                     # percent in, percent out
        mid = float(rv.blend(0.6, 0.5, 0.5))
        self.assertAlmostEqual(mid, 1 / (1 + np.exp(-0.5 * np.log(1.5))))
        self.assertAlmostEqual(float(rv.blend(0.6, np.nan, 0.3)), 0.6)                     # no market -> model unchanged

    def test_no_data_uses_the_prior(self):
        f = rv.fit_blend(None)
        self.assertEqual((f["w"], f["n"], f["w_fit"]), (rv.W_PRIOR, 0, None))
        self.assertTrue(rv.calibration_table(None).empty)

    def test_noisy_model_learns_to_lean_on_the_market(self):
        f = rv.fit_blend(snaps(0.15))
        self.assertLess(f["w_fit"], 0.2)
        self.assertLess(f["w"], rv.W_PRIOR)
        self.assertGreater(f["ll_model"], f["ll_market"])
        self.assertLessEqual(f["ll_blend"], f["ll_model"])

    def test_sharp_model_earns_weight(self):
        d = snaps(0.0)                                         # model = truth, market noisy
        d["PM_OVER"], d["PM_UNDER"] = 50.0, 50.0
        f = rv.fit_blend(d)
        self.assertGreater(f["w_fit"], 0.8)
        self.assertGreater(f["w"], rv.W_PRIOR)
        self.assertAlmostEqual(f["w"], (800 * f["w_fit"] + rv.N0 * rv.W_PRIOR) / (800 + rv.N0))

    def test_pushes_pending_and_bad_rows_are_dropped(self):
        d = snaps(0.1, n=10)
        d.loc[0, "ACTUAL"] = 10.5                               # push
        d.loc[1, "STATUS"] = "Pending"
        d.loc[2, "PM_OVER"] = np.nan
        self.assertEqual(len(rv.graded(d)), 7)

    def test_calibration_table(self):
        t = rv.calibration_table(snaps(0.15), 0.3)
        self.assertEqual(list(t.columns), ["MODEL_SAYS", "PICKS", "MODEL_%", "WON_%", "MARKET_%", "BLEND_%"])
        self.assertEqual(int(t["PICKS"].sum()), 800)
        top = t[t["MODEL_SAYS"] == "70%+"].iloc[0]
        self.assertLess(top["WON_%"], top["MODEL_%"])           # an overconfident model wins less than it says

    def test_sides_and_ev(self):
        s = rv.blend_sides({"sides": {"Over": {"p_model": 60.0, "p_market": 50.0, "odds": -110}, "Under": {"p_model": 40.0, "p_market": 50.0, "odds": -110}}}, 0.3)
        pb = float(rv.blend(60.0, 50.0, 0.3))
        self.assertAlmostEqual(s["Over"]["p_blend"], pb)
        self.assertAlmostEqual(s["Under"]["p_blend"], 100 - pb)
        self.assertAlmostEqual(s["Over"]["ev_blend"], 100 * (pb / 100 * (1 + 100 / 110) - 1))
        self.assertEqual(rv.blend_sides({}, 0.3), {})

    def test_screens(self):
        st = MagicMock()
        st.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
        rv.render_calibration(st, snaps(0.15))
        st.warning.assert_called()                             # market was more accurate
        st.dataframe.assert_called()
        st2 = MagicMock()
        rv.render_calibration(st2, None)
        st2.caption.assert_called()
        st3 = MagicMock()
        rv.render_blend_banner(st3, {"sides": {"Over": {"p_model": 70.0, "p_market": 50.0, "odds": 100}, "Under": {"p_model": 30.0, "p_market": 50.0, "odds": -120}}},
                          rv.fit_blend(None))
        st3.success.assert_called()


def row(player="A", edge=8.0, rank=1, odds=-110):
    return {"PLAYER": player, "POS": "G", "STAT": "Points", "SIDE": "Over", "LINE": 22.5, "ODDS": odds, "GAME": "X @ Y", "P_MODEL": 50 + edge,
            "P_MARKET": 50.0, "EDGE_PP": edge, "EV_%": edge, "SIX": 5, "OPP": "UTA", "OPP_RANK": rank, "N_TEAMS": 30, "PIN": ""}


class TestBestPicksBlend(unittest.TestCase):
    def test_blend_shrinks_edge_and_recomputes_ev(self):
        r = bp.rank_picks([row(edge=10.0, odds=100)], 0.6, 0.0, w_blend=0.3).iloc[0]
        pb = float(rv.blend(60.0, 50.0, 0.3))
        self.assertAlmostEqual(r["BLEND_%"], pb)
        self.assertAlmostEqual(r["EDGE_PP"], pb - 50.0)
        self.assertAlmostEqual(r["EV_%"], 100 * (pb / 100 * 2.0 - 1))
        self.assertTrue(r["BOTH"])                             # still +EV at +100 after the blend

    def test_both_needs_positive_blended_ev(self):
        r = bp.rank_picks([row(edge=4.0, odds=-120)], 0.6, -100.0, w_blend=0.3).iloc[0]
        self.assertLess(r["EV_%"], 0)                          # 4-point model edge is not enough at -120 once blended
        self.assertFalse(r["BOTH"])

    def test_no_blend_is_unchanged(self):
        r = bp.rank_picks([row()], 0.6).iloc[0]
        self.assertEqual((r["EDGE_PP"], r["BLEND_%"]), (8.0, 58.0))
        self.assertIn("BLEND_%", bp.display(bp.rank_picks([row()], 0.6, 0.0, 0.3)).columns)


# ---------------- closing-line value ----------------
START = "2026-11-17T00:30:00Z"                 # 7:30 pm ET on 2026-11-16


def snap(player="Luka Dončić", side="Over", line=30.5, ts="2026-11-16 12:00", **kw):
    r = {"SNAP_ID": player[:3] + side, "TS_ET": ts, "GAME_DATE": "2026-11-16", "PLAYER": player, "STAT": "POINTS", "LINE": line, "STATUS": "Pending",
         "SHOWN_SIDE": side, "OVER_ODDS": -110, "UNDER_ODDS": -110, "PM_OVER": 50.0, "PM_UNDER": 50.0, "TIER_SHOWN": "LEAN", "FAV": "", "PIN_FLAG": ""}
    r.update(kw)
    return r


def board(line=30.5, over=-130, under=110, player="Luka Doncic"):
    return pd.DataFrame({"Player": [player], "Line": [line], "Over": [over], "Under": [under]})


class TestRecord(unittest.TestCase):
    def test_close_is_saved_with_minutes_before_start(self):
        d, n = rv.record_close(pd.DataFrame([snap()]), board(), "Points", "2026-11-16", START, "2026-11-16 19:00")
        self.assertEqual(n, 1)
        r = d.iloc[0]
        self.assertEqual((r["CLOSE_LINE"], r["CLOSE_OVER"], r["CLOSE_UNDER"], r["CLOSE_TS"], r["CLOSE_MIN"]), (30.5, -130, 110, "2026-11-16 19:00", 30))

    def test_later_pull_replaces_earlier_but_not_after_start(self):
        d, _ = rv.record_close(pd.DataFrame([snap()]), board(over=-120), "Points", "2026-11-16", START, "2026-11-16 18:00")
        d, n = rv.record_close(d, board(over=-140), "Points", "2026-11-16", START, "2026-11-16 19:15")
        self.assertEqual((n, d.iloc[0]["CLOSE_OVER"]), (1, -140))
        d2, n2 = rv.record_close(d, board(over=-500), "Points", "2026-11-16", START, "2026-11-16 19:45")     # in-game price: ignored
        self.assertEqual((n2, d2.iloc[0]["CLOSE_OVER"]), (0, -140))
        d3, n3 = rv.record_close(d, board(over=-160), "Points", "2026-11-16", START, "2026-11-16 17:00")     # older than the saved close
        self.assertEqual(n3, 0)

    def test_only_matching_pending_props_taken_before_the_pull(self):
        rows = [snap(), snap(ts="2026-11-16 19:30", SNAP_ID="late"), snap(STATUS="Graded", SNAP_ID="g"), snap(STAT="REBOUNDS", SNAP_ID="r"),
                snap(GAME_DATE="2026-11-18", SNAP_ID="other")]
        d, n = rv.record_close(pd.DataFrame(rows), board(), "Points", "2026-11-16", START, "2026-11-16 19:00")
        self.assertEqual(n, 1)
        self.assertEqual(list(d.loc[d["CLOSE_LINE"].notna(), "SNAP_ID"]), ["LukOver"])

    def test_empty_inputs(self):
        self.assertEqual(rv.record_close(None, board(), "Points", "x", START, "2026-11-16 19:00")[1], 0)
        self.assertEqual(rv.record_close(pd.DataFrame([snap()]), pd.DataFrame(), "Points", "x", START, "2026-11-16 19:00")[1], 0)
        self.assertEqual(rv.record_close(pd.DataFrame([snap()]), board(), "Points", "2026-11-16", "", "2026-11-16 19:00")[1], 0)


class TestCompute(unittest.TestCase):
    def closed(self, rows, b):
        return rv.record_close(pd.DataFrame(rows), b, "Points", "2026-11-16", START, "2026-11-16 19:00")[0]

    def test_same_line_math(self):
        d = rv.compute_clv(self.closed([snap()], board(over=-130, under=110)), today="2026-11-17").iloc[0]
        p = (130 / 230) / (130 / 230 + 100 / 210)
        self.assertEqual((d["CLV_STATUS"], d["BEAT"]), ("Same line", "Y"))
        self.assertAlmostEqual(d["CLV_PP"], 100 * (p - 0.5))
        self.assertAlmostEqual(d["CLV_EV"], 100 * (p * (1 + 100 / 110) - 1))
        u = rv.compute_clv(self.closed([snap(side="Under")], board(over=-130, under=110)), today="2026-11-17").iloc[0]
        self.assertEqual(u["BEAT"], "N")
        self.assertAlmostEqual(u["CLV_PP"], -d["CLV_PP"])

    def test_line_moves(self):
        d = rv.compute_clv(self.closed([snap(), snap(side="Under", SNAP_ID="u")], board(line=31.5)), today="2026-11-17")
        self.assertEqual(list(d["CLV_STATUS"]), ["Line moved"] * 2)
        self.assertEqual(list(d["LINE_MOVE"]), [1.0, -1.0])
        self.assertEqual(list(d["BEAT"]), ["Y", "N"])
        self.assertTrue(d["CLV_EV"].isna().all())

    def test_yes_counts_as_over_and_status_labels(self):
        d = rv.compute_clv(self.closed([snap(side="Yes")], board()), today="2026-11-17").iloc[0]
        self.assertEqual(d["BEAT"], "Y")
        self.assertEqual(rv.compute_clv(self.closed([snap()], board()), today="2026-11-16").iloc[0]["CLV_STATUS"], "Not final")
        self.assertEqual(rv.compute_clv(pd.DataFrame([snap()]), today="2026-11-17").iloc[0]["CLV_STATUS"], "No close")

    def test_summary_groups_and_report(self):
        rows = [snap(FAV="Y", PIN_FLAG="Agrees"), snap("B Guy", SNAP_ID="b", TIER_SHOWN="SHARP")]
        b = pd.concat([board(), board(player="B Guy", over=105, under=-125)])
        t = rv.clv_summary(self.closed(rows, b), today="2026-11-17").set_index("GROUP")
        self.assertEqual(t.loc["All props", "PROPS"], 2)
        self.assertEqual(t.loc["All props", "BEAT_CLOSE_%"], 50.0)
        self.assertEqual(t.loc["Favorites", "BEAT_CLOSE_%"], 100.0)
        self.assertIn("Pinnacle: Agrees", t.index)
        self.assertEqual(t.loc["All props", "AVG_MIN_BEFORE"], 30)
        st = MagicMock()
        rv.render_clv(st, self.closed(rows, b), today="2026-11-17")
        st.dataframe.assert_called()
        st2 = MagicMock()
        rv.render_clv(st2, pd.DataFrame([snap()]), today="2026-11-17")
        st2.caption.assert_called()


# ---------------- daily results ----------------
def daily_snaps():
    rows = []
    for day, results in (("2026-11-15", ["Hit", "Miss", "Hit", "Push"]), ("2026-11-16", ["Hit", "Hit", "Hit", "Miss", "Miss"])):
        for i, r in enumerate(results):
            rows.append({"GAME_DATE": day, "STATUS": "Graded", "SHOWN_RESULT": r, "STAT": "POINTS" if i % 2 else "REBOUNDS",
                         "TIER_SHOWN": "SHARP" if i == 0 else ("LEAN" if i == 1 else ""), "FAV": "Y" if i < 2 else ""})
    rows.append({"GAME_DATE": "2026-11-16", "STATUS": "Pending", "SHOWN_RESULT": "", "STAT": "POINTS", "TIER_SHOWN": "", "FAV": ""})
    rows.append({"GAME_DATE": "2026-11-17", "STATUS": "Graded", "SHOWN_RESULT": "Hit", "STAT": "POINTS", "TIER_SHOWN": "", "FAV": ""})   # today: not a past day
    return pd.DataFrame(rows)


class TestCounts(unittest.TestCase):
    def test_days_newest_first_and_today_excluded(self):
        self.assertEqual(rv.graded_days(daily_snaps(), "GAME_DATE", "2026-11-17"), ["2026-11-16", "2026-11-15"])

    def test_win_pct_ignores_pushes(self):
        c = rv.day_counts(daily_snaps(), "2026-11-15", "GAME_DATE")
        self.assertEqual((c["hits"], c["misses"], c["pushes"]), (2, 1, 1))
        self.assertAlmostEqual(c["win_pct"], 200 / 3)
        c = rv.day_counts(daily_snaps(), "2026-11-16", "GAME_DATE")
        self.assertEqual((c["win_pct"], c["pending"]), (60.0, 1))

    def test_filters(self):
        self.assertEqual(rv.day_counts(daily_snaps(), "2026-11-16", "GAME_DATE", "Favorites")["hits"], 2)
        self.assertEqual(rv.day_counts(daily_snaps(), "2026-11-16", "GAME_DATE", "SHARP only")["hits"], 1)
        self.assertIsNone(rv.day_counts(daily_snaps(), "2026-11-20", "GAME_DATE")["win_pct"])

    def test_by_stat_and_recent(self):
        t = rv.by_stat(daily_snaps(), "2026-11-16", "GAME_DATE").set_index("STAT")
        self.assertEqual((t.loc["REBOUNDS", "PICKS"], t.loc["REBOUNDS", "WIN_%"]), (3, 66.7))
        r = rv.recent(daily_snaps(), "GAME_DATE", "2026-11-17")
        self.assertEqual(list(r["DAY"]), ["2026-11-16", "2026-11-15", "Last 2 days"])
        self.assertEqual((r.iloc[-1]["PICKS"], r.iloc[-1]["WIN_%"]), (8, 62.5))

    def test_needs_grading(self):
        self.assertTrue(rv.needs_grading(daily_snaps(), "GAME_DATE", "2026-11-17"))
        self.assertFalse(rv.needs_grading(daily_snaps(), "GAME_DATE", "2026-11-16"))


class TestRender(unittest.TestCase):
    def st(self):
        st = MagicMock()
        st.session_state = {}
        st.columns.side_effect = lambda spec: [st] * (spec if isinstance(spec, int) else len(spec))
        st.selectbox.side_effect = lambda label, options, index=0, key=None, **k: options[index]
        return st

    def test_auto_grades_once_then_shows_the_latest_day(self):
        st, calls = self.st(), []
        done = daily_snaps()
        done.loc[done["STATUS"] == "Pending", ["STATUS", "SHOWN_RESULT"]] = ["Graded", "Hit"]
        grade = lambda: (calls.append(1), done)[1]
        rv.render_daily(st, daily_snaps(), "GAME_DATE", "2026-11-17", grade)
        rv.render_daily(st, daily_snaps(), "GAME_DATE", "2026-11-17", grade)
        self.assertEqual(len(calls), 1)
        st.plotly_chart.assert_called()
        self.assertIn("66.7%", st.metric.call_args_list[0][0][1])          # 4 of 6 after the pending prop was graded a hit

    def test_grading_failure_and_no_data(self):
        st = self.st()
        rv.render_daily(st, daily_snaps(), "GAME_DATE", "2026-11-17", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
        st.warning.assert_called()
        st.plotly_chart.assert_called()                                    # still shows what was already graded
        st2 = self.st()
        rv.render_daily(st2, pd.DataFrame(), "GAME_DATE", "2026-11-17")
        st2.caption.assert_called()

def priced(rows):
    """Graded picks for money tests: (day, result, side, over_odds, under_odds, stat)."""
    return pd.DataFrame([{"GAME_DATE": day, "STATUS": "Graded", "SHOWN_RESULT": r, "SHOWN_SIDE": s, "OVER_ODDS": o, "UNDER_ODDS": u, "STAT": st,
                          "TIER_SHOWN": "", "FAV": ""} for day, r, s, o, u, st in rows])


class TestDailyMoney(unittest.TestCase):
    ROWS = [("2026-11-17", "Hit", "Over", -110, -110, "POINTS"), ("2026-11-17", "Miss", "Under", -110, -130, "POINTS"),
            ("2026-11-17", "Hit", "Under", 100, 120, "REBOUNDS"), ("2026-11-17", "Push", "Over", -110, -110, "REBOUNDS"),
            ("2026-11-17", "Hit", "Yes", None, None, "REBOUNDS"), ("2026-11-16", "Miss", "Over", -150, 120, "POINTS")]

    def test_units_roi_and_price_break_even(self):
        c = rv.day_counts(priced(self.ROWS), "2026-11-17", "GAME_DATE")
        self.assertAlmostEqual(c["units"], 100 / 110 - 1 + 1.2)            # hit at -110, miss at -130 (the Under price), hit at +120, push 0
        self.assertEqual((c["staked"], c["no_price"]), (4, 1))             # the Yes pick has no saved price
        self.assertAlmostEqual(c["roi_pct"], 100 * c["units"] / 4)
        self.assertAlmostEqual(c["price_be_pct"], 100 * np.mean([110 / 210, 130 / 230, 100 / 220]))
        self.assertAlmostEqual(c["win_pct"], 75.0)                         # the unpriced hit still counts toward the win %

    def test_by_stat_and_running_total(self):
        t = rv.by_stat(priced(self.ROWS), "2026-11-17", "GAME_DATE").set_index("STAT")
        self.assertEqual((t.loc["REBOUNDS", "UNITS"], t.loc["REBOUNDS", "ROI_%"]), (1.2, 120.0))
        self.assertEqual(t.loc["POINTS", "UNITS"], round(100 / 110 - 1, 2))
        r = rv.recent(priced(self.ROWS), "GAME_DATE", "2026-11-18")
        tot = r.iloc[-1]
        self.assertEqual(tot["DAY"], "Last 2 days")
        self.assertEqual(tot["UNITS"], round(100 / 110 - 1 + 1.2 - 1, 2))
        self.assertEqual(tot["ROI_%"], round(100 * (100 / 110 - 1 + 1.2 - 1) / 5, 1))     # 4 staked on the 17th + 1 on the 16th

    def test_no_prices_at_all(self):
        c = rv.day_counts(priced([("2026-11-17", "Hit", "Over", None, None, "POINTS")]), "2026-11-17", "GAME_DATE")
        self.assertIsNone(c["units"])
        self.assertIsNone(c["roi_pct"])
        self.assertEqual(c["win_pct"], 100.0)

    def test_panel_shows_profit(self):
        st = MagicMock()
        st.session_state = {}
        st.columns.side_effect = lambda spec: [st] * (spec if isinstance(spec, int) else len(spec))
        st.selectbox.side_effect = lambda label, options, index=0, key=None, **k: options[index]
        rv.render_daily(st, priced(self.ROWS), "GAME_DATE", "2026-11-18")
        labels = [c[0][0] for c in st.metric.call_args_list]
        self.assertIn("Profit (1 unit per pick)", labels)
        win = st.metric.call_args_list[0][1]["delta"]
        self.assertIn("these prices needed", win)


class TestPlacedFilters(unittest.TestCase):
    def rows(self):
        base = {"GAME_DATE": "2026-11-17", "STATUS": "Graded", "STAT": "POINTS", "TIER_SHOWN": "", "FAV": "", "OVER_ODDS": -110, "UNDER_ODDS": -110}
        return pd.DataFrame([
            {**base, "LINE": 20.5, "ACTUAL": 25, "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Hit", "PLACED_KIND": "Solo", "PLACED_SIDE": "Under", "PLACED_ODDS": 120},
            {**base, "LINE": 10.5, "ACTUAL": 12, "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Hit", "PLACED_KIND": "Solo", "PLACED_SIDE": "Over", "PLACED_ODDS": -150},
            {**base, "LINE": 8.0, "ACTUAL": 8, "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Push", "PLACED_KIND": "Solo", "PLACED_SIDE": "Over", "PLACED_ODDS": -110},
            {**base, "LINE": 5.5, "ACTUAL": 3, "SHOWN_SIDE": "Under", "SHOWN_RESULT": "Hit", "PLACED_KIND": "Parlay leg", "PLACED_SIDE": "Under", "PLACED_ODDS": 100},
            {**base, "LINE": 4.5, "ACTUAL": 9, "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Hit", "PLACED_KIND": "", "PLACED_SIDE": "", "PLACED_ODDS": np.nan},
        ])

    def test_placed_bets_graded_on_your_side_at_your_price(self):
        c = rv.day_counts(self.rows(), "2026-11-17", "GAME_DATE", "Placed bets")
        self.assertEqual((c["hits"], c["misses"], c["pushes"]), (1, 1, 1))          # your Under lost even though the app's Over hit
        self.assertAlmostEqual(c["units"], -1 + 100 / 150)
        self.assertEqual(c["staked"], 3)

    def test_parlay_legs_win_pct_only(self):
        c = rv.day_counts(self.rows(), "2026-11-17", "GAME_DATE", "Placed parlay legs")
        self.assertEqual((c["hits"], c["misses"], c["win_pct"]), (1, 0, 100.0))
        self.assertIsNone(c["units"])

    def test_old_snapshots_without_placed_columns(self):
        d = self.rows().drop(columns=["PLACED_KIND", "PLACED_SIDE", "PLACED_ODDS"])
        self.assertIsNone(rv.day_counts(d, "2026-11-17", "GAME_DATE", "Placed bets")["win_pct"])
        self.assertIn("Placed bets", rv.FILTERS)


class TestBestPicksFilters(unittest.TestCase):
    def test_top10_and_both_graded_on_ranked_side(self):
        base = {"GAME_DATE": "2026-11-17", "STATUS": "Graded", "STAT": "POINTS", "TIER_SHOWN": "", "FAV": "", "SHOWN_SIDE": "Over", "SHOWN_RESULT": "Hit"}
        d = pd.DataFrame([
            {**base, "LINE": 20.5, "ACTUAL": 18, "OVER_ODDS": -110, "UNDER_ODDS": 120, "BP_RANK": 1, "BP_SIDE": "Under", "BP_BOTH": "Y"},
            {**base, "LINE": 10.5, "ACTUAL": 12, "OVER_ODDS": -150, "UNDER_ODDS": 110, "BP_RANK": 2, "BP_SIDE": "Over", "BP_BOTH": ""},
            {**base, "LINE": 5.5, "ACTUAL": 9, "OVER_ODDS": -110, "UNDER_ODDS": -110, "BP_RANK": 11, "BP_SIDE": "Under", "BP_BOTH": "Y"},
            {**base, "LINE": 4.5, "ACTUAL": 9, "OVER_ODDS": -110, "UNDER_ODDS": -110, "BP_RANK": np.nan, "BP_SIDE": "", "BP_BOTH": ""},
        ])
        top = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks top 10")
        self.assertEqual((top["hits"], top["misses"]), (2, 0))                     # rank 11 and untagged left out
        self.assertAlmostEqual(top["units"], 1.2 + 100 / 150)                      # Under at +120, Over at -150
        both = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks ✓ BOTH")
        self.assertEqual((both["hits"], both["misses"]), (1, 1))
        self.assertIsNone(rv.day_counts(d.drop(columns=["BP_RANK", "BP_SIDE", "BP_BOTH"]), "2026-11-17", "GAME_DATE", "Best Picks top 10")["win_pct"])
        d["BP_SHARP"] = ["", "Y", "Y", ""]
        sharp = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks 5/6+ & matchup")
        self.assertEqual((sharp["hits"], sharp["misses"]), (1, 1))                 # rank 11 counts here: the view has no top-N
        d["BP_EV"] = [np.nan, 4.0, -1.5, np.nan]
        plus = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks 5/6+ & matchup, +EV")
        minus = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks 5/6+ & matchup, negative EV")
        self.assertEqual(((plus["hits"], plus["misses"]), (minus["hits"], minus["misses"])), ((1, 0), (0, 1)))
        d["BP_PIN"] = ["Y", "", "", ""]
        d["BP_GAPSIDE"] = ["", "Under", "", "Over"]                                 # row 2: 12 vs 10.5 -> Under loses; row 4: 9 vs 4.5 -> Over wins
        agree = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks: Pinnacle agrees")
        gap = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Best Picks: Pinnacle line differs")
        self.assertEqual((agree["hits"], agree["misses"]), (1, 0))                  # graded on BP_SIDE (Under 20.5, actual 18)
        self.assertEqual((gap["hits"], gap["misses"]), (1, 1))
        self.assertAlmostEqual(gap["units"], 100 / 110 - 1)                         # Over at -110 won, Under at +110 lost
        self.assertIsNone(rv.day_counts(d.drop(columns=["BP_SHARP"]), "2026-11-17", "GAME_DATE", "Best Picks 5/6+ & matchup")["win_pct"])

    def test_pinnacle_agrees_split_by_gap(self):
        import verdict as _vd
        _vd.SPORT = "NBA"
        base = {"GAME_DATE": "2026-11-17", "STATUS": "Graded", "STAT": "POINTS", "TIER_SHOWN": "", "FAV": "", "SHOWN_SIDE": "Over",
                "LINE": 20.5, "OVER_ODDS": -110, "UNDER_ODDS": -110, "DK_P_SIDE": 50.0}
        d = pd.DataFrame([
            {**base, "PIN_FLAG": "Agrees", "PIN_P_SIDE": 52.0, "ACTUAL": 25, "SHOWN_RESULT": "Hit"},
            {**base, "PIN_FLAG": "Agrees", "PIN_P_SIDE": 52.5, "ACTUAL": 15, "SHOWN_RESULT": "Miss"},   # exactly 2.5: small side
            {**base, "PIN_FLAG": "Agrees", "PIN_P_SIDE": 56.0, "ACTUAL": 15, "SHOWN_RESULT": "Miss"},
            {**base, "PIN_FLAG": "Disagrees", "PIN_P_SIDE": 40.0, "ACTUAL": 25, "SHOWN_RESULT": "Hit"},
        ])
        small = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Pinnacle agrees, gap up to 2.5")
        big = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Pinnacle agrees, gap over 2.5")
        self.assertEqual(((small["hits"], small["misses"]), (big["hits"], big["misses"])), ((1, 1), (0, 1)))
        self.assertIsNone(rv.day_counts(d.drop(columns=["DK_P_SIDE"]), "2026-11-17", "GAME_DATE", "Pinnacle agrees, gap over 2.5")["win_pct"])
        self.assertIn("Pinnacle agrees, gap over 2.5", rv.FILTERS)
        d.loc[0, "OVER_ODDS"] = 120                                                   # the small-gap winner is now plus money
        rule = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Rule: Pinnacle agrees, gap ≤ 2.5, minus odds")
        self.assertEqual((rule["hits"], rule["misses"]), (0, 1))
        plus = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Plus-money picks")
        self.assertEqual((plus["hits"], plus["misses"]), (1, 0))
        d["P_OVER"], d["PM_OVER"] = 60.0, 50.0           # 10-pt raw model lean: NOT enough once calibrated (Dec 11 rule)
        self.assertIsNone(rv.day_counts(d, "2026-11-17", "GAME_DATE", "Verdict: STRONG BET only")["win_pct"])
        d["P_OVER"], d["PM_OVER"] = 99.0, 60.0           # the market itself makes the Over a +EV price: calibrated EV > 0
        d["OVER_ODDS"] = -110
        strong = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Verdict: STRONG BET only")
        self.assertEqual((strong["hits"], strong["misses"]), (1, 1))                   # both small-gap agrees picks at minus odds
        bet = rv.day_counts(d, "2026-11-17", "GAME_DATE", "Verdict: BET picks (current rule)")
        self.assertEqual((bet["hits"], bet["misses"]), (1, 1))                         # NBA has no plain BET: same as STRONG
        self.assertIsNone(rv.day_counts(d.drop(columns=["PIN_FLAG"]), "2026-11-17", "GAME_DATE", "Verdict: BET picks (current rule)")["win_pct"])



if __name__ == "__main__":
    unittest.main()


class TestPlusValueFilter(unittest.TestCase):
    def test_plus_money_beating_pinnacle(self):
        import prop_review as pr
        d = pd.DataFrame({"SHOWN_SIDE": ["Over", "Under", "Over", "Over"], "OVER_ODDS": [120, -130, -110, 140],
                          "UNDER_ODDS": [-150, 110, -110, -170], "PIN_EV": [2.0, 1.5, 3.0, 0.4], "STATUS": "Graded",
                          "SHOWN_RESULT": ["Hit", "Miss", "Hit", "Hit"]})
        self.assertEqual(list(pr._filter_picks(d, pr.PLUS_VALUE).index), [0, 1])
        self.assertIn(pr.PLUS_VALUE, pr.FILTERS)


class TestMatchupFilters(unittest.TestCase):
    def test_matchup_filters_use_saved_tough_rank(self):
        import prop_review as pr
        d = pd.DataFrame({"SHOWN_SIDE": ["Over", "Over", "Under", "Under", "Over"], "DEF_RANK": [25, 3, 2, 28, None],
                          "DEF_N": [30, 30, 30, 30, None], "OVER_ODDS": -110, "UNDER_ODDS": -110, "STATUS": "Graded"})
        self.assertEqual(list(pr._filter_picks(d, "Matchup: Over vs bottom-10 defense").index), [0])
        self.assertEqual(list(pr._filter_picks(d, "Matchup: Under vs top-5 defense").index), [2])
        self.assertEqual(list(pr._filter_picks(d, "Matchup ✅ fits the side").index), [0, 2])
        self.assertEqual(list(pr._filter_picks(d, "Matchup ⚠️ against the side").index), [1, 3])
        self.assertTrue(pr._filter_picks(d.drop(columns="DEF_RANK"), "Matchup ✅ fits the side").empty)
        for f in pr.MATCHUP_FILTERS:
            self.assertIn(f, pr.FILTERS)
