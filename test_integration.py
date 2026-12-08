"""Integration smoke test: imports app.py with stubbed streamlit/nba_api/plotly, runs a real
evaluation on synthetic data, and renders the Final Assessment. Run: python -m unittest -v test_integration"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

os.environ.setdefault("SNAPSHOT_PATH", os.path.join(tempfile.mkdtemp(), "snapshots.csv"))   # tests never write into the app folder


class FakeSt(types.ModuleType):
    """Recording stand-in for streamlit (the real package isn't installed in the test sandbox)."""

    def __init__(self) -> None:
        super().__init__("streamlit")
        self.calls: list = []
        self.session_state: dict = {}

    def cache_data(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(n)]

    def expander(self, *a, **k):
        self.calls.append(("expander", a, k))
        return MagicMock()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, a, k))


def load_app():
    sys.modules["streamlit"] = FakeSt()
    for name in ("plotly", "plotly.graph_objects", "nba_api", "nba_api.stats",
                 "nba_api.stats.static", "nba_api.stats.endpoints"):
        sys.modules[name] = MagicMock()
    sys.modules.pop("app", None)
    import app
    return app


def synthetic_logs(app, mean=28.0):
    rng = np.random.default_rng(1)
    rows = []
    for season, n, start in (("prior", 40, "2025-12-01"), ("current", 12, "2026-10-25")):
        for d in pd.date_range(start, periods=n, freq="2D"):
            row = {"DATE": d.strftime("%Y-%m-%d"), "OPPONENT": "vs. BOS", "MINUTES": 34.0 + rng.normal(0, 1), "SEASON": season}
            for col in app.STAT_COL.values():
                row[col] = max(0.0, mean + rng.normal(0, 4)) if col == "POINTS" else 5.0 + rng.normal(0, 1)
            rows.append(row)
    return pd.DataFrame(rows)


ALLOWED = lambda rank_value: pd.DataFrame(  # BOS softest when rank_value high
    {c: [rank_value] + [1.0] * 29 for c in ("POINTS", "REBOUNDS", "ASSISTS", "3-POINTERS MADE", "PTS + REB + AST",
                                          "STEALS", "BLOCKS", "PTS + AST", "PTS + REB", "REB + AST")}
    | {"G": [20] * 30}, index=["BOS"] + [f"T{i:02d}" for i in range(29)])

CLEAN_INJ = {"minutes_extra": 0.0, "usage_mult": 1.0, "table": [], "notes": [], "usg": 28.0, "team": "Dallas",
             "listed": [], "feed_ok": True, "checked": True, "self_status": ""}


class TestIntegration(unittest.TestCase):
    def run_eval(self, app, line=22.5, soft=True, spread=6.5, inj=None, opponent="Boston Celtics", over_odds=-120, under_odds=100):
        allowed = ALLOWED(1.15 if soft else 0.85)
        patches = [
            patch.object(app, "fetch_player_logs", return_value=(synthetic_logs(app), None)),
            patch.object(app, "load_team_scoring", return_value=pd.DataFrame()),
            patch.object(app, "opp_multiplier", return_value=(1.0, None)),
            patch.object(app, "load_team_game_dates", return_value=[]),
            patch.object(app, "load_team_abbr_meta", return_value=[("2", "Boston Celtics", "BOS")]),
            patch.object(app, "load_opp_allowed", return_value=allowed),
            patch.object(app, "load_opp_allowed_recent", return_value=allowed),
            patch.object(app, "injury_adjustment", return_value=inj or dict(CLEAN_INJ)),
            patch.object(app, "opp_position_detail", return_value=None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return app.evaluate_nba_prop("Test Player", "Points", line, over_odds, under_odds, opponent,
                                     date(2026, 11, 7), None, None, None, spread)

    def test_six_point_present_and_sharp_when_everything_lines_up(self):
        app = load_app()
        res = self.run_eval(app)
        self.assertNotIn("error", res)
        six = res["six_point"]
        self.assertEqual(six["best"], "Over")
        best = six["Over"]
        self.assertEqual(len(best["checks"]), 6)
        self.assertEqual([c["passed"] for c in best["checks"]][:2], [True, True])   # baby line, edge
        self.assertTrue(best["checks"][3]["passed"])                                 # BOS rank 1 of 30, recent too
        self.assertTrue(best["checks"][4]["passed"])
        self.assertTrue(best["checks"][5]["passed"])
        # implied chance: -120/+100 devig favors Over (>50%) -> full house
        self.assertEqual((best["score"], best["tier"]), (6, "SHARP"))
        self.assertEqual(set(six), {"Over", "Under", "best", "ev_side"})

    def test_downgrades(self):
        app = load_app()
        res = self.run_eval(app, spread=13.5)
        self.assertEqual(res["six_point"][res["six_point"]["best"]]["tier"], "LEAN")
        res = self.run_eval(app, spread=None)
        game = [c for c in res["six_point"]["Over"]["checks"] if c["key"] == "game_script"][0]
        self.assertFalse(game["verified"])
        res = self.run_eval(app, opponent=None)
        d = [c for c in res["six_point"]["Over"]["checks"] if c["key"] == "defensive_rank"][0]
        self.assertFalse(d["passed"])
        self.assertFalse(d["verified"])

    def test_injury_flag_fails_check_five(self):
        app = load_app()
        inj = dict(CLEAN_INJ, listed=[{"name": "Co-Star", "status": "OUT", "p_out": 1.0, "mpg": 31.0}], effect_pct=0.12)
        res = self.run_eval(app, inj=inj)
        over = [c for c in res["six_point"]["Over"]["checks"] if c["key"] == "injury"][0]
        under = [c for c in res["six_point"]["Under"]["checks"] if c["key"] == "injury"][0]
        self.assertTrue(over["passed"])                     # a co-star out gives this player a bigger role: fine for the Over
        self.assertIn("Co-Star", over["detail"])
        self.assertFalse(under["passed"])                   # ...and against the Under

    def test_tough_defense_fails_over_rank_check(self):
        app = load_app()
        res = self.run_eval(app, soft=False)
        d = [c for c in res["six_point"]["Over"]["checks"] if c["key"] == "defensive_rank"][0]
        self.assertFalse(d["passed"])

    def test_existing_fields_untouched(self):
        app = load_app()
        res = self.run_eval(app)
        for key in ("verdict", "best_side", "ev_pct", "context_checks", "sides", "opp_detail", "injury", "mean", "median"):
            self.assertIn(key, res)
        self.assertIn("recent_rank", res["opp_detail"])

    def test_render_final_assessment_writes_all_six_rows(self):
        app = load_app()
        res = self.run_eval(app)
        res["uid"] = "x"
        app.st.calls.clear()
        app.render_final_assessment(res)
        md = [c[1][0] for c in app.st.calls if c[0] == "markdown"]
        rows = [m for m in md if m[:1] in "✅❌⚪"]
        self.assertEqual(len(rows), 6)
        self.assertTrue(any("Final Assessment" in m for m in md))

    def test_fetch_game_spread_uses_event_endpoint_and_handles_errors(self):
        app = load_app()
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"bookmakers": [{"markets": [{"key": "spreads", "outcomes": [
            {"name": "A", "point": -4.5}, {"name": "B", "point": 4.5}]}]}]}
        with patch.object(app.requests, "get", return_value=ok) as g:
            self.assertEqual(app.fetch_game_spread("evt", "KEY"), (4.5, None))
            self.assertIn("/events/evt/odds", g.call_args[0][0])
            self.assertEqual(g.call_args.kwargs["params"]["markets"], "spreads")
        with patch.object(app.requests, "get", return_value=MagicMock(status_code=422)):
            spread, err = app.fetch_game_spread("evt", "KEY")
            self.assertIsNone(spread)
            self.assertIn("422", err)
        with patch.object(app.requests, "get", side_effect=RuntimeError("boom")):
            self.assertIsNone(app.fetch_game_spread("evt", "KEY")[0])


class TestFreeSpread(unittest.TestCase):
    """The game spread comes from ESPN (free); the Odds API (1 credit) is only a fallback. Credits left are tracked."""
    ESPN = {"events": [{"competitions": [{"competitors": [{"team": {"displayName": "Phoenix Suns"}}, {"team": {"displayName": "LA Clippers"}}],
                                          "odds": [{"details": "PHX -6.5", "spread": -6.5}]}]}]}
    ODDS = {"bookmakers": [{"markets": [{"key": "spreads", "outcomes": [{"name": "A", "point": -3.5}, {"name": "B", "point": 3.5}]}]}]}

    def router(self, espn=None, odds=None, espn_fails=False):
        urls = []
        def get(url, **kw):
            urls.append(url)
            if "espn.com" in url:
                if espn_fails:
                    raise RuntimeError("espn down")
                r = MagicMock(status_code=200)
                r.json.return_value = espn if espn is not None else {"events": []}
                return r
            r = MagicMock(status_code=200, headers={"x-requests-remaining": "431", "x-requests-last": "1"})
            r.json.return_value = odds
            return r
        return get, urls

    def test_espn_spread_costs_no_odds_api_credit(self):
        app = load_app()
        get, urls = self.router(espn=self.ESPN, odds=self.ODDS)
        with patch.object(app.requests, "get", side_effect=get):
            spread, err = app.fetch_game_spread("evt", "KEY", "Los Angeles Clippers", "Phoenix Suns", "2026-11-10")
        self.assertEqual((spread, err), (6.5, None))
        self.assertFalse(any("the-odds-api" in u for u in urls), urls)           # no credit spent
        self.assertTrue(urls[0].endswith("/basketball/nba/scoreboard"))

    def test_falls_back_to_the_odds_api_when_espn_has_no_line(self):
        app = load_app()
        for espn, fails in (({"events": []}, False), (self.ESPN, True)):          # no game listed / ESPN request fails
            get, urls = self.router(espn=espn, odds=self.ODDS, espn_fails=fails)
            with patch.object(app.requests, "get", side_effect=get):
                spread, err = app.fetch_game_spread("evt", "KEY", "Los Angeles Clippers", "Phoenix Suns", "2026-11-10")
            self.assertEqual((spread, err), (3.5, None))
            self.assertTrue(any("/events/evt/odds" in u for u in urls))

    def test_espn_game_without_a_betting_line_also_falls_back(self):
        app = load_app()
        no_line = {"events": [{"competitions": [{"competitors": [{"team": {"displayName": "Phoenix Suns"}}, {"team": {"displayName": "LA Clippers"}}]}]}]}
        get, urls = self.router(espn=no_line, odds=self.ODDS)
        with patch.object(app.requests, "get", side_effect=get):
            self.assertEqual(app.fetch_game_spread("evt", "KEY", "Los Angeles Clippers", "Phoenix Suns", "2026-11-10")[0], 3.5)

    def test_credits_left_are_recorded_from_odds_api_calls(self):
        import odds_credits
        odds_credits.CREDITS.update({"remaining": None, "used": None, "last": None})
        app = load_app()
        get, _ = self.router(espn={"events": []}, odds=self.ODDS)
        with patch.object(app.requests, "get", side_effect=get):
            app.fetch_game_spread("evt", "KEY", "Los Angeles Clippers", "Phoenix Suns", "2026-11-10")
        self.assertEqual(odds_credits.CREDITS["remaining"], 431.0)
        self.assertEqual(odds_credits.CREDITS["last"], 1.0)

    def test_out_of_credits_error_reads_in_plain_english(self):
        import odds_credits
        app = load_app()
        resp = MagicMock(status_code=401, text='{"message":"Usage quota has been reached.","error_code":"OUT_OF_USAGE_CREDITS"}', headers={})
        with patch.object(app.requests, "get", return_value=resp):
            events, err = app.list_nba_events("KEY")
        self.assertTrue(events.empty)
        self.assertIn("Out of Odds API credits", odds_credits.friendly_error(err))


class TestBoardScan(unittest.TestCase):
    """scan_board runs the real evaluation per player and add_six_point_column tags the odds table."""

    def setUp(self):
        self.app = load_app()
        allowed = ALLOWED(1.15)
        for target, kw in (("fetch_player_logs", dict(return_value=(synthetic_logs(self.app), None))),
                           ("load_team_scoring", dict(return_value=pd.DataFrame())),
                           ("opp_multiplier", dict(return_value=(1.0, None))),
                           ("load_team_game_dates", dict(return_value=[])),
                           ("load_team_abbr_meta", dict(return_value=[("2", "Boston Celtics", "BOS")])),
                           ("load_opp_allowed", dict(return_value=allowed)),
                           ("load_opp_allowed_recent", dict(return_value=allowed)),
                           ("injury_adjustment", dict(return_value=dict(CLEAN_INJ)))):
            p = patch.object(self.app, target, **kw)
            p.start()
            self.addCleanup(p.stop)
        teams = {"Clip Star": "LA Clippers", "Celtic Guy": "Boston Celtics", "Traded Guy": "Miami Heat", "Crash": None}
        p = patch.object(self.app, "player_team_name", side_effect=lambda n: teams.get(n))
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(self.app, "load_game_rosters", side_effect=RuntimeError("offline"))   # use the league-wide fallback
        p.start()
        self.addCleanup(p.stop)
        self.app.st.session_state.update({"n0_rate": 6, "n0_min": 6, "adj_inj": True, "adj_opp": True, "adj_absorb": 1.0,
                                         "adj_out": "", "adj_q": "", "adj_in": "", "b2b_effects": None})

    def summary(self):
        return pd.DataFrame({"Player": ["Celtic Guy", "Clip Star", "Traded Guy", "Crash", "No Odds"],
                             "Line": [22.5, 22.5, 22.5, 22.5, 22.5], "Over": [-120] * 4 + [float("nan")],
                             "Under": [100] * 5})

    def test_scan_scores_each_player_against_the_other_team(self):
        calls = []
        real = self.app.evaluate_nba_prop
        def spy(name, stat, line, over, under, opp, *rest, **kw):
            calls.append((name, opp, rest[-1]))
            return real(name, stat, line, over, under, opp, *rest, **kw)
        with patch.object(self.app, "evaluate_nba_prop", side_effect=spy):
            six = self.app.scan_board(self.summary(), "Points", ["Boston Celtics", "Los Angeles Clippers"], 6.5, date(2026, 11, 9))
        self.assertEqual(set(six), {"Celtic Guy", "Clip Star", "Traded Guy", "Crash", "No Odds"})
        self.assertEqual({(n, o) for n, o, _ in calls}, {("Celtic Guy", "Los Angeles Clippers"), ("Clip Star", "Boston Celtics")})
        self.assertTrue(all(sp_ == 6.5 for _, _, sp_ in calls))                  # the board's spread is passed through
        self.assertEqual((six["Clip Star"][six["Clip Star"]["best"]]["tier"]), "SHARP")
        celtic = six["Celtic Guy"][six["Celtic Guy"]["best"]]
        self.assertNotEqual(celtic["tier"], "SHARP")                              # opponent unresolvable -> defense unverified
        self.assertFalse([c for c in celtic["checks"] if c["key"] == "defensive_rank"][0]["verified"])
        self.assertIn("isn't on either team", six["Traded Guy"])                  # skipped players say why, never a bare dash
        self.assertIn("couldn't find his team", six["Crash"])
        self.assertEqual(six["No Odds"], "incomplete odds")

    def test_evaluation_error_becomes_a_dash(self):
        with patch.object(self.app, "evaluate_nba_prop", return_value={"error": "no logs"}):
            six = self.app.scan_board(self.summary(), "Points", ["Boston Celtics", "Los Angeles Clippers"], None, None)
        self.assertEqual((six["Clip Star"], six["Celtic Guy"]), ("error: no logs", "error: no logs"))
        self.assertTrue(all(isinstance(v, str) for v in six.values()))
        with patch.object(self.app, "evaluate_nba_prop", side_effect=RuntimeError("boom")):
            six = self.app.scan_board(self.summary(), "Points", ["Boston Celtics", "Los Angeles Clippers"], None, None)
        self.assertEqual(six["Clip Star"], "error: boom")

    def test_progress_bar_is_updated(self):
        bar = MagicMock()
        self.app.scan_board(self.summary(), "Points", ["Boston Celtics", "Los Angeles Clippers"], 6.5, None, bar)
        self.assertGreaterEqual(bar.progress.call_count, 3)
        self.assertEqual(bar.progress.call_args.args[0], 1.0)

    def test_tagged_table_puts_sharp_first(self):
        import six_point as sp
        six = self.app.scan_board(self.summary(), "Points", ["Boston Celtics", "Los Angeles Clippers"], 6.5, None)
        table = sp.add_six_point_column(self.summary(), six)
        self.assertEqual(table["Player"].iloc[0], "Clip Star")
        self.assertTrue(table[sp.TAG_COL].iloc[0].startswith("🔥 SHARP"))
        self.assertTrue(table[sp.TAG_COL].iloc[-1].startswith("—"))


class TestEvaluateMatchesScan(TestBoardScan):
    """Regression: the odds-table score and the Final Assessment must be the same number for the same prop."""
    TEAMS = ["Boston Celtics", "Los Angeles Clippers"]
    DAY = date(2026, 11, 9)

    def board(self, spread=6.5):
        ss = self.app.st.session_state
        ss.update({"board_teams": self.TEAMS, "board_spread": spread, "board_date": self.DAY})

    def best(self, six):
        return six[six["best"]]

    def test_default_form_gives_the_same_score_as_the_scan(self):
        """The bug: the form's opponent is 'None' by default, so Evaluate had no opponent/spread and scored lower."""
        self.board()
        scan = self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, self.DAY)
        for name in ("Clip Star", "Celtic Guy"):
            form = self.app.run_form_evaluation(name, "Points", 22.5, -120, 100, "None", date(2026, 11, 1))["six_point"]
            if scan[name] is None:
                continue
            self.assertEqual(self.best(form)["score"], self.best(scan[name])["score"], name)
            self.assertEqual(form, scan[name], name)                      # every check identical, not just the total

    def test_picking_the_same_opponent_by_hand_gives_the_same_score(self):
        self.board()
        scan = self.app.scan_board(self.summary().head(2), "Points", self.TEAMS, 6.5, self.DAY)["Clip Star"]
        by_hand = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", date(2026, 11, 1))["six_point"]
        self.assertEqual(by_hand, scan)

    def test_without_a_selected_game_nothing_is_invented(self):
        ss = self.app.st.session_state
        ss.update({"board_teams": [], "board_spread": None, "board_date": None})
        res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "None", self.DAY)
        self.assertIsNone(res["context"]["opponent"])
        checks = {c["key"]: c for c in res["six_point"]["Over"]["checks"]}
        self.assertFalse(checks["defensive_rank"]["verified"])
        self.assertFalse(checks["game_script"]["verified"])

    def test_resolve_context_rules(self):
        rc = self.app.resolve_context
        day, other = self.DAY, date(2026, 11, 1)
        c = rc("Clip Star", "None", other, self.TEAMS, 6.5, day)                 # inferred from the game
        self.assertEqual((c["opponent"], c["spread"], c["game_date"], c["from_game"]), ("Boston Celtics", 6.5, day, True))
        c = rc("Clip Star", "Boston Celtics", other, self.TEAMS, 6.5, day)       # explicit, in the game
        self.assertEqual((c["opponent"], c["spread"], c["game_date"], c["from_game"]), ("Boston Celtics", 6.5, day, False))
        c = rc("Clip Star", "Denver Nuggets", other, self.TEAMS, 6.5, day)       # explicit, a different game: no borrowed spread/date
        self.assertEqual((c["opponent"], c["spread"], c["game_date"]), ("Denver Nuggets", None, other))
        c = rc("Traded Guy", "None", other, self.TEAMS, 6.5, day)                # player not in the game
        self.assertEqual((c["opponent"], c["spread"], c["game_date"]), (None, None, other))
        c = rc("Clip Star", "", other, [], None, None)                           # no game selected
        self.assertEqual((c["opponent"], c["spread"], c["game_date"]), (None, None, other))

    def test_auto_opponent_option(self):
        """The default 'Auto' choice picks each player's opponent from the selected game (same as 'None' did); 'None' stays inferred too."""
        rc, day, other = self.app.resolve_context, self.DAY, date(2026, 11, 1)
        for choice in (self.app.AUTO_OPP, None):
            c = rc("Clip Star", choice, other, self.TEAMS, 6.5, day)
            self.assertEqual((c["opponent"], c["spread"], c["from_game"]), ("Boston Celtics", 6.5, True))
        c = rc("Celtic Guy", self.app.AUTO_OPP, other, self.TEAMS, 6.5, day)      # the other side of the same game gets the other team
        self.assertNotEqual(c["opponent"], "Boston Celtics")
        self.assertEqual(self.app._opp_options(self.TEAMS)[:2], [self.app.AUTO_OPP, "None"])
        self.board()
        res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, self.app.AUTO_OPP, day)
        self.assertEqual(res["context"]["opponent"], "Boston Celtics")

    def test_odds_table_number_equals_the_final_assessment_number(self):
        """The reported glitch: table said 4/6 while the Final Assessment said 3/6 for the same prop."""
        import six_point as sp
        self.board()
        scan = self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, self.DAY)
        table = sp.add_six_point_column(self.summary(), scan)
        for name in ("Clip Star", "Celtic Guy"):
            if scan[name] is None:
                continue
            tag = table.loc[table["Player"] == name, sp.TAG_COL].iloc[0]
            res = self.app.run_form_evaluation(name, "Points", 22.5, -120, 100, "None", date(2026, 11, 1))
            res["uid"] = "x"
            shown = []
            with patch.object(self.app, "_metric", side_effect=lambda col, label, value, tone="neutral": shown.append((label, value))):
                self.app.render_final_assessment(res)
            met = dict((l.split(" ·")[0], v) for l, v in shown)
            self.assertIn(met[next(k for k in met if k.startswith("CRITERIA FOR"))], tag, name)                 # e.g. "6/6" appears in "🔥 SHARP OVER 6/6"
            self.assertEqual(met["TIER"], self.best(scan[name])["tier"], name)

    def test_better_scoring_side_is_shown_even_if_it_is_not_the_ev_side(self):
        import six_point as sp
        six = sp.assess("POINTS", 24.5, 28.0, {"Over": 0.6, "Under": 0.4}, 3, 5, 30,
                        {"checked": True, "feed_ok": True, "self_status": "", "listed": []}, 5.0, "Under")
        self.assertEqual((six["ev_side"], six["best"]), ("Under", "Over"))
        res = {"six_point": six, "best_side": "Under 24.5", "ev_pct": 4.0, "sides": {"Over": {"ev_pct": -2.0}, "Under": {"ev_pct": 4.0}}}
        self.app.st.calls.clear()
        with patch.object(self.app, "_metric"):
            self.app.render_final_assessment(res)
        text = " ".join(str(c) for c in self.app.st.calls)
        self.assertIn("highest-EV side is Under, but Over meets more", text)
        self.assertIn("EV at this price is -2.0%", text)

    def test_final_assessment_says_what_it_was_scored_against(self):
        self.board()
        res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "None", self.DAY)
        res["uid"] = "x"
        self.app.st.calls.clear()
        self.app.render_final_assessment(res)
        text = " ".join(str(c) for c in self.app.st.calls)
        self.assertIn("Scored against: Boston Celtics (taken from the game selected in Step 2) · spread: 6.5", text)


class TestBestPicksCallbacks(TestEvaluateMatchesScan):
    """The Best Picks tab's NBA callbacks run the same evaluation as the board scan and build a ranked row."""

    def test_fetch_then_evaluate_gives_a_row_and_saves_a_snapshot(self):
        import best_picks
        import odds_credits
        odds_credits.BOARDS.clear()
        raw = pd.DataFrame([{"Player": "Clip Star", "Line": 22.5, "Price": p, "Outcome": o, "Book": b, "Link": ""}
                            for b, prices in (("draftkings", (-120, 100)), ("pinnacle", (-135, 115))) for o, p in zip(("Over", "Under"), prices)])
        calls = []
        for name, val in (("fetch_nba_prop_board", lambda ev, m, k, pin=False: (calls.append(ev), (raw, None))[1]), ("_secret", lambda n: "KEY"),
                          ("fetch_game_spread", lambda *a, **k: (6.5, None)), ("fetch_game_lines", lambda *a, **k: None)):
            p = patch.object(self.app, name, val)
            p.start()
            self.addCleanup(p.stop)
        game = pd.Series({"id": "e1", "label": "Boston Celtics @ Los Angeles Clippers", "away": self.TEAMS[0], "home": self.TEAMS[1], "day": self.DAY.isoformat()})
        summary = self.app._bp_fetch_board(game, "Points")
        self.assertEqual(list(summary["Player"]), ["Clip Star"])
        self.assertEqual(float(summary.iloc[0]["Over"]), -120)                       # DraftKings price, not Pinnacle's
        self.app._bp_fetch_board(game, "Points")
        self.assertEqual(len(calls), 1)                                              # second pull is the free cached board
        ss = self.app.st.session_state
        self.assertEqual((ss["board_teams"], ss["board_spread"], ss["board_date"]), (self.TEAMS, 6.5, self.DAY))
        row = self.app._bp_evaluate(game, "Points", "Clip Star", 22.5, -120, 100)
        self.assertIn("INJ_BASE", row)                                       # 🚑 injury watch ran (first scan = baseline)
        self.assertEqual(row.get("INJ_NEW"), "")
        self.assertEqual(row["PLAYER"], "Clip Star")
        self.assertIn(row["SIDE"], ("Over", "Under"))
        self.assertIn(row["PIN"], ("Agrees", "Disagrees", "Flat"))
        scan = self.app.scan_board(self.summary().head(2), "Points", self.TEAMS, 6.5, self.DAY)["Clip Star"]
        self.assertEqual(row["SIX"], scan[row["SIDE"]]["score"])                     # same six-point number as the board scan
        self.assertEqual(len(best_picks.rank_picks([row], 0.6, -100.0)), 1)
        self.assertIsNone(self.app._bp_evaluate(game, "Points", "Traded Guy", 22.5, -120, 100))     # not in this game
        ss["bp_games"] = pd.DataFrame([game])                                        # clicking a Best Picks row loads it into the Evaluate form
        ss["board_teams"] = ["Someone", "Else"]
        msg = self.app._bp_open({**row, "EVENT_ID": "e1", "LINE": 21.5})
        self.assertEqual((ss["player"], ss["stat"], ss["line"], ss["over"], ss["under"], ss["opp"]), ("Clip Star", "Points", 22.5, -120, 100, self.app.AUTO_OPP))
        self.assertTrue(ss["pending_eval"])
        self.assertEqual(ss["board_teams"], self.TEAMS)                             # the clicked game's context, so Auto finds the opponent
        self.assertIn("moved from 21.5", msg)
        self.assertEqual(len(calls), 1)                                              # used the cached board: no extra credit
        with self.assertRaises(RuntimeError):
            self.app._bp_open({**row, "EVENT_ID": "nope"})
        with self.assertRaises(RuntimeError):
            self.app._bp_open({**row, "PLAYER": "Traded Guy", "EVENT_ID": "e1"})


    def test_blend_info_comes_from_saved_snapshots(self):
        import prop_review as cal
        from test_prop_review import snaps
        ss = self.app.st.session_state
        ss["snapshots"] = snaps(0.15)
        info = self.app._blend_info()
        self.assertEqual(info["n"], 800)
        self.assertLess(info["w"], cal.W_PRIOR)
        ss["snapshots"] = pd.DataFrame()
        self.assertEqual(self.app._blend_info()["w"], cal.W_PRIOR)

    def test_board_pull_records_the_close_of_saved_props(self):
        import snapshots as sn
        ss = self.app.st.session_state
        row = {"SNAP_ID": "s1", "TS_ET": "2000-01-01 00:00", "GAME_DATE": "2099-01-01", "PLAYER": "Some Player", "STAT": "POINTS", "LINE": 22.5,
               "STATUS": "Pending", "SHOWN_SIDE": "Over", "OVER_ODDS": -110, "UNDER_ODDS": -110, "PM_OVER": 50.0, "PM_UNDER": 50.0}
        ss["snapshots"] = sn.normalize(pd.DataFrame([row]))
        b = pd.DataFrame({"Player": ["Some Player"], "Line": [22.5], "Over": [-140.0], "Under": [115.0]})
        with patch.object(self.app, "save_snapshots", lambda df, force=True: df):
            self.app._record_close(b, "Points", "2099-01-01", "2099-01-01T23:00:00Z", 0)
            self.assertEqual(float(ss["snapshots"].iloc[0]["CLOSE_OVER"]), -140.0)
            self.assertIn("CLOSE_TS", sn.normalize(ss["snapshots"]).columns)          # survives a save/load round trip
            self.app._record_close(b, "Points", "2099-01-01", "2000-01-01T00:00:00Z", 0)   # game already started: ignored
        self.app._record_close(None, "Points", "x", "y", None)                         # bad input never raises

    def test_clicking_saved_or_board_rows_loads_the_form(self):
        ss = self.app.st.session_state
        msg = self.app._open_snapshot_row({"PLAYER": "Clip Star", "STAT": "POINTS", "LINE": 22.5, "OVER_ODDS": -120.0, "UNDER_ODDS": 100.0,
                                           "OPPONENT": "Boston Celtics", "GAME_DATE": "2026-11-09"})
        self.assertIn("Loaded Clip Star Points 22.5", msg)
        self.assertNotIn("pending_eval", ss)                                         # queued, applied at the top of the next run
        self.app._apply_open_request()
        self.assertEqual((ss["player"], ss["stat"], ss["line"], ss["over"], ss["under"], ss["opp"], ss["game_date"]),
                         ("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", date(2026, 11, 9)))
        self.assertTrue(ss.pop("pending_eval"))
        ss["board_stat"], ss["board_date"] = "Rebounds", date(2026, 11, 10)
        self.app._open_board_row({"Player": "Celtic Guy", "Line": 7.5, "Over": -105, "Under": -115})
        self.app._apply_open_request()
        self.assertEqual((ss["player"], ss["stat"], ss["opp"], ss["game_date"]), ("Celtic Guy", "Rebounds", self.app.AUTO_OPP, date(2026, 11, 10)))
        with self.assertRaises(RuntimeError):
            self.app._open_snapshot_row({"PLAYER": "x", "STAT": "POINTS", "LINE": 1.5, "OVER_ODDS": None, "UNDER_ODDS": 100})
        with self.assertRaises(RuntimeError):
            self.app._queue_open("x", "Free Throws", 1.5, -110, -110)

    def test_an_older_best_picks_file_warns_instead_of_crashing(self):
        got = {}

        def old_render(st, *, stats, list_games):              # an older best_picks.render without the newer options
            got.update(stats=stats)
        warned = []
        with patch.object(self.app.st, "warning", lambda msg, *a, **k: warned.append(msg)):
            self.app._call_supported(old_render, "best_picks.py", st=self.app.st, stats=["Points"], list_games=None, open_pick=print, blend_info=None)
        self.assertEqual(got["stats"], ["Points"])
        self.assertIn("blend_info, open_pick", warned[0])
        self.assertIn("best_picks.py", warned[0])
        warned.clear()
        with patch.object(self.app.st, "warning", lambda msg, *a, **k: warned.append(msg)):
            self.app._call_supported(lambda st, **k: got.update(k), "x.py", st=None, a=1)     # **kwargs: everything passes, no warning
        self.assertEqual((got.get("a"), warned), (1, []))

class TestWholeTeamScoring(unittest.TestCase):
    """Regression: one failed ESPN roster call used to blank an ENTIRE team (cached for 6 hours), so one team's props were
    all dashes. Team lookup now uses just the two game rosters, retries, never caches a failure, and explains skips."""
    TEAMS = ["Los Angeles Clippers", "Phoenix Suns"]
    CLIPPERS = [("1", "Kris Dunn"), ("2", "Darius Garland"), ("3", "Brook Lopez")]
    SUNS = [("10", "Collin Gillespie"), ("11", "Oso Ighodaro")]

    def setUp(self):
        self.app = load_app()
        self.app.st.session_state.update({"n0_rate": 6, "n0_min": 6, "adj_inj": True, "adj_opp": True, "adj_absorb": 1.0,
                                          "adj_out": "", "adj_q": "", "adj_in": "", "b2b_effects": None})
        for target, kw in (("load_team_meta", dict(return_value=[("5", "LA Clippers"), ("21", "Phoenix Suns")])),
                           ("cached_player_id", dict(return_value=None)),
                           ("fetch_player_logs", dict(return_value=(synthetic_logs(self.app), None))),
                           ("load_team_scoring", dict(return_value=pd.DataFrame())),
                           ("opp_multiplier", dict(return_value=(1.0, None))),
                           ("load_team_game_dates", dict(return_value=[])),
                           ("load_team_abbr_meta", dict(return_value=[("5", "LA Clippers", "LAC"), ("21", "Phoenix Suns", "PHX")])),
                           ("load_opp_allowed", dict(return_value=ALLOWED(1.15))),
                           ("load_opp_allowed_recent", dict(return_value=ALLOWED(1.15))),
                           ("injury_adjustment", dict(return_value=dict(CLEAN_INJ))),
                           ("player_team_name", dict(return_value=None))):
            p = patch.object(self.app, target, **kw)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(self.app.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def summary(self):
        names = [n for _, n in self.CLIPPERS + self.SUNS]
        return pd.DataFrame({"Player": names, "Line": [22.5] * len(names), "Over": [-120] * len(names), "Under": [100] * len(names)})

    def roster_for(self, clippers_failures=0):
        calls = {"n": 0}
        def fake(tid):
            if tid == "5":
                calls["n"] += 1
                if calls["n"] <= clippers_failures:
                    raise RuntimeError("ESPN 503")
                return self.CLIPPERS
            return self.SUNS
        return fake

    def test_both_teams_are_scored_even_when_the_first_roster_call_fails(self):
        with patch.object(self.app, "_roster", side_effect=self.roster_for(clippers_failures=2)):     # fails twice, third try works
            six = self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, date(2026, 11, 10))
        for name in ("Kris Dunn", "Darius Garland", "Brook Lopez", "Collin Gillespie", "Oso Ighodaro"):
            self.assertIsInstance(six[name], dict, f"{name}: {six[name]}")
            self.assertEqual(len(six[name][six[name]["best"]]["checks"]), 6)

    def test_players_are_found_by_name_without_the_league_wide_roster(self):
        with patch.object(self.app, "_roster", side_effect=self.roster_for()), \
             patch.object(self.app, "load_all_rosters", side_effect=AssertionError("should not need all 30 rosters")):
            team, why = self.app.team_in_game("Darius Garland", self.TEAMS)
        self.assertEqual((team, why), ("Los Angeles Clippers", ""))

    def test_one_roster_down_for_good_still_scores_both_teams(self):
        """The Clippers' roster never loads: Suns players are found by name, everyone else on the board is placed on the Clippers."""
        with patch.object(self.app, "_roster", side_effect=self.roster_for(clippers_failures=99)):
            six = self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, date(2026, 11, 10))
            team, why = self.app.team_in_game("Kris Dunn", self.TEAMS)
        self.assertEqual((team, why), ("Los Angeles Clippers", ""))
        for name in ("Kris Dunn", "Darius Garland", "Brook Lopez", "Collin Gillespie", "Oso Ighodaro"):
            self.assertIsInstance(six[name], dict, f"{name}: {six[name]}")

    def test_both_rosters_down_gives_a_reason_not_a_silent_dash(self):
        with patch.object(self.app, "_roster", side_effect=RuntimeError("ESPN down")):
            six = self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, date(2026, 11, 10))
        for name in ("Kris Dunn", "Collin Gillespie"):
            self.assertTrue(isinstance(six[name], str) and "ESPN roster lookup failed" in six[name], f"{name}: {six[name]}")

    def test_failure_is_not_cached_and_later_scans_recover(self):
        app = self.app
        calls = []
        def flaky(tid):
            calls.append(tid)
            if len(calls) <= 3:
                raise RuntimeError("503")
            return [("1", "Someone")]
        with patch.object(app, "_roster", side_effect=flaky):
            with self.assertRaises(RuntimeError):
                app._cached_team_roster("5")                      # 3 attempts, all fail -> raises (st.cache_data never stores it)
            self.assertEqual(app._cached_team_roster("5"), [("1", "Someone")])
        self.assertEqual(len(calls), 4)

    def test_load_all_rosters_marks_a_failed_team_empty_without_losing_the_rest(self):
        with patch.object(self.app, "_roster", side_effect=self.roster_for(clippers_failures=99)):
            rosters = self.app.load_all_rosters()
        self.assertEqual(rosters["5"], [])
        self.assertEqual(rosters["21"], self.SUNS)

    def test_skip_reasons_are_specific(self):
        extra = pd.DataFrame({"Player": ["Nobody Known", "No Odds"], "Line": [22.5, 22.5], "Over": [-120, float("nan")], "Under": [100, 100]})
        with patch.object(self.app, "_roster", side_effect=self.roster_for()):
            six = self.app.scan_board(pd.concat([self.summary(), extra], ignore_index=True), "Points", self.TEAMS, 6.5, date(2026, 11, 10))
        self.assertIn("roster for this game", six["Nobody Known"])
        self.assertEqual(six["No Odds"], "incomplete odds")
        import six_point as sp
        self.assertTrue(sp.tag_text(six["Nobody Known"]).startswith("— "))             # the reason shows in the table


class TestStartupGuard(unittest.TestCase):
    """A missing or wrong six-point file shows its name on screen instead of Streamlit's redacted ImportError."""

    def load_with(self, hide=(), broken=None):
        st = FakeSt()
        def stop():
            raise RuntimeError("st.stop")
        st.stop = stop
        sys.modules["streamlit"] = st
        for name in ("plotly", "plotly.graph_objects", "nba_api", "nba_api.stats", "nba_api.stats.static", "nba_api.stats.endpoints"):
            sys.modules[name] = MagicMock()
        saved = {m: sys.modules.pop(m, None) for m in ("app", "six_point", "six_point_core")}
        for m in hide:
            sys.modules[m] = None                       # makes `import m` raise ModuleNotFoundError
        if broken:
            sys.modules["six_point"] = broken
        try:
            with self.assertRaises(RuntimeError):
                import app  # noqa: F401
        finally:
            for m in ("app", "six_point", "six_point_core"):
                sys.modules.pop(m, None)
            for m, v in saved.items():
                if v is not None:
                    sys.modules[m] = v
        return " ".join(str(c) for c in st.calls)

    def test_missing_core_is_named(self):
        text = self.load_with(hide=("six_point_core",))
        self.assertIn("six_point_core.py is missing from the app folder", text)
        self.assertIn("reboot", text)

    def test_nfl_file_saved_under_the_nba_name_is_called_out(self):
        import importlib
        real = importlib.import_module
        def patched(name, package=None):
            if name == "six_point":
                raise ModuleNotFoundError("No module named 'nfl_matchups'", name="nfl_matchups")
            return real(name, package)
        with patch.object(importlib, "import_module", patched):
            text = self.load_with()
        self.assertIn("six_point.py is the NFL version of the file (it needs nfl_matchups)", text)

    def test_old_six_point_is_reported_by_missing_names(self):
        import types
        old = types.ModuleType("six_point")                # an old file with none of the new functions
        text = self.load_with(broken=old)
        self.assertIn("six_point.py is an older or different version", text)
        self.assertIn("assess", text)

    def test_complete_files_start_normally(self):
        app = load_app()
        self.assertEqual(app._STARTUP_PROBLEMS, [])


class TestEasternLabels(unittest.TestCase):
    def test_label_is_eastern_and_game_date_is_unchanged(self):
        app = load_app()
        self.assertEqual(app.et_label("2026-11-11T00:40:00Z"), "2026-11-10 7:40 PM EST")      # the Bucks @ Knicks screenshot
        self.assertEqual(app.et_label("2026-07-10T23:40:00Z"), "2026-07-10 7:40 PM EDT")
        resp = MagicMock(status_code=200)
        resp.json.return_value = [{"id": "e1", "commence_time": "2026-11-11T00:40:00Z",
                                   "home_team": "New York Knicks", "away_team": "Milwaukee Bucks"}]
        with patch.object(app.requests, "get", return_value=resp):
            events, err = app.list_nba_events("key")
        self.assertIsNone(err)
        self.assertEqual(events["label"].iloc[0], "Milwaukee Bucks @ New York Knicks (2026-11-10 7:40 PM EST)")
        self.assertEqual(events["game_date"].iloc[0], "2026-11-10")                            # still the ET calendar day

    def test_unparseable_time_falls_back_to_the_raw_text(self):
        app = load_app()
        resp = MagicMock(status_code=200)
        resp.json.return_value = [{"id": "e1", "commence_time": "soon", "home_team": "A", "away_team": "B"}]
        with patch.object(app.requests, "get", return_value=resp):
            events, _ = app.list_nba_events("key")
        self.assertIn("soon", events["label"].iloc[0])


if __name__ == "__main__":
    unittest.main()


class TestSnapshotsInApp(TestBoardScan):
    """Every evaluation / scan saves a snapshot automatically; grading works against game logs; failures never break an evaluation."""
    TEAMS = ["Boston Celtics", "Los Angeles Clippers"]
    DAY = date(2026, 11, 9)

    def setUp(self):
        super().setUp()
        import os
        import tempfile
        import snapshots as sn
        self.sn = sn
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.object(sn, "SNAP_PATH", os.path.join(self.tmp.name, "snaps.csv"))
        p.start()
        self.addCleanup(p.stop)
        self.app.st.session_state.pop("snapshots", None)

    def snaps(self):
        return self.app.st.session_state["snapshots"]

    def test_evaluate_button_saves_a_snapshot_with_the_model_view(self):
        res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        s = self.snaps()
        self.assertEqual(len(s), 1)
        r = s.iloc[0]
        self.assertEqual((r["PLAYER"], r["STAT"], r["SOURCE"], r["OPPONENT"], r["STATUS"]), ("Clip Star", "Points", "evaluate", "Boston Celtics", "Pending"))
        self.assertAlmostEqual(r["PROJ_MIN"], res["proj_minutes"])
        self.assertAlmostEqual(r["MU"], res["mu"])
        self.assertAlmostEqual(r["P_OVER"], res["sides"]["Over"]["p_model"])
        self.assertEqual(r["SHOWN_SIDE"], res["six_point"]["best"])
        self.assertEqual(r["TIER_SHOWN"], res["six_point"][res["six_point"]["best"]]["tier"])

    def test_scan_saves_one_snapshot_per_scored_player(self):
        self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, self.DAY)
        s = self.snaps()
        self.assertEqual(set(s["PLAYER"]), {"Clip Star", "Celtic Guy"})      # unscorable players are not saved
        self.assertEqual(set(s["SOURCE"]), {"scan"})
        self.assertEqual(set(s["GAME_DATE"]), {"2026-11-09"})

    def test_scan_then_evaluate_replaces_instead_of_duplicating(self):
        self.app.scan_board(self.summary(), "Points", self.TEAMS, 6.5, self.DAY)
        self.app.st.session_state.update({"board_teams": self.TEAMS, "board_spread": 6.5, "board_date": self.DAY})
        self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "None", date(2026, 11, 1))
        s = self.snaps()
        self.assertEqual(len(s[s["PLAYER"] == "Clip Star"]), 1)
        self.assertEqual(s[s["PLAYER"] == "Clip Star"]["SOURCE"].iloc[0], "evaluate")

    def test_snapshot_is_written_to_disk_and_reloads(self):
        self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        self.assertEqual(len(self.sn.load()), 1)

    def test_a_snapshot_failure_never_breaks_the_evaluation(self):
        with patch.object(self.sn, "make_row", side_effect=RuntimeError("disk full")):
            res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        self.assertNotIn("error", res)

    def test_failed_evaluation_saves_nothing(self):
        with patch.object(self.app, "evaluate_nba_prop", return_value={"error": "no logs"}):
            self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        self.assertTrue(self.snaps().empty if "snapshots" in self.app.st.session_state else True)

    def test_grading_uses_the_apps_game_log_function(self):
        self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        played = pd.DataFrame({"DATE": ["2026-11-09"], "POINTS": [31.0], "MINUTES": [30.0]})
        with patch.object(self.app, "fetch_player_logs", return_value=(played, None)):
            g, n, _ = self.sn.grade(self.snaps(), self.app.fetch_player_logs, self.app.STAT_COL_BY_LABEL, "2026-11-10")
        self.assertEqual((n, g["ACTUAL"].iloc[0], g["STATUS"].iloc[0]), (1, 31.0, "Graded"))
        self.assertIn(g["SHOWN_RESULT"].iloc[0], ("Hit", "Miss"))

    def test_render_snapshots_runs_with_and_without_data(self):
        self.app.render_snapshots()                                        # empty state
        self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", self.DAY)
        self.app.render_snapshots()                                        # with a row


class TestSnapshotsMissingModule(TestBoardScan):
    def test_missing_module_warns_but_evaluation_still_works(self):
        import builtins
        real_import = builtins.__import__

        def fake(name, *a, **k):
            if name == "snapshots":
                raise ImportError("no snapshots")
            return real_import(name, *a, **k)
        with patch.object(builtins, "__import__", side_effect=fake):
            res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Boston Celtics", date(2026, 11, 9))
        self.assertNotIn("error", res)
        self.assertTrue(self.app.st.session_state.get("snap_missing"))


class TestNbaNewFeatures(TestBoardScan):
    """Vegas environment, game tags for parlays, permanent-storage merge and the new screens, on the real app code."""
    TEAMS = ["Boston Celtics", "Los Angeles Clippers"]          # away @ home
    DAY = date(2026, 11, 9)
    VEGAS = {"total": 230.0, "home_spread": -6.0, "home": "clippers", "away": "celtics"}

    def setUp(self):
        super().setUp()
        import cloud_store
        import snapshots as sn
        self.sn, self.cloud = sn, cloud_store
        cloud_store.configure("")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        scoring = pd.DataFrame({"PF": [1100.0, 1150.0], "PA": [1120.0, 1100.0], "GAMES": [10, 10]},
                               index=["LA Clippers", "Boston Celtics"])
        for obj, name, val in ((sn, "SNAP_PATH", os.path.join(self.tmp.name, "snaps.csv")),
                               (self.app, "LOG_PATH", os.path.join(self.tmp.name, "bets.csv")),
                               (self.app, "load_team_scoring", lambda: scoring)):
            p = patch.object(obj, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.app.st.session_state.pop("snapshots", None)
        self.app.st.session_state.update({"board_teams": self.TEAMS, "board_spread": 6.0, "board_date": self.DAY})

    def ev(self, vegas=True, lines="default"):
        ss = self.app.st.session_state
        ss["adj_vegas"] = vegas
        ss["board_vegas"] = self.VEGAS if lines == "default" else lines
        return self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "None", self.DAY)

    def test_vegas_replaces_the_season_index_with_the_expected_size(self):
        on, off = self.ev(True), self.ev(False)
        self.assertIsNone(off["vegas"])
        env = on["vegas"]
        self.assertEqual((env["kind"], env["team"]), ("team points", "clippers"))
        self.assertAlmostEqual(env["implied"], 118.0)                              # 230/2 + 6/2, home favorite
        self.assertAlmostEqual(env["baseline"], 110.0)
        self.assertAlmostEqual(env["mult"], 1 + 0.5 * (10 / 20) * (118 / 110 - 1))   # k 0.5, shrink 10/(10+10)
        self.assertAlmostEqual(on["opp_mult"] / off["opp_mult"], env["mult"] ** 0.5, places=6)   # blended 50/50 with the stat factor
        self.assertGreater(on["mu"], off["mu"])

    def test_no_line_or_no_favorite_or_wrong_game_degrades_safely(self):
        self.assertIsNone(self.ev(True, None)["vegas"])
        total_only = self.ev(True, {**self.VEGAS, "home_spread": None})["vegas"]
        self.assertEqual(total_only["kind"], "game total")
        self.assertAlmostEqual(total_only["ratio"], 230.0 / 222.0)
        self.assertIsNone(self.ev(True, {**self.VEGAS, "home": "heat", "away": "jazz"})["vegas"])

    def test_scan_and_evaluate_still_agree_with_vegas_on(self):
        self.app.st.session_state.update({"adj_vegas": True, "board_vegas": self.VEGAS})
        scan = self.app.scan_board(self.summary().head(2), "Points", self.TEAMS, 6.0, self.DAY)["Clip Star"]
        self.assertEqual(self.ev(True)["six_point"], scan)

    def test_manual_evaluation_outside_the_selected_game_gets_no_vegas(self):
        ss = self.app.st.session_state
        ss.update({"adj_vegas": True, "board_vegas": self.VEGAS})
        res = self.app.run_form_evaluation("Clip Star", "Points", 22.5, -120, 100, "Miami Heat", self.DAY)
        self.assertIsNone(res["vegas"])

    def test_snapshot_has_game_tag_total_and_market_probability(self):
        self.ev(True)
        r = self.app.st.session_state["snapshots"].iloc[0]
        self.assertEqual((r["GAME"], r["VEGAS_TOTAL"]), ("Boston Celtics @ Los Angeles Clippers", 230.0))
        self.assertTrue(np.isfinite(r["PM_OVER"]) and np.isfinite(r["PM_UNDER"]))
        import parlay
        legs = parlay.legs_from_snapshots(self.app.st.session_state["snapshots"])
        self.assertEqual((len(legs), set(legs["GAME"])), (2, {"Boston Celtics @ Los Angeles Clippers"}))

    def test_fetch_game_lines_reads_espn_total_and_favorite(self):
        payload = {"events": [{"competitions": [{"odds": [{"overUnder": 228.5, "details": "LAC -4.5"}], "competitors": [
            {"homeAway": "home", "team": {"displayName": "LA Clippers", "abbreviation": "LAC"}},
            {"homeAway": "away", "team": {"displayName": "Boston Celtics", "abbreviation": "BOS"}}]}]}]}
        resp = MagicMock()
        resp.json.return_value = payload
        with patch.object(self.app.requests, "get", return_value=resp):
            got = self.app.fetch_game_lines("Boston Celtics", "Los Angeles Clippers", "2026-11-09")
        self.assertEqual((got["total"], got["home_spread"], got["home"], got["away"]), (228.5, -4.5, "clippers", "celtics"))
        with patch.object(self.app.requests, "get", side_effect=RuntimeError("down")):
            self.assertIsNone(self.app.fetch_game_lines("Boston Celtics", "Los Angeles Clippers", "2026-11-09"))

    def test_storage_merges_saved_copies_it_never_loaded(self):
        self.ev(False)
        mine = self.app.st.session_state["snapshots"]
        other = mine.copy()
        other["PLAYER"], other["SNAP_ID"] = "Someone Else", "zzzz9999"
        calls = []

        def fake_save(name, text, path=None, force=False):
            calls.append(name)
            return other.to_csv(index=False) if len(calls) == 1 else None
        with patch.object(self.cloud, "save_text", side_effect=fake_save):
            merged = self.app.save_snapshots(mine)
        self.assertEqual(set(merged["PLAYER"]), {"Clip Star", "Someone Else"})
        self.assertEqual(len(calls), 2)
        log = self.app.normalize_log(pd.DataFrame([{"ID": "aaaa1111", "PLAYER": "Mine", "STAT": "Points", "SIDE": "Over", "LINE": 20.5, "ODDS": -110, "STAKE": 1}]))
        saved = self.app.normalize_log(pd.DataFrame([{"ID": "bbbb2222", "PLAYER": "Saved Earlier", "STAT": "Points", "SIDE": "Over", "LINE": 9.5, "ODDS": -110, "STAKE": 1}]))
        calls.clear()
        with patch.object(self.cloud, "save_text", side_effect=lambda n, t, p=None, f=False: (calls.append(n), saved.to_csv(index=False) if len(calls) == 1 else None)[1]):
            self.app.save_log_file(log)
        self.assertEqual(set(self.app.st.session_state["bet_log"]["PLAYER"]), {"Mine", "Saved Earlier"})

    def test_bet_log_round_trips_through_storage(self):
        log = self.app.normalize_log(pd.DataFrame([{"ID": "aaaa1111", "PLAYER": "Mine", "STAT": "Points", "SIDE": "Over", "LINE": 20.5, "ODDS": -110, "STAKE": 1}]))
        self.app.save_log_file(log)
        self.assertEqual(self.app.read_log_file()["PLAYER"].tolist(), ["Mine"])

    def test_new_screens_render_without_error(self):
        self.app.st.spinner = self.app.st.expander = lambda *a, **k: MagicMock()
        self.ev(True)
        self.app.render_snapshots()
        import shared_ui
        shared_ui.render_parlay(self.app.st, self.app.st.session_state["snapshots"])
        shared_ui.render_storage_status(self.app.st)


class TestStartupGuardNewFiles(TestStartupGuard):
    def test_each_new_file_is_named_when_missing(self):
        for mod in ("cloud_store", "parlay", "validation", "vegas_env", "snapshots", "shared_ui"):
            saved = sys.modules.pop(mod, None)
            try:
                text = self.load_with(hide=(mod,))
            finally:
                sys.modules.pop(mod, None)
                if saved is not None:
                    sys.modules[mod] = saved
            self.assertIn(f"{mod}.py is missing from the app folder", text, mod)


class TestPositionPanel(unittest.TestCase):
    POS = {"abbr": "PG", "group": "G", "rank": 4, "n_teams": 30, "index": 1.05, "n": 210,
           "by_group": [{"GROUP": "G", "RANK": 4, "ALLOWED_VS_NORMAL_%": 5.0, "PLAYER_GAMES": 210}, {"GROUP": "F", "RANK": 20, "ALLOWED_VS_NORMAL_%": -2.0, "PLAYER_GAMES": 300}],
           "all_teams": [{"RANK": 1, "TEAM": "UTA", "ALLOWED_VS_NORMAL_%": 9.0, "PLAYER_GAMES": 200}]}

    def panel(self, pos):
        app = load_app()
        res = {"player_name": "Test Player", "opp_detail": {"abbr": "PHI", "rank": 11, "n_teams": 30, "factor": 1.02, "games": 48, "mult": 1.016,
                                                              "mult_old": 0.985, "mult_final": 1.001, "soft_avg": None, "tough_avg": None, "pos": pos}}
        shown = []
        with patch.object(app, "_metric", side_effect=lambda col, label, value, tone="neutral": shown.append((label, value))):
            app.render_matchup_injury(res, "Points")
        return app, shown

    def test_panel_shows_rank_against_the_players_position(self):
        app, shown = self.panel(self.POS)
        self.assertEqual(shown[0], ("PHI RANK VS GUARDS (POINTS, 1 = TOUGHEST)", "#27 of 30"))
        self.assertIn(("ALL-PLAYER RANK (1 = TOUGHEST)", "#20 of 30"), shown)
        text = " ".join(str(c) for c in app.st.calls)
        self.assertIn("Opponent vs this stat by position", text)
        self.assertIn("listed as **PG**", text)

    def test_panel_falls_back_to_all_player_rank_when_position_unknown(self):
        app, shown = self.panel(None)
        self.assertEqual(shown[0], ("PHI RANK (POINTS, 1 = TOUGHEST)", "#20 of 30"))
        self.assertIn("Position ranks unavailable", " ".join(str(c) for c in app.st.calls))

    def test_name_with_position_label(self):
        app = load_app()
        with patch.object(app, "_name_positions", return_value={app._pos_key("Nikola Jokić"): "C"}):
            self.assertEqual(app.with_pos("Nikola Jokic"), "Nikola Jokic (C)")
            self.assertEqual(app.with_pos("Unknown Guy"), "Unknown Guy")
        with patch.object(app, "_name_positions", side_effect=RuntimeError("down")):
            self.assertEqual(app.with_pos("Anyone"), "Anyone")


class TestGamelogDefense(unittest.TestCase):
    def test_ranks_labels_and_summary(self):
        app = load_app()
        gl = pd.DataFrame({"stat_value": [5.0, 9.0, 10.0], "season": ["current"] * 3, "x_label": ["d1<br>@ PHI", "d2<br>vs. NY", "d3<br>@ SA"],
                           "date": ["d1", "d2", "d3"], "matchup": ["@ PHI", "vs. NY", "@ SA"], "opp": ["PHI", "NYK", "SAS"]})
        pos = {"n_teams": 30, "all_teams": [{"TEAM": "PHI", "RANK": 30}, {"TEAM": "NYK", "RANK": 1}, {"TEAM": "SAS", "RANK": 15}]}
        out, note = app.gamelog_defense(gl, {"pos": pos}, 7.5)
        self.assertEqual(note, "")
        self.assertEqual(list(out["D_RANK"]), [1, 30, 16])
        self.assertEqual(list(out["TIER"]), ["Top 5 D", "Bottom 5 D", ""])
        self.assertTrue(out["x_label"].iloc[0].endswith("<br>D #1"))
        self.assertEqual(list(out["VS_LINE"]), ["Under", "Over", "Over"])
        _, note2 = app.gamelog_defense(gl, None, 7.5)
        self.assertIn("need", note2)


class TestTierSplits(unittest.TestCase):
    def test_splits_per36_and_hit_rate(self):
        app = load_app()
        pos = {"n_teams": 30, "rank": 30, "all_teams": [{"TEAM": "NYK", "RANK": 30}, {"TEAM": "PHI", "RANK": 1}, {"TEAM": "SAS", "RANK": 15}]}
        log = [{"opp": "NYK", "stat": 4.0, "minutes": 36.0}, {"opp": "NYK", "stat": 6.0, "minutes": 18.0},      # NYK -> #1 toughest
               {"opp": "PHI", "stat": 10.0, "minutes": 30.0}, {"opp": "PHI", "stat": 7.5, "minutes": 30.0},     # PHI -> #30 softest
               {"opp": "SAS", "stat": 8.0, "minutes": 32.0}, {"opp": "BOS", "stat": 20.0, "minutes": 40.0}]     # BOS unranked: left out
        t = app.tier_splits(log, pos, 7.5).set_index("TIER")
        self.assertEqual(list(t.index), ["Top 10 D", "Middle", "Bottom 10 D", "All games"])
        self.assertEqual(t.loc["Top 10 D", "GAMES"], 2)
        self.assertAlmostEqual(t.loc["Top 10 D", "PER_36"], round(36 * 10 / 54, 1))
        self.assertEqual(t.loc["Top 10 D", "HIT_%"], 0)
        self.assertEqual(t.loc["Bottom 10 D", "HIT_%"], 100)      # one Over, one push (not counted)
        self.assertEqual(t.loc["All games", "GAMES"], 5)
        self.assertTrue(app.tier_splits([], pos, 7.5).empty)
        self.assertEqual(list(app.tier_band(pd.Series([1.0, 25.0, None]), 30)), ["Top 10 D", "Bottom 10 D", ""])
