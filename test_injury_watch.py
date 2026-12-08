"""injury_watch.py: who counts as out, the first-scan baseline per team, snapshot tagging, cache refresh, views and filters."""
import unittest

import numpy as np
import pandas as pd

import injury_watch as iw


def nba_res(listed, team="Hawks", eff=0.06):
    return {"injury": {"listed": listed, "team": team, "effect_pct": eff, "checked": True}}


STAR = {"name": "Trae Young", "status": "Out", "p_out": 1.0, "mpg": 34.0}
BENCH = {"name": "Deep Bench", "status": "Out", "p_out": 1.0, "mpg": 8.0}
GTD = {"name": "Maybe Guy", "status": "Questionable", "p_out": 0.5, "mpg": 30.0}


class TestKeyOut(unittest.TestCase):
    def test_regulars_only(self):
        self.assertEqual(iw.key_out(nba_res([STAR, BENCH, GTD])), ["Trae Young"])
        self.assertEqual(iw.key_out({}), [])

    def test_nfl_share_and_qb(self):
        res = {"inj": {"listed": [{"name": "WR1", "p_out": 1.0, "share": 24.0}, {"name": "WR5", "p_out": 1.0, "share": 3.0}],
                       "qb_flag": "QB1 OUT", "mult": 1.08, "checked": True}, "team": "DAL"}
        self.assertEqual(iw.key_out(res), ["QB1", "WR1"])
        self.assertAlmostEqual(iw.effect(res), 8.0)
        self.assertEqual(iw.team_of(res), "DAL")

    def test_effect_nba(self):
        self.assertAlmostEqual(iw.effect(nba_res([])), 6.0)
        self.assertIsNone(iw.effect({"injury": {}}))


class TestBaseline(unittest.TestCase):
    def test_new_since_first_scan_by_team(self):
        mem = {}
        first = iw.row_fields(mem, "2026-12-08", "Jalen Johnson", nba_res([]))
        self.assertEqual((first["INJ_BASE"], first["INJ_NEW"], first["INJ"]), ("-", "", ""))
        # a teammate's prop shows up for the first time AFTER the news: still flagged (baseline is the team's)
        later = iw.row_fields(mem, "2026-12-08", "Onyeka Okongwu", nba_res([STAR]))
        self.assertEqual(later["INJ_NEW"], "Trae Young")
        self.assertIn("🚑 Trae Young", later["INJ"])
        other = iw.row_fields(mem, "2026-12-08", "Jaylen Brown", nba_res([STAR], team="Celtics"))   # first Celtics scan: baseline
        self.assertEqual(other["INJ_NEW"], "")
        self.assertEqual(iw.row_fields(mem, "2026-12-09", "Jalen Johnson", nba_res([STAR]))["INJ_NEW"], "")   # new day, new baseline

    def test_unknown_team_falls_back_to_player(self):
        mem = {}
        iw.row_fields(mem, "d", "A", {"injury": {"listed": []}})
        self.assertEqual(iw.row_fields(mem, "d", "A", {"injury": {"listed": [STAR]}})["INJ_NEW"], "Trae Young")


class TestSnapshots(unittest.TestCase):
    def snaps(self):
        return pd.DataFrame({"SNAP_ID": ["s1", "s2"], "PLAYER": ["Onyeka Okongwu", "Jalen Johnson"], "STAT": ["Points", "Rebounds"],
                             "LINE": [12.5, 9.5], "STATUS": ["Pending", "Pending"], "TS_ET": ["2026-12-08 11:00"] * 2,
                             "GAME_DATE": ["2026-12-08"] * 2})

    def test_tag_keeps_base_and_unions_new(self):
        rows = pd.DataFrame({"PLAYER": ["Onyeka Okongwu"], "STAT": ["Points"], "LINE": [12.5], "INJ_TEAM": ["Hawks"], "INJ_BASE": ["-"],
                             "INJ_NEW": [""], "INJ_EFF": [0.0]})
        d = iw.tag(self.snaps(), rows)
        self.assertEqual((d.loc[0, "INJ_BASE"], d.loc[0, "INJ_TEAM"], d.loc[0, "INJ_NEW"]), ("-", "Hawks", ""))
        d = iw.tag(d, rows.assign(INJ_BASE="Someone", INJ_NEW="Trae Young", INJ_EFF=5.5))
        self.assertEqual((d.loc[0, "INJ_BASE"], d.loc[0, "INJ_NEW"], d.loc[0, "INJ_EFF"]), ("-", "Trae Young", 5.5))
        d = iw.tag(d, rows.assign(INJ_NEW=""))                      # never cleared later that day
        self.assertEqual(d.loc[0, "INJ_NEW"], "Trae Young")
        self.assertTrue(pd.isna(d.loc[1, "INJ_EFF"]) or d.loc[1, "INJ_NEW"] == "")

    def test_seed_restores_team_baseline(self):
        d = self.snaps().assign(INJ_TEAM=["Hawks", ""], INJ_BASE=["-", ""])
        mem = {}
        iw.seed(mem, d, "2026-12-08")
        self.assertEqual(mem, {"2026-12-08|team:hawks": []})
        self.assertEqual(iw.row_fields(mem, "2026-12-08", "X", nba_res([STAR]))["INJ_NEW"], "Trae Young")


class TestCacheRefresh(unittest.TestCase):
    def test_clears_only_on_change(self):
        ss = {"bp_cache": {"k": 1}}
        feed = pd.DataFrame({"NAME": ["A", "B"], "P_OUT": [1.0, 0.25]})
        self.assertFalse(iw.refresh_cache(ss, feed))                 # first look: remember, keep cache
        self.assertFalse(iw.refresh_cache(ss, feed))
        self.assertEqual(ss["bp_cache"], {"k": 1})
        self.assertTrue(iw.refresh_cache(ss, feed.assign(P_OUT=[1.0, 1.0])))   # B now out
        self.assertEqual(ss["bp_cache"], {})
        self.assertFalse(iw.refresh_cache(ss, pd.DataFrame()))       # feed down: don't wipe


class TestViews(unittest.TestCase):
    def test_best_picks_view_and_column(self):
        import best_picks
        base = {"POS": "C", "STAT": "Points", "SIDE": "Over", "ODDS": -110, "GAME": "BOS @ ATL", "P_MODEL": 56.0, "P_MARKET": 52.0,
                "EDGE_PP": 4.0, "EV_%": 3.0, "SIX": 5, "OPP": "BOS", "OPP_RANK": 10, "N_TEAMS": 30, "PIN": "Agrees"}
        rows = [{**base, "PLAYER": "A", "LINE": 12.5, "INJ_NEW": "Trae Young", "INJ": "🚑 Trae Young out since first scan", "INJ_EFF": 6.0},
                {**base, "PLAYER": "B", "LINE": 10.5, "INJ_NEW": "", "INJ": "", "INJ_EFF": 0.0}]
        v = best_picks.injury_new(rows)
        self.assertEqual(list(v["PLAYER"]), ["A"])
        shown = best_picks.display(best_picks.rank_picks(rows, min_edge=-1e9), 5, False, ("INJ_EFFECT",))
        self.assertIn("INJURY", shown.columns)
        self.assertEqual(shown.set_index("PICK").loc["A Over 12.5 Points", "INJ_EFFECT"], "+6.0% proj")
        self.assertIn(best_picks.VIEW_INJ, best_picks.VIEWS)

    def test_prop_review_filter(self):
        import prop_review
        d = pd.DataFrame({"INJ_NEW": ["Trae Young", "", np.nan]})
        self.assertEqual(list(prop_review._filter_picks(d, "🚑 Teammate newly out since first scan").index), [0])
        self.assertTrue(all(f in prop_review.FILTERS for f in prop_review.INJURY_FILTERS))


if __name__ == "__main__":
    unittest.main()
