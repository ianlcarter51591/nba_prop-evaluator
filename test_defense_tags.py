"""defense_tags: ranks shown with 1 = toughest, tiers, matchup fit and tags."""
import unittest

import pandas as pd

import defense_tags as dt


class TestDefenseTags(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(list(dt.tough_rank(pd.Series([1, 30, 15]), pd.Series([30, 30, 30]))), [30, 1, 16])
        self.assertEqual(dt.one(1, 30), 30)
        self.assertIsNone(dt.one(None, 30))
        self.assertEqual(dt.shown_text("WAS", 24, 30), "WAS #7 of 30")

    def test_tiers_and_tags(self):
        side = pd.Series(["Over", "Under", "Under", "Over", "Over"])
        rank = pd.Series([1, 30, 2, 30, 15])                       # internal: 1 = softest
        n = pd.Series([30] * 5)
        stat = pd.Series(["Rebounds", "3-Pointers Made", "Assists", "Points", "Points"])
        self.assertEqual(list(dt.tags(side, rank, n, stat)),
                         ["✅ 🎯 Bottom 5 D vs REB", "✅ 🛡️ Top 5 D vs 3PM", "⚠️ 🎯 Bottom 5 D vs AST", "⚠️ 🛡️ Top 5 D vs PTS", ""])
        self.assertEqual(dt.tag_one("Under", 23, 30, "Rebounds"), "🛡️ Top 10 D vs REB")   # top 6-10: no fit mark for Unders
        self.assertEqual(dt.tag_one("Over", 8, 32, "Receptions"), "✅ 🎯 Bottom 10 D vs REC")

    def test_flip_table(self):
        t = dt.flip_table(pd.DataFrame({"RANK": [1, 2, 3], "TEAM": ["A", "B", "C"]}), n=3)
        self.assertEqual(list(t["TEAM"]), ["C", "B", "A"])
        self.assertEqual(list(t["RANK"]), [1, 2, 3])


    def test_snapshot_saves_tough_rank_and_tag(self):
        try:
            import snapshots as sn
            res = {"player_name": "A", "six_point": {"best": "Over"}, "opp_detail": {"rank": 11, "n_teams": 30, "pos": {"rank": 2, "n_teams": 30}}}
            row = sn.make_row(res, {}, "Rebounds", 8.5, -110, -110, "scan", "2026-12-04 19:00", "2026-12-04")
        except ImportError:                                    # NFL repo
            import nfl_snapshots as sn
            res = {"player_name": "A", "six_point": {"best": "Over"}, "matchup": {"rank": 2, "n_teams": 30}}
            row = sn.make_row(res, "Rebounds", 8.5, -110, -110, "scan", "2026-12-04 19:00", 2026)
        self.assertEqual((row["DEF_RANK"], row["DEF_N"], row["DEF_TAG"]), (29, 30, "✅ 🎯 Bottom 5 D vs REB"))
        self.assertIn("DEF_RANK", sn.normalize(pd.DataFrame([row])).columns)


    def test_ranks_for_past_opponents(self):
        board = [{"TEAM": "NYK", "RANK": 3}, {"TEAM": "PHI", "RANK": 28}]
        r = dt.ranks_for(pd.Series(["NYK", "phi", "BOS"]), board, 30)
        self.assertEqual(list(r[:2]), [28, 3])
        self.assertTrue(pd.isna(r.iloc[2]))
        self.assertTrue(dt.ranks_for(pd.Series(["NYK"]), None, 30).isna().all())


if __name__ == "__main__":
    unittest.main()
