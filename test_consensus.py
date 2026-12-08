"""consensus.py: multi-book fair price, the 10-book request, and the snapshot / review side columns."""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import consensus
import pin_check


def board(rows):
    return pd.DataFrame(rows, columns=["Player", "Line", "Price", "Outcome", "Book", "Link"])


BOARD = board([
    ["A Guard", 22.5, -115, "Over", "draftkings", ""], ["A Guard", 22.5, -105, "Under", "draftkings", ""],
    ["A Guard", 22.5, -125, "Over", "pinnacle", ""], ["A Guard", 22.5, 105, "Under", "pinnacle", ""],
    ["A Guard", 22.5, -130, "Over", "fanduel", ""], ["A Guard", 22.5, 100, "Under", "fanduel", ""],
    ["A Guard", 23.5, -105, "Over", "betmgm", ""], ["A Guard", 23.5, -115, "Under", "betmgm", ""],
    ["A Guard", 21.5, -150, "Over", "betmgm", ""], ["A Guard", 21.5, 120, "Under", "betmgm", ""],
    ["A Guard", 22.5, -120, "Over", "bovada", ""],                                     # one-sided: dropped
])


class TestConsensus(unittest.TestCase):
    def test_books_param_is_ten_keys_dk_first(self):
        self.assertEqual(len(consensus.CONSENSUS_BOOKS), 10)                         # 1 credit per market at The Odds API
        self.assertEqual(consensus.books_param(True).split(",")[:2], ["draftkings", "pinnacle"])
        self.assertEqual(consensus.books_param(False), "draftkings,pinnacle")

    def test_summarize_excludes_draftkings_and_one_sided(self):
        s = consensus.summarize(BOARD)
        self.assertNotIn("draftkings", set(s["Book"]))
        self.assertNotIn("bovada", set(s["Book"]))
        self.assertEqual(len(s), 4)                                                    # pinnacle, fanduel, betmgm x2 lines

    def test_fair_over_weights_and_conversion(self):
        s = consensus.summarize(BOARD)
        f = consensus.fair_over(s, "A Guard", 22.5, "Points")
        self.assertEqual(f["n"], 3)                                                    # betmgm counted once (closest line)
        pin = pin_check.novig_over(-125, 105)
        fd = pin_check.novig_over(-130, 100)
        self.assertGreater(f["p_over"], 0.5)
        lo, hi = sorted([pin, fd])
        self.assertTrue(0.45 < f["p_over"] < hi + 0.05)
        # Pinnacle alone, weight 2, same line: equals its own no-vig
        only = s[s["Book"] == "pinnacle"]
        self.assertAlmostEqual(consensus.fair_over(only, "A Guard", 22.5)["p_over"], pin, places=6)

    def test_logit_pool_math(self):
        rows = pd.DataFrame({"Book": ["pinnacle", "fanduel"], "Player": ["X", "X"], "Line": [10.5, 10.5], "Over": [-150, 100], "Under": [130, -120]})
        q1, q2 = pin_check.novig_over(-150, 130), pin_check.novig_over(100, -120)
        lg = lambda p: np.log(p / (1 - p))
        expect = 1 / (1 + np.exp(-(2 * lg(q1) + lg(q2)) / 3))
        self.assertAlmostEqual(consensus.fair_over(rows, "X", 10.5)["p_over"], expect, places=9)

    def test_assess_flags(self):
        s = consensus.summarize(BOARD)
        a = consensus.for_player(s, "A Guard", 22.5, -115, -105, "Over", "Points")
        self.assertEqual(a["FLAG"], "Agrees")
        self.assertGreater(a["CONS_GAP"], 1)
        b = consensus.for_player(s, "A Guard", 22.5, -115, -105, "Under", "Points")
        self.assertEqual(b["FLAG"], "Disagrees")
        self.assertAlmostEqual(a["CONS_P_SIDE"] + b["CONS_P_SIDE"], 100.0, places=6)
        none = consensus.for_player(s, "Nobody", 22.5, -115, -105, "Over")
        self.assertEqual((none["FLAG"], none["CONS_N"]), ("No books", 0))
        one = consensus.for_player(s[s["Book"] == "fanduel"], "A Guard", 22.5, -115, -105, "Over")
        self.assertEqual(one["FLAG"], "Few books")

    def test_side_columns_match_scalar(self):
        s = consensus.summarize(BOARD)
        a = consensus.for_player(s, "A Guard", 22.5, -115, -105, "Over", "Points")
        d = pd.DataFrame({"CONS_P_OVER": [a["CONS_P_OVER"]] * 2, "CONS_N": [3, 3], "OVER_ODDS": [-115, -115], "UNDER_ODDS": [-105, -105]})
        c = consensus.side_columns(d, pd.Series(["Over", "Under"]))
        self.assertEqual(list(c["CONS_FLAG"]), ["Agrees", "Disagrees"])
        self.assertAlmostEqual(c["CONS_GAP"].iloc[0], a["CONS_GAP"], places=6)
        self.assertAlmostEqual(c["CONS_EV"].iloc[0], a["CONS_EV"], places=6)
        empty = consensus.side_columns(pd.DataFrame({"CONS_P_OVER": [np.nan], "CONS_N": [np.nan], "OVER_ODDS": [-110], "UNDER_ODDS": [-110]}),
                                       pd.Series(["Over"]))
        self.assertEqual(empty["CONS_FLAG"].iloc[0], "")

    def test_split_keeps_other_books_out_of_dk(self):
        dk, pin = pin_check.split(BOARD, "Book")
        self.assertEqual(set(dk["Book"]), {"draftkings"})
        self.assertEqual(set(pin["Book"]), {"pinnacle"})


class TestConsensusViews(unittest.TestCase):
    def test_best_picks_text(self):
        import best_picks
        d = pd.DataFrame({"CONS": ["Agrees", "No books", ""], "CONS_N": [7, 0, np.nan], "CONS_GAP": [1.84, np.nan, np.nan]})
        self.assertEqual(list(best_picks.consensus_text(d)), ["Agrees · 7 books · +1.8 pts", "", ""])

    def test_prop_review_filters(self):
        import prop_review
        p_over = 100 * pin_check.novig_over(-125, 105)                  # market rates Over above DraftKings' -115/-105
        d = pd.DataFrame({"SHOWN_SIDE": ["Over", "Under", "Over"], "OVER_ODDS": [-115, -115, -115], "UNDER_ODDS": [-105, -105, -105],
                          "CONS_P_OVER": [p_over, p_over, p_over], "CONS_N": [4, 4, 2], "PIN_FLAG": ["Agrees", "", "Agrees"]})
        self.assertEqual(list(prop_review._filter_picks(d, "📊 Consensus agrees (3+ books)").index), [0])
        self.assertEqual(list(prop_review._filter_picks(d, "📊 Consensus disagrees (3+ books)").index), [1])
        self.assertEqual(list(prop_review._filter_picks(d, "📊 Consensus + Pinnacle both agree, minus odds").index), [0])
        self.assertTrue(all(f in prop_review.FILTERS for f in prop_review.CONSENSUS_FILTERS))


if __name__ == "__main__":
    unittest.main()
