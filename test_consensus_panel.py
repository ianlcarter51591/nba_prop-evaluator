"""📊 Other-books table, outlier note, fair odds; 🤝 Consensus Unders view and review filter."""
import unittest

import numpy as np
import pandas as pd

import best_picks as bp
import consensus
import prop_review as pr


def books() -> pd.DataFrame:
    return pd.DataFrame({"Book": ["fanduel", "betmgm", "pinnacle"], "Player": ["Egor Demin"] * 3, "Line": [11.5, 11.5, 11.5],
                         "Over": [-110, -112, -105], "Under": [-110, -108, -105]})


class TestPanel(unittest.TestCase):
    def test_table_and_note(self) -> None:
        t = consensus.book_table(books(), "Egor Demin", 10.5, -118, -102, stat="Points")
        self.assertEqual(t["Book"].iloc[0], "DraftKings (you bet here)")
        self.assertTrue(t["Book"].iloc[-1].startswith("Consensus (3 books"))
        self.assertEqual(set(t["Book"].iloc[1:-1]), {"FanDuel", "BetMGM", "Pinnacle"})
        at_dk = pd.to_numeric(t["Fair Over % at DK line"].iloc[1:-1])
        own = pd.to_numeric(t["Fair Over % (own line)"].iloc[1:-1])
        self.assertTrue((at_dk > own).all())                                   # Over 10.5 likelier than Over 11.5
        self.assertIn("LOWER", consensus.outlier_note(t, 10.5))                # DK 10.5 vs everyone 11.5: worse for an Under
        self.assertIn("HIGHER", consensus.outlier_note(t.assign(Line=[12.5, 11.5, 11.5, 11.5, 12.5]), 12.5))
        self.assertTrue(consensus.book_table(books(), "Nobody", 10.5, -110, -110).empty)

    def test_alt_lines_collapsed(self) -> None:
        b = pd.concat([books(), pd.DataFrame({"Book": ["bovada"] * 3, "Player": ["Egor Demin"] * 3, "Line": [10.5, 8.5, 13.5],
                                              "Over": [-115, -220, 200], "Under": [-115, 165, -275]})], ignore_index=True)
        t = consensus.book_table(b, "Egor Demin", 10.5, -112, -114, stat="Points")
        bov = t[t["Book"] == "Bovada"]
        self.assertEqual(len(bov), 1)
        self.assertEqual(float(bov["Line"].iloc[0]), 10.5)                     # the main line, not the ladder

    def test_fair_american(self) -> None:
        self.assertEqual(consensus.fair_american(0.5), -100)
        self.assertEqual(consensus.fair_american(0.6), -150)
        self.assertEqual(consensus.fair_american(0.4), 150)
        self.assertIsNone(consensus.fair_american(float("nan")))


class TestConsensusUnders(unittest.TestCase):
    def rows(self) -> list:
        base = {"POS": "G", "STAT": "Points", "LINE": 10.5, "GAME": "A @ B", "P_MODEL": 52.0, "P_MARKET": 51.0, "EDGE_PP": 1.0,
                "OPP_RANK": 5, "N_TEAMS": 30, "PIN": "", "CONS": "Agrees", "CONS_N": 6}
        return [dict(base, PLAYER="Good", SIDE="Under", ODDS=-120, SIX=5, CONS_GAP=2.5, **{"EV_%": -3.0}),
                dict(base, PLAYER="BigGap", SIDE="Under", ODDS=-120, SIX=5, CONS_GAP=7.0, **{"EV_%": -3.0}),
                dict(base, PLAYER="Over", SIDE="Over", ODDS=-120, SIX=6, CONS_GAP=2.5, **{"EV_%": -3.0}),
                dict(base, PLAYER="LowSix", SIDE="Under", ODDS=-120, SIX=3, CONS_GAP=2.5, **{"EV_%": -3.0}),
                dict(base, PLAYER="Juiced", SIDE="Under", ODDS=-175, SIX=5, CONS_GAP=2.5, **{"EV_%": -3.0}),
                dict(base, PLAYER="Good2", SIDE="Under", ODDS=-110, SIX=6, CONS_GAP=1.2, **{"EV_%": -1.0})]

    def test_view(self) -> None:
        v = bp.consensus_unders(self.rows())
        self.assertEqual(v["PLAYER"].tolist(), ["Good2", "Good"])                # cheapest first
        self.assertEqual(bp.VIEWS[1], bp.VIEW_CONS)

    def test_review_filter(self) -> None:
        d = pd.DataFrame({"SHOWN_SIDE": ["Under", "Under", "Over", "Under"], "TIER_SHOWN": ["LEAN", "SHARP", "SHARP", "LEAN"],
                          "OVER_ODDS": [-102, -102, -102, 135], "UNDER_ODDS": [-118, -118, -118, -175],
                          "CONS_P_OVER": [45.0, 30.0, 45.0, 30.0], "CONS_N": [5, 5, 5, 5]})
        f = pr._filter_picks(d, pr.CONS_UNDERS)
        self.assertEqual(f.index.tolist(), [0])                                 # gap ~+3: in; ~+18: out; Over: out; -175: out
        self.assertIn(pr.CONS_UNDERS, pr.ALL_TIME_GROUPS)
        self.assertIn(pr.CONS_UNDERS, pr.FILTERS)


if __name__ == "__main__":
    unittest.main()
