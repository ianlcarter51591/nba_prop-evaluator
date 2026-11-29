"""Tests for pin_check.py (identical copy in the NBA and NFL apps)."""
import unittest

import pandas as pd

import pin_check as pc


class TestMath(unittest.TestCase):
    def test_novig(self):
        self.assertAlmostEqual(pc.novig_over(-110, -110), 0.5)
        self.assertAlmostEqual(pc.novig_over(-125, 105), (125 / 225) / (125 / 225 + 100 / 205))
        self.assertTrue(pd.isna(pc.novig_over(None, -110)))

    def test_split_by_book(self):
        b = pd.DataFrame({"Bookmaker": ["DraftKings", "Pinnacle", "DraftKings"], "Player": list("abc")})
        dk, pin = pc.split(b, "Bookmaker")
        self.assertEqual((len(dk), len(pin)), (2, 1))
        dk2, pin2 = pc.split(pd.DataFrame({"Player": ["a"]}), "Bookmaker")
        self.assertEqual((len(dk2), len(pin2)), (1, 0))

    def test_name_matching_ignores_accents_and_suffixes(self):
        self.assertEqual(pc.norm("Luka Dončić"), pc.norm("Luka Doncic"))
        self.assertEqual(pc.norm("Michael Porter Jr."), pc.norm("Michael Porter"))

    def test_cross_same_line(self):
        c = pc.cross(27.5, -110, -110, 27.5, -125, 105)
        self.assertEqual(c["STATUS"], "Same line")
        self.assertAlmostEqual(c["PIN_P_OVER"], 100 * (125 / 225) / (125 / 225 + 100 / 205))
        self.assertAlmostEqual(c["PIN_EV_OVER"], 100 * (c["PIN_P_OVER"] / 100 * (1 + 100 / 110) - 1))
        self.assertAlmostEqual(c["PIN_EV_UNDER"], 100 * ((1 - c["PIN_P_OVER"] / 100) * (1 + 100 / 110) - 1))

    def test_different_line_and_missing(self):
        self.assertEqual(pc.cross(27.5, -110, -110, 32.5, -110, -110)["STATUS"], "Different line")       # too far apart to convert
        self.assertEqual(pc.cross(27.5, -110, -110, None, None, None)["STATUS"], "No Pinnacle")
        self.assertIsNone(pc.cross(27.5, -110, -110, 32.5, -110, -110)["PIN_P_OVER"])


class TestAssess(unittest.TestCase):
    C = pc.cross(27.5, -110, -110, 27.5, -125, 105)         # Pinnacle leans Over

    def test_agree_disagree_flat(self):
        self.assertEqual(pc.assess("Over", self.C)["FLAG"], "Agrees")
        self.assertEqual(pc.assess("Under", self.C)["FLAG"], "Disagrees")
        self.assertEqual(pc.assess("Over", pc.cross(5, -110, -110, 5, -112, -108))["FLAG"], "Flat")     # within 1 point

    def test_yes_no_map_to_over_under(self):
        self.assertEqual(pc.assess("Yes", self.C)["FLAG"], "Agrees")
        self.assertEqual(pc.assess("No", self.C)["FLAG"], "Disagrees")

    def test_statuses_pass_through(self):
        self.assertEqual(pc.assess("Over", pc.cross(1, -110, -110, None, None, None))["FLAG"], "No Pinnacle")
        a = pc.assess("Over", pc.cross(1, -110, -110, 9, -110, -110))
        self.assertEqual(a["FLAG"], "Different line")
        self.assertIsNone(a["PIN_P_SIDE"])

    def test_for_player_and_table(self):
        pin = pd.DataFrame({"Player": ["Luka Doncic"], "Line": [27.5], "Over": [-125], "Under": [105]})
        self.assertEqual(pc.for_player(pin, "Luka Dončić", 27.5, -110, -110, "Over")["FLAG"], "Agrees")
        self.assertEqual(pc.for_player(pin, "Someone Else", 27.5, -110, -110, "Over")["FLAG"], "No Pinnacle")
        self.assertEqual(pc.for_player(None, "x", 1, -110, -110, "Over")["FLAG"], "No Pinnacle")
        s = pd.DataFrame({"Player": ["Luka Dončić", "B", "C"], "Line": [27.5, 5.0, 7.5], "Over": [-110] * 3, "Under": [-110] * 3})
        pin2 = pd.concat([pin, pd.DataFrame({"Player": ["C"], "Line": [12.5], "Over": [-110], "Under": [-110]})], ignore_index=True)
        t = pc.table(s, pin2)
        self.assertEqual(list(t["Pin Line"]), ["27.5 ⚠️ big gap: check news", "—", "12.5 (differs)"])
        self.assertEqual(t.loc[0, "Pin Over %"], "53.2")
        self.assertEqual(t.loc[1, "Pin EV Over"], "")


class TestBigGap(unittest.TestCase):
    def test_marked_in_table_and_assess(self):
        s = pd.DataFrame({"Player": ["A", "B"], "Line": [20.5, 20.5], "Over": [-110, -110], "Under": [-110, -110]})
        pin = pd.DataFrame({"Player": ["A", "B"], "Line": [20.5, 20.5], "Over": [-170, -120], "Under": [140, 100]})
        t = pc.table(s, pin)
        self.assertTrue(t.loc[0, "Pin Line"].endswith(pc.BIG_GAP_NOTE))                          # ~10 pts gap
        self.assertEqual(t.loc[1, "Pin Line"], "20.5")                                           # ~2 pts gap: no note
        big = pc.assess("Over", pc.cross(20.5, -110, -110, 20.5, -170, 140))["TEXT"]
        small = pc.assess("Over", pc.cross(20.5, -110, -110, 20.5, -120, 100))["TEXT"]
        self.assertIn("⚠️", big)
        self.assertNotIn("⚠️", small)


class TestConvertedLines(unittest.TestCase):
    def test_tatum_case_higher_pinnacle_line_leans_over(self):
        c = pc.cross(24.5, -123, -104, 25.5, -110, -110, "Points")
        self.assertEqual(c["STATUS"], "Converted line")
        self.assertGreater(c["PIN_P_OVER"], 50.0)                               # a point lower than Pinnacle's even line: Over more likely
        self.assertEqual(pc.assess("Under", c)["FLAG"], "Disagrees")
        self.assertEqual(pc.assess("Over", c)["FLAG"], "Agrees")
        self.assertIn("converted to DraftKings' 24.5", pc.assess("Under", c)["TEXT"])

    def test_normal_math(self):
        sigma = 0.30 * 25.5
        self.assertAlmostEqual(pc.convert_over(0.5, 25.5, 24.5, "Points"), pc._phi(1.0 / sigma), places=6)
        self.assertAlmostEqual(pc.convert_over(0.6, 20.0, 20.0, "Points"), 0.6, places=6)        # same line: unchanged

    def test_poisson_for_small_count_lines(self):
        lam = 1.6783469900166608                                                 # P(X > 1.5) = 0.5 for this mean
        self.assertAlmostEqual(pc._poisson_over(lam, 1.5), 0.5, places=6)
        self.assertAlmostEqual(pc.convert_over(0.5, 1.5, 2.5, "Assists"), pc._poisson_over(lam, 2.5), places=4)
        self.assertLess(pc.convert_over(0.5, 4.5, 5.5, "Receptions"), 0.5)

    def test_wider_dead_zone_and_limits(self):
        flat = pc.cross(24.5, -110, -110, 25.0, -110, -110, "Points")           # half a point: about 2.6 points of chance
        self.assertEqual(flat["STATUS"], "Converted line")
        self.assertTrue(pd.isna(pc.convert_over(0.5, 20.5, 25.5, "Points")))    # 5 points apart on a 20.5 line: not converted
        self.assertTrue(pd.isna(pc.convert_over(1.0, 20.5, 21.5, "Points")))
        self.assertEqual(pc.stat_cv("Receiving Yards"), 0.55)
        self.assertEqual(pc.stat_cv("Something New"), pc.DEFAULT_CV)

    def test_board_shows_conversion_and_short_numbers(self):
        s = pd.DataFrame({"Player": ["Jayson Tatum"], "Line": [24.5], "Over": [-123], "Under": [-104]})
        p = pd.DataFrame({"Player": ["Jayson Tatum"], "Line": [25.5], "Over": [-110], "Under": [-110]})
        t = pc.table(s, p, "Points")
        self.assertEqual(t.loc[0, "Pin Line"], "25.5 → 24.5 (converted) ⚠️ big gap: check news")
        self.assertRegex(t.loc[0, "Pin Over %"], r"^\d+\.\d$")
        self.assertEqual(pc.for_player(p, "Jayson Tatum", 24.5, -123, -104, "Under", stat="Points")["FLAG"], "Disagrees")


if __name__ == "__main__":
    unittest.main()
