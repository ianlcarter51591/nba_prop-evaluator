"""bet_rules.py: the Place Bet rules check, the saved reasons, and the on/off-board Prop Review filters."""
import unittest

import numpy as np
import pandas as pd

import bet_rules as br


def snaps(**over):
    base = {"SNAP_ID": ["a", "b", "c", "d", "e", "f", "g"], "PLAYER": list("ABCDEFG"), "STAT": ["Points"] * 5 + ["Assists", "Rebounds"],
            "GAME": ["BOS @ ATL"] * 3 + ["SAS @ MEM"] * 4, "TRK_VERDICT": ["⭐ STRONG BET", "✅ BET", "🚫 FADE", "⏸️ PASS", "", "✅ BET", "✅ BET"],
            "TRK_SIDE": ["Under", "Over", "Under", "Under", "", "Under", "Under"], "SHOWN_SIDE": ["Over"] * 7,
            "DEF_RANK": [np.nan] * 6 + [28.0], "DEF_N": [np.nan] * 6 + [30.0], "PLACED_KIND": [""] * 7, "PLACED_SIDE": [""] * 7,
            "PLACED_TS": [""] * 7, "PLACED_ODDS": [np.nan] * 7}
    base.update(over)
    return pd.DataFrame(base)


class TestCheck(unittest.TestCase):
    def test_on_board_bet_passes(self):
        self.assertEqual(br.check(snaps(), "a", "Under", -120, "2026-12-08"), [])
        self.assertEqual(br.summary([]), "OK")

    def test_off_board(self):
        self.assertTrue(any("FADE" in r for r in br.check(snaps(), "c", "Under", -110, "d")))
        self.assertTrue(any("Opposite side" in r for r in br.check(snaps(), "a", "Over", -110, "d")))
        self.assertTrue(any("No Best Picks verdict" in r for r in br.check(snaps(), "e", "Over", -110, "d")))

    def test_price_and_stat_rules(self):
        self.assertTrue(any("worse than -160" in r for r in br.check(snaps(), "a", "Under", -185, "d")))
        self.assertTrue(any("Plus money" in r for r in br.check(snaps(), "a", "Under", 112, "d")))
        self.assertTrue(any("Assists Under" in r for r in br.check(snaps(), "f", "Under", -120, "d")))
        self.assertTrue(any("⚠️ Matchup" in r for r in br.check(snaps(), "g", "Under", -120, "d")))   # Under vs #28 of 30

    def test_daily_and_game_limits(self):
        s = snaps(PLACED_KIND=["", "Solo", "Solo", "Solo", "Solo", "Solo", ""], PLACED_TS=["", *(["2026-12-08 18:00"] * 5), ""])
        r = br.check(s, "a", "Under", -120, "2026-12-08")
        self.assertTrue(any("bet #6 today" in x for x in r))
        self.assertTrue(any("Bet #3 in BOS @ ATL" in x for x in r))
        self.assertEqual(br.check(s, "a", "Under", -120, "2026-12-09"), [])          # yesterday's bets don't count

    def test_unknown_prop_is_not_blocked(self):
        self.assertEqual(br.check(snaps(), "zzz", "Over", -110, "d"), [])
        self.assertEqual(br.check(None, "a", "Over", -110, "d"), [])


class TestOnBoard(unittest.TestCase):
    def test_vectorised(self):
        s = snaps()
        on = br.on_board(s, pd.Series(["Under", "Over", "Under", "Under", "Over", "Over", "Under"]))
        self.assertEqual(on.tolist(), [True, True, False, False, False, False, True])

    def test_nfl_lean_counts(self):
        s = pd.DataFrame({"TRK_VERDICT": ["🟡 LEAN"], "TRK_SIDE": ["Under"], "SHOWN_SIDE": ["Over"]})
        self.assertTrue(br.on_board(s, pd.Series(["Under"])).iloc[0])

    def test_mark_placed_saves_rules(self):
        import favorites as fv
        d = fv.mark_placed(snaps(), "c", "Under", -110, "Solo", "2026-12-08 18:00", "Verdict is 🚫 FADE: not an app pick")
        self.assertEqual(d.loc[d["SNAP_ID"] == "c", "PLACED_RULES"].iloc[0], "Verdict is 🚫 FADE: not an app pick")
        self.assertEqual(fv.unmark_placed(d, "c").loc[2, "PLACED_RULES"], "")

    def test_prop_review_filters(self):
        import prop_review
        self.assertIn("Placed bets: on the board", prop_review.FILTERS)
        self.assertIn("Placed bets: off the board", prop_review.FILTERS)


if __name__ == "__main__":
    unittest.main()


class _St:
    """Minimal streamlit stand-in: chosen button keys return True; st.rerun records instead of stopping."""

    def __init__(self, press=()):
        self.press, self.session_state, self.calls = set(press), {}, []

    def button(self, label, key=None, **k):
        self.calls.append(("button", label, key))
        return key in self.press

    def columns(self, n):
        return [self, self] if n == 2 else [self] * n

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def rerun(self):
        self.calls.append(("rerun",))

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a))


class TestPlaceBetFlow(unittest.TestCase):
    def setUp(self):
        import shared_ui as ui
        import favorites as fv
        self._orig = (ui._apply_snapshots, fv.find_id)

    def tearDown(self):
        import shared_ui as ui
        import favorites as fv
        ui._apply_snapshots, fv.find_id = self._orig            # don't leak the stubs into other test files

    def run_ui(self, st, d, saved):
        import shared_ui as ui
        import favorites as fv
        fv.find_id = lambda snaps, p, s, l: "c"                      # the FADE prop
        ui._apply_snapshots = lambda st_, save, new: saved.append(new)
        ui.render_tracked_place_bet(st, d, lambda x: None, "C", "Points", 10.5, {"Over": -110.0, "Under": -110.0}, ("", ""), "Under")

    def test_off_board_asks_first_then_saves_reasons(self):
        import favorites as fv
        orig = fv.find_id
        try:
            d, saved = snaps(), []
            st = _St(press={"place_c_Under"})
            self.run_ui(st, d, saved)
            self.assertEqual(saved, [])                                   # not recorded yet
            self.assertIn("FADE", " ".join(st.session_state["place_pending"]["reasons"]))
            st2 = _St(press={"place_anyway_c_Under"})
            st2.session_state = st.session_state
            self.run_ui(st2, d, saved)
            self.assertEqual(len(saved), 1)
            row = saved[0][saved[0]["SNAP_ID"] == "c"].iloc[0]
            self.assertEqual((row["PLACED_SIDE"], row["PLACED_KIND"]), ("Under", "Solo"))
            self.assertIn("FADE", row["PLACED_RULES"])
            self.assertNotIn("place_pending", st2.session_state)
        finally:
            fv.find_id = orig

    def test_on_board_saves_ok_without_asking(self):
        import favorites as fv
        orig = fv.find_id
        try:
            d, saved = snaps(TRK_VERDICT=["⭐ STRONG BET", "✅ BET", "⭐ STRONG BET", "⏸️ PASS", "", "✅ BET", "✅ BET"]), []
            self.run_ui(_St(press={"place_c_Under"}), d, saved)
            self.assertEqual(saved[0][saved[0]["SNAP_ID"] == "c"].iloc[0]["PLACED_RULES"], "OK")
        finally:
            fv.find_id = orig
