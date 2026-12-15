"""👀 Observe mode: nothing blocked, the rules become tags; 🛡️ Strict still skips."""
import unittest

import numpy as np
import pandas as pd

import verdict


class FakeSt:
    def __init__(self, pick: str) -> None:
        self.session_state = {}
        self.pick = pick

    def radio(self, label, options, index=0, horizontal=False, key=None, help=None):
        self.session_state[key] = self.pick
        return self.pick


class TestObserve(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = verdict.MODE

    def tearDown(self) -> None:
        verdict.MODE = self.saved

    def test_default_is_observe(self) -> None:
        import importlib
        self.assertEqual(importlib.reload(verdict).MODE, "observe")

    def test_observe_blocks_nothing(self) -> None:
        verdict.MODE = "observe"
        for side, odds, vol in (("Over", -110, None), ("Under", -200, None), ("Under", -120, 60.0)):
            v = verdict.verdict(side, odds, None, None, volume_p_over=vol)
            self.assertEqual(v["level"], verdict.OBSERVE)
            self.assertIn("Strict mode would say", v["why"])
        self.assertIn("SKIP", verdict.verdict("Over", -110, None, None)["why"])

    def test_tags(self) -> None:
        self.assertIn("⛔ Over", verdict.tags("Over", -110))
        self.assertIn("💸", verdict.tags("Under", -175))
        self.assertIn("🎯 high 3PA", verdict.tags("Under", -120, 50.0))
        self.assertIn("🤝 books agree +2.5", verdict.tags("Under", -120, None, 2.5))
        self.assertIn("⚠️ books disagree", verdict.tags("Under", -120, None, -2.0))
        self.assertIn("📰 big gap", verdict.tags("Under", -120, None, 7.0))
        self.assertEqual(verdict.tags("Under", -120, 30.0, 0.3), "")
        col = verdict.tags_column(pd.Series(["Over", "Under"]), pd.Series([-110, -120]), cons_gap=pd.Series([np.nan, 2.0]))
        self.assertEqual(col.iloc[1], "🤝 books agree +2.0")

    def test_switch(self) -> None:
        strict = [k for k, v in verdict.MODE_CHOICES.items() if v == "cost"][0]
        self.assertEqual(verdict.render_mode_switch(FakeSt(strict)), "cost")
        self.assertEqual(verdict.verdict("Over", -110, None, None)["level"], verdict.SKIP)
        obs = [k for k, v in verdict.MODE_CHOICES.items() if v == "observe"][0]
        self.assertEqual(verdict.render_mode_switch(FakeSt(obs)), "observe")


if __name__ == "__main__":
    unittest.main()
