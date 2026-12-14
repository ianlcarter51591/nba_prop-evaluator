"""Dec 14 fix: last season's weight fades with ALL games played this season, not just the 10-game window."""
import unittest

import numpy as np

from test_integration import load_app


class TestPriorFade(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = load_app()

    def proj(self, n_season):
        cur_x, cur_m = np.full(10, 24.0), np.full(10, 32.0)          # this season: 0.75 pts/min
        pri_x, pri_m = np.full(60, 15.0), np.full(60, 30.0)          # last season: 0.50 pts/min
        return self.app.build_projection(cur_x, cur_m, pri_x, pri_m, n0_rate=6.0, n0_min=2.0, n_season=n_season)

    def test_share_falls_with_games_played(self) -> None:
        window = self.proj(None)
        self.assertAlmostEqual(window.share_rate, 6 / 16)              # old behaviour: capped at the 10-game window
        season = self.proj(30)
        self.assertAlmostEqual(season.share_rate, 6 / 36)
        self.assertGreater(season.mu, window.mu)                       # closer to this season's (higher) production
        self.assertEqual(season.n_current, 30)

    def test_never_below_window_and_no_current_games(self) -> None:
        self.assertAlmostEqual(self.proj(4).share_rate, 6 / 16)        # n_season smaller than the window: window wins
        p = self.app.build_projection(np.array([]), np.array([]), np.full(20, 15.0), np.full(20, 30.0), n_season=0)
        self.assertGreater(p.mu, 0)


if __name__ == "__main__":
    unittest.main()
