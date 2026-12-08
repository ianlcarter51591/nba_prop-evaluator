"""theme.py: the rust + cobalt palette, its config.toml twin, and the six-point row colors."""
import os
import unittest

import theme


def _lum(hexc: str) -> float:
    c = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class TestTheme(unittest.TestCase):
    def test_palette_in_css_and_config(self):
        for k in ("canvas", "cobalt", "rust", "text"):
            self.assertIn(theme.PALETTE[k], theme.CSS)
        self.assertIn('base = "light"', theme.CONFIG_TOML)
        self.assertIn(theme.PALETTE["cobalt"], theme.CONFIG_TOML)
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "config.toml")
        if os.path.exists(here):
            self.assertEqual(open(here).read(), theme.CONFIG_TOML)

    def test_text_contrast(self):
        P = theme.PALETTE
        for fg, bg in ((P["text"], P["canvas"]), (P["muted"], P["surface"]), (P["muted"], P["canvas"]), ("#FFFFFF", P["cobalt"]),
                       (P["rust"], P["surface"]), (P["cobalt_dark"], P["cobalt_tint"]), (P["text"], P["rust_tint"])):
            self.assertGreaterEqual(contrast(fg, bg), 4.5, (fg, bg))

    def test_six_point_row_colors(self):
        import six_point_core as core
        c = core.ROW_COLORS
        self.assertEqual((c[("SHARP", "OVER")], c[("LEAN", "OVER")], c[("SHARP", "UNDER")], c[("LEAN", "UNDER")]),
                         ("#f2c14e", "#15803d", "#b91c1c", "#fde68a"))           # gold, green, red, yellow
        self.assertEqual(len(set(c.values())), 4)
        for bg in c.values():
            self.assertGreaterEqual(contrast(core.ROW_TEXT[bg], bg), 4.5, bg)
        self.assertIn("gold = 6/6", core.LEGEND)


if __name__ == "__main__":
    unittest.main()
