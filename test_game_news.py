"""Tests for the NBA game_news module: parsing, stars, back-to-backs, thesis rules, caching and failures (no network)."""
import unittest
from datetime import datetime, timezone
from typing import Any, Dict, List

import game_news as gn

NOW = datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc)          # Thu 4:00 PM ET


def _team(abbr: str) -> Dict[str, Any]:
    return {"abbreviation": abbr, "id": f"{abbr}id"}


def _leaders(*names: str) -> List[Dict[str, Any]]:
    return [{"name": "points", "leaders": [{"athlete": {"displayName": n}} for n in names]}]


def _event(eid: str, away: str, home: str, date: str, state: str = "pre", odds: List[Dict[str, Any]] | None = None,
           away_leaders: List[Dict[str, Any]] | None = None, scores: tuple = (0, 0), detail: str = "") -> Dict[str, Any]:
    return {
        "id": eid, "date": date, "status": {"type": {"state": state, "shortDetail": detail}},
        "competitions": [{
            "competitors": [
                {"homeAway": "away", "team": _team(away), "score": str(scores[0]), "leaders": away_leaders or []},
                {"homeAway": "home", "team": _team(home), "score": str(scores[1])},
            ],
            "odds": odds or [],
        }],
    }


def _inj(name: str, pos: str, status: str, part: str = "Ankle") -> Dict[str, Any]:
    return {"status": status, "athlete": {"displayName": name, "position": {"abbreviation": pos}}, "details": {"type": part}}


def _art(title: str, desc: str = "", when: str = "2026-12-10T15:00Z") -> Dict[str, Any]:
    return {"headline": title, "description": desc, "published": when, "links": {"web": {"href": "https://espn.com/x"}}}


SUMMARY_IND_WAS = {
    "pickcenter": [{"details": "IND -4.5", "overUnder": 240.5}],
    "leaders": [{"team": {"abbreviation": "WAS"}, "leaders": [
        {"name": "assists", "leaders": [{"athlete": {"displayName": "Trae Young"}}]}]}],
    "injuries": [
        {"team": {"abbreviation": "IND"}, "injuries": [
            _inj("Tyrese Haliburton", "G", "Out", "Achilles"), _inj("Bench Guy", "F", "Out"),
            _inj("Another Guy", "C", "Doubtful"), _inj("Long Term", "G", "Out For Season"),
        ]},
        {"team": {"abbreviation": "WAS"}, "injuries": [_inj("Trae Young", "G", "Day-To-Day", "Knee")]},
    ],
    "news": {"articles": [_art("Carlisle says Pacers will lean on Siakam", "", "2026-12-10T14:00Z"),
                          _art("Stale preview", "", "2026-11-20T00:00Z")]},
}
TEAM_NEWS = {"INDid": {"articles": [_art("Pacers notebook", "", "2026-12-10T16:00Z")]},
             "WASid": {"articles": [_art("Young listed day-to-day", "", "2026-12-10T13:00Z")]}}


class FakeESPN:
    """Routes URLs to fixtures and counts calls."""

    def __init__(self, today: List[Dict[str, Any]], yesterday: List[Dict[str, Any]],
                 summaries: Dict[str, Dict[str, Any]], fail: set[str] | None = None) -> None:
        self.today, self.yesterday, self.summaries, self.fail, self.calls = today, yesterday, summaries, fail or set(), []

    def __call__(self, url: str) -> Dict[str, Any]:
        self.calls.append(url)
        if any(f in url for f in self.fail):
            raise RuntimeError("boom")
        if "scoreboard?dates=20261210" in url:
            return {"events": self.today}
        if "scoreboard?dates=20261209" in url:
            return {"events": self.yesterday}
        if "summary?event=" in url:
            return self.summaries.get(url.split("event=")[1], {})
        if "/news?team=" in url:
            return TEAM_NEWS.get(url.split("team=")[1].split("&")[0], {})
        return {}


TODAY = [
    _event("2", "DEN", "GSW", "2026-12-11T03:00Z", odds=[{"details": "GS -2", "overUnder": 228.5}]),
    _event("1", "IND", "WAS", "2026-12-11T00:00Z", away_leaders=_leaders("Tyrese Haliburton")),
    _event("3", "CLE", "MIA", "2026-12-10T23:30Z", state="in", scores=(55, 50), detail="Q3 4:21"),
    _event("4", "UTA", "LAL", "2026-12-10T19:00Z", state="post"),
]
YESTERDAY = [_event("9", "WAS", "NYK", "2026-12-10T00:00Z", state="post")]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._orig = gn.FETCH
        gn.clear()

    def tearDown(self) -> None:
        gn.FETCH = self._orig
        gn.clear()


class TestParsing(Base):
    def test_line_and_canon(self) -> None:
        ln = gn.parse_line([{"details": "GS -2", "overUnder": 228.5}], "DEN", "GSW")
        self.assertEqual((ln.favorite, ln.spread, ln.total), ("GSW", 2.0, 228.5))
        self.assertEqual(ln.implied("DEN", "GSW"), (113.25, 115.25))
        self.assertIsNone(gn.parse_line([{"details": "XYZ -3"}], "A", "B"))

    def test_injuries_stars_status_filter(self) -> None:
        stars = gn.parse_leaders([{"team": _team("IND"), "leaders": _leaders("Tyrese Haliburton")}])
        inj = gn.parse_injuries(SUMMARY_IND_WAS["injuries"], stars)
        self.assertEqual(inj["IND"][0].name, "Tyrese Haliburton")
        self.assertTrue(inj["IND"][0].star)
        self.assertNotIn("Long Term", [r.name for r in inj["IND"]])
        self.assertEqual(inj["WAS"][0].status, "Day-To-Day")
        self.assertEqual(inj["IND"][0].label(), "⭐ G Tyrese Haliburton (Out, achilles)")

    def test_tip_label_eastern(self) -> None:
        self.assertEqual(gn.tip_label("2026-12-11T00:00Z"), "7:00 PM ET")
        self.assertEqual(gn.tip_label("2026-12-11T03:30:00Z"), "10:30 PM ET")
        self.assertEqual(gn.tip_label(None), "")

    def test_teams_played(self) -> None:
        self.assertEqual(gn.teams_played({"events": YESTERDAY}), {"WAS", "NYK"})


class TestThesis(Base):
    def test_rules_fire(self) -> None:
        inj = {"IND": [gn.Injury("IND", "Tyrese Haliburton", "G", "Out", "", True),
                       gn.Injury("IND", "B", "F", "Out", ""), gn.Injury("IND", "C", "C", "Doubtful", "")],
               "WAS": [gn.Injury("WAS", "Trae Young", "G", "Day-To-Day", "", True)]}
        th = " | ".join(gn.build_thesis("IND", "WAS", gn.Line("IND", 11.5, 240.5), inj, ("WAS",)))
        self.assertIn("IND −11.5, O/U 240.5 → implied IND 126.0, WAS 114.5", th)
        self.assertIn("High total", th)
        self.assertIn("Blowout risk: IND starters", th)
        self.assertIn("IND without Tyrese Haliburton", th)
        self.assertIn("IND shorthanded (3 out)", th)
        self.assertIn("Trae Young day-to-day: game-time decision", th)
        self.assertIn("WAS is on a back-to-back", th)
        self.assertIn("Health edge: WAS", th)

    def test_low_total_and_both_b2b(self) -> None:
        th = " | ".join(gn.build_thesis("A", "B", gn.Line("", 0.0, 215.0), {}, ("A", "B")))
        self.assertIn("Pick'em, O/U 215", th)
        self.assertIn("Low total", th)
        self.assertIn("A and B are on a back-to-back", th)

    def test_short_line(self) -> None:
        inj = {"IND": [gn.Injury("IND", "Tyrese Haliburton", "G", "Out", "", True)],
               "WAS": [gn.Injury("WAS", "Trae Young", "G", "Questionable", "", True)]}
        self.assertEqual(gn.short_line("IND", "WAS", gn.Line("IND", 4.5, 240.5), inj, ("WAS",)),
                         "IND −4.5 · O/U 240.5 · 🚑 IND: Haliburton out · ❓ Young GTD · 😴 B2B WAS")
        self.assertEqual(gn.short_line("A", "B", None, {}), "")


class TestAssembly(Base):
    def test_end_to_end(self) -> None:
        gn.FETCH = FakeESPN(TODAY, YESTERDAY, {"1": SUMMARY_IND_WAS})
        notes = gn.game_notes(now=NOW)
        self.assertEqual(list(notes), ["CLE@MIA", "IND@WAS", "DEN@GSW"])     # live first, then tip order; final dropped
        n = notes["IND@WAS"]
        self.assertEqual(n.tip_et, "7:00 PM ET")
        self.assertEqual(n.b2b, ("WAS",))
        self.assertEqual(n.short, "IND −4.5 · O/U 240.5 · 🚑 IND: Haliburton out · ❓ Young GTD · 😴 B2B WAS")
        self.assertTrue(notes["IND@WAS"].injuries["WAS"][0].star)              # star from summary leaders
        titles = [h.title for h in n.headlines]
        self.assertEqual(titles[:2], ["Carlisle says Pacers will lean on Siakam", "Young listed day-to-day"])
        self.assertEqual(titles[2], "Pacers notebook")                          # non-key news after key news
        self.assertNotIn("Stale preview", titles)
        live = notes["CLE@MIA"]
        self.assertEqual((live.state, live.away_score, live.home_score, live.detail), ("in", 55, 50, "Q3 4:21"))
        self.assertEqual(notes["DEN@GSW"].short, "GSW −2 · O/U 228.5")

    def test_cache_and_clear(self) -> None:
        fake = FakeESPN(TODAY, YESTERDAY, {"1": SUMMARY_IND_WAS})
        gn.FETCH = fake
        gn.game_notes(now=NOW)
        n = len(fake.calls)
        gn.game_notes(now=NOW)
        self.assertEqual(len(fake.calls), n)
        gn.clear()
        gn.game_notes(now=NOW)
        self.assertEqual(len(fake.calls), 2 * n)

    def test_failed_fetch_not_cached(self) -> None:
        fake = FakeESPN(TODAY, YESTERDAY, {"1": SUMMARY_IND_WAS}, fail={"summary"})
        gn.FETCH = fake
        self.assertIsNone(gn.game_notes(now=NOW)["IND@WAS"].line)
        fake.fail = set()
        self.assertIsNotNone(gn.game_notes(now=NOW)["IND@WAS"].line)

    def test_failures_degrade(self) -> None:
        gn.FETCH = FakeESPN(TODAY, YESTERDAY, {"1": SUMMARY_IND_WAS}, fail={"summary", "news", "20261209"})
        n = gn.game_notes(now=NOW)["IND@WAS"]
        self.assertIsNone(n.line)
        self.assertEqual((n.headlines, n.b2b), ([], ()))
        gn.clear()
        gn.FETCH = FakeESPN([], [], {}, fail={"scoreboard"})
        self.assertEqual(gn.game_notes(now=NOW), {})


if __name__ == "__main__":
    unittest.main()
