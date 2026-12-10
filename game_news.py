"""Pregame news notes for every NBA game today (ESPN public endpoints: no API key, no Odds API credits).

Logic (all thresholds are named constants below):
  1. Line     : favorite F lays s points, total T  ->  implied F = (T + s) / 2,  implied dog = (T - s) / 2.
  2. Script   : T <= LOW_TOTAL -> slow, defensive game;  T >= HIGH_TOTAL -> fast, high-scoring;
                s >= BLOWOUT_SPREAD -> blowout risk: favorite's starters may sit late, bench minutes rise.
  3. Injuries : Out / Doubtful / Questionable / Day-To-Day only.  A player is a STAR when ESPN lists him as a team
                leader (points, rebounds or assists).  Load = sum(STAR_WEIGHT or 1) * STATUS_WEIGHT.
                Star Out/Doubtful -> usage shifts to teammates;  star Questionable/Day-To-Day -> game-time decision.
  4. Rest     : a team that played yesterday (ET) is on a back-to-back.
  5. Headlines: the game's own articles first, then each team's news from the last NEWS_DAYS days.
                Coach quotes / starters / minutes / injury-status news rank first (keyword match), then newest first.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import requests

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ET = ZoneInfo("America/New_York")
CACHE_TTL_S = 600.0       # news/injuries refetch at most every 10 minutes
MAX_WORKERS = 8
NEWS_DAYS = 4
MAX_HEADLINES = 4
MAX_INJURIES_PER_TEAM = 5

LOW_TOTAL = 220.5
HIGH_TOTAL = 238.5
BLOWOUT_SPREAD = 10.0
HEALTH_EDGE = 3.0         # injury-load gap that earns a "health edge" line
SHORTHANDED = 3           # this many Out/Doubtful = shorthanded rotation
STAR_WEIGHT = 3.0

STATUS_WEIGHT: Dict[str, float] = {"out": 1.0, "doubtful": 0.8, "questionable": 0.5, "day-to-day": 0.4}
SURE_OUT = {"out", "doubtful"}
GAME_TIME = {"questionable", "day-to-day"}
_ABBR = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}
_KEY_WORDS = re.compile(
    r"\b(coach|said|says|plan|expects?|starter|start(s|ing)?|lineup|minutes|restriction|ruled out|out|"
    r"questionable|doubtful|probable|day-to-day|game-time|listed|return(s|ing)?|rest(ing)?|load management|practice)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Injury:
    """One player on the injury report."""

    team: str
    name: str
    pos: str
    status: str       # Out | Doubtful | Questionable | Day-To-Day
    detail: str       # body part / reason, may be empty
    star: bool = False

    @property
    def weight(self) -> float:
        """Impact weight = (STAR_WEIGHT if team leader else 1) x status weight."""
        return (STAR_WEIGHT if self.star else 1.0) * STATUS_WEIGHT.get(self.status.lower(), 0.0)

    def label(self) -> str:
        """'⭐ G Tyrese Haliburton (Out, achilles)'."""
        extra = f", {self.detail.lower()}" if self.detail else ""
        return f"{'⭐ ' if self.star else ''}{self.pos} {self.name} ({self.status}{extra})".replace("  ", " ").strip()


@dataclass(frozen=True)
class Headline:
    """One news item."""

    title: str
    blurb: str
    url: str
    published: Optional[datetime]
    team: str         # '' = game article

    @property
    def is_key(self) -> bool:
        """Coach quote, starters/minutes or injury-status news."""
        return bool(_KEY_WORDS.search(f"{self.title} {self.blurb}"))


@dataclass(frozen=True)
class Line:
    """Market line from ESPN's odds feed."""

    favorite: str     # '' when pick'em
    spread: float     # points the favorite lays (>= 0)
    total: Optional[float]

    def implied(self, away: str, home: str) -> Optional[Tuple[float, float]]:
        """(away, home) implied team totals; None without a total."""
        if self.total is None:
            return None
        hi, lo = (self.total + self.spread) / 2.0, (self.total - self.spread) / 2.0
        return (hi, lo) if self.favorite == away else (lo, hi)


@dataclass(frozen=True)
class GameNote:
    """Everything the notes panel shows for one game."""

    event_id: str
    away: str
    home: str
    state: str                    # pre | in | post
    detail: str                   # ESPN short status ('7:00 PM EST', 'Q3 4:21', 'Final')
    away_score: int
    home_score: int
    tip_et: str
    line: Optional[Line]
    b2b: Tuple[str, ...] = ()
    injuries: Dict[str, List[Injury]] = field(default_factory=dict)
    headlines: List[Headline] = field(default_factory=list)
    thesis: List[str] = field(default_factory=list)
    short: str = ""

    @property
    def key(self) -> str:
        """'IND@WAS'."""
        return f"{self.away}@{self.home}"


# --------------------------------------------------------------------------- fetching

_cache: Dict[str, Tuple[float, Any]] = {}
_lock = threading.Lock()


def _http_json(url: str) -> Dict[str, Any]:
    """Plain GET -> JSON."""
    r = requests.get(url, timeout=8, headers={"User-Agent": "prop-evaluator"})
    r.raise_for_status()
    return r.json()


FETCH: Callable[[str], Dict[str, Any]] = _http_json   # tests swap this out


def _get(url: str) -> Dict[str, Any]:
    """Cached GET; {} on any failure so one bad game never breaks the panel (failures are not cached)."""
    now = time.monotonic()
    with _lock:
        hit = _cache.get(url)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[1]
    try:
        data = FETCH(url) or {}
    except Exception:
        return {}
    with _lock:
        _cache[url] = (now, data)
    return data


def clear() -> None:
    """Drop cached news so the next render refetches."""
    with _lock:
        _cache.clear()


# --------------------------------------------------------------------------- parsing

def canon(abbr: str) -> str:
    """ESPN abbreviation -> standard three-letter abbreviation."""
    a = str(abbr or "").upper()
    return _ABBR.get(a, a)


def _num(x: Any) -> Optional[float]:
    """Float or None."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _when(iso: Any) -> Optional[datetime]:
    """ESPN ISO timestamp ('2026-12-11T00:00Z') -> aware UTC datetime."""
    s = str(iso or "").strip().replace("Z", "+00:00")
    if not s:
        return None
    if re.match(r".*T\d\d:\d\d\+", s):
        s = s.replace("+", ":00+", 1)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def tip_label(iso: Any) -> str:
    """'7:00 PM ET'."""
    dt = _when(iso)
    return "" if dt is None else dt.astimezone(ET).strftime("%I:%M %p").lstrip("0") + " ET"


def parse_line(odds: List[Dict[str, Any]], away: str, home: str) -> Optional[Line]:
    """First usable entry of ESPN 'odds'/'pickcenter': details like 'BOS -6.5' or 'EVEN' plus overUnder."""
    for o in odds or []:
        details = str(o.get("details") or "").strip()
        total = _num(o.get("overUnder"))
        m = re.match(r"^([A-Za-z]{2,4})\s*([+-]?\d+(?:\.\d+)?)$", details)
        if m:
            team, pts = canon(m.group(1)), abs(float(m.group(2)))
            if team in (away, home):
                return Line(team, pts, total)
        if details.upper() in ("EVEN", "PK", "PICK"):
            return Line("", 0.0, total)
        if total is not None and not details:
            return Line("", 0.0, total)
    return None


def parse_leaders(blocks: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """ESPN 'leaders' (summary or scoreboard competitor) -> {team: {leader names}} for points/rebounds/assists."""
    out: Dict[str, Set[str]] = {}
    for blk in blocks or []:
        team = canon((blk.get("team") or {}).get("abbreviation", ""))
        names: Set[str] = set()
        for cat in blk.get("leaders") or []:
            if str(cat.get("name", "")).lower() not in ("points", "rebounds", "assists", "pointspergame",
                                                         "reboundspergame", "assistspergame"):
                continue
            for ldr in cat.get("leaders") or []:
                nm = str((ldr.get("athlete") or {}).get("displayName") or "").strip()
                if nm:
                    names.add(nm)
        if team:
            out.setdefault(team, set()).update(names)
    return out


def parse_injuries(blocks: List[Dict[str, Any]], stars: Dict[str, Set[str]]) -> Dict[str, List[Injury]]:
    """ESPN summary 'injuries' -> {team: [Injury]} with only Out/Doubtful/Questionable/Day-To-Day, heaviest first."""
    out: Dict[str, List[Injury]] = {}
    for blk in blocks or []:
        team = canon((blk.get("team") or {}).get("abbreviation", ""))
        rows: List[Injury] = []
        for it in blk.get("injuries") or []:
            status = str(it.get("status") or (it.get("type") or {}).get("description") or "").strip()
            status = "-".join(w.capitalize() for w in status.split("-")) if "-" in status else status.title()
            if status.lower() not in STATUS_WEIGHT:
                continue
            ath = it.get("athlete") or {}
            pos = str((ath.get("position") or {}).get("abbreviation") or "").upper()
            det = it.get("details") or {}
            detail = str(det.get("type") or det.get("detail") or "") if isinstance(det, dict) else ""
            name = str(ath.get("displayName") or ath.get("shortName") or "").strip()
            if name:
                rows.append(Injury(team, name, pos, status, detail, name in stars.get(team, set())))
        if team:
            out[team] = sorted(rows, key=lambda r: (-r.weight, r.name))
    return out


def parse_headlines(articles: List[Dict[str, Any]], team: str, since: Optional[datetime]) -> List[Headline]:
    """ESPN article list -> Headlines (optionally only those published after `since`)."""
    rows: List[Headline] = []
    for a in articles or []:
        title = str(a.get("headline") or a.get("title") or "").strip()
        if not title:
            continue
        pub = _when(a.get("published") or a.get("lastModified"))
        if since is not None and pub is not None and pub < since:
            continue
        url = str(((a.get("links") or {}).get("web") or {}).get("href") or "")
        rows.append(Headline(title, str(a.get("description") or "").strip(), url, pub, team))
    return rows


def rank_headlines(items: List[Headline], limit: int = MAX_HEADLINES) -> List[Headline]:
    """Dedupe by title; key news first, then newest."""
    seen: Set[str] = set()
    uniq: List[Headline] = []
    for h in items:
        k = h.title.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    floor = datetime(1970, 1, 1, tzinfo=timezone.utc)
    uniq.sort(key=lambda h: (not h.is_key, -(h.published or floor).timestamp()))
    return uniq[:limit]


def teams_played(scoreboard: Dict[str, Any]) -> Set[str]:
    """Every team on a scoreboard payload (used on yesterday's board for back-to-backs)."""
    out: Set[str] = set()
    for ev in scoreboard.get("events") or []:
        for c in ((ev.get("competitions") or [{}])[0]).get("competitors") or []:
            out.add(canon((c.get("team") or {}).get("abbreviation", "")))
    return out - {""}


# --------------------------------------------------------------------------- thesis

def build_thesis(away: str, home: str, line: Optional[Line], inj: Dict[str, List[Injury]],
                 b2b: Tuple[str, ...] = ()) -> List[str]:
    """Short, rule-based game thesis: line -> pace/script -> stars out -> game-time calls -> rest -> health edge."""
    out: List[str] = []
    if line is not None:
        imp = line.implied(away, home)
        tot = f", O/U {line.total:g}" if line.total is not None else ""
        head = f"{line.favorite} −{line.spread:g}{tot}" if line.favorite else f"Pick'em{tot}"
        if imp is not None:
            head += f" → implied {away} {imp[0]:.1f}, {home} {imp[1]:.1f}"
        out.append(head + ".")
        if line.total is not None and line.total <= LOW_TOTAL:
            out.append("Low total: slow, defensive game. Points and PRA Overs are harder.")
        elif line.total is not None and line.total >= HIGH_TOTAL:
            out.append("High total: fast, high-scoring game. Scoring and PRA Overs friendlier.")
        if line.favorite and line.spread >= BLOWOUT_SPREAD:
            out.append(f"Blowout risk: {line.favorite} starters may sit the 4th (their Overs carry minutes risk); "
                       "bench minutes up.")
    for team, opp in ((away, home), (home, away)):
        rows = inj.get(team, [])
        gone = [r for r in rows if r.status.lower() in SURE_OUT]
        stars_out = [r for r in gone if r.star]
        if stars_out:
            names = ", ".join(r.name for r in stars_out)
            out.append(f"{team} without {names}: usage shifts to teammates. {team} teammates' points/assists Overs gain.")
        if len(gone) >= SHORTHANDED:
            out.append(f"{team} shorthanded ({len(gone)} out): tight rotation, starters' minutes up.")
        gtd = [r for r in rows if r.star and r.status.lower() in GAME_TIME]
        for r in gtd:
            out.append(f"{r.name} {r.status.lower()}: game-time decision. Wait for the pre-tip report before betting "
                       f"{team} props.")
    if b2b:
        teams = " and ".join(b2b)
        verb = "are" if len(b2b) > 1 else "is"
        out.append(f"{teams} {verb} on a back-to-back: rest and minutes risk, tired legs (Unders lean).")
    load = {t: sum(r.weight for r in inj.get(t, [])) for t in (away, home)}
    gap = load[away] - load[home]
    if abs(gap) >= HEALTH_EDGE:
        healthy = home if gap > 0 else away
        out.append(f"Health edge: {healthy} (injury load {load[away]:.1f} {away} vs {load[home]:.1f} {home}).")
    return out


def short_line(away: str, home: str, line: Optional[Line], inj: Dict[str, List[Injury]],
               b2b: Tuple[str, ...] = ()) -> str:
    """One-line card caption: 'BOS −6.5 · O/U 228.5 · 🚑 IND: Haliburton out · 😴 B2B WAS'."""
    parts: List[str] = []
    if line is not None:
        if line.favorite:
            parts.append(f"{line.favorite} −{line.spread:g}")
        elif line.total is not None:
            parts.append("Pick'em")
        if line.total is not None:
            parts.append(f"O/U {line.total:g}")
    stars = [(t, r) for t in (away, home) for r in inj.get(t, []) if r.star and r.status.lower() in SURE_OUT]
    gtd = [(t, r) for t in (away, home) for r in inj.get(t, []) if r.star and r.status.lower() in GAME_TIME]
    if stars:
        parts.append("🚑 " + ", ".join(f"{t}: {r.name.split()[-1]} out" for t, r in stars[:2]))
    if gtd:
        parts.append("❓ " + ", ".join(f"{r.name.split()[-1]} GTD" for _, r in gtd[:2]))
    if b2b:
        parts.append("😴 B2B " + "/".join(b2b))
    return " · ".join(parts)


# --------------------------------------------------------------------------- assembly

def _note_for(ev: Dict[str, Any], now: datetime, played_yesterday: Set[str]) -> Optional[GameNote]:
    """Build one GameNote from a scoreboard event plus its summary and both teams' news."""
    comp = (ev.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if "home" not in sides or "away" not in sides:
        return None
    away = canon(sides["away"]["team"].get("abbreviation", ""))
    home = canon(sides["home"]["team"].get("abbreviation", ""))
    ids = {away: str(sides["away"]["team"].get("id", "")), home: str(sides["home"]["team"].get("id", ""))}
    event_id = str(ev.get("id", ""))
    status = (ev.get("status") or {}).get("type") or {}
    summ = _get(f"{ESPN}/summary?event={event_id}") if event_id else {}

    line = parse_line(summ.get("pickcenter") or [], away, home) or parse_line(comp.get("odds") or [], away, home)
    leader_blocks = list(summ.get("leaders") or [])
    for side in ("away", "home"):
        leader_blocks.append({"team": sides[side]["team"], "leaders": sides[side].get("leaders") or []})
    stars = parse_leaders(leader_blocks)
    inj = parse_injuries(summ.get("injuries") or [], stars)
    for t in (away, home):
        inj.setdefault(t, [])
    b2b = tuple(t for t in (away, home) if t in played_yesterday)

    since = now - timedelta(days=NEWS_DAYS)
    items = parse_headlines((summ.get("news") or {}).get("articles") or [], "", since)
    for t in (away, home):
        if ids[t]:
            items += parse_headlines(_get(f"{ESPN}/news?team={ids[t]}&limit=8").get("articles") or [], t, since)

    return GameNote(
        event_id=event_id, away=away, home=home, state=str(status.get("state", "pre")),
        detail=str(status.get("shortDetail", "")),
        away_score=int(_num(sides["away"].get("score")) or 0), home_score=int(_num(sides["home"].get("score")) or 0),
        tip_et=tip_label(ev.get("date")), line=line, b2b=b2b,
        injuries={t: inj[t][:MAX_INJURIES_PER_TEAM] for t in (away, home)},
        headlines=rank_headlines(items),
        thesis=build_thesis(away, home, line, inj, b2b),
        short=short_line(away, home, line, inj, b2b),
    )


def game_notes(include_final: bool = False, now: Optional[datetime] = None) -> Dict[str, GameNote]:
    """{'IND@WAS': GameNote} for every game on ESPN's NBA scoreboard today (ET); requests run in parallel."""
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(ET).date()
    board = _get(f"{ESPN}/scoreboard?dates={today:%Y%m%d}&limit=50")
    events = board.get("events") or []
    if not include_final:
        events = [e for e in events if ((e.get("status") or {}).get("type") or {}).get("state") != "post"]
    if not events:
        return {}
    yesterday = today - timedelta(days=1)
    played_yesterday = teams_played(_get(f"{ESPN}/scoreboard?dates={yesterday:%Y%m%d}&limit=50"))
    floor = datetime(1970, 1, 1, tzinfo=timezone.utc)
    events = sorted(events, key=lambda e: _when(e.get("date")) or floor)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        notes = list(pool.map(lambda e: _note_for(e, now, played_yesterday), events))
    order = {"in": 0, "pre": 1, "post": 2}
    ranked = sorted((n for n in notes if n is not None), key=lambda n: order.get(n.state, 3))   # stable: tip order kept
    return {n.key: n for n in ranked}
