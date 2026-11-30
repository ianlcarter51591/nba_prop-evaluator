"""
"Refresh this prop": pull the current DraftKings and Pinnacle price for one evaluated prop (about 1 Odds API credit: one
market, one region) and re-run the evaluation on it. Shared by the NBA and NFL apps; each app supplies the fetching.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd

NFL_NICK: Dict[str, str] = {
    "ARI": "cardinals", "ATL": "falcons", "BAL": "ravens", "BUF": "bills", "CAR": "panthers", "CHI": "bears", "CIN": "bengals",
    "CLE": "browns", "DAL": "cowboys", "DEN": "broncos", "DET": "lions", "GB": "packers", "HOU": "texans", "IND": "colts",
    "JAX": "jaguars", "KC": "chiefs", "LA": "rams", "LAR": "rams", "LAC": "chargers", "LV": "raiders", "MIA": "dolphins",
    "MIN": "vikings", "NE": "patriots", "NO": "saints", "NYG": "giants", "NYJ": "jets", "PHI": "eagles", "PIT": "steelers",
    "SEA": "seahawks", "SF": "49ers", "TB": "buccaneers", "TEN": "titans", "WAS": "commanders", "WSH": "commanders",
}


def team_token(team: Any) -> str:
    """'KC' -> 'chiefs', 'Boston Celtics' -> 'celtics', 'Portland Trail Blazers' -> 'blazers' ('' when blank)."""
    t = str(team or "").strip()
    if not t or t.lower() in ("none", "nan"):
        return ""
    return NFL_NICK.get(t.upper(), t.split()[-1].lower())


def find_event(events: pd.DataFrame, teams: Iterable[Any], day: Optional[str] = None,
               now: Optional[pd.Timestamp] = None) -> Optional[Dict[str, Any]]:
    """
    The listed game that involves any of `teams` (abbreviations or names), preferring `day` (ET, YYYY-MM-DD), then the
    soonest game that hasn't ended long ago. Columns: id, home/away (or home_team/away_team), commence (or commence_time)."""
    if events is None or events.empty:
        return None
    toks = [t for t in (team_token(x) for x in teams) if t]
    if not toks:
        return None
    home = events["home_team"] if "home_team" in events else events["home"]
    away = events["away_team"] if "away_team" in events else events["away"]
    start = pd.to_datetime(events["commence_time"] if "commence_time" in events else events["commence"], utc=True, errors="coerce")
    names = (home.astype(str) + " " + away.astype(str)).str.lower()
    hit = names.apply(lambda s: any(t in s for t in toks))
    cand = events[hit].assign(_start=start[hit])
    if cand.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    if day:
        same = cand[cand["_start"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d") == str(day)]
        if not same.empty:
            cand = same
    cand = cand[cand["_start"] > now - pd.Timedelta(hours=6)].sort_values("_start")
    if cand.empty:
        return None
    r = cand.iloc[0]
    return {"id": str(r["id"]), "commence": r["_start"], "started": bool(r["_start"] <= now)}


def norm(name: Any) -> str:
    """Lower-case letters only, suffixes dropped (matches pin_check.norm closely enough for one player)."""
    import re
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name).lower())
    return re.sub(r"[^a-z]", "", s)


def find_row(summary: pd.DataFrame, player: str) -> Optional[Dict[str, Any]]:
    """The player's row (Player, Line, Over, Under) on a summarized DraftKings board, or None if he's not listed."""
    if summary is None or summary.empty or "Player" not in summary:
        return None
    m = summary[summary["Player"].map(norm) == norm(player)]
    return None if m.empty else m.iloc[0].to_dict()


def movement(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    """'Line 24.5 → 25.5 · Over -110 → -125 · Under -110 → -105' ('no change' parts left out)."""
    parts = []
    for label, a, b in (("Line", old.get("line"), new.get("Line")), ("Over", old.get("over"), new.get("Over")),
                        ("Under", old.get("under"), new.get("Under"))):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            continue
        if abs(fa - fb) > 1e-9:
            fmt = (lambda x: f"{x:g}") if label == "Line" else (lambda x: f"{x:+.0f}")
            parts.append(f"{label} {fmt(fa)} → {fmt(fb)}")
    return " · ".join(parts) if parts else "No change since your evaluation"
