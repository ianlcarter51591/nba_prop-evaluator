"""NBA Prop Evaluator: Standalone App with Robust Odds Parsing & Python 3.9+ Compatibility."""
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace as dc_replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

from nba_api.stats.static import players as nba_players
from nba_api.stats.endpoints import playergamelog


def _startup_problems() -> List[str]:
    """One line per missing / wrong file among the six-point modules (Streamlit Cloud hides ImportError text)."""
    import importlib
    out: List[str] = []
    for mod, names in (("odds_credits", ("record_headers", "fetch_cached", "credits_status", "friendly_error", "cache_note")),
                       ("six_point_core", ("LEGEND", "assessment_summary", "choose_best", "assemble", "tag_text", "find_espn_spread")),
                       ("six_point", ("assess", "extract_spread", "compute_opp_allowed_recent", "opponent_for", "nickname")),
                       ("cloud_store", ("configure", "load_text", "save_text", "flush", "status")),
                       ("validation", ("by_score", "by_criterion", "calibration", "brier", "verdict")),
                       ("parlay", ("Leg", "evaluate", "legs_from_snapshots")),
                       ("vegas_env", ("find_espn_lines", "implied_team_total", "team_environment")),
                       ("snapshots", ("make_row", "upsert", "grade", "normalize", "by_tier", "by_pin")),
                       ("pin_check", ("split", "table", "for_player", "cross", "assess", "convert_over")),
                       ("favorites", ("legs", "option_table", "set_flags", "toggle", "find_id", "star_many", "mark_placed", "snap_id_for_leg", "tag_best_picks")),
                       ("best_picks", ("render", "make_row", "rank_picks", "selected_row", "cap_per_game", "sharp_picks")),
                       ("prop_review", ("fit_blend", "blend", "render_blend_banner", "render_calibration", "record_close", "compute_clv", "clv_summary", "render_clv", "render_daily", "day_counts", "graded_days")),
                       ("verdict", ("verdict", "column", "render")),
                       ("odds_backtest", ("Sport", "run_batch", "render")),
                       ("model_backtest", ("evaluate_rows", "with_verdicts", "render", "compare")),
                       ("news_backtest", ("absences", "flag_props", "run", "render")),
                       ("live_refresh", ("find_event", "find_row", "movement")),
                       ("shadow_models", ("shrunk_pct", "makes_from_attempts", "summarize", "has_attempts", "has_shots",
                                          "usage_cv", "simulate_points", "compare", "render")),
                       ("shared_ui", ("render_storage_status", "render_validation", "render_parlay", "render_place_bet", "render_favorites", "render_star_button", "clickable_table", "render_tracked_place_bet"))):
        try:
            m = importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name == mod:
                out.append(f"{mod}.py is missing from the app folder.")
            elif e.name in ("six_point_core", "six_point", "cloud_store", "validation", "parlay", "vegas_env", "snapshots", "shared_ui"):
                out.append(f"{e.name}.py is missing from the app folder (needed by {mod}.py).")
            elif str(e.name).startswith(("nfl_", "multi_sport", "sports_data")):
                out.append(f"{mod}.py is the NFL version of the file (it needs {e.name}). Replace it with the NBA {mod}.py.")
            else:
                out.append(f"{mod}.py needs the package '{e.name}', which isn't installed (add it to requirements.txt).")
            continue
        except Exception as e:
            out.append(f"{mod}.py failed to import: {type(e).__name__}: {e}")
            continue
        missing = [n for n in names if not hasattr(m, n)]
        if missing:
            out.append(f"{mod}.py is an older or different version: it has no {', '.join(missing)}. Replace it with the matching file.")
    return out


_STARTUP_PROBLEMS = _startup_problems()
if _STARTUP_PROBLEMS:
    st.set_page_config(page_title="NBA Prop Evaluator", page_icon="⚡", layout="wide")
    st.error("The app can't start: some files are missing or out of date.")
    for _p in _STARTUP_PROBLEMS:
        st.code(_p)
    st.caption("Upload the named file(s) to the same folder as app.py on GitHub, then reboot the app.")
    st.stop()

import io

import cloud_store
import odds_credits
import odds_backtest
import model_backtest
import anchor
import stale_backtest
import minutes_backtest
import recent_form
import news_backtest
import pin_check
import consensus
import injury_watch
import best_picks
import defense_tags
import prop_review
import shadow_models
import verdict
import live_refresh

DATE_COL_CLV = "GAME_DATE"
import shared_ui
import snapshots as snaps_mod
import vegas_env
from six_point_core import LEGEND, assessment_summary, find_espn_spread
from six_point import (
    BLOWOUT_SPREAD, RECENT_GAMES, add_six_point_column, assess as six_point_assess, compute_opp_allowed_recent, extract_spread,
    nickname, opponent_for, style_tags,
)

st.set_page_config(
    page_title="NBA Prop Evaluator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import theme
import game_news

theme.apply(st)          # clean rust + cobalt look (theme.py; same colors in .streamlit/config.toml)

STATS = ["Points", "Rebounds", "Assists", "3-Pointers Made", "Pts + Reb + Ast", "Pts + Ast", "Pts + Reb", "Reb + Ast", "Steals", "Blocks"]
STAT_COL: Dict[str, str] = {
    "Points": "POINTS", "Rebounds": "REBOUNDS", "Assists": "ASSISTS", "3-Pointers Made": "3-POINTERS MADE",
    "Pts + Reb + Ast": "PTS + REB + AST", "Steals": "STEALS", "Blocks": "BLOCKS",
    "Pts + Ast": "PTS + AST", "Pts + Reb": "PTS + REB", "Reb + Ast": "REB + AST",
}
STAT_COL_BY_LABEL: Dict[str, str] = STAT_COL   # label -> game-log column (used when grading snapshots)
ODDS_API_MARKETS: Dict[str, str] = {
    "Points": "player_points", "Rebounds": "player_rebounds", "Assists": "player_assists",
    "3-Pointers Made": "player_threes", "Pts + Reb + Ast": "player_points_rebounds_assists",
    "Steals": "player_steals", "Blocks": "player_blocks",
    "Pts + Ast": "player_points_assists", "Pts + Reb": "player_points_rebounds", "Reb + Ast": "player_rebounds_assists",
}
CONTINUOUS_STATS = {"POINTS", "PTS + REB + AST", "PTS + AST", "PTS + REB", "REB + AST"}  # Normal; everything else is a low count -> NegBin/Poisson
STAT_OPP: Dict[str, Tuple[float, str]] = {
    "POINTS": (0.5, "def"), "PTS + REB + AST": (0.3, "def"), "REBOUNDS": (0.3, "pace"),
    "ASSISTS": (0.3, "pace"), "3-POINTERS MADE": (0.3, "pace"), "STEALS": (0.3, "pace"), "BLOCKS": (0.3, "pace"),
    "PTS + AST": (0.4, "def"), "PTS + REB": (0.4, "def"), "REB + AST": (0.3, "pace"),
}

CURRENT_SEASON_START = "2026-10-01"
PRIOR_ESPN_SEASON = 2026
CURRENT_NBA_SEASON, PRIOR_NBA_SEASON = "2026-27", "2025-26"

B2B_OPP_BOOST: Dict[str, float] = {
    "POINTS": 0.015, "PTS + REB + AST": 0.010, "REBOUNDS": 0.005, "ASSISTS": 0.005,
    "3-POINTERS MADE": 0.005, "STEALS": 0.0, "BLOCKS": 0.0,
    "PTS + AST": 0.012, "PTS + REB": 0.012, "REB + AST": 0.005,
}
B2B_OWN_EFFECT: Dict[str, float] = {
    "POINTS": -0.02, "PTS + REB + AST": -0.015, "REBOUNDS": -0.01, "ASSISTS": -0.01,
    "3-POINTERS MADE": -0.015, "STEALS": 0.0, "BLOCKS": 0.0,
    "PTS + AST": -0.018, "PTS + REB": -0.018, "REB + AST": -0.01,
}
BT_STATS: List[str] = list(B2B_OPP_BOOST.keys()) + ["MINUTES"]
BT_TAU = 0.02
EFFECTS_PATH = "b2b_effects.json"
# Last-season weight, in pseudo-games. Per-minute production is stable year to year (high weight); minutes and roles
# change more (lower weight). Defaults are informed assumptions: run the Backtest tab to estimate them from data.
N_PRIOR_RATE = 6.0             # fallback for stats without their own weight below
N_PRIOR_MIN = 2.0              # calibrated 2026-11-23: 2 beat the old 6 by 9% on minutes
# Calibrated 2026-11-23 (B2B Backtest -> last-season weight, 2024-2026, 2,265 player-games). Noisy stats lean on last season more.
N_PRIOR_RATE_BY_STAT: Dict[str, float] = {
    "POINTS": 6.0, "PTS + REB + AST": 6.0, "REBOUNDS": 8.0, "ASSISTS": 8.0, "3-POINTERS MADE": 2.0,
    "STEALS": 24.0, "BLOCKS": 32.0, "PTS + AST": 4.0, "PTS + REB": 6.0, "REB + AST": 6.0,
}
PRIOR_GRID: List[float] = [0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 80]
EARLY_GAMES = 15
# Role change: when his recent minutes moved this far from last season's, last season describes a different job.
ROLE_SHIFT_MIN, ROLE_SHIFT_FRAC = 6.0, 0.25     # minutes change >= max(6, 25% of last season's minutes)
ROLE_RECENT_N, ROLE_MIN_GAMES = 5, 3            # compare his last 5 games this season (needs 3+) ...
ROLE_PRIOR_N = 20                               # ... with his last 20 games last season
ROLE_RATE_CUT = 0.5                             # on a role change: last season's minutes weight -> 0, per-minute weight halved
PRIOR_PATH = "prior_weights.json"
WINDOW = 10
DECAY = 0.8
N_SIMS = 50_000
DEFAULT_CV = 0.35
KELLY_FRACTION, KELLY_CAP = 0.25, 0.05


def _secret(name: str) -> str:
    """Read a secret from Streamlit secrets, falling back to environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, "").strip()


def parse_val(v: Any) -> float:
    """Best-effort float parse (handles '-', None, '3/8', thousands separators)."""
    try:
        s = str(v).strip()
        if not s or s in ["-", "None", "null", "--"]:
            return 0.0
        if "/" in s:
            s = s.split("/")[0].strip()
        return float(s.replace(",", ""))
    except (ValueError, TypeError):
        return 0.0


def _to_et_date(iso: str) -> Optional[date]:
    """Parse an ISO timestamp into its US Eastern calendar date."""
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        tz = ZoneInfo("America/New_York") if ZoneInfo else timezone(timedelta(hours=-5))
        return dt.astimezone(tz).date()
    except Exception:
        return None


def et_label(iso: str) -> str:
    """Odds API UTC timestamp -> US Eastern label like '2026-11-10 7:40 PM EST' (EDT in summer); '' if unparseable."""
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(ZoneInfo("America/New_York"))
        return f"{dt:%Y-%m-%d} {int(dt.strftime('%I'))}:{dt:%M} {dt:%p} {dt:%Z}"
    except Exception:
        return ""


def _iso_to_date(s: Any) -> Optional[date]:
    """'YYYY-MM-DD' -> date, or None if blank/invalid."""
    try:
        return date.fromisoformat(str(s))
    except ValueError:
        return None


def _clean_name(name: str) -> str:
    """Normalize a player name for matching."""
    s = re.sub(r"[^\w\s]", "", str(name).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


# --------------------------------------------------------------------------------------
# Odds API
# --------------------------------------------------------------------------------------
def list_nba_events(api_key: str) -> Tuple[pd.DataFrame, Optional[str]]:
    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/events"
    try:
        resp = requests.get(url, params={"apiKey": api_key}, timeout=8)
        odds_credits.record_headers(resp.headers)
        if resp.status_code != 200:
            return pd.DataFrame(), f"Odds API Error ({resp.status_code}): {resp.text}"
        rows = []
        for ev in resp.json():
            home, away = ev.get("home_team", ""), ev.get("away_team", "")
            et = _to_et_date(ev.get("commence_time", ""))
            when = et_label(ev.get("commence_time", "")) or str(ev.get("commence_time", ""))[:16].replace("T", " ") + " UTC"
            rows.append({"id": ev.get("id"), "label": f"{away} @ {home} ({when})", "home": home, "away": away,
                         "game_date": et.isoformat() if et else "", "commence": str(ev.get("commence_time", ""))})
        return pd.DataFrame(rows), None
    except Exception as e:
        return pd.DataFrame(), f"Error fetching NBA events: {e}"


def fetch_nba_prop_board(event_id: str, market: str, api_key: str, pinnacle: bool = False) -> Tuple[pd.DataFrame, Optional[str]]:
    """DraftKings prop board, plus (when `pinnacle`) Pinnacle and 8 more books for the cross-check and the consensus price: all 10
    books in one request cost the same 1 credit per market as DraftKings + Pinnacle (consensus.CONSENSUS_BOOKS). Rows carry a Book
    column."""
    url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{event_id}/odds"
    params = {"apiKey": api_key, "regions": "us", "markets": market, "bookmakers": consensus.books_param(True) if pinnacle else "draftkings",
              "oddsFormat": "american"}
    try:
        resp = requests.get(url, params={**params, "includeLinks": "true"}, timeout=8)      # DraftKings deep links for the bet buttons
        if resp.status_code in (400, 422):
            resp = requests.get(url, params=params, timeout=8)                               # plan or API without links: plain odds
        if resp.status_code in (400, 422) and pinnacle:
            resp = requests.get(url, params={**params, "bookmakers": consensus.books_param(False)}, timeout=8)   # a book key refused: DK + Pinnacle
        odds_credits.record_headers(resp.headers)
        if resp.status_code != 200:
            return pd.DataFrame(), f"Odds API Error ({resp.status_code}): {resp.text}"
        books = {b.get("key"): b for b in resp.json().get("bookmakers", [])}
        if "draftkings" not in books:
            return pd.DataFrame(), "No DraftKings odds found for this event/market."
        rows = []
        for key in ["draftkings"] + [k for k in books if k != "draftkings"]:
            mk = (books.get(key) or {}).get("markets", [])
            for o in (mk[0].get("outcomes", []) if mk else []):
                try:
                    price = int(round(float(o.get("price", -110))))
                except Exception:
                    price = -110
                rows.append({"Player": o.get("description"), "Line": o.get("point", 0.5), "Price": price, "Outcome": o.get("name"), "Book": key,
                             "Link": o.get("link") or mk[0].get("link") or books[key].get("link") or ""})
        if not rows:
            return pd.DataFrame(), "No market data available."
        return pd.DataFrame(rows), None
    except Exception as e:
        return pd.DataFrame(), f"Error fetching prop board: {e}"


ESPN_NBA_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


def espn_game_spread(away: str, home: str, game_date: str) -> Optional[float]:
    """Absolute spread for the game from ESPN's free scoreboard (DraftKings line), or None if ESPN has none."""
    try:
        day = date.fromisoformat(str(game_date)).strftime("%Y%m%d")
        resp = requests.get(ESPN_NBA_SCOREBOARD, params={"dates": day, "limit": 50}, headers=ESPN_HEADERS, timeout=8)
        resp.raise_for_status()
        return find_espn_spread(resp.json(), [away, home])
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_game_lines(away: str, home: str, game_date: str) -> Optional[Dict[str, Any]]:
    """Game total and favorite from ESPN's free scoreboard (cached 5 min): {'total', 'home_spread', 'home', 'away'} with
    team nicknames, or None when ESPN has no line for the game. Costs no Odds API credits."""
    try:
        day = date.fromisoformat(str(game_date)).strftime("%Y%m%d")
        resp = requests.get(ESPN_NBA_SCOREBOARD, params={"dates": day, "limit": 50}, headers=ESPN_HEADERS, timeout=8)
        resp.raise_for_status()
        lines = vegas_env.find_espn_lines(resp.json(), [away, home], nickname)
        return lines if lines and lines.get("total") else None
    except Exception:
        return None


def vegas_environment(vegas: Optional[Dict[str, Any]], opponent: str, stat_col: str, scoring: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Tonight's scoring environment for the player's team from the Vegas total (and spread, when the favorite is known).

    The player's team is the side of the game that is not `opponent`. Scoring stats compare the team's implied points with its
    season average; volume stats compare the game total with the team's average combined score. Same weights as STAT_OPP.
    Returns None when the game, the team or its season numbers can't be matched.
    """
    if not vegas or not vegas.get("total") or not opponent:
        return None
    opp = nickname(opponent)
    if opp == vegas.get("home"):
        is_home, mine = False, vegas.get("away")
    elif opp == vegas.get("away"):
        is_home, mine = True, vegas.get("home")
    else:
        return None
    row = next((scoring.loc[t] for t in scoring.index if nickname(t) == mine), None)
    if row is None or row["GAMES"] <= 0:
        return None
    k, kind = STAT_OPP.get(stat_col, (0.3, "pace"))
    g = float(row["GAMES"])
    env = vegas_env.team_environment(float(vegas["total"]), vegas.get("home_spread"), is_home, float(row["PF"]) / g,
                                     float(row["PF"] + row["PA"]) / g, g, k, kind == "def", 0.9, 1.1)
    if env:
        env["team"] = mine
    return env


@st.cache_data(ttl=300, show_spinner=False)
def fetch_game_spread(event_id: str, api_key: str, away: str = "", home: str = "", game_date: str = "") -> Tuple[Optional[float], Optional[str]]:
    """Absolute point spread for one game, cached 5 min. Tries ESPN first (free); only if ESPN has no line does it spend
    1 Odds API credit on DraftKings' spread."""
    if away and home and game_date:
        free = espn_game_spread(away, home, game_date)
        if free is not None:
            return free, None
    url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{event_id}/odds"
    params = {"apiKey": api_key, "regions": "us", "markets": "spreads", "bookmakers": "draftkings", "oddsFormat": "american"}
    try:
        resp = requests.get(url, params=params, timeout=8)
        odds_credits.record_headers(resp.headers)
        if resp.status_code != 200:
            return None, f"Spread unavailable (Odds API {resp.status_code})."
        spread = extract_spread(resp.json())
        return spread, (None if spread is not None else "No DraftKings spread posted for this game yet.")
    except Exception as e:
        return None, f"Spread unavailable ({e})."


def summarize_board(board_df: pd.DataFrame) -> pd.DataFrame:
    if board_df.empty:
        return pd.DataFrame()
    rows = []
    for player, group in board_df.groupby("Player"):
        over, under, over_link, under_link = -110, -110, "", ""
        links = group["Link"].fillna("").astype(str) if "Link" in group.columns else pd.Series("", index=group.index)
        for outcome, price, link in zip(group["Outcome"].astype(str).str.lower(), group["Price"], links):
            if "over" in outcome:
                over, over_link = int(price), link
            elif "under" in outcome:
                under, under_link = int(price), link
        rows.append({"Player": player, "Line": group["Line"].iloc[0], "Over": over, "Under": under, "OverLink": over_link, "UnderLink": under_link})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Game logs: ESPN first, nba_api fallback
# --------------------------------------------------------------------------------------
ESPN_HEADERS: Dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}
ESPN_SEARCH_URLS: List[str] = [
    "https://site.web.api.espn.com/apis/common/v3/search",
    "https://site.web.api.espn.com/apis/search/v2",
]
ESPN_GAMELOG_URL = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{pid}/gamelog"
TEAM_LIST_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
TEAM_SCHEDULE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{tid}/schedule"


def _walk_json(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_json(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_json(v)


def _espn_find_player_id(name: str) -> Optional[str]:
    target = _clean_name(name)
    candidates: List[Tuple[str, str]] = []
    for url in ESPN_SEARCH_URLS:
        try:
            resp = requests.get(
                url,
                params={"query": name, "limit": 10, "type": "player", "sport": "basketball", "league": "nba"},
                headers=ESPN_HEADERS, timeout=10,
            )
            if resp.status_code != 200:
                continue
            for d in _walk_json(resp.json()):
                uid = str(d.get("uid", ""))
                label = d.get("displayName") or d.get("fullName") or d.get("name")
                is_player = str(d.get("type", "")).lower() == "player" or "~a:" in uid
                is_nba = "l:46" in uid or str(d.get("league", "")).lower() == "nba" or str(d.get("defaultLeagueSlug", "")).lower() == "nba"
                if not (label and is_player and is_nba):
                    continue
                m = re.search(r"~a:(\d+)", uid)
                pid = str(d.get("id") or (m.group(1) if m else ""))
                if pid.isdigit():
                    candidates.append((pid, str(label)))
        except Exception:
            continue
        if candidates:
            break
    for pid, label in candidates:
        if _clean_name(label) == target:
            return pid
    return candidates[0][0] if candidates else None


@st.cache_data(ttl=86400, show_spinner=False)
def player_headshot_url(name: str) -> Optional[str]:
    """ESPN headshot URL for an NBA player (checked to exist), or None if not found."""
    try:
        pid = _espn_find_player_id(name)
        if not pid:
            return None
        url = f"https://a.espncdn.com/i/headshots/nba/players/full/{pid}.png"
        ok = requests.head(url, headers=ESPN_HEADERS, timeout=6, allow_redirects=True).status_code == 200
        return url if ok else None
    except Exception:
        return None


def _split_made(v: Any) -> float:
    s = str(v).strip()
    return parse_val(s.split("-")[0]) if "-" in s else parse_val(s)


def _split_att(v: Any) -> float:
    """'9-18' -> 18 (attempts)."""
    s = str(v).strip()
    return parse_val(s.split("-")[1]) if "-" in s else 0.0


def _abs_margin(info: Mapping[str, Any]) -> float:
    """Final margin in points (absolute) from ESPN game-log event info; NaN when ESPN gives no score."""
    try:
        return abs(float(info["homeTeamScore"]) - float(info["awayTeamScore"]))
    except (KeyError, TypeError, ValueError):
        pass
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(info.get("score", "")))
    return abs(float(m.group(1)) - float(m.group(2))) if m else float("nan")


def _espn_fetch_logs(pid: str, season: Optional[int] = None) -> pd.DataFrame:
    resp = requests.get(ESPN_GAMELOG_URL.format(pid=pid), params={"season": season} if season else {}, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    data = resp.json()
    labels = [str(x).upper() for x in data.get("labels", [])]
    meta = data.get("events", {}) or {}
    rows: List[Dict[str, Any]] = []
    for require_regular in (True, False):
        for stype in data.get("seasonTypes", []):
            if require_regular and "regular" not in str(stype.get("displayName", "")).lower():
                continue
            for cat in stype.get("categories", []):
                for ev in cat.get("events", []):
                    stats = ev.get("stats", [])
                    if len(stats) != len(labels):
                        continue
                    rec = dict(zip(labels, stats))
                    info = meta.get(str(ev.get("eventId")), {}) or {}
                    opp = (info.get("opponent") or {}).get("abbreviation", "OPP")
                    sep = "vs." if str(info.get("atVs", "vs")).lower() == "vs" else "@"
                    pts, reb, ast = parse_val(rec.get("PTS")), parse_val(rec.get("REB")), parse_val(rec.get("AST"))
                    rows.append({
                        "POINTS": pts, "REBOUNDS": reb, "ASSISTS": ast,
                        "3-POINTERS MADE": _split_made(rec.get("3PT", 0)), "3PA": _split_att(rec.get("3PT", 0)),
                        "PTS + REB + AST": pts + reb + ast,
                        "PTS + AST": pts + ast, "PTS + REB": pts + reb, "REB + AST": reb + ast,
                        "STEALS": parse_val(rec.get("STL")), "BLOCKS": parse_val(rec.get("BLK")),
                        "FGA": _split_att(rec.get("FG", 0)), "FTA": _split_att(rec.get("FT", 0)), "TOV": parse_val(rec.get("TO")),
                        "FGM": _split_made(rec.get("FG", 0)), "FTM": _split_made(rec.get("FT", 0)),
                        "MINUTES": parse_val(rec.get("MIN")),
                        "MARGIN": _abs_margin(info),
                        "OPPONENT": f"{sep} {opp}",
                        "DATE": (lambda d: d.isoformat() if d else str(info.get("gameDate", ""))[:10])(_to_et_date(info.get("gameDate", ""))),
                    })
        if rows:
            break
    return pd.DataFrame(rows)


def _nba_api_fetch_logs(raw_input: str, season: str) -> pd.DataFrame:
    matched = nba_players.find_players_by_full_name(raw_input)
    if not matched:
        raise ValueError(f"No NBA player found matching '{raw_input}'.")
    gamelog = playergamelog.PlayerGameLog(
        player_id=matched[0]["id"], season=season,
        headers={"User-Agent": ESPN_HEADERS["User-Agent"], "Referer": "https://www.nba.com/"}, timeout=10,
    )
    df = gamelog.get_data_frames()[0]
    if df is None or df.empty:
        return pd.DataFrame()
    num = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return pd.DataFrame({
        "POINTS": num("PTS"), "REBOUNDS": num("REB"), "ASSISTS": num("AST"), "3-POINTERS MADE": num("FG3M"), "3PA": num("FG3A"),
        "PTS + REB + AST": num("PTS") + num("REB") + num("AST"), "STEALS": num("STL"), "BLOCKS": num("BLK"),
        "PTS + AST": num("PTS") + num("AST"), "PTS + REB": num("PTS") + num("REB"), "REB + AST": num("REB") + num("AST"),
        "FGA": num("FGA"), "FTA": num("FTA"), "TOV": num("TOV"), "FGM": num("FGM"), "FTM": num("FTM"),
        "MINUTES": num("MIN"), "OPPONENT": df["MATCHUP"].astype(str),
        "DATE": pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d"),
    })


def _finalize_logs(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.dropna(subset=["DATE"]).drop_duplicates(subset=["DATE", "OPPONENT"]).sort_values("DATE").reset_index(drop=True)
    df["SEASON"] = np.where(df["DATE"] >= CURRENT_SEASON_START, "current", "prior")
    return df


@st.cache_data(ttl=900, show_spinner=False)
def _load_logs_cached(player_name: str) -> pd.DataFrame:
    errors: List[str] = []
    try:
        pid = _espn_find_player_id(player_name)
        if not pid:
            raise ValueError(f"ESPN: no NBA player found for '{player_name}'.")
        df = _finalize_logs(pd.concat([_espn_fetch_logs(pid, None), _espn_fetch_logs(pid, PRIOR_ESPN_SEASON)], ignore_index=True))
        if not df.empty:
            return df
        errors.append("ESPN returned no games.")
    except Exception as e:
        errors.append(f"ESPN error: {e}")
    frames: List[pd.DataFrame] = []
    for season in (CURRENT_NBA_SEASON, PRIOR_NBA_SEASON):
        try:
            frames.append(_nba_api_fetch_logs(player_name, season))
        except Exception as e:
            errors.append(f"nba_api {season}: {e}")
    if frames:
        df = _finalize_logs(pd.concat(frames, ignore_index=True))
        if not df.empty:
            return df
    raise RuntimeError(" | ".join(errors))


def fetch_player_logs(player_name: str) -> Tuple[pd.DataFrame, Optional[str]]:
    if not player_name or not player_name.strip():
        return pd.DataFrame(), "Please enter a player name."
    try:
        return _load_logs_cached(player_name.strip()), None
    except Exception as e:
        return pd.DataFrame(), f"Could not fetch game logs for '{player_name.strip()}'. {e}"


# --------------------------------------------------------------------------------------
# Opponent environment
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner=False)
def load_team_meta() -> List[Tuple[str, str]]:
    resp = requests.get(TEAM_LIST_URL, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    teams = resp.json()["sports"][0]["leagues"][0]["teams"]
    return [(str(t["team"]["id"]), str(t["team"]["displayName"])) for t in teams]


def _score(competitor: Dict[str, Any]) -> Optional[float]:
    s = competitor.get("score")
    if isinstance(s, dict):
        s = s.get("value", s.get("displayValue"))
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _team_totals(tid: str) -> Tuple[float, float, int]:
    resp = requests.get(TEAM_SCHEDULE_URL.format(tid=tid), params={"seasontype": 2}, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    pf = pa = 0.0
    n = 0
    for ev in resp.json().get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("completed") is False:
            continue
        comps = comp.get("competitors", [])
        cid = lambda c: str(c.get("id") or (c.get("team") or {}).get("id"))
        mine = [c for c in comps if cid(c) == tid]
        other = [c for c in comps if cid(c) != tid]
        if not mine or not other:
            continue
        a, b = _score(mine[0]), _score(other[0])
        if a is None or b is None or a + b <= 0:
            continue
        pf, pa, n = pf + a, pa + b, n + 1
    return pf, pa, n


@st.cache_data(ttl=21600, show_spinner=False)
def load_team_scoring() -> pd.DataFrame:
    meta = load_team_meta()
    with ThreadPoolExecutor(max_workers=8) as ex:
        totals = list(ex.map(lambda m: _team_totals(m[0]), meta))
    df = pd.DataFrame({
        "TEAM": [m[1] for m in meta], "PF": [t[0] for t in totals],
        "PA": [t[1] for t in totals], "GAMES": [t[2] for t in totals],
    }).set_index("TEAM")
    if df["GAMES"].sum() == 0:
        raise ValueError("no completed games found yet")
    return df


@st.cache_data(ttl=21600, show_spinner=False)
def _team_results(tid: str) -> pd.DataFrame:
    """Completed regular-season games for one team: DATE (ET, ISO), PF, PA (for point-in-time backtests)."""
    resp = requests.get(TEAM_SCHEDULE_URL.format(tid=tid), params={"seasontype": 2}, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    rows: List[Dict[str, Any]] = []
    for ev in resp.json().get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("completed") is False:
            continue
        comps = comp.get("competitors", [])
        cid = lambda c: str(c.get("id") or (c.get("team") or {}).get("id"))
        mine, other = [c for c in comps if cid(c) == tid], [c for c in comps if cid(c) != tid]
        d = _to_et_date(str(ev.get("date", "")))
        if not mine or not other or d is None:
            continue
        a, b = _score(mine[0]), _score(other[0])
        if a is None or b is None or a + b <= 0:
            continue
        rows.append({"DATE": d.isoformat(), "PF": float(a), "PA": float(b)})
    return pd.DataFrame(rows, columns=["DATE", "PF", "PA"])


@st.cache_data(ttl=21600, show_spinner=False)
def load_team_scoring_asof(as_of: str) -> pd.DataFrame:
    """load_team_scoring() as it looked on the morning of `as_of`: only games played before that day."""
    meta = load_team_meta()
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda m: _team_results(m[0]), meta))
    before = [r[r["DATE"] < str(as_of)] for r in res]
    df = pd.DataFrame({"TEAM": [m[1] for m in meta], "PF": [float(b["PF"].sum()) for b in before],
                       "PA": [float(b["PA"].sum()) for b in before], "GAMES": [int(len(b)) for b in before]}).set_index("TEAM")
    if df["GAMES"].sum() == 0:
        raise ValueError(f"no completed games before {as_of}")
    return df


@st.cache_data(ttl=21600, show_spinner=False)
def load_opp_allowed_asof(as_of: str) -> pd.DataFrame:
    """load_opp_allowed() as of the morning of `as_of`: league games before that day only (no look-ahead)."""
    games = load_league_games()
    return compute_opp_allowed(games[games["DATE"].astype(str) < str(as_of)], list(STAT_COL.values()))


def opponent_on(player_name: str, day: str) -> Optional[str]:
    """Full team name of the player's opponent on `day`, from his game log (the schedule: known before tip), else None."""
    logs, err = fetch_player_logs(player_name)
    if err or logs.empty:
        return None
    row = logs[logs["DATE"].astype(str) == str(day)]
    if row.empty:
        return None
    abbr = _opp_abbr(row["OPPONENT"].iloc[:1]).iloc[0]
    for _, name, ab in load_team_abbr_meta():
        if _opp_abbr(pd.Series([ab])).iloc[0] == abbr:
            return name
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_team_game_dates(team: str) -> List[date]:
    tid = next((i for i, n in load_team_meta() if n == team), None)
    if tid is None:
        raise ValueError(f"unknown team '{team}'")
    resp = requests.get(TEAM_SCHEDULE_URL.format(tid=tid), params={"seasontype": 2}, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    found = {_to_et_date(str(ev.get("date", ""))) for ev in resp.json().get("events", [])}
    return sorted(d for d in found if d is not None)


def b2b_status(game_dates: List[date], game_day: date) -> str:
    days = set(game_dates)
    yesterday = (game_day - timedelta(days=1)) in days
    tomorrow = (game_day + timedelta(days=1)) in days
    return "both" if yesterday and tomorrow else "second" if yesterday else "first" if tomorrow else "none"


def b2b_multiplier(status: str, stat_col: str, boosts: Optional[Dict[str, float]] = None) -> float:
    b = B2B_OPP_BOOST if boosts is None else boosts
    return 1.0 + b.get(stat_col, 0.0) if status in ("second", "both") else 1.0


def opp_multiplier(team: str, stat_col: str, scoring: pd.DataFrame) -> Tuple[float, str]:
    if team not in scoring.index or scoring.loc[team, "GAMES"] <= 0:
        return 1.0, f"No scoring data for {team} yet; no opponent adjustment."
    row = scoring.loc[team]
    games = scoring["GAMES"].sum()
    league_pa = scoring["PA"].sum() / games
    league_total = (scoring["PF"].sum() + scoring["PA"].sum()) / games
    def_f = (row["PA"] / row["GAMES"]) / league_pa
    pace_f = ((row["PF"] + row["PA"]) / row["GAMES"]) / league_total
    k, kind = STAT_OPP.get(stat_col, (0.3, "pace"))
    factor = def_f if kind == "def" else pace_f
    shrink = row["GAMES"] / (row["GAMES"] + 10.0)
    mult = float(np.clip(1.0 + k * shrink * (factor - 1.0), 0.9, 1.1))
    return mult, f"{team}: pts-allowed idx {def_f:.2f}, pace idx {pace_f:.2f} ({int(row['GAMES'])} g) -> x{mult:.3f}"


# --------------------------------------------------------------------------------------
# Back-to-back: own-team detection + historical backtest
# --------------------------------------------------------------------------------------
TEAM_ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{tid}/roster"


def own_b2b_status(prev_date: Optional[date], game_day: date) -> str:
    if prev_date is None:
        return "unknown"
    return "second" if (game_day - prev_date).days == 1 else "rested"


def own_b2b_multiplier(status: str, stat_col: str, effects: Optional[Dict[str, float]] = None) -> float:
    eff = B2B_OWN_EFFECT if effects is None else effects
    return 1.0 + eff.get(stat_col, 0.0) if status == "second" else 1.0


@st.cache_data(ttl=86400, show_spinner=False)
def load_team_abbr_meta() -> List[Tuple[str, str, str]]:
    resp = requests.get(TEAM_LIST_URL, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    teams = resp.json()["sports"][0]["leagues"][0]["teams"]
    return [(str(t["team"]["id"]), str(t["team"]["displayName"]), str(t["team"].get("abbreviation", ""))) for t in teams]


def _roster(tid: str) -> List[Tuple[str, str]]:
    resp = requests.get(TEAM_ROSTER_URL.format(tid=tid), headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    found: Dict[str, str] = {}
    for d in _walk_json(resp.json()):
        m = re.search(r"~a:(\d+)", str(d.get("uid", "")))
        name = d.get("fullName") or d.get("displayName")
        if m and name and ("jersey" in d or "position" in d):
            found[m.group(1)] = str(name)
    return list(found.items())


def _schedule_dates(tid: str, season: int) -> List[date]:
    resp = requests.get(TEAM_SCHEDULE_URL.format(tid=tid), params={"seasontype": 2, "season": season}, headers=ESPN_HEADERS, timeout=12)
    resp.raise_for_status()
    found = {_to_et_date(str(ev.get("date", ""))) for ev in resp.json().get("events", [])}
    return sorted(d for d in found if d is not None)


def build_backtest_frame(player_logs: Dict[Tuple[str, int], pd.DataFrame], sched: pd.DataFrame) -> pd.DataFrame:
    frames = [df.assign(PID=pid, SEASON=season) for (pid, season), df in player_logs.items()
              if df is not None and not df.empty and (df["MINUTES"] > 0).any()]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d = d[d["MINUTES"] > 0].copy()
    d["DT"] = pd.to_datetime(d["DATE"], errors="coerce")
    d = d.dropna(subset=["DT"]).sort_values(["PID", "DT"]).reset_index(drop=True)
    g = d.groupby(["PID", "SEASON"])
    d["OWN_B2B"] = ((d["DT"] - g["DT"].shift(1)).dt.days == 1).astype(float)
    d["HOME"] = d["OPPONENT"].str.startswith("vs").astype(float)
    d["OPP"] = d["OPPONENT"].str.split().str[-1]
    d = d[(g["MINUTES"].transform("mean") >= 20) & (g["MINUTES"].transform("size") >= 40)].copy()
    d = d[d["OPP"].isin(sched["ABBR"].unique())].copy()
    prev_day = (d["DT"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    d["OPP_B2B"] = pd.MultiIndex.from_arrays([d["OPP"], prev_day]).isin(pd.MultiIndex.from_frame(sched[["ABBR", "DATE"]])).astype(float)
    g = d.groupby(["PID", "SEASON"])
    ratios = (d[BT_STATS] / g[BT_STATS].transform("mean")).replace([np.inf, -np.inf], np.nan)
    ratios.columns = [f"R_{c}" for c in BT_STATS]
    raw = d[BT_STATS].add_prefix("X_")
    margin = pd.to_numeric(d["MARGIN"], errors="coerce") if "MARGIN" in d else pd.Series(np.nan, index=d.index)
    return pd.concat([d[["PID", "SEASON", "DATE", "OWN_B2B", "OPP_B2B", "HOME"]], margin.rename("MARGIN"), ratios, raw], axis=1)


def _ols_cluster(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    e = y - X @ beta
    scores = pd.DataFrame(X * e[:, None]).groupby(groups).sum().to_numpy()
    n_g, n, k = scores.shape[0], len(y), X.shape[1]
    v = xtx_inv @ (scores.T @ scores) @ xtx_inv * (n_g / max(n_g - 1, 1)) * ((n - 1) / max(n - k, 1))
    return beta, np.sqrt(np.clip(np.diag(v), 0.0, None))


def estimate_b2b_effects(frame: pd.DataFrame, tau: float = BT_TAU) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for c in BT_STATS:
        sub = frame[["PID", "OWN_B2B", "OPP_B2B", "HOME", f"R_{c}"]].dropna()
        if len(sub) < 100 or sub["OWN_B2B"].sum() < 10 or sub["OPP_B2B"].sum() < 10:
            continue
        X = np.column_stack([np.ones(len(sub)), sub["OWN_B2B"], sub["OPP_B2B"], sub["HOME"]])
        beta, se = _ols_cluster(X, sub[f"R_{c}"].to_numpy(float), sub["PID"].to_numpy())
        shrink = tau ** 2 / (tau ** 2 + se ** 2)
        rows.append({
            "STAT": c, "OWN_B2B_%": beta[1] * 100, "OWN_SE": se[1] * 100, "OWN_SHRUNK_%": beta[1] * shrink[1] * 100,
            "OPP_B2B_%": beta[2] * 100, "OPP_SE": se[2] * 100, "OPP_SHRUNK_%": beta[2] * shrink[2] * 100,
            "HOME_%": beta[3] * 100, "N": len(sub), "N_OWN_B2B": int(sub["OWN_B2B"].sum()), "N_OPP_B2B": int(sub["OPP_B2B"].sum()),
        })
    return pd.DataFrame(rows)


def effects_from_table(table: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    t = table[table["STAT"].isin(B2B_OPP_BOOST.keys())].set_index("STAT")
    return {"own": (t["OWN_SHRUNK_%"] / 100.0).to_dict(), "opp": (t["OPP_SHRUNK_%"] / 100.0).to_dict()}


def _early_season_arrays(frame: pd.DataFrame, stat_col: str) -> Optional[Tuple[np.ndarray, ...]]:
    """Player-seasons with a prior season: first EARLY_GAMES games as padded (P, G) arrays plus prior-season summaries."""
    f = frame[["PID", "SEASON", f"X_{stat_col}", "X_MINUTES"]].rename(columns={f"X_{stat_col}": "X", "X_MINUTES": "M"}).copy()
    g = f.groupby(["PID", "SEASON"])
    f["G"], f["REV"] = g.cumcount(), g.cumcount(ascending=False)
    prior = pd.DataFrame({"X_SUM": g["X"].sum(), "M_SUM": g["M"].sum(), "X_MEAN": g["X"].mean()})
    prior["M20"] = f[f["REV"] < 20].groupby(["PID", "SEASON"])["M"].mean()
    prior = prior.reset_index()
    prior["SEASON"] = prior["SEASON"] + 1                      # last season's summary, keyed to the season it predicts
    cur = f[f["G"] < EARLY_GAMES].merge(prior, on=["PID", "SEASON"], how="inner")
    cur = cur[(cur["X_MEAN"] > 0) & (cur["M20"] > 0) & (cur["M_SUM"] > 0)]
    if cur["PID"].nunique() < 15:
        return None
    xs = cur.pivot(index=["PID", "SEASON"], columns="G", values="X").reindex(columns=range(EARLY_GAMES))
    ms = cur.pivot(index=["PID", "SEASON"], columns="G", values="M").reindex(columns=range(EARLY_GAMES))
    pri = cur.drop_duplicates(["PID", "SEASON"]).set_index(["PID", "SEASON"]).loc[xs.index]
    return (xs.to_numpy(float), ms.to_numpy(float), (pri["X_SUM"] / pri["M_SUM"]).to_numpy(float),
            pri["M20"].to_numpy(float), pri["X_MEAN"].to_numpy(float))


def _prior_loss_curves(X: np.ndarray, M: np.ndarray, rate0: np.ndarray, min0: np.ndarray, pm: np.ndarray,
                       grid: List[float]) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Out-of-sample squared error of the model's one-game-ahead prediction for each prior weight n0 on the grid.
    rate_hat = (n*EWMA_rate + n0*last_season_rate)/(n + n0) scored as (stat - rate_hat*minutes)/last_season_mean;
    min_hat is the same blend for minutes scored as (minutes - min_hat)/last_season_minutes.
    """
    n0 = np.asarray(grid, float)[:, None]
    rate_sse, min_sse, cnt = np.zeros(len(grid)), np.zeros(len(grid)), 0
    for g in range(X.shape[1]):
        ok = ~np.isnan(X[:, g]) & ~np.isnan(M[:, g])
        if not ok.any():
            continue
        k = min(g, WINDOW)
        if k > 0:
            w = DECAY ** np.arange(k)[::-1]
            xp, mp = X[ok, g - k:g], M[ok, g - k:g]
            cur_rate, cur_min = (xp * w).sum(1) / (mp * w).sum(1), (mp * w).sum(1) / w.sum()
        else:
            cur_rate = cur_min = np.zeros(int(ok.sum()))
        denom = float(k) + n0
        with np.errstate(invalid="ignore", divide="ignore"):
            rate_hat = np.where(denom > 0, (k * cur_rate[None, :] + n0 * rate0[ok][None, :]) / denom, rate0[ok][None, :])
            min_hat = np.where(denom > 0, (k * cur_min[None, :] + n0 * min0[ok][None, :]) / denom, min0[ok][None, :])
        rate_sse += (((X[ok, g][None, :] - rate_hat * M[ok, g][None, :]) / pm[ok][None, :]) ** 2).sum(1)
        min_sse += (((M[ok, g][None, :] - min_hat) / min0[ok][None, :]) ** 2).sum(1)
        cnt += int(ok.sum())
    return rate_sse / max(cnt, 1), min_sse / max(cnt, 1), cnt


def estimate_prior_weights(frame: pd.DataFrame, grid: Optional[List[float]] = None) -> pd.DataFrame:
    """
    Data-driven last-season weight: for the first EARLY_GAMES games of each season, find the n0 that minimizes
    one-game-ahead prediction error (per stat for the per-minute rate, plus minutes). N0_RANGE = every grid value
    within 1% of the best loss (how flat the optimum is).
    """
    grid = list(PRIOR_GRID if grid is None else grid)
    rows: List[Dict[str, Any]] = []
    min_curve: Optional[np.ndarray] = None
    for stat in BT_STATS[:-1]:
        arrays = _early_season_arrays(frame, stat) if f"X_{stat}" in frame.columns else None
        if arrays is None:
            continue
        r_curve, m_curve, cnt = _prior_loss_curves(*arrays, grid)
        if min_curve is None:
            min_curve, min_cnt = m_curve, cnt
        rows.append({"STAT": stat, "TARGET": "per-minute rate", "curve": r_curve, "N": cnt,
                     "default": N_PRIOR_RATE_BY_STAT.get(stat, N_PRIOR_RATE)})
    if min_curve is not None:
        rows.append({"STAT": "MINUTES", "TARGET": "minutes", "curve": min_curve, "N": min_cnt, "default": N_PRIOR_MIN})
    out: List[Dict[str, Any]] = []
    for r in rows:
        c = r["curve"]
        best = int(np.argmin(c))
        near = [grid[i] for i in range(len(grid)) if c[i] <= c[best] * 1.01]
        base = float(np.interp(r["default"], grid, c))
        out.append({"STAT": r["STAT"], "TARGET": r["TARGET"], "N0_BEST": float(grid[best]), "N0_RANGE": f"{min(near):g}-{max(near):g}",
                    "LOSS_BEST": float(c[best]), "LOSS_AT_DEFAULT": base, "GAIN_VS_DEFAULT_%": (base - float(c[best])) / base * 100.0,
                    "PLAYER_GAMES": r["N"]})
    return pd.DataFrame(out)


def load_prior_file() -> Optional[Dict[str, float]]:
    """Saved last-season weights (best effort; ephemeral on Streamlit Cloud)."""
    try:
        if os.path.exists(PRIOR_PATH):
            with open(PRIOR_PATH) as fh:
                return json.load(fh)
    except Exception:
        pass
    return None


def save_prior_file(weights: Optional[Dict[str, float]]) -> None:
    """Persist (or clear) the last-season weights."""
    try:
        if weights is None:
            if os.path.exists(PRIOR_PATH):
                os.remove(PRIOR_PATH)
        else:
            with open(PRIOR_PATH, "w") as fh:
                json.dump(weights, fh)
    except Exception:
        pass


def load_effects_file() -> Optional[Dict[str, Dict[str, float]]]:
    try:
        if os.path.exists(EFFECTS_PATH):
            with open(EFFECTS_PATH) as fh:
                return json.load(fh)
    except Exception:
        pass
    return None


def save_effects_file(effects: Optional[Dict[str, Dict[str, float]]]) -> None:
    try:
        if effects is None:
            if os.path.exists(EFFECTS_PATH):
                os.remove(EFFECTS_PATH)
        else:
            with open(EFFECTS_PATH, "w") as fh:
                json.dump(effects, fh)
    except Exception:
        pass


@st.cache_data(ttl=86400, show_spinner=False)
def load_backtest_dataset(n_per_team: int, seasons: Tuple[int, ...]) -> pd.DataFrame:
    meta = load_team_abbr_meta()

    def safe(fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        rosters = list(ex.map(lambda m: safe(_roster, m[0]) or [], meta))
        players = [p for r in rosters for p in r[:n_per_team]]
        log_jobs = [(pid, s) for pid, _ in players for s in seasons]
        logs = list(ex.map(lambda j: safe(_espn_fetch_logs, j[0], j[1]), log_jobs))
        sched_jobs = [(m[0], m[2], s) for m in meta for s in seasons]
        sdates = list(ex.map(lambda j: safe(_schedule_dates, j[0], j[2]) or [], sched_jobs))
    player_logs = {job: df for job, df in zip(log_jobs, logs) if df is not None and not df.empty}
    sched = pd.DataFrame([(j[1], d.isoformat()) for j, ds in zip(sched_jobs, sdates) for d in ds], columns=["ABBR", "DATE"])
    if sched.empty or not player_logs:
        raise ValueError("ESPN returned no usable logs/schedules")
    frame = build_backtest_frame(player_logs, sched)
    if frame.empty:
        raise ValueError("no rotation-player games after filtering")
    return frame


# --------------------------------------------------------------------------------------
# Injuries + usage redistribution, and stat-specific opponent factors
#
# Math (every constant below is a named assumption you can tune):
#   Absent player j frees M_j minutes and X_j = rate_j * M_j of a stat per game.
#   1. Minutes: receiver k gets dM[j,k] = M_j * omega_k, omega_k ~ a_k * M_k * max(40 - M_k, 4)  (headroom-weighted)
#   2. Stat that extra minutes do NOT already cover: E_j = max(X_j - sum_k rate_k * dM[j,k], 0)
#   3. Absorbed: dX[j,k] = alpha_s * E_j * share_k; share_k ~ a_k * usage possessions (points) or own production (others)
#   4. Rate lift for k: dR[j,k] = dX[j,k] / (rate_k * (M_k + dM[j,k]))
#   5. Net effect of j on the evaluated player i: (q_j - f_j) * D_j, where q_j = P(j misses tonight) and f_j = the share
#      of i's baseline built from games j missed. f_j removes double counting (a star who already missed all of this
#      season is partly baked into the baseline) and makes a RETURNING teammate pull usage back down.
#   USG% = 100 * (FGA + 0.44*FTA + TOV) * 48 / (MIN * team possessions used per game)   [48 = TeamMIN/5]
# --------------------------------------------------------------------------------------
INJURY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
USAGE_STATS: List[str] = ["POINTS", "REBOUNDS", "ASSISTS", "3-POINTERS MADE", "STEALS", "BLOCKS"]
USAGE_BASED = {"POINTS"}            # absorption shares follow usage possessions; other stats follow own production
ABSORB: Dict[str, float] = {"POINTS": 0.85, "REBOUNDS": 0.90, "ASSISTS": 0.75, "3-POINTERS MADE": 0.75,
                            "STEALS": 0.50, "BLOCKS": 0.50}
COMBO_PARTS: Dict[str, List[str]] = {
    "PTS + REB + AST": ["POINTS", "REBOUNDS", "ASSISTS"], "PTS + AST": ["POINTS", "ASSISTS"],
    "PTS + REB": ["POINTS", "REBOUNDS"], "REB + AST": ["REBOUNDS", "ASSISTS"],
}
ROTATION_MIN, MIN_CAP, HEADROOM_FLOOR, MAX_MIN_SHIFT = 10.0, 40.0, 4.0, 10.0
USAGE_MULT_BOUNDS: Tuple[float, float] = (0.80, 1.40)
MAX_CELL_LIFT = 0.60
ABBR_ALIAS: Dict[str, str] = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BKLN": "BKN"}
OPP_SHRINK_G, OPP_STAT_BOUNDS, OPP_BLEND = 12.0, (0.88, 1.12), 0.5
DEFAULT_ADJ: Dict[str, Any] = {"injuries": True, "opp_stat": True, "vegas": True, "absorb_scale": 1.0,
                               "manual_out": [], "manual_q": [], "manual_in": [], "role_auto": True, "role_changed": [],
                               "per_stat_prior": True, "n0_by_stat": None}


def _status_to_p_out(status: str, text: str) -> float:
    """Probability a listed player misses the game, from the ESPN status/comment text."""
    s, t = status.lower(), text.lower()
    if "out" in s or "suspend" in s:
        return 1.0
    if "doubtful" in s or "doubtful" in t:
        return 0.85
    if "probable" in s or "probable" in t:
        return 0.10
    if "questionable" in s or "questionable" in t or "day" in s:
        return 0.50
    return 0.0


def _athlete_id(ath: Dict[str, Any]) -> str:
    """Athlete id from an ESPN record (id, uid, $ref or link), '' if none."""
    v = ath.get("id")
    if v and str(v).isdigit():
        return str(v)
    links = " ".join(str(l.get("href", "")) for l in ath.get("links", []) if isinstance(l, dict))
    blob = " ".join(str(ath.get(k, "")) for k in ("uid", "guid", "$ref")) + " " + links
    m = re.search(r"~a:(\d+)", blob) or re.search(r"/athletes/(\d+)", blob) or re.search(r"/id/(\d+)", blob)
    return m.group(1) if m else ""


def _status_text(v: Any) -> str:
    """Status field may be a string or a dict with name/description."""
    if isinstance(v, dict):
        return str(v.get("description") or v.get("name") or v.get("type") or "")
    return str(v or "")


INJ_COLS = ["PID", "NAME", "STATUS", "P_OUT"]


def _parse_league_injuries(data: Any) -> pd.DataFrame:
    """Any dict that has an 'athlete' and a 'status' is one injury entry (structure-agnostic)."""
    rows: List[Dict[str, Any]] = []
    for d in _walk_json(data):
        ath = d.get("athlete")
        if not isinstance(ath, dict) or "status" not in d:
            continue
        pid = _athlete_id(ath)
        name = str(ath.get("displayName") or ath.get("fullName") or ath.get("shortName") or "")
        if not pid and not name:
            continue
        typ = d.get("type") if isinstance(d.get("type"), dict) else {}
        status = _status_text(d.get("status")).strip() or _status_text(typ).strip()
        text = f"{_status_text(typ)} {d.get('shortComment', '')} {d.get('longComment', '')}"
        rows.append({"PID": pid, "NAME": name, "STATUS": status, "P_OUT": _status_to_p_out(status, text)})
    return pd.DataFrame(rows, columns=INJ_COLS)


def _parse_roster_injuries(data: Any) -> pd.DataFrame:
    """Athlete records on a team roster carry their own 'injuries' list."""
    rows: List[Dict[str, Any]] = []
    for d in _walk_json(data):
        inj = d.get("injuries")
        if not isinstance(inj, list) or not inj or not isinstance(inj[0], dict):
            continue
        pid = _athlete_id(d)
        name = str(d.get("fullName") or d.get("displayName") or "")
        if not pid and not name:
            continue
        first = inj[0]
        typ = first.get("type") if isinstance(first.get("type"), dict) else {}
        status = _status_text(first.get("status")).strip() or _status_text(typ).strip()
        text = f"{_status_text(typ)} {first.get('shortComment', '')} {first.get('longComment', '')}"
        rows.append({"PID": pid, "NAME": name, "STATUS": status, "P_OUT": _status_to_p_out(status, text)})
    return pd.DataFrame(rows, columns=INJ_COLS)


@st.cache_data(ttl=600, show_spinner=False)
def load_injuries() -> Tuple[pd.DataFrame, bool]:
    """League-wide ESPN injury report and whether the request succeeded."""
    try:
        resp = requests.get(INJURY_URL, headers=ESPN_HEADERS, timeout=10)
        resp.raise_for_status()
        df = _parse_league_injuries(resp.json())
        return df, bool(len(df))          # a league-wide report is never empty in season; empty means the parse failed
    except Exception:
        return pd.DataFrame(columns=INJ_COLS), False


@st.cache_data(ttl=600, show_spinner=False)
def load_team_injuries(tid: str) -> Tuple[pd.DataFrame, bool]:
    """Injuries attached to a team's roster entries (second, independent source) and whether the request succeeded."""
    try:
        resp = requests.get(TEAM_ROSTER_URL.format(tid=tid), headers=ESPN_HEADERS, timeout=10)
        resp.raise_for_status()
        return _parse_roster_injuries(resp.json()), True
    except Exception:
        return pd.DataFrame(columns=INJ_COLS), False


@st.cache_data(ttl=21600, show_spinner=False)
def _cached_team_roster(tid: str) -> List[Tuple[str, str]]:
    """One team's roster (cached 6 h). Retries a flaky ESPN call; RAISES if it still fails, so a failure is never cached."""
    last: Optional[Exception] = None
    for attempt in range(3):
        try:
            roster = _roster(tid)
            if roster:
                return roster
            last = ValueError("empty roster")
        except Exception as e:
            last = e
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"ESPN roster for team {tid} unavailable: {last}")


def load_all_rosters() -> Dict[str, List[Tuple[str, str]]]:
    """Team id -> [(player id, name)] for all 30 teams. A team whose fetch fails is empty NOW but retried next call (never cached)."""
    meta = load_team_meta()

    def safe(tid: str) -> List[Tuple[str, str]]:
        try:
            return _cached_team_roster(tid)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as ex:
        rosters = list(ex.map(lambda m: safe(m[0]), meta))
    return {m[0]: r for m, r in zip(meta, rosters)}


def load_game_rosters(game_teams: List[str]) -> Dict[str, Optional[List[Tuple[str, str]]]]:
    """Rosters of just the two teams in the selected game, keyed by the game's team names (None = that fetch failed).
    Raises only if neither roster could be fetched."""
    meta = load_team_meta()
    out: Dict[str, Optional[List[Tuple[str, str]]]] = {}
    last: Optional[Exception] = None
    for team in game_teams:
        tid = next((t for t, nm in meta if nickname(nm) == nickname(team)), None)
        try:
            if tid is None:
                raise RuntimeError(f"No ESPN team matches '{team}'")
            out[team] = _cached_team_roster(tid)
        except Exception as e:
            out[team], last = None, e
    if all(v is None for v in out.values()):
        raise RuntimeError(str(last) if last else "no rosters")
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def cached_player_id(name: str) -> Optional[str]:
    """ESPN athlete id for a player name (cached)."""
    return _espn_find_player_id(name)


def _blend(pairs: List[Tuple[float, float]]) -> float:
    """Weighted mean of (weight, value) pairs."""
    w = sum(p[0] for p in pairs)
    return sum(p[0] * p[1] for p in pairs) / w if w > 0 else 0.0


def profile_row(pid: str, name: str, logs: pd.DataFrame, n0_rate: float = N_PRIOR_RATE, n0_min: float = N_PRIOR_MIN) -> Optional[Dict[str, Any]]:
    """One roster player's blended (this season + shrunk last season) minutes, per-minute rates and games-played dates."""
    played = logs[pd.to_numeric(logs["MINUTES"], errors="coerce") > 0].copy()
    if played.empty:
        return None
    for c in ("FGA", "FTA", "TOV"):
        if c not in played:
            played[c] = 0.0
    played["POSS"] = played["FGA"] + 0.44 * played["FTA"] + played["TOV"]
    cols = USAGE_STATS + ["POSS"]
    sums = played.groupby("SEASON")[cols + ["MINUTES"]].sum()
    cnt = played.groupby("SEASON").size()
    n = int(cnt.get("current", 0))
    has_c, has_p = "current" in sums.index, "prior" in sums.index
    r0, m0 = (n0_rate if has_p else 0.0), (n0_min if has_p else 0.0)
    rates = {}
    for c in cols:
        pairs = []
        if has_c:
            pairs.append((float(n), float(sums.loc["current", c] / sums.loc["current", "MINUTES"])))
        if has_p:
            pairs.append((r0 if has_c else 1.0, float(sums.loc["prior", c] / sums.loc["prior", "MINUTES"])))
        rates["R_" + c] = _blend(pairs)
    mins: List[Tuple[float, float]] = []
    if has_c:
        mins.append((float(n), float(played.loc[played["SEASON"] == "current", "MINUTES"].mean())))
    if has_p:
        mins.append((m0 if has_c else 1.0, float(played.loc[played["SEASON"] == "prior", "MINUTES"].tail(20).mean())))
    return {"PID": pid, "NAME": name, "N_CUR": n, "MIN": _blend(mins), **rates,
            "DATES": tuple(played.loc[played["SEASON"] == "current", "DATE"])}


@st.cache_data(ttl=3600, show_spinner=False)
def load_team_profile(tid: str) -> pd.DataFrame:
    """Rotation profile for every player on a team (blended minutes, per-minute rates, USG%)."""
    roster = _roster(tid)

    def fetch(item: Tuple[str, str]) -> Optional[pd.DataFrame]:
        try:
            return _finalize_logs(pd.concat([_espn_fetch_logs(item[0], None), _espn_fetch_logs(item[0], PRIOR_ESPN_SEASON)], ignore_index=True))
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        logs = list(ex.map(fetch, roster))
    rows = [r for (pid, nm), df in zip(roster, logs) if df is not None and not df.empty
            for r in [profile_row(pid, nm, df)] if r is not None]
    prof = pd.DataFrame(rows)
    if prof.empty:
        return prof
    team_poss = float((prof["R_POSS"] * prof["MIN"]).sum())
    prof["USG"] = 100.0 * prof["R_POSS"] * 48.0 / max(team_poss, 1e-9)
    return prof


POS_AFFINITY: Dict[Tuple[str, str], float] = {("G", "G"): 3.0, ("F", "F"): 3.0, ("C", "C"): 3.0,
                                              ("G", "F"): 1.5, ("F", "G"): 1.5, ("F", "C"): 1.5, ("C", "F"): 1.5}


def position_affinity(groups: Sequence[Optional[str]]) -> np.ndarray:
    """(K, K) weight for absent j -> receiver k: 3 for the same position group (the likely replacement), 1.5 for a neighbouring group
    (G-F, F-C), 1 otherwise or when a position is unknown."""
    g = list(groups)
    return np.array([[POS_AFFINITY.get((a, b), 1.0) if a and b else 1.0 for b in g] for a in g], dtype=float)


def absence_effects(M: np.ndarray, R: np.ndarray, W: np.ndarray, a: np.ndarray, absorb: np.ndarray,
                    affinity: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    For every candidate-absent player j (rows) and receiver k (cols):
    dM[j,k] minutes shifted to k, dR[j,k,s] fractional per-minute rate lift for stat s. Shapes: M (K,), R (K,S), W (K,S), a (K,).
    `affinity` (K, K) steers an absent player's minutes (weight x affinity) and shots (weight x sqrt(affinity)) toward teammates
    at his position, since the next man up at that spot takes most of them; None = spread across the roster by playing time only.
    """
    K = len(M)
    off = 1.0 - np.eye(K)
    aff = np.ones((K, K)) if affinity is None else np.asarray(affinity, dtype=float)
    wmin = a * M * np.maximum(MIN_CAP - M, HEADROOM_FLOOR)
    omega = wmin[None, :] * off * aff
    omega = omega / np.maximum(omega.sum(1, keepdims=True), 1e-9)
    dM = np.minimum(M[:, None] * omega, np.maximum(MIN_CAP - M, 0.0)[None, :])
    leftover = np.maximum(R * M[:, None] - dM @ R, 0.0)
    wshare = (a[:, None] * W)[None, :, :] * (off * np.sqrt(aff))[:, :, None]
    share = wshare / np.maximum(wshare.sum(1, keepdims=True), 1e-9)
    dX = absorb[None, None, :] * leftover[:, None, :] * share
    dR = dX / np.maximum((M[None, :] + dM)[:, :, None] * np.maximum(R, 1e-4)[None, :, :], 1e-9)
    return dM, np.minimum(dR, MAX_CELL_LIFT)


def presence_matrix(cur_dates: np.ndarray, player_dates: List[Tuple[str, ...]]) -> np.ndarray:
    """(K, n) bool: did teammate k play on each of the evaluated player's recent game dates?"""
    K = len(player_dates)
    present = np.zeros((K, len(cur_dates)), dtype=bool)
    if len(cur_dates) == 0 or K == 0:
        return present
    idx = np.repeat(np.arange(K), [len(d) for d in player_dates])
    if idx.size == 0:
        return present
    dts = np.concatenate([np.asarray(d, dtype=object) for d in player_dates])
    col = {d: c for c, d in enumerate(cur_dates)}
    hit = np.fromiter((x in col for x in dts), dtype=bool, count=len(dts))
    present[idx[hit], np.fromiter((col[x] for x in dts[hit]), dtype=int, count=int(hit.sum()))] = True
    return present


def absent_fractions(present: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per teammate: EWMA-weighted share of the evaluated player's recent games the teammate missed."""
    return ((~present) * weights[None, :]).sum(1) if present.shape[1] else np.zeros(present.shape[0])


def missed_streak(present: np.ndarray) -> np.ndarray:
    """Per teammate: number of consecutive most-recent games missed."""
    return np.cumprod((~present)[:, ::-1], axis=1).sum(1) if present.shape[1] else np.zeros(present.shape[0], dtype=int)


def injury_adjustment(player_name: str, stat_col: str, cur: pd.DataFrame, cfg: Dict[str, Any],
                      n0: Tuple[float, float], has_prior: bool) -> Dict[str, Any]:
    """Minutes shift + usage multiplier for the evaluated player from injured / returning teammates."""
    out: Dict[str, Any] = {"minutes_extra": 0.0, "usage_mult": 1.0, "table": [], "notes": [], "usg": None, "team": None,
                           "listed": [], "feed_ok": True, "checked": False, "self_status": ""}
    pid = cached_player_id(player_name)
    if not pid:
        out["notes"].append("Injury adjustment skipped: could not resolve the player on ESPN.")
        return out
    tid = next((t for t, r in load_all_rosters().items() if any(p == pid for p, _ in r)), None)
    if tid is None:
        out["notes"].append("Injury adjustment skipped: player not found on a current roster.")
        return out
    prof = load_team_profile(tid).reset_index(drop=True)
    if prof.empty or pid not in set(prof["PID"]):
        out["notes"].append("Injury adjustment skipped: teammate profile unavailable.")
        return out
    i = int(np.flatnonzero(prof["PID"].to_numpy() == pid)[0])
    K = len(prof)
    out["team"] = next((nm for t, nm in load_team_meta() if t == tid), None)

    # injury report: league feed + the team's roster entries, matched by athlete id or cleaned name
    league, ok1 = load_injuries()
    roster_inj, ok2 = load_team_injuries(tid)
    out["feed_ok"] = feed_ok = bool(ok1 or (ok2 and not roster_inj.empty))
    feed = pd.concat([league, roster_inj], ignore_index=True)
    names = prof["NAME"].map(_clean_name)
    q, status, listed = np.zeros(K), [""] * K, np.zeros(K, dtype=bool)
    if not feed.empty:
        feed = feed.assign(KEY=feed["NAME"].map(_clean_name)).sort_values("P_OUT", ascending=False)
        by_pid = feed[feed["PID"] != ""].drop_duplicates("PID").set_index("PID")
        by_key = feed[feed["KEY"] != ""].drop_duplicates("KEY").set_index("KEY")
        p1 = prof["PID"].map(by_pid["P_OUT"]).fillna(-1.0).to_numpy(float)
        p2 = names.map(by_key["P_OUT"]).fillna(-1.0).to_numpy(float)
        listed = (p1 >= 0) | (p2 >= 0)
        q = np.maximum(np.maximum(p1, p2), 0.0)
        status = [a or b for a, b in zip(prof["PID"].map(by_pid["STATUS"]).fillna(""), names.map(by_key["STATUS"]).fillna(""))]
    for key, val, tag in (("manual_q", 0.5, "QUESTIONABLE (manual)"), ("manual_out", 1.0, "OUT (manual)"), ("manual_in", 0.0, "ACTIVE (manual)")):
        hit = names.isin({_clean_name(x) for x in cfg.get(key, [])}).to_numpy()
        q, listed = np.where(hit, val, q), listed | hit
        status = [tag if h else s for h, s in zip(hit, status)]

    n = len(cur)
    present = presence_matrix(cur["DATE"].to_numpy(dtype=object), list(prof["DATES"]))
    inferred = np.zeros(K, dtype=bool)
    if not feed_ok:                       # no injury data at all: assume long absences continue
        inferred = (missed_streak(present) >= 3) & ~listed
        q = np.where(inferred, 0.75, q)
        out["notes"].append("Injury feed unavailable: teammates who missed the last 3+ games are counted 75% likely out. "
                            "Add names in the injury settings to override.")
    out["checked"] = True
    out["self_status"] = (status[i] or "listed") if q[i] > 0 else ""
    if q[i] > 0:
        out["notes"].append(f"ESPN lists {player_name} as {status[i] or 'injured'}; the projection assumes he plays.")
    q[i] = 0.0
    a = 1.0 - q
    M = prof["MIN"].to_numpy(float)
    R = prof[["R_" + s for s in USAGE_STATS]].to_numpy(float)
    poss = (prof["R_POSS"].to_numpy(float) * M)[:, None]
    W = np.where(np.array([s in USAGE_BASED for s in USAGE_STATS])[None, :], poss, R * M[:, None])
    absorb = np.minimum(np.array([ABSORB[s] for s in USAGE_STATS]) * float(cfg.get("absorb_scale", 1.0)), 1.0)
    groups = _profile_groups(prof["NAME"])
    dM, dR = absence_effects(M, R, W, a, absorb, position_affinity(groups))

    w = ewma_weights(n) if n else np.array([])
    f_core = absent_fractions(present, w)
    r0, m0 = (n0[0] if has_prior else 0.0), (n0[1] if has_prior else 0.0)
    f_rate, f_min = f_core * n / max(n + r0, 1e-9), f_core * n / max(n + m0, 1e-9)
    rot = (M >= ROTATION_MIN).astype(float)
    rot[i] = 0.0
    net_rate, net_min = (q - f_rate) * rot, (q - f_min) * rot

    out["listed"] = [{"name": str(prof.loc[j, "NAME"]), "status": status[j] or "listed", "p_out": float(q[j]),
                      "mpg": float(M[j])}
                     for j in np.flatnonzero(listed) if j != i]
    parts = COMBO_PARTS.get(stat_col, [stat_col])
    pidx = [USAGE_STATS.index(s) for s in parts if s in USAGE_STATS]
    if not pidx:
        return out
    base = R[i, pidx] / max(R[i, pidx].sum(), 1e-9)
    per_j = (dR[:, i, :][:, pidx] * base[None, :]).sum(1)
    lift = float((net_rate * per_j).sum())
    minutes_extra = float(np.clip((net_min * dM[:, i]).sum(), -MAX_MIN_SHIFT, MAX_MIN_SHIFT))
    usage_mult = float(np.clip(1.0 + lift, *USAGE_MULT_BOUNDS))
    out.update(minutes_extra=minutes_extra, usage_mult=usage_mult, usg=float(prof.loc[i, "USG"]),
               effect_pct=usage_mult * (1.0 + minutes_extra / max(float(M[i]), 1.0)) - 1.0)
    out["key_out"] = key_absence(prof, i, q, M, cur, present, stat_col, status)
    show = np.flatnonzero((np.abs(net_rate) > 0.02) | (np.abs(net_min) > 0.02))
    for j in show[np.argsort(-np.abs(net_rate[show] * per_j[show]))]:
        if q[j] >= 0.99:
            label = "OUT"
        elif q[j] > 0:
            label = f"{q[j]:.0%} to miss" + (" (inferred)" if inferred[j] else "")
        else:
            label = "Not listed: treated as returning (missed recent games)"
        out["table"].append({"Teammate": prof.loc[j, "NAME"], "Status": label,
                             "USG%": round(float(prof.loc[j, "USG"]), 1), "MPG": round(float(M[j]), 1),
                             "Recent games missed": f"{f_core[j]:.0%}",
                             "Weight": round(float(net_rate[j]), 2),
                             "Minutes effect": round(float(net_min[j] * dM[j, i]), 2),
                             "Stat effect %": round(float(net_rate[j] * per_j[j]) * 100.0, 1)})
    return out


KEY_OUT_P, KEY_OUT_USG, KEY_OUT_MIN = 0.75, 20.0, 24.0     # who counts as a key absence (likely out, real role)
WITHOUT_K = 4.0                                            # pseudo-games of the model's view when blending the "without him" split


def _profile_groups(names: pd.Series) -> List[Optional[str]]:
    """Position group (G / F / C) of each roster name; None when ESPN doesn't list it."""
    import nba_matchups as nm
    return [nm.position_group(position_of(str(n))) for n in names]


def key_absence(prof: pd.DataFrame, i: int, q: np.ndarray, M: np.ndarray, cur: pd.DataFrame, present: np.ndarray, stat_col: str,
                status: List[str]) -> Optional[Dict[str, Any]]:
    """The most important teammate likely out tonight (P(out) >= 75% and USG >= 20% or 24+ mpg), with the evaluated player's own
    "without him" split this season: games since that teammate's first game this season in which he didn't play.
    None when no such teammate is out."""
    usg = prof["USG"].to_numpy(float)
    cand = [j for j in range(len(prof)) if j != i and q[j] >= KEY_OUT_P and (usg[j] >= KEY_OUT_USG or M[j] >= KEY_OUT_MIN)]
    if not cand:
        return None
    j = max(cand, key=lambda k: q[k] * usg[k] * M[k])
    dates = cur["DATE"].astype(str).to_numpy()
    mine = sorted(d for d in prof.loc[j, "DATES"] if dates.size and d >= dates.min())
    without = np.zeros(len(cur), dtype=bool)
    if mine and present.shape[1] == len(cur):
        without = (~present[j]) & (dates > mine[0])
    elif not mine and present.shape[1] == len(cur):
        without = ~present[j]                                   # he hasn't played at all this season
    w, x, m = cur[without], cur[stat_col].to_numpy(float), cur["MINUTES"].to_numpy(float)
    n_w = int(without.sum())
    split = {"n": n_w, "avg": float(x[without].mean()) if n_w else None, "minutes": float(m[without].mean()) if n_w else None,
             "rate": float(x[without].sum() / max(m[without].sum(), 1e-9)) if n_w else None,
             "with_avg": float(x[~without].mean()) if (~without).any() else None, "dates": list(w["DATE"].astype(str))}
    return {"name": str(prof.loc[j, "NAME"]), "status": status[j] or "OUT", "p_out": float(q[j]), "usg": float(usg[j]),
            "mpg": float(M[j]), "without": split}


def this_season_avg(played: pd.DataFrame, stat_col: str) -> Optional[float]:
    vals = played[played["SEASON"] == "current"][stat_col].to_numpy(float)
    return float(np.mean(vals)) if len(vals) else None


def stat_prior_weights(stat_col: str, prior_weights: Optional[Tuple[float, float]], cfg: Mapping[str, Any]) -> Tuple[float, float]:
    """
    Last-season weights (rate, minutes) for this stat, in pseudo-games:
        rate    = per-stat calibrated weight (cfg['n0_by_stat'] or N_PRIOR_RATE_BY_STAT) when per-stat weights are on,
                  else the slider value; stats without their own weight use the slider value
        minutes = the slider value (one weight for minutes)"""
    rate, minutes = (float(x) for x in (prior_weights or (N_PRIOR_RATE, N_PRIOR_MIN)))
    if cfg.get("per_stat_prior", True):
        rate = float((cfg.get("n0_by_stat") or N_PRIOR_RATE_BY_STAT).get(stat_col, rate))
    return rate, minutes


def role_shift(cur_m: np.ndarray, pri_m: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Detect a new role from minutes:
        recent = mean of his last ROLE_RECENT_N games this season (needs ROLE_MIN_GAMES+)
        before = mean of his last ROLE_PRIOR_N games last season
        role change if |recent - before| >= max(ROLE_SHIFT_MIN, ROLE_SHIFT_FRAC * before)
    Returns {"recent", "before", "shift"} or None."""
    cur = np.asarray(cur_m, float)
    cur = cur[cur > 0]
    pri = np.asarray(pri_m, float)[-ROLE_PRIOR_N:]
    pri = pri[pri > 0]
    if len(cur) < ROLE_MIN_GAMES or len(pri) < ROLE_MIN_GAMES:
        return None
    recent, before = float(np.mean(cur[-ROLE_RECENT_N:])), float(np.mean(pri))
    shift = recent - before
    if abs(shift) < max(ROLE_SHIFT_MIN, ROLE_SHIFT_FRAC * before):
        return None
    return {"recent": recent, "before": before, "shift": shift}


def role_adjusted_weights(n0: Tuple[float, float], shift: Optional[Mapping[str, float]], manual: bool) -> Tuple[float, float]:
    """Last-season weights (rate, minutes) after a role change: minutes weight 0, rate weight x ROLE_RATE_CUT. Unchanged otherwise."""
    if not (shift or manual):
        return float(n0[0]), float(n0[1])
    return float(n0[0]) * ROLE_RATE_CUT, 0.0


def role_override_note(player: str, shift: Optional[Mapping[str, float]], manual: bool, n0: Tuple[float, float],
                       used: Tuple[float, float]) -> str:
    """Plain-English warning for the role-change override ('' when it didn't fire)."""
    if not (shift or manual):
        return ""
    why = (f"{player} is averaging {shift['recent']:.0f} min over his last games this season vs {shift['before']:.0f} last season"
           if shift else f"{player} is on your 'Role changed' list")
    return (f"🔄 New role: {why}, so last season's minutes are ignored and its per-minute rate counts half "
            f"({n0[0]:g} → {used[0]:g} pseudo-games). The projection leans on this season only.")


def role_change_warning(player: str, inj: Mapping[str, Any], side: Optional[str], line: float, season_avg: Optional[float]) -> str:
    """A loud note when the app leans Under on a player whose role grows tonight: a key teammate is out and the line sits
    well above (10%+) his season average, i.e. the market has already priced the bigger role. '' otherwise."""
    key = inj.get("key_out")
    if not key or side != "Under" or season_avg is None or line < 1.10 * season_avg:
        return ""
    w = key.get("without") or {}
    split = (f" In {w['n']} game(s) without him this season he averaged {w['avg']:.1f}." if w.get("n") else
             " He hasn't played a game without him this season, so the model has no direct evidence for the new role.")
    return (f"⚠️ Role change: {key['name']} ({key['status']}) is out, and DraftKings' line ({line:g}) is well above {player}'s season "
            f"average ({season_avg:.1f}): the market expects a bigger role. Be careful with the Under.{split}")


def blend_without(proj: "Projection", key: Optional[Mapping[str, Any]], context_mult: float) -> Tuple["Projection", Optional[Dict[str, Any]]]:
    """Blend the projection with the player's own games WITHOUT the key absent teammate:
        mu = (WITHOUT_K * mu_model + n * mu_without) / (WITHOUT_K + n),  mu_without = rate_without * minutes_without * context_mult
    (same blend for minutes; the spread is scaled with the mean). No change when there are no such games."""
    w = (key or {}).get("without") or {}
    n = int(w.get("n") or 0)
    if n == 0 or not w.get("rate") or not w.get("minutes"):
        return proj, None
    from dataclasses import replace
    mu_w = float(w["rate"]) * float(w["minutes"]) * context_mult
    wt = n / (n + WITHOUT_K)
    mu = max((1.0 - wt) * proj.mu + wt * mu_w, 0.05)
    minutes = (1.0 - wt) * proj.minutes + wt * float(w["minutes"])
    info = {"n": n, "weight": wt, "mu_model": proj.mu, "mu_without": mu_w, "mu": mu, "minutes": minutes}
    return replace(proj, mu=mu, sigma=proj.sigma * mu / max(proj.mu, 1e-9), minutes=minutes), info


def compute_opp_allowed(games: pd.DataFrame, stat_cols: List[str], min_games: int = 3) -> pd.DataFrame:
    """Production allowed by each opponent relative to each opposing player's own average (1.00 = league average)."""
    g = games[games.groupby("PID")["DATE"].transform("size") >= min_games]
    if g.empty:
        return pd.DataFrame()
    base = g.groupby("PID")[stat_cols].transform("mean")
    num, den = g.groupby("OPP")[stat_cols].sum(), base.groupby(g["OPP"]).sum()
    out = (num / den.replace(0, np.nan)).fillna(1.0)
    out["G"] = g.groupby("OPP")["DATE"].nunique()
    return out


def _opp_abbr(series: pd.Series) -> pd.Series:
    """'vs. BOS' / '@ GS' -> canonical abbreviation."""
    return series.astype(str).str.split().str[-1].str.upper().replace(ABBR_ALIAS)


@st.cache_data(ttl=21600, show_spinner="Loading league game logs for matchup splits (one-time, about 30-60s)...")
def load_league_games() -> pd.DataFrame:
    """Every rotation player's game log this and last season, with the opponent abbreviation (cached once)."""
    pids = [pid for r in load_all_rosters().values() for pid, _ in r]

    def fetch(pid: str) -> Optional[pd.DataFrame]:
        try:
            df = _finalize_logs(_espn_fetch_logs(pid, None))
            return df.assign(PID=pid) if not df.empty else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        frames = [f for f in ex.map(fetch, pids) if f is not None]
    if not frames:
        raise ValueError("no league game logs available")
    games = pd.concat(frames, ignore_index=True)
    return games[games["MINUTES"] >= ROTATION_MIN].assign(OPP=lambda d: _opp_abbr(d["OPPONENT"]))


@st.cache_data(ttl=21600, show_spinner=False)
def load_opp_allowed() -> pd.DataFrame:
    """Per opponent and stat: how much it allows rotation players relative to their own normal (season-long)."""
    return compute_opp_allowed(load_league_games(), list(STAT_COL.values()))


@st.cache_data(ttl=21600, show_spinner=False)
def load_opp_allowed_recent() -> pd.DataFrame:
    """Same index, but only each opponent's last RECENT_GAMES games."""
    return compute_opp_allowed_recent(load_league_games(), list(STAT_COL.values()), RECENT_GAMES)


def opp_stat_detail(opponent: str, stat_col: str, allowed: pd.DataFrame, played_cur: pd.DataFrame,
                    recent: Optional[pd.DataFrame] = None) -> Optional[Dict[str, Any]]:
    """Opponent's stat-specific multiplier, rank (1 = softest), and the player's own top/bottom-10 defense splits."""
    abbr = next((_opp_abbr(pd.Series([ab])).iloc[0] for _, nm, ab in load_team_abbr_meta() if nm == opponent), None)
    if abbr is None or abbr not in allowed.index or stat_col not in allowed:
        return None
    f, g = float(allowed.loc[abbr, stat_col]), float(allowed.loc[abbr, "G"])
    mult = float(np.clip(1.0 + g / (g + OPP_SHRINK_G) * (f - 1.0), *OPP_STAT_BOUNDS))
    rank = allowed[stat_col].rank(ascending=False, method="min")
    n_teams = len(allowed)
    r = _opp_abbr(played_cur["OPPONENT"]).map(rank) if len(played_cur) else pd.Series(dtype=float)
    soft, tough = played_cur.loc[r <= 10, stat_col], played_cur.loc[r > n_teams - 10, stat_col]
    recent_rank = None
    if recent is not None and abbr in recent.index and stat_col in recent:
        recent_rank = int(recent[stat_col].rank(ascending=False, method="min")[abbr])
    return {"abbr": abbr, "factor": f, "games": int(g), "mult": mult, "rank": int(rank[abbr]), "n_teams": n_teams,
            "recent_rank": recent_rank,
            "soft_avg": float(soft.mean()) if len(soft) else None, "soft_n": int(len(soft)),
            "tough_avg": float(tough.mean()) if len(tough) else None, "tough_n": int(len(tough))}


def _split_names(text: str) -> List[str]:
    """'A, B ,C' -> ['A', 'B', 'C']."""
    return [x.strip() for x in str(text).split(",") if x.strip()]


# --------------------------------------------------------------------------------------
# Model math & Automated Contextual Checks
# --------------------------------------------------------------------------------------
@dataclass
class Projection:
    mu: float
    sigma: float
    minutes: float
    n_current: int
    n_prior: int
    opp_mult: float
    share_rate: float = 0.0     # fraction of the per-minute-rate estimate that comes from last season
    share_min: float = 0.0      # fraction of the minutes estimate that comes from last season
    usage_mult: float = 1.0     # injury/usage redistribution multiplier on the per-minute rate
    extra_min: float = 0.0      # injury/usage redistribution minutes shift


def ewma_weights(n: int, decay: float = DECAY) -> np.ndarray:
    w = decay ** np.arange(n)[::-1]
    return w / w.sum()


def _cv(x: np.ndarray) -> Optional[float]:
    if len(x) < 3 or float(np.mean(x)) <= 0:
        return None
    return float(np.std(x, ddof=1) / np.mean(x))


def build_projection(cur_x: np.ndarray, cur_m: np.ndarray, pri_x: np.ndarray, pri_m: np.ndarray, opp_mult: float = 1.0,
                     n0_rate: float = N_PRIOR_RATE, n0_min: float = N_PRIOR_MIN,
                     extra_min: float = 0.0, usage_mult: float = 1.0, n_season: Optional[int] = None) -> Projection:
    """
    rate    = (N*EWMA_rate + n0_rate*last_season_rate) / (N + n0_rate)
    minutes = (N*EWMA_min  + n0_min *last_season_min ) / (N + n0_min)
    mu      = rate * (minutes + extra_min) * opp_mult * usage_mult;  spread = pooled CV * mu, widened for estimation uncertainty.
    EWMA_* use the recent window (cur_x, last WINDOW games); N = ALL games played this season (n_season, Dec 14 fix: the window
    used to cap N at WINDOW, so last season kept ~38-44% weight all year; the n0 weights were calibrated with N = games played).
    """
    n_win = len(cur_x)
    n = max(n_win, int(n_season or 0)) if n_win > 0 else 0
    has_prior = len(pri_x) > 0
    if n == 0 and not has_prior:
        raise ValueError("No usable games (current or prior season).")
    r0 = float(n0_rate) if has_prior else 0.0
    m0 = float(n0_min) if has_prior else 0.0
    if n == 0:                                   # nothing but last season to go on
        r0, m0 = max(r0, 1.0), max(m0, 1.0)
    pairs_rate: List[Tuple[float, float]] = []
    pairs_min: List[Tuple[float, float]] = []
    if n > 0:
        w = ewma_weights(n_win)
        pairs_rate.append((float(n), float(np.sum(w * cur_x) / np.sum(w * cur_m))))
        pairs_min.append((float(n), float(np.sum(w * cur_m))))
    if r0 > 0:
        pairs_rate.append((r0, float(np.sum(pri_x) / np.sum(pri_m))))
    if m0 > 0:
        pairs_min.append((m0, float(np.mean(pri_m[-20:]))))
    blend = lambda pairs: sum(w * v for w, v in pairs) / sum(w for w, _ in pairs)
    rate, minutes = blend(pairs_rate), blend(pairs_min)
    minutes = float(np.clip(minutes + extra_min, 1.0, MIN_CAP + 2.0)) if extra_min else minutes
    mu = max(rate * minutes * opp_mult * usage_mult, 0.05)
    cvs = [(w, c) for w, c in ((float(n), _cv(cur_x)), (r0, _cv(pri_x[-40:]))) if c is not None and w > 0]
    cv = sum(w * c for w, c in cvs) / sum(w for w, _ in cvs) if cvs else DEFAULT_CV
    cv = max(cv, 0.15)
    sigma = max(0.5, cv * mu) * float(np.sqrt(1.0 + 1.0 / (n + r0)))
    return Projection(mu=mu, sigma=sigma, minutes=minutes, n_current=n, n_prior=len(pri_x), opp_mult=opp_mult,
                      share_rate=r0 / (n + r0) if n + r0 > 0 else 0.0, share_min=m0 / (n + m0) if n + m0 > 0 else 0.0,
                      usage_mult=usage_mult, extra_min=extra_min)


def simulate(mu: float, sigma: float, count_stat: bool, n_sims: int = N_SIMS, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    var = sigma ** 2
    if count_stat:
        if var > mu * 1.0001:
            return rng.negative_binomial(mu ** 2 / (var - mu), mu / var, n_sims).astype(float)
        return rng.poisson(mu, n_sims).astype(float)
    return np.maximum(np.rint(rng.normal(mu, sigma, n_sims)), 0.0)


MIN_CV_PRIOR = ((28.0, 0.12), (20.0, 0.20), (0.0, 0.30))   # minutes CV by role: starter 28+ mpg, rotation 20-28, bench
MIN_SD_N0 = 5.0                                              # pseudo-games of the role prior in the minutes spread
MIN_SD_UNSEEN_ROLE = 3.0                                     # extra minutes spread when a key teammate is out and there are no games without him
MIN_DRAW_CAP = 44.0
RATE_CV_BOUNDS = (0.12, 1.20)


def minutes_sd(cur_m: np.ndarray, pri_m: np.ndarray, proj_min: float, extra_min: float = 0.0, unseen_role: bool = False) -> float:
    """
    How much tonight's minutes can swing (sd, minutes):
        s_obs  = EWMA-weighted sd of his recent minutes (this season; last season's last 20 when he has < 3 games)
        s_role = MIN_CV_PRIOR(role) * projected minutes          (bench minutes swing far more than a starter's)
        s      = sqrt((n * s_obs^2 + MIN_SD_N0 * s_role^2) / (n + MIN_SD_N0)) + 0.5 * |injury minutes shift|
                 + MIN_SD_UNSEEN_ROLE when a key teammate is out and he has no games without him yet
    clipped to [1.5, 45% of projected minutes]."""
    hist = np.asarray(cur_m, float)
    hist = hist[hist > 0]
    if len(hist) < 3:
        hist = np.asarray(pri_m, float)[-20:]
        hist = hist[hist > 0]
    n = len(hist)
    cv_role = next(cv for floor, cv in MIN_CV_PRIOR if proj_min >= floor)
    s_role = cv_role * proj_min
    if n >= 2:
        w = ewma_weights(n)
        mean = float(np.sum(w * hist))
        s_obs2 = float(np.sum(w * (hist - mean) ** 2)) * n / (n - 1)
    else:
        s_obs2 = s_role ** 2
    s = float(np.sqrt((n * s_obs2 + MIN_SD_N0 * s_role ** 2) / (n + MIN_SD_N0)))
    s += 0.5 * abs(float(extra_min)) + (MIN_SD_UNSEEN_ROLE if unseen_role else 0.0)
    return float(np.clip(s, 1.5, 0.45 * max(proj_min, 1.0)))


def rate_cv(cur_x: np.ndarray, cur_m: np.ndarray, pri_x: np.ndarray, pri_m: np.ndarray, n0: float = N_PRIOR_RATE) -> float:
    """Game-to-game spread of his PER-MINUTE rate (games with 10+ minutes), this season blended with last season's last 40 by
    sample size like the rate itself. This is the noise left once minutes are known; minutes noise is simulated separately."""
    def cv_of(x: np.ndarray, m: np.ndarray) -> Tuple[float, Optional[float]]:
        x, m = np.asarray(x, float), np.asarray(m, float)
        ok = m >= 10
        r = x[ok] / m[ok]
        return float(len(r)), (float(np.std(r, ddof=1) / np.mean(r)) if len(r) >= 3 and np.mean(r) > 0 else None)
    parts = [(w, c) for w, c in (cv_of(cur_x, cur_m), (min(float(n0), float(len(pri_x[-40:]))), cv_of(pri_x[-40:], pri_m[-40:])[1]))
             if c is not None and w > 0]
    cv = sum(w * c for w, c in parts) / sum(w for w, _ in parts) if parts else DEFAULT_CV
    return float(np.clip(cv, *RATE_CV_BOUNDS))


def simulate_with_minutes(mu: float, proj_min: float, min_sd: float, cv_rate: float, est_factor: float, count_stat: bool,
                          n_sims: int = N_SIMS, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-stage simulation, so a minutes spike or a short night is part of the odds:
        minutes_i ~ Gamma(mean = projected minutes, sd = min_sd), capped at MIN_DRAW_CAP
        mean_i    = mu * minutes_i / projected minutes            (same per-minute rate, more or fewer minutes)
        stat_i    ~ NegBin / Poisson (counts) or Normal (continuous) with mean mean_i and sd = cv_rate * mean_i * est_factor
    Returns (stat draws, minutes draws)."""
    rng = np.random.default_rng(seed)
    m0 = max(float(proj_min), 1.0)
    k = (m0 / max(min_sd, 1e-6)) ** 2
    mins = np.minimum(rng.gamma(k, m0 / k, n_sims), MIN_DRAW_CAP)
    mean = np.maximum(float(mu) * mins / m0, 1e-6)
    sd = np.maximum(float(cv_rate) * mean * float(est_factor), 1e-6)
    var = sd ** 2
    if count_stat:
        over = var > mean * 1.0001
        n_nb = np.where(over, mean ** 2 / np.maximum(var - mean, 1e-9), 1.0)
        p_nb = np.where(over, mean / np.maximum(var, 1e-9), 0.5)
        draws = np.where(over, rng.negative_binomial(n_nb, np.clip(p_nb, 1e-9, 1.0)), rng.poisson(mean))
        return draws.astype(float), mins
    return np.maximum(np.rint(rng.normal(mean, sd)), 0.0), mins


def _shot_mean(col: str, cur: pd.DataFrame, pri: pd.DataFrame, proj: Projection, pw: Tuple[float, float], mult: float,
               inj_out: Mapping[str, Any], n_season: Optional[int] = None) -> float:
    """Projected attempts of one shot type at the main model's projected minutes (same weights, multipliers, injury shift)."""
    a = build_projection(cur[col].to_numpy(float), cur["MINUTES"].to_numpy(float), pri[col].to_numpy(float),
                         pri["MINUTES"].to_numpy(float), mult, *pw,
                         extra_min=inj_out.get("minutes_extra", 0.0), usage_mult=inj_out.get("usage_mult", 1.0),
                         n_season=n_season if n_season is not None else proj.n_current)
    return float(a.mu * proj.minutes / max(a.minutes, 1e-6))


def _shot_pct(played: pd.DataFrame, pri: pd.DataFrame, made: str, att: str, shot: str,
              sub: Optional[Tuple[str, str]] = None) -> Tuple[float, float]:
    """Shrunk make % for one shot type; `sub` = (made, att) columns to subtract (twos = field goals minus threes)."""
    season = played[played["SEASON"] == "current"]
    tot = lambda d, c: float(d[c].sum()) - (float(d[sub[0] if c == made else sub[1]].sum()) if sub else 0.0)
    return shadow_models.shrunk_pct(tot(season, made), tot(season, att), tot(pri, made), tot(pri, att), shot)


def shadow_projection(stat_col: str, played: pd.DataFrame, cur: pd.DataFrame, pri: pd.DataFrame, proj: Projection,
                      pw: Tuple[float, float], mult: float, inj_out: Mapping[str, Any], line: float, m_sd: float,
                      est: float) -> Optional[Dict[str, float]]:
    """
    Shot-based shadow projection for Points or 3-Pointers Made (see shadow_models.py), on the main model's minutes,
    multipliers, injury shift and last-season weights. None for other stats or when the logs lack shot columns."""
    if stat_col == shadow_models.THREES and shadow_models.has_attempts(cur, pri):
        mu_a = _shot_mean("3PA", cur, pri, proj, pw, mult, inj_out)
        cv_a = rate_cv(cur["3PA"].to_numpy(float), cur["MINUTES"].to_numpy(float), pri["3PA"].to_numpy(float),
                       pri["MINUTES"].to_numpy(float), pw[0])
        att, _ = simulate_with_minutes(mu_a, proj.minutes, m_sd, cv_a, est, True)
        p, n_eff = _shot_pct(played, pri, "3-POINTERS MADE", "3PA", "3")
        draws = shadow_models.makes_from_attempts(att, p, n_eff)
        return {**shadow_models.summarize(draws, float(line), attempts=float(np.mean(att)), pct=p * 100.0), "_draws": draws}
    if stat_col == shadow_models.POINTS and shadow_models.has_shots(cur, pri):
        mu = {c: _shot_mean(c, cur, pri, proj, pw, mult, inj_out) for c in ("FGA", "3PA", "FTA")}
        cv_f = rate_cv(cur["FGA"].to_numpy(float), cur["MINUTES"].to_numpy(float), pri["FGA"].to_numpy(float),
                       pri["MINUTES"].to_numpy(float), pw[0])
        _, mins = simulate_with_minutes(mu["FGA"], proj.minutes, m_sd, cv_f, est, True)     # same minutes draws as the main model
        pct = {"3": _shot_pct(played, pri, "3-POINTERS MADE", "3PA", "3"),
               "2": _shot_pct(played, pri, "FGM", "FGA", "2", sub=("3-POINTERS MADE", "3PA")),
               "FT": _shot_pct(played, pri, "FTM", "FTA", "FT")}
        sim = shadow_models.simulate_points(mins, proj.minutes, mu["FGA"], mu["3PA"], mu["FTA"],
                                            shadow_models.usage_cv(cv_f * est, mu["FGA"]), pct)
        return {**shadow_models.summarize(sim["points"], float(line), fga=float(np.mean(sim["fga"])), fta=float(np.mean(sim["fta"])),
                                          three_share=float(mu["3PA"] / max(mu["FGA"], 1e-6) * 100.0),
                                          sd=float(np.std(sim["points"]))), "_draws": sim["points"]}
    return None


def implied_prob(odds: float) -> float:
    o = float(odds)
    return -o / (-o + 100.0) if o < 0 else 100.0 / (o + 100.0)


def payout(odds: float) -> float:
    o = float(odds)
    return 100.0 / abs(o) if o < 0 else o / 100.0


def devig(over_odds: float, under_odds: float) -> Tuple[float, float]:
    po, pu = implied_prob(over_odds), implied_prob(under_odds)
    return po / (po + pu), pu / (po + pu)


def prob_to_american(p: float) -> int:
    p = float(np.clip(p, 0.01, 0.99))
    return int(round(-100.0 * p / (1.0 - p))) if p >= 0.5 else int(round(100.0 * (1.0 - p) / p))


def kelly_fraction(p_win: float, p_lose: float, odds: float) -> float:
    b = payout(odds)
    full = (b * p_win - p_lose) / b
    return float(np.clip(full * KELLY_FRACTION, 0.0, KELLY_CAP))


def run_automated_context_filters(proj_minutes: float, raw_avg: float, b2b_status_str: str) -> Dict[str, Any]:
    """
    Automated pre-flight checks:
    1. Secure Volume & Usage: Checked automatically if projected minutes >= 28.0 or raw average output is robust.
    2. Clean Schedule Spot: Checked automatically if the team is NOT on the second night of a back-to-back.
    3. Rotation Minutes: checked automatically as projected minutes >= 24 (this does not measure sportsbook line movement).
    """
    secure_volume = bool(proj_minutes >= 28.0 or raw_avg >= 15.0)
    clean_schedule = bool(b2b_status_str not in ("second", "both"))
    sharp_movement = bool(proj_minutes >= 24.0)  # NOTE: a rotation-minutes check; it does not look at line movement
    
    return {
        "secure_volume": secure_volume,
        "clean_schedule": clean_schedule,
        "sharp_movement": sharp_movement,
        "all_passed": secure_volume and clean_schedule and sharp_movement
    }


def evaluate_nba_prop(player_name: str, stat_category: str, line: float, over_odds: float, under_odds: float,
                      opponent: Optional[str] = None, game_date: Optional[date] = None,
                      b2b_effects: Optional[Dict[str, Dict[str, float]]] = None,
                      prior_weights: Optional[Tuple[float, float]] = None,
                      adj_cfg: Optional[Dict[str, Any]] = None,
                      game_spread: Optional[float] = None, vegas: Optional[Dict[str, Any]] = None,
                      as_of: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate one prop. `as_of` ('YYYY-MM-DD') keeps only games before that day (model backtests: no look-ahead)."""
    try:
        cfg = {**DEFAULT_ADJ, **(adj_cfg or {})}
        for o in (over_odds, under_odds):
            if abs(float(o)) < 100:
                return {"error": f"Odds {o:g} aren't valid American odds (must be <= -100 or >= +100)."}
        stat_col = STAT_COL.get(stat_category)
        if stat_col is None:
            return {"error": f"Unknown stat category '{stat_category}'."}
        logs, err = fetch_player_logs(player_name)
        if err:
            return {"error": err}
        if as_of:
            logs = logs[logs["DATE"].astype(str) < str(as_of)]
            if logs.empty:
                return {"error": f"No games for {player_name} before {as_of}."}
        logs = logs.assign(**{stat_col: pd.to_numeric(logs[stat_col], errors="coerce")}).dropna(subset=[stat_col])
        played = logs[logs["MINUTES"] > 0]
        n_season = int((played["SEASON"] == "current").sum())        # every game this season counts toward last season's fade
        cur = played[played["SEASON"] == "current"].tail(WINDOW)
        pri = played[played["SEASON"] == "prior"]

        opp_mult, opp_note = 1.0, None
        vegas_detail: Optional[Dict[str, Any]] = None
        if opponent:
            try:
                scoring = load_team_scoring_asof(as_of) if as_of else load_team_scoring()
                opp_mult, opp_note = opp_multiplier(opponent, stat_col, scoring)
                if vegas and cfg.get("vegas", True):
                    # The market's total/spread measures tonight's scoring environment directly, so when it is available it
                    # REPLACES the season points-allowed / pace index (same weight k); the stat-specific factor still blends in below.
                    vegas_detail = vegas_environment(vegas, opponent, stat_col, scoring)
                    if vegas_detail:
                        vegas_detail["replaced_mult"] = opp_mult
                        opp_mult, opp_note = float(vegas_detail["mult"]), None
            except Exception as e:
                opp_note = f"Opponent data unavailable ({e}); no adjustment applied."
        opp_detail: Optional[Dict[str, Any]] = None
        rank_note = ("no opponent" if not opponent else
                     "matchup setting off (Model settings: stat-specific opponent factors)" if not cfg["opp_stat"] else "no opponent data")
        if opponent and cfg["opp_stat"]:
            try:
                try:
                    recent_tbl: Optional[pd.DataFrame] = None if as_of else load_opp_allowed_recent()
                except Exception:
                    recent_tbl = None
                opp_detail = opp_stat_detail(opponent, stat_col, load_opp_allowed_asof(as_of) if as_of else load_opp_allowed(), cur, recent_tbl)
                if opp_detail:
                    opp_detail["mult_old"] = opp_mult
                    opp_mult = float(np.clip(opp_mult ** (1.0 - OPP_BLEND) * opp_detail["mult"] ** OPP_BLEND, 0.88, 1.12))
                    opp_detail["mult_final"] = opp_mult
                    try:
                        if as_of:
                            raise RuntimeError("position ranks are today's table: skipped in backtests")
                        opp_detail["pos"], rank_note = position_rank_status(opp_detail["abbr"], player_name, stat_col)
                    except Exception:
                        opp_detail["pos"], rank_note = None, RANK_FAILED   # display context only: never break the evaluation
            except Exception as e:
                opp_note = f"{opp_note or ''} Stat-specific matchup data unavailable ({e}).".strip()
        b2b_state, b2b_mult, b2b_note = "unknown", 1.0, None
        game_day = game_date or _today_et()
        if opponent:
            try:
                b2b_state = b2b_status(load_team_game_dates(opponent), game_day)
                b2b_mult = b2b_multiplier(b2b_state, stat_col, (b2b_effects or {}).get("opp"))
            except Exception as e:
                b2b_note = f"Back-to-back check unavailable ({e}); no adjustment applied."
        else:
            b2b_note = "No opponent selected: opponent back-to-back check skipped."
        day_iso = game_day.isoformat()
        before = played[played["DATE"] < day_iso]
        prev_date = _iso_to_date(before["DATE"].iloc[-1]) if len(before) else None
        own_state = own_b2b_status(prev_date, game_day)
        own_mult = own_b2b_multiplier(own_state, stat_col, (b2b_effects or {}).get("own"))

        base_w = stat_prior_weights(stat_col, prior_weights, cfg)
        manual_role = _clean_name(player_name) in {_clean_name(x) for x in cfg.get("role_changed", [])}
        shift = role_shift(cur["MINUTES"].to_numpy(float), pri["MINUTES"].to_numpy(float)) if cfg.get("role_auto", True) else None
        pw = role_adjusted_weights(base_w, shift, manual_role)
        role_note = role_override_note(player_name, shift, manual_role, base_w, pw)
        inj_out: Dict[str, Any] = {"minutes_extra": 0.0, "usage_mult": 1.0, "table": [], "notes": [], "usg": None, "team": None,
                                   "listed": [], "feed_ok": True, "checked": False, "self_status": ""}
        if cfg["injuries"]:
            try:
                inj_out = injury_adjustment(player_name, stat_col, cur, cfg, pw, len(pri) > 0)
            except Exception as e:
                inj_out["notes"].append(f"Injury adjustment unavailable ({e}); none applied.")
        proj = build_projection(cur[stat_col].to_numpy(float), cur["MINUTES"].to_numpy(float),
                                pri[stat_col].to_numpy(float), pri["MINUTES"].to_numpy(float), opp_mult * b2b_mult * own_mult,
                                *pw,
                                extra_min=inj_out["minutes_extra"], usage_mult=inj_out["usage_mult"], n_season=n_season)
        proj, without_info = blend_without(proj, inj_out.get("key_out"), opp_mult * b2b_mult * own_mult)
        inj_out["without_blend"] = without_info
        count_stat = stat_col not in CONTINUOUS_STATS
        if cfg.get("minutes_uncertainty", True):
            key = inj_out.get("key_out") or {}
            unseen = bool(key) and not (key.get("without") or {}).get("n")
            m_sd = minutes_sd(cur["MINUTES"].to_numpy(float), pri["MINUTES"].to_numpy(float), proj.minutes, inj_out["minutes_extra"], unseen)
            cv_r = rate_cv(cur[stat_col].to_numpy(float), cur["MINUTES"].to_numpy(float), pri[stat_col].to_numpy(float),
                           pri["MINUTES"].to_numpy(float), pw[0])
            est = float(np.sqrt(1.0 + 1.0 / max(proj.n_current + (pw[0] if proj.n_prior else 0.0), 1.0)))
            sims, min_draws = simulate_with_minutes(proj.mu, proj.minutes, m_sd, cv_r, est, count_stat)
            minutes_range = {"sd": m_sd, "p10": float(np.percentile(min_draws, 10)), "p90": float(np.percentile(min_draws, 90)), "rate_cv": cv_r}
        else:
            sims, minutes_range = simulate(proj.mu, proj.sigma, count_stat), None
        p_over, p_under = float(np.mean(sims > line)), float(np.mean(sims < line))
        decided = max(p_over + p_under, 1e-9)
        shadow = None
        if stat_col in (shadow_models.THREES, shadow_models.POINTS):     # points: shadow test only; threes: the live model (below)
            try:
                s_sd = minutes_range["sd"] if minutes_range else minutes_sd(cur["MINUTES"].to_numpy(float), pri["MINUTES"].to_numpy(float),
                                                                            proj.minutes, inj_out["minutes_extra"], False)
                s_est = float(np.sqrt(1.0 + 1.0 / max(proj.n_current + (pw[0] if proj.n_prior else 0.0), 1.0)))
                shadow = shadow_projection(stat_col, played, cur, pri, proj, pw, opp_mult * b2b_mult * own_mult, inj_out,
                                           float(line), s_sd, s_est)
            except Exception:
                shadow = None
        three_volume = None
        if stat_col == shadow_models.THREES:
            try:                                  # recent attempts x shrunk 3P% (feeds the verdict's 3PM Under volume guard)
                three_volume = shadow_models.three_volume(cur, _shot_pct(played, pri, "3-POINTERS MADE", "3PA", "3")[0], float(line))
            except Exception:
                three_volume = None
        threes_model = points_model = None
        live = {shadow_models.THREES: THREES_SHOT_MODEL, shadow_models.POINTS: POINTS_SHOT_MODEL}.get(stat_col, False)
        if live and shadow and "_draws" in shadow:
            # Threes and points come from shots (attempts x make %): each beat the old per-minute model in its shadow test
            # (threes: 160 graded props, Nov 29; points: 599, Dec 2). The old model is retired for these stats.
            sims = shadow["_draws"]
            p_over, p_under = float(np.mean(sims > line)), float(np.mean(sims < line))
            decided = max(p_over + p_under, 1e-9)
            proj = dc_replace(proj, mu=float(np.mean(sims)), sigma=float(np.std(sims)))
            if stat_col == shadow_models.THREES:
                threes_model = {"attempts": shadow.get("attempts"), "pct": shadow.get("pct")}
            else:
                points_model = {"fga": shadow.get("fga"), "fta": shadow.get("fta"), "three_share": shadow.get("three_share")}
            shadow = None                                   # nothing left to shadow-test for this stat
        if shadow:
            shadow.pop("_draws", None)
        dv_over, dv_under = devig(over_odds, under_odds)
        ev_over = p_over * payout(over_odds) - p_under
        ev_under = p_under * payout(under_odds) - p_over
        is_over = ev_over >= ev_under
        p_w, p_l = (p_over, p_under) if is_over else (p_under, p_over)
        odds_side = over_odds if is_over else under_odds
        ev = ev_over if is_over else ev_under
        side_txt = f"{'Over' if is_over else 'Under'} {line:g}"
        p_cond = p_w / decided
        dv_side = dv_over if is_over else dv_under

        sides = {}
        for nm, pw_, pl_, od_, dv_, ev_ in (("Over", p_over, p_under, over_odds, dv_over, ev_over),
                                            ("Under", p_under, p_over, under_odds, dv_under, ev_under)):
            pc = pw_ / decided
            sides[nm] = {"odds": float(od_), "p_model": pc * 100.0, "p_market": dv_ * 100.0,
                         "edge_pp": (pc - dv_) * 100.0, "ev_pct": ev_ * 100.0}

        played_cur_all = played[played["SEASON"] == "current"]
        cur_vals = played_cur_all[stat_col].to_numpy(float)
        this_season = {"n": len(cur_vals), "avg": float(np.mean(cur_vals)) if len(cur_vals) else None,
                       "median": float(np.median(cur_vals)) if len(cur_vals) else None,
                       "over": int(np.sum(cur_vals > line)), "under": int(np.sum(cur_vals < line)),
                       "push": int(np.sum(cur_vals == line))}
        recent = played.tail(WINDOW)
        vals = recent[stat_col].to_numpy(float)
        raw_avg = float(np.mean(vals)) if len(vals) else 0.0
        
        # Automatically run contextual checks
        context_checks = run_automated_context_filters(proj.minutes, raw_avg, own_state)

        six = six_point_assess(stat_col, float(line), float(proj.mu), {nm: sides[nm]["p_market"] / 100.0 for nm in ("Over", "Under")},
                               (opp_detail or {}).get("rank"), (opp_detail or {}).get("recent_rank"),
                               (opp_detail or {}).get("n_teams"), inj_out, game_spread, "Over" if is_over else "Under", ROTATION_MIN)

        warnings: List[str] = []
        if proj.n_current < 8:
            warnings.append(f"Small sample: {proj.n_current} games this season; last season ({proj.n_prior} games) carries "
                            f"{proj.share_rate:.0%} of the per-minute rate and {proj.share_min:.0%} of minutes (see Model settings).")
        if proj.n_prior == 0:
            warnings.append("No prior-season games found; no shrinkage applied.")
        if opp_note:
            warnings.append(opp_note)
        warnings.extend(inj_out["notes"])
        role = role_change_warning(player_name, inj_out, six.get("best") if six else None, float(line), this_season_avg(played, stat_col))
        if role:
            warnings.insert(0, role)
        if role_note:
            warnings.insert(0, role_note)
        season_vals = played.loc[played["SEASON"] == "current", stat_col].to_numpy(float)
        recent5 = float(np.mean(season_vals[-5:])) if len(season_vals) else None
        season_avg = float(np.mean(season_vals)) if len(season_vals) else None
        rookie = len(pri) == 0
        if rookie:
            trend = (f" Last 5 games: {recent5:.1f} vs {season_avg:.1f} for the season" + (" (trending up: his role may be growing)."
                     if recent5 is not None and season_avg and recent5 > season_avg * 1.1 else ".")) if recent5 is not None else ""
            warnings.append("🆕 No last-season NBA games (rookie or new to the league): the role-change check can't run for him, and a "
                            "young player's role can grow fast." + trend)
        if points_model:
            warnings.append(f"🎯 Points model: about {points_model['fga']:.1f} shots ({points_model['three_share']:.0f}% threes) and "
                            f"{points_model['fta']:.1f} free throws, each at his make rate pulled toward last season and the league.")
        if threes_model:
            warnings.append(f"🎯 Threes model: about {threes_model['attempts']:.1f} three-point attempts × a {threes_model['pct']:.1f}% "
                            "make rate (this season's %, pulled toward last season and the league, since 3P% takes hundreds of tries to trust).")
        if rank_note == RANK_FAILED:
            warnings.append("Opponent-vs-position rank unavailable: the league data didn't load. The projection is unaffected; "
                            "refresh or re-evaluate to retry.")
        if b2b_note:
            warnings.append(b2b_note)
        days_rest: Optional[int] = (game_day - prev_date).days if prev_date else None
        return {
            "player_name": player_name, "mean": float(np.mean(sims)), "median": float(np.median(sims)), "minutes_range": minutes_range,
            "game_spread": game_spread,
            "verdict": "PLAY" if ev > 0 else "PASS", "best_side": side_txt, "ev_pct": ev * 100.0,
            "edge_pp": (p_cond - dv_side) * 100.0, "p_model": p_cond * 100.0, "p_market": dv_side * 100.0,
            "fair_odds": prob_to_american(p_cond), "kelly_pct": kelly_fraction(p_w, p_l, odds_side) * 100.0,
            "proj_minutes": proj.minutes, "opp_mult": proj.opp_mult, "raw_avg": raw_avg,
            "hit10": int(np.sum(vals > line)), "n10": len(vals),
            "hit5": int(np.sum(vals[-5:] > line)), "n5": len(vals[-5:]),
            "days_rest": days_rest, "warnings": warnings, "mu": proj.mu, "sides": sides,
            "context_checks": context_checks, "this_season": this_season, "six_point": six,
            "role_shift": {"auto": shift, "manual": manual_role, "weights": pw} if role_note else None,
            "shadow": shadow, "three_volume": three_volume, "rank_note": rank_note, "threes_model": threes_model, "points_model": points_model,
            "rookie": rookie, "recent5": recent5, "season_avg": season_avg,
            "prior_share": {"rate": proj.share_rate, "minutes": proj.share_min},
            "own_b2b": {"status": own_state, "mult": own_mult, "calibrated": bool(b2b_effects)},
            "b2b_calibrated": bool(b2b_effects),
            "injury": inj_out, "opp_detail": opp_detail, "vegas": vegas_detail,
            "b2b": {"status": b2b_state, "mult": b2b_mult, "opponent": opponent or "", "game_date": game_day.isoformat()},
            "season_log": [{"opp": str(a), "stat": float(v), "minutes": float(m)}
                           for a, v, m in zip(_opp_abbr(played_cur_all["OPPONENT"]), played_cur_all[stat_col], played_cur_all["MINUTES"])],
            "gamelog_details": [
                {"stat_value": float(v), "season": s, "x_label": f"{d}<br>{o}", "date": str(d), "matchup": str(o), "opp": str(a)}
                for v, s, d, o, a in zip(vals, recent["SEASON"], recent["DATE"], recent["OPPONENT"], _opp_abbr(recent["OPPONENT"]))
            ],
        }
    except Exception as e:
        return {"error": f"Evaluation error: {e}"}


# --------------------------------------------------------------------------------------
# Bet log + closing line value
# --------------------------------------------------------------------------------------
LOG_PATH = "bet_log.csv"
LOG_COLS: List[str] = [
    "ID", "TS", "GAME_DATE", "PLAYER", "STAT", "SIDE", "LINE", "ODDS", "STAKE", "OPPONENT", "OPP_B2B", "OWN_B2B",
    "P_MODEL", "P_MARKET", "EDGE_PP", "EV_PCT", "CLOSE_LINE", "CLOSE_OVER", "CLOSE_UNDER",
    "LINE_MOVE", "CLV_PP", "RESULT", "ACTUAL", "PROFIT",
]
NUM_COLS: List[str] = [
    "LINE", "ODDS", "STAKE", "P_MODEL", "P_MARKET", "EDGE_PP", "EV_PCT", "CLOSE_LINE", "CLOSE_OVER",
    "CLOSE_UNDER", "LINE_MOVE", "CLV_PP", "ACTUAL", "PROFIT",
]
EDITABLE_COLS: List[str] = ["STAKE", "CLOSE_LINE", "CLOSE_OVER", "CLOSE_UNDER", "RESULT", "ACTUAL"]
RESULT_OPTIONS: List[str] = ["Pending", "Win", "Loss", "Push"]


def _today_et() -> date:
    try:
        return datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        return datetime.now(timezone.utc).date()


def _implied_vec(odds: np.ndarray) -> np.ndarray:
    o = np.asarray(odds, dtype=float)
    return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    is_over = df["SIDE"].eq("Over").to_numpy()
    df["LINE_MOVE"] = (df["CLOSE_LINE"] - df["LINE"]) * np.where(is_over, 1.0, -1.0)
    co, cu = df["CLOSE_OVER"].to_numpy(float), df["CLOSE_UNDER"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = (np.abs(co) >= 100) & (np.abs(cu) >= 100) & (df["CLOSE_LINE"] == df["LINE"]).to_numpy()
        io_, iu_ = _implied_vec(co), _implied_vec(cu)
        q_close = np.where(is_over, io_, iu_) / (io_ + iu_)
        df["CLV_PP"] = np.where(valid, q_close * 100.0 - df["P_MARKET"].to_numpy(float), np.nan)
        odds, stake = df["ODDS"].to_numpy(float), df["STAKE"].to_numpy(float)
        b = np.where(odds < 0, 100.0 / np.abs(odds), odds / 100.0)
        res = df["RESULT"]
        df["PROFIT"] = np.select([res.eq("Win"), res.eq("Loss"), res.eq("Push")], [stake * b, -stake, 0.0], default=np.nan)
    return df


def normalize_log(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in LOG_COLS:
        if c not in df.columns:
            df[c] = np.nan if c in NUM_COLS else ""
    df = df[LOG_COLS]
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in [c for c in LOG_COLS if c not in NUM_COLS]:
        df[c] = df[c].fillna("").astype(str)
    df["RESULT"] = np.where(df["RESULT"].isin(RESULT_OPTIONS), df["RESULT"], "Pending")
    df = df[df["PLAYER"].str.strip() != ""].copy()
    missing = df["ID"].str.strip() == ""
    df.loc[missing, "ID"] = [uuid.uuid4().hex[:8] for _ in range(int(missing.sum()))]
    df = df.drop_duplicates("ID", keep="last").reset_index(drop=True)
    return recompute_derived(df)


def _read_csv_text(text: Optional[str]) -> pd.DataFrame:
    """CSV text -> all-string frame (empty frame for no text)."""
    return pd.read_csv(io.StringIO(text), dtype=str) if text and text.strip() else pd.DataFrame()


def read_log_file() -> pd.DataFrame:
    """Bet log from permanent storage if configured, else the local file."""
    try:
        return normalize_log(_read_csv_text(cloud_store.load_text(LOG_PATH, LOG_PATH)))
    except Exception:
        return normalize_log(pd.DataFrame(columns=LOG_COLS))


def save_log_file(df: pd.DataFrame) -> None:
    """Save the bet log. If permanent storage hands back a saved copy that was never loaded, merge it in (by bet ID,
    current rows win), update the session copy and save again."""
    try:
        recovered = cloud_store.save_text(LOG_PATH, df.to_csv(index=False), LOG_PATH, True)
        if recovered:
            merged = normalize_log(pd.concat([normalize_log(_read_csv_text(recovered)), df], ignore_index=True))
            st.session_state["bet_log"] = merged
            cloud_store.save_text(LOG_PATH, merged.to_csv(index=False), LOG_PATH, True)
    except Exception:
        pass


SNAP_NAME = "snapshots.csv"


def load_snapshots() -> pd.DataFrame:
    """Snapshots from permanent storage if configured, else the local file."""
    try:
        return snaps_mod.normalize(_read_csv_text(cloud_store.load_text(SNAP_NAME, snaps_mod.SNAP_PATH)))
    except Exception:
        return snaps_mod.load()


def save_snapshots(df: pd.DataFrame, force: bool = True) -> pd.DataFrame:
    """Save snapshots; if permanent storage hands back a saved copy we never loaded, merge it in and save again."""
    recovered = cloud_store.save_text(SNAP_NAME, df.to_csv(index=False), snaps_mod.SNAP_PATH, force)
    if recovered:
        try:
            df = snaps_mod.upsert(snaps_mod.normalize(_read_csv_text(recovered)), df.to_dict("records"))
            cloud_store.save_text(SNAP_NAME, df.to_csv(index=False), snaps_mod.SNAP_PATH, True)
        except Exception:
            pass
    return df


def make_bet_row(res: Dict[str, Any], ctx: Dict[str, Any], side: str, stake: float, game_date: date) -> Dict[str, Any]:
    s = res["sides"][side]
    return {
        "ID": uuid.uuid4().hex[:8], "TS": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "GAME_DATE": game_date.isoformat(), "PLAYER": ctx["player"], "STAT": ctx["stat"], "SIDE": side,
        "LINE": float(ctx["line"]), "ODDS": s["odds"], "STAKE": float(stake), "OPPONENT": ctx.get("opponent") or "",
        "OPP_B2B": res.get("b2b", {}).get("status", ""),
        "OWN_B2B": res.get("own_b2b", {}).get("status", ""), "P_MODEL": s["p_model"], "P_MARKET": s["p_market"], "EDGE_PP": s["edge_pp"], "EV_PCT": s["ev_pct"],
        "RESULT": "Pending",
    }


def add_bet(log: pd.DataFrame, row: Dict[str, Any]) -> Tuple[pd.DataFrame, bool]:
    dup = ((log["PLAYER"] == row["PLAYER"]) & (log["STAT"] == row["STAT"]) & (log["SIDE"] == row["SIDE"])
           & (log["LINE"] == row["LINE"]) & (log["GAME_DATE"] == row["GAME_DATE"])).any()
    if dup:
        return log, False
    return normalize_log(pd.concat([log, pd.DataFrame([row])], ignore_index=True)), True


def apply_board_as_closing(log: pd.DataFrame, board_summary: pd.DataFrame, stat_label: str) -> Tuple[pd.DataFrame, int]:
    if board_summary.empty:
        return log, 0
    summ = board_summary.set_index("Player")
    mask = (log["RESULT"] == "Pending") & (log["STAT"] == stat_label) & log["PLAYER"].isin(summ.index)
    if not mask.any():
        return log, 0
    log = log.copy()
    for col, src in (("CLOSE_LINE", "Line"), ("CLOSE_OVER", "Over"), ("CLOSE_UNDER", "Under")):
        log.loc[mask, col] = log.loc[mask, "PLAYER"].map(summ[src]).astype(float)
    return recompute_derived(log), int(mask.sum())


def auto_grade(log: pd.DataFrame) -> Tuple[pd.DataFrame, int, List[str]]:
    log = log.copy()
    notes: List[str] = []
    graded = 0
    today = _today_et().isoformat()
    for idx in log.index[(log["RESULT"] == "Pending") & (log["GAME_DATE"] <= today)]:
        row = log.loc[idx]
        col = STAT_COL.get(row["STAT"])
        try:
            gd = str(row["GAME_DATE"])
            nd = (date.fromisoformat(gd) + timedelta(days=1)).isoformat()
            logs, err = fetch_player_logs(row["PLAYER"])
            if err or col is None:
                notes.append(f"{row['PLAYER']}: {err or 'unknown stat'}")
                continue
            hit = logs[logs["DATE"] == gd]
            if hit.empty:
                hit = logs[logs["DATE"] == nd]
            if hit.empty:
                continue
            actual = float(hit.iloc[0][col])
            line = float(row["LINE"])
            if actual == line:
                result = "Push"
            elif (actual > line) == (row["SIDE"] == "Over"):
                result = "Win"
            else:
                result = "Loss"
            log.at[idx, "ACTUAL"], log.at[idx, "RESULT"] = actual, result
            graded += 1
        except Exception as e:
            notes.append(f"{row['PLAYER']}: {e}")
    return recompute_derived(log), graded, notes


def summarize_log(log: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    wl = log[log["RESULT"].isin(["Win", "Loss"])]
    won = wl["RESULT"].eq("Win").to_numpy(float)
    staked = float(wl["STAKE"].sum())
    clv = log["CLV_PP"].dropna()
    pm, pk = wl["P_MODEL"].to_numpy(float) / 100.0, wl["P_MARKET"].to_numpy(float) / 100.0
    stats: Dict[str, float] = {
        "bets": float(len(log)), "graded": float(log["RESULT"].isin(RESULT_OPTIONS[1:]).sum()),
        "win_pct": float(won.mean() * 100.0) if len(wl) else float("nan"),
        "units": float(log["PROFIT"].sum()),
        "roi": float(log["PROFIT"].sum() / staked * 100.0) if staked > 0 else float("nan"),
        "avg_clv": float(clv.mean()) if len(clv) else float("nan"), "pos_clv": float((clv > 0).mean() * 100.0) if len(clv) else float("nan"),
        "n_clv": float(len(clv)),
        "brier_model": float(np.mean((pm - won) ** 2)) if len(wl) else float("nan"),
        "brier_market": float(np.mean((pk - won) ** 2)) if len(wl) else float("nan"),
    }
    tmp = log.assign(_staked=np.where(log["RESULT"].isin(["Win", "Loss"]), log["STAKE"], 0.0))
    by_stat = tmp.groupby("STAT").agg(BETS=("ID", "count"), UNITS=("PROFIT", "sum"), STAKED=("_staked", "sum"),
                                      AVG_EDGE_PP=("EDGE_PP", "mean"), AVG_CLV_PP=("CLV_PP", "mean"))
    by_stat["ROI_%"] = np.where(by_stat["STAKED"] > 0, by_stat["UNITS"] / by_stat["STAKED"].replace(0, np.nan) * 100.0, np.nan)
    by_stat = by_stat.drop(columns="STAKED").round(2).reset_index()
    if len(wl):
        bins = pd.cut(wl["P_MODEL"], [0, 45, 50, 55, 60, 65, 101], right=False)
        calib = wl.assign(_bin=bins, _w=won * 100.0).groupby("_bin", observed=True).agg(
            BETS=("ID", "count"), AVG_MODEL_PCT=("P_MODEL", "mean"), ACTUAL_WIN_PCT=("_w", "mean")).round(1).reset_index()
        calib["_bin"] = calib["_bin"].astype(str)
        calib = calib.rename(columns={"_bin": "MODEL_PROB_BUCKET"})
    else:
        calib = pd.DataFrame(columns=["MODEL_PROB_BUCKET", "BETS", "AVG_MODEL_PCT", "ACTUAL_WIN_PCT"])
    return stats, by_stat, calib


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
def _metric(col: Any, label: str, value: str, tone: str = "neutral") -> None:
    color = {"neutral": "#1D4ED8", "good": "#15803d", "bad": "#b91c1c"}[tone]
    col.markdown(
        f'<div class="metric-box"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color} !important;">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _game_notes() -> Dict[str, "game_news.GameNote"]:
    """ESPN news/injury notes for today's NBA games ({} on failure so the app still renders)."""
    try:
        return game_news.game_notes()
    except Exception:
        return {}


def _md_safe(text: str) -> str:
    """Escape characters that break Streamlit markdown links/emphasis."""
    return text.replace("[", "(").replace("]", ")").replace("*", "").replace("_", " ").replace("$", "\\$")


def _game_note_detail(n: "game_news.GameNote") -> None:
    """Thesis, injury report and key headlines for one game."""
    meta = " · ".join(x for x in (n.tip_et, ("🔴 LIVE · " + n.detail) if n.state == "in" else "") if x)
    if meta:
        st.caption(meta)
    st.markdown("**Thesis**")
    st.markdown("\n".join(f"- {_md_safe(t)}" for t in n.thesis) if n.thesis else "- No line or injury news posted yet.")
    st.markdown("**Injury report** (⭐ = team leader in points, rebounds or assists)")
    cols = st.columns(2)
    for col, team in zip(cols, (n.away, n.home)):
        rows = n.injuries.get(team, [])
        body = "\n".join(f"- {_md_safe(r.label())}" for r in rows) if rows else "- Nothing listed"
        col.markdown(f"**{team}**\n\n{body}")
    st.markdown("**Key news** (coach comments, starters, minutes and status first)")
    if n.headlines:
        lines = []
        for h in n.headlines:
            tag = f"{h.team}: " if h.team else ""
            title = f"[{_md_safe(h.title)}]({h.url})" if h.url else _md_safe(h.title)
            blurb = f" — {_md_safe(h.blurb)}" if h.blurb else ""
            lines.append(f"- {tag}{title}{blurb}")
        st.markdown("\n".join(lines))
    else:
        st.caption("No recent headlines for this game.")


def render_game_notes_panel() -> None:
    """📰 NBA Game Notes: a card per game (line, stars out, back-to-backs) plus full notes for the chosen game."""
    with st.expander("📰 NBA Game Notes: injuries, rest and coach news", expanded=False):
        notes = _game_notes()
        top = st.columns([4, 1])
        if top[1].button("🔄 Refresh notes", key="gn_refresh"):
            game_news.clear()
            st.rerun()
        if not notes:
            top[0].caption("No NBA game notes right now (no games left today, or ESPN didn't answer).")
            return
        keys = list(notes)
        for i in range(0, len(keys), 4):
            cols = st.columns(4)
            for col, k in zip(cols, keys[i:i + 4]):
                n = notes[k]
                live = n.state == "in"
                label = f"🔴 LIVE · {n.detail}" if live else n.tip_et
                value = f"{n.away} {n.away_score} – {n.home_score} {n.home}" if live else f"{n.away} @ {n.home}"
                _metric(col, label, value, "good" if live else "neutral")
                if n.short:
                    col.caption(n.short)
        pick = st.selectbox("Game notes for", keys, key="gn_game",
                            format_func=lambda k: f"{notes[k].away} @ {notes[k].home} · {notes[k].tip_et}")
        _game_note_detail(notes[pick])
        st.caption("Source: ESPN (free; uses no Odds API credits). Notes refresh every 10 minutes. The thesis is "
                   "rule-based context: it never changes a verdict, so keep betting the app's side.")


def _fmt(x: float, spec: str = ".1f", suffix: str = "") -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:{spec}}{suffix}"


def _tone(x: float) -> str:
    return "neutral" if x is None or not np.isfinite(x) else ("good" if x > 0 else "bad")


AUTO_OPP = "Auto (from selected game)"


def _opp_options(game_teams: List[str]) -> List[str]:
    try:
        names = [n for _, n in load_team_meta()]
    except Exception:
        names = []
    gt = [t for t in game_teams if t]
    return [AUTO_OPP, "None"] + gt + sorted(n for n in names if n not in gt)


def render_log_form(res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    ss = st.session_state
    if ss.get("_log_uid") != res["uid"]:
        ss["log_side"] = "Over" if res["best_side"].startswith("Over") else "Under"
        ss["log_gdate"] = ctx.get("game_date") or _today_et()
        ss["_log_uid"] = res["uid"]
    st.markdown("### 📝 Log this bet")
    c1, c2, c3, c4 = st.columns(4)
    side = c1.selectbox("Side", ["Over", "Under"], key="log_side")
    stake = c2.number_input("Stake (units)", min_value=0.01, value=1.0, step=0.25, key="log_stake")
    gdate = c3.date_input("Game date (ET)", value=_today_et(), key="log_gdate")
    c4.write("")
    if c4.button("Log bet", key="log_btn"):
        row = make_bet_row(res, ctx, side, stake, gdate)
        ss["bet_log"], added = add_bet(ss["bet_log"], row)
        if added:
            save_log_file(ss["bet_log"])
            ss["editor_ver"] += 1
            st.toast(f"Logged {side} {ctx['line']:g} — {ctx['player']}")
        else:
            st.warning("That exact bet (player, stat, side, line, date) is already in your log.")


def render_b2b_alert(res: Dict[str, Any]) -> None:
    own = res.get("own_b2b") or {}
    if own.get("status") == "second":
        src = "backtested" if own.get("calibrated") else "default assumption: calibrate in the Backtest tab"
        st.warning(f"🛌 **{res['player_name']} is on the SECOND night of a back-to-back** (played yesterday). "
                   f"Projection adjusted x{own['mult']:.3f} ({src}).")
    b = res.get("b2b") or {}
    team, status, mult = b.get("opponent", ""), b.get("status", "unknown"), b.get("mult", 1.0)
    if status == "second":
        st.warning(f"🚨 **{team} is on the SECOND night of a back-to-back** (played yesterday). Projection adjusted x{mult:.3f}.")
    elif status == "both":
        st.warning(f"🚨 **{team} is on the second night of a back-to-back AND plays again tomorrow** (3-in-3 stretch). Projection adjusted x{mult:.3f}.")
    elif status == "first":
        st.info(f"⏭️ **{team} plays again tomorrow** (first game of a back-to-back). Informational only, no adjustment applied.")
    elif status == "none":
        st.caption(f"✅ {team} is rested: no game yesterday or tomorrow.")


def render_automated_checks(res: Dict[str, Any]) -> None:
    """Render automated pre-flight contextual check results as verified checkboxes."""
    checks = res.get("context_checks", {})
    v1 = checks.get("secure_volume", True)
    v2 = checks.get("clean_schedule", True)
    v3 = checks.get("sharp_movement", True)
    
    with st.expander("🔍 Step 3: Automated Contextual Reality Check (Pre-Flight Filter)", expanded=True):
        st.markdown("Automated filters running against player volume, schedule fatigue, and rotation minutes:")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.checkbox("1. Secure Volume & Usage", value=v1, disabled=True, help="Automatically verified via projected minutes and raw average volume.")
        with c2:
            st.checkbox("2. Clean Schedule Spot", value=v2, disabled=True, help="Automatically verified via team back-to-back status.")
        with c3:
            st.checkbox("3. Rotation Minutes (≥ 24 proj)", value=v3, disabled=True, help="Verified via projected minutes of at least 24. This does not measure sportsbook line movement.")
        st.caption("💡 *Note: High-volume players are less exposed to single-game variance. Back-to-back effects are estimated in the B2B Backtest tab.*")


def render_final_assessment(res: Dict[str, Any]) -> None:
    """Final assessment: six-point criteria for the better-scoring side (6/6 SHARP, 5/6 LEAN). Same result the odds table tags."""
    info = assessment_summary(res)
    if info is None:
        return
    best, other = info["best"], info["other"]
    tone = {"SHARP": "good", "LEAN": "neutral", "PASS": "bad"}[best["tier"]]
    line_txt = res["best_side"].split(" ", 1)[1] if " " in str(res["best_side"]) else ""
    st.markdown("### 🏁 Final Assessment: 6-Point Check")
    a, b, c = st.columns([1, 1, 2])
    _metric(a, f"TIER · {best['side'].upper()} {line_txt}".strip(), best["tier"], tone)
    _metric(b, f"CRITERIA FOR {best['side'].upper()}", f"{best['score']}/6", tone)
    c.caption(f"**{best['score']}/6 criteria support the {best['side']}** (6/6 = SHARP · 5/6 = LEAN · 4 or fewer = PASS). "
              f"The {other['side']} meets {other['score']}/6 ({other['tier']}). A check that can't be verified counts as failed.")
    if info["side_differs"]:
        st.info(f"The model's highest-EV side is {info['ev_side']}, but {best['side']} meets more of the six criteria.")
    if best["tier"] != "PASS" and info["side_ev_pct"] <= 0:
        st.warning(f"⚠️ {best['side']} meets the criteria but the model's EV at this price is {info['side_ev_pct']:+.1f}%. "
                   "Check the price before betting.")
    cx = res.get("context") or {}
    if cx:
        src = " (taken from the game selected in Step 2)" if cx.get("from_game") else ""
        spread = f"{cx['spread']:g}" if cx.get("spread") is not None else "not available"
        st.caption(f"Scored against: {cx.get('opponent') or 'no opponent selected'}{src} · spread: {spread}")
    for ck in best["checks"]:
        icon = "✅" if ck["passed"] else ("⚪" if not ck["verified"] else "❌")
        st.markdown(f"{icon} **{ck['label']}**: {ck['detail']}")
    st.caption(f"Defensive ranks come from what each opponent allows rotation players vs their own averages (season-long and last {RECENT_GAMES} games); "
               f"the spread is DraftKings' (blowout = {BLOWOUT_SPREAD:g}+). Thresholds live at the top of six_point.py.")


def render_matchup_injury(res: Dict[str, Any], stat_category: str) -> None:
    """Stat-specific opponent matchup and injury/usage adjustment panels."""
    od = res.get("opp_detail")
    if od:
        pos = od.get("pos")
        st.markdown("#### 🎯 Opponent vs this stat by position")
        m = st.columns(4)
        all_tone = "good" if od["rank"] <= 10 else "bad" if od["rank"] > od["n_teams"] - 10 else "neutral"
        tough_all = defense_tags.one(od["rank"], od["n_teams"])          # shown with #1 = the toughest defense
        if pos:
            who = POS_GROUP_NAMES.get(pos["group"], pos["group"]).upper()
            tough_pos = defense_tags.one(pos["rank"], pos["n_teams"])
            _metric(m[0], f"{od['abbr']} RANK VS {who} ({stat_category.upper()}, 1 = TOUGHEST)", f"#{tough_pos} of {pos['n_teams']}",
                    "good" if pos["rank"] <= 10 else "bad" if pos["rank"] > pos["n_teams"] - 10 else "neutral")
            _metric(m[1], f"ALLOWED VS NORMAL ({who})", f"{(pos['index'] - 1) * 100:+.1f}%", _tone(pos["index"] - 1))
            _metric(m[2], "ALL-PLAYER RANK (1 = TOUGHEST)", f"#{tough_all} of {od['n_teams']}", all_tone)
            tag_rank, tag_n = pos["rank"], pos["n_teams"]
        else:
            _metric(m[0], f"{od['abbr']} RANK ({stat_category.upper()}, 1 = TOUGHEST)", f"#{tough_all} of {od['n_teams']}", all_tone)
            _metric(m[1], "ALLOWED VS NORMAL", f"{(od['factor'] - 1) * 100:+.1f}%", _tone(od["factor"] - 1))
            _metric(m[2], "STAT MULT / OLD INDEX", f"x{od['mult']:.3f} / x{od['mult_old']:.3f}")
            tag_rank, tag_n = od["rank"], od["n_teams"]
        _metric(m[3], "OPP MULT USED", f"x{od['mult_final']:.3f}", _tone(od["mult_final"] - 1))
        shown_side = ((res.get("six_point") or {}).get("best")) or ""
        tag = defense_tags.tag_one(shown_side or "Over", tag_rank, tag_n, stat_category)
        if tag:
            st.markdown(f"**Matchup tag:** {tag if shown_side else tag.lstrip('✅⚠️ ')}"
                        + (f" (for the {shown_side})" if shown_side and tag[:1] in "✅⚠" else ""))
        if pos:
            st.caption(f"{res['player_name']} is listed as **{pos['abbr']}**, so he is compared with {POS_GROUP_NAMES.get(pos['group'], pos['group'])} "
                       f"(G = PG/SG, F = SF/PF/GF, C = C/FC). Rank 1 = the TOUGHEST defense: it allows the least of this stat to that position relative "
                       f"to each player's own average ({pos['n']} player-games, shrunk toward 1.00). #{pos['n_teams']} = the softest.")
            st.dataframe(defense_tags.flip_table(pd.DataFrame(pos["by_group"]), n=pos["n_teams"])
                         .assign(GROUP=lambda d: d["GROUP"].map(lambda g: f"vs {POS_GROUP_NAMES.get(g, g)}")).round(1),
                         use_container_width=True, hide_index=True)
            with st.expander(f"All {pos['n_teams']} defenses vs {POS_GROUP_NAMES.get(pos['group'], pos['group'])} for {stat_category} (1 = toughest)"):
                st.dataframe(defense_tags.flip_table(pd.DataFrame(pos["all_teams"]), n=pos["n_teams"]).round(1), use_container_width=True, hide_index=True)
        else:
            st.caption("Position ranks unavailable (ESPN doesn't list this player's position or the league logs haven't loaded), so this shows "
                       "the all-player rank.")
        bits = []
        if od["soft_avg"] is not None:
            bits.append(f"vs the 10 softest defenses: {od['soft_avg']:.1f} ({od['soft_n']} g)")
        if od["tough_avg"] is not None:
            bits.append(f"vs the 10 toughest: {od['tough_avg']:.1f} ({od['tough_n']} g)")
        st.caption(f"All-player rank: 1 = the toughest defense (allows the least of this stat relative to each opposing player's own average) ({od['games']} games of data, shrunk toward 1.00); "
                   f"stat multiplier x{od['mult']:.3f}, old index x{od['mult_old']:.3f}. The multiplier and the six-point defense check still use the all-player rank. "
                   + (" · ".join(bits) + ". Splits are context only: tiny samples." if bits else ""))
    inj = res.get("injury") or {}
    if inj.get("usg") is not None:
        st.markdown("#### 🩺 Injuries & usage")
        n = st.columns(4)
        _metric(n[0], "PLAYER USG%", f"{inj['usg']:.1f}%")
        _metric(n[1], "USAGE ADJ", f"x{inj['usage_mult']:.3f}", _tone(inj["usage_mult"] - 1))
        _metric(n[2], "MINUTES SHIFT", f"{inj['minutes_extra']:+.1f}", _tone(inj["minutes_extra"]))
        mr = res.get("minutes_range")
        _metric(n[3], "PROJ MINUTES", f"{res['proj_minutes']:.1f}" + (f" ({mr['p10']:.0f}–{mr['p90']:.0f})" if mr else ""))
        if mr:
            st.caption(f"Minutes can swing: the odds are simulated over a minutes range (80% of nights between {mr['p10']:.0f} and {mr['p90']:.0f} min, "
                       f"sd {mr['sd']:.1f}), not one fixed number, so a big-minutes night or a short one is part of the Over/Under chance.")
        key = inj.get("key_out")
        if key:
            w, b = key.get("without") or {}, inj.get("without_blend")
            text = (f"**Key absence: {with_pos(key['name'])}** ({key['status']}, {key['usg']:.0f}% usage, {key['mpg']:.0f} mpg). "
                    f"His minutes and shots go mostly to teammates at his position. ")
            if w.get("n"):
                unit = str(stat_category).lower()
                text += (f"Without him this season: **{w['avg']:.1f} {unit}** in {w['minutes']:.0f} min over {w['n']} game(s)"
                         + (f" (with him: {w['with_avg']:.1f} {unit})" if w.get("with_avg") is not None else "") + ". ")
                if b:
                    text += (f"{stat_category} projection blended {b['weight']:.0%} toward those games: {b['mu_model']:.1f} → "
                             f"**{b['mu']:.1f} {unit}**.")
            else:
                text += "No games without him yet this season, so the role change rests on the minutes/usage shift above alone."
            st.info(text)
        if inj.get("listed"):
            st.caption("🩺 Injury report for " + str(inj.get("team") or "this team") + ": " + " · ".join(
                f"{with_pos(x['name'])} ({x['status']})" for x in inj["listed"]))
        elif inj.get("feed_ok", True):
            st.caption("🩺 The injury feed lists no teammates for this team.")
        if inj["table"]:
            st.dataframe(pd.DataFrame(inj["table"]), use_container_width=True, hide_index=True)
            st.caption("Weight = P(misses tonight) minus the share of his recent games already missed (so a long-term absence is not double counted, "
                       "and a returning teammate pulls usage back down). Effects are the stat/minutes change for this player.")
        else:
            st.caption("No injured or returning rotation teammates move this projection. Add names in the injury settings if the feed is stale.")


def render_results(res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    stat_category, line_val = ctx["stat"], ctx["line"]
    photo_col, title_col = st.columns([1, 6])
    photo = player_headshot_url(res["player_name"])
    if photo:
        photo_col.image(photo, width=120)
    title_col.markdown(f"## {with_pos(res['player_name'])} | {stat_category}")
    render_b2b_alert(res)
    c = st.columns(6)
    _metric(c[0], "MEAN", f"{res['mean']:.2f}")
    _metric(c[1], "MEDIAN", f"{res['median']:.1f}")
    _metric(c[2], "BEST SIDE (BY EV)", res["best_side"], _tone(res["ev_pct"]))
    _metric(c[3], "FAIR ODDS", f"{res['fair_odds']:+d}")
    _metric(c[4], "EDGE VS DEVIG", f"{res['edge_pp']:+.1f} pp", _tone(res["edge_pp"]))
    _metric(c[5], "EV", f"{res['ev_pct']:+.1f}%", _tone(res["ev_pct"]))
    st.write("")
    d = st.columns(6)
    _metric(d[0], "PROJ MINUTES", f"{res['proj_minutes']:.1f}")
    _metric(d[1], "RAW L10 AVG", f"{res['raw_avg']:.2f}")
    _metric(d[2], "OVER HIT L5 / L10", f"{res['hit5']}/{res['n5']} · {res['hit10']}/{res['n10']}")
    _metric(d[3], "OPP ADJ", f"x{res['opp_mult']:.3f}")
    _metric(d[4], "MODEL vs MARKET", f"{res['p_model']:.1f}% / {res['p_market']:.1f}%")
    _metric(d[5], "¼ KELLY", f"{res['kelly_pct']:.1f}% BR")
    st.write("")
    ts = res["this_season"]
    e = st.columns(4)
    pct = lambda k: f"{ts[k]}/{ts['n']} · {ts[k] / ts['n'] * 100:.0f}%" if ts["n"] else "—"
    _metric(e[0], "THIS SEASON AVG / MEDIAN", f"{ts['avg']:.1f} / {ts['median']:.1f}" if ts["n"] else "—")
    _metric(e[1], "THIS SEASON OVER HIT", pct("over"))
    _metric(e[2], "THIS SEASON UNDER HIT", pct("under"))
    _metric(e[3], "LAST-SEASON WEIGHT", f"{res['prior_share']['rate']:.0%} rate · {res['prior_share']['minutes']:.0%} min")
    if ts["n"] and ts["push"]:
        st.caption(f"{ts['push']} of {ts['n']} games this season landed exactly on the line (pushes).")
    if res["days_rest"] is not None:
        st.caption(f"Days since the player's previous game: {res['days_rest']} (1 = back-to-back)")
    st.markdown("---")
    render_final_assessment(res)
    try:
        info_ = assessment_summary(res)
        _call_supported(shared_ui.render_place_bet, "shared_ui.py", st=st, player=res["player_name"], stat=stat_category, line=float(line_val),
                        odds={"Over": ctx.get("over"), "Under": ctx.get("under")}, links=links_for(res["player_name"], stat_category, line_val),
                        best_side=info_["best"]["side"] if info_ else "", snaps=_fav_snaps(), save=_fav_save)
    except Exception:
        pass       # the bet buttons are a convenience: never break the result screen
    try:
        shared_ui.render_star_button(st, _fav_snaps(), res["player_name"], stat_category, float(line_val), _fav_save)
    except Exception:
        pass       # the star is a convenience: never break the result screen
    st.markdown("---")
    render_matchup_injury(res, stat_category)
    for w in res["warnings"]:
        st.caption(f"⚠️ {w}")
    if res.get("vegas"):
        st.caption(f"💰 {res['vegas']['note']}. This replaces the season points-allowed / pace index "
                   f"(which would have been x{res['vegas'].get('replaced_mult', 1.0):.3f}); weight k = {res['vegas']['k']:.2f} is an assumption.")
    st.markdown("---")
    render_automated_checks(res)
    st.markdown("---")
    render_log_form(res, ctx)
    st.markdown("---")
    st.markdown("### 📊 Game Log Performance")
    st.caption("Last 10 games (faded bars = last season). Dashed blue = line, dotted orange = model projection.")
    gl = pd.DataFrame(res["gamelog_details"])
    if gl.empty:
        return
    gl, def_note = gamelog_defense(gl, res.get("opp_detail"), float(line_val))
    colors = np.where(gl["stat_value"] > line_val, "#22c55e", np.where(gl["stat_value"] < line_val, "#ef4444", "#94a3b8"))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=gl["x_label"], y=gl["stat_value"], marker_color=colors,
        marker_opacity=np.where(gl["season"] == "current", 1.0, 0.5),
        text=[f"{v:.1f}" if v % 1 else f"{int(v)}" for v in gl["stat_value"]],
        textposition="outside", textfont=dict(color="#0f172a", size=12, family="sans-serif"),
    ))
    fig.add_shape(type="line", x0=-0.5, x1=len(gl) - 0.5, y0=line_val, y1=line_val, line=dict(color="#2563eb", width=2, dash="dash"))
    fig.add_shape(type="line", x0=-0.5, x1=len(gl) - 0.5, y0=res["mu"], y1=res["mu"], line=dict(color="#f97316", width=2, dash="dot"))
    fig.update_layout(
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#0f172a"), height=380,
        margin=dict(l=20, r=20, t=30, b=40), showlegend=False,
        xaxis=dict(showgrid=False, tickfont=dict(color="#0f172a")),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0", tickfont=dict(color="#0f172a")),
    )
    st.plotly_chart(fig, use_container_width=True)
    render_gamelog_defense(gl, def_note, res, float(line_val))


def gamelog_defense(gl: pd.DataFrame, opp_detail: Optional[Dict[str, Any]], line: float) -> Tuple[pd.DataFrame, str]:
    """Adds each past opponent's defensive rank vs this player's position for this stat (1 = toughest, this season's table),
    its tier and the result vs the line; puts 'D #n' under each bar label. (frame, note: '' when ranked, else why not)."""
    pos = (opp_detail or {}).get("pos") if isinstance(opp_detail, dict) else None
    if not pos or "opp" not in gl.columns:
        return gl.assign(D_RANK=np.nan, TIER=""), "Defensive ranks need the player's position and the league table (not loaded for this prop)."
    n = int(pos["n_teams"])
    t = defense_tags.ranks_for(gl["opp"], pos.get("all_teams"), n)
    out = gl.assign(D_RANK=t, TIER=defense_tags.tier(t, pd.Series(n, index=gl.index)), N_TEAMS=n,
                    VS_LINE=np.where(gl["stat_value"] > line, "Over", np.where(gl["stat_value"] < line, "Under", "Push")))
    out["x_label"] = out["x_label"] + np.where(t.notna(), "<br>D #" + t.fillna(0).astype(int).astype(str), "")
    return out, ""


TIER_ORDER: List[str] = ["Top 10 D", "Middle", "Bottom 10 D"]


def tier_band(rank: pd.Series, n_teams: int) -> pd.Series:
    """'Top 10 D' (shown rank 1-10, 1 = toughest), 'Bottom 10 D' (the 10 softest) or 'Middle'; '' where unranked."""
    r = pd.to_numeric(rank, errors="coerce")
    out = np.select([r <= 10, r > n_teams - 10], ["Top 10 D", "Bottom 10 D"], "Middle")
    return pd.Series(np.where(r.notna(), out, ""), index=rank.index, dtype=object)


def tier_splits(season_log: Optional[List[Dict[str, Any]]], pos: Optional[Dict[str, Any]], line: float) -> pd.DataFrame:
    """
    This season's games split by the opponent's defensive tier against this player's position for this stat.
    Per tier: GAMES, AVG (mean of the stat), PER_36 = 36 * sum(stat) / sum(minutes) (pooled, so a short night counts less),
    OVER = games above tonight's line, HIT_% = OVER / (games that weren't a push). Plus an 'All games' row as the baseline.
    """
    cols = ["TIER", "GAMES", "AVG", "PER_36", "OVER", "HIT_%"]
    if not season_log or not pos:
        return pd.DataFrame(columns=cols)
    g = pd.DataFrame(season_log)
    n = int(pos["n_teams"])
    g["TIER"] = tier_band(defense_tags.ranks_for(g["opp"], pos.get("all_teams"), n), n)
    g = g[g["TIER"] != ""]
    if g.empty:
        return pd.DataFrame(columns=cols)
    g = g.assign(OVER=(g["stat"] > line).astype(int), DECIDED=(g["stat"] != line).astype(int))
    both = pd.concat([g, g.assign(TIER="All games")], ignore_index=True)
    t = both.groupby("TIER").agg(GAMES=("stat", "size"), AVG=("stat", "mean"), S=("stat", "sum"), M=("minutes", "sum"),
                                 OVER=("OVER", "sum"), DECIDED=("DECIDED", "sum"))
    t["PER_36"] = 36.0 * t["S"] / t["M"].where(t["M"] > 0)
    t["HIT_%"] = 100.0 * t["OVER"] / t["DECIDED"].where(t["DECIDED"] > 0)
    t = t.reindex([x for x in TIER_ORDER + ["All games"] if x in t.index])
    return t.reset_index()[cols].round({"AVG": 1, "PER_36": 1, "HIT_%": 0})


def render_gamelog_defense(gl: pd.DataFrame, note: str, res: Optional[Dict[str, Any]] = None, line: Optional[float] = None) -> None:
    """Last-10 opponents with their defensive rank, then this season's splits by defensive tier (avg, per-36, hit rate vs
    tonight's line), with tonight's opponent's tier marked."""
    if note:
        st.caption(note)
        return
    n = int(gl["N_TEAMS"].iloc[0])
    table = pd.DataFrame({
        "DATE": gl["date"], "GAME": gl["matchup"], "STAT": gl["stat_value"], "VS LINE": gl["VS_LINE"],
        f"D RANK (1 = TOUGHEST, OF {n})": gl["D_RANK"].astype("Int64"), "TIER": gl["TIER"],
        "SEASON": np.where(gl["season"] == "current", "this", "last")}).iloc[::-1].reset_index(drop=True)
    st.dataframe(table, use_container_width=True, hide_index=True)
    if res is None or line is None:
        return
    pos = (res.get("opp_detail") or {}).get("pos")
    splits = tier_splits(res.get("season_log"), pos, float(line))
    st.markdown("#### 🛡️ Tier splits (this season)")
    if splits.empty:
        st.caption("No ranked games this season yet.")
        return
    tonight = tier_band(pd.Series([defense_tags.one(pos["rank"], pos["n_teams"])], dtype=float), int(pos["n_teams"])).iloc[0]
    shown = splits.assign(**{"TONIGHT": np.where(splits["TIER"] == tonight, "◀ tonight", "")})
    shown = shown.rename(columns={"PER_36": "PER 36 MIN", "OVER": f"OVER {float(line):g}", "HIT_%": "OVER HIT %"})
    st.dataframe(shown, use_container_width=True, hide_index=True)
    small = splits[(splits["TIER"] != "All games") & (splits["GAMES"] < 5)]["TIER"].tolist()
    st.caption("Top 10 D = the 10 toughest defenses against this player's position for this stat (this season's table), Bottom 10 D = "
               "the 10 softest. PER 36 MIN pools the tier's games, so a blowout or foul-trouble night counts less than in AVG: if AVG "
               "is low but PER 36 MIN isn't, the dip was minutes, not the defense. OVER HIT % is against tonight's line."
               + (f" Fewer than 5 games in: {', '.join(small)}, so treat those rows as a hint." if small else ""))


def render_bet_log() -> None:
    ss = st.session_state
    shared_ui.render_storage_status(st)
    a, b, c = st.columns(3)
    if a.button("🏁 Auto-grade finished games", key="grade_btn"):
        ss["bet_log"], n, notes = auto_grade(ss["bet_log"])
        save_log_file(ss["bet_log"])
        ss["editor_ver"] += 1
        ss["grade_notes"] = notes[:5]
        st.toast(f"Graded {n} bet(s)")
        st.rerun()
    board = ss.get("board_df")
    if b.button("📸 Use current board as closing lines", key="close_btn"):
        if board is None or board.empty or not ss.get("board_stat"):
            st.warning("Fetch a prop board first (Evaluate tab, Step 3) — ideally right before tip-off.")
        else:
            ss["bet_log"], n = apply_board_as_closing(ss["bet_log"], summarize_board(board), ss["board_stat"])
            save_log_file(ss["bet_log"])
            ss["editor_ver"] += 1
            st.toast(f"Closing lines applied to {n} pending bet(s) ({ss['board_stat']} market)")
            st.rerun()
    c.download_button("⬇️ Download log (CSV)", data=ss["bet_log"].to_csv(index=False).encode("utf-8"),
                      file_name="bet_log.csv", mime="text/csv", key="dl_log")
    for note in ss.pop("grade_notes", []):
        st.warning(note)
    up = st.file_uploader("Import a saved bet log (CSV)", type="csv", key="log_upload")
    if up is not None:
        uid = getattr(up, "file_id", f"{up.name}-{up.size}")
        if ss.get("_up_id") != uid:
            try:
                merged = pd.concat([ss["bet_log"], normalize_log(pd.read_csv(up, dtype=str))], ignore_index=True)
                ss["bet_log"] = normalize_log(merged)
                ss["_up_id"] = uid
                save_log_file(ss["bet_log"])
                ss["editor_ver"] += 1
                st.rerun()
            except Exception as e:
                st.error(f"Could not import that file: {e}")

    log: pd.DataFrame = ss["bet_log"]
    if log.empty:
        st.info("No bets logged yet. Evaluate a prop, then use “Log this bet”.")
        return
    cols = [c for c in LOG_COLS if c != "ID"] + ["ID"]
    key = f"bet_editor_{ss['editor_ver']}"
    fmt = lambda label: st.column_config.NumberColumn(label, format="%.1f")
    edited = st.data_editor(
        log[cols], key=key, num_rows="dynamic", hide_index=True, use_container_width=True,
        disabled=[c for c in cols if c not in EDITABLE_COLS],
        column_config={
            "ID": None, "TS": None,
            "RESULT": st.column_config.SelectboxColumn("RESULT", options=RESULT_OPTIONS, required=True),
            "P_MODEL": fmt("P_MODEL %"), "P_MARKET": fmt("P_MKT %"), "EDGE_PP": fmt("EDGE pp"), "EV_PCT": fmt("EV %"),
            "LINE_MOVE": fmt("LINE MOVE"), "CLV_PP": fmt("CLV pp"), "PROFIT": st.column_config.NumberColumn("PROFIT (u)", format="%.2f"),
        },
    )
    state = ss.get(key) or {}
    if state.get("edited_rows") or state.get("added_rows") or state.get("deleted_rows"):
        ss["bet_log"] = normalize_log(edited)
        save_log_file(ss["bet_log"])
        ss["editor_ver"] += 1
        st.rerun()

    stats, by_stat, calib = summarize_log(ss["bet_log"])
    st.markdown("### 📈 Performance")
    m = st.columns(6)
    _metric(m[0], "BETS / GRADED", f"{int(stats['bets'])} / {int(stats['graded'])}")
    _metric(m[1], "WIN %", _fmt(stats["win_pct"], ".1f", "%"))
    _metric(m[2], "UNITS", _fmt(stats["units"], "+.2f"), _tone(stats["units"]))
    _metric(m[3], "ROI", _fmt(stats["roi"], "+.1f", "%"), _tone(stats["roi"]))
    _metric(m[4], "AVG CLV", _fmt(stats["avg_clv"], "+.2f", " pp"), _tone(stats["avg_clv"]))
    _metric(m[5], "+CLV RATE", _fmt(stats["pos_clv"], ".0f", "%"))
    st.caption(
        f"CLV is measured on {int(stats['n_clv'])} bet(s) with closing odds at the same line. "
        f"Brier (lower is better): model {_fmt(stats['brier_model'], '.4f')} vs market {_fmt(stats['brier_market'], '.4f')}. "
        "Treat everything as noise until you have 50+ graded bets; CLV converges much faster than win/loss."
    )
    graded = ss["bet_log"][ss["bet_log"]["RESULT"].isin(["Win", "Loss", "Push"])].sort_values("TS")
    if len(graded) >= 2:
        fig = go.Figure(go.Scatter(x=list(range(1, len(graded) + 1)), y=graded["PROFIT"].cumsum(), mode="lines+markers",
                                   line=dict(color="#1D4ED8", width=3)))
        fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#0f172a"), height=300,
                          margin=dict(l=20, r=20, t=30, b=40), title="Cumulative units",
                          xaxis=dict(title="Graded bet #", gridcolor="#e2e8f0"), yaxis=dict(gridcolor="#e2e8f0"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**By stat category**")
    st.dataframe(by_stat, use_container_width=True, hide_index=True)
    st.markdown("**Calibration (graded bets)**")
    st.dataframe(calib, use_container_width=True, hide_index=True)


@st.cache_data(ttl=21600, show_spinner=False)
def load_league_pos_abbr() -> Dict[str, str]:
    """ESPN player id -> position abbreviation (PG, SG, SF, PF, C...) from every team's roster JSON (cached 6 h; ESPN only, no Odds API credits)."""
    import nba_matchups as nm

    errors: List[str] = []

    def one(tid: str) -> Dict[str, str]:
        for attempt in range(3):                        # same retry idea as the roster loader: ESPN drops the odd request
            try:
                resp = requests.get(TEAM_ROSTER_URL.format(tid=tid), headers=ESPN_HEADERS, timeout=12)
                resp.raise_for_status()
                got = nm.position_abbrs_from_roster_json(resp.json())
                if got:
                    return got
                errors.append(f"team {tid}: roster loaded but lists no positions")
            except Exception as e:
                errors.append(f"team {tid}: {type(e).__name__}: {str(e)[:80]}")
            time.sleep(0.4 * (attempt + 1))
        return {}

    with ThreadPoolExecutor(max_workers=4) as ex:
        parts = list(ex.map(lambda m: one(m[0]), load_team_meta()))
    out: Dict[str, str] = {}
    for d in parts:
        out.update(d)
    if not out:
        raise ValueError("no player positions available from ESPN (" + (errors[-1] if errors else "no teams listed") + ")")
    return out


@st.cache_data(ttl=21600, show_spinner=False)
def load_league_positions() -> Dict[str, str]:
    """ESPN player id -> position group (G/F/C), derived from the abbreviations (one roster fetch serves both)."""
    import nba_matchups as nm
    out = {pid: nm.position_group(a) for pid, a in load_league_pos_abbr().items()}
    out = {pid: g for pid, g in out.items() if g}
    if not out:
        raise ValueError("no player positions available from ESPN")
    return out


def _pos_key(name: str) -> str:
    """Name key that ignores accents, punctuation and Jr/Sr suffixes (ESPN 'Nikola Jokić' = Odds API 'Nikola Jokic')."""
    import unicodedata
    return _clean_name(unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode())


@st.cache_data(ttl=21600, show_spinner=False)
def _name_positions() -> Dict[str, str]:
    """{normalized player name -> position abbreviation} for every rostered player (no per-player requests)."""
    abbr = load_league_pos_abbr()
    out: Dict[str, str] = {}
    for roster in load_all_rosters().values():
        for pid, nm_ in roster:
            if pid in abbr:
                out[_pos_key(nm_)] = abbr[pid]
    if not out:
        raise ValueError("no player positions available")
    return out


def positions_problem() -> str:
    """Why positions can't be shown right now ('' when they load fine). Failures are never cached, so a later run retries."""
    try:
        _name_positions()
        return ""
    except Exception as e:
        return str(e)


def position_of(name: str) -> Optional[str]:
    """Position abbreviation (PG, SG, SF, PF, C...) of a player, or None when ESPN doesn't list him."""
    try:
        return _name_positions().get(_pos_key(name))
    except Exception:
        return None


def with_pos(name: Any) -> str:
    """'Stephen Curry (PG)' for display; the plain name when the position is unknown."""
    p = position_of(str(name))
    return f"{name} ({p})" if p else str(name)


POS_GROUP_NAMES: Dict[str, str] = {"G": "guards", "F": "forwards", "C": "bigs"}


@st.cache_data(ttl=21600, show_spinner="Loading league logs for position matchups (one-time, about 30-60s)...")
def load_position_ranks() -> pd.DataFrame:
    """Defense-vs-position index for every stat: OPP, GROUP, STAT, I_POS, N, RANK (1 = softest). Cached 6 h."""
    import nba_matchups as nm
    games = load_league_games()
    stats = [c for c in dict.fromkeys(STAT_COL.values()) if c in games.columns]
    frame = nm.build_ratio_frame(games, load_league_positions(), stats)
    parts = [nm.position_rank_table(frame, s).assign(STAT=s) for s in stats]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["OPP", "GROUP", "STAT", "I_POS", "N", "RANK"])


THREES_SHOT_MODEL = True        # 3-pointers made = simulated attempts x shrunk make % (False = the old per-minute model)
POINTS_SHOT_MODEL = True        # points = 2s + 3s + free throws, each attempts x shrunk make % (False = the old per-minute model)
RANK_FAILED = "league data didn't load: refresh to retry"
RANK_RETRY_AFTER_S = 300.0       # after a failed load, skip the league table for 5 min so one scan doesn't retry it for every prop
_RANK_FAIL: Dict[str, float] = {}


def position_rank_status(opp_abbr: str, player_name: str, stat_col: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    (opponent-vs-position detail or None, reason when None). The league table is retried once, since one failed pull of a
    few hundred ESPN logs is the usual cause of every prop showing 'no rank'; a failure is not cached, so the next scan retries."""
    import nba_matchups as nm
    abbr = position_of(player_name)
    if not abbr or not nm.position_group(abbr):
        return None, "position unknown"
    if time.time() - _RANK_FAIL.get("at", -1e18) < RANK_RETRY_AFTER_S:
        return None, RANK_FAILED
    for _ in range(2):
        try:
            detail = opp_position_detail(opp_abbr, player_name, stat_col)
            _RANK_FAIL.pop("at", None)
            return detail, ("" if detail else "opponent not in the position table yet")
        except Exception:
            continue
    _RANK_FAIL["at"] = time.time()
    return None, RANK_FAILED


def opp_position_detail(opp_abbr: str, player_name: str, stat_col: str) -> Optional[Dict[str, Any]]:
    """The opponent's rank against the player's own position group for this stat (and against the other groups), or None."""
    import nba_matchups as nm
    abbr = position_of(player_name)
    group = nm.position_group(abbr)
    if not abbr or not group:
        return None
    t = load_position_ranks()
    t = t[t["STAT"] == stat_col]
    mine = t[(t["OPP"] == opp_abbr) & (t["GROUP"] == group)]
    if mine.empty:
        return None
    row = mine.iloc[0]
    n_teams = int(t[t["GROUP"] == group]["OPP"].nunique())
    others = t[t["OPP"] == opp_abbr].sort_values("GROUP")
    full = t[t["GROUP"] == group].sort_values("RANK")
    return {"abbr": abbr, "group": group, "rank": int(row["RANK"]), "n_teams": n_teams, "index": float(row["I_POS"]), "n": int(row["N"]),
            "by_group": [{"GROUP": r.GROUP, "RANK": int(r.RANK), "ALLOWED_VS_NORMAL_%": (float(r.I_POS) - 1.0) * 100.0, "PLAYER_GAMES": int(r.N)}
                         for r in others.itertuples()],
            "all_teams": [{"RANK": int(r.RANK), "TEAM": r.OPP, "ALLOWED_VS_NORMAL_%": (float(r.I_POS) - 1.0) * 100.0, "PLAYER_GAMES": int(r.N)}
                          for r in full.itertuples()]}


def render_position_backtest() -> None:
    """Backtest ONLY: does opponent-vs-position add predictive power beyond the existing all-player opponent factor?"""
    st.markdown("---")
    st.subheader("Position vs defense (backtest only, not used by the engine)")
    st.markdown(
        "For each stat, a defense's allowed production is measured **per position group** (G / F / C) and compared with its "
        "all-player index, using only earlier games. **K_INC** is the weight the position split deserves *on top of* the existing "
        "factor (about 1 = fully real, about 0 = noise). **VERDICT = USE** only if t ≥ 2 **and** the later-half hold-out error improves."
    )
    try:
        import nba_matchups as nm
    except ImportError:
        st.warning("nba_matchups.py is not uploaded to the app's GitHub repo yet.")
        return
    if st.button("🧪 Run position backtest", key="run_pos_bt"):
        with st.spinner("Loading league logs and positions (uses the cached league logs; first run can take a minute)…"):
            try:
                games, pos = load_league_games(), load_league_positions()
                frame = nm.build_ratio_frame(games, pos, [c for c in nm.BT_MIN_MEAN if c in games.columns])
                st.session_state["pos_bt"] = (nm.run_position_backtests(frame), int(games["PID"].nunique()), len(frame), frame)
            except Exception as e:
                st.session_state["pos_bt"] = None
                st.error(f"Position backtest failed: {e}")
    res = st.session_state.get("pos_bt")
    if res:
        table, n_players, n_rows, frame = res
        if table.empty:
            st.info("Not enough games per defense and position yet. Try again later in the season.")
            return
        st.caption(f"{n_players} players, {n_rows:,} player-stat rows. GAIN columns = % drop in later-half squared error vs no matchup adjustment.")
        cols = ["STAT", "N", "PLAYERS", "K_ALL", "K_INC", "SE_INC", "T_INC", "GAIN_ALL_%", "GAIN_POS_ONLY_%", "K_EFF", "VERDICT"]
        st.dataframe(table[cols].round(3), use_container_width=True, hide_index=True)
        stat = st.selectbox("Show current position index for", list(table["STAT"]), key="pos_bt_stat")
        st.dataframe(nm.position_index_now(frame, stat).round(3), use_container_width=True, hide_index=True)


def render_snapshots() -> None:
    """Every evaluation and board scan, saved automatically; grade them against real results and see why picks missed."""
    ss = st.session_state
    try:
        import snapshots as sn
    except ImportError:
        st.warning("snapshots.py is not uploaded to the app's GitHub repo yet.")
        return
    if "snapshots" not in ss:
        ss["snapshots"] = load_snapshots()
    snaps = ss["snapshots"]
    st.caption("Saved automatically each time you press Evaluate or scan a board (latest snapshot per player, stat, line and game).")
    shared_ui.render_storage_status(st)

    def _auto_grade() -> pd.DataFrame:
        graded, _n, notes = sn.grade(ss["snapshots"], fetch_player_logs, STAT_COL_BY_LABEL, _today_et().isoformat())
        ss["snapshots"] = save_snapshots(graded)
        ss["snap_notes"] = notes[:5]
        return ss["snapshots"]

    try:
        prop_review.render_daily(st, snaps, "GAME_DATE", _today_et().isoformat(), _auto_grade)
    except Exception as e:
        st.caption(f"Daily results unavailable ({str(e)[:80]}).")
    snaps = ss["snapshots"]
    a, b = st.columns(2)
    if a.button("🏁 Grade finished games", key="grade_snaps"):
        graded, n, notes = sn.grade(snaps, fetch_player_logs, STAT_COL_BY_LABEL, _today_et().isoformat())
        ss["snapshots"] = save_snapshots(graded)
        ss["snap_notes"] = notes[:5]
        st.toast(f"Graded {n} snapshot(s)")
        st.rerun()
    b.download_button("⬇️ Download snapshots (CSV)", data=snaps.to_csv(index=False).encode("utf-8"),
                      file_name="snapshots.csv", mime="text/csv", key="dl_snaps")
    for note in ss.pop("snap_notes", []):
        st.warning(note)
    up = st.file_uploader("Import saved snapshots (CSV)", type="csv", key="snap_upload")
    if up is not None:
        uid = getattr(up, "file_id", f"{up.name}-{up.size}")
        if ss.get("snap_upload_done") != uid:
            try:
                ss["snapshots"] = save_snapshots(sn.upsert(snaps, sn.normalize(pd.read_csv(up, dtype=str)).to_dict("records")))
                ss["snap_upload_done"] = uid
                st.rerun()
            except Exception as e:
                st.error(f"Could not read that file: {e}")
    snaps = ss["snapshots"]
    if snaps.empty:
        st.info("No snapshots yet. Evaluate a prop or scan a board and they will appear here.")
        return
    tiers = sn.by_tier(snaps)
    pins = sn.by_pin(snaps)
    if not pins.empty:
        st.markdown("**Graded results by Pinnacle cross-check** (does agreeing with Pinnacle predict winning? Wait for 100+ graded picks before trusting this.)")
        st.dataframe(pins.round(1), use_container_width=True, hide_index=True)
    try:
        prop_review.render_calibration(st, snaps)
        shadow_models.render(st, snaps)
    except Exception as e:
        st.caption(f"Calibration report unavailable ({str(e)[:80]}).")
    try:
        prop_review.render_clv(st, snaps, DATE_COL_CLV, _today_et().isoformat() if hasattr(_today_et(), "isoformat") else str(_today_et()))
    except Exception as e:
        st.caption(f"Closing-line report unavailable ({str(e)[:80]}).")
    if not tiers.empty:
        st.markdown("**Graded results by tier shown**")
        st.dataframe(tiers.round(1), use_container_width=True, hide_index=True)
    shared_ui.render_validation(st, snaps)
    st.markdown("### 📋 Every saved prediction")
    show = st.radio("Show", ["All", "Pending", "Graded", "Misses"], horizontal=True, key="snap_filter")
    view = snaps
    if show == "Pending":
        view = snaps[snaps["STATUS"] == "Pending"]
    elif show == "Graded":
        view = snaps[snaps["STATUS"] == "Graded"]
    elif show == "Misses":
        view = snaps[snaps["SHOWN_RESULT"] == "Miss"]
    cols = ["GAME_DATE", "PLAYER", "STAT", "LINE", "SHOWN_SIDE", "TIER_SHOWN", "SIX_OVER", "SIX_UNDER", "MU", "PROJ_MIN", "ACTUAL_MIN",
            "ACTUAL", "SHOWN_RESULT", "WHY", "P_OVER", "P_UNDER", "FAILED_OVER", "FAILED_UNDER", "SOURCE", "TS_ET"]
    ordered = view.sort_values(["GAME_DATE", "PLAYER"], ascending=[False, True]).reset_index(drop=True)
    shared_ui.clickable_table(st, ordered[cols].round(2), ordered, _open_snapshot_row, "snap_table", shared_ui.CLICK_HINT,
                              use_container_width=True, hide_index=True)
    st.caption("WHY is a heuristic: a miss with minutes off by 25% or more of the projection is labeled a minutes miss; otherwise variance. "
               "ACTUAL_MIN and ACTUAL come from the same game log the model uses.")


NBA_ODDS_BACKTEST = odds_backtest.Sport(
    name="NBA", sport_key="basketball_nba", markets=dict(ODDS_API_MARKETS),
    default_markets=("Points", "Rebounds", "3-Pointers Made"),
    default_start=date(2026, 10, 20), default_end=date(2026, 11, 18), default_cap=4000,
)


def _odds_backtest_grade(part: pd.DataFrame) -> pd.Series:
    """ACTUAL per PROP_ID from the same game-log grader the Snapshots tab uses."""
    import snapshots as sn
    rows = pd.DataFrame({"SNAP_ID": part["PROP_ID"].astype(str), "PLAYER": part["PLAYER"], "STAT": part["STAT"],
                         "GAME_DATE": part["DAY"].astype(str), "STATUS": "Pending"})
    graded, _n, _notes = sn.grade(rows, fetch_player_logs, STAT_COL_BY_LABEL, _today_et().isoformat())
    g = graded[graded["STATUS"].astype(str) == "Graded"]
    return pd.Series(pd.to_numeric(g["ACTUAL"], errors="coerce").to_numpy(), index=g["SNAP_ID"].astype(str))


def _model_backtest_eval_opp(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Core model + opponent factors and opponent back-to-back, all rebuilt as of the game day (injuries / Vegas still off)."""
    ss = st.session_state
    cfg = {**_adj_cfg(), "injuries": False, "opp_stat": True, "vegas": False, "manual_out": [], "manual_q": [], "manual_in": []}
    day = date.fromisoformat(str(row["DAY"])[:10])
    opp = opponent_on(str(row["PLAYER"]), day.isoformat())
    if not opp:
        return {"error": "opponent not found in the player's log for that day"}
    return evaluate_nba_prop(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), float(row["OVER"]), float(row["UNDER"]),
                             opp, day, ss.get("b2b_effects"), (float(ss.get("n0_rate", N_PRIOR_RATE)), float(ss.get("n0_min", N_PRIOR_MIN))),
                             cfg, None, None, as_of=day.isoformat())


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def historical_game_lines(day: str, api_key: str) -> Dict[str, Dict[str, Any]]:
    """DraftKings spreads + totals for every NBA game on `day` from The Odds API's HISTORICAL odds (~11 AM-noon ET snapshot).
    Costs 20 credits (2 markets x 10) once per day, cached a week. {'Away @ Home' (full names): {'total', 'home_spread', 'home',
    'away'} with team nicknames, the same shape fetch_game_lines returns}."""
    if not api_key:
        return {}
    resp = requests.get("https://api.the-odds-api.com/v4/historical/sports/basketball_nba/odds",
                        params={"apiKey": api_key, "regions": "us", "markets": "spreads,totals", "bookmakers": "draftkings",
                                "oddsFormat": "american", "dateFormat": "iso", "date": f"{day}T16:00:00Z"}, timeout=20)
    odds_credits.record_headers(resp.headers)
    if resp.status_code != 200:
        raise ValueError(f"historical game lines unavailable ({resp.status_code})")   # not cached: a later run retries
    out: Dict[str, Dict[str, Any]] = {}
    for ev in (resp.json() or {}).get("data", []) or []:
        home, away = str(ev.get("home_team", "")), str(ev.get("away_team", ""))
        total = home_spread = None
        for b in ev.get("bookmakers", []) or []:
            for m in b.get("markets", []) or []:
                for o in m.get("outcomes", []) or []:
                    if m.get("key") == "totals" and str(o.get("name")) == "Over":
                        total = o.get("point")
                    if m.get("key") == "spreads" and str(o.get("name")) == home:
                        home_spread = o.get("point")
        if total is not None:
            out[f"{away} @ {home}"] = {"total": float(total), "home_spread": None if home_spread is None else float(home_spread),
                                       "home": nickname(home), "away": nickname(away)}
    return out


def _backtest_vegas(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Game lines for a saved prop: ESPN's free scoreboard first (what the live app uses), else the historical Odds API day."""
    game = str(row.get("GAME", ""))
    if " @ " not in game:
        return None
    away, home = game.split(" @ ", 1)
    day = str(row["DAY"])[:10]
    lines = fetch_game_lines(away, home, day)
    if lines:
        return lines
    try:
        return historical_game_lines(day, _secret("ODDS_API_KEY")).get(game)
    except Exception:
        return None


def _model_backtest_eval_vegas(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Core + opponent + back-to-back + Vegas total/spread (team baselines as of the game day; injuries still off)."""
    ss = st.session_state
    cfg = {**_adj_cfg(), "injuries": False, "opp_stat": True, "vegas": True, "manual_out": [], "manual_q": [], "manual_in": []}
    day = date.fromisoformat(str(row["DAY"])[:10])
    opp = opponent_on(str(row["PLAYER"]), day.isoformat())
    if not opp:
        return {"error": "opponent not found in the player's log for that day"}
    return evaluate_nba_prop(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), float(row["OVER"]), float(row["UNDER"]),
                             opp, day, ss.get("b2b_effects"), (float(ss.get("n0_rate", N_PRIOR_RATE)), float(ss.get("n0_min", N_PRIOR_MIN))),
                             cfg, None, _backtest_vegas(row), as_of=day.isoformat())


def _model_backtest_eval(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Core model on one saved historical prop, logs cut off before its game day (opponent / injuries / Vegas off: no look-ahead)."""
    ss = st.session_state
    cfg = {**_adj_cfg(), "injuries": False, "opp_stat": False, "vegas": False, "manual_out": [], "manual_q": [], "manual_in": []}
    day = date.fromisoformat(str(row["DAY"])[:10])
    return evaluate_nba_prop(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), float(row["OVER"]), float(row["UNDER"]),
                             None, day, ss.get("b2b_effects"), (float(ss.get("n0_rate", N_PRIOR_RATE)), float(ss.get("n0_min", N_PRIOR_MIN))), cfg, None, None,
                             as_of=day.isoformat())


def _anchor_signals(player: str, stat_label: str, line: float, day: Any) -> Tuple[Dict[str, float], Optional[float]]:
    """🧭 signals from games before `day` (no look-ahead) and the recent spread for the anchored projection."""
    stat_col = STAT_COL.get(stat_label) or STAT_COL.get(str(stat_label).title())
    logs, err = fetch_player_logs(str(player))
    if err or logs is None or logs.empty or not stat_col:
        return {k: np.nan for k in anchor.SIGNALS} | {"OVER_LEAN": 1.0}, None
    logs = logs[logs["DATE"].astype(str) < str(day)[:10]]
    played = logs[pd.to_numeric(logs["MINUTES"], errors="coerce").fillna(0) > 0]
    return anchor.features(logs, stat_col, "MINUTES", float(line), str(day)[:10]), anchor.recent_sd(played, stat_col)


def _anchor_backtest_signals(row: Mapping[str, Any]) -> Dict[str, float]:
    return _anchor_signals(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), str(row["DAY"]))[0]


def _anchor_fit() -> Optional[anchor.AnchorFit]:
    """The saved 🧭 fit (session first, then the cloud copy)."""
    ss = st.session_state
    if "anchor_fit_NBA" not in ss:
        ss["anchor_fit_NBA"] = anchor.AnchorFit.from_json(cloud_store.load_text("anchor_fit_nba.json", "anchor_fit_nba.json"))
    return ss["anchor_fit_NBA"]


def render_recent_form(res: Dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """📏 Last-5 median / mean and Under (or Over) count for this line, this season's games only. Context, not a verdict input."""
    try:
        stat_col = STAT_COL.get(str(ctx.get("stat", "")))
        logs, err = fetch_player_logs(str(res.get("player_name") or ctx.get("player", "")))
        if err or logs is None or logs.empty or not stat_col or stat_col not in logs:
            return
        cur = logs[(logs["SEASON"] == "current") & (pd.to_numeric(logs["MINUTES"], errors="coerce").fillna(0) > 0)]
        side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Under"
        recent_form.render(st, cur[stat_col].to_numpy(float), float(ctx.get("line", 0.0)), str(side))
    except Exception:
        return


def render_books_panel(res: Dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """📊 Every other book's line and price for this prop plus the consensus fair odds (from the last board fetch: 0 credits)."""
    ss = st.session_state
    try:
        stat = str(ctx.get("stat", ""))
        if str(ss.get("pin_stat", "")).upper() != stat.upper():
            return
        consensus.render_books(st, ss.get("cons_summary"), str(res.get("player_name") or ctx.get("player", "")), float(ctx.get("line", 0.0)),
                               float(ctx.get("over", -110)), float(ctx.get("under", -110)), stat=stat)
    except Exception as e:  # the panel is extra: never break Evaluate
        st.caption(f"📊 Other books unavailable ({e}).")


def render_anchor_live(res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    """🧭 Market-anchored line under the verdict: market chance (Pinnacle, else DraftKings) moved only by tested signals."""
    try:
        stat, line = str(ctx.get("stat", "")), float(ctx.get("line", 0.0))
        over, under = float(ctx.get("over", -110)), float(ctx.get("under", -110))
        a = pin_assessment(res, stat, line, over, under) or {}
        side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
        p_side = pd.to_numeric(a.get("PIN_P_SIDE"), errors="coerce")
        p_mkt = (p_side / 100.0 if side in ("Over", "Yes") else 1.0 - p_side / 100.0) if pd.notna(p_side) else float(anchor.novig_over(over, under)[0])
        gd = ctx.get("game_date")
        day = gd.isoformat() if hasattr(gd, "isoformat") else (str(gd) if gd else _today_et().isoformat())
        feats, sd = _anchor_signals(str(res.get("player_name") or ctx.get("player", "")), stat, line, day)
        anchor.render_live(st, anchor.anchored_view(_anchor_fit(), feats, p_mkt, over, under, line, sd))
    except Exception as e:  # the panel is extra: never break Evaluate
        st.caption(f"🧭 Market-anchored view unavailable ({e}).")


def render_odds_backtest() -> None:
    """💰 Historical odds backtest (paid Odds API key), then 🧠 the model backtest on the same props (0 credits)."""
    odds_backtest.render(
        st, NBA_ODDS_BACKTEST, _secret("ODDS_API_KEY"), _odds_backtest_grade, _today_et().isoformat(),
        load_text=lambda name: cloud_store.load_text(name, name),
        save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
        on_headers=odds_credits.record_headers, credits_left=odds_credits.CREDITS.get("remaining"),
    )
    store = st.session_state.get(f"obt_{NBA_ODDS_BACKTEST.name}")
    model_backtest.render(
        st, store.props if store is not None else pd.DataFrame(),
        {"Core model": _model_backtest_eval, "Core + opponent & back-to-back": _model_backtest_eval_opp,
         "Core + opponent + Vegas": _model_backtest_eval_vegas},
        load_text=lambda name: cloud_store.load_text(name, name),
        save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
    )
    stale_backtest.render(st, NBA_ODDS_BACKTEST, _secret("ODDS_API_KEY"), ("Points",),
                          load_text=lambda name: cloud_store.load_text(name, name),
                          save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
                          on_headers=odds_credits.record_headers, credits_left=odds_credits.CREDITS.get("remaining"))
    anchor.render_fit(st, "NBA", store.props if store is not None else pd.DataFrame(), _anchor_backtest_signals,
                      load_text=lambda name: cloud_store.load_text(name, name),
                      save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
                      stamp=_today_et().isoformat())
    news_backtest.render(
        st, store.props if store is not None else pd.DataFrame(), load_league_games,
        lambda: news_backtest.roster_frame(load_all_rosters(), dict(load_team_meta())),
    )


def render_backtest() -> None:
    ss = st.session_state
    st.markdown(
        "Estimates how much a player's stat changes when **he** is on the second night of a back-to-back and when "
        "**the opponent** is, using within-player regressions (each game as a % of that player's own season average, "
        "controlling for home/away, standard errors clustered by player). Results are shrunk toward 0 before use."
    )
    c1, c2, c3 = st.columns(3)
    n_per_team = c1.slider("Players per team (roster order)", 3, 12, 8)
    seasons = c2.multiselect("Seasons (ESPN ending year)", [2026, 2025, 2024], default=[2026, 2025, 2024])
    c3.write("")
    if c3.button("🔬 Run backtest", key="run_bt") and seasons:
        with st.spinner("Downloading rosters, logs and schedules from ESPN (first run takes a minute or two)…"):
            try:
                frame = load_backtest_dataset(int(n_per_team), tuple(sorted(seasons)))
                ss["bt_table"] = estimate_b2b_effects(frame)
                ss["bt_meta"] = {"games": len(frame), "players": int(frame["PID"].nunique()), "own": int(frame["OWN_B2B"].sum()),
                                 "opp": int(frame["OPP_B2B"].sum())}
            except Exception as e:
                ss["bt_table"] = None
                st.error(f"Backtest failed: {e}")
    table = ss.get("bt_table")
    if table is not None and not table.empty:
        meta = ss["bt_meta"]
        st.caption(f"{meta['games']:,} player-games · {meta['players']} players · {meta['own']:,} own-B2B games · {meta['opp']:,} opponent-B2B games")
        show = table.round(2)
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("Effects are % of the player's own average (negative OWN = fatigue; positive OPP = tired opponent helps). "
                   "|effect| < 2 × SE is not distinguishable from zero. SHRUNK columns are what the model uses.")
        a, b = st.columns(2)
        if a.button("✅ Apply to model", key="apply_bt"):
            ss["b2b_effects"] = effects_from_table(table)
            save_effects_file(ss["b2b_effects"])
            st.toast("Backtested back-to-back effects applied")
        if b.button("↩️ Reset to defaults", key="reset_bt"):
            ss["b2b_effects"] = None
            save_effects_file(None)
            st.toast("Back to default assumptions")
    elif table is not None:
        st.warning("Not enough back-to-back games in the sample. Try more players per team or more seasons.")
    st.markdown("---")
    st.markdown("### ⚖️ Last-season weight calibration")
    st.markdown(
        "For the first 15 games of each season, finds the last-season weight (in pseudo-games) that predicts the next game best, "
        "separately for each stat's per-minute rate and for minutes. Needs at least two completed seasons in the selection above "
        "(e.g. 2025 and 2024)."
    )
    if st.button("⚖️ Calibrate last-season weight", key="run_pw") and seasons:
        with st.spinner("Loading logs (cached after the first run) and scoring predictions…"):
            try:
                ss["pw_table"] = estimate_prior_weights(load_backtest_dataset(int(n_per_team), tuple(sorted(seasons))))
            except Exception as e:
                ss["pw_table"] = None
                st.error(f"Calibration failed: {e}")
    pw = ss.get("pw_table")
    if pw is not None and not pw.empty:
        st.dataframe(pw.round(4), use_container_width=True, hide_index=True)
        st.caption("N0_BEST = best last-season weight on the grid; N0_RANGE = every weight within 1% of the best loss (a wide range means the "
                   "choice barely matters). LOSS is squared error relative to last season's average; GAIN_VS_DEFAULT compares to your current setting.")
        rate_rows, min_rows = pw[pw["TARGET"] == "per-minute rate"], pw[pw["TARGET"] == "minutes"]
        if not rate_rows.empty and not min_rows.empty:
            rate_pick, min_pick = int(round(float(rate_rows["N0_BEST"].median()))), int(round(float(min_rows["N0_BEST"].iloc[0])))
            by_stat = {str(r.STAT): float(r.N0_BEST) for r in rate_rows.itertuples()}
            if st.button(f"✅ Apply: each stat's own weight, minutes {min_pick} pseudo-games", key="apply_pw"):
                ss["pw_pending"] = (rate_pick, min_pick)
                ss["n0_applied"] = (rate_pick, min_pick)
                ss["n0_by_stat"] = by_stat
                save_prior_file({"rate": rate_pick, "minutes": min_pick, "by_stat": by_stat})
                st.rerun()
            st.caption("Streamlit Cloud forgets applied weights when the app restarts. To keep them, paste this over the matching "
                       "lines near the top of app.py:")
            st.code(f"N_PRIOR_RATE = {float(rate_pick)}\nN_PRIOR_MIN = {float(min_pick)}\n"
                    f"N_PRIOR_RATE_BY_STAT: Dict[str, float] = {json.dumps(by_stat)}", language="python")
    elif pw is not None:
        st.warning("Not enough player-seasons with a prior season. Select at least two completed seasons (e.g. 2025 and 2024) and more players per team.")
    st.markdown("---")
    minutes_backtest.render(st, lambda: load_backtest_dataset(int(n_per_team), tuple(sorted(seasons))),
                            decay=DECAY, window=WINDOW, n0=float(st.session_state.get("n0_applied", (N_PRIOR_RATE, N_PRIOR_MIN))[1]))
    st.markdown("---")
    active = ss.get("b2b_effects")
    st.markdown("**Active parameters**" + (" (backtested)" if active else " (default assumptions)"))
    own, opp = (active or {}).get("own", B2B_OWN_EFFECT), (active or {}).get("opp", B2B_OPP_BOOST)
    st.dataframe(pd.DataFrame({"STAT": list(B2B_OPP_BOOST.keys()),
                               "OWN_B2B_%": [own.get(k, 0.0) * 100 for k in B2B_OPP_BOOST],
                               "OPP_B2B_%": [opp.get(k, 0.0) * 100 for k in B2B_OPP_BOOST]}).round(2),
                 use_container_width=True, hide_index=True)
    if active:
        st.caption("To make these permanent, paste into the constants at the top of the file:")
        st.code(f"B2B_OWN_EFFECT = {json.dumps({k: round(v, 4) for k, v in active['own'].items()})}\n"
                f"B2B_OPP_BOOST = {json.dumps({k: round(v, 4) for k, v in active['opp'].items()})}", language="python")


def _adj_cfg() -> Dict[str, Any]:
    """Injury / opponent / usage settings from the sidebar-style expanders (shared by Evaluate and the board scan)."""
    ss = st.session_state
    return {"injuries": ss["adj_inj"], "opp_stat": ss["adj_opp"], "vegas": bool(ss.get("adj_vegas", True)),
            "absorb_scale": float(ss["adj_absorb"]),
            "manual_out": _split_names(ss["adj_out"]), "manual_q": _split_names(ss["adj_q"]),
            "manual_in": _split_names(ss["adj_in"]),
            "role_auto": bool(ss.get("adj_role_auto", True)), "role_changed": _split_names(ss.get("adj_role", "")),
            "per_stat_prior": bool(ss.get("adj_per_stat", True)), "n0_by_stat": ss.get("n0_by_stat")}


def player_team_name(player_name: str) -> Optional[str]:
    """ESPN display name of the player's current team (None if he can't be resolved)."""
    pid = cached_player_id(player_name)
    if not pid:
        return None
    tid = next((t for t, r in load_all_rosters().items() if any(p == pid for p, _ in r)), None)
    return next((nm for t, nm in load_team_meta() if t == tid), None) if tid else None


def team_in_game(player_name: str, game_teams: List[str]) -> Tuple[Optional[str], str]:
    """(the game team this player is on, or None) and, when None, why.

    Looks only at the two rosters of the selected game (by name, then ESPN id), so it doesn't depend on all 30 rosters
    loading. If ONE roster can't be fetched, a player not found on the other team is assumed to be on the failed one
    (the board only lists that game's players). If neither can be fetched it falls back to the league-wide lookup.
    """
    try:
        rosters = load_game_rosters(game_teams)
    except Exception as e:
        team = player_team_name(player_name)
        if team is None:
            return None, f"couldn't find his team: ESPN roster lookup failed ({str(e)[:40]})"
        return next((t for t in game_teams if nickname(t) == nickname(team)), None), "isn't on either team in this game"
    want = _clean_name(player_name)
    live = {t: r for t, r in rosters.items() if r is not None}
    for team, roster in live.items():
        if any(_clean_name(n) == want for _, n in roster):
            return team, ""
    pid = cached_player_id(player_name)
    if pid:
        for team, roster in live.items():
            if any(p == pid for p, _ in roster):
                return team, ""
    failed = [t for t, r in rosters.items() if r is None]
    if len(failed) == 1:
        return failed[0], ""
    return None, "isn't on either team's ESPN roster for this game"


def resolve_context(player_name: str, opponent_choice: Optional[str], form_date: Optional[date], board_teams: List[str],
                    board_spread: Optional[float], board_date: Optional[date]) -> Dict[str, Any]:
    """Opponent, spread and game date for ONE evaluation. The Evaluate button and the board scan both use this,
    so the same prop always gets the same score.

    - Opponent: the one picked in the form; if it is "None"/blank and a game is selected in Step 2, the other team
      in that game (found from the two rosters in that game). No game and no pick -> no opponent, and `why` says why.
    - Spread and date: the selected game's, whenever the opponent belongs to that game; otherwise no spread
      (the Game Script check then counts as unverified) and the form's date.
    """
    explicit = opponent_choice not in (None, "", "None", AUTO_OPP)
    why = ""
    if explicit:
        opp: Optional[str] = str(opponent_choice)
    elif len(board_teams) == 2:
        mine, why = team_in_game(player_name, board_teams)
        opp = opponent_for(mine, board_teams) if mine else None
    else:
        opp, why = None, "no game selected"
    in_game = opp is not None and any(nickname(opp) == nickname(t) for t in board_teams)
    return {"opponent": opp, "from_game": bool(in_game and not explicit), "in_game": bool(in_game), "why": "" if opp else why,
            "spread": board_spread if in_game else None,
            "game_date": (board_date or form_date) if in_game else form_date}


def _now_et_text() -> str:
    """Current Eastern time as 'YYYY-MM-DD HH:MM' (UTC fallback if zoneinfo is unavailable)."""
    try:
        return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def remember_links(summary: pd.DataFrame, stat_label: str) -> None:
    """Keep each board row's DraftKings links so an evaluation of that prop can save them with its snapshot (read by record_snapshot)."""
    if summary is None or summary.empty or "OverLink" not in summary.columns:
        return
    store = st.session_state.setdefault("bet_links", {})
    for r in summary.itertuples():
        try:
            store[(str(r.Player).strip().lower(), str(stat_label).upper().strip(), round(float(r.Line), 2))] = (str(r.OverLink or ""), str(r.UnderLink or ""))
        except (TypeError, ValueError):
            continue


def links_for(name: str, stat_label: str, line: float) -> Tuple[str, str]:
    """(over link, under link) remembered for this prop, or empty strings."""
    try:
        return st.session_state.get("bet_links", {}).get((str(name).strip().lower(), str(stat_label).upper().strip(), round(float(line), 2)), ("", ""))
    except (TypeError, ValueError):
        return ("", "")


def _record_close(summary: pd.DataFrame, stat: str, game_date: str, commence: str, cached_age: Optional[float]) -> None:
    """Use a freshly pulled DraftKings board as the latest 'close' of matching saved props (see prop_review.py). Never breaks the screen."""
    try:
        from zoneinfo import ZoneInfo as _Z
        seen = (datetime.now(_Z("America/New_York")) - timedelta(seconds=float(cached_age or 0))).strftime("%Y-%m-%d %H:%M")
        new, n = prop_review.record_close(_fav_snaps(), summary, stat, str(game_date), str(commence), seen, DATE_COL_CLV)
        if n:
            st.session_state["snapshots"] = save_snapshots(new, force=False)
    except Exception:
        pass


def _blend_info() -> Dict[str, Any]:
    """Market-blend weight fitted from the graded snapshots (see prop_review.py)."""
    try:
        return prop_review.fit_blend(_fav_snaps())
    except Exception:
        return prop_review.fit_blend(None)      # never let the blend break the screen: fall back to the starting assumption


def _fav_save(df: pd.DataFrame) -> pd.DataFrame:
    """Save snapshots after a star change (used by the favorite controls)."""
    return save_snapshots(df, force=True)


def _fav_snaps() -> pd.DataFrame:
    """The saved snapshots (loaded on first use) that favorites live in."""
    ss = st.session_state
    if "snapshots" not in ss:
        ss["snapshots"] = load_snapshots()
    return ss["snapshots"]


def pin_assessment(res: Dict[str, Any], stat_label: str, line: float, over: float, under: float) -> Dict[str, Any]:
    """Pinnacle cross-check for the side the app shows ({} when no Pinnacle board was fetched for this stat)."""
    ss = st.session_state
    if str(ss.get("pin_stat", "")).upper() != str(stat_label).upper():
        return {}
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    return pin_check.for_player(ss.get("pin_summary"), str(res.get("player_name", "")), float(line), float(over), float(under), str(side), stat=stat_label)


def cons_assessment(res: Dict[str, Any], stat_label: str, line: float, over: float, under: float) -> Dict[str, Any]:
    """Consensus fair price (Pinnacle + up to 8 other books) for the side the app shows ({} when no books were fetched for this stat)."""
    ss = st.session_state
    if str(ss.get("pin_stat", "")).upper() != str(stat_label).upper():
        return {}
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    return consensus.for_player(ss.get("cons_summary"), str(res.get("player_name", "")), float(line), float(over), float(under), str(side),
                                stat=stat_label)


def refresh_prop() -> None:
    """Button callback: pull this prop's current DraftKings + Pinnacle price (one market, about 1 credit) and re-evaluate on it."""
    ss = st.session_state
    ctx, res = ss.get("last_ctx") or {}, ss.get("last_res") or {}
    stat, player = str(ctx.get("stat", "")), str(res.get("player_name") or ctx.get("player", ""))
    market, api_key = ODDS_API_MARKETS.get(stat), _secret("ODDS_API_KEY")
    gd = ctx.get("game_date")
    day = gd.isoformat() if hasattr(gd, "isoformat") else (str(gd) if gd else None)
    try:
        if not market or not api_key:
            raise RuntimeError("this stat has no DraftKings market, or the Odds API key is missing")
        events, err = list_nba_events(api_key)                  # the game list costs no credits
        if err:
            raise RuntimeError(err)
        try:
            own = player_team_name(player)
        except Exception:
            own = None
        ev = live_refresh.find_event(events, [ctx.get("opponent"), own], day)
        if ev is None:
            raise RuntimeError("couldn't find this player's game in the Odds API list (pick the game in Step 2 and try again)")
        (board, err), _ = odds_credits.fetch_cached(("NBA", ev["id"], market, True), lambda: fetch_nba_prop_board(ev["id"], market, api_key, True),
                                                    lambda v: v[1] is None and not v[0].empty, refresh=True)
        if err:
            raise RuntimeError(odds_credits.friendly_error(err))
        dk, pin_df = pin_check.split(board, "Book")
        ss["pin_summary"], ss["pin_stat"] = (summarize_board(pin_df) if not pin_df.empty else pd.DataFrame()), stat
        ss["cons_summary"] = consensus.summarize(board)
        row = live_refresh.find_row(summarize_board(dk), player)
        if row is None:
            ss["refresh_msg"] = ("warning", f"DraftKings no longer lists {player} {stat}: the prop may be pulled or locked.")
            return
        moved = live_refresh.movement(ctx, row)
        if ev["started"]:                         # live price: show it, but don't re-evaluate (or overwrite the pregame snapshot)
            ss["refresh_msg"] = ("warning", f"⚠️ The game has started, so this is a LIVE price: {moved}. Not re-evaluated: the model and "
                                            "the verdict are built for pregame bets, and your pregame snapshot is kept for grading.")
            return
        _queue_open(player, stat, row["Line"], row["Over"], row["Under"], ctx.get("opponent"), day or "")
        ss["refresh_msg"] = ("success", f"🔄 Fresh DraftKings price: {moved}. Re-evaluated below.")
    except Exception as e:
        ss["refresh_msg"] = ("error", f"Couldn't refresh: {str(e)[:160]}")


def render_refresh() -> None:
    """The refresh button and the result of the last refresh."""
    msg = st.session_state.pop("refresh_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    st.button("🔄 Refresh this prop's line (about 1 credit)", key="refresh_prop", on_click=refresh_prop,
              help="Pulls DraftKings' and Pinnacle's current price for just this prop and re-runs the evaluation and the verdict.")


def render_verdict(res: Dict[str, Any], stat: str, line: float, over: float, under: float) -> None:
    """The plain BET / STRONG BET / FADE / PASS box at the top of an evaluation (rule and evidence in verdict.py)."""
    if (res.get("context") or {}).get("started"):
        st.warning("⏸️ **Game in progress: no verdict.** This line is live, and the model and verdicts are built for pregame bets. "
                   "This evaluation wasn't saved as a snapshot, so your pregame prediction stays the one that gets graded.")
        return
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    a = pin_assessment(res, stat, line, over, under) or {}
    try:
        ev = (prop_review.blend_sides(res, float(_blend_info()["w"])).get(side) or {}).get("ev_blend")
    except Exception:
        ev = None
    s = (res.get("sides") or {}).get(side) or {}
    try:
        edge = float(s.get("p_model")) - float(s.get("p_market"))
    except (TypeError, ValueError):
        edge = None
    vol = res.get("three_volume") or {}
    verdict.render(st, verdict.verdict(side, over if side in ("Over", "Yes") else under, a.get("FLAG"), a.get("GAP_PP"), ev, stat,
                                       model_edge=edge, volume_p_over=vol.get("p_over")))
    render_v2(res, stat, line, over, under)
    if vol:
        st.caption(f"🎯 3-point volume: {vol['att_recent']:.1f} attempts over his last {int(vol['games'])} games × {vol['pct']:.0f}% "
                   f"= {vol['exp_makes']:.1f} expected makes → Over {line:g} about {vol['p_over']:.0f}% "
                   f"(Unders are skipped at {verdict.VOL_SKIP_P:g}%+).")


def render_v2(res: Dict[str, Any], stat: str, line: float, over: float, under: float) -> None:
    """🧪 v2 gates for this prop (tracking line under the verdict; skipped if v2_verdict.py isn't uploaded)."""
    try:
        import v2_verdict
        c = cons_assessment(res, stat, line, over, under) or {}
        inp = v2_verdict.inputs_from_result(res)
        r = v2_verdict.one(float(line), float(over), float(under), c.get("CONS_P_OVER"), c.get("CONS_N"), stat, inp["V2_MED"], inp["V2_FLAGS"])
        v2_verdict.render(st, r, inp["V2_MED"], float(line))
    except Exception:
        pass


def render_pin_panel(res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    """One line under the Evaluate button: does Pinnacle agree with the side shown?"""
    a = pin_assessment(res, ctx.get("stat", ""), ctx.get("line", 0.0), ctx.get("over", -110), ctx.get("under", -110))
    if not a:
        return
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or ""
    show = {"Agrees": st.success, "Disagrees": st.warning}.get(a["FLAG"], st.info)
    show(f"**Pinnacle cross-check ({side}): {a['FLAG']}.** {a['TEXT']}")
    c = cons_assessment(res, ctx.get("stat", ""), ctx.get("line", 0.0), ctx.get("over", -110), ctx.get("under", -110))
    if c and c.get("CONS_N"):
        gap = "" if c.get("CONS_GAP") is None else f", {c['CONS_GAP']:+.1f} pts vs DraftKings"
        ev = "" if c.get("CONS_EV") is None else f"; worth {c['CONS_EV']:+.1f}% at DraftKings' price if the market is right"
        st.caption(f"📊 Market consensus ({side}): **{c['FLAG']}**, {c['CONS_P_SIDE']:.1f}% from {c['CONS_N']} book(s){gap}{ev}. "
                   f"Books: {c['CONS_BOOKS']}. Tracking only: it doesn't change the verdict yet.")


def record_snapshot(res: Dict[str, Any], ctx: Dict[str, Any], stat_label: str, line: float, over: float, under: float,
                    source: str) -> None:
    """Save what the model believed for this prop (projection, minutes, probabilities, six-point) so it can be graded later.

    Never raises: a snapshot problem must not break an evaluation. If snapshots.py isn't uploaded yet it is simply skipped.
    """
    ss = st.session_state
    if ctx.get("started"):                   # a live evaluation must not replace (or pose as) the pregame prediction
        ss["snap_live_skipped"] = True
        return
    try:
        import snapshots as sn
    except ImportError:
        ss["snap_missing"] = True            # shown as a warning in main(); evaluation itself is unaffected
        return
    try:
        if "snapshots" not in ss:
            ss["snapshots"] = load_snapshots()
        gd = ctx.get("game_date") or _today_et()
        row = sn.make_row(res, ctx, stat_label, float(line), float(over), float(under), source, _now_et_text(),
                          gd.isoformat() if hasattr(gd, "isoformat") else str(gd), links=links_for(res.get("player_name", ""), stat_label, line),
                          pin=pin_assessment(res, stat_label, line, over, under), cons=cons_assessment(res, stat_label, line, over, under))
        ss["snapshots"] = save_snapshots(sn.upsert(ss["snapshots"], [row]), force=source != "scan")
    except Exception:
        pass


def evaluate_in_context(name: str, stat_label: str, line: float, over: float, under: float, ctx: Dict[str, Any],
                        source: str = "evaluate") -> Dict[str, Any]:
    """Run the full evaluation (six-point included) with a resolved context and the shared model settings.
    Every successful evaluation is also saved as a prediction snapshot (see record_snapshot)."""
    ss = st.session_state
    in_game = bool(ctx.get("in_game")) and len(ss.get("board_teams", [])) == 2
    tip = pd.to_datetime(ss.get("board_commence") or None, utc=True, errors="coerce") if in_game else pd.NaT
    ctx = {**ctx, "game": " @ ".join(ss["board_teams"]) if in_game else "",
           "started": bool(pd.notna(tip) and tip <= pd.Timestamp.now(tz="UTC"))}
    res = evaluate_nba_prop(name, stat_label, float(line), float(over), float(under), ctx["opponent"], ctx["game_date"],
                            ss.get("b2b_effects"), (float(ss["n0_rate"]), float(ss["n0_min"])), _adj_cfg(), ctx["spread"],
                            vegas=ss.get("board_vegas") if in_game else None)
    if "error" not in res:
        res["context"] = ctx
        record_snapshot(res, ctx, stat_label, line, over, under, source)
    return res


def run_form_evaluation(player_name: str, stat_label: str, line: float, over: float, under: float,
                        opponent_choice: Optional[str], game_day: Optional[date]) -> Dict[str, Any]:
    """What the Evaluate button runs: resolves the context from the form plus the selected game, then evaluates."""
    ss = st.session_state
    ctx = resolve_context(player_name, opponent_choice, game_day, ss.get("board_teams", []), ss.get("board_spread"), ss.get("board_date"))
    return evaluate_in_context(player_name, stat_label, line, over, under, ctx)


def _bp_tag(rows: pd.DataFrame) -> None:
    """Save the Best Picks list just scanned (rank, side, ✓) on the props' snapshots, so Daily results can grade it."""
    import favorites as fv
    st.session_state["snapshots"] = _fav_save(fv.tag_best_picks(_fav_snaps(), rows))


def _bp_track(rows: pd.DataFrame) -> None:
    """STRONG tracker: record every scanned prop's verdict on its snapshots (saved by the Best Picks tag that runs right after)."""
    import strong_track
    snaps = strong_track.update(_fav_snaps(), rows, _now_et_text())
    try:
        snaps = injury_watch.tag(snaps, rows)          # 🚑 baseline / newly-out teammates, graded later in Daily results
    except Exception:
        pass
    st.session_state["snapshots"] = snaps


def _bp_track_labels(rows: pd.DataFrame) -> pd.Series:
    """TRACK text for Best Picks rows ('⭐ since 7:05 AM · 3/3 scans')."""
    import strong_track
    return strong_track.labels(_fav_snaps(), rows)


def _bp_star(rows: pd.DataFrame) -> int:
    """Favorite the given Best Picks rows (they were saved as snapshots by the scan); returns how many were starred."""
    import favorites as fv
    new, n = fv.star_many(_fav_snaps(), rows)
    if n:
        st.session_state["snapshots"] = _fav_save(new)
    return n


BP_DEFAULT_STATS = ["Points", "Rebounds", "Assists", "3-Pointers Made"]
BP_KEEP_KEYS = ("board_teams", "board_spread", "board_date", "board_vegas", "pin_summary", "pin_stat", "cons_summary")


def _bp_games() -> pd.DataFrame:
    """Upcoming NBA games for the Best Picks tab: id, label, day (ET date), home, away."""
    events, err = list_nba_events(_secret("ODDS_API_KEY"))
    if err:
        raise RuntimeError(odds_credits.friendly_error(err))
    return events.rename(columns={"game_date": "day"}) if not events.empty else pd.DataFrame(columns=["id", "label", "day", "home", "away"])


def _bp_fetch_board(game: Any, stat: str) -> pd.DataFrame:
    """One game's DraftKings board for a stat (10-min cache shared with the Evaluate tab); sets the game context the evaluation reads."""
    ss = st.session_state
    api_key, ev_id, market = _secret("ODDS_API_KEY"), str(game["id"]), ODDS_API_MARKETS[stat]
    (board, err), age = odds_credits.fetch_cached(("NBA", ev_id, market, True), lambda: fetch_nba_prop_board(ev_id, market, api_key, True),
                                                  lambda v: v[1] is None and not v[0].empty)
    if err:
        raise RuntimeError(odds_credits.friendly_error(err))
    dk, pin_df = pin_check.split(board, "Book")
    away, home, day = str(game["away"]), str(game["home"]), str(game.get("day", ""))
    extras = ss.setdefault("bp_game_ctx", {})
    if ev_id not in extras:                                   # spread (ESPN first, free) and Vegas total: once per game
        extras[ev_id] = (fetch_game_spread(ev_id, api_key, away, home, day)[0], fetch_game_lines(away, home, day))
    ss["board_teams"], ss["board_date"] = [away, home], _iso_to_date(day)
    ss["board_commence"] = str(game.get("commence", ""))
    ss["board_spread"], ss["board_vegas"] = extras[ev_id]
    ss["pin_summary"], ss["pin_stat"] = (summarize_board(pin_df) if not pin_df.empty else pd.DataFrame()), stat
    ss["cons_summary"] = consensus.summarize(board)
    summary = summarize_board(dk)
    remember_links(summary, stat)
    _record_close(summary, stat, day, str(game.get("commence", "")), age)
    return summary


def _bp_injury_fields(name: str, res: Mapping[str, Any]) -> Dict[str, Any]:
    """🚑 injury watch fields for a Best Picks row: teammates newly out since today's first scan (baseline kept on the snapshots)."""
    ss = st.session_state
    day = str(ss.get("board_date") or _today_et())[:10]
    mem = ss.setdefault("inj_seen", {})
    if ss.get("inj_seeded") != day:
        injury_watch.seed(mem, _fav_snaps(), day)
        ss["inj_seeded"] = day
    try:
        return injury_watch.row_fields(mem, day, name, res)
    except Exception:
        return {}


def _bp_evaluate(game: Any, stat: str, name: str, line: float, over: float, under: float) -> Optional[Dict[str, Any]]:
    """Evaluate one prop in its game (same path as the board scan) and return its Best Picks row."""
    ss = st.session_state
    day = ss.get("board_date") or _today_et()
    ctx = resolve_context(name, None, day, ss["board_teams"], ss.get("board_spread"), day)
    if ctx["opponent"] is None:
        return None
    res = evaluate_in_context(name, stat, line, over, under, ctx, source="scan")
    if "error" in res:
        return None
    od = res.get("opp_detail") or {}
    pos = od.get("pos") or {}
    row = best_picks.make_row(res, stat, line, " @ ".join(ss["board_teams"]), position_of(name) or "", od.get("abbr") or str(ctx["opponent"]),
                              pos.get("rank"), pos.get("n_teams"), rank_note=str(res.get("rank_note") or ""))
    if row:
        a = pin_check.for_player(ss.get("pin_summary"), name, line, over, under, row["SIDE"], stat=stat)
        row.update(PIN=a["FLAG"], PIN_GAP=a.get("GAP_PP"), PIN_LINE=a.get("PIN_LINE"), PIN_EV=a.get("PIN_EV"))
        c = consensus.for_player(ss.get("cons_summary"), name, line, over, under, row["SIDE"], stat=stat)
        row.update(CONS=c["FLAG"], CONS_GAP=c.get("CONS_GAP"), CONS_EV=c.get("CONS_EV"), CONS_N=c.get("CONS_N"), CONS_P_OVER=c.get("CONS_P_OVER"))
        row.update(_bp_injury_fields(name, res))
    return row


def _queue_open(player: str, stat: str, line: Any, over: Any, under: Any, opponent: Optional[str] = None, game_date: Any = None) -> str:
    """Queue a prop for the Evaluate form (applied at the top of the next run, before the form is drawn) and say what was loaded."""
    nums = pd.to_numeric(pd.Series([line, over, under]), errors="coerce")
    if nums.isna().any():
        raise RuntimeError("that row has no line or prices saved.")
    label = next((s for s in STATS if s.upper() == str(stat).strip().upper()), None)
    if label is None:
        raise RuntimeError(f"'{stat}' isn't one of the Evaluate tab's stats.")
    st.session_state["open_request"] = {"player": str(player), "stat": label, "line": float(nums[0]), "over": int(nums[1]), "under": int(nums[2]),
                                        "opponent": str(opponent) if opponent and str(opponent) not in ("nan", "None") else None,
                                        "game_date": str(game_date or "")}
    return f"Loaded {player} {label} {float(nums[0]):g} into the ⚡ Evaluate tab."


# Recommended model settings: applied at the start of every session, and restorable with one tap if a slider or box was
# changed by accident (easy on a phone while scrolling).
RECOMMENDED_SETTINGS: Dict[str, Any] = {
    "adj_inj": True, "adj_opp": True, "adj_vegas": True, "adj_absorb": 1.0, "adj_per_stat": True, "adj_role_auto": True,
    "n0_rate": int(N_PRIOR_RATE), "n0_min": int(N_PRIOR_MIN),
}
SETTING_LABELS: Dict[str, str] = {
    "adj_inj": "Injured / returning teammates", "adj_opp": "Stat-specific opponent factors (also gives the position ranks)",
    "adj_vegas": "Vegas total and spread", "adj_absorb": "Usage absorption strength", "adj_per_stat": "Per-stat calibrated weights",
    "adj_role_auto": "Detect role changes", "n0_rate": "Per-minute rate weight", "n0_min": "Minutes weight",
}


def recommended(ss: Mapping[str, Any]) -> Dict[str, Any]:
    """RECOMMENDED_SETTINGS, with the last-season weights you applied from the calibration this session (if any)."""
    rec = dict(RECOMMENDED_SETTINGS)
    if ss.get("n0_applied"):
        rec["n0_rate"], rec["n0_min"] = (int(x) for x in ss["n0_applied"])
    return rec


def restore_settings() -> None:
    """Put every model setting back to the recommended values (a button callback: runs before the widgets are drawn)."""
    ss = st.session_state
    ss.update(recommended(ss))
    if not ss.get("n0_applied"):
        ss.pop("n0_by_stat", None)


def settings_off(ss: Mapping[str, Any]) -> List[str]:
    """Plain-English list of settings that differ from the recommended ones."""
    def fmt(v: Any) -> str:
        return ("on" if v else "off") if isinstance(v, bool) else f"{v:g}" if isinstance(v, (int, float)) else str(v)
    def same(a: Any, b: Any) -> bool:
        return a == b if isinstance(b, bool) else abs(float(a or 0) - float(b)) < 1e-9
    return [f"{SETTING_LABELS[k]}: {fmt(ss.get(k))} (recommended {fmt(v)})" for k, v in recommended(ss).items()
            if k in ss and not same(ss.get(k), v)]


def _apply_open_request() -> None:
    """Move a queued prop into the Evaluate form and evaluate it this run."""
    ss = st.session_state
    req = ss.pop("open_request", None)
    if not req:
        return
    gd = _iso_to_date(req["game_date"]) if req["game_date"] else None
    ss.update(player=req["player"], stat=req["stat"], line=req["line"], over=req["over"], under=req["under"],
              opp=req["opponent"] or AUTO_OPP, game_date=gd or ss.get("board_date") or _today_et())
    ss["pending_eval"] = True


def _open_snapshot_row(row: Mapping[str, Any]) -> str:
    """Click handler for saved-prediction rows (Snapshots and Parlay tabs): the saved line, prices, opponent and date."""
    return _queue_open(row["PLAYER"], row["STAT"], row["LINE"], row["OVER_ODDS"], row["UNDER_ODDS"], row.get("OPPONENT"), row.get("GAME_DATE"))


def _open_board_row(row: Mapping[str, Any]) -> str:
    """Click handler for the Step 3 board: that player's DraftKings line and prices; the opponent comes from the selected game."""
    ss = st.session_state
    return _queue_open(row["Player"], ss.get("board_stat") or ss.get("stat"), row["Line"], row["Over"], row["Under"], None,
                       ss.get("board_date") or "")


def _bp_board_row(row: Mapping[str, Any]) -> Tuple[Any, pd.Series]:
    """(game, current DraftKings board row) for a Best Picks row; raises with a plain reason if either is gone."""
    games = st.session_state.get("bp_games")
    hit = games[games["id"].astype(str) == str(row.get("EVENT_ID", ""))] if games is not None and "id" in games else pd.DataFrame()
    if hit.empty:
        raise RuntimeError("that game is no longer in the game list. Press Load and Refresh now.")
    game = hit.iloc[0]
    summary = _bp_fetch_board(game, str(row["STAT"]))          # the board pulled by the scan (free if under 10 minutes old); sets the game context
    m = summary[summary["Player"].map(pin_check.norm) == pin_check.norm(row["PLAYER"])] if not summary.empty else summary
    if m.empty:
        raise RuntimeError(f"{row['PLAYER']} is no longer on DraftKings' {row['STAT']} board.")
    return game, m.iloc[0]


def _bp_open_note(row: Mapping[str, Any], r: pd.Series) -> str:
    moved = abs(float(r["Line"]) - float(row["LINE"])) > 1e-9
    return (f"Loaded {row['PLAYER']} {row['STAT']} {float(r['Line']):g} into the ⚡ Evaluate tab"
            + (f" (the line has moved from {float(row['LINE']):g})" if moved else "") + ". Open that tab to see the full evaluation.")


def _bp_open(row: Mapping[str, Any]) -> str:
    """Load a clicked Best Picks row into the Evaluate form (current line and prices) and evaluate it on the next render of that tab."""
    ss = st.session_state
    _game, r = _bp_board_row(row)
    ss.update(player=str(row["PLAYER"]), stat=str(row["STAT"]), line=float(r["Line"]), over=int(r["Over"]), under=int(r["Under"]),
              opp=AUTO_OPP, game_date=ss.get("board_date") or _today_et())
    ss["pending_eval"] = True
    return _bp_open_note(row, r)


def _call_supported(fn: Any, what: str, **kwargs: Any) -> Any:
    """Call `fn` with only the keyword options it accepts. If an older copy of a helper file is in the repo, the app keeps working
    and says which file to re-upload instead of crashing."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        st.warning(f"{what} in your GitHub repo is an older version than app.py, so these features are off: {', '.join(dropped)}. "
                   f"Upload the new {what} and reboot.")
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def render_best_picks() -> None:
    """🏆 Best Picks tab."""
    if not _secret("ODDS_API_KEY"):
        st.warning("Please configure `ODDS_API_KEY` in Streamlit Secrets.")
        return
    try:
        if injury_watch.refresh_cache(st.session_state, load_injuries()[0]):
            st.caption("🚑 The injury report changed since the last scan: every prop will be re-evaluated on the next scan.")
    except Exception:
        pass
    _call_supported(best_picks.render, "best_picks.py", st=st, stats=list(ODDS_API_MARKETS), default_stats=BP_DEFAULT_STATS, list_games=_bp_games, fetch_board=_bp_fetch_board,
                      evaluate=_bp_evaluate, keep_keys=BP_KEEP_KEYS, after_scan=cloud_store.flush, star=_bp_star,
                      credits_note=lambda: odds_credits.credits_status()[0] or "", blend_info=_blend_info, open_pick=_bp_open, tag=_bp_tag,
                      track=_bp_track, track_labels=_bp_track_labels)


def scan_board(summary: pd.DataFrame, stat_label: str, game_teams: List[str], spread: Optional[float],
               game_date: Optional[date], progress: Any = None) -> Dict[str, Any]:
    """Run the full evaluation (and six-point check) for every player on the odds board.

    Same context rules as the Evaluate button (resolve_context). Each player maps to his six-point result, or to a short
    reason string when he couldn't be scored (shown after a dash in the table).
    """
    out: Dict[str, Any] = {}
    n = len(summary)
    for k, (_, r) in enumerate(summary.iterrows()):
        name = str(r["Player"])
        if r[["Line", "Over", "Under"]].isna().any():     # incomplete offer: nothing to score
            out[name] = "incomplete odds"
            continue
        if progress is not None:
            progress.progress(k / max(n, 1), text=f"Scanning {with_pos(name)} ({k + 1}/{n})")
        try:
            ctx = resolve_context(name, None, game_date, game_teams, spread, game_date)
            if ctx["opponent"] is None:
                out[name] = ctx["why"] or "not in this game"
                continue
            res = evaluate_in_context(name, stat_label, r["Line"], r["Over"], r["Under"], ctx, source="scan")
            out[name] = f"error: {res['error']}"[:80] if "error" in res else res.get("six_point") or "no six-point result"
        except Exception as e:
            out[name] = f"error: {str(e)[:70]}"
    if progress is not None:
        progress.progress(1.0, text="Scan complete")
    cloud_store.flush()                      # the scan saved many snapshots in a row: send the last ones now
    return out


def main() -> None:
    st.markdown(
        """
        <div class="vision-header" style="padding: 20px;">
            <div class="vision-title">⚡ NBA Prop Evaluator</div>
            <div class="vision-sub">Quantitative Monte Carlo NBA Player Prop Analytics Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ss = st.session_state
    api_key = _secret("ODDS_API_KEY")
    cloud_store.configure(_secret("GITHUB_GIST_TOKEN"))
    try:
        verdict.BLEND_W = float(_blend_info()["w"])   # calibrated model weight for every verdict (see verdict.py, Dec 11 update)
    except Exception:
        pass
    verdict.render_mode_switch(st)                 # 👀 Observe (default) / 🛡️ Strict: sets the rule for every verdict below
    for key, default in (("player", "Jayson Tatum"), ("stat", STATS[0]), ("line", 26.5), ("over", -110),
                         ("under", -110), ("opp", AUTO_OPP), ("board_teams", []), ("editor_ver", 0), ("game_date", _today_et()),
                         ("adj_inj", True), ("adj_opp", True), ("adj_absorb", 1.0), ("adj_out", ""), ("adj_q", ""), ("adj_in", ""),
                         ("adj_vegas", True), ("board_vegas", None), ("adj_role_auto", True), ("adj_role", ""), ("adj_per_stat", True)):
        ss.setdefault(key, default)
    _apply_open_request()
    if "b2b_effects" not in ss:
        ss["b2b_effects"] = load_effects_file()
    if not ss.get("settings_ready"):                 # new session: every model setting starts at the recommended value
        restore_settings()
        ss["settings_ready"] = True
    if ss.get("pw_pending"):                       # applied from the backtest tab; must be set before the sliders exist
        ss["n0_rate"], ss["n0_min"] = ss.pop("pw_pending")
    if "bet_log" not in ss:
        ss["bet_log"] = read_log_file()

    if ss.get("snap_missing"):
        st.warning("snapshots.py is not uploaded to the app's GitHub repo, so predictions are NOT being saved. Upload it (it is in the zip).")
    tab_eval, tab_best, tab_log, tab_snap, tab_parlay, tab_bt = st.tabs(["⚡ Evaluate", "🏆 Best Picks", "📒 Bet Log", "📸 Snapshots", "🎟️ Parlay", "🔬 B2B Backtest"])
    with tab_best:
        render_best_picks()
    with tab_eval:
        off = settings_off(ss)
        if off:
            st.warning("⚠️ Model settings differ from the recommended ones: " + "; ".join(off) + ".")
            st.button("↩️ Restore recommended settings", key="restore_settings", on_click=restore_settings)
        render_game_notes_panel()
        with st.expander("📡 Fetch Live DraftKings Lines (The Odds API)", expanded=True):
            if not api_key:
                st.warning("Please configure `ODDS_API_KEY` in Streamlit Secrets.")
            else:
                selected_stat_label = st.selectbox("Select Prop Market", list(ODDS_API_MARKETS.keys()), key="live_stat_market")
                market_key = ODDS_API_MARKETS[selected_stat_label]
                if st.button("Step 1: Load Upcoming NBA Games", key="load_nba_games"):
                    events_df, err = list_nba_events(api_key)
                    if err:
                        st.error(odds_credits.friendly_error(err))
                    else:
                        ss["events_df"] = events_df
                events_df = ss.get("events_df")
                if events_df is not None and not events_df.empty:
                    game_idx = st.selectbox("Step 2: Select Game", range(len(events_df)), format_func=lambda i: str(events_df.loc[i, "label"]), key="live_game_idx")
                    refresh = st.checkbox("Refresh odds (costs credits; otherwise a board fetched in the last 10 min is reused for free)",
                                          key="refresh_odds")
                    use_pin = st.checkbox("Also pull Pinnacle to cross-check DraftKings (one request for both books; shown as information only)", value=True, key="use_pin")
                    if st.button(f"Step 3: Fetch {selected_stat_label} Odds", key="fetch_board_odds"):
                        ev_id = str(events_df.loc[game_idx, "id"])
                        (board_df, err), cached_age = odds_credits.fetch_cached(
                            ("NBA", ev_id, market_key, bool(use_pin)), lambda: fetch_nba_prop_board(ev_id, market_key, api_key, bool(use_pin)),
                            lambda v: v[1] is None and not v[0].empty, refresh)
                        if err:
                            st.error(odds_credits.friendly_error(err))
                        else:
                            st.caption(odds_credits.cache_note(cached_age))
                            ss["board_df"], pin_df = pin_check.split(board_df, "Book")
                            _record_close(summarize_board(ss["board_df"]), selected_stat_label, str(events_df.loc[game_idx].get("game_date", "")),
                                          str(events_df.loc[game_idx].get("commence", "")), cached_age)
                            ss["pin_summary"] = summarize_board(pin_df) if use_pin and not pin_df.empty else pd.DataFrame()
                            ss["pin_stat"] = selected_stat_label if use_pin else ""
                            ss["cons_summary"] = consensus.summarize(board_df) if use_pin else pd.DataFrame()
                            ss["board_token"], ss["board_scan"] = uuid.uuid4().hex, None
                            ss["board_stat"] = selected_stat_label
                            ss["board_teams"] = [str(events_df.loc[game_idx, "away"]), str(events_df.loc[game_idx, "home"])]
                            ss["board_commence"] = str(events_df.loc[game_idx].get("commence", ""))
                            ss["board_spread"], spread_err = fetch_game_spread(
                                ev_id, api_key, str(events_df.loc[game_idx, "away"]), str(events_df.loc[game_idx, "home"]),
                                str(events_df.loc[game_idx].get("game_date", "")))
                            if spread_err:
                                st.warning(f"{spread_err} The Game Script check can't be verified without it.")
                            ss["board_date"] = _iso_to_date(events_df.loc[game_idx].get("game_date", ""))
                            ss["board_vegas"] = fetch_game_lines(str(events_df.loc[game_idx, "away"]), str(events_df.loc[game_idx, "home"]),
                                                                 str(events_df.loc[game_idx].get("game_date", "")))
                            if ss["board_vegas"]:
                                st.caption(f"Vegas total for this game: {ss['board_vegas']['total']:g} (from ESPN, free).")
                _credit_text, _credit_level = odds_credits.credits_status()
                if _credit_level in ("low", "out"):
                    st.warning(_credit_text)
                elif _credit_text:
                    st.caption(_credit_text)
                board_df = ss.get("board_df")
                if board_df is not None and not board_df.empty:
                    summary = summarize_board(board_df)
                    remember_links(summary, ss.get("board_stat", selected_stat_label))
                    summary = summary.drop(columns=["OverLink", "UnderLink"], errors="ignore")      # links are used by Place Bet and the parlay slip, not shown here
                    scan = ss.get("board_scan")
                    shown = summary
                    if scan and scan.get("token") == ss.get("board_token"):
                        shown = add_six_point_column(summary, scan["six"])
                    _why = positions_problem()
                    if _why:
                        st.warning(f"Player positions couldn't be loaded: {_why}. Reload the page to retry.")
                    shown_pos = shown.copy()
                    shown_pos.insert(1, "Pos", shown_pos["Player"].map(lambda n: position_of(str(n)) or "—"))
                    if ss.get("pin_stat"):
                        shown_pos = pin_check.table(shown_pos, ss.get("pin_summary"), ss.get("pin_stat"))
                        st.caption("Pin columns: Pinnacle's line, its no-vig Over %, and what a DraftKings Over / Under is worth if Pinnacle's price is right (same line only; — = Pinnacle has no price).")
                    shared_ui.clickable_table(st, style_tags(shown_pos) if "Six-Point" in shown_pos else shown_pos,
                                              shown_pos[["Player", "Line", "Over", "Under"]].reset_index(drop=True), _open_board_row, "board_table",
                                              "👆 Click a row (the box at its left edge) to evaluate that player below.", use_container_width=True)
                    st.caption(LEGEND)
                    shared_ui.render_favorites(st, _fav_snaps(), _fav_save, stat=ss.get("board_stat") or selected_stat_label,
                                               title=f"⭐ Favorite {ss.get('board_stat') or selected_stat_label} props (scan the board first to list every player)")
                    if st.button("🔎 Scan board for 5/6 & 6/6 props", key="scan_board_btn"):
                        bar = st.progress(0.0, text="Starting scan...")
                        ss["board_scan"] = {"token": ss.get("board_token"),
                                            "six": scan_board(summary, ss.get("board_stat", selected_stat_label), ss["board_teams"],
                                                              ss.get("board_spread"), ss.get("board_date") or _today_et(), bar)}
                        st.rerun()
                    summary = shown[[c for c in summary.columns]]
                    player_pick = st.selectbox("Step 4: Choose Player to Evaluate", summary["Player"].tolist(), key="pick_player_dropdown", format_func=with_pos)
                    pick_photo = player_headshot_url(str(player_pick))
                    if pick_photo:
                        st.image(pick_photo, width=110)
                    matched_row = summary[summary["Player"] == player_pick]
                    if not matched_row.empty:
                        r = matched_row.iloc[0]
                        if st.button(f"⚡ Populate {with_pos(player_pick)} ({r['Line']} | Over {r['Over']} / Under {r['Under']})", key="populate_btn_odds"):
                            ss.update(player=player_pick, stat=ss.get("board_stat", selected_stat_label), line=float(r["Line"]),
                                      over=int(r["Over"]), under=int(r["Under"]), opp=AUTO_OPP,
                                      game_date=ss.get("board_date") or _today_et())
                            ss["pending_eval"] = True          # evaluate right away, like the NFL app: metrics load without a second click
                            st.rerun()

        with st.expander("⚙️ Model settings: how much weight does last season get?", expanded=False):
            s1, s2 = st.columns(2)
            s1.slider("Per-minute rate: last-season weight (pseudo-games)", 0, 40, key="n0_rate")
            s2.slider("Minutes: last-season weight (pseudo-games)", 0, 40, key="n0_min")
            st.caption("Weight w means last season counts like w extra games next to this season's n games, so its share is w / (n + w). "
                       "0 = trust this season only. Rates are stable year to year (higher weight); minutes and roles change more (lower). "
                       "Press Evaluate to apply. Use the B2B Backtest tab to estimate these from data.")
            st.checkbox("Use each stat's own calibrated rate weight (recommended)", key="adj_per_stat",
                        help="Threes lean almost fully on this season (2); steals and blocks lean on last season (24-32). "
                             "Untick to use the rate slider for every stat.")
            st.caption("Per-stat rate weights in use: " + ", ".join(
                f"{k.title()} {v:g}" for k, v in (ss.get("n0_by_stat") or N_PRIOR_RATE_BY_STAT).items())
                + ". The rate slider applies only to stats not listed (or to all when unticked); the minutes slider always applies.")
            st.checkbox("Detect role changes automatically (his last 5 games' minutes moved 6+ min or 25%+ from last season)", key="adj_role_auto",
                        help="When it fires, last season's minutes are ignored and its per-minute rate counts half, because last season "
                             "describes a different job.")
            st.text_input("Role changed (comma-separated players: traded, new starter, minutes limit)", key="adj_role",
                          help="Forces the same override for these players even when minutes haven't moved yet, e.g. a trade or "
                               "a promotion announced today.")
        with st.expander("🩺 Injuries, usage & matchup settings", expanded=False):
            st.checkbox("Adjust for injured / returning teammates (usage + minutes redistribution)", key="adj_inj")
            st.checkbox("Stat-specific opponent factors (loads league logs: about 30-60s the first time, then cached)", key="adj_opp")
            st.checkbox("Use the Vegas game total and spread for scoring environment (when a game is selected in Step 2)", key="adj_vegas")
            st.slider("Usage absorption strength (scales how much of an absent player's production teammates pick up)", 0.5, 1.0, key="adj_absorb", step=0.05)
            st.text_input("Teammates OUT (comma-separated; adds to the ESPN feed)", key="adj_out")
            st.text_input("Teammates QUESTIONABLE (counted as 50%)", key="adj_q")
            st.text_input("Teammates ACTIVE (overrides a stale injury feed)", key="adj_in")
            st.caption("The feed comes from ESPN and can lag, so check the team's report near tip-off. Press Evaluate to apply.")
        opp_opts = _opp_options(ss["board_teams"])
        with st.form("nba_form"):
            c1, c2, c3 = st.columns([2, 1, 1])
            player_name = c1.text_input("Player Name", value=ss["player"])
            stat_category = c2.selectbox("Stat Category", STATS, index=STATS.index(ss["stat"]) if ss["stat"] in STATS else 0)
            line_val = c3.number_input("Line", step=0.5, value=float(ss["line"]))
            c4, c5, c6, c7 = st.columns(4)
            over_odds = c4.number_input("Over Odds", value=int(ss["over"]))
            under_odds = c5.number_input("Under Odds", value=int(ss["under"]))
            opponent = c6.selectbox("Opponent (optional)", opp_opts, index=opp_opts.index(ss["opp"]) if ss["opp"] in opp_opts else 0)
            game_day = c7.date_input("Game date (ET)", value=ss["game_date"])
            submitted = st.form_submit_button("⚡ Evaluate Prop")

        pending = bool(ss.pop("pending_eval", False))
        if pending and not submitted:          # Populate was pressed: use the populated values, not whatever the form widgets still hold
            player_name, stat_category, line_val = ss["player"], ss["stat"], float(ss["line"])
            over_odds, under_odds, opponent, game_day = int(ss["over"]), int(ss["under"]), ss["opp"], ss["game_date"]
        if submitted or pending:
            ss.update(player=player_name, stat=stat_category, line=line_val, over=over_odds, under=under_odds, opp=opponent, game_date=game_day)
            res = run_form_evaluation(player_name, stat_category, line_val, over_odds, under_odds, opponent, game_day)
            if "error" in res:
                ss["last_res"], ss["last_err"] = None, res["error"]
            else:
                res["uid"] = uuid.uuid4().hex
                ss["last_res"], ss["last_err"] = res, None
                auto_opp = (res.get("context") or {}).get("opponent")
                ss["last_ctx"] = {"player": player_name, "stat": stat_category, "line": float(line_val),
                                  "opponent": auto_opp or (None if opponent in ("None", AUTO_OPP) else opponent), "game_date": game_day,
                                  "over": float(over_odds), "under": float(under_odds)}
        if ss.get("last_err"):
            st.error(ss["last_err"])
        elif ss.get("last_res"):
            render_refresh()
            render_verdict(ss["last_res"], ss["last_ctx"].get("stat", ""), ss["last_ctx"].get("line", 0.0),
                           ss["last_ctx"].get("over", -110), ss["last_ctx"].get("under", -110))
            render_pin_panel(ss["last_res"], ss["last_ctx"])
            render_anchor_live(ss["last_res"], ss["last_ctx"])
            render_recent_form(ss["last_res"], ss["last_ctx"])
            render_books_panel(ss["last_res"], ss["last_ctx"])
            prop_review.render_blend_banner(st, ss["last_res"], _blend_info())
            _c = ss["last_res"].get("context") or {}
            if _c.get("from_game") and _c.get("opponent"):
                st.caption(f"🎯 Opponent auto-selected from the game: **{_c['opponent']}**")
            elif ss.get("opp") in (AUTO_OPP, "None") and not _c.get("opponent"):
                st.caption(f"No opponent was set ({_c.get('why') or 'no game selected'}). Pick a game in Step 2 or choose the opponent in the form.")
            render_results(ss["last_res"], ss["last_ctx"])

        with st.expander("ℹ️ How the model works"):
            st.markdown(
                "- **Projection** = shrunk per-minute rate × shrunk minutes × opponent multiplier. Current-season games "
                "(last 10, EWMA decay 0.8) are blended with last season's rates; the last-season weights (per-minute rate and minutes) are set in Model settings.\n"
                "- **Spread** = pooled coefficient of variation × projection, inflated for estimation uncertainty.\n"
                "- **Distribution**: Normal for points, PRA and the points/rebounds/assists combos; Negative Binomial (Poisson if under-dispersed) for rebounds, assists, 3PM, steals, blocks. 50,000 seeded draws.\n"
                "- **Market**: two-way multiplicative devig. Edge = model % − devigged market %. EV uses the model probability at the offered price (pushes refunded).\n"
                "- **Opponent**: geometric mean of (a) the points-allowed / scoring-pace index and (b) a stat-specific factor: what the opponent allows rotation players relative to their own averages, shrunk by games played (G / (G + 12)), capped ±12%. Not true positional defense. "
                "When a game is selected and ESPN shows its Vegas total, part (a) is replaced by the market's number: the team's implied points "
                "(total ÷ 2 ± spread ÷ 2) vs its season scoring for points props, or the game total vs the team's usual combined score for the rest.\n"
                "- **Injuries & usage**: injured teammates' minutes and production are redistributed to the rest of the rotation (headroom-weighted minutes; usage-weighted points, production-weighted other stats), net of what the player's recent games already reflect, so returning teammates pull usage back down. Absorption rates are assumptions to calibrate.\n"
                "- **Final assessment (6-point check)**: baby line, AI edge, implied chance, defensive rank (season + recent), injury flags, game script (spread under 10). 6/6 = SHARP, 5/6 = LEAN; checks that can't be verified count as failed. Thresholds are in six_point.py.\n"
                "- **Kelly**: ¼ Kelly capped at 5% of bankroll; 0 when EV ≤ 0.\n"
                "- **CLV**: devigged closing probability of your side minus the devigged probability when you bet, same line only. "
                "If the line moved, LINE MOVE shows how far (positive = in your favor)."
            )
    with tab_log:
        render_bet_log()
    with tab_snap:
        render_snapshots()
    with tab_parlay:
        if "snapshots" not in ss:
            ss["snapshots"] = load_snapshots()
        shared_ui.render_parlay(st, ss["snapshots"], _fav_save, _open_snapshot_row)
    with tab_bt:
        render_odds_backtest()
        render_backtest()
        render_position_backtest()


if __name__ == "__main__":
    main()
