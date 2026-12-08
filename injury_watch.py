"""
Injury watch: flag props whose team lost a regular since your first scan of the day. (Tracking only: no verdict change.)

Idea
----
When a regular is ruled out after the books have posted, his teammates' minutes / targets go up. The model already re-prices that
on every evaluation (ESPN injury feed -> minutes and usage redistribution); what was missing is noticing that it CHANGED. So:

    OUT(player, scan) = teammates the injury layer counts at least OUT_P likely to miss AND who matter
                        (NBA: MIN_MPG+ minutes a game; NFL: MIN_SHARE%+ of the team's targets / carries; NFL QB1 OUT = "QB1")
    BASE(team, day)   = OUT at the first scan that saw anyone from the player's team that day (kept on the snapshot, so a restart
                        keeps it). Keyed by team, not player: books often pull a teammate's prop on news and repost it at a new
                        line, so the player's own first scan can already be after the news.
    NEW               = OUT - BASE   (teammates newly out since your first scan; never cleared later that day)
    INJ_EFF           = the injury layer's effect on the projection, % (NBA: usage x minutes effect; NFL: multiplier - 1)

The Best Picks scan re-evaluates every prop when ESPN's report changes (fingerprint of who is OUT / doubtful), so a cached row
can't hide news. No Odds API credits are used: the feed is ESPN's and the lines come from the scan you run anyway.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional

import numpy as np
import pandas as pd

OUT_P = 0.75              # Out / Doubtful
MIN_MPG = 20.0            # NBA: a regular plays 20+ minutes
MIN_SHARE = 10.0          # NFL: 10%+ of the team's targets / carries
SEP = "; "
TEXT_COLS = ("INJ_TEAM", "INJ_BASE", "INJ_NEW")
NUM_COLS = ("INJ_EFF",)


def _inj(res: Mapping[str, Any]) -> Mapping[str, Any]:
    """The injury layer's output from an evaluation (NBA 'injury', NFL 'inj')."""
    return (res.get("injury") or res.get("inj") or {}) if isinstance(res, Mapping) else {}


def key_out(res: Mapping[str, Any]) -> List[str]:
    """Teammates who matter and are counted OUT_P+ likely out for this evaluation, sorted ('QB1' when the NFL QB1 is out)."""
    inj = _inj(res)
    names = []
    for t in inj.get("listed") or []:
        p = float(t.get("p_out") or 0.0)
        if p < OUT_P:
            continue
        if "mpg" in t and float(t.get("mpg") or 0.0) < MIN_MPG:
            continue
        if "share" in t and float(t.get("share") or 0.0) < MIN_SHARE:
            continue
        names.append(str(t.get("name", "")).strip())
    if str(inj.get("qb_flag", "")).startswith("QB1 OUT"):
        names.append("QB1")
    return sorted({n for n in names if n})


def effect(res: Mapping[str, Any]) -> Optional[float]:
    """Injury effect on the projection in % (None when the layer didn't run)."""
    inj = _inj(res)
    if "effect_pct" in inj and inj.get("effect_pct") is not None:
        return 100.0 * float(inj["effect_pct"])
    if inj.get("checked") and inj.get("mult") is not None:
        return 100.0 * (float(inj["mult"]) - 1.0)
    return None


def team_of(res: Mapping[str, Any]) -> str:
    """The evaluated player's team (engine 'team', else the injury layer's), '' when unknown."""
    if not isinstance(res, Mapping):
        return ""
    t = res.get("team") or _inj(res).get("team") or ""
    return "" if str(t).lower() in ("none", "nan") else str(t).strip()


def _key(day: Any, player: str, team: str = "") -> str:
    who = f"team:{str(team).strip().lower()}" if str(team).strip() else str(player).strip().lower()
    return f"{str(day)[:10]}|{who}"


def split(text: Any) -> List[str]:
    """'A; B' -> ['A', 'B'] ('' / NaN -> [])."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    return [s.strip() for s in str(text).split(SEP.strip()) if s.strip() and s.strip().lower() != "nan"]


def seed(memory: MutableMapping[str, List[str]], snaps: Optional[pd.DataFrame], day: Any) -> None:
    """Load the day's saved baselines (INJ_BASE) from the snapshots into `memory`, so a restarted app keeps its first-scan baseline.
    A saved baseline of '' still counts (nobody out at the first scan): rows the tracker touched have INJ_BASE set to '-' then."""
    if snaps is None or snaps.empty or "INJ_BASE" not in snaps.columns:
        return
    dcol = next((c for c in ("GAME_DATE", "GAMEDAY") if c in snaps.columns), None)
    d = snaps if dcol is None else snaps[snaps[dcol].astype(str).str[:10] == str(day)[:10]]
    d = d[d["INJ_BASE"].fillna("").astype(str).str.strip() != ""].sort_values("TS_ET") if "TS_ET" in d.columns else d[d["INJ_BASE"].fillna("").astype(str) != ""]
    teams = d["INJ_TEAM"].fillna("").astype(str) if "INJ_TEAM" in d.columns else pd.Series("", index=d.index)
    for p, t, b in zip(d["PLAYER"].astype(str), teams, d["INJ_BASE"].astype(str)):
        memory.setdefault(_key(day, p, t), [] if b.strip() == "-" else split(b))


def track(memory: MutableMapping[str, List[str]], day: Any, player: str, names: Iterable[str], team: str = "") -> Dict[str, Any]:
    """Compare this scan's OUT list with the team's (else the player's) first-scan baseline for the day. Returns {'base', 'new'}."""
    k, cur = _key(day, player, team), sorted(set(names))
    if k not in memory:
        memory[k] = cur
    base = memory[k]
    return {"base": list(base), "new": sorted(set(cur) - set(base))}


def text(new: Iterable[str]) -> str:
    """'🚑 A, B out since first scan' ('' when nobody)."""
    n = [x for x in new if x]
    return f"🚑 {', '.join(n)} out since first scan" if n else ""


def row_fields(memory: MutableMapping[str, List[str]], day: Any, player: str, res: Mapping[str, Any]) -> Dict[str, Any]:
    """INJ_TEAM / INJ_BASE / INJ_NEW / INJ_EFF / INJ for one Best Picks row ('-' = nobody out at the first scan)."""
    team = team_of(res)
    t = track(memory, day, player, key_out(res), team)
    return {"INJ_TEAM": team, "INJ_BASE": SEP.join(t["base"]) or "-", "INJ_NEW": SEP.join(t["new"]), "INJ_EFF": effect(res),
            "INJ": text(t["new"])}


def fingerprint(feed: Optional[pd.DataFrame]) -> str:
    """Hash of who the league feed has OUT_P+ likely out: when it changes, cached Best Picks rows are re-evaluated."""
    if feed is None or feed.empty or not {"NAME", "P_OUT"} <= set(feed.columns):
        return ""
    f = feed[pd.to_numeric(feed["P_OUT"], errors="coerce").fillna(0) >= OUT_P]
    key = "|".join(sorted(f["NAME"].astype(str).str.strip().str.lower()))
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def refresh_cache(ss: MutableMapping[str, Any], feed: Optional[pd.DataFrame], cache_key: str = "bp_cache") -> bool:
    """Clear the Best Picks row cache when the injury report changed since the last check. True when it was cleared."""
    fp = fingerprint(feed)
    old = ss.get("bp_inj_fp")
    ss["bp_inj_fp"] = fp
    if fp and old is not None and old != fp:
        ss[cache_key] = {}
        return True
    return False


def tag(snaps: Optional[pd.DataFrame], rows: pd.DataFrame) -> pd.DataFrame:
    """Save INJ_BASE (kept once set), INJ_NEW (union over the day: a flag is never cleared) and INJ_EFF (latest) on each scanned prop's
    latest pending snapshot."""
    if snaps is None or snaps.empty or rows is None or rows.empty or "INJ_BASE" not in rows.columns:
        return snaps
    import strong_track
    d = snaps.copy()
    for c in TEXT_COLS:
        if c not in d.columns:
            d[c] = ""
    for c in NUM_COLS:
        if c not in d.columns:
            d[c] = np.nan
    r = rows.assign(SNAP_ID=strong_track._match_ids(d, rows)).dropna(subset=["SNAP_ID"]).drop_duplicates("SNAP_ID", keep="last")
    if r.empty:
        return d
    idx = pd.Series(d.index, index=d["SNAP_ID"].astype(str))
    teams = r["INJ_TEAM"].fillna("") if "INJ_TEAM" in r.columns else pd.Series("", index=r.index)
    for sid, tm, b, n, e in zip(r["SNAP_ID"].astype(str), teams, r["INJ_BASE"].fillna("-"), r["INJ_NEW"].fillna(""), r["INJ_EFF"]):
        if sid not in idx.index:
            continue
        i = idx[sid] if np.isscalar(idx[sid]) else idx[sid].iloc[-1]
        if str(d.at[i, "INJ_BASE"] or "").strip() in ("", "nan"):
            d.at[i, "INJ_BASE"] = str(b)
        if str(tm).strip():
            d.at[i, "INJ_TEAM"] = str(tm)
        d.at[i, "INJ_NEW"] = SEP.join(sorted(set(split(d.at[i, "INJ_NEW"])) | set(split(n))))
        if e is not None and pd.notna(e):
            d.at[i, "INJ_EFF"] = float(e)
    return d
