"""
Prediction snapshots: every evaluation is saved with what the model believed, then graded against the real result.

Math / logic
------------
Per snapshot we keep the model's view: projection (MU, mean), projected minutes, P(Over), P(Under), six-point scores and
failed criteria per side.  Grading joins the player's actual game (same ET date, or the next UTC date) and adds
    STAT_ERR = ACTUAL - MU            MIN_ERR = ACTUAL_MIN - PROJ_MIN       MIN_ERR_PCT = MIN_ERR / PROJ_MIN
    SHOWN_RESULT = Hit / Miss / Push  for the side the app displayed;  EV_RESULT likewise for the model's EV side.
Heuristic miss reason (a hint, not proof): a miss with |MIN_ERR_PCT| >= MIN_MISS_PCT is a minutes miss; otherwise
a miss with the minutes as projected is shooting / usage variance. Sports without minutes (NFL) just report
"actual vs projected". NFL rows are matched to the log by (SEASON, WEEK); NBA rows by game date.
One module serves both apps (identical copy in each repo).
"""
from __future__ import annotations

import os
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

SNAP_PATH = os.environ.get("SNAPSHOT_PATH", "snapshots.csv")
MIN_MISS_PCT = 0.25                 # minutes off by 25%+ of the projection counts as a minutes miss
KEY_COLS: List[str] = ["PLAYER", "STAT", "LINE", "GAME_DATE"]
TEXT_COLS: List[str] = ["SNAP_ID", "TS_ET", "GAME_DATE", "GAME", "PLAYER", "STAT", "OPPONENT", "SOURCE", "SHOWN_SIDE", "EV_SIDE",
                        "TIER_SHOWN", "FAILED_OVER", "FAILED_UNDER", "STATUS", "SHOWN_RESULT", "EV_RESULT", "WHY", "OVER_LINK", "UNDER_LINK", "PIN_FLAG", "FAV", "CLOSE_TS", "PLACED_KIND", "PLACED_SIDE", "PLACED_TS", "BP_SIDE", "BP_BOTH", "BP_SHARP", "BP_PIN", "BP_GAPSIDE", "ROOKIE",
                        "TRK_VERDICT", "TRK_FIRST_TS", "TRK_SIDE", "TRK_LAST_TOP", "TRK_STATE", "DEF_TAG", "CONS_FLAG", "INJ_TEAM", "INJ_BASE", "INJ_NEW", "PLACED_RULES",
                        "V2_SIDE", "V2_FAIL"]
NUM_COLS: List[str] = ["SEASON", "WEEK", "LINE", "OVER_ODDS", "UNDER_ODDS", "MU", "PROJ_MEAN", "PROJ_MIN", "RAW_AVG", "OPP_MULT", "VEGAS_TOTAL", "MIN_EXTRA",
                       "P_OVER", "P_UNDER", "PM_OVER", "PM_UNDER", "SIX_OVER", "SIX_UNDER", "ACTUAL", "ACTUAL_MIN", "STAT_ERR", "MIN_ERR", "MIN_ERR_PCT", "PIN_LINE", "PIN_P_SIDE", "DK_P_SIDE", "PIN_EV",
                       "CLOSE_LINE", "CLOSE_OVER", "CLOSE_UNDER", "CLOSE_MIN", "PLACED_ODDS", "PLACED_LINE", "BP_RANK", "BP_EV",
                       "SHADOW_MU", "SHADOW_P_OVER", "SHADOW_P_UNDER", "RECENT5", "SEASON_AVG",
                       "TRK_SCANS", "TRK_TOP_SCANS", "TRK_LINE", "TRK_ODDS", "DEF_RANK", "DEF_N", "CONS_P_OVER", "CONS_N", "CONS_EV", "INJ_EFF",
                       "V2_EV", "V2_MED"]
COLS: List[str] = TEXT_COLS + NUM_COLS


def _failed(six_side: Optional[Mapping[str, Any]]) -> str:
    """Labels of the criteria that did not pass, '; '-joined (unverified ones are marked)."""
    if not six_side:
        return ""
    return "; ".join(f"{c['label']}{'' if c.get('verified', True) else ' (unverified)'}"
                     for c in six_side.get("checks", []) if not c.get("passed"))


def _defense(res: Mapping[str, Any], stat_label: str, side: str) -> Dict[str, Any]:
    """DEF_RANK (1 = toughest), DEF_N and DEF_TAG for the snapshot, from the opponent's rank vs this position (NBA opp_detail.pos,
    else the all-player rank; NFL matchup)."""
    od = res.get("opp_detail") or {}
    src = od.get("pos") or od or res.get("matchup") or {}
    r, n = src.get("rank"), src.get("n_teams")
    try:
        import defense_tags
        t = defense_tags.one(r, n)
        tag = defense_tags.tag_one(side or "Over", r, n, stat_label) if t is not None else ""
    except ImportError:
        t, tag = None, ""
    return {"DEF_RANK": t, "DEF_N": n if t is not None else None, "DEF_TAG": tag}


def make_row(res: Mapping[str, Any], ctx: Mapping[str, Any], stat_label: str, line: float, over: float, under: float,
             source: str, now_et: str, game_date: str, season: Optional[int] = None,
             week: Optional[int] = None, links: Tuple[str, str] = ("", ""),
             pin: Optional[Mapping[str, Any]] = None, cons: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """One snapshot row from an evaluation result (a dict without 'error'). NFL passes season + week; NBA a game date."""
    six = res.get("six_point") or {}
    sides = res.get("sides") or {}
    shown = six.get("best", "")
    return {
        "SNAP_ID": uuid.uuid4().hex[:8], "TS_ET": now_et, "GAME_DATE": game_date, "PLAYER": res.get("player_name", ""),
        "STAT": stat_label, "SEASON": season, "WEEK": week, "LINE": float(line), "OVER_ODDS": float(over), "UNDER_ODDS": float(under),
        "OPPONENT": ctx.get("opponent") or "", "SOURCE": source,
        "GAME": ctx.get("game") or "", "VEGAS_TOTAL": (res.get("vegas") or {}).get("total"),
        "MU": res.get("mu"), "PROJ_MEAN": res.get("mean"), "PROJ_MIN": res.get("proj_minutes"), "RAW_AVG": res.get("raw_avg"),
        "OPP_MULT": res.get("opp_mult"), "MIN_EXTRA": (res.get("injury") or {}).get("minutes_extra"),
        "P_OVER": (sides.get("Over") or {}).get("p_model"), "P_UNDER": (sides.get("Under") or {}).get("p_model"),
        "PM_OVER": (sides.get("Over") or {}).get("p_market"), "PM_UNDER": (sides.get("Under") or {}).get("p_market"),
        "SHOWN_SIDE": shown, "EV_SIDE": six.get("ev_side", ""), "TIER_SHOWN": (six.get(shown) or {}).get("tier", ""),
        "SIX_OVER": (six.get("Over") or {}).get("score"), "SIX_UNDER": (six.get("Under") or {}).get("score"),
        "FAILED_OVER": _failed(six.get("Over")), "FAILED_UNDER": _failed(six.get("Under")), "STATUS": "Pending",
        "OVER_LINK": links[0], "UNDER_LINK": links[1],
        "PIN_FLAG": (pin or {}).get("FLAG", ""), "PIN_LINE": (pin or {}).get("PIN_LINE"), "PIN_P_SIDE": (pin or {}).get("PIN_P_SIDE"),
        "DK_P_SIDE": (pin or {}).get("DK_P_SIDE"), "PIN_EV": (pin or {}).get("PIN_EV"),
        "CONS_FLAG": (cons or {}).get("FLAG", "") if (cons or {}).get("CONS_N") else "", "CONS_P_OVER": (cons or {}).get("CONS_P_OVER"),
        "CONS_N": (cons or {}).get("CONS_N"), "CONS_EV": (cons or {}).get("CONS_EV"),
        **_defense(res, stat_label, shown),
        "SHADOW_MU": (res.get("shadow") or {}).get("mu"), "SHADOW_P_OVER": (res.get("shadow") or {}).get("p_over"),
        "SHADOW_P_UNDER": (res.get("shadow") or {}).get("p_under"),
        "ROOKIE": "Y" if res.get("rookie") else "", "RECENT5": res.get("recent5"), "SEASON_AVG": res.get("season_avg"),
        **_v2_fields(res, stat_label, line, over, under, cons),
    }


def _v2_fields(res: Mapping[str, Any], stat: str, line: float, over: float, under: float, cons: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """🧪 v2 gate result for the row (blank if v2_verdict.py isn't uploaded)."""
    try:
        import v2_verdict
        return v2_verdict.snapshot_fields(res, stat, line, over, under, cons)
    except ImportError:
        return {}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every column exists with the right dtype; drop rows with no player."""
    d = df.copy()
    for c in COLS:
        if c not in d.columns:
            d[c] = np.nan if c in NUM_COLS else ""
    d = d[COLS]
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    for c in TEXT_COLS:
        d[c] = d[c].fillna("").astype(str)
    d["STATUS"] = np.where(d["STATUS"] == "Graded", "Graded", "Pending")
    d = d[d["PLAYER"].str.strip() != ""].reset_index(drop=True)
    try:
        import defense_tags
        d = defense_tags.retag(d)            # ✅ / ⚠️ follows the picked side, also for rows saved before this fix
    except ImportError:
        pass
    return d


def _row_key(d: pd.DataFrame) -> pd.Series:
    """Identity of a prop: player|stat|line|game date|season|week; with no date and no week, the day it was evaluated."""
    undated = (d["GAME_DATE"] == "") & d["WEEK"].isna()
    day = np.where(undated, "~" + d["TS_ET"].str[:10], "")
    num = lambda c: d[c].fillna(-1).round(3).astype(str)          # NaN-safe text (astype(str) keeps NaN on newer pandas)
    return (d["PLAYER"] + "|" + d["STAT"] + "|" + num("LINE") + "|" + d["GAME_DATE"] + "|" + num("SEASON") + "|" + num("WEEK")
            + "|" + pd.Series(day, index=d.index))


PLACED_COLS = ["PLACED_KIND", "PLACED_SIDE", "PLACED_ODDS", "PLACED_LINE", "PLACED_TS", "PLACED_RULES"]
BP_COLS = ["BP_SIDE", "BP_RANK", "BP_BOTH", "BP_SHARP", "BP_EV", "BP_PIN", "BP_GAPSIDE"]
TRK_COLS = ["TRK_VERDICT", "TRK_FIRST_TS", "TRK_SIDE", "TRK_LAST_TOP", "TRK_STATE", "TRK_SCANS", "TRK_TOP_SCANS", "TRK_LINE", "TRK_ODDS"]


def _carry_placed(allr: pd.DataFrame, key: pd.Series, out: pd.DataFrame, out_key: pd.Series) -> pd.DataFrame:
    """A re-evaluated prop keeps its 'placed bet' record, its Best Picks tag (rank, side, ✓) and its STRONG tracker from the row it replaces."""
    for flag, cols in (("PLACED_KIND", PLACED_COLS), ("BP_SIDE", BP_COLS), ("TRK_VERDICT", TRK_COLS)):
        have = allr[allr[flag].astype(str) != ""].assign(_K=key).drop_duplicates("_K", keep="last").set_index("_K")
        if have.empty:
            continue
        blank = (out[flag].astype(str) == "") & out_key.isin(have.index)
        for c in cols:
            out.loc[blank, c] = have.loc[out_key[blank], c].to_numpy()
    return out


def upsert(existing: pd.DataFrame, rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Add rows; a newer snapshot of the same prop replaces an older PENDING one. Graded rows stay."""
    new = normalize(pd.DataFrame(rows)) if rows else normalize(pd.DataFrame(columns=COLS))
    base = normalize(existing)
    allr = pd.concat([base, new], ignore_index=True)
    key = _row_key(allr)
    starred = set(key[allr["FAV"] == "Y"])                       # a re-evaluated prop keeps its favorite star
    allr = allr[~(key.isin(set(key[allr["STATUS"] == "Graded"])) & (allr["STATUS"] == "Pending"))]
    key = _row_key(allr)
    out = allr[~key.duplicated(keep="last")].reset_index(drop=True)
    out["FAV"] = np.where(_row_key(out).isin(starred), "Y", out["FAV"])
    out = _carry_placed(allr, key, out, _row_key(out))
    try:
        import defense_tags
        out = defense_tags.retag(out)        # carried tracker / Best Picks sides can change which side the tag judges
    except ImportError:
        pass
    return out


def _num(x: Any) -> pd.Series:
    return pd.to_numeric(x, errors="coerce")


def _lookups(logs_by_player: Mapping[str, pd.DataFrame], stat_cols: Mapping[str, str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(by_date, by_week) lookups of ACTUAL / ACTUAL_MIN per player and stat. Minutes are optional (NaN when the log has none)."""
    dates: List[pd.DataFrame] = []
    weeks: List[pd.DataFrame] = []
    for name, df in logs_by_player.items():
        if df is None or df.empty:
            continue
        mins = _num(df["MINUTES"]) if "MINUTES" in df.columns else pd.Series(np.nan, index=df.index)
        for label, col in stat_cols.items():
            if col not in df.columns:
                continue
            base = pd.DataFrame({"PLAYER": name, "STAT": label, "ACTUAL": _num(df[col]), "ACTUAL_MIN": mins})
            if "DATE" in df.columns:
                dates.append(base.assign(DATE=df["DATE"].astype(str)))
            if {"SEASON", "WEEK"} <= set(df.columns):
                weeks.append(base.assign(SEASON=_num(df["SEASON"]), WEEK=_num(df["WEEK"])).dropna(subset=["SEASON", "WEEK"]))
    empty_d = pd.DataFrame(columns=["PLAYER", "STAT", "DATE", "ACTUAL", "ACTUAL_MIN"])
    empty_w = pd.DataFrame(columns=["PLAYER", "STAT", "SEASON", "WEEK", "ACTUAL", "ACTUAL_MIN"])
    by_date = pd.concat(dates, ignore_index=True).drop_duplicates(["PLAYER", "STAT", "DATE"]) if dates else empty_d
    by_week = pd.concat(weeks, ignore_index=True).drop_duplicates(["PLAYER", "STAT", "SEASON", "WEEK"]) if weeks else empty_w
    return by_date, by_week


def grade(df: pd.DataFrame, fetch_logs: Callable[[str], Tuple[pd.DataFrame, Optional[str]]], stat_cols: Mapping[str, str],
          today: str) -> Tuple[pd.DataFrame, int, List[str]]:
    """Grade pending snapshots. `fetch_logs(name)` -> (game log; error). Dated rows grade once their date has arrived and the
    log shows that game (same ET date or the next UTC date); rows with a WEEK match the log's (SEASON, WEEK)."""
    d = normalize(df)
    dated = (d["GAME_DATE"] != "") & (d["GAME_DATE"] <= today)
    due = d[(d["STATUS"] == "Pending") & (dated | d["WEEK"].notna())]
    if due.empty:
        return d, 0, []
    notes: List[str] = []
    logs: Dict[str, pd.DataFrame] = {}
    for name in due["PLAYER"].unique():
        try:
            lg, err = fetch_logs(name)
        except Exception as e:  # network / parse failure must not stop grading the others
            lg, err = pd.DataFrame(), str(e)
        if err:
            notes.append(f"{name}: {err}")
        logs[name] = lg
    by_date, by_week = _lookups(logs, stat_cols)
    nxt = (pd.to_datetime(due["GAME_DATE"], errors="coerce") + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    k = due[["PLAYER", "STAT", "GAME_DATE", "SEASON", "WEEK"]].assign(NEXT=nxt).reset_index(drop=True)
    a = k.merge(by_date.rename(columns={"DATE": "GAME_DATE"}), on=["PLAYER", "STAT", "GAME_DATE"], how="left")
    b = k.merge(by_date.rename(columns={"DATE": "NEXT"}), on=["PLAYER", "STAT", "NEXT"], how="left")
    w = k.merge(by_week, on=["PLAYER", "STAT", "SEASON", "WEEK"], how="left")
    use_week = k["WEEK"].notna().to_numpy()
    na, nb, nw = _num(a["ACTUAL"]), _num(b["ACTUAL"]), _num(w["ACTUAL"])
    by_d = na.where(na.notna(), nb)
    act = np.where(use_week, nw, by_d).astype(float)
    mn_d = _num(a["ACTUAL_MIN"]).where(na.notna(), _num(b["ACTUAL_MIN"]))
    amin = np.where(use_week, _num(w["ACTUAL_MIN"]), mn_d).astype(float)
    found = ~np.isnan(act)
    idx = due.index[found]
    if len(idx):
        d.loc[idx, "ACTUAL"] = act[found]
        d.loc[idx, "ACTUAL_MIN"] = amin[found]
        d.loc[idx, "STATUS"] = "Graded"
        d = _derive(d)
    # Didn't play (DraftKings voids these): no game on that date, but his log already shows a later game -> Void, so the row
    # stops being re-checked forever and never counts as a win or a loss.
    if not by_date.empty:
        last = by_date.groupby("PLAYER")["DATE"].max()
        dated_k = k["WEEK"].isna() & (k["GAME_DATE"] != "")
        later = k["PLAYER"].map(last).fillna("") > k["NEXT"].fillna("~")
        void = due.index[(~found) & dated_k.to_numpy() & later.to_numpy()]
        d.loc[void, "STATUS"] = "Void"
    return d, int(len(idx)), notes


def _result(actual: pd.Series, line: pd.Series, side: pd.Series) -> pd.Series:
    """Hit / Miss / Push for a chosen side."""
    over_hit = actual > line
    hit = np.where(side == "Over", over_hit, np.where(side == "Under", actual < line, False))
    out = np.where(actual == line, "Push", np.where(side.isin(["Over", "Under"]), np.where(hit, "Hit", "Miss"), ""))
    return pd.Series(out, index=actual.index)


def _derive(d: pd.DataFrame) -> pd.DataFrame:
    """Error columns, side results and the heuristic WHY for graded rows."""
    d = d.copy()
    g = d["STATUS"] == "Graded"
    d.loc[g, "STAT_ERR"] = d.loc[g, "ACTUAL"] - d.loc[g, "MU"]
    d.loc[g, "MIN_ERR"] = d.loc[g, "ACTUAL_MIN"] - d.loc[g, "PROJ_MIN"]
    d.loc[g, "MIN_ERR_PCT"] = d.loc[g, "MIN_ERR"] / d.loc[g, "PROJ_MIN"].where(d.loc[g, "PROJ_MIN"] > 0)
    d.loc[g, "SHOWN_RESULT"] = _result(d.loc[g, "ACTUAL"], d.loc[g, "LINE"], d.loc[g, "SHOWN_SIDE"])
    d.loc[g, "EV_RESULT"] = _result(d.loc[g, "ACTUAL"], d.loc[g, "LINE"], d.loc[g, "EV_SIDE"])
    miss = g & (d["SHOWN_RESULT"] == "Miss")
    has_min = d["PROJ_MIN"].notna() & d["ACTUAL_MIN"].notna()
    big_min = has_min & (d["MIN_ERR_PCT"].abs() >= MIN_MISS_PCT)
    d.loc[g, "WHY"] = ""
    d.loc[g & (d["SHOWN_RESULT"] == "Hit"), "WHY"] = "Hit"
    d.loc[g & (d["SHOWN_RESULT"] == "Push"), "WHY"] = "Push"
    d.loc[miss & big_min & (d["MIN_ERR"] < 0), "WHY"] = "Minutes miss: played fewer than projected"
    d.loc[miss & big_min & (d["MIN_ERR"] > 0), "WHY"] = "Minutes miss: played more than projected"
    d.loc[miss & has_min & ~big_min, "WHY"] = "Minutes as projected: shooting / usage variance"
    no_min = "Missed: actual " + d["ACTUAL"].round(1).astype(str) + " vs projected " + d["MU"].round(1).astype(str)
    d.loc[miss & ~has_min, "WHY"] = no_min[miss & ~has_min]
    return d


def by_tier(d: pd.DataFrame) -> pd.DataFrame:
    """Graded results per displayed tier: picks, hit rate (pushes excluded), average minutes error, share of misses that were minutes misses."""
    g = d[(d["STATUS"] == "Graded") & d["SHOWN_RESULT"].isin(["Hit", "Miss"])]
    if g.empty:
        return pd.DataFrame(columns=["TIER", "PICKS", "HIT_%", "AVG_MIN_ERR", "MINUTES_MISSES_%_OF_MISSES"])
    rows = []
    for tier, s in g.groupby(g["TIER_SHOWN"].replace("", "n/a")):
        miss = s[s["SHOWN_RESULT"] == "Miss"]
        rows.append({"TIER": tier, "PICKS": len(s), "HIT_%": 100.0 * (s["SHOWN_RESULT"] == "Hit").mean(),
                     "AVG_MIN_ERR": s["MIN_ERR"].mean(),
                     "MINUTES_MISSES_%_OF_MISSES": 100.0 * miss["WHY"].str.startswith("Minutes miss").mean() if len(miss) else np.nan})
    return pd.DataFrame(rows).sort_values("TIER").reset_index(drop=True)


def by_pin(d: pd.DataFrame) -> pd.DataFrame:
    """Graded hit rate of the shown side split by what Pinnacle said (Agrees / Disagrees / Flat / no usable line). Pushes excluded."""
    g = d[(d["STATUS"] == "Graded") & d["SHOWN_RESULT"].isin(["Hit", "Miss"])]
    if g.empty:
        return pd.DataFrame(columns=["PINNACLE", "PICKS", "HIT_%"])
    rows = [{"PINNACLE": k, "PICKS": len(s), "HIT_%": 100.0 * (s["SHOWN_RESULT"] == "Hit").mean()}
            for k, s in g.groupby(g["PIN_FLAG"].replace("", "Not checked"))]
    return pd.DataFrame(rows).sort_values("PINNACLE").reset_index(drop=True)


def load(path: Optional[str] = None) -> pd.DataFrame:
    """Read the snapshot file (empty frame if missing or unreadable)."""
    path = path or SNAP_PATH
    try:
        if os.path.exists(path):
            return normalize(pd.read_csv(path, dtype=str))
    except Exception:
        pass
    return normalize(pd.DataFrame(columns=COLS))


def save(df: pd.DataFrame, path: Optional[str] = None) -> None:
    """Write atomically; failures are swallowed (the in-session copy and the download button remain)."""
    path = path or SNAP_PATH
    try:
        tmp = f"{path}.tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        pass
