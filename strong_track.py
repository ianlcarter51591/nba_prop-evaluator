"""
STRONG tracker: did a prop stay at the top verdict all day, or drop out between scans?

Logic
-----
Each Best Picks scan gives every scanned prop a verdict. Per prop-day (player, stat, game day; the line may move during the day) we
keep a running record on its pending snapshot rows:
    TRK_VERDICT    verdict at the latest scan
    TRK_FIRST_TS   when it first showed the top verdict (ET), with TRK_SIDE / TRK_LINE / TRK_ODDS = the bet you could have made then
    TRK_SCANS      scans since it first showed the top verdict (that one included)
    TRK_TOP_SCANS  how many of those scans showed the top verdict
    TRK_LAST_TOP   the last scan time it showed the top verdict
    TRK_STATE      Stayed      top verdict on every scan since it first appeared (2+ scans)
                   One scan    top verdict, seen on one scan so far
                   Dropped out top verdict earlier, not on the latest scan
                   Came back   top verdict now, but it dropped out in between
Top verdict = ⭐ STRONG BET in NBA; in NFL (no STRONG tier yet) 🟡 LEAN / ✅ BET / ⭐ STRONG BET.
Daily results grades each tracked prop-day ONCE, at the side, line and price it had when it FIRST showed the top verdict, so
"Stayed" vs "Dropped out" answers: is it better to bet a STRONG pick as soon as it appears, or to wait and see if it holds?
One module serves both apps (identical copy in each repo).
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional

import numpy as np
import pandas as pd

TRK_TEXT: List[str] = ["TRK_VERDICT", "TRK_FIRST_TS", "TRK_SIDE", "TRK_LAST_TOP", "TRK_STATE"]
TRK_NUM: List[str] = ["TRK_SCANS", "TRK_TOP_SCANS", "TRK_LINE", "TRK_ODDS"]
TRK_COLS: List[str] = TRK_TEXT + TRK_NUM
STAYED, ONE, DROPPED, BACK = "Stayed", "One scan", "Dropped out", "Came back"


def top_levels(sport: Optional[str] = None) -> FrozenSet[str]:
    """Verdict labels that count as 'top' for this sport."""
    import verdict
    sp = sport or verdict.SPORT
    return frozenset([verdict.STRONG]) if sp == "NBA" else frozenset([verdict.STRONG, verdict.BET, verdict.LEAN])


def top_name(sport: Optional[str] = None) -> str:
    """Plain name of the top verdict, for captions."""
    import verdict
    return "STRONG" if (sport or verdict.SPORT) == "NBA" else "LEAN/BET"


def ensure_cols(snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Copy of `snaps` with every tracker column present (text '' / numbers NaN)."""
    d = pd.DataFrame() if snaps is None else snaps.copy()
    for c in TRK_TEXT:
        d[c] = d[c].fillna("").astype(str).replace("nan", "") if c in d.columns else ""
    for c in TRK_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    return d


def day_key(d: pd.DataFrame) -> pd.Series:
    """Prop-day identity: player | stat | game day (NBA GAME_DATE; NFL SEASON + GAME_KEY; else the day it was saved)."""
    if d.empty:
        return pd.Series(dtype=str)
    txt = lambda c: d[c].fillna("").astype(str).replace("nan", "") if c in d.columns else pd.Series("", index=d.index)
    day = txt("GAME_DATE")
    nfl = txt("SEASON").str.replace(r"\.0$", "", regex=True) + "-" + txt("GAME_KEY")
    day = day.where(day != "", nfl.where(txt("GAME_KEY") != "", "~" + txt("TS_ET").str[:10]))
    return txt("PLAYER").str.lower() + "|" + txt("STAT").str.upper() + "|" + day


def _match_ids(d: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """SNAP_ID of the latest pending snapshot of each row's prop (player, stat, line); NaN when it isn't saved. Vectorised merge."""
    p = d[d["STATUS"] == "Pending"].assign(
        _P=lambda x: x["PLAYER"].astype(str).str.lower(), _S=lambda x: x["STAT"].astype(str).str.upper(),
        _L=lambda x: pd.to_numeric(x["LINE"], errors="coerce").round(3))
    p = p.sort_values("TS_ET").drop_duplicates(["_P", "_S", "_L"], keep="last")[["_P", "_S", "_L", "SNAP_ID"]]
    r = pd.DataFrame({"_P": rows["PLAYER"].astype(str).str.lower().to_numpy(), "_S": rows["STAT"].astype(str).str.upper().to_numpy(),
                      "_L": pd.to_numeric(rows["LINE"], errors="coerce").round(3).to_numpy()})
    return r.merge(p, on=["_P", "_S", "_L"], how="left")["SNAP_ID"].set_axis(rows.index)


def state(top: pd.Series, had: pd.Series, scans: pd.Series, top_scans: pd.Series) -> pd.Series:
    """TRK_STATE from this scan's top flag, whether it was top before, and the running counts."""
    out = np.select([top & (top_scans >= scans) & (scans >= 2), top & (top_scans >= scans), top, had],
                    [STAYED, ONE, BACK, DROPPED], "")
    return pd.Series(out, index=top.index, dtype=object)


def update(snaps: Optional[pd.DataFrame], rows: pd.DataFrame, now_et: str, sport: Optional[str] = None) -> pd.DataFrame:
    """Record one Best Picks scan. `rows` = every scanned prop with PLAYER, STAT, LINE, SIDE, ODDS, VERDICT (the full ranked list,
    not just what is shown). Returns the snapshots with the tracker columns updated on the matching prop-days' pending rows."""
    d = ensure_cols(snaps)
    need = {"PLAYER", "STAT", "LINE", "SIDE", "ODDS", "VERDICT"}
    if d.empty or rows is None or rows.empty or not need <= set(rows.columns) or "SNAP_ID" not in d.columns:
        return d
    key = day_key(d)
    r = rows.assign(SNAP_ID=_match_ids(d, rows)).dropna(subset=["SNAP_ID"])
    r = r.assign(K=r["SNAP_ID"].map(pd.Series(key.to_numpy(), index=d["SNAP_ID"].to_numpy()).groupby(level=0).last()))
    r = r.dropna(subset=["K"]).drop_duplicates("K", keep="first").set_index("K")
    if r.empty:
        return d
    known = d.assign(_K=key)[d["TRK_VERDICT"] != ""]                     # rows already carrying the prop-day's record
    prev = known.sort_values("TS_ET").drop_duplicates("_K", keep="last").set_index("_K")[TRK_COLS].reindex(r.index)
    top = r["VERDICT"].astype(str).isin(top_levels(sport))
    had = prev["TRK_FIRST_TS"].fillna("") != ""
    scans = pd.Series(np.where(had | top, prev["TRK_SCANS"].fillna(0) + 1, 0), index=r.index)
    top_scans = prev["TRK_TOP_SCANS"].fillna(0) + top.astype(int)
    new = pd.DataFrame({
        "TRK_VERDICT": r["VERDICT"].astype(str),
        "TRK_FIRST_TS": np.where(had, prev["TRK_FIRST_TS"].fillna(""), np.where(top, now_et, "")),
        "TRK_SIDE": np.where(had, prev["TRK_SIDE"].fillna(""), np.where(top, r["SIDE"].astype(str), "")),
        "TRK_LAST_TOP": np.where(top, now_et, prev["TRK_LAST_TOP"].fillna("")),
        "TRK_STATE": state(top, had, scans, top_scans),
        "TRK_SCANS": scans.astype(float),
        "TRK_TOP_SCANS": top_scans.astype(float),
        "TRK_LINE": np.where(had, prev["TRK_LINE"], np.where(top, pd.to_numeric(r["LINE"], errors="coerce"), np.nan)),
        "TRK_ODDS": np.where(had, prev["TRK_ODDS"], np.where(top, pd.to_numeric(r["ODDS"], errors="coerce"), np.nan)),
    }, index=r.index)
    on = (d["STATUS"] == "Pending").to_numpy() & key.isin(new.index).to_numpy()
    vals = new.reindex(key[on].to_numpy())
    for c in TRK_COLS:
        d.loc[on, c] = vals[c].to_numpy()
    return d


def _clock(ts: Any) -> str:
    """'2026-12-04 07:05' -> '7:05 AM'."""
    t = pd.to_datetime(str(ts), errors="coerce")
    return "" if pd.isna(t) else t.strftime("%I:%M %p").lstrip("0")


def labels(snaps: Optional[pd.DataFrame], rows: pd.DataFrame, sport: Optional[str] = None) -> pd.Series:
    """TRACK text for Best Picks rows that are at the top verdict now: '⭐ since 7:05 AM · 3/3 scans' (or '↩️ back' if it dropped out
    in between). '' for every other row."""
    d = ensure_cols(snaps)
    if d.empty or rows is None or rows.empty or "SNAP_ID" not in d.columns:
        return pd.Series("", index=getattr(rows, "index", None), dtype=object)
    ids = _match_ids(d, rows)
    t = d.drop_duplicates("SNAP_ID", keep="last").set_index("SNAP_ID")[TRK_COLS].reindex(ids.to_numpy())
    top = rows["VERDICT"].astype(str).isin(top_levels(sport)).to_numpy() & (t["TRK_FIRST_TS"].fillna("").to_numpy() != "")
    icon = np.where(t["TRK_STATE"].to_numpy() == BACK, "↩️", "⭐")
    txt = [f"{i} since {_clock(f)} · {int(a)}/{int(b)} scans" if ok else ""
           for ok, i, f, a, b in zip(top, icon, t["TRK_FIRST_TS"], t["TRK_TOP_SCANS"].fillna(0), t["TRK_SCANS"].fillna(0))]
    return pd.Series(txt, index=rows.index, dtype=object)


def as_tracked(d: pd.DataFrame, which: str) -> pd.DataFrame:
    """Tracked prop-days for Daily results, one row each (its latest snapshot), re-graded at the side / line / price it had when it
    FIRST showed the top verdict. `which` = 'all' or a TRK_STATE value. Returns the frame with SHOWN_SIDE, LINE, SHOWN_RESULT and
    the odds replaced accordingly."""
    if "TRK_FIRST_TS" not in d.columns or d.empty:
        return d.iloc[0:0]
    t = ensure_cols(d)
    t = t[t["TRK_FIRST_TS"] != ""]
    t = t.assign(_K=day_key(t)).sort_values("TS_ET").drop_duplicates("_K", keep="last").drop(columns="_K")
    if which != "all":
        t = t[t["TRK_STATE"] == which]
    if t.empty:
        return t
    t = t.copy()
    t["LINE"] = t["TRK_LINE"]
    over = t["TRK_SIDE"].astype(str).str.lower().isin(["over", "yes"])
    act, line = pd.to_numeric(t["ACTUAL"], errors="coerce"), pd.to_numeric(t["LINE"], errors="coerce")
    graded = (t["STATUS"] == "Graded") & act.notna() & line.notna()
    won = np.where(over, act > line, act < line)
    t["SHOWN_RESULT"] = np.where(graded, np.where(act == line, "Push", np.where(won, "Hit", "Miss")), "")
    t["SHOWN_SIDE"] = np.where(over, "Over", "Under")
    t["OVER_ODDS"], t["UNDER_ODDS"] = t["TRK_ODDS"], t["TRK_ODDS"]
    return t


def summary(snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Graded tracked prop-days by state: picks, win %, units and ROI at the first-shown price (1 unit each)."""
    cols = ["GROUP", "PICKS", "WIN_%", "UNITS", "ROI_%"]
    d = as_tracked(ensure_cols(snaps), "all") if snaps is not None else pd.DataFrame()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d[d["SHOWN_RESULT"].isin(["Hit", "Miss", "Push"])]
    if d.empty:
        return pd.DataFrame(columns=cols)
    o = pd.to_numeric(d["TRK_ODDS"], errors="coerce")
    dec = np.where(o > 0, 1 + o / 100.0, 1 + 100.0 / o.abs())
    u = np.where(d["SHOWN_RESULT"] == "Hit", dec - 1, np.where(d["SHOWN_RESULT"] == "Miss", -1.0, 0.0))
    d = d.assign(_U=u, _W=(d["SHOWN_RESULT"] == "Hit").astype(float), _D=(d["SHOWN_RESULT"] != "Push").astype(float))
    g = pd.concat([d.assign(GROUP=d["TRK_STATE"].replace({ONE: "One scan only", BACK: "Came back"})), d.assign(GROUP="All tracked")])
    s = g.groupby("GROUP").agg(PICKS=("_U", "size"), W=("_W", "sum"), D=("_D", "sum"), UNITS=("_U", "sum"))
    s["WIN_%"] = (100.0 * s["W"] / s["D"].where(s["D"] > 0)).round(1)
    s["ROI_%"] = (100.0 * s["UNITS"] / s["PICKS"]).round(1)
    s["UNITS"] = s["UNITS"].round(2)
    order = {STAYED: 0, DROPPED: 1, "One scan only": 2, "Came back": 3, "All tracked": 4}
    return s.reset_index().sort_values("GROUP", key=lambda x: x.map(order).fillna(9))[cols].reset_index(drop=True)
