"""
Favorite props: star a saved prop (a pending snapshot) and the parlay builder offers only those.

A favorite is the FAV == "Y" flag on a snapshot row, so it is saved and restored with the snapshots. Re-evaluating a favorited prop keeps the
star (see snapshots.upsert). Only PENDING rows can be starred or used as legs; once a prop is graded it drops out of the parlay list.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set

import numpy as np
import pandas as pd


def _with_fav(snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    d = pd.DataFrame() if snaps is None else snaps.copy()
    if "FAV" not in d.columns:
        d["FAV"] = ""
    d["FAV"] = d["FAV"].fillna("").astype(str)
    return d


def _where(row: Any) -> str:
    g = str(row.get("GAME", "") or "").strip()
    return g or str(row.get("GAME_DATE", "") or "").strip()


def option_table(snaps: Optional[pd.DataFrame], stat: Optional[str] = None) -> pd.DataFrame:
    """Pending props that can be starred: LABEL (unique), SNAP_ID, FAV. `stat` limits it to one stat label."""
    cols = ["LABEL", "SNAP_ID", "FAV"]
    d = _with_fav(snaps)
    need = {"STATUS", "PLAYER", "STAT", "LINE", "SNAP_ID"}
    if d.empty or not need <= set(d.columns):
        return pd.DataFrame(columns=cols)
    d = d[d["STATUS"] == "Pending"]
    if stat:
        d = d[d["STAT"].astype(str).str.upper() == str(stat).upper()]
    if d.empty:
        return pd.DataFrame(columns=cols)
    label = d["PLAYER"].astype(str) + " · " + d["STAT"].astype(str) + " " + pd.to_numeric(d["LINE"], errors="coerce").map(lambda x: f"{x:g}") \
        + d.apply(lambda r: (" · " + _where(r)) if _where(r) else "", axis=1)
    out = pd.DataFrame({"LABEL": label.values, "SNAP_ID": d["SNAP_ID"].values, "FAV": d["FAV"].values})
    dup = out["LABEL"].duplicated(keep=False)
    out.loc[dup, "LABEL"] = out.loc[dup, "LABEL"] + " [" + out.loc[dup, "SNAP_ID"].astype(str).str[:4] + "]"
    return out.sort_values("LABEL").reset_index(drop=True)[cols]


def set_flags(snaps: pd.DataFrame, favorite_ids: Iterable[str], scope_ids: Iterable[str]) -> pd.DataFrame:
    """Copy of `snaps` where rows in `scope_ids` are starred iff they are in `favorite_ids`; other rows are untouched."""
    d = _with_fav(snaps)
    scope, fav = set(scope_ids), set(favorite_ids)
    inside = d["SNAP_ID"].isin(scope)
    d.loc[inside, "FAV"] = np.where(d.loc[inside, "SNAP_ID"].isin(fav), "Y", "")
    return d


def find_id(snaps: Optional[pd.DataFrame], player: str, stat: str, line: float) -> Optional[str]:
    """SNAP_ID of the latest pending snapshot of this prop (None if it hasn't been saved)."""
    d = _with_fav(snaps)
    if d.empty or "SNAP_ID" not in d.columns:
        return None
    m = d[(d["STATUS"] == "Pending") & (d["PLAYER"].astype(str).str.lower() == str(player).lower())
          & (d["STAT"].astype(str).str.upper() == str(stat).upper()) & ((pd.to_numeric(d["LINE"], errors="coerce") - float(line)).abs() < 1e-6)]
    return None if m.empty else str(m.iloc[-1]["SNAP_ID"])


def is_favorite(snaps: Optional[pd.DataFrame], snap_id: Optional[str]) -> bool:
    d = _with_fav(snaps)
    return bool(snap_id) and bool(len(d)) and bool((d.loc[d["SNAP_ID"] == snap_id, "FAV"] == "Y").any())


def toggle(snaps: pd.DataFrame, snap_id: str) -> pd.DataFrame:
    """Flip the star on one snapshot."""
    d = _with_fav(snaps)
    on = d["SNAP_ID"] == snap_id
    d.loc[on, "FAV"] = np.where(d.loc[on, "FAV"] == "Y", "", "Y")
    return d


def favorite_ids(snaps: Optional[pd.DataFrame]) -> Set[str]:
    d = _with_fav(snaps)
    return set() if d.empty or "SNAP_ID" not in d.columns else set(d.loc[(d["FAV"] == "Y") & (d["STATUS"] == "Pending"), "SNAP_ID"])


def legs(snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Parlay legs (Over and Under) of favorited pending props only. Adds EDGE_PP (model minus market, points) and APP_PICK (the side the app shows)."""
    import parlay as pl
    cols = ["LABEL", "GAME", "P_MODEL", "P_MARKET", "ODDS", "LINK", "EDGE_PP", "APP_PICK", "SNAP_ID"]
    d = _with_fav(snaps)
    if d.empty or "STATUS" not in d.columns:
        return pd.DataFrame(columns=cols)
    f = d[(d["FAV"] == "Y") & (d["STATUS"] == "Pending")]
    out = pl.legs_from_snapshots(f)
    if out.empty:
        return pd.DataFrame(columns=cols)
    out = out.copy()
    out["EDGE_PP"] = (out["P_MODEL"] - out["P_MARKET"]) * 100.0
    shown = {f"{r['PLAYER']} {r['SHOWN_SIDE']} {float(r['LINE']):g} {r['STAT']}" for _, r in f.iterrows() if str(r.get("SHOWN_SIDE", "")) in ("Over", "Under")} \
        if "SHOWN_SIDE" in f.columns else set()
    out["APP_PICK"] = out["LABEL"].isin(shown)
    by_label = {f"{r['PLAYER']} {side} {float(r['LINE']):g} {r['STAT']}": r["SNAP_ID"] for _, r in f.iterrows() for side in ("Over", "Under")}
    out["SNAP_ID"] = out["LABEL"].map(by_label).fillna("")
    return out.sort_values(["APP_PICK", "LABEL"], ascending=[False, True]).reset_index(drop=True)[cols]


def star_many(snaps: Optional[pd.DataFrame], rows: pd.DataFrame) -> Any:
    """(snapshots with the props in `rows` starred, how many were found). `rows` needs PLAYER, STAT, LINE; props never saved are skipped."""
    d = _with_fav(snaps)
    ids = {find_id(d, r["PLAYER"], r["STAT"], r["LINE"]) for _, r in rows.iterrows()} - {None}
    if ids:
        d.loc[d["SNAP_ID"].isin(ids), "FAV"] = "Y"
    return d, len(ids)


def mark_placed(snaps: Optional[pd.DataFrame], snap_id: str, side: str, odds: Any, kind: str = "Solo", ts: str = "",
                rules: str = "") -> pd.DataFrame:
    """Record that a bet was placed on `side` of this snapshot at `odds` ('Solo' or 'Parlay leg'); `rules` = bet_rules.summary()."""
    d = _with_fav(snaps)
    for c in ("PLACED_KIND", "PLACED_SIDE", "PLACED_TS", "PLACED_RULES"):
        if c not in d.columns:
            d[c] = ""
    for c in ("PLACED_ODDS", "PLACED_LINE"):
        if c not in d.columns:
            d[c] = np.nan
    on = d["SNAP_ID"] == snap_id
    price = pd.to_numeric(pd.Series([odds]), errors="coerce").iloc[0]
    d.loc[on, ["PLACED_KIND", "PLACED_SIDE", "PLACED_TS", "PLACED_RULES"]] = [kind, side, ts, rules]
    d.loc[on, "PLACED_ODDS"] = price
    # the line you bet: later scans overwrite LINE, so keep a copy (blank when the bet is removed)
    line = pd.to_numeric(d.loc[on, "LINE"], errors="coerce") if "LINE" in d.columns else np.nan
    d.loc[on, "PLACED_LINE"] = line if kind else np.nan
    return d


def unmark_placed(snaps: Optional[pd.DataFrame], snap_id: str) -> pd.DataFrame:
    """Remove the placed-bet record from one snapshot."""
    d = mark_placed(snaps, snap_id, "", np.nan, "", "")
    return d


def placed(snaps: Optional[pd.DataFrame], snap_id: Optional[str]) -> Dict[str, Any]:
    """{'kind','side','odds'} of a placed bet on this snapshot ({} when none)."""
    d = _with_fav(snaps)
    if not snap_id or d.empty or "PLACED_KIND" not in d.columns:
        return {}
    r = d[(d["SNAP_ID"] == snap_id) & (d["PLACED_KIND"].fillna("").astype(str) != "")]
    if r.empty:
        return {}
    r = r.iloc[-1]
    return {"kind": str(r["PLACED_KIND"]), "side": str(r["PLACED_SIDE"]), "odds": pd.to_numeric(r.get("PLACED_ODDS"), errors="coerce")}


def snap_id_for_leg(snaps: Optional[pd.DataFrame], label: str) -> Optional[str]:
    """SNAP_ID of the pending prop behind a parlay leg label like 'Ann Guard Over 22.5 Points' (None for typed-in legs)."""
    d = _with_fav(snaps)
    if d.empty or not {"PLAYER", "STAT", "LINE", "SNAP_ID", "STATUS"} <= set(d.columns):
        return None
    p = d[d["STATUS"] == "Pending"]
    for side in ("Over", "Under"):
        lab = p["PLAYER"].astype(str) + f" {side} " + pd.to_numeric(p["LINE"], errors="coerce").map(lambda x: f"{x:g}") + " " + p["STAT"].astype(str)
        hit = p[lab == label]
        if not hit.empty:
            return str(hit.iloc[-1]["SNAP_ID"])
    return None


def tag_best_picks(snaps: Optional[pd.DataFrame], rows: pd.DataFrame) -> pd.DataFrame:
    """Save the latest Best Picks list on the props' snapshots: BP_RANK (1 = top; the row's RANK when given), BP_SIDE (the side ranked),
    BP_BOTH ('Y' for ✓), BP_SHARP ('Y' for 5/6 or 6/6 with a top-third matchup), BP_EV (the EV % shown), BP_PIN ('Y' when Pinnacle
    agrees with the side) and BP_GAPSIDE (the side Pinnacle's different line favors at DraftKings, '' when the lines match).
    Tags are replaced only on the game day(s) this list covers (the dates of the props it matched), so scanning tomorrow's slate never
    wipes tonight's list; on those days, pending props left off the new list lose their old tags. Graded props keep theirs."""
    d = _with_fav(snaps)
    if d.empty or "SNAP_ID" not in d.columns:
        return d
    for c in ("BP_SIDE", "BP_BOTH", "BP_SHARP", "BP_PIN", "BP_GAPSIDE"):
        if c not in d.columns:
            d[c] = ""
    for c in ("BP_RANK", "BP_EV"):
        if c not in d.columns:
            d[c] = np.nan
    ids = [find_id(d, r["PLAYER"], r["STAT"], r["LINE"]) for _, r in rows.iterrows()]
    found = d["SNAP_ID"].isin({s for s in ids if s})
    date_col = next((c for c in ("GAME_DATE", "GAMEDAY") if c in d.columns
                     and (d.loc[found, c].fillna("").astype(str).str.strip().replace("nan", "") != "").all() and found.any()), None)
    days = set(d.loc[found, date_col].astype(str)) if date_col else set()
    clear = (d["STATUS"] == "Pending") & (d[date_col].astype(str).isin(days) if date_col else found)
    d.loc[clear, ["BP_SIDE", "BP_BOTH", "BP_SHARP", "BP_PIN", "BP_GAPSIDE"]] = ""
    d.loc[clear, ["BP_RANK", "BP_EV"]] = np.nan
    for i, ((_, r), sid) in enumerate(zip(rows.iterrows(), ids), start=1):
        if sid:
            on = d["SNAP_ID"] == sid
            d.loc[on, ["BP_SIDE", "BP_BOTH", "BP_SHARP", "BP_PIN", "BP_GAPSIDE"]] = [
                str(r["SIDE"]), "Y" if bool(r.get("BOTH")) else "", "Y" if bool(r.get("SHARP")) else "", "Y" if bool(r.get("PIN_AGREE")) else "",
                str(r.get("GAP_FAVORS") or "")]
            rk = pd.to_numeric(pd.Series([r.get("RANK")]), errors="coerce").iloc[0]
            d.loc[on, "BP_RANK"] = float(rk) if pd.notna(rk) else float(i)
            d.loc[on, "BP_EV"] = pd.to_numeric(pd.Series([r.get("EV_%")]), errors="coerce").iloc[0]
    return d
