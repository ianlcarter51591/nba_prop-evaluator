"""
Defense ranks shown with 1 = TOUGHEST, plus matchup tags ("🛡️ Top 5 D vs 3PM", "🎯 Bottom 5 D vs REB").

Logic
-----
The models rank defenses internally with 1 = softest (allows the most of a stat to that position, relative to each player's
own average). Everything shown to you flips that:  tough_rank = n_teams + 1 - internal_rank, so #1 = the toughest defense and
#30 = the softest. Tiers on the tough rank t of n:
    t <= 5        Top 5 D      (🛡️)      t > n - 5    Bottom 5 D   (🎯)
    t <= 10       Top 10 D     (🛡️)      t > n - 10   Bottom 10 D  (🎯)
Matchup fit for the side shown (your rule of thumb, still being tested):
    ✅  Over vs a Bottom 10 D, or Under vs a Top 5 D
    ⚠️  Over vs a Top 10 D, or Under vs a Bottom 10 D
Internal ranks (six-point check, matchup score) are unchanged; only what you see is flipped.
One module serves both apps (identical copy in each repo).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

STAT_SHORT: Dict[str, str] = {
    "Points": "PTS", "Rebounds": "REB", "Assists": "AST", "3-Pointers Made": "3PM", "Threes": "3PM", "3PM": "3PM", "Steals": "STL",
    "Blocks": "BLK", "Turnovers": "TOV", "Pts+Reb+Ast": "PRA", "PRA": "PRA", "Pts+Ast": "P+A", "Pts+Reb": "P+R", "Reb+Ast": "R+A",
    "Points + Rebounds + Assists": "PRA", "Points + Assists": "P+A", "Points + Rebounds": "P+R", "Rebounds + Assists": "R+A",
    "Passing Yards": "PASS YDS", "Pass Yards": "PASS YDS", "Pass Attempts": "PASS ATT", "Pass Completions": "COMP", "Pass TDs": "PASS TD",
    "Rushing Yards": "RUSH YDS", "Rush Yards": "RUSH YDS", "Rushing Attempts": "RUSH ATT", "Rush Attempts": "RUSH ATT",
    "Receiving Yards": "REC YDS", "Receptions": "REC", "Interceptions": "INT", "Rush+Rec Yards": "RUSH+REC",
}
OVER_FIT_BOTTOM, UNDER_FIT_TOP, AGAINST = 10, 5, 10


def short(stat: Any) -> str:
    """Short stat label for tags (falls back to the stat name)."""
    s = str(stat or "").strip()
    return STAT_SHORT.get(s, s.upper() if len(s) <= 6 else s)


def tough_rank(rank: Any, n_teams: Any) -> pd.Series:
    """Internal rank (1 = softest) -> shown rank (1 = toughest). Vectorised; NaN where either is missing."""
    r = pd.to_numeric(pd.Series(rank) if not isinstance(rank, pd.Series) else rank, errors="coerce")
    n = pd.to_numeric(pd.Series(n_teams, index=r.index) if not isinstance(n_teams, pd.Series) else n_teams, errors="coerce")
    return (n + 1 - r).where(r.notna() & n.notna() & (n > 1))


def one(rank: Any, n_teams: Any) -> Optional[int]:
    """Scalar version of tough_rank (None if missing)."""
    try:
        r, n = int(rank), int(n_teams)
    except (TypeError, ValueError):
        return None
    return n + 1 - r if n > 1 else None


def tier(t: pd.Series, n: pd.Series) -> pd.Series:
    """'Top 5 D' / 'Top 10 D' / 'Bottom 10 D' / 'Bottom 5 D' / '' from tough rank t of n."""
    t, n = pd.to_numeric(t, errors="coerce"), pd.to_numeric(n, errors="coerce")
    out = np.select([t <= 5, t <= 10, t > n - 5, t > n - 10], ["Top 5 D", "Top 10 D", "Bottom 5 D", "Bottom 10 D"], "")
    return pd.Series(np.where(t.notna() & n.notna(), out, ""), index=t.index, dtype=object)


def fit(side: pd.Series, t: pd.Series, n: pd.Series) -> pd.Series:
    """'✅' when the matchup fits the side, '⚠️' when it works against it, '' otherwise (see module docstring)."""
    t, n = pd.to_numeric(t, errors="coerce"), pd.to_numeric(n, errors="coerce")
    over = side.astype(str).str.lower().isin(["over", "yes"])
    good = (over & (t > n - OVER_FIT_BOTTOM)) | (~over & (t <= UNDER_FIT_TOP))
    bad = (over & (t <= AGAINST)) | (~over & (t > n - AGAINST))
    return pd.Series(np.select([good, bad], ["✅", "⚠️"], ""), index=side.index, dtype=object)


def tags(side: pd.Series, rank: pd.Series, n_teams: pd.Series, stat: pd.Series) -> pd.Series:
    """DEF_TAG text per row from INTERNAL ranks: '✅ 🎯 Bottom 5 D vs REB', '⚠️ 🛡️ Top 10 D vs 3PM', or '' (middle / no rank)."""
    t = tough_rank(rank, n_teams)
    n = pd.to_numeric(n_teams, errors="coerce")
    tr = tier(t, n)
    icon = np.where(tr.str.startswith("Top"), "🛡️", "🎯")
    f = fit(side, t, n)
    label = (f + " ").str.lstrip() + icon + " " + tr + " vs " + pd.Series(stat, index=side.index).map(short)
    return pd.Series(np.where(tr != "", label.str.strip(), ""), index=side.index, dtype=object)


def pick_side(d: pd.DataFrame) -> pd.Series:
    """The side actually picked for a snapshot row: PLACED_SIDE, else TRK_SIDE (STRONG tracker), else BP_SIDE (Best Picks),
    else SHOWN_SIDE (six-point). Blank strings count as missing."""
    out = pd.Series("", index=d.index, dtype=object)
    for c in ("SHOWN_SIDE", "BP_SIDE", "TRK_SIDE", "PLACED_SIDE"):            # later columns win
        if c in d.columns:
            v = d[c].fillna("").astype(str).str.strip()
            out = out.where(v == "", v)
    return out


def retag(d: pd.DataFrame) -> pd.DataFrame:
    """Re-derives the ✅ / ⚠️ prefix of DEF_TAG from DEF_RANK (1 = toughest) / DEF_N and the picked side, so the saved tag
    matches the side that was bet or tracked rather than the six-point side the row was first written with."""
    if not {"DEF_TAG", "DEF_RANK", "DEF_N"} <= set(d.columns) or d.empty:
        return d
    tag = d["DEF_TAG"].fillna("").astype(str)
    body = tag.str.replace(r"^\s*(✅|⚠️)\s*", "", regex=True)
    mark = fit(pick_side(d), d["DEF_RANK"], d["DEF_N"])
    new = np.where(body == "", "", np.where(mark == "", body, mark + " " + body))
    return d.assign(DEF_TAG=pd.Series(new, index=d.index, dtype=object))


def tag_one(side: str, rank: Any, n_teams: Any, stat: str) -> str:
    """Scalar tags()."""
    return str(tags(pd.Series([side]), pd.Series([rank]), pd.Series([n_teams]), pd.Series([stat])).iloc[0])


def shown_text(abbr: str, rank: Any, n_teams: Any) -> str:
    """'WAS #24 of 30' (1 = toughest) from an internal rank."""
    t = one(rank, n_teams)
    return f"{abbr} #{t} of {int(n_teams)}" if t is not None else ""


def ranks_for(opps: pd.Series, board: Optional[Any], n_teams: Any) -> pd.Series:
    """Shown rank (1 = toughest) of each opponent abbreviation, from a board of internal ranks [{TEAM, RANK}, ...]
    (1 = softest); NaN where the team isn't on it. Vectorised map."""
    if not board:
        return pd.Series(np.nan, index=opps.index)
    b = pd.DataFrame(board)
    if not {"TEAM", "RANK"} <= set(b.columns):
        return pd.Series(np.nan, index=opps.index)
    internal = opps.astype(str).str.upper().map(dict(zip(b["TEAM"].astype(str).str.upper(), b["RANK"])))
    return tough_rank(internal, pd.Series(n_teams, index=opps.index))


def flip_table(df: pd.DataFrame, col: str = "RANK", n: Optional[int] = None) -> pd.DataFrame:
    """Copy of a rank table with `col` flipped to 1 = toughest (n = number of teams; default the max rank) and re-sorted."""
    if df is None or df.empty or col not in df.columns:
        return df
    r = pd.to_numeric(df[col], errors="coerce")
    nn = n if n is not None else int(r.max())
    return df.assign(**{col: (nn + 1 - r).astype("Int64")}).sort_values(col).reset_index(drop=True)
