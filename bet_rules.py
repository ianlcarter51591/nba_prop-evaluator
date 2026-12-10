"""
Your betting rules, checked at the moment you tap Place Bet (NBA and NFL apps).

A bet is "on the board" when the prop's latest verdict is an app pick (STRONG / BET, NFL LEAN) and you take the side the app picked.
The other checks come from your graded data and the rules you set:
    price worse than WORST_ODDS (-160)                    · plus money (tracking only)
    assists Under (lost ~15% in the graded props)         · ⚠️ matchup against the side you bet
    more than MAX_PER_NIGHT (5) solo bets in a day        · more than MAX_PER_GAME (2) in one game
None of these block a bet: the app shows them and asks "Place anyway?". The reasons are saved with the bet (PLACED_RULES), and Prop
Review grades on-board vs off-board bets (including ones placed before this check existed, from the saved verdict and side).
"""
from __future__ import annotations

import re
from typing import Any, List, Optional

import numpy as np
import pandas as pd

MAX_PER_NIGHT = 5
MAX_PER_GAME = 2
WORST_ODDS = -160.0
PICK_RE = re.compile(r"STRONG|✅ BET|LEAN")
OK = "OK"


def app_side(d: pd.DataFrame) -> pd.Series:
    """The side the app picked per row: tracker side, else Best Picks side, else the six-point shown side."""
    out = pd.Series("", index=d.index, dtype=object)
    for c in ("SHOWN_SIDE", "BP_SIDE", "TRK_SIDE"):                     # later columns win
        if c in d.columns:
            v = d[c].fillna("").astype(str).str.strip().replace("nan", "")
            out = out.where(v == "", v)
    return out


def is_pick(verdict: pd.Series) -> pd.Series:
    """True where the verdict is an app pick (STRONG / BET / LEAN)."""
    return verdict.fillna("").astype(str).str.contains(PICK_RE)


def on_board(d: pd.DataFrame, side: pd.Series) -> pd.Series:
    """Vectorised: the bet on `side` is an app pick on the app's side (False where no verdict was saved)."""
    v = d["TRK_VERDICT"] if "TRK_VERDICT" in d.columns else pd.Series("", index=d.index)
    return is_pick(v) & (side.astype(str).str.lower() == app_side(d).str.lower())


def check(snaps: Optional[pd.DataFrame], snap_id: str, side: str, odds: Any, today: str) -> List[str]:
    """Reasons this bet breaks your rules ([] = on the board and within limits). `today` is 'YYYY-MM-DD' (Eastern)."""
    if snaps is None or snaps.empty or "SNAP_ID" not in snaps.columns:
        return []
    row = snaps[snaps["SNAP_ID"].astype(str) == str(snap_id)]
    if row.empty:
        return []
    r = row.iloc[-1]
    out: List[str] = []
    verdict = str(r.get("TRK_VERDICT", "") or "").strip()
    pick_side = app_side(row).iloc[-1]
    if verdict in ("", "nan"):
        out.append("No Best Picks verdict saved for this prop: it wasn't in a Best Picks scan")
    elif not PICK_RE.search(verdict):
        out.append(f"Verdict is {verdict}: not an app pick")
    if pick_side and str(side).lower() != pick_side.lower():
        out.append(f"Opposite side: the app's pick is {pick_side}")
    price = pd.to_numeric(pd.Series([odds]), errors="coerce").iloc[0]
    if pd.notna(price) and price < WORST_ODDS:
        out.append(f"Price {price:+.0f} is worse than {WORST_ODDS:+.0f}")
    if pd.notna(price) and price >= 100:
        out.append(f"Plus money ({price:+.0f}): tracking only, not a betting rule yet")
    if str(r.get("STAT", "")).strip().lower() == "assists" and str(side).lower() == "under":
        out.append("Assists Under: on your skip list (lost about 15%)")
    rank, n = pd.to_numeric(r.get("DEF_RANK"), errors="coerce"), pd.to_numeric(r.get("DEF_N"), errors="coerce")
    if pd.notna(rank) and pd.notna(n):
        import defense_tags
        mark = defense_tags.fit(pd.Series([side]), pd.Series([rank]), pd.Series([n]))
        if str(np.asarray(mark)[0]).startswith("⚠️"):
            out.append("⚠️ Matchup is against this side")
    if "PLACED_KIND" in snaps.columns:
        p = snaps[(snaps["PLACED_KIND"].fillna("").astype(str) == "Solo") & (snaps["SNAP_ID"].astype(str) != str(snap_id))]
        p = p[p["PLACED_TS"].fillna("").astype(str).str[:10] == str(today)[:10]] if "PLACED_TS" in p.columns else p.iloc[0:0]
        if len(p) >= MAX_PER_NIGHT:
            out.append(f"This would be bet #{len(p) + 1} today (your limit is {MAX_PER_NIGHT})")
        game = str(r.get("GAME", "") or "")
        if game and "GAME" in p.columns and (p["GAME"].astype(str) == game).sum() >= MAX_PER_GAME:
            out.append(f"Bet #{(p['GAME'].astype(str) == game).sum() + 1} in {game} (your limit is {MAX_PER_GAME} per game)")
    return out


def summary(reasons: List[str]) -> str:
    """What gets saved with the bet: 'OK' or the reasons joined."""
    return OK if not reasons else " | ".join(reasons)
