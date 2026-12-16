"""
Prop review tools in one file: market blend + calibration, closing-line value, and daily win %.
The same file is used by the NBA and NFL apps.

1. MARKET BLEND + CALIBRATION
-----------------------------
Market blend + calibration, fitted from your own graded snapshots.

Math
----
Every graded snapshot with a known result gives one Over/Under outcome (pushes dropped):
    y   = 1 if ACTUAL > LINE else 0
    pm  = P_OVER / (P_OVER + P_UNDER)            your model's Over chance
    pk  = PM_OVER / (PM_OVER + PM_UNDER)         DraftKings' no-vig Over chance
Blend in log-odds (logit) space, both clipped to [1%, 99%]:
    logit(pb) = w * logit(pm) + (1 - w) * logit(pk)          w = 1: model only, w = 0: market only
w_fit = the w on a 0.00-1.00 grid (step 0.05) with the lowest mean log loss  -(y ln p + (1-y) ln(1-p)).
It is shrunk toward a prior because a few dozen props can't pin it down:
    w = (n * w_fit + N0 * W_PRIOR) / (n + N0)       N0 = 150 pseudo-props, W_PRIOR = 0.30
W_PRIOR = 0.30 is an assumption (a player-prop model usually deserves less weight than the market), not a measured number;
it fades out as your graded props pile up.
Blended EV at DraftKings' price:  EV = pb * decimal_odds - 1  (pushes ignored).
Calibration: for the side the model favored, group picks by predicted chance and compare with how often that side won.
The log-loss comparison is in-sample for the blend (it was fitted on the same props), so it flatters the blend slightly.

2. CLOSING-LINE VALUE (CLV)
---------------------------
Closing-line value (CLV): did the price the app showed beat the last DraftKings price seen before the game started?

Math
----
Each board pull (Step 3 or a Best Picks refresh) is a price observation. For every saved prop of that player, stat and game date
whose snapshot was taken BEFORE the observation, and only while the game has not started, the observation becomes the new
"close": CLOSE_LINE, CLOSE_OVER, CLOSE_UNDER, CLOSE_TS and CLOSE_MIN (minutes before the start). The last one before the game wins.

For the side the app showed (Yes counts as Over):
    same line:   p_open  = DraftKings no-vig chance of that side when the snapshot was taken (PM_OVER / PM_UNDER)
                 p_close = no-vig chance of that side in the close
                 CLV_PP  = 100 * (p_close - p_open)                   market moved toward the pick when > 0
                 CLV_EV  = 100 * (p_close * decimal(price taken) - 1)  value of the price you could have taken, judged by the close
                 BEAT    = CLV_EV > 0
    line moved:  LINE_MOVE = close line - line (Over) or line - close line (Under)   > 0 = moved toward the pick
                 BEAT    = LINE_MOVE > 0   (prices across different lines are not compared)
A prop only counts once its game date has passed or it has been graded (before that the "close" may still change).
The close is only as late as your last board pull: pull once close to tip-off / kickoff, or the number is an early-close proxy.

3. DAILY RESULTS (win % by game day)
------------------------------------
Daily results: win % of the app's picks for one game day, graded automatically from the saved snapshots.

Math
----
For the chosen day and filter, using the side the app showed (SHOWN_RESULT = Hit / Miss / Push):
    WIN_% = hits / (hits + misses)        pushes are refunds and left out of the rate
"Best Picks top 10" / "Best Picks ✓ BOTH" use the list saved by the last Best Picks scan before each game, graded on the side it ranked.
"Placed bets" / "Placed parlay legs" use only props you recorded with Place Bet / "I placed this ticket", graded on the side YOU bet
(PLACED_SIDE vs ACTUAL and LINE) at the price you recorded (parlay legs: win % only).
    BREAK_EVEN_% = 52.38                  the win rate a -110 bet needs (110 / 210)
Profit, staking 1 unit on each pick at the DraftKings price the app showed for that side (OVER_ODDS or UNDER_ODDS):
    hit  -> + (decimal odds - 1)          e.g. -110 wins 0.909 u, +120 wins 1.20 u
    miss -> - 1 u                         push -> 0 (refund)
    ROI_%          = 100 * units / picks staked (hits + misses + pushes)
    PRICE_BE_%     = 100 * mean(1 / decimal odds) over the decided picks: the win rate those exact prices needed
Picks with no saved price are counted in the win % but left out of units and ROI.
Default day = the latest game day before today that has graded props (yesterday's slate for the NBA, the last game day for the NFL).
Grading runs once per session when the tab opens and props from earlier days are still pending.
"""
from __future__ import annotations

from datetime import datetime
import re
import unicodedata
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ====================================================================================================
# 1. MARKET BLEND + CALIBRATION
# ====================================================================================================

W_PRIOR = 0.30
N0 = 150.0
GRID = np.round(np.linspace(0.0, 1.0, 21), 2)
P_CLIP = (0.01, 0.99)
BINS = [0.50, 0.55, 0.60, 0.65, 0.70, 1.0001]
BIN_LABELS = ["50-55%", "55-60%", "60-65%", "65-70%", "70%+"]


def _logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, float), *P_CLIP)
    return np.log(p / (1.0 - p))


def blend(p_model: Any, p_market: Any, w: float) -> np.ndarray:
    """Blended probability (same scale as the inputs: 0-1 or 0-100). Where the market is missing the model is returned unchanged."""
    pm, pk = np.asarray(p_model, float), np.asarray(p_market, float)
    scale = 100.0 if np.nanmax(np.r_[pm.ravel(), pk.ravel(), 0.0]) > 1.0 else 1.0
    z = w * _logit(pm / scale) + (1.0 - w) * _logit(pk / scale)
    out = scale / (1.0 + np.exp(-z))
    return np.where(np.isfinite(pk), out, pm)


def log_loss(p: Any, y: Any) -> float:
    p, y = np.clip(np.asarray(p, float), *P_CLIP), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) if len(y) else float("nan")


def graded(snaps: Optional[pd.DataFrame]) -> pd.DataFrame:
    """One row per graded prop with Y (Over won), PM (model Over chance) and PK (market Over chance), all 0-1."""
    cols = ["Y", "PM", "PK"]
    need = {"STATUS", "ACTUAL", "LINE", "P_OVER", "P_UNDER", "PM_OVER", "PM_UNDER"}
    if snaps is None or snaps.empty or not need <= set(snaps.columns):
        return pd.DataFrame(columns=cols)
    num = lambda c: pd.to_numeric(snaps[c], errors="coerce")
    act, line = num("ACTUAL"), num("LINE")
    pm = num("P_OVER") / (num("P_OVER") + num("P_UNDER"))
    pk = num("PM_OVER") / (num("PM_OVER") + num("PM_UNDER"))
    ok = (snaps["STATUS"] == "Graded") & act.notna() & line.notna() & (act != line) & pm.between(0, 1) & pk.between(0, 1)
    return pd.DataFrame({"Y": (act > line).astype(float), "PM": pm, "PK": pk})[ok].reset_index(drop=True)


def fit_blend(snaps: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Blend weight and scores. Keys: w (use this), w_fit, n, ll_model, ll_market, ll_blend, brier_model, brier_market."""
    g = graded(snaps)
    n = len(g)
    out: Dict[str, Any] = {"w": W_PRIOR, "w_fit": None, "n": n, "ll_model": None, "ll_market": None, "ll_blend": None,
                           "brier_model": None, "brier_market": None}
    if n == 0:
        return out
    y, lm, lk = g["Y"].to_numpy(), _logit(g["PM"]), _logit(g["PK"])
    z = GRID[:, None] * lm[None, :] + (1.0 - GRID[:, None]) * lk[None, :]          # (grid, props)
    p = np.clip(1.0 / (1.0 + np.exp(-z)), *P_CLIP)
    ll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), axis=1)
    w_fit = float(GRID[int(np.argmin(ll))])
    w = (n * w_fit + N0 * W_PRIOR) / (n + N0)
    out.update(w=float(w), w_fit=w_fit, ll_model=log_loss(g["PM"], y), ll_market=log_loss(g["PK"], y),
               ll_blend=log_loss(blend(g["PM"], g["PK"], w), y),
               brier_model=float(np.mean((g["PM"] - y) ** 2)), brier_market=float(np.mean((g["PK"] - y) ** 2)))
    return out


def calibration_table(snaps: Optional[pd.DataFrame], w: Optional[float] = None) -> pd.DataFrame:
    """Calibration of the side the model favored: picks, average predicted %, how often it won, the market's average % (and the blend's)."""
    g = graded(snaps)
    cols = ["MODEL_SAYS", "PICKS", "MODEL_%", "WON_%", "MARKET_%"] + (["BLEND_%"] if w is not None else [])
    if g.empty:
        return pd.DataFrame(columns=cols)
    over = g["PM"] >= 0.5
    fav = np.where(over, g["PM"], 1.0 - g["PM"])
    won = np.where(over, g["Y"], 1.0 - g["Y"])
    mkt = np.where(over, g["PK"], 1.0 - g["PK"])
    d = pd.DataFrame({"BIN": pd.cut(fav, BINS, labels=BIN_LABELS, right=False), "FAV": fav, "WON": won, "MKT": mkt})
    if w is not None:
        pb = blend(g["PM"], g["PK"], w)
        d["BL"] = np.where(over, pb, 1.0 - pb)
    agg = {"PICKS": ("WON", "size"), "MODEL_%": ("FAV", "mean"), "WON_%": ("WON", "mean"), "MARKET_%": ("MKT", "mean")}
    if w is not None:
        agg["BLEND_%"] = ("BL", "mean")
    t = d.groupby("BIN", observed=True).agg(**agg).reset_index().rename(columns={"BIN": "MODEL_SAYS"})
    for c in ("MODEL_%", "WON_%", "MARKET_%", "BLEND_%"):
        if c in t:
            t[c] = (100.0 * t[c]).round(1)
    t["MODEL_SAYS"] = t["MODEL_SAYS"].astype(str)
    return t[cols]


def _decimal_odds(american: Any) -> float:
    try:
        o = float(american)
    except (TypeError, ValueError):
        return float("nan")
    return 1.0 + (o / 100.0 if o > 0 else 100.0 / -o) if abs(o) >= 100 else float("nan")


def blend_sides(res: Mapping[str, Any], w: float) -> Dict[str, Dict[str, float]]:
    """Blended chance and EV (both in %) for Over and Under of an evaluation result ({} if it has no sides)."""
    s = res.get("sides") or {}
    if not {"Over", "Under"} <= set(s):
        return {}
    pb_over = float(blend(s["Over"]["p_model"], s["Over"]["p_market"], w))
    out = {}
    for side, pb in (("Over", pb_over), ("Under", 100.0 - pb_over)):
        d = _decimal_odds(s[side].get("odds"))
        out[side] = {"p_blend": pb, "ev_blend": 100.0 * (pb / 100.0 * d - 1.0) if np.isfinite(d) else float("nan"),
                     "p_model": float(s[side]["p_model"]), "p_market": float(s[side]["p_market"])}
    return out


def weight_note(info: Mapping[str, Any]) -> str:
    n, wf = info.get("n", 0), info.get("w_fit")
    base = f"model weight {100 * info['w']:.0f}%"
    return base + (f" (fitted {100 * wf:.0f}% from {n} graded props, pulled toward the {100 * W_PRIOR:.0f}% starting assumption)" if n else
                   f" (starting assumption: no graded props yet)")


def render_blend_banner(st: Any, res: Mapping[str, Any], info: Mapping[str, Any]) -> None:
    """One line under an evaluation: the model's chance blended with DraftKings' no-vig chance, and the EV that leaves."""
    b = blend_sides(res, float(info["w"]))
    if not b:
        return
    best = max(b, key=lambda k: b[k]["ev_blend"] if np.isfinite(b[k]["ev_blend"]) else -1e9)
    parts = [f"{k} {v['p_blend']:.1f}% (model {v['p_model']:.1f}%, market {v['p_market']:.1f}%) → EV {v['ev_blend']:+.1f}%" for k, v in b.items()]
    text = f"**Market-blended chance** — {' · '.join(parts)}. {weight_note(info)}."
    (st.success if b[best]["ev_blend"] > 0 else st.info)(text + ("" if b[best]["ev_blend"] > 0 else " Neither side is +EV once the market is respected."))


def render_calibration(st: Any, snaps: Optional[pd.DataFrame]) -> None:
    """Snapshots-tab panel: is the model calibrated, does it beat the market, and what blend weight that implies."""
    info = fit_blend(snaps)
    st.markdown("#### 🎯 Calibration and market blend")
    if info["n"] == 0:
        st.caption("No graded props with a market price yet. Once games are graded this shows whether your model's 60% picks win about 60% "
                   f"of the time, and fits how much to trust it versus DraftKings' price. Until then the blend uses {100 * W_PRIOR:.0f}% model weight.")
        return
    c = st.columns(4)
    c[0].metric("Graded props", info["n"])
    c[1].metric("Model weight used", f"{100 * info['w']:.0f}%", help="Fitted weight shrunk toward the starting assumption; see the formula in calibration.py.")
    c[2].metric("Model log loss", f"{info['ll_model']:.3f}", help="Lower is better. 0.693 = a coin flip.")
    c[3].metric("Market log loss", f"{info['ll_market']:.3f}")
    better = info["ll_model"] < info["ll_market"]
    (st.success if better else st.warning)(
        ("Your model's probabilities have been more accurate than DraftKings' no-vig price on these props."
         if better else "DraftKings' no-vig price has been more accurate than your model on these props, so the blend leans toward the market.")
        + (" With fewer than 300 graded props this can still be luck." if info["n"] < 300 else ""))
    st.markdown("**Calibration** (side the model favored): if the model is calibrated, WON_% is close to MODEL_%.")
    st.dataframe(calibration_table(snaps, info["w"]), use_container_width=True, hide_index=True)
    st.caption(f"Blend log loss {info['ll_blend']:.3f} (fitted on these same props, so slightly flattering). Brier: model {info['brier_model']:.3f}, "
               f"market {info['brier_market']:.3f}. Bins with under ~30 picks are noise.")


# ====================================================================================================
# 2. CLOSING-LINE VALUE (CLV)
# ====================================================================================================

CLOSE_TEXT = ["CLOSE_TS"]
CLOSE_NUM = ["CLOSE_LINE", "CLOSE_OVER", "CLOSE_UNDER", "CLOSE_MIN"]
RESULT_COLS = ["CLV_STATUS", "CLV_PP", "CLV_EV", "LINE_MOVE", "BEAT"]


def _norm_name(name: Any) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def _implied(odds: pd.Series) -> pd.Series:
    o = pd.to_numeric(odds, errors="coerce")
    p = np.where(o > 0, 100.0 / (o + 100.0), -o / (-o + 100.0))
    return pd.Series(p, index=odds.index).where(o.abs() >= 100)


def _decimal_series(odds: pd.Series) -> pd.Series:
    o = pd.to_numeric(odds, errors="coerce")
    return pd.Series(np.where(o > 0, 1.0 + o / 100.0, 1.0 + 100.0 / -o), index=odds.index).where(o.abs() >= 100)


def _ensure_close_cols(d: pd.DataFrame) -> pd.DataFrame:
    for c in CLOSE_TEXT:
        if c not in d.columns:
            d[c] = ""
        d[c] = d[c].fillna("").astype(str)
    for c in CLOSE_NUM:
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def record_close(snaps: Optional[pd.DataFrame], board: pd.DataFrame, stat: str, game_date: str, commence_iso: str,
           observed_et: str, date_col: str = "GAME_DATE") -> Tuple[pd.DataFrame, int]:
    """Apply one board observation (Player, Line, Over, Under) as the new close of matching pending snapshots. Returns (snapshots, rows changed).

    `observed_et` is 'YYYY-MM-DD HH:MM' Eastern (same format as TS_ET). Nothing changes once the game has started."""
    if snaps is None or snaps.empty or board is None or board.empty:
        return (pd.DataFrame() if snaps is None else snaps), 0
    start = pd.to_datetime(commence_iso, utc=True, errors="coerce")
    seen = pd.Timestamp(observed_et).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    if pd.isna(start) or pd.isna(seen) or seen >= start:
        return snaps, 0
    d = _ensure_close_cols(snaps.copy())
    b = board[["Player", "Line", "Over", "Under"]].copy()
    b = b[pd.to_numeric(b["Line"], errors="coerce").notna()]
    b["_K"] = b["Player"].map(_norm_name)
    b = b.drop_duplicates("_K", keep="last").set_index("_K")
    key = d["PLAYER"].map(_norm_name)
    ts = pd.to_datetime(d["TS_ET"], errors="coerce")
    prev = pd.to_datetime(d["CLOSE_TS"], errors="coerce")
    obs_naive = seen.tz_localize(None)
    m = ((d["STATUS"] == "Pending") & (d["STAT"].astype(str).str.upper() == str(stat).upper()) & (d[date_col].astype(str) == str(game_date))
         & key.isin(b.index) & (ts < obs_naive) & (prev.isna() | (prev <= obs_naive)))
    if not m.any():
        return d, 0
    k = key[m]
    d.loc[m, "CLOSE_LINE"] = pd.to_numeric(b.loc[k, "Line"], errors="coerce").to_numpy()
    d.loc[m, "CLOSE_OVER"] = pd.to_numeric(b.loc[k, "Over"], errors="coerce").to_numpy()
    d.loc[m, "CLOSE_UNDER"] = pd.to_numeric(b.loc[k, "Under"], errors="coerce").to_numpy()
    d.loc[m, "CLOSE_TS"] = obs_naive.strftime("%Y-%m-%d %H:%M")
    d.loc[m, "CLOSE_MIN"] = round((start - seen).total_seconds() / 60.0)
    return d, int(m.sum())


def compute_clv(snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> pd.DataFrame:
    """Snapshots with RESULT_COLS added (vectorized). CLV_STATUS: 'Same line', 'Line moved', 'No close' or 'Not final'."""
    if snaps is None or snaps.empty:
        return pd.DataFrame(columns=RESULT_COLS)
    d = _ensure_close_cols(snaps.copy())
    today = today or datetime.now().strftime("%Y-%m-%d")
    over = d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "yes"])
    line, cl = pd.to_numeric(d["LINE"], errors="coerce"), d["CLOSE_LINE"]
    final = (d["STATUS"] == "Graded") | ((d[date_col].astype(str) != "") & (d[date_col].astype(str) < today))
    has = cl.notna() & d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "under", "yes", "no"])
    same = has & ((cl - line).abs() < 1e-9)
    io, iu = _implied(d["CLOSE_OVER"]), _implied(d["CLOSE_UNDER"])
    p_close_over = io / (io + iu)
    pmo, pmu = pd.to_numeric(d["PM_OVER"], errors="coerce"), pd.to_numeric(d["PM_UNDER"], errors="coerce")
    p_open_over = pmo / (pmo + pmu)
    p_close = np.where(over, p_close_over, 1.0 - p_close_over)
    p_open = np.where(over, p_open_over, 1.0 - p_open_over)
    price = np.where(over, pd.to_numeric(d["OVER_ODDS"], errors="coerce"), pd.to_numeric(d["UNDER_ODDS"], errors="coerce"))
    dec = _decimal_series(pd.Series(price, index=d.index))
    d["CLV_PP"] = np.where(same, 100.0 * (p_close - p_open), np.nan)
    d["CLV_EV"] = np.where(same, 100.0 * (p_close * dec - 1.0), np.nan)
    d["LINE_MOVE"] = np.where(has & ~same, np.where(over, cl - line, line - cl), np.nan)
    beat = np.where(same, d["CLV_EV"] > 0, d["LINE_MOVE"] > 0)
    d["BEAT"] = np.where(has & (same | d["LINE_MOVE"].notna()), np.where(beat, "Y", "N"), "")
    d["CLV_STATUS"] = np.select([~has, ~final, same], ["No close", "Not final", "Same line"], "Line moved")
    return d


def clv_summary(snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> pd.DataFrame:
    """CLV by group: all props, the app's tier, favorites, and the Pinnacle flag."""
    cols = ["GROUP", "PROPS", "BEAT_CLOSE_%", "AVG_CLV_EV_%", "AVG_CLV_PP", "AVG_MIN_BEFORE"]
    d = compute_clv(snaps, date_col, today)
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d[d["CLV_STATUS"].isin(["Same line", "Line moved"])]
    if d.empty:
        return pd.DataFrame(columns=cols)
    groups = [("All props", pd.Series(True, index=d.index))]
    if "TIER_SHOWN" in d:
        groups += [(f"Tier: {t}", d["TIER_SHOWN"] == t) for t in sorted(set(d["TIER_SHOWN"].astype(str)) - {"", "nan"})]
    if "FAV" in d:
        groups.append(("Favorites", d["FAV"].astype(str) == "Y"))
    if "PIN_FLAG" in d:
        groups += [(f"Pinnacle: {f}", d["PIN_FLAG"] == f) for f in ("Agrees", "Disagrees")]
    rows = []
    for name, m in groups:
        s = d[m]
        if len(s):
            rows.append({"GROUP": name, "PROPS": len(s), "BEAT_CLOSE_%": round(100.0 * (s["BEAT"] == "Y").mean(), 1),
                         "AVG_CLV_EV_%": round(float(s["CLV_EV"].mean()), 2) if s["CLV_EV"].notna().any() else None,
                         "AVG_CLV_PP": round(float(s["CLV_PP"].mean()), 2) if s["CLV_PP"].notna().any() else None,
                         "AVG_MIN_BEFORE": round(float(s["CLOSE_MIN"].mean())) if s["CLOSE_MIN"].notna().any() else None})
    return pd.DataFrame(rows, columns=cols)


PLACED_CLV_COLS = ["GAME_DATE", "PLAYER", "STAT", "SIDE", "YOUR_LINE", "YOUR_ODDS", "CLOSE_LINE", "CLOSE_ODDS", "CLV_EV_%", "BEAT",
                   "RESULT", "CLV_STATUS"]


def placed_clv(snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> pd.DataFrame:
    """Your SOLO placed bets vs the close (the last DraftKings price a scan pulled before the game, AFTER you bet).

    Your line = PLACED_LINE, or the snapshot LINE when no scan ran after the bet.  Same line: BEAT if your decimal odds beat the
    close's on your side; CLV_EV_% = 100 * (close no-vig chance of your side * your decimal - 1).  Line moved: BEAT if it moved toward
    you (Over: close line higher; Under: lower).  CLV_STATUS: Same line | Line moved | No close after bet | Line unknown | Not final.
    """
    if snaps is None or snaps.empty or "PLACED_KIND" not in snaps.columns:
        return pd.DataFrame(columns=PLACED_CLV_COLS)
    d = _ensure_close_cols(snaps[snaps["PLACED_KIND"].astype(str) == "Solo"].copy())
    if d.empty:
        return pd.DataFrame(columns=PLACED_CLV_COLS)
    today = today or datetime.now().strftime("%Y-%m-%d")
    side = d["PLACED_SIDE"].astype(str)
    over = side.str.lower().isin(["over", "yes"])
    placed_ts = pd.to_datetime(d["PLACED_TS"], errors="coerce")
    seen_ts = pd.to_datetime(d["TS_ET"], errors="coerce")
    close_ts = pd.to_datetime(d["CLOSE_TS"], errors="coerce")
    pl = pd.to_numeric(d["PLACED_LINE"], errors="coerce") if "PLACED_LINE" in d else pd.Series(np.nan, index=d.index)
    fallback = pd.to_numeric(d["LINE"], errors="coerce").where(seen_ts.notna() & placed_ts.notna() & (seen_ts <= placed_ts))
    line = pl.fillna(fallback)
    odds = pd.to_numeric(d["PLACED_ODDS"], errors="coerce")
    cl = pd.to_numeric(d["CLOSE_LINE"], errors="coerce")
    co, cu = pd.to_numeric(d["CLOSE_OVER"], errors="coerce"), pd.to_numeric(d["CLOSE_UNDER"], errors="coerce")
    close_odds = pd.Series(np.where(over, co, cu), index=d.index)
    after = cl.notna() & close_ts.notna() & placed_ts.notna() & (close_ts > placed_ts)
    final = (d["STATUS"] == "Graded") | (d[date_col].astype(str) < today)
    same = after & line.notna() & ((cl - line).abs() < 1e-9)
    moved = after & line.notna() & ~same
    io, iu = _implied(co), _implied(cu)
    p_side = pd.Series(np.where(over, io / (io + iu), iu / (io + iu)), index=d.index)
    dec, dec_close = _decimal_series(odds), _decimal_series(close_odds)
    move = pd.Series(np.where(over, cl - line, line - cl), index=d.index)
    beat = np.where(same, dec > dec_close, move > 0)
    out = pd.DataFrame({
        "GAME_DATE": d[date_col].astype(str), "PLAYER": d["PLAYER"], "STAT": d["STAT"], "SIDE": side, "YOUR_LINE": line,
        "YOUR_ODDS": odds, "CLOSE_LINE": cl.where(after), "CLOSE_ODDS": close_odds.where(after),
        "CLV_EV_%": np.where(same, (100.0 * (p_side * dec - 1.0)).round(1), np.nan),
        "BEAT": np.where(same | moved, np.where(beat, "Y", "N"), ""),
        "RESULT": d["SHOWN_RESULT"].where(d["SHOWN_SIDE"].astype(str) == side, ""),
        "CLV_STATUS": np.select([~final, line.isna(), ~after, same], ["Not final", "Line unknown", "No close after bet", "Same line"],
                                "Line moved"),
    })
    return out.sort_values("GAME_DATE", ascending=False)[PLACED_CLV_COLS]


def render_placed_clv(st: Any, snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> None:
    """🎯 Did I beat the close? Your placed bets vs the last scan before the game."""
    st.markdown("#### 🎯 Did I beat the close? (your placed bets)")
    t = placed_clv(snaps, date_col, today)
    if t.empty:
        st.caption("No placed solo bets yet. Mark bets with Place Bet and they show up here after their game.")
        return
    ok = t[t["BEAT"] != ""]
    if ok.empty:
        st.caption("None of your placed bets has a close taken AFTER you bet yet. A close is the last DraftKings price a scan pulls "
                   "before the game, so run a scan after you bet and close to start time (the 6:15 scan works).")
    else:
        rate = 100.0 * (ok["BEAT"] == "Y").mean()
        ev = pd.to_numeric(ok["CLV_EV_%"], errors="coerce")
        good = rate > 50
        (st.success if good else st.warning)(
            f"You beat the close on {rate:.0f}% of {len(ok)} bets"
            + (f" (average CLV {ev.mean():+.1f}% on same-line bets)" if ev.notna().any() else "")
            + (". Beating the close more than half the time is the earliest sign of a real edge." if good else
               ". The market didn't move your way more often than not, so no timing edge shows yet.")
            + (" Under ~100 bets this is still noisy." if len(ok) < 100 else ""))
    st.dataframe(t, use_container_width=True, hide_index=True)
    st.caption("BEAT: same line = your price was better than the closing price on your side; line moved = the line moved toward your "
               "side. CLV_EV_%: your bet's value at the closing fair price. 'No close after bet' = no scan ran between your bet and the "
               "game; 'Line unknown' = an older bet whose line was overwritten by a later scan (new bets save it).")


def render_clv(st: Any, snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> None:
    """Snapshots-tab panel: 🎯 your placed bets vs the close, then whether the market moves toward the app's picks."""
    try:
        render_placed_clv(st, snaps, date_col, today)
    except Exception as e:
        st.caption(f"Placed-bet CLV unavailable ({str(e)[:80]}).")
    _render_app_clv(st, snaps, date_col, today)


def _render_app_clv(st: Any, snaps: Optional[pd.DataFrame], date_col: str = "GAME_DATE", today: Optional[str] = None) -> None:
    """Does the market move toward the app's picks before the game?"""
    st.markdown("#### 📈 Closing-line value (did the market move toward the pick?)")
    t = clv_summary(snaps, date_col, today)
    if t.empty:
        st.caption("No closing prices yet. A close is the last DraftKings price your app pulled before the game started, so pull the board "
                   "(Step 3 or a Best Picks refresh) again close to start time. Props show up here the day after their game.")
        return
    allr = t.iloc[0]
    good = allr["BEAT_CLOSE_%"] > 50 and (allr["AVG_CLV_EV_%"] is None or allr["AVG_CLV_EV_%"] > 0)
    (st.success if good else st.warning)(
        f"The app's picks beat the close {allr['BEAT_CLOSE_%']:.0f}% of the time over {int(allr['PROPS'])} props"
        + (f", worth {allr['AVG_CLV_EV_%']:+.1f}% on average at the close" if allr["AVG_CLV_EV_%"] is not None else "")
        + (". Beating the close more than half the time is the main sign of a real edge." if good else
           ". The market tends to move away from these picks, which points to the model's edges not being real.")
        + (" Under ~100 props this is still noisy." if allr["PROPS"] < 100 else ""))
    st.dataframe(t, use_container_width=True, hide_index=True)
    st.caption("BEAT_CLOSE_%: same line = the close made the app's price +EV; line moved = the line moved toward the pick. "
               "AVG_CLV_PP: change in the market's no-vig chance for the pick (same line only). AVG_MIN_BEFORE: how close to start your last pull was; "
               "the smaller, the more this is a true close.")


# ====================================================================================================
# 3. DAILY RESULTS (win % by game day)
# ====================================================================================================

BREAK_EVEN = 100.0 * 110.0 / 210.0
FILTERS = ["All props", "Favorites", "SHARP and LEAN", "SHARP only", "Checklist 5/6+ Unders", "Checklist 5/6+ Unders, -130 or better", "Checklist 5/6+ Overs", "🤝 Consensus Unders: 5/6+, books agree +1 to +5, -160 or better", "🧪 v2: passes every gate", "🧪 v2: Unders that pass", "🧪 v2: Overs that pass", "🥊 v1: checklist 5/6+ and model EV > 0", "Best Picks 5/6+ & matchup", "Best Picks 5/6+ & matchup, +EV", "Best Picks 5/6+ & matchup, negative EV", "Verdict: BET picks (current rule)", "Verdict: STRONG BET only", "⭐ Tracker: every STRONG, bet when first shown", "⭐ Tracker: stayed STRONG all day", "⭐ Tracker: dropped out of STRONG", "⭐ Tracker: STRONG on one scan only", "Rule: Pinnacle agrees, gap ≤ 2.5, minus odds", "Pinnacle agrees, gap up to 2.5", "Pinnacle agrees, gap over 2.5", "Plus-money picks", "Plus money + DraftKings beats Pinnacle (PIN_EV 1%+)", "Rookies (no last season)", "Matchup: Over vs bottom-10 defense", "Matchup: Under vs top-5 defense", "Matchup ✅ fits the side", "Matchup ⚠️ against the side", "Verdict BET/STRONG + matchup ✅", "Verdict BET/STRONG + matchup ⚠️", "📊 Consensus agrees (3+ books)", "📊 Consensus disagrees (3+ books)", "📊 Consensus + Pinnacle both agree, minus odds", "Verdict BET/STRONG + consensus agrees", "Verdict BET/STRONG + consensus disagrees", "🚑 Teammate newly out since first scan", "🚑 Teammate newly out + Verdict BET/STRONG", "Best Picks: Pinnacle agrees", "Best Picks: Pinnacle line differs", "Best Picks top 10", "Best Picks ✓ BOTH", "Placed bets", "Placed bets: on the board", "Placed bets: off the board", "Placed parlay legs"]


def _regrade(p: pd.DataFrame, side: pd.Series, price: Any) -> pd.DataFrame:
    """`p` re-graded on `side` ('Over'/'Under'/'Yes'/'No') from ACTUAL vs LINE, priced at `price` (NaN = no units)."""
    p = p.copy()
    over = side.astype(str).str.lower().isin(["over", "yes"])
    act, line = pd.to_numeric(p["ACTUAL"], errors="coerce"), pd.to_numeric(p["LINE"], errors="coerce")
    graded = (p["STATUS"] == "Graded") & act.notna() & line.notna()
    won = np.where(over, act > line, act < line)
    p["SHOWN_RESULT"] = np.where(graded, np.where(act == line, "Push", np.where(won, "Hit", "Miss")), "")
    p["SHOWN_SIDE"] = np.where(over, "Over", "Under")
    p["OVER_ODDS"], p["UNDER_ODDS"] = price, price
    return p


def as_pinnacle_picks(d: pd.DataFrame, gap: bool) -> pd.DataFrame:
    """Best Picks 'Pinnacle agrees' props (graded on the side ranked, BP_SIDE) or 'Pinnacle line differs' props (graded on the side
    Pinnacle's line favors, BP_GAPSIDE), each at that side's saved DraftKings price."""
    col = "BP_GAPSIDE" if gap else "BP_PIN"
    if col not in d.columns:
        return d.iloc[0:0]
    flag = d[col].fillna("").astype(str)
    p = d[flag != ""] if gap else d[flag == "Y"]
    if p.empty:
        return p
    side = p["BP_GAPSIDE"] if gap else p["BP_SIDE"]
    over = side.astype(str).str.lower().isin(["over", "yes"])
    price = np.where(over, pd.to_numeric(p["OVER_ODDS"], errors="coerce"), pd.to_numeric(p["UNDER_ODDS"], errors="coerce"))
    return _regrade(p, side, price)


def as_best_picks(d: pd.DataFrame, both_only: bool, top: int = 10, sharp_only: bool = False, ev: str = "") -> pd.DataFrame:
    """Props from the latest saved Best Picks list (BP_RANK <= top, or ✓ BOTH), graded on the side Best Picks ranked (BP_SIDE)
    at that side's saved DraftKings price."""
    if "BP_RANK" not in d.columns:
        return d.iloc[0:0]
    rank = pd.to_numeric(d["BP_RANK"], errors="coerce")
    if sharp_only:
        flag = d["BP_SHARP"] if "BP_SHARP" in d.columns else pd.Series("", index=d.index)
        p = d[(flag.fillna("").astype(str) == "Y") & rank.notna()]
        if ev:
            bev = pd.to_numeric(p["BP_EV"], errors="coerce") if "BP_EV" in p.columns else pd.Series(np.nan, index=p.index)
            p = p[bev > 0] if ev == "+" else p[bev <= 0]
    else:
        p = d[(d["BP_BOTH"].fillna("").astype(str) == "Y") & rank.notna()] if both_only else d[rank.notna() & (rank <= top)]
    if p.empty:
        return p
    over = p["BP_SIDE"].astype(str).str.lower().isin(["over", "yes"])
    price = np.where(over, pd.to_numeric(p["OVER_ODDS"], errors="coerce"), pd.to_numeric(p["UNDER_ODDS"], errors="coerce"))
    return _regrade(p, p["BP_SIDE"], price)


def as_placed(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Rows with a placed bet of `kind` ('Solo' / 'Parlay leg'), re-graded on the side YOU bet (PLACED_SIDE) from ACTUAL vs LINE.
    Solo bets are priced at PLACED_ODDS; parlay legs get no price (one leg's 'profit' isn't the ticket's), so they show win % only."""
    if "PLACED_KIND" not in d.columns:
        return d.iloc[0:0]
    p = d[d["PLACED_KIND"].fillna("").astype(str) == kind]
    if p.empty:
        return p
    return _regrade(p, p["PLACED_SIDE"], pd.to_numeric(p["PLACED_ODDS"], errors="coerce") if kind == "Solo" else np.nan)


RULE_GAP = 2.5          # Pinnacle-agrees gap (points) that held up in the Nov 19-28 graded props


def _shown_odds(d: pd.DataFrame) -> pd.Series:
    """DraftKings price of the side the app showed."""
    over = d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "yes"])
    return pd.Series(np.where(over, pd.to_numeric(d["OVER_ODDS"], errors="coerce"), pd.to_numeric(d["UNDER_ODDS"], errors="coerce")),
                     index=d.index)


MATCHUP_FILTERS = ("Matchup: Over vs bottom-10 defense", "Matchup: Under vs top-5 defense", "Matchup ✅ fits the side",
                   "Matchup ⚠️ against the side", "Verdict BET/STRONG + matchup ✅", "Verdict BET/STRONG + matchup ⚠️")
PLUS_VALUE = "Plus money + DraftKings beats Pinnacle (PIN_EV 1%+)"
PLUS_VALUE_EV = 1.0           # % value at DraftKings' price if Pinnacle's no-vig chance is right


CONSENSUS_FILTERS = ("📊 Consensus agrees (3+ books)", "📊 Consensus disagrees (3+ books)", "📊 Consensus + Pinnacle both agree, minus odds",
                     "Verdict BET/STRONG + consensus agrees", "Verdict BET/STRONG + consensus disagrees")
CONSENSUS_MIN_BOOKS = 3
CONS_UNDERS = "🤝 Consensus Unders: 5/6+, books agree +1 to +5, -160 or better"
V2_FILTERS = ("🧪 v2: passes every gate", "🧪 v2: Unders that pass", "🧪 v2: Overs that pass")
V1_FILTER = "🥊 v1: checklist 5/6+ and model EV > 0"
INJURY_FILTERS = ("🚑 Teammate newly out since first scan", "🚑 Teammate newly out + Verdict BET/STRONG")


TRACKER = {"⭐ Tracker: every STRONG, bet when first shown": "all", "⭐ Tracker: stayed STRONG all day": "Stayed",
           "⭐ Tracker: dropped out of STRONG": "Dropped out", "⭐ Tracker: STRONG on one scan only": "One scan"}


def _filter_picks(d: pd.DataFrame, how: str) -> pd.DataFrame:
    if how in TRACKER:
        try:
            import strong_track
        except ImportError:
            return d.iloc[0:0]
        return strong_track.as_tracked(d, TRACKER[how])
    if how == "Best Picks 5/6+ & matchup":
        return as_best_picks(d, False, sharp_only=True)
    if how == "Best Picks 5/6+ & matchup, +EV":
        return as_best_picks(d, False, sharp_only=True, ev="+")
    if how == "Best Picks 5/6+ & matchup, negative EV":
        return as_best_picks(d, False, sharp_only=True, ev="-")
    if how in ("Verdict: BET picks (current rule)", "Verdict: STRONG BET only"):
        need = {"PIN_FLAG", "PIN_P_SIDE", "DK_P_SIDE", "SHOWN_SIDE", "STAT"}
        if not need <= set(d.columns):
            return d.iloc[0:0]
        import verdict
        gap = pd.to_numeric(d["PIN_P_SIDE"], errors="coerce") - pd.to_numeric(d["DK_P_SIDE"], errors="coerce")
        over = d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "yes"])
        col = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.Series(np.nan, index=d.index)
        edge = pd.Series(np.where(over, col("P_OVER") - col("PM_OVER"), col("P_UNDER") - col("PM_UNDER")), index=d.index)
        pm_side = pd.Series(np.where(over, col("P_OVER"), col("P_UNDER")), index=d.index)
        pk_side = pd.Series(np.where(over, col("PM_OVER"), col("PM_UNDER")), index=d.index)
        cal_ev = pd.Series(verdict.calibrated_ev(pm_side, pk_side, _shown_odds(d)), index=d.index)
        lv = verdict.column(d["SHOWN_SIDE"].astype(str), _shown_odds(d), d["PIN_FLAG"], gap, cal_ev, d["STAT"],
                            model_edge=edge)
        return d[lv.isin([verdict.STRONG] if how.endswith("only") else [verdict.BET, verdict.STRONG, verdict.LEAN, verdict.UNDER])]
    if how in MATCHUP_FILTERS:
        if not {"DEF_RANK", "DEF_N", "SHOWN_SIDE"} <= set(d.columns):
            return d.iloc[0:0]
        import defense_tags as dt
        t, n = pd.to_numeric(d["DEF_RANK"], errors="coerce"), pd.to_numeric(d["DEF_N"], errors="coerce")
        over = d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "yes"])
        f = dt.fit(d["SHOWN_SIDE"].astype(str), t, n)
        base = _filter_picks(d, "Verdict: BET picks (current rule)") if how.startswith("Verdict") else d
        keep = {"Matchup: Over vs bottom-10 defense": over & (t > n - dt.OVER_FIT_BOTTOM),
                "Matchup: Under vs top-5 defense": ~over & (t <= dt.UNDER_FIT_TOP),
                "Matchup ✅ fits the side": f.eq("✅"), "Matchup ⚠️ against the side": f.eq("⚠️"),
                "Verdict BET/STRONG + matchup ✅": f.eq("✅"), "Verdict BET/STRONG + matchup ⚠️": f.eq("⚠️")}[how]
        return base[keep.reindex(base.index, fill_value=False)]
    if how in INJURY_FILTERS:
        if "INJ_NEW" not in d.columns:
            return d.iloc[0:0]
        new = d["INJ_NEW"].fillna("").astype(str).str.strip().replace("nan", "") != ""
        if how.endswith("BET/STRONG"):
            base = _filter_picks(d, "Verdict: BET picks (current rule)")
            return base[new.reindex(base.index, fill_value=False)]
        return d[new]
    if how in CONSENSUS_FILTERS:
        if not {"CONS_P_OVER", "CONS_N", "SHOWN_SIDE", "OVER_ODDS", "UNDER_ODDS"} <= set(d.columns):
            return d.iloc[0:0]
        import consensus
        c = consensus.side_columns(d, d["SHOWN_SIDE"].astype(str))
        enough = pd.to_numeric(d["CONS_N"], errors="coerce").fillna(0) >= CONSENSUS_MIN_BOOKS
        agree, disagree = enough & c["CONS_FLAG"].eq("Agrees"), enough & c["CONS_FLAG"].eq("Disagrees")
        if how.startswith("Verdict"):
            base = _filter_picks(d, "Verdict: BET picks (current rule)")
            keep = disagree if how.endswith("disagrees") else agree
            return base[keep.reindex(base.index, fill_value=False)]
        if how.startswith("📊 Consensus + Pinnacle"):
            pin = d["PIN_FLAG"].fillna("").astype(str).eq("Agrees") if "PIN_FLAG" in d.columns else pd.Series(False, index=d.index)
            return d[agree & pin & (_shown_odds(d) < 0)]
        return d[disagree if "disagrees" in how else agree]
    if how == "Rookies (no last season)":
        return d[d["ROOKIE"].fillna("").astype(str).eq("Y")] if "ROOKIE" in d.columns else d.iloc[0:0]
    if how == "Plus-money picks":
        return d[_shown_odds(d) >= 100]
    if how == PLUS_VALUE:
        ev = pd.to_numeric(d["PIN_EV"], errors="coerce") if "PIN_EV" in d.columns else pd.Series(np.nan, index=d.index)
        return d[(_shown_odds(d) >= 100) & (ev >= PLUS_VALUE_EV)]
    if how in ("Pinnacle agrees, gap up to 2.5", "Pinnacle agrees, gap over 2.5", "Rule: Pinnacle agrees, gap ≤ 2.5, minus odds"):
        if not {"PIN_FLAG", "PIN_P_SIDE", "DK_P_SIDE"} <= set(d.columns):
            return d.iloc[0:0]
        gap = (pd.to_numeric(d["PIN_P_SIDE"], errors="coerce") - pd.to_numeric(d["DK_P_SIDE"], errors="coerce")).abs()
        agree = d["PIN_FLAG"].fillna("").astype(str) == "Agrees"
        if how.startswith("Rule"):
            return d[agree & (gap <= RULE_GAP) & (_shown_odds(d) < 0)]
        return d[agree & (gap > RULE_GAP if how.endswith("over 2.5") else gap <= RULE_GAP)]
    if how == "Best Picks: Pinnacle agrees":
        return as_pinnacle_picks(d, False)
    if how == "Best Picks: Pinnacle line differs":
        return as_pinnacle_picks(d, True)
    if how == "Best Picks top 10":
        return as_best_picks(d, False)
    if how == "Best Picks ✓ BOTH":
        return as_best_picks(d, True)
    if how in ("Placed bets: on the board", "Placed bets: off the board"):
        import bet_rules
        p = as_placed(d, "Solo")
        if p.empty:
            return p
        raw = d.loc[p.index]                                  # judge the app's side BEFORE the re-grade overwrites SHOWN_SIDE
        on = bet_rules.on_board(raw, raw["PLACED_SIDE"].astype(str))
        return p[on] if how.endswith("on the board") else p[~on]
    if how == "Placed bets":
        return as_placed(d, "Solo")
    if how == "Placed parlay legs":
        return as_placed(d, "Parlay leg")
    tier = d.get("TIER_SHOWN", pd.Series("", index=d.index)).astype(str).str.upper()
    if how == "Favorites":
        return d[d.get("FAV", pd.Series("", index=d.index)).astype(str) == "Y"]
    if how == "SHARP and LEAN":
        return d[tier.isin(["SHARP", "LEAN"])]
    if how == "SHARP only":
        return d[tier == "SHARP"]
    if how == V1_FILTER:
        need = {"TIER_SHOWN", "SHOWN_SIDE", "P_OVER", "P_UNDER", "PM_OVER", "PM_UNDER", "OVER_ODDS", "UNDER_ODDS"}
        if not need <= set(d.columns):
            return d.iloc[0:0]
        over = d["SHOWN_SIDE"].astype(str).str.lower().isin(["over", "yes"])
        col = lambda c: pd.to_numeric(d[c], errors="coerce")
        pm_side = pd.Series(np.where(over, col("P_OVER"), col("P_UNDER")), index=d.index) / 100.0
        model_ev = pm_side * _decimal_series(_shown_odds(d)) - 1.0       # the model's own EV at DraftKings' price (no market blend)
        t = d["TIER_SHOWN"].astype(str).str.upper()
        return d[t.isin(["SHARP", "LEAN"]) & (model_ev > 0)]
    if how in V2_FILTERS:
        if not {"V2_SIDE", "V2_FAIL"} <= set(d.columns):
            return d.iloc[0:0]
        side = d["V2_SIDE"].fillna("").astype(str)
        ok = side.isin(["Over", "Under"]) & (d["V2_FAIL"].fillna("").astype(str) == "")
        if how != V2_FILTERS[0]:
            ok &= side.eq("Under" if "Unders" in how else "Over")
        p = d[ok]
        if p.empty:
            return p
        price = np.where(p["V2_SIDE"] == "Over", pd.to_numeric(p["OVER_ODDS"], errors="coerce"), pd.to_numeric(p["UNDER_ODDS"], errors="coerce"))
        return _regrade(p, p["V2_SIDE"], pd.Series(price, index=p.index))    # graded on v2's side, which can differ from the app's
    if how == CONS_UNDERS:
        if not {"CONS_P_OVER", "CONS_N", "SHOWN_SIDE", "OVER_ODDS", "UNDER_ODDS"} <= set(d.columns):
            return d.iloc[0:0]
        import consensus
        under = d["SHOWN_SIDE"].astype(str).eq("Under")
        c = consensus.side_columns(d, pd.Series("Under", index=d.index))
        gap = pd.to_numeric(c["CONS_GAP"], errors="coerce")
        enough = pd.to_numeric(d["CONS_N"], errors="coerce").fillna(0) >= 2
        odds = pd.to_numeric(d["UNDER_ODDS"], errors="coerce")
        return d[tier.isin(["SHARP", "LEAN"]) & under & enough & gap.between(1.0, 5.0) & (odds >= -160.0)]
    if how.startswith("Checklist 5/6+"):
        side = d["SHOWN_SIDE"].astype(str)
        p = d[tier.isin(["SHARP", "LEAN"]) & side.eq("Over" if how.endswith("Overs") else "Under")]
        if how.endswith("-130 or better"):
            o = pd.to_numeric(_shown_odds(p), errors="coerce")
            p = p[o.between(-130.0, -100.0)]
        return p
    return d


def graded_days(snaps: Optional[pd.DataFrame], date_col: str, today: str) -> List[str]:
    """Game days before `today` that have at least one graded Hit/Miss/Push, newest first."""
    if snaps is None or snaps.empty or date_col not in snaps.columns:
        return []
    g = snaps[(snaps["STATUS"] == "Graded") & snaps["SHOWN_RESULT"].isin(["Hit", "Miss", "Push"])]
    days = g[date_col].astype(str)
    return sorted({x for x in days if x and x != "nan" and x < today}, reverse=True)


def pick_units(d: pd.DataFrame) -> pd.DataFrame:
    """Per graded pick: PRICE (American, side shown), DEC (decimal), UNITS (1-unit stake; NaN when the price is missing)."""
    side = d.get("SHOWN_SIDE", pd.Series("", index=d.index)).astype(str).str.lower()
    over = pd.to_numeric(d.get("OVER_ODDS", pd.Series(np.nan, index=d.index)), errors="coerce")
    under = pd.to_numeric(d.get("UNDER_ODDS", pd.Series(np.nan, index=d.index)), errors="coerce")
    price = pd.Series(np.where(side.isin(["over", "yes"]), over, np.where(side.isin(["under", "no"]), under, np.nan)), index=d.index)
    price = price.where(price.abs() >= 100)
    dec = pd.Series(np.where(price > 0, 1.0 + price / 100.0, 1.0 + 100.0 / -price), index=d.index).where(price.notna())
    res = d["SHOWN_RESULT"].astype(str)
    units = pd.Series(np.select([res == "Hit", res == "Miss", res == "Push"], [dec - 1.0, -1.0, 0.0], np.nan), index=d.index).where(dec.notna())
    return pd.DataFrame({"PRICE": price, "DEC": dec, "UNITS": units}, index=d.index)


def _money(d: pd.DataFrame) -> dict:
    """units, roi_pct, price_be_pct and how many decided picks had no price, for graded picks `d`."""
    u = pick_units(d)
    staked = u["UNITS"].notna()
    decided = d["SHOWN_RESULT"].isin(["Hit", "Miss"])
    be = 100.0 * (1.0 / u.loc[decided & staked, "DEC"]).mean() if (decided & staked).any() else None
    total = float(u["UNITS"].sum()) if staked.any() else None
    return {"units": total, "roi_pct": 100.0 * total / int(staked.sum()) if staked.any() else None, "price_be_pct": be,
            "no_price": int((decided & ~staked).sum()), "staked": int(staked.sum())}


def day_counts(snaps: Optional[pd.DataFrame], day: str, date_col: str, how: str = "All props") -> dict:
    """{'hits','misses','pushes','pending','win_pct','units','roi_pct','price_be_pct','no_price','staked'} for one day and filter."""
    out = {"hits": 0, "misses": 0, "pushes": 0, "pending": 0, "win_pct": None, "units": None, "roi_pct": None, "price_be_pct": None, "no_price": 0, "staked": 0}
    if snaps is None or snaps.empty:
        return out
    d = _filter_picks(snaps[snaps[date_col].astype(str) == str(day)], how)
    res = d["SHOWN_RESULT"].astype(str)
    out.update(hits=int((res == "Hit").sum()), misses=int((res == "Miss").sum()), pushes=int((res == "Push").sum()),
               pending=int((d["STATUS"] == "Pending").sum()))
    dec = out["hits"] + out["misses"]
    out["win_pct"] = 100.0 * out["hits"] / dec if dec else None
    out.update(_money(d[res.isin(["Hit", "Miss", "Push"])]))
    return out


def by_stat(snaps: pd.DataFrame, day: str, date_col: str, how: str = "All props") -> pd.DataFrame:
    """Win % per stat for one day."""
    cols = ["STAT", "PICKS", "HITS", "WIN_%", "UNITS", "ROI_%"]
    d = _filter_picks(snaps[snaps[date_col].astype(str) == str(day)], how)
    d = d[d["SHOWN_RESULT"].isin(["Hit", "Miss"])]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.assign(_U=pick_units(d)["UNITS"])
    g = d.groupby("STAT").agg(PICKS=("SHOWN_RESULT", "size"), HITS=("SHOWN_RESULT", lambda s: int((s == "Hit").sum())),
                              UNITS=("_U", "sum"), _N=("_U", "count")).reset_index()
    g["WIN_%"] = (100.0 * g["HITS"] / g["PICKS"]).round(1)
    g["ROI_%"] = (100.0 * g["UNITS"] / g["_N"].replace(0, np.nan)).round(1)
    g["UNITS"] = g["UNITS"].where(g["_N"] > 0).round(2)
    return g.sort_values("PICKS", ascending=False).reset_index(drop=True)[cols]


def recent(snaps: pd.DataFrame, date_col: str, today: str, how: str = "All props", n_days: int = 7) -> pd.DataFrame:
    """Win % for each of the last `n_days` graded game days, plus a running total row."""
    cols = ["DAY", "PICKS", "HITS", "WIN_%", "UNITS", "ROI_%"]
    rows, staked = [], []
    for day in graded_days(snaps, date_col, today)[:n_days]:
        c = day_counts(snaps, day, date_col, how)
        if c["hits"] + c["misses"]:
            rows.append({"DAY": day, "PICKS": c["hits"] + c["misses"], "HITS": c["hits"], "WIN_%": round(c["win_pct"], 1),
                         "UNITS": None if c["units"] is None else round(c["units"], 2), "ROI_%": None if c["roi_pct"] is None else round(c["roi_pct"], 1)})
            staked.append(c["staked"])
    t = pd.DataFrame(rows, columns=cols)
    if len(t) > 1:
        u = pd.to_numeric(t["UNITS"], errors="coerce")
        n = float(sum(staked))
        tot = pd.DataFrame([{"DAY": f"Last {len(t)} days", "PICKS": int(t["PICKS"].sum()), "HITS": int(t["HITS"].sum()),
                             "WIN_%": round(100.0 * t["HITS"].sum() / t["PICKS"].sum(), 1),
                             "UNITS": round(float(u.sum()), 2) if u.notna().any() else None,
                             "ROI_%": round(100.0 * float(u.sum()) / n, 1) if n > 0 else None}])
        t = pd.concat([t, tot], ignore_index=True)
    return t


ALL_TIME_GROUPS: Tuple[str, ...] = ("Placed bets", "🧪 v2: passes every gate", "🧪 v2: Unders that pass", "🧪 v2: Overs that pass", "🤝 Consensus Unders: 5/6+, books agree +1 to +5, -160 or better", "Checklist 5/6+ Unders, -130 or better", "Checklist 5/6+ Unders", "Checklist 5/6+ Overs",
                                    "Verdict: STRONG BET only", "Verdict: BET picks (current rule)",
                                    "⭐ Tracker: stayed STRONG all day", "⭐ Tracker: dropped out of STRONG", "Placed parlay legs")


RULE_BUILT_THROUGH = "2026-11-28"      # the verdict rule was fit on Nov 19-28 props: results after this date are the honest test
SINCE_OPTIONS: Dict[str, str] = {"All time": "", "Since Nov 29 (after the rule was built)": "2026-11-29"}


def _all_time_rows(snaps: Optional[pd.DataFrame], date_col: str, today: str, how: str, start: str = "") -> pd.DataFrame:
    """Every decided (Hit/Miss/Push) pick of filter `how` across all graded game days before `today` (each day filtered on its own,
    exactly as the Daily results panel does, so day-based filters like 'Best Picks top 10' keep their meaning)."""
    days = [x for x in graded_days(snaps, date_col, today) if x >= start]
    if not days:
        return pd.DataFrame()
    day_col = snaps[date_col].astype(str)
    parts = [_filter_picks(snaps[day_col == d], how) for d in days]
    parts = [x for x in parts if not x.empty]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts)
    return d[d["SHOWN_RESULT"].astype(str).isin(["Hit", "Miss", "Push"])]


def all_time(snaps: Optional[pd.DataFrame], date_col: str, today: str, how: str = "All props", start: str = "") -> Dict[str, Any]:
    """All-time totals for one filter: hits, misses, pushes, win_pct, units, roi_pct, price_be_pct, staked, no_price, days, since."""
    out: Dict[str, Any] = {"hits": 0, "misses": 0, "pushes": 0, "win_pct": None, "units": None, "roi_pct": None,
                           "price_be_pct": None, "staked": 0, "no_price": 0, "days": 0, "since": ""}
    if snaps is None or snaps.empty:
        return out
    d = _all_time_rows(snaps, date_col, today, how, start)
    if d.empty:
        return out
    res = d["SHOWN_RESULT"].astype(str)
    out.update(hits=int((res == "Hit").sum()), misses=int((res == "Miss").sum()), pushes=int((res == "Push").sum()))
    dec = out["hits"] + out["misses"]
    out["win_pct"] = 100.0 * out["hits"] / dec if dec else None
    days = d[date_col].astype(str)
    out.update(days=int(days.nunique()), since=str(days.min()))
    if how != "Placed parlay legs":
        out.update(_money(d))
    return out


def all_time_table(snaps: Optional[pd.DataFrame], date_col: str, today: str,
                   groups: Sequence[str] = ALL_TIME_GROUPS, start: str = "") -> pd.DataFrame:
    """One all-time row per group: PICKS, W, L, P, WIN_%, NEEDED_%, UNITS, ROI_%, SINCE (groups with no decided picks are left out)."""
    cols = ["GROUP", "PICKS", "W", "L", "P", "WIN_%", "NEEDED_%", "UNITS", "ROI_%", "SINCE"]
    rows = []
    for g in groups:
        c = all_time(snaps, date_col, today, g, start)
        n = c["hits"] + c["misses"] + c["pushes"]
        if not n:
            continue
        rows.append({"GROUP": g, "PICKS": n, "W": c["hits"], "L": c["misses"], "P": c["pushes"],
                     "WIN_%": None if c["win_pct"] is None else round(c["win_pct"], 1),
                     "NEEDED_%": None if c["price_be_pct"] is None else round(c["price_be_pct"], 1),
                     "UNITS": None if c["units"] is None else round(c["units"], 2),
                     "ROI_%": None if c["roi_pct"] is None else round(c["roi_pct"], 1), "SINCE": c["since"]})
    return pd.DataFrame(rows, columns=cols)


H2H_START = "2026-12-17"          # first full day with v2 saved in snapshots: both systems judged on the same days only
H2H_GROUPS: Tuple[Tuple[str, str], ...] = (("v1 (current model)", V1_FILTER), ("v2 (market gates)", V2_FILTERS[0]), ("You (placed bets)", "Placed bets"))
H2H_ROI_MARGIN = 5.0               # pre-registered (Dec 16): v2 replaces v1 only if its ROI is 5+ points higher AND it beats the close more


def head_to_head(snaps: Optional[pd.DataFrame], date_col: str, today: str, start: str = H2H_START) -> pd.DataFrame:
    """🥊 One row per contestant over the same graded days: PICKS, W-L-P, WIN_%, NEEDED_%, UNITS, ROI_%, ROI_SE, CLV_N, BEAT_CLOSE_%,
    AVG_CLV_EV_%. Each contestant is graded on its own side at its saved price, 1 unit flat. ROI_SE = sd(units) / sqrt(n)."""
    cols = ["CONTESTANT", "PICKS", "W", "L", "P", "WIN_%", "NEEDED_%", "UNITS", "ROI_%", "ROI_SE", "CLV_N", "BEAT_CLOSE_%", "AVG_CLV_EV_%"]
    rows = []
    for name, how in H2H_GROUPS:
        d = _all_time_rows(snaps, date_col, today, how, start) if snaps is not None and not snaps.empty else pd.DataFrame()
        if d.empty:
            rows.append({"CONTESTANT": name, "PICKS": 0})
            continue
        res = d["SHOWN_RESULT"].astype(str)
        w, l, pu = int((res == "Hit").sum()), int((res == "Miss").sum()), int((res == "Push").sum())
        u = pick_units(d)["UNITS"].dropna()
        m = _money(d)
        clv = compute_clv(d, date_col, today)
        beat = clv["BEAT"].astype(str)
        has = beat.isin(["Y", "N"])
        rows.append({"CONTESTANT": name, "PICKS": w + l + pu, "W": w, "L": l, "P": pu,
                     "WIN_%": round(100.0 * w / (w + l), 1) if w + l else None,
                     "NEEDED_%": None if m["price_be_pct"] is None else round(m["price_be_pct"], 1),
                     "UNITS": None if m["units"] is None else round(m["units"], 2),
                     "ROI_%": None if m["roi_pct"] is None else round(m["roi_pct"], 1),
                     "ROI_SE": round(100.0 * float(u.std(ddof=1)) / np.sqrt(len(u)), 1) if len(u) > 1 else None,
                     "CLV_N": int(has.sum()), "BEAT_CLOSE_%": round(100.0 * float((beat[has] == "Y").mean()), 1) if has.any() else None,
                     "AVG_CLV_EV_%": round(float(clv["CLV_EV"].mean()), 2) if clv["CLV_EV"].notna().any() else None})
    return pd.DataFrame(rows, columns=cols)


def h2h_call(t: pd.DataFrame) -> str:
    """Plain-English reading of the head-to-head under the pre-registered rule."""
    r = t.set_index("CONTESTANT")
    v1, v2 = r.iloc[0], r.iloc[1]
    if not v1.get("PICKS") or not v2.get("PICKS") or pd.isna(v1.get("ROI_%")) or pd.isna(v2.get("ROI_%")):
        return "Not enough graded picks for both systems yet."
    diff = float(v2["ROI_%"]) - float(v1["ROI_%"])
    se = float(np.hypot(v1.get("ROI_SE") or 0.0, v2.get("ROI_SE") or 0.0))
    clv_better = pd.notna(v2.get("BEAT_CLOSE_%")) and pd.notna(v1.get("BEAT_CLOSE_%")) and float(v2["BEAT_CLOSE_%"]) > float(v1["BEAT_CLOSE_%"])
    noise = f"ROI gap {diff:+.1f} pts; luck alone could move it about ±{2 * se:.0f}"
    if diff >= H2H_ROI_MARGIN and clv_better:
        return f"✅ v2 wins under the rule set on Dec 16 ({noise}; v2 also beats the close more often)."
    if diff <= -H2H_ROI_MARGIN and not clv_better:
        return f"✅ v1 holds: v2 trails by {-diff:.1f} pts and doesn't beat the close more ({noise})."
    return f"⏳ Too close to call ({noise}): keep both running 2 more weeks."


def render_head_to_head(st: Any, snaps: Optional[pd.DataFrame], date_col: str, today: str) -> None:
    """🥊 v1 vs v2 vs You, from H2H_START."""
    st.markdown(f"### 🥊 v1 vs v2 vs You (since {H2H_START})")
    t = head_to_head(snaps, date_col, today)
    st.dataframe(t, use_container_width=True, hide_index=True)
    st.markdown(h2h_call(t))
    st.caption("Same days, each graded on its own side at the DraftKings price saved at scan time (your bets at your price), 1 unit flat. "
               "v1 = checklist 5/6+ and the model's own EV > 0 on the side the app shows. v2 = props passing every 🧪 gate, on v2's side. "
               f"Rule set Dec 16: v2 replaces v1 only if its ROI is {H2H_ROI_MARGIN:g}+ points higher AND it beats the closing line more "
               "often. BEAT_CLOSE_% needs a scan close to tip-off.")


def render_all_time(st: Any, snaps: Optional[pd.DataFrame], date_col: str, today: str, how: str) -> None:
    """📈 All-time: win %, record, units and ROI for the chosen filter, plus a table of the key groups."""
    st.markdown("### 📈 All-time")
    span = st.radio("Period", list(SINCE_OPTIONS), horizontal=True, key="all_time_span")
    start = SINCE_OPTIONS.get(span, "") if isinstance(span, str) else ""
    c = all_time(snaps, date_col, today, how, start)
    if c["win_pct"] is None:
        st.caption(f"No decided picks yet for: {how}.")
    else:
        be = c["price_be_pct"] if c["price_be_pct"] is not None else BREAK_EVEN
        m1, m2, m3 = st.columns(3)
        m1.metric("All-time win %", f"{c['win_pct']:.1f}%", delta=f"{c['win_pct'] - be:+.1f} vs {be:.1f}% needed")
        m2.metric("Record", f"{c['hits']}-{c['misses']}" + (f"-{c['pushes']}" if c["pushes"] else ""))
        if c["units"] is not None:
            m3.metric("Units (1u each)", f"{c['units']:+.2f} u", delta=f"ROI {c['roi_pct']:+.1f}%")
        else:
            m3.metric("Units", "—")
        st.caption(f"{how} · {c['days']} graded game day(s) since {c['since']}. Win % counts wins and losses only (pushes are refunds); "
                   "'needed' is the break-even win % at the saved prices.")
    tab = all_time_table(snaps, date_col, today, start=start)
    if len(tab):
        st.dataframe(tab, use_container_width=True, hide_index=True)
        st.caption("Placed bets = your recorded solo bets at the price you recorded. Parlay legs show win % only (a leg has no price of its own). "
                   f"The verdict rule was built from props through {RULE_BUILT_THROUGH}, so 'All time' flatters the Verdict rows: judge the rule "
                   "on 'Since Nov 29'. Under ~100 picks, a few points of win % either way is mostly luck.")


def needs_grading(snaps: Optional[pd.DataFrame], date_col: str, today: str) -> bool:
    """True when props from a day before `today` are still pending."""
    if snaps is None or snaps.empty:
        return False
    days = snaps[date_col].astype(str)
    return bool(((snaps["STATUS"] == "Pending") & (days != "") & (days != "nan") & (days < today)).any())


def _daily_donut(c: dict, title: str) -> Any:
    import plotly.graph_objects as go
    fig = go.Figure(go.Pie(labels=["Hit", "Miss", "Push"], values=[c["hits"], c["misses"], c["pushes"]], hole=0.6, sort=False,
                           marker={"colors": ["#2e9e5b", "#d1495b", "#9aa0a6"]}, textinfo="value"))
    fig.update_layout(height=260, margin={"l": 10, "r": 10, "t": 30, "b": 10}, title={"text": title, "font": {"size": 14}},
                      annotations=[{"text": f"{c['win_pct']:.0f}%" if c["win_pct"] is not None else "—", "showarrow": False, "font": {"size": 26}}],
                      legend={"orientation": "h", "y": -0.05})
    return fig


def render_daily(st: Any, snaps: Optional[pd.DataFrame], date_col: str, today: str,
           grade: Optional[Callable[[], Optional[pd.DataFrame]]] = None) -> None:
    """📅 Daily results panel. `grade()` grades finished games and returns the updated snapshots (run once per session)."""
    ss = st.session_state
    st.markdown("### 📅 Daily results")
    if grade is not None and not ss.get("daily_auto_graded") and needs_grading(snaps, date_col, today):
        ss["daily_auto_graded"] = True
        try:
            with st.spinner("Grading finished games..."):
                new = grade()
            if new is not None:
                snaps = new
        except Exception as e:
            st.warning(f"Automatic grading failed ({str(e)[:100]}). Use the Grade finished games button.")
    days = graded_days(snaps, date_col, today)
    if not days:
        st.caption("No graded game days yet. Results appear here automatically the day after the games, once box scores are available.")
        return
    c1, c2 = st.columns(2)
    day = c1.selectbox("Game day", days, index=0, key="daily_day")
    how = c2.selectbox("Picks", FILTERS, key="daily_filter")
    c = day_counts(snaps, day, date_col, how)
    if c["win_pct"] is None:
        st.info(f"No decided {how.lower()} on {day}." + (" Record bets with the 🎯 Place Bet buttons (or ✅ I placed this ticket in the Parlay tab) "
                                                        "and they show up here after the games are graded." if how.startswith("Placed") else ""))
    else:
        left, right = st.columns([1, 1])
        left.plotly_chart(_daily_donut(c, f"{how} · {day}"), use_container_width=True)
        be = c["price_be_pct"] if c["price_be_pct"] is not None else BREAK_EVEN
        right.metric("Win %", f"{c['win_pct']:.1f}%", delta=f"{c['win_pct'] - be:+.1f} vs the {be:.1f}% these prices needed")
        if c["units"] is not None:
            right.metric("Profit (1 unit per pick)", f"{c['units']:+.2f} u", delta=f"ROI {c['roi_pct']:+.1f}%")
        right.write(f"**{c['hits']}** hit · **{c['misses']}** missed · {c['pushes']} push" + (f" · {c['pending']} not graded yet" if c["pending"] else ""))
        right.caption({"Best Picks 5/6+ & matchup": "Every 5/6 or 6/6 prop with a top-third matchup in the last Best Picks scan before the games, "
                                                    "graded on that side, 1 unit each at the saved DraftKings price.",
                       "Best Picks 5/6+ & matchup, +EV": "The 5/6 and 6/6 matchup picks Best Picks showed by default (EV above 0 at the scan), "
                                                         "graded on that side, 1 unit each at the saved price.",
                       "Best Picks 5/6+ & matchup, negative EV": "The 5/6 and 6/6 matchup picks hidden for negative EV: if these lose money, hiding "
                                                                 "them is right; if they win, the EV numbers are off.",
                       "Verdict: STRONG BET only": "Only the ⭐ STRONG BET picks (NBA: Pinnacle agrees and the model leans the same way "
                                                   "by 5-15 points). If these keep beating plain BETs, size them up a little.",
                       "⭐ Tracker: every STRONG, bet when first shown": "Every prop that showed ⭐ STRONG on a Best Picks scan (NFL: 🟡 LEAN / ✅ BET), "
                                                                         "graded once at the side, line and price it had when it FIRST "
                                                                         "showed up. This is what betting STRONG picks right away earns.",
                       "⭐ Tracker: stayed STRONG all day": "STRONG on every scan from the first time it appeared to your last scan before the game "
                                                           "(2+ scans), graded at the first-shown price.",
                       "⭐ Tracker: dropped out of STRONG": "Showed STRONG earlier, then wasn't on your last scan (line or price moved, Pinnacle "
                                                           "changed, or news). Graded at the first-shown price: if these lose, waiting to confirm is "
                                                           "worth it; if they win as often as 'stayed', bet STRONG picks as soon as they appear.",
                       "⭐ Tracker: STRONG on one scan only": "STRONG on your last scan, but only seen once (you scanned once, or it just appeared). "
                                                             "Graded at the first-shown price.",
                       "Verdict: BET picks (current rule)": "Every prop the verdict box would call ✅ BET / ⭐ STRONG BET (NFL: 🟡 LEAN), graded on that "
                                                            "side at the saved DraftKings price. This is the number that tells you whether "
                                                            "the rule keeps working.",
                       "Rule: Pinnacle agrees, gap ≤ 2.5, minus odds": "The betting rule from your Nov 19-28 props (62%, +10%): Pinnacle "
                                                                       "agreed with the side shown by 2.5 points or less, at minus odds. "
                                                                       "Watch this one: it is the strategy to keep or drop.",
                       "Pinnacle agrees, gap up to 2.5": "Every prop where Pinnacle agreed with the side the app showed by 2.5 points or "
                                                         "less, graded on that side, 1 unit each at the saved DraftKings price.",
                       "Pinnacle agrees, gap over 2.5": "The big-gap Pinnacle-agrees props Best Picks hides by default. If these keep losing, "
                                                        "hiding them is right.",
                       "Rookies (no last season)": "Props on players with no last-season NBA games (saved from Nov 29 on). In "
                                                   "Nov 19-28 rookie Unders won (+6%, 131 picks) and rookie Overs lost (-22%, 49): "
                                                   "watch whether that holds before changing the verdict.",
                       "Matchup: Over vs bottom-10 defense": "Overs against one of the 10 softest defenses for this stat and position. " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "Matchup: Under vs top-5 defense": "Unders against one of the 5 toughest defenses. " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "Matchup ✅ fits the side": "Over vs a bottom-10 D or Under vs a top-5 D (the DEF_TAG ✅). " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "Matchup ⚠️ against the side": "Over vs a top-10 D or Under vs a bottom-10 D (the DEF_TAG ⚠️). " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "Verdict BET/STRONG + matchup ✅": "Today's BET / STRONG rule picks whose matchup fits. Compare with the ⚠️ version: if ✅ clearly "
                                                         "beats ⚠️ over 100+ picks, the matchup becomes part of the verdict. " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "Verdict BET/STRONG + matchup ⚠️": "Today's BET / STRONG rule picks whose matchup works against them. " + "Uses the defense rank saved with each snapshot (1 = toughest, vs this position for this stat), so only props evaluated after the matchup-tag update count. ",
                       "📊 Consensus agrees (3+ books)": "Props where 3+ books besides DraftKings (Pinnacle counted double) rate the shown side "
                                                         "1+ point more likely than DraftKings does, at DraftKings' line. Tracking only: if this beats "
                                                         "'Pinnacle agrees' over 200+ graded picks, the consensus replaces Pinnacle alone in the verdict.",
                       "📊 Consensus disagrees (3+ books)": "Props where 3+ books rate the shown side 1+ point LESS likely than DraftKings. If these lose, "
                                                            "a consensus 'disagrees' becomes a reason to pass.",
                       "📊 Consensus + Pinnacle both agree, minus odds": "Both the multi-book consensus and Pinnacle alone agree with the shown side, "
                                                                         "at minus odds: the strictest market check.",
                       "🚑 Teammate newly out since first scan": "Props whose team had a regular (NBA 20+ min, NFL 10%+ share or the QB1) "
                                                                 "ruled out after your first Best Picks scan that day; graded on the side shown. "
                                                                 "Tracking only: tells you whether late injury news is an edge at DraftKings.",
                       "🚑 Teammate newly out + Verdict BET/STRONG": "The same, limited to today's BET / STRONG rule picks.",
                       "Verdict BET/STRONG + consensus agrees": "Today's BET / STRONG rule picks that the multi-book consensus also backs.",
                       "Verdict BET/STRONG + consensus disagrees": "Today's BET / STRONG rule picks that the multi-book consensus rates less likely than "
                                                                   "DraftKings: if these lose, the consensus becomes a veto.",
                       PLUS_VALUE: "Tracking only, not a bet yet. Sides at +100 or longer where DraftKings' price is worth 1%+ if Pinnacle's "
                                   "no-vig chance is right (PIN_EV). Plus money overall lost about 15% in NBA; this small slice was positive "
                                   "(13 NBA and 16 NFL picks through Dec 3). Judge it after 100+ graded picks: positive ROI then = make it a verdict.",
                       "Plus-money picks": "Sides shown at +100 or longer, which Best Picks now hides by default. If these keep losing, "
                                           "hiding them is right.",
                       "Best Picks: Pinnacle agrees": "Props where Pinnacle rated the ranked side more likely than DraftKings in the last Best Picks "
                                                      "scan before the games, 1 unit each at the saved DraftKings price.",
                       "Best Picks: Pinnacle line differs": "Props whose Pinnacle line was half a point or more from DraftKings', graded on the side "
                                                            "Pinnacle's line favored, 1 unit each at that side's saved DraftKings price.",
                       "Best Picks top 10": "The top 10 of the last Best Picks scan before the games, graded on the side it ranked, 1 unit each at "
                                            "the saved DraftKings price.",
                       "Best Picks ✓ BOTH": "Every ✓ BOTH pick of the last Best Picks scan before the games (still +EV and a top-third matchup), "
                                            "graded on the side it ranked, 1 unit each at the saved price.",
                       "Placed bets: on the board": "Your solo bets that were an app pick (STRONG / BET, NFL LEAN) on the side the app picked, "
                                                    "from the verdict saved with the prop (bets placed before the rules check count too).",
                       "Placed bets: off the board": "Your solo bets that were NOT an app pick, or went against the app's side: PASS, FADE, "
                                                     "flipped sides, props never in a Best Picks scan. Compare its units with 'on the board'.",
                       "Placed bets": "Your recorded solo bets, graded on the side you bet, 1 unit each at the price you recorded. Pushes are refunds.",
                       "Placed parlay legs": "Each leg of the tickets you recorded, graded on the side you took. Win % only: a leg's result isn't "
                                             "your ticket's profit."}.get(how, "Side the app showed for each prop, 1 unit on each at the DraftKings price saved "
                                                                                "with it. Pushes are refunds.")
                      + (f" {c['no_price']} pick(s) had no saved price and are left out of units." if c["no_price"] and how != "Placed parlay legs" else ""))
        t = by_stat(snaps, day, date_col, how)
        if len(t) > 1:
            st.dataframe(t, use_container_width=True, hide_index=True)
    try:
        render_head_to_head(st, snaps, date_col, today)
    except Exception as e:
        st.caption(f"Head-to-head unavailable ({str(e)[:80]}).")
    try:
        render_all_time(st, snaps, date_col, today, how)
    except Exception as e:
        st.caption(f"All-time totals unavailable ({str(e)[:80]}).")
    if how in TRACKER:
        try:
            import strong_track
            tab = strong_track.summary(snaps)
            if len(tab):
                st.markdown("**STRONG tracker, all graded days** (1 unit each at the price when it first showed STRONG)")
                st.dataframe(tab, use_container_width=True, hide_index=True)
                st.caption("Starts counting from the first scan after this update. Give it 2-3 weeks (100+ tracked picks) before changing "
                           "when you bet: a few days of 'Stayed' vs 'Dropped out' is mostly noise.")
        except ImportError:
            st.info("Upload strong_track.py to your GitHub repo and reboot to use the STRONG tracker.")
    trend = recent(snaps, date_col, today, how)
    if len(trend) > 1:
        st.markdown("**Recent game days**")
        st.dataframe(trend, use_container_width=True, hide_index=True)
    st.caption("One day is a small sample: 10 picks at a true 55% will often show anywhere from 30% to 80%, and props from the same games win and lose "
               "together. Judge the model on the running units and ROI over weeks, and on the CLV panel. Units are what flat 1-unit bets would have "
               "made at the saved prices, not your actual bets.")
