"""🧪 v2 verdict: market-first pass/fail gates (tracking only; it never changes the main VERDICT).

Math
----
Price (gate 1). The other books' no-vig consensus at DraftKings' line, q = CONS_P_OVER / 100 (Pinnacle counted twice, see
consensus.py), is taken as the true chance. For each side s with DraftKings decimal odds D_s:
    p_Over = q,  p_Under = 1 - q,   EV_s = p_s * D_s - 1
Gates, all must pass for a side:
    1 price   books available (CONS_N >= MIN_BOOKS) and EV_s >= need_s
    2 side    need_Under = UNDER_MIN_EV (0%), need_Over = OVER_MIN_EV (+3%): Overs are shaded toward the public
              combos (PRA, P+A, ...), touchdowns and Yes/No props need EXOTIC_MIN_EV on either side
    3 median  m = (n10 * median(last 10) + N_SEASON_MED * median(season)) / (n10 + N_SEASON_MED), tol = max(0.5, MED_TOL * line)
              Under fails if m > line + tol; Over fails if m < line - tol
    4 minutes role change or a questionable/doubtful tag fails both sides; shaky minutes (CV = sd / projected minutes >
              SHAKY_CV) and blowout risk (|spread| >= BLOWOUT_SPREAD with projected minutes >= STARTER_MIN) fail the Over only
    6 juice   DraftKings price worse than MAX_FAV fails
News (5) is a tag, not a gate: ⚡ when a teammate is newly out (INJ_NEW) — the one spot DraftKings may be slow.
Side shown: the passing side with the higher EV (ties -> Under); with no passing side, the side with the higher EV and its
failed gates.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

MIN_BOOKS: int = 2
UNDER_MIN_EV: float = 0.0
OVER_MIN_EV: float = 3.0
EXOTIC_MIN_EV: float = 3.0
MAX_FAV: float = -160.0
MED_TOL: float = 0.05
N_SEASON_MED: float = 5.0
SHAKY_CV: float = 0.22
BLOWOUT_SPREAD: float = 10.0
STARTER_MIN: float = 28.0
OUT_COLS: List[str] = ["V2_SIDE", "V2_EV", "V2_PASS", "V2_FAIL", "V2"]
FLAG_TEXT: Dict[str, str] = {"role": "role change", "status": "injury tag", "shaky": "shaky minutes", "blowout": "blowout risk"}


def _exotic(stat: pd.Series) -> pd.Series:
    s = stat.fillna("").astype(str).str.upper()
    return s.str.contains(r"\+", regex=True) | s.str.contains("TOUCHDOWN") | s.str.contains("ANYTIME") | s.str.contains("DOUBLE")


def _decimal(odds: pd.Series) -> pd.Series:
    o = pd.to_numeric(odds, errors="coerce")
    return pd.Series(np.where(o > 0, 1.0 + o / 100.0, 1.0 + 100.0 / -o), index=odds.index).where(o.abs() >= 100)


def shrunk_median(recent: Sequence[float], season: Sequence[float]) -> Optional[float]:
    """Median of the last 10 games pulled toward this season's median by N_SEASON_MED pseudo-games (None with no games)."""
    r = np.asarray([x for x in recent if x is not None and np.isfinite(x)], dtype=float)[-10:]
    s = np.asarray([x for x in season if x is not None and np.isfinite(x)], dtype=float)
    if len(r) == 0 and len(s) == 0:
        return None
    if len(s) == 0:
        return float(np.median(r))
    if len(r) == 0:
        return float(np.median(s))
    return float((len(r) * np.median(r) + N_SEASON_MED * np.median(s)) / (len(r) + N_SEASON_MED))


def inputs_from_result(res: Mapping[str, Any], spread: Optional[float] = None) -> Dict[str, Any]:
    """V2_MED and V2_FLAGS ('role;status;shaky;blowout' subset) from an NBA or NFL evaluation result."""
    recent = [float(g.get("stat_value")) for g in (res.get("gamelog_details") or []) if g.get("stat_value") is not None]
    season = [float(g.get("stat")) for g in (res.get("season_log") or []) if g.get("stat") is not None]
    flags: List[str] = []
    if res.get("role_shift"):
        flags.append("role")
    status = str((res.get("injury") or res.get("inj") or {}).get("self_status") or "").lower()
    if status and "probable" not in status:
        flags.append("status")
    pm = res.get("proj_minutes")
    mr = res.get("minutes_range") or {}
    try:
        if pm and mr.get("sd") is not None and float(mr["sd"]) / float(pm) > SHAKY_CV:
            flags.append("shaky")
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    sp = res.get("game_spread") if spread is None else spread
    try:
        if sp is not None and pm is not None and abs(float(sp)) >= BLOWOUT_SPREAD and float(pm) >= STARTER_MIN:
            flags.append("blowout")
    except (TypeError, ValueError):
        pass
    return {"V2_MED": shrunk_median(recent, season), "V2_FLAGS": ";".join(flags)}


def assess(d: pd.DataFrame) -> pd.DataFrame:
    """Vectorised v2 gates. Needs LINE, OVER_ODDS, UNDER_ODDS, CONS_P_OVER, CONS_N, STAT; optional V2_MED, V2_FLAGS, INJ_NEW.
    Returns OUT_COLS on d's index."""
    idx = d.index
    col = lambda c, fill=np.nan: d[c] if c in d.columns else pd.Series(fill, index=idx)
    line = pd.to_numeric(col("LINE"), errors="coerce")
    q = pd.to_numeric(col("CONS_P_OVER"), errors="coerce") / 100.0
    n = pd.to_numeric(col("CONS_N"), errors="coerce").fillna(0)
    med = pd.to_numeric(col("V2_MED"), errors="coerce")
    flags = col("V2_FLAGS", "").fillna("").astype(str)
    exotic = _exotic(col("STAT", ""))
    news = col("INJ_NEW", "").fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "False": ""}) != ""
    has_books = (n >= MIN_BOOKS) & q.between(0.0, 1.0)
    tol = np.maximum(0.5, MED_TOL * line)
    both_bad = flags.str.contains("role") | flags.str.contains("status")
    over_bad = flags.str.contains("shaky") | flags.str.contains("blowout")
    min_txt = flags.map(lambda f: ", ".join(FLAG_TEXT[x] for x in f.split(";") if x in FLAG_TEXT)).tolist()

    out: Dict[str, pd.DataFrame] = {}
    for side in ("Over", "Under"):
        odds = pd.to_numeric(col("OVER_ODDS" if side == "Over" else "UNDER_ODDS"), errors="coerce")
        p = q if side == "Over" else 1.0 - q
        ev = (p * _decimal(odds) - 1.0) * 100.0
        need = pd.Series(np.where(exotic, EXOTIC_MIN_EV, OVER_MIN_EV if side == "Over" else UNDER_MIN_EV), index=idx)
        med_bad = (med < line - tol) if side == "Over" else (med > line + tol)
        min_bad = both_bad | (over_bad if side == "Over" else False)
        fails = pd.DataFrame({
            "no books": ~has_books,
            "price": has_books & ~(ev >= need),
            "juice": odds < MAX_FAV,
            "median": med_bad.fillna(False),
            "minutes": min_bad,
        }, index=idx)
        labels = np.array(fails.columns, dtype=object)
        hit = fails.to_numpy(bool)
        why = pd.Series([", ".join((mt or "minutes") if k == "minutes" else k for k in labels[h])
                         for h, mt in zip(hit, min_txt)], index=idx, dtype=object)
        out[side] = pd.DataFrame({"EV": ev, "PASS": ~fails.any(axis=1), "WHY": why}, index=idx)

    o, u = out["Over"], out["Under"]
    pick_over = np.where(o["PASS"] & u["PASS"], o["EV"] > u["EV"],
                         np.where(o["PASS"] | u["PASS"], o["PASS"], o["EV"].fillna(-1e9) > u["EV"].fillna(-1e9)))
    side = pd.Series(np.where(pick_over, "Over", "Under"), index=idx)
    ev = pd.Series(np.where(pick_over, o["EV"], u["EV"]), index=idx, dtype=float)
    ok = pd.Series(np.where(pick_over, o["PASS"], u["PASS"]), index=idx, dtype=bool)
    why = pd.Series(np.where(pick_over, o["WHY"], u["WHY"]), index=idx).fillna("")
    evtxt = ev.map(lambda x: "" if pd.isna(x) else f" {x:+.1f}%")
    bolt = np.where(news, " ⚡", "")
    text = np.where(~has_books, "🧪 — no other books",
                    np.where(ok, "🧪 ✅ " + side + evtxt + bolt, "🧪 ❌ " + side + evtxt + " · " + pd.Series(why, index=idx) + bolt))
    return pd.DataFrame({"V2_SIDE": side, "V2_EV": ev, "V2_PASS": ok & has_books, "V2_FAIL": pd.Series(why, index=idx),
                         "V2": text}, index=idx)


def one(line: float, over: float, under: float, cons_p_over: Optional[float], cons_n: Optional[float], stat: str,
        med: Optional[float] = None, flags: str = "", news: Any = "") -> Dict[str, Any]:
    """assess() for a single prop, as a plain dict."""
    d = pd.DataFrame([{"LINE": line, "OVER_ODDS": over, "UNDER_ODDS": under, "CONS_P_OVER": cons_p_over, "CONS_N": cons_n,
                       "STAT": stat, "V2_MED": med, "V2_FLAGS": flags, "INJ_NEW": news}])
    return assess(d).iloc[0].to_dict()


def snapshot_fields(res: Mapping[str, Any], stat: str, line: float, over: float, under: float,
                    cons: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """V2_SIDE / V2_EV / V2_FAIL / V2_MED for a snapshot row (never raises)."""
    try:
        inp = inputs_from_result(res)
        r = one(line, over, under, (cons or {}).get("CONS_P_OVER"), (cons or {}).get("CONS_N"), stat, inp["V2_MED"], inp["V2_FLAGS"])
        fail = "" if r["V2_PASS"] else (r["V2_FAIL"] or "no books")
        return {"V2_SIDE": r["V2_SIDE"] if (cons or {}).get("CONS_N") else "", "V2_EV": r["V2_EV"], "V2_FAIL": fail, "V2_MED": inp["V2_MED"]}
    except Exception:
        return {"V2_SIDE": "", "V2_EV": None, "V2_FAIL": "", "V2_MED": None}


def render(st: Any, r: Mapping[str, Any], med: Optional[float], line: float) -> None:
    """One line under the main verdict on the Evaluate tab."""
    m = "" if med is None else f" Median check: {med:.1f} vs line {line:g}."
    if str(r.get("V2", "")).startswith("🧪 —"):
        st.caption("🧪 **v2 (tracking):** no other books loaded for this stat, so the price gate can't run. Scan the board with consensus on.")
    elif r.get("V2_PASS"):
        st.caption(f"🧪 **v2 (tracking): passes all gates → {r['V2_SIDE']} at {r['V2_EV']:+.1f}% by the other books' fair price.**{m} "
                   "Tracking only until the Dec 29 review: the main verdict above still decides.")
    else:
        st.caption(f"🧪 **v2 (tracking): pass.** Best side {r['V2_SIDE']} ({r['V2_EV']:+.1f}%) fails: {r['V2_FAIL']}.{m}")
