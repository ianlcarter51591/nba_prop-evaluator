"""
Best Picks: one ranked list of the slate's props, by the model AND by the opponent's rank against the player's position.

Math
----
For each prop the app evaluates, the side kept is the one with the higher model EV. With the market blend on (default, see
prop_review.py) the model chance is first blended with DraftKings' no-vig chance in log-odds:
    BLEND_% = blend(P_MODEL, P_MARKET, w_blend),  EDGE_PP = BLEND_% - P_MARKET,  EV_% = 100 * (BLEND_% / 100 * decimal(ODDS) - 1)
(without the blend BLEND_% = P_MODEL and EV_% is the model's own EV). Then, on a 0-100 scale:
    MODEL    = 100 * clip(EV_% / EV_CAP, 0, 1)              EV_CAP = 8: 0% EV -> 0, 8%+ EV -> 100 (so a 6% EV pick outranks a 1% one)
    MATCHUP  = 100 * (N - R) / (N - 1)   for an Over       R = opponent's rank vs the player's position for this stat (1 = softest,
             = 100 * (R - 1) / (N - 1)   for an Under          allows the most), N = teams ranked.  No rank -> 50 (neutral).
    SCORE    = w * MODEL + (1 - w) * MATCHUP               w = the "model weight" slider, default 0.85: EV ranks, the matchup breaks ties
    BOTH ✓   = EV_% > 0 and EDGE_PP > 0 (EDGE_PP >= 2 without the blend) and MATCHUP >= 66.7 (a top-third matchup for that side)
    SHARP    = SIX >= 5 (5/6 or 6/6 on the six-point checklist) and a top-third matchup (MATCHUP >= 66.7) for that side
The default view lists EVERY SHARP prop (no minimum edge, top-N or per-game limit), sorted by SIX, then SCORE. "Hide negative-EV
picks" (on by default) hides the ones with EV_% <= 0 from the table only: every SHARP prop is still saved for grading with its EV,
so Daily results can show whether the hidden ones would have lost money.
Side: when the six-point checklist rates a side 5/6 or 6/6, that side is used (the same side the board's tag names);
otherwise the side with the higher model EV.
"All ranked picks" view (default): rows are sorted by SCORE, then EV_%.
"Pinnacle agrees": every prop whose side Pinnacle rates at least 1 point more likely than DraftKings (no-vig, same line or
    converted to DraftKings' line), SMALLEST gap first (PIN_GAP, points). In 3,119 graded props (Nov 19-28) agrees picks with a
    gap of 2.5 points or less at minus odds won 62% (+10% ROI, both halves of the period); bigger gaps (where Pinnacle's EV at
    DraftKings' price turns positive) lost money, so gaps over BIG_GAP_PP are hidden by default and PIN_EV is not used to filter.
Games already under way are skipped (live lines). Each row's side is the side the app shows (the six-point best side), the
same side snapshots grade and the verdict evidence was built on.
"Hide plus-money picks" (all views, on by default): +100 or longer lost 22% in the same props, on nearly every stat.
"Pinnacle line differs": every prop where Pinnacle's line is GAP_MIN_LINE+ away from DraftKings':
    LINE_GAP = Pinnacle line - DraftKings line;  > 0 favors the Over at DraftKings, < 0 the Under (Pinnacle expects more / less).
    Sorted by |LINE_GAP|; FAVORS shows that side and ✓ when it is also the side ranked. Props whose EDGE_PP is below the minimum edge are dropped, and at most `per_game` picks
are kept from any one game (props from the same game tend to win or lose together). The matchup weight stays low until your
graded snapshots show BOTH ✓ picks actually win more (Snapshots -> Daily results -> "Best Picks ✓ BOTH").

The UI part (render) is the same in both apps; each app passes callbacks that fetch a board and evaluate one prop.
Auto-refresh only runs while the app is open in a browser, and every refresh of a (game, stat) board costs Odds API credits.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

import defense_tags

EV_CAP = 8.0
BOTH_EDGE = 2.0
BOTH_MATCHUP = 200.0 / 3.0
DEFAULT_WEIGHT = 0.85
DEFAULT_PER_GAME = 2
SHARP_SIX = 5
VIEW_ALL, VIEW_SHARP, VIEW_PIN, VIEW_GAP = "All ranked picks", "5/6 & 6/6 with a matchup edge", "Pinnacle agrees", "Pinnacle line differs"
VIEW_PLUS = "Plus money: DK beats Pinnacle (tracking)"
VIEW_INJ = "🚑 Teammate newly out (tracking)"
VIEW_CONS = "🤝 Consensus Unders"
VIEW_V2 = "🧪 v2 passes (tracking)"
VIEWS = [VIEW_ALL, VIEW_CONS, VIEW_SHARP, VIEW_PIN, VIEW_GAP, VIEW_PLUS, VIEW_INJ, VIEW_V2]
CONS_GAP_MIN, CONS_GAP_MAX = 1.0, 5.0     # other books rate the Under this many points likelier than DraftKings (Dec 14 scans: +4%, 472)
CONS_MAX_FAV = -160.0
PLUS_VALUE_EV = 1.0       # PIN_EV % a plus-money side needs to be listed (DraftKings pays 1%+ more than Pinnacle's fair price)
GAP_MIN_LINE = 0.5            # Pinnacle's line at least this far from DraftKings' counts as a line gap
MIN_EDGE_DEFAULT = 2.5         # points over DraftKings' no-vig chance: about what -110 needs to beat the juice (the blend shrinks edges)
BIG_GAP_PP = 2.5              # Pinnacle-agrees picks with gaps over this lost money (Nov 19-28: <= 2.5 won 62%, +10%): hidden by default
TIMER_CHOICES: Dict[str, int] = {"Off (manual only)": 0, "Every 15 min": 15, "Every 30 min": 30, "Every 60 min": 60}
ROW_COLS = ["PLAYER", "POS", "STAT", "SIDE", "LINE", "ODDS", "GAME", "P_MODEL", "P_MARKET", "EDGE_PP", "EV_%", "SIX", "OPP", "OPP_RANK", "N_TEAMS", "PIN", "EVENT_ID", "PIN_GAP", "PIN_LINE", "RANK_NOTE", "PIN_EV", "CONS", "CONS_GAP", "CONS_EV", "CONS_N", "INJ", "INJ_NEW", "INJ_BASE", "INJ_EFF", "INJ_TEAM", "VOL_P_OVER",
            "OVER_ODDS", "UNDER_ODDS", "CONS_P_OVER", "V2_MED", "V2_FLAGS"]
SHOW_COLS = ["PICK", "VERDICT", "V2", "TAGS", "INJURY", "GAME", "ODDS", "BLEND_%", "EV_%", "OPP_VS_POS", "DEF_TAG", "SIX", "PIN", "CONSENSUS", "BOTH"]
DETAIL_COLS = ["POS", "MODEL_%", "MARKET_%", "EDGE_PP", "MODEL", "MATCHUP", "SCORE"]


def make_row(res: Mapping[str, Any], stat: str, line: float, game: str, pos: Optional[str], opp: Optional[str],
             rank: Optional[float], n_teams: Optional[float], pin: str = "", rank_note: str = "") -> Optional[Dict[str, Any]]:
    """One candidate row from an evaluation result: the six-point side when it scores 5/6 or 6/6, otherwise the side with the
    higher model EV. None when the result has no sides."""
    sides = res.get("sides") or {}
    if not {"Over", "Under"} <= set(sides):
        return None
    six_all = res.get("six_point") or {}
    best = six_all.get("best")
    if best in sides:                           # the side the app shows (same as the snapshot's SHOWN_SIDE and the verdict box)
        side = best
    else:
        side = max(("Over", "Under"), key=lambda s: float(sides[s].get("ev_pct", -1e9)))
    s = sides[side]
    six = (res.get("six_point") or {}).get(side) or {}
    return {"PLAYER": str(res.get("player_name", "")), "POS": pos or "", "STAT": str(stat), "SIDE": side, "LINE": float(line), "ODDS": float(s.get("odds", np.nan)),
            "GAME": str(game or ""), "P_MODEL": float(s.get("p_model", np.nan)), "P_MARKET": float(s.get("p_market", np.nan)),
            "EDGE_PP": float(s.get("edge_pp", np.nan)), "EV_%": float(s.get("ev_pct", np.nan)), "SIX": six.get("score"), "OPP": opp or "",
            "OPP_RANK": rank, "N_TEAMS": n_teams, "PIN": pin or "", "RANK_NOTE": "" if rank is not None else str(rank_note or ""),
            "VOL_P_OVER": (res.get("three_volume") or {}).get("p_over"),
            "OVER_ODDS": float(sides["Over"].get("odds", np.nan)), "UNDER_ODDS": float(sides["Under"].get("odds", np.nan)),
            **_v2_inputs(res)}


def _v2_inputs(res: Mapping[str, Any]) -> Dict[str, Any]:
    """V2_MED / V2_FLAGS for the 🧪 v2 gates (blank if v2_verdict.py isn't uploaded)."""
    try:
        import v2_verdict
        return v2_verdict.inputs_from_result(res)
    except Exception:
        return {"V2_MED": None, "V2_FLAGS": ""}


def matchup_score(side: pd.Series, rank: pd.Series, n_teams: pd.Series) -> pd.Series:
    """0-100: how much the opponent's rank vs the position helps this side (rank 1 = softest helps Overs). Missing rank -> 50."""
    r, n = pd.to_numeric(rank, errors="coerce"), pd.to_numeric(n_teams, errors="coerce")
    soft = (n - r) / (n - 1.0)                                  # 1 at rank 1 (softest), 0 at rank N (toughest)
    val = np.where(side.astype(str).str.lower() == "under", 1.0 - soft, soft)
    ok = r.notna() & n.notna() & (n > 1)
    return pd.Series(np.where(ok, 100.0 * np.clip(val, 0.0, 1.0), 50.0), index=side.index, dtype=float)


def _decimal(odds: pd.Series) -> pd.Series:
    o = pd.to_numeric(odds, errors="coerce")
    return pd.Series(np.where(o > 0, 1.0 + o / 100.0, 1.0 + 100.0 / -o), index=odds.index).where(o.abs() >= 100)


def rank_picks(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, min_edge: float = 0.0,
               w_blend: Optional[float] = None) -> pd.DataFrame:
    """Score and sort candidate rows (see module docstring). Returns ROW_COLS plus BLEND_%, MODEL, MATCHUP, SCORE, BOTH.
    With `w_blend` the edge, EV and BOTH use the market-blended chance; otherwise BLEND_% equals the model chance."""
    import prop_review as cal
    extra = ["BLEND_%", "MODEL", "MATCHUP", "SCORE", "BOTH", "SHARP", "RANK", "PIN_AGREE", "LINE_GAP", "GAP_FAVORS", "GAP_MATCH", "VERDICT",
             "V2_SIDE", "V2_EV", "V2_PASS", "V2_FAIL", "V2"]
    d = pd.DataFrame(list(rows))
    if d.empty:
        return pd.DataFrame(columns=ROW_COLS + extra)
    for c in ROW_COLS:
        if c not in d.columns:
            d[c] = np.nan
    pmod, pmkt = pd.to_numeric(d["P_MODEL"], errors="coerce"), pd.to_numeric(d["P_MARKET"], errors="coerce")
    if w_blend is None:
        d["BLEND_%"] = pmod
    else:
        d["BLEND_%"] = cal.blend(pmod.to_numpy(), pmkt.to_numpy(), float(w_blend))
        d["EDGE_PP"] = d["BLEND_%"] - pmkt
        d["EV_%"] = (d["BLEND_%"] / 100.0 * _decimal(d["ODDS"]) - 1.0) * 100.0
    edge = pd.to_numeric(d["EDGE_PP"], errors="coerce")
    d = d[edge.notna() & (edge >= float(min_edge))].copy()
    if d.empty:
        return pd.DataFrame(columns=ROW_COLS + extra)
    w = float(np.clip(w_model, 0.0, 1.0))
    e, ev = pd.to_numeric(d["EDGE_PP"], errors="coerce"), pd.to_numeric(d["EV_%"], errors="coerce")
    d["MODEL"] = 100.0 * np.clip(ev.fillna(0.0) / EV_CAP, 0.0, 1.0)
    d["MATCHUP"] = matchup_score(d["SIDE"], d["OPP_RANK"], d["N_TEAMS"])
    d["SCORE"] = w * d["MODEL"] + (1.0 - w) * d["MATCHUP"]
    model_ok = (ev > 0) & ((e >= BOTH_EDGE) if w_blend is None else (e > 0))
    has_rank = pd.to_numeric(d["OPP_RANK"], errors="coerce").notna()
    d["BOTH"] = model_ok & (d["MATCHUP"] >= BOTH_MATCHUP) & has_rank
    d["SHARP"] = (pd.to_numeric(d["SIX"], errors="coerce") >= SHARP_SIX) & (d["MATCHUP"] >= BOTH_MATCHUP) & has_rank
    d["PIN_AGREE"] = d["PIN"].astype(str) == "Agrees"
    d["LINE_GAP"] = pd.to_numeric(d["PIN_LINE"], errors="coerce") - pd.to_numeric(d["LINE"], errors="coerce")
    big = d["LINE_GAP"].abs() >= GAP_MIN_LINE
    d["GAP_FAVORS"] = np.where(big & (d["LINE_GAP"] > 0), "Over", np.where(big & (d["LINE_GAP"] < 0), "Under", ""))
    d["GAP_MATCH"] = (d["GAP_FAVORS"] != "") & (d["GAP_FAVORS"] == d["SIDE"].astype(str))
    d = d.sort_values(["SCORE", "EV_%"], ascending=[False, False]).reset_index(drop=True)
    d["RANK"] = np.arange(1, len(d) + 1)
    import verdict
    cal_ev = pd.Series(verdict.calibrated_ev(d["P_MODEL"], d["P_MARKET"], d["ODDS"], w_blend), index=d.index)  # never the raw model
    d["VERDICT"] = verdict.column(d["SIDE"], d["ODDS"], d["PIN"], d["PIN_GAP"], cal_ev, d["STAT"],
                                  model_edge=pd.to_numeric(d["P_MODEL"], errors="coerce") - pd.to_numeric(d["P_MARKET"], errors="coerce"),
                                  volume_p_over=pd.to_numeric(d["VOL_P_OVER"], errors="coerce"))
    d["TAGS"] = verdict.tags_column(d["SIDE"], d["ODDS"], pd.to_numeric(d["VOL_P_OVER"], errors="coerce"),
                                    pd.to_numeric(d["CONS_GAP"], errors="coerce") if "CONS_GAP" in d else None)
    d = d.join(_v2_columns(d))
    return d[ROW_COLS + extra]


def _v2_columns(d: pd.DataFrame) -> pd.DataFrame:
    """🧪 v2 gate columns (tracking only). Rows from an older scan lack both prices: their v2 cell says so."""
    blank = pd.DataFrame({"V2_SIDE": "", "V2_EV": np.nan, "V2_PASS": False, "V2_FAIL": "", "V2": ""}, index=d.index)
    try:
        import v2_verdict
    except ImportError:
        return blank
    out = v2_verdict.assess(d)
    stale = pd.to_numeric(d["OVER_ODDS"], errors="coerce").isna() | pd.to_numeric(d["UNDER_ODDS"], errors="coerce").isna()
    out.loc[stale, ["V2_SIDE", "V2_FAIL"]] = ""
    out.loc[stale, "V2_PASS"] = False
    out.loc[stale, "V2"] = "🧪 rescan"
    return out


def v2_passes(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """🧪 Every prop that passes all v2 gates, shown on the v2 side (SIDE / ODDS switched to it), highest v2 EV first."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty:
        return r
    r = r[r["V2_PASS"].astype(bool)].copy()
    r["SIDE"] = r["V2_SIDE"]
    r["ODDS"] = np.where(r["V2_SIDE"] == "Over", r["OVER_ODDS"], r["UNDER_ODDS"])
    return r.sort_values(["V2_EV", "SCORE"], ascending=[False, False]).reset_index(drop=True)


def sharp_picks(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """Every 5/6 or 6/6 prop with a top-third matchup for its side (no minimum edge), sorted by SIX, then SCORE."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty:
        return r
    s = r[r["SHARP"]].copy()
    s["_SIX"] = pd.to_numeric(s["SIX"], errors="coerce")
    return s.sort_values(["_SIX", "SCORE"], ascending=[False, False]).drop(columns="_SIX").reset_index(drop=True)


def pinnacle_agrees(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """Every prop Pinnacle flags 'Agrees' for its side (no minimum edge), smallest Pinnacle-vs-DraftKings gap first (the
    small-gap agrees picks are the ones that won), then SCORE."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty:
        return r
    r = r[r["PIN_AGREE"]].assign(_G=lambda x: pd.to_numeric(x["PIN_GAP"], errors="coerce").abs())
    return r.sort_values(["_G", "SCORE"], ascending=[True, False], na_position="last").drop(columns="_G").reset_index(drop=True)


def plus_money(view_rows: pd.DataFrame) -> pd.Series:
    """True for picks priced +100 or longer."""
    return pd.to_numeric(view_rows["ODDS"], errors="coerce") >= 100



def plus_value(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """Ranked sides at +100 or longer whose DraftKings price beats Pinnacle's no-vig price by PLUS_VALUE_EV%+, best value first.
    Tracking view: PIN_EV = 100 * (Pinnacle no-vig chance * DraftKings decimal odds - 1)."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty or "PIN_EV" not in r.columns:
        return r.iloc[0:0] if not r.empty else r
    ev = pd.to_numeric(r["PIN_EV"], errors="coerce")
    keep = plus_money(r) & (ev >= PLUS_VALUE_EV)
    r = r[keep].assign(_E=ev[keep])
    return r.sort_values(["_E", "SCORE"], ascending=[False, False]).drop(columns="_E").reset_index(drop=True)


def injury_new(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """Props whose team has a regular newly out since your first scan today (injury_watch.py), biggest projection effect first."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty or "INJ_NEW" not in r.columns:
        return r.iloc[0:0] if not r.empty else r
    keep = r["INJ_NEW"].fillna("").astype(str).str.strip().replace("nan", "") != ""
    r = r[keep].assign(_E=pd.to_numeric(r.loc[keep, "INJ_EFF"], errors="coerce").abs())
    return r.sort_values(["_E", "SCORE"], ascending=[False, False]).drop(columns="_E").reset_index(drop=True)


def line_differs(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """Every prop whose Pinnacle line is GAP_MIN_LINE+ away from DraftKings', biggest gap first (ties: the gap favors the ranked side)."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty:
        return r
    r = r[r["GAP_FAVORS"] != ""].assign(_A=lambda x: x["LINE_GAP"].abs())
    return r.sort_values(["_A", "GAP_MATCH", "SCORE"], ascending=[False, False, False]).drop(columns="_A").reset_index(drop=True)


def consensus_unders(rows: Sequence[Mapping[str, Any]], w_model: float = DEFAULT_WEIGHT, w_blend: Optional[float] = None) -> pd.DataFrame:
    """🤝 Unders scoring 5/6+ that the other books ALSO favor by CONS_GAP_MIN..CONS_GAP_MAX points, priced -160 or better; cheapest
    (highest EV_%) first. In your scans (to Dec 13) consensus-favored Unders with a 1-5 point gap went 269-203, about +4% (not proven)."""
    r = rank_picks(rows, w_model, -1e9, w_blend)
    if r.empty:
        return r
    gap = pd.to_numeric(r["CONS_GAP"], errors="coerce")
    keep = (r["SIDE"].astype(str).eq("Under") & (pd.to_numeric(r["SIX"], errors="coerce") >= 5)
            & gap.between(CONS_GAP_MIN, CONS_GAP_MAX) & (pd.to_numeric(r["CONS_N"], errors="coerce") >= 2)
            & (pd.to_numeric(r["ODDS"], errors="coerce") >= CONS_MAX_FAV))
    return r[keep].sort_values(["EV_%", "SCORE"], ascending=[False, False]).reset_index(drop=True)


def cap_per_game(ranked: pd.DataFrame, per_game: int) -> pd.DataFrame:
    """Keep at most `per_game` picks from each game, in ranked order (0 = no limit)."""
    if ranked.empty or int(per_game) <= 0:
        return ranked
    return ranked[ranked.groupby("GAME", sort=False).cumcount() < int(per_game)].reset_index(drop=True)


def consensus_text(d: pd.DataFrame) -> pd.Series:
    """'Agrees · 7 books · +1.8 pts' from CONS / CONS_N / CONS_GAP ('' when no books were fetched). Tracking only, not in the verdict."""
    flag = d["CONS"].fillna("").astype(str) if "CONS" in d.columns else pd.Series("", index=d.index)
    n = pd.to_numeric(d["CONS_N"], errors="coerce") if "CONS_N" in d.columns else pd.Series(np.nan, index=d.index)
    gap = pd.to_numeric(d["CONS_GAP"], errors="coerce") if "CONS_GAP" in d.columns else pd.Series(np.nan, index=d.index)
    books = np.where(n.fillna(0) > 0, " · " + n.fillna(0).astype(int).astype(str) + " books", "")
    pts = np.where(gap.notna(), gap.map(lambda x: f" · {x:+.1f} pts" if pd.notna(x) else ""), "")
    ok = (flag != "") & (flag != "No books")
    return pd.Series(np.where(ok, flag + books + pts, ""), index=d.index, dtype=object)


def display(ranked: pd.DataFrame, top: int = 25, details: bool = False, extra: Sequence[str] = ()) -> pd.DataFrame:
    """The table shown on screen, top `top` rows: SHOW_COLS (what you decide with), any `extra` view columns
    (PIN_EDGE, PIN_VS_DK, FAVORS), plus DETAIL_COLS (the scoring parts) when `details`. A TRACK column (STRONG tracker) goes right
    after VERDICT when any row has one."""
    track = "TRACK" in ranked.columns and ranked["TRACK"].fillna("").astype(str).str.len().gt(0).any()
    cols = SHOW_COLS[:2] + (["TRACK"] if track else []) + SHOW_COLS[2:] + list(extra) + (DETAIL_COLS if details else [])
    d = ranked.head(int(top))
    if d.empty:
        return pd.DataFrame(columns=cols)
    rk, n = pd.to_numeric(d["OPP_RANK"], errors="coerce"), pd.to_numeric(d["N_TEAMS"], errors="coerce")
    tough = defense_tags.tough_rank(rk, n)                     # shown with #1 = the toughest defense
    note = d["RANK_NOTE"].fillna("").astype(str) if "RANK_NOTE" in d else pd.Series("", index=d.index)
    vs = np.where(tough.notna(), d["OPP"].astype(str) + " #" + tough.fillna(0).astype(int).astype(str) + " of " + n.fillna(0).astype(int).astype(str),
                  np.where(note.str.len() > 0, "no rank: " + note, "no rank"))
    deftag = defense_tags.tags(d["SIDE"].astype(str), rk, n, d["STAT"])
    return pd.DataFrame({
        "PICK": d["PLAYER"].astype(str) + " " + d["SIDE"].astype(str) + " " + d["LINE"].map(lambda x: f"{x:g}") + " " + d["STAT"].astype(str),
        "VERDICT": d["VERDICT"] if "VERDICT" in d else "",
        "V2": d["V2"].fillna("").astype(str) if "V2" in d else "",
        "V2_EV": pd.to_numeric(d.get("V2_EV", pd.Series(np.nan, index=d.index)), errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:+.1f}%"),
        "TAGS": d["TAGS"].fillna("").astype(str) if "TAGS" in d else "",
        "TRACK": d["TRACK"].fillna("").astype(str) if "TRACK" in d else "",
        "POS": d["POS"], "GAME": d["GAME"], "ODDS": d["ODDS"].map(lambda x: "" if pd.isna(x) else f"{int(x):+d}"),
        "MODEL_%": d["P_MODEL"].round(1), "MARKET_%": d["P_MARKET"].round(1),
        "BLEND_%": pd.to_numeric(d["BLEND_%"], errors="coerce").round(1) if "BLEND_%" in d else d["P_MODEL"].round(1), "EDGE_PP": d["EDGE_PP"].round(1), "EV_%": d["EV_%"].round(1),
        "OPP_VS_POS": vs, "DEF_TAG": deftag, "MODEL": d["MODEL"].round(0), "MATCHUP": d["MATCHUP"].round(0), "SCORE": d["SCORE"].round(1),
        "BOTH": d["BOTH"].map({True: "✓", False: ""}), "SIX": d["SIX"].map(lambda x: "" if x is None or pd.isna(x) else f"{int(x)}/6"),
        "PIN": [f"{p} ⚠️ big gap: check news" if pd.notna(gp) and abs(gp) > BIG_GAP_PP else p
                for p, gp in zip(d["PIN"], pd.to_numeric(d.get("PIN_GAP", pd.Series(np.nan, index=d.index)), errors="coerce"))],
        "CONSENSUS": consensus_text(d),
        "INJURY": d["INJ"].fillna("").astype(str).replace("nan", "") if "INJ" in d.columns else "",
        "PIN_EDGE": pd.to_numeric(d.get("PIN_GAP", pd.Series(np.nan, index=d.index)), errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:+.1f} pts"),
        "INJ_EFFECT": pd.to_numeric(d.get("INJ_EFF", pd.Series(np.nan, index=d.index)), errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:+.1f}% proj"),
        "PIN_EV": pd.to_numeric(d.get("PIN_EV", pd.Series(np.nan, index=d.index)), errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:+.1f}%"),
        "PIN_VS_DK": [("" if pd.isna(p) else f"{p:g} vs {l:g}") for p, l in zip(pd.to_numeric(d.get("PIN_LINE", pd.Series(np.nan, index=d.index)), errors="coerce"), d["LINE"])],
        "FAVORS": [(f"{f} ✓" if m else f) for f, m in zip(d.get("GAP_FAVORS", pd.Series("", index=d.index)), d.get("GAP_MATCH", pd.Series(False, index=d.index)))]},
        columns=cols).reset_index(drop=True)


def due(last_ts: Optional[float], minutes: float, now: Optional[float] = None) -> bool:
    """True when a timed refresh should run: the timer is on and the last scan is older than `minutes` (or never ran)."""
    if not minutes or minutes <= 0:
        return False
    now = time.time() if now is None else now
    return last_ts is None or (now - float(last_ts)) >= float(minutes) * 60.0


def credit_estimate(n_games: int, n_stats: int) -> int:
    """Odds API credits one full refresh costs: one per (game, stat) board that is not already cached."""
    return int(max(n_games, 0)) * int(max(n_stats, 0))


def scan(games: pd.DataFrame, stats: Sequence[str], fetch_board: Callable[[Mapping[str, Any], str], pd.DataFrame],
         evaluate: Callable[[Mapping[str, Any], str, str, float, float, float], Optional[Dict[str, Any]]],
         cache: Dict[Any, Any], progress: Any = None) -> Dict[str, Any]:
    """Evaluate every (game, stat, player). `cache` keeps rows of props whose line and prices have not changed, so a refresh only re-runs what moved.

    Returns {"rows": [...], "errors": [...], "evaluated": n, "reused": n}.
    """
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    evaluated = reused = 0
    jobs = [(g, s) for _, g in games.iterrows() for s in stats]
    for k, (g, stat) in enumerate(jobs):
        if progress is not None:
            progress.progress(k / max(len(jobs), 1), text=f"{g.get('label', '')}: {stat} ({k + 1}/{len(jobs)})")
        try:
            board = fetch_board(g, stat)
        except Exception as e:                      # one failed board must not stop the slate
            errors.append(f"{g.get('label', '')} / {stat}: {str(e)[:90]}")
            continue
        if board is None or board.empty:
            continue
        for _, r in board.iterrows():
            if pd.isna(r.get("Line")) or pd.isna(r.get("Over")) or pd.isna(r.get("Under")):
                continue
            key = (str(g.get("id")), str(stat), str(r["Player"]), float(r["Line"]), float(r["Over"]), float(r["Under"]))
            if key in cache:
                reused += 1
                row = cache[key]
            else:
                try:
                    row = evaluate(g, stat, str(r["Player"]), float(r["Line"]), float(r["Over"]), float(r["Under"]))
                except Exception:
                    row = None
                cache[key] = row
                evaluated += 1
            if row:
                rows.append({**row, "EVENT_ID": str(g.get("id", ""))})
    if progress is not None:
        progress.progress(1.0, text="Scan complete")
    return {"rows": rows, "errors": errors, "evaluated": evaluated, "reused": reused}


def started(games: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> pd.Series:
    """True for games already under way (their DraftKings lines are live, which the model and the verdict aren't built for)."""
    col = "commence" if "commence" in games else "commence_time" if "commence_time" in games else None
    if col is None or games.empty:
        return pd.Series(False, index=games.index, dtype=bool)
    t = pd.to_datetime(games[col], utc=True, errors="coerce")
    return (t <= (now or pd.Timestamp.now(tz="UTC"))).fillna(False).astype(bool)


def default_games(games: pd.DataFrame) -> List[str]:
    """Labels of the not-yet-started games on the earliest day in the list (tonight's NBA slate / the next NFL game day)."""
    if games is None or games.empty:
        return []
    games = games[~started(games)]
    if games.empty:
        return []
    days = games["day"].astype(str)
    known = days[days != ""]
    return games["label"].tolist() if known.empty else games.loc[days == known.min(), "label"].tolist()


def selected_row(event: Any) -> Optional[int]:
    """Index of the row picked in a st.dataframe selection event (None if nothing is selected)."""
    sel = getattr(event, "selection", None)
    if sel is None and isinstance(event, Mapping):
        sel = event.get("selection")
    rows = getattr(sel, "rows", None)
    if rows is None and isinstance(sel, Mapping):
        rows = sel.get("rows")
    return int(rows[0]) if rows else None


def _clickable_table(st: Any, shown: pd.DataFrame, ranked: pd.DataFrame, open_pick: Callable[[Mapping[str, Any]], str]) -> None:
    """The picks table with single-row selection: picking a row loads it into the Evaluate tab (once per pick)."""
    import zlib
    ss = st.session_state
    key = "bp_table_" + str(zlib.crc32("|".join(shown["PICK"]).encode()))      # new list -> fresh selection, so an old click never opens a different prop
    st.caption("👆 Click a row (the box at its left edge) to load that prop into the **⚡ Evaluate** tab, then open that tab.")
    try:
        event = st.dataframe(shown.set_index("PICK"), use_container_width=True, on_select="rerun", selection_mode="single-row", key=key)
    except TypeError:                                                          # Streamlit too old for row selection: fall back to a picker
        st.dataframe(shown.set_index("PICK"), use_container_width=True)
        pick = st.selectbox("Open a pick in the Evaluate tab", [""] + shown["PICK"].tolist(), key="bp_open_pick")
        event = {"selection": {"rows": [shown["PICK"].tolist().index(pick)] if pick else []}}
    i = selected_row(event)
    if i is None or i >= len(ranked):
        return
    token = (key, shown.iloc[i]["PICK"])
    if ss.get("bp_opened") == token:
        if ss.get("bp_open_msg"):
            st.success(ss["bp_open_msg"])
        return
    ss["bp_opened"] = token
    try:
        ss["bp_open_msg"] = open_pick(ranked.iloc[i].to_dict())
    except Exception as e:
        ss["bp_open_msg"] = ""
        st.warning(f"Couldn't load that prop: {str(e)[:120]}")
        return
    if ss["bp_open_msg"]:
        st.success(ss["bp_open_msg"])


def render(st: Any, *, stats: Sequence[str], default_stats: Sequence[str], list_games: Callable[[], pd.DataFrame],
           fetch_board: Callable[[Mapping[str, Any], str], pd.DataFrame],
           evaluate: Callable[[Mapping[str, Any], str, str, float, float, float], Optional[Dict[str, Any]]],
           keep_keys: Iterable[str] = (), after_scan: Optional[Callable[[], None]] = None,
           star: Optional[Callable[[pd.DataFrame], int]] = None, credits_note: Optional[Callable[[], str]] = None,
           blend_info: Optional[Callable[[], Mapping[str, Any]]] = None,
           open_pick: Optional[Callable[[Mapping[str, Any]], str]] = None,
           tag: Optional[Callable[[pd.DataFrame], None]] = None,
           track: Optional[Callable[[pd.DataFrame], None]] = None,
           track_labels: Optional[Callable[[pd.DataFrame], pd.Series]] = None) -> None:
    """The Best Picks tab. `keep_keys` are session-state keys the callbacks overwrite; they are restored after a scan.
    `star(rows)` favorites the given ranked rows and returns how many it starred.
    `open_pick(row)` loads a clicked row into the Evaluate form and returns a message for the user.
    `tag(rows)` saves the list right after each scan (rank, side, ✓) on the props' snapshots, so Daily results can grade it.
    `track(rows)` records every scanned prop's verdict (the STRONG tracker); `track_labels(rows)` returns each row's TRACK text."""
    ss = st.session_state
    st.markdown("One ranked list across the slate, ranked mainly by **EV** at DraftKings' price (your model blended with the market), with the "
                "opponent's rank against the player's position as the tiebreaker. ✓ in BOTH = still +EV *and* a top-third matchup.")
    if st.button("Load / reload the game list", key="bp_load") or "bp_games" not in ss:
        try:
            ss["bp_games"] = list_games()
        except Exception as e:
            ss["bp_games"] = pd.DataFrame(columns=["id", "label", "day"])
            st.error(f"Couldn't load games: {str(e)[:150]}")
    games = ss.get("bp_games")
    if games is None or games.empty:
        st.info("No upcoming games loaded. Check the Odds API key, then press Load.")
        return
    c1, c2 = st.columns(2)
    pick_stats = c1.multiselect("Stats to scan", list(stats), default=[s for s in default_stats if s in stats], key="bp_stats")
    pick_games = c2.multiselect("Games to scan", games["label"].tolist(), default=default_games(games), key="bp_games_pick")
    c3, c4, c5, c6 = st.columns(4)
    w = float(c3.slider("EV weight % (rest = matchup)", 0, 100, int(DEFAULT_WEIGHT * 100), 5, key="bp_w")) / 100.0
    use_blend = blend_info is not None and bool(st.checkbox("Respect the market (rank by the market-blended chance)", value=True, key="bp_blend",
                                                             help="Blends your model with DraftKings' no-vig price using the weight fitted from your graded props (Snapshots tab)."))
    info = blend_info() if use_blend else None
    min_edge = float(c4.number_input("Minimum edge (points)", value=MIN_EDGE_DEFAULT, step=0.5, key="bp_min_edge",
                                       help="Your chance (market-blended when Respect the market is on) minus DraftKings' no-vig chance. About 2.5 "
                                            "points is what a side needs to beat the juice at -110; still check EV_% is positive."))
    top = int(c5.number_input("Show top", min_value=5, max_value=200, value=25, step=5, key="bp_top"))
    timer_label = c6.selectbox("Auto-refresh", list(TIMER_CHOICES), key="bp_timer")
    view_name = st.radio("Show", VIEWS, horizontal=True, key="bp_view",
                         help="All ranked picks: the EV-ranked list with your limits. 5/6 & 6/6 with a matchup edge: every prop passing 5-6 checks with a "
                              "top-third defense matchup for that side. Pinnacle agrees: every prop Pinnacle rates more likely than DraftKings does. "
                              "Pinnacle line differs: every prop where Pinnacle's line is half a point or more away from DraftKings'. Plus money: DK beats "
                              "Pinnacle = +100 or longer sides priced 1%+ better than Pinnacle's fair price (tracking only, not a bet yet). The edge, top-N and "
                              "per-game limits only apply to All ranked picks.")
    filtered_view = view_name != VIEW_ALL
    hide_neg = view_name == VIEW_SHARP and bool(st.checkbox(
        "Hide negative-EV picks", value=True, key="bp_hide_neg",
        help="Hides props whose price at DraftKings is too short to profit even if the pick is right. They are still saved for grading."))
    hide_plus = bool(st.checkbox(
        "Hide plus-money picks (+100 or longer)", value=True, key="bp_hide_plus",
        help="Plus-money sides won 37% and lost 22% in your graded props (Nov 19-28), on nearly every stat: the model is overconfident on "
             "longshots. Hidden picks are still saved for grading."))
    import verdict
    cap = verdict.gap_cap()                  # NBA 2.5; NFL None (big gaps didn't lose there): no box
    hide_big = view_name == VIEW_PIN and cap is not None and bool(st.checkbox(
        f"Hide Pinnacle gaps over {cap:g} pts", value=True, key="bp_hide_big",
        help="In your graded props, agrees picks with gaps over 2.5 points lost money (usually news, a stale line or a rough line conversion), "
             "while gaps of 2.5 or less won 62%. Hidden picks are still saved; Daily results → 'Pinnacle agrees, gap over 2.5' shows how they do."))
    c7, c8 = st.columns(2)
    per_game = int(c7.number_input("Max picks per game (0 = no limit)", min_value=0, max_value=20, value=DEFAULT_PER_GAME, step=1, key="bp_per_game",
                                   help="Props from the same game tend to win or lose together, so a list full of one game is riskier than it looks."))
    details = bool(c8.checkbox("Show scoring details (model %, market %, MODEL / MATCHUP / SCORE)", value=False, key="bp_details"))
    minutes = TIMER_CHOICES.get(timer_label, 0)
    sel = games[games["label"].isin(pick_games or [])]
    live = started(sel)
    if live.any():
        st.caption(f"⏭️ {int(live.sum())} selected game(s) already started: skipped, since their lines are live and the verdicts are "
                   "built for pregame bets.")
        sel = sel[~live]
    cost = credit_estimate(len(sel), len(pick_stats or []))
    st.caption(f"A full refresh pulls up to {cost} boards = up to **{cost} Odds API credits** (boards pulled in the last 10 minutes are reused for free). "
               "Auto-refresh runs only while this app is open in your browser." + (f" {credits_note()}" if credits_note else ""))
    manual = st.button("🔄 Refresh now", key="bp_refresh")
    timed = due(ss.get("bp_time"), minutes) and bool(len(sel)) and bool(pick_stats)
    just_scanned = False
    if (manual or timed) and len(sel) and pick_stats:
        just_scanned = True
        saved = {k: ss[k] for k in keep_keys if k in ss}
        missing = [k for k in keep_keys if k not in ss]
        bar = st.progress(0.0, text="Starting scan...")
        try:
            out = scan(sel, list(pick_stats), fetch_board, evaluate, ss.setdefault("bp_cache", {}), bar)
        finally:
            for k in missing:
                ss.pop(k, None)
            ss.update(saved)
            ss["bp_time"] = time.time()                 # also after a failure, so the timer never loops on an error
        ss["bp_rows"], ss["bp_errors"] = out["rows"], out["errors"]
        ss["bp_note"] = f"{out['evaluated']} props evaluated, {out['reused']} unchanged props reused."
        if after_scan:
            after_scan()
    elif manual:
        st.warning("Pick at least one stat and one game.")
    rows = ss.get("bp_rows")
    if rows is None:
        st.info("Press **Refresh now** to build the list. The first scan loads every player's game log, so it can take a few minutes.")
    else:
        wb = None if info is None else float(info["w"])
        ranked = cap_per_game(rank_picks(rows, w, min_edge, wb), per_game)
        sharp, agrees, gaps = sharp_picks(rows, w, wb), pinnacle_agrees(rows, w, wb), line_differs(rows, w, wb)
        plusv = plus_value(rows, w, wb)
        injv = injury_new(rows, w, wb)
        consv = cap_per_game(consensus_unders(rows, w, wb), per_game)
        v2v = cap_per_game(v2_passes(rows, w, wb), per_game)
        if just_scanned and track is not None:
            try:                                  # every scanned prop, not just the shown ones, so a pick that drops out is seen
                track(rank_picks(rows, w, -1e9, wb))
            except Exception as e:
                st.caption(f"Couldn't update the STRONG tracker ({str(e)[:80]}).")
        if just_scanned and tag is not None:
            listed = pd.concat([ranked.head(top), sharp, agrees, gaps, plusv, injv, consv], ignore_index=True).drop_duplicates(["PLAYER", "STAT", "LINE", "GAME"], keep="first")
            try:
                tag(listed)
            except Exception as e:
                st.caption(f"Couldn't save this list for grading ({str(e)[:80]}).")
        n_hidden = 0
        view_rows = {VIEW_SHARP: sharp, VIEW_PIN: agrees, VIEW_GAP: gaps, VIEW_PLUS: plusv, VIEW_INJ: injv, VIEW_CONS: consv, VIEW_V2: v2v}.get(view_name)
        n_big = n_plus = 0
        if hide_plus and view_rows is None:
            plus = plus_money(ranked)
            n_plus = int(plus.sum())
            ranked = ranked[~plus].reset_index(drop=True)
        if view_rows is not None and hide_plus and view_name not in (VIEW_PLUS, VIEW_INJ, VIEW_CONS, VIEW_V2):
            plus = plus_money(view_rows)
            n_plus = int(plus.sum())
            view_rows = view_rows[~plus].reset_index(drop=True)
        if view_rows is not None:
            ev_ok = (pd.to_numeric(view_rows["EV_%"], errors="coerce") > 0) | (view_name == VIEW_V2)   # v2 has its own price gate
            n_hidden = int((~ev_ok).sum()) if hide_neg else 0
            ranked = view_rows[ev_ok].reset_index(drop=True) if hide_neg else view_rows
            if hide_big and view_name != VIEW_V2:
                big = pd.to_numeric(ranked["PIN_GAP"], errors="coerce").abs() > cap
                n_big = int(big.sum())
                ranked = ranked[~big].reset_index(drop=True)
            top = max(len(ranked), 1)
        what = {VIEW_SHARP: "are 5/6 or 6/6 with a top-third matchup", VIEW_PIN: "have Pinnacle agreeing with their side",
                VIEW_GAP: "have a Pinnacle line half a point or more from DraftKings'",
                VIEW_PLUS: f"are plus money with DraftKings paying {PLUS_VALUE_EV:g}%+ more than Pinnacle's fair price",
                VIEW_INJ: "have a teammate (a regular) newly ruled out since your first scan today",
                VIEW_CONS: f"are 5/6+ Unders that the other books also favor by {CONS_GAP_MIN:g} to {CONS_GAP_MAX:g} points, at -160 or better",
                VIEW_V2: "pass every 🧪 v2 gate"}.get(view_name, "")
        if view_name == VIEW_V2:
            st.info("🧪 v2 (tracking only until the Dec 29 review). A prop is listed when the other books' fair price makes DraftKings' "
                    "side worth 0%+ for an Under or +3%+ for an Over (+3% either side for combos), the price is -160 or better, his shrunk "
                    "median isn't on the other side of the line, and his minutes aren't in doubt (role change, injury tag; shaky minutes or "
                    "blowout risk block Overs). ⚡ = a teammate newly out. The side shown is v2's side, which can differ from the "
                    "VERDICT column. Needs consensus books in the scan. Every scanned prop's v2 result is saved in snapshots.")
        if view_name == VIEW_CONS:
            st.info("🤝 Your best-supported Unders: the checklist (5/6+) and the rest of the market (FanDuel, BetMGM, Caesars, Pinnacle ...) both "
                    "lean Under, by a modest 1-5 points. In your scans this group went 269-203, about +4%: promising, not proven. ¼ unit, max "
                    "2 per game, check news. Graded in Snapshots → '🤝 Consensus Unders'.")
        if view_name == VIEW_INJ:
            st.info("🚑 Tracking only. When a regular is ruled out after your first scan, the model re-prices his teammates (more minutes / "
                    "usage); this lists them so you can check whether DraftKings has caught up. Bet only if the VERDICT still says BET / STRONG. "
                    "Graded in Snapshots → Daily results → '🚑 Teammate newly out'.")
        if view_name == VIEW_PLUS:
            st.warning("📊 Tracking only, not a bet yet. Plus-money props lost about 15% in your NBA history; only this slice (DraftKings beating "
                       "Pinnacle) was positive, on 29 picks. They're saved and graded automatically: check Snapshots → Daily results → "
                       "'Plus money + DraftKings beats Pinnacle' after 100+ picks. The VERDICT column still says FADE because the bet rules "
                       "haven't changed.")
        if info is not None:
            import prop_review as cal
            st.caption(f"Edges and EV use the market-blended chance: {cal.weight_note(info)}. BOTH ✓ = still +EV after the blend and a top-third matchup.")
        age = int((time.time() - float(ss.get("bp_time", time.time()))) // 60)
        st.caption(f"Last scan {age} min ago. {ss.get('bp_note', '')} "
                   + (f"{len(ranked) + n_hidden + n_big + n_plus} of {len(rows)} props {what}"
                      + (f"; {n_hidden} with negative EV hidden" if n_hidden else "")
                      + (f"; {n_big} with a Pinnacle gap over {BIG_GAP_PP:g} pts hidden" if n_big else "")
                      + (f"; {n_plus} plus-money hidden" if n_plus else "") + "." if filtered_view
                      else f"{len(ranked) + n_plus} of {len(rows)} props clear the minimum edge" + (f"; {n_plus} plus-money hidden." if n_plus else ".")))
        for e in (ss.get("bp_errors") or [])[:5]:
            st.warning(e)
        if ranked.empty:
            st.info((f"All {n_hidden + n_big + n_plus} props that {what} are hidden (negative EV, plus money or a Pinnacle gap over {BIG_GAP_PP:g} pts). "
                     "Untick the Hide boxes to see them." if n_hidden + n_big + n_plus else
                     f"No prop {what.replace('are ', 'is ', 1).replace('have ', 'has ', 1)} right now. Scan more stats or games (Pinnacle views need "
                     "Pinnacle's prices, which come with each board), or switch to All ranked picks.")
                    if filtered_view else "No prop clears the minimum edge right now. Lower it to see more.")
        else:
            extra = {VIEW_PIN: ("PIN_EDGE",), VIEW_GAP: ("PIN_VS_DK", "FAVORS"), VIEW_PLUS: ("PIN_EV", "PIN_EDGE"), VIEW_INJ: ("INJ_EFFECT",),
                     VIEW_V2: ("V2_EV",)}.get(view_name, ())
            if track_labels is not None:
                try:
                    ranked = ranked.assign(TRACK=track_labels(ranked).to_numpy())
                except Exception:
                    pass
            shown = display(ranked, top, details, extra)
            if open_pick is None:
                st.dataframe(shown.set_index("PICK"), use_container_width=True)
            else:
                _clickable_table(st, shown, ranked.head(top), open_pick)
            st.caption("VERDICT: ⛔ SKIP = every Over (DraftKings prices Overs about 10% against you) or an Under worse than -160. "
                       "🟡 UNDER = the cheapest side (about -2% per bet): an entertainment bet at 1/4 unit, not an edge. The one positive-EV "
                       "play is a BOOSTED parlay of Unders from different games (Parlay tab).")
            if star is not None:
                picks = st.multiselect("⭐ Favorite picks for the Parlay tab", shown["PICK"].tolist(), key="bp_star_pick")
                s1, s2 = st.columns(2)
                chosen: Optional[pd.DataFrame] = None
                if s1.button("⭐ Favorite selected", key="bp_star") and picks:
                    chosen = ranked.head(top)[shown["PICK"].isin(picks).values]
                if s2.button("⭐ Favorite every ✓ BOTH pick shown", key="bp_star_both"):
                    chosen = ranked.head(top)[ranked.head(top)["BOTH"]]
                if chosen is not None:
                    n = star(chosen) if len(chosen) else 0
                    (st.success if n else st.warning)(f"{n} pick(s) starred: they are now in the Parlay tab." if n else "Nothing to star.")
    st.caption("Limits: the list is only as good as your model, even blended. The position rank is context the model does not use directly and "
               "hasn't been shown to predict results on its own, which is why it only breaks ties by default. Each scan's list is saved, so "
               "Snapshots -> Daily results can show how the top 10 and the ✓ BOTH picks actually did. Check the price on DraftKings before betting.")
    if minutes and hasattr(st, "fragment"):
        @st.fragment(run_every=60)
        def _tick() -> None:
            if due(st.session_state.get("bp_time"), minutes):
                st.rerun()
        try:
            _tick()
        except Exception:
            pass
    elif minutes:
        st.caption("This Streamlit version has no timer support, so auto-refresh is off: use Refresh now.")
