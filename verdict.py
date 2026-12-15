"""
One plain verdict per prop, from the rule your graded props support.

DEC 14 UPDATE (both sports): MODE = "cost". Every edge test failed (model, Pinnacle gaps, game-log signals, new absences,
stale lines), but one pattern held on thousands of bets: DraftKings prices OVERS far worse than UNDERS
(NBA Points, 2,303 bets a side: Overs -10.3%, Unders -1.4%; all graded NBA Unders about -2%; NFL Overs -8%, Unders -4%).
No price band or Pinnacle filter picked winning Unders (Pinnacle "+EV" Unders did worst, -7.6% on 788). So the verdict
now only says what a bet is expected to COST:
    ⛔ SKIP      every Over / Yes (about -10%), and Unders worse than MAX_FAV (your -160 rule)
    🟡 UNDER     any other Under: about -2% expected, an entertainment bet at 1/4 unit, not an edge
The positive-EV play is a BOOSTED multi-game parlay of Unders (parlay.boost_ev). MODE = "pinnacle" restores the old rule.

DEC 11 UPDATE (NBA): the raw model edge is not an edge. A point-in-time backtest (1,771 props, Oct 20-Nov 4) and the live
snapshots (6,756 props) both fit a model weight of ~0-5% in the market blend (log-loss: market 0.686-0.690, raw model
0.707-0.716), and the old 5-15 point STRONG band lost 19.5% in the backtest. Pinnacle agreeing alone also lost (46-53% won vs
54-55% needed, 1,332 historical picks). So in NBA:
    STRONG BET  Pinnacle agrees, gap <= RULE_GAP, minus odds, AND the CALIBRATED EV is positive:
                calibrated chance = blend(model, market, BLEND_W) (prop_review.blend, logit-space),
                calibrated EV % = 100 * (calibrated chance * decimal odds - 1).
    PASS        Pinnacle agrees but the calibrated EV is not positive: tracking only (there is no plain NBA BET any more).
BLEND_W is the fitted model weight; the app sets it from the graded snapshots, so STRONGs return on their own if the model
ever earns weight. Older notes below describe the Nov 19-28 rule this replaced.

Evidence (3,119 graded NBA props, Nov 19-28 2026): the model alone lost ~6% and DraftKings' price beat it on every stat, but
picks where Pinnacle agreed with the side shown by 2.5 points or less, at minus odds, won 62% (+10% ROI, in both halves).
Plus money lost 22%; Pinnacle "Disagrees" lost 10%, "Flat" 12%; agrees gaps over 2.5 lost money.

    BET         Pinnacle agrees with the side, gap <= RULE_GAP points, minus odds
    STRONG BET  NBA: BET, and the model leans the same way by 5-15 points over DraftKings' fair price (72%, +28% in both halves);
                NFL: BET, and the market-blended EV is also positive
    (NBA: a BET whose model edge is over 15 points becomes PASS: those lost money, the model usually missing news)
    FADE        the evidence says this kind of pick loses: Pinnacle disagrees or is flat, plus money, or a gap over RULE_GAP.
                Fade = don't bet it. It does NOT mean bet the other side (that loses to the juice too).
    PASS        not enough to judge: no Pinnacle price for this prop
    LEAN        NFL only: Pinnacle agrees at minus odds, but the rule hasn't held there yet (won one week, lost the next).
NFL: only "Pinnacle disagrees" fades (it lost both weeks); everything else is LEAN or PASS until a pattern holds. See RULES.
"""
from __future__ import annotations

from typing import List, Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

RULE_GAP = 2.5
BLEND_W = 0.05                    # model weight in the market blend (Dec 11 fit: 0.05 live, 0.00 backtest); the app updates it
BET, STRONG, FADE, PASS, LEAN = "✅ BET", "⭐ STRONG BET", "🚫 FADE", "⏸️ PASS", "🟡 LEAN"
SKIP, UNDER, OBSERVE = "⛔ SKIP", "🟡 UNDER", "👀 OBSERVE"
MODE = "observe"                  # "observe" (Dec 15 default: no blocks, rules as TAGS), "cost" (Strict, Dec 14) or "pinnacle" (older rule)
MODE_CHOICES: Dict[str, str] = {"👀 Observe: nothing blocked, rules shown as tags": "observe",
                                "🛡️ Strict: rules block bets (Overs, -160, high 3PA)": "cost"}
CONS_TAG_MIN, CONS_TAG_MAX = 1.0, 5.0
MAX_FAV = -160.0                  # your price rule: no Under worse than this
COST = {"NBA": {"Over": "-10%", "Under": "-2%"}, "NFL": {"Over": "-8%", "Under": "-4%"}}
VOL_SKIP_P = 45.0                 # 3PM Unders: skip when recent attempts x 3P% give the Over this % chance or more
# Per-sport rule. NBA: agrees gaps over 2.5 lost money. NFL (1,046 graded props, Nov 19-27): big agrees gaps did NOT lose
# (+7% to +17%), so no cap; receiving-yards Overs lost 20% (148 picks), even with Pinnacle agreeing (-12%), so they always fade.
RULES: Dict[str, Dict[str, Any]] = {
    # NBA model edge (model % - DraftKings no-vig %, points) inside the rule (Nov 19-28): 5-15 pts won 72% (+28%) in both halves
    # and on every stat; over 15 lost (the model is usually missing news); 5 or less was mixed.
    "NBA": {"gap": RULE_GAP, "fade": {}, "evidence": "won 62% (+10%) on Nov 19-28 but lost since (46-53% won in 1,332 historical picks)",
            "edge_band": None, "fade_plus": True, "fade_flat": True, "lean_only": False, "need_calibrated_ev": True},
    # NFL (Nov 30 update): the agrees rule won 62% on Nov 19-27 but lost 20% on Nov 29-30 (172 picks); receiving-yards Overs and
    # Pinnacle Flat flipped too, and plus money was about break-even both weeks. Only "Pinnacle disagrees" lost both weeks
    # (-12%, -15%). So NFL agrees picks are LEAN (unproven), never BET, until a pattern holds for several Sundays.
    "NFL": {"gap": None, "fade": {}, "evidence": "is unproven in NFL (it won one week and lost the next)", "edge_band": None,
            "fade_plus": False, "fade_flat": False, "lean_only": True},
}
SPORT = "NBA"                     # set by each app at startup (verdict.SPORT = "NFL" in the NFL app)


def calibrated_ev(p_model: Any, p_market: Any, odds: Any, w: Optional[float] = None) -> np.ndarray:
    """Calibrated EV % per row: blend(model, market, w) in logit space (prop_review.blend), priced at `odds` (American)."""
    pm, pk = np.asarray(pd.to_numeric(pd.Series(np.atleast_1d(p_model)), errors="coerce"), float), \
        np.asarray(pd.to_numeric(pd.Series(np.atleast_1d(p_market)), errors="coerce"), float)
    o = np.asarray(pd.to_numeric(pd.Series(np.atleast_1d(odds)), errors="coerce"), float)
    ww = BLEND_W if w is None else float(w)
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    pb = 1.0 / (1.0 + np.exp(-(ww * lg(pm / 100.0) + (1.0 - ww) * lg(pk / 100.0))))
    dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
    out = 100.0 * (pb * dec - 1.0)
    return np.where(np.isfinite(pm) & np.isfinite(pk) & (np.abs(o) >= 100), out, np.nan)


def gap_cap(sport: Optional[str] = None) -> Optional[float]:
    """The Pinnacle-gap limit for BET in this sport (None = no limit)."""
    return RULES.get(sport or SPORT, RULES["NBA"])["gap"]


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def tags(side: Any, odds: Any, volume_p_over: Any = None, cons_gap: Any = None, sport: Optional[str] = None) -> str:
    """The rules as labels (Observe mode): what Strict mode would flag, plus the other books' lean. '' when nothing applies."""
    c = COST.get(sport or SPORT, COST["NBA"])
    o, v, g = _num(odds), _num(volume_p_over), _num(cons_gap)
    out: List[str] = []
    if str(side) in ("Over", "Yes"):
        out.append(f"⛔ Over ({c['Over']})")
    if o is not None and o < MAX_FAV:
        out.append(f"💸 worse than {MAX_FAV:.0f}")
    if v is not None and v >= VOL_SKIP_P and str(side) == "Under":
        out.append(f"🎯 high 3PA (Over {v:.0f}%)")
    if g is not None:
        if abs(g) > CONS_TAG_MAX:
            out.append("📰 big gap: check news")
        elif g >= CONS_TAG_MIN:
            out.append(f"🤝 books agree +{g:.1f}")
        elif g <= -CONS_TAG_MIN:
            out.append(f"⚠️ books disagree {g:.1f}")
    return " · ".join(out)


def tags_column(side: pd.Series, odds: pd.Series, volume_p_over: Optional[pd.Series] = None, cons_gap: Optional[pd.Series] = None,
                sport: Optional[str] = None) -> pd.Series:
    vols = volume_p_over if volume_p_over is not None else pd.Series(np.nan, index=side.index)
    gaps = cons_gap if cons_gap is not None else pd.Series(np.nan, index=side.index)
    return pd.Series([tags(s, o, v, g, sport) for s, o, v, g in zip(side, odds, vols, gaps)], index=side.index, dtype=object)


def observe_verdict(side: str, odds: Optional[float], sport: Optional[str] = None, volume_p_over: Optional[float] = None) -> Dict[str, str]:
    """Observe mode: no rule blocks the bet; what Strict mode would say is shown as information."""
    price = f" at {odds:+.0f}" if odds is not None else ""
    strict = cost_verdict(side, odds, sport, volume_p_over)
    t = tags(side, odds, volume_p_over, None, sport)
    return {"level": OBSERVE, "headline": f"{OBSERVE}: {side}{price} (no rule applied)",
            "why": f"Strict mode would say: {strict['headline']}." + (f" Tags: {t}." if t else "") +
                   " Everything is logged in Snapshots, so the rules can be judged on your own results before they block anything."}


def render_mode_switch(st: Any, key: str = "verdict_mode") -> str:
    """Observe / Strict switch (top of the page); sets MODE for every verdict in this run. Returns the mode."""
    global MODE
    labels = list(MODE_CHOICES)
    current = st.session_state.get(key, labels[0])
    choice = st.radio("Verdict rules", labels, index=labels.index(current) if current in labels else 0, horizontal=True, key=key,
                      help="Observe: every prop gets a plain verdict and the rules appear in the TAGS column. Strict: the rules turn "
                           "props into ⛔ SKIP.")
    MODE = MODE_CHOICES.get(choice, "observe")
    return MODE


def cost_verdict(side: str, odds: Optional[float], sport: Optional[str] = None, volume_p_over: Optional[float] = None) -> Dict[str, str]:
    """Dec 14 rule: what the bet is expected to cost (no edge is claimed). `volume_p_over` (3PM only): P(Over) in % from his last
    5 games' 3-point attempts x shrunk 3P% (shadow_models.three_volume); an Under at VOL_SKIP_P or more is skipped."""
    sp = sport or SPORT
    c = COST.get(sp, COST["NBA"])
    if str(side) in ("Over", "Yes"):
        return {"level": SKIP, "headline": f"{SKIP}: don't bet the {side}",
                "why": f"DraftKings prices Overs much worse than Unders: every {sp} Over in your graded data averaged about {c['Over']} "
                       f"per bet, vs about {c['Under']} for Unders. If you like this player, look at the Under or pass."}
    if odds is not None and odds < MAX_FAV:
        return {"level": SKIP, "headline": f"{SKIP}: price worse than {MAX_FAV:.0f}",
                "why": f"{odds:+.0f} breaks your price rule (no worse than {MAX_FAV:.0f}): too much risked for too little."}
    if volume_p_over is not None and volume_p_over >= VOL_SKIP_P:
        return {"level": SKIP, "headline": f"{SKIP}: high 3-point volume",
                "why": f"His recent 3-point attempts x his shooting % give the Over about {volume_p_over:.0f}%: a shooter taking this many "
                       f"threes clears the line too often for an Under (skip at {VOL_SKIP_P:g}%+)."}
    price = f" at {odds:+.0f}" if odds is not None else ""
    return {"level": UNDER, "headline": f"{UNDER}: {side}{price}, 1/4 unit",
            "why": f"Unders are the cheapest side at DraftKings: about {c['Under']} per bet on average, so this is an entertainment bet, "
                   "not an edge. Keep it to 1/4 unit, max 2 per game, and skip it if injury news is pending. Best use: a leg in a BOOSTED "
                   "parlay with Unders from other games."}


def verdict(side: str, odds: Any, pin_flag: Any, pin_gap: Any, blend_ev: Any = None, stat: Any = None,
            sport: Optional[str] = None, model_edge: Any = None, volume_p_over: Any = None) -> Dict[str, str]:
    """{'level', 'headline', 'why'} for betting `side` at `odds` (see module docstring and RULES for the rule).
    `model_edge` = the model's chance minus DraftKings' no-vig chance for `side`, in points (sets STRONG / PASS in NBA)."""
    o, gap, ev, edge = _num(odds), _num(pin_gap), _num(blend_ev), _num(model_edge)
    if MODE == "cost":
        return cost_verdict(side, o, sport, _num(volume_p_over))
    if MODE == "observe":
        return observe_verdict(side, o, sport, _num(volume_p_over))
    flag = str(pin_flag or "").strip()
    rule = RULES.get(sport or SPORT, RULES["NBA"])
    bad = rule["fade"].get((str(stat or "").strip().upper(), str(side)))
    if bad:
        return {"level": FADE, "headline": f"{FADE}: don't bet the {side}", "why": bad}
    if rule.get("fade_plus", True) and o is not None and o >= 100:
        return {"level": FADE, "headline": f"{FADE}: don't bet the {side}",
                "why": f"Plus money ({o:+.0f}). The model is overconfident on longshots: plus-money picks won 37% and lost 22% in your graded NBA props."}
    if flag in ("", "No Pinnacle", "nan", "None"):
        return {"level": PASS, "headline": f"{PASS}: no Pinnacle check",
                "why": "Pinnacle has no price for this prop, so there's nothing to confirm the model. The model alone has lost money; skip it "
                       "or fetch the board with Pinnacle's prices."}
    if flag == "Disagrees":
        return {"level": FADE, "headline": f"{FADE}: don't bet the {side}",
                "why": "Pinnacle (the sharpest book) rates this side less likely than DraftKings does. These lost 10% in your graded NBA props. "
                       "Don't flip to the other side either: it still has to beat the juice."}
    if flag == "Flat" and not rule.get("fade_flat", True):
        return {"level": PASS, "headline": f"{PASS}: no sharp support",
                "why": "Pinnacle prices it the same as DraftKings, so nothing confirms the model. In NFL these were mixed (lost one week, "
                       "won the next): no edge either way."}
    if flag == "Flat":
        return {"level": FADE, "headline": f"{FADE}: don't bet the {side}",
                "why": "Pinnacle prices it the same as DraftKings: no sharp support for the model's side. These lost 12% in your graded NBA props."}
    if flag != "Agrees":
        return {"level": PASS, "headline": f"{PASS}: Pinnacle's line can't be compared",
                "why": "Pinnacle's line is too far from DraftKings' to compare fairly."}
    if rule["gap"] is not None and gap is not None and abs(gap) > rule["gap"]:
        return {"level": FADE, "headline": f"{FADE}: gap too big ({abs(gap):.1f} pts)",
                "why": f"Pinnacle agrees, but by more than {rule['gap']:g} points. That's usually injury news, a stale line or a rough line "
                       "conversion, and these lost money in your graded NBA props. Check the news; if nothing explains it, skip."}
    g = f" by {abs(gap):.1f} pts" if gap is not None else ""
    if rule.get("lean_only"):
        return {"level": LEAN, "headline": f"{LEAN}: {side} at {o:+.0f} (unproven)" if o is not None else f"{LEAN}: {side} (unproven)",
                "why": f"Pinnacle agrees{g} at minus odds, but in NFL this rule won one week (+12%) and lost the next (-20%), so it's not "
                       "a proven edge. Bet small or skip; Daily results will show if it starts holding."}
    band = rule.get("edge_band")
    if band is not None and edge is not None:
        lo, hi = band
        if edge > hi:
            return {"level": PASS, "headline": f"{PASS}: model too far from the market",
                    "why": f"Pinnacle agrees, but the model is {edge:.0f} points above DraftKings' fair price. Edges over {hi:g} points "
                           "lost money even with Pinnacle agreeing: the model is usually missing news, minutes or a role change."}
        if edge > lo:
            return {"level": STRONG, "headline": f"{STRONG}: {side} at {o:+.0f}" if o is not None else f"{STRONG}: {side}",
                    "why": f"Pinnacle agrees{g} at minus odds and the model leans the same way by {edge:.0f} points: the {lo:g}-{hi:g} point "
                           "sweet spot won 72% (+28%) in your graded NBA props. Check injury news and that the DraftKings price hasn't moved."}
        return {"level": BET, "headline": f"{BET}: {side} at {o:+.0f}" if o is not None else f"{BET}: {side}",
                "why": f"Pinnacle agrees{g} at minus odds: the rule that {rule['evidence']}. The model's own lean is small "
                       f"({edge:+.0f} pts), so this is the plain rule, not the stronger version. Check injury news and the live price."}
    if ev is not None and ev > 0:
        return {"level": STRONG, "headline": f"{STRONG}: {side} at {o:+.0f}" if o is not None else f"{STRONG}: {side}",
                "why": f"Pinnacle agrees{g} at minus odds and the CALIBRATED EV (model weighted by how well it has predicted) is "
                       f"+{ev:.1f}% at this price. Check injury news and that the DraftKings price hasn't moved."}
    if rule.get("need_calibrated_ev"):
        evt = f"{ev:+.1f}%" if ev is not None else "not available"
        return {"level": PASS, "headline": f"{PASS}: Pinnacle agrees, no calibrated edge",
                "why": f"Pinnacle agrees{g} at minus odds, but once the model is calibrated against the market its EV at this price is "
                       f"{evt}. Pinnacle agreeing alone lost money in 1,332 historical picks, so this is tracking only: don't bet it."}
    return {"level": BET, "headline": f"{BET}: {side} at {o:+.0f}" if o is not None else f"{BET}: {side}",
            "why": f"Pinnacle agrees{g} at minus odds: the rule that {rule['evidence']}. "
                   "Check injury news and that the DraftKings price hasn't moved."
                   + (" A gap this big can also mean news, so a quick check matters." if gap is not None and abs(gap) > RULE_GAP else "")}


def column(side: pd.Series, odds: pd.Series, pin_flag: pd.Series, pin_gap: pd.Series, blend_ev: pd.Series,
           stat: Optional[pd.Series] = None, sport: Optional[str] = None, model_edge: Optional[pd.Series] = None,
           volume_p_over: Optional[pd.Series] = None) -> pd.Series:
    """The verdict level for each row of a table."""
    stats = stat if stat is not None else pd.Series("", index=side.index)
    edges = model_edge if model_edge is not None else pd.Series(np.nan, index=side.index)
    vols = volume_p_over if volume_p_over is not None else pd.Series(np.nan, index=side.index)
    return pd.Series([verdict(s, o, f, g, e, st_, sport, me, v)["level"]
                      for s, o, f, g, e, st_, me, v in zip(side, odds, pin_flag, pin_gap, blend_ev, stats, edges, vols)],
                     index=side.index, dtype=object)


def render(st: Any, v: Mapping[str, str]) -> None:
    """The verdict box shown above an evaluation."""
    show = getattr(st, {BET: "success", STRONG: "success", FADE: "error", LEAN: "info", SKIP: "error", UNDER: "info", OBSERVE: "info"}.get(v["level"], "warning"))
    show(f"### {v['headline']}\n{v['why']}")
