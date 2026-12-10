"""
One plain verdict per prop: BET / STRONG BET / FADE / PASS, from the rule your graded props support.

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

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

RULE_GAP = 2.5
BET, STRONG, FADE, PASS, LEAN = "✅ BET", "⭐ STRONG BET", "🚫 FADE", "⏸️ PASS", "🟡 LEAN"
# Per-sport rule. NBA: agrees gaps over 2.5 lost money. NFL (1,046 graded props, Nov 19-27): big agrees gaps did NOT lose
# (+7% to +17%), so no cap; receiving-yards Overs lost 20% (148 picks), even with Pinnacle agreeing (-12%), so they always fade.
RULES: Dict[str, Dict[str, Any]] = {
    # NBA model edge (model % - DraftKings no-vig %, points) inside the rule (Nov 19-28): 5-15 pts won 72% (+28%) in both halves
    # and on every stat; over 15 lost (the model is usually missing news); 5 or less was mixed.
    "NBA": {"gap": RULE_GAP, "fade": {}, "evidence": "won 62% (+10%) in your graded NBA props", "edge_band": (5.0, 15.0),
            "fade_plus": True, "fade_flat": True, "lean_only": False},
    # NFL (Nov 30 update): the agrees rule won 62% on Nov 19-27 but lost 20% on Nov 29-30 (172 picks); receiving-yards Overs and
    # Pinnacle Flat flipped too, and plus money was about break-even both weeks. Only "Pinnacle disagrees" lost both weeks
    # (-12%, -15%). So NFL agrees picks are LEAN (unproven), never BET, until a pattern holds for several Sundays.
    "NFL": {"gap": None, "fade": {}, "evidence": "is unproven in NFL (it won one week and lost the next)", "edge_band": None,
            "fade_plus": False, "fade_flat": False, "lean_only": True},
}
SPORT = "NBA"                     # set by each app at startup (verdict.SPORT = "NFL" in the NFL app)


def gap_cap(sport: Optional[str] = None) -> Optional[float]:
    """The Pinnacle-gap limit for BET in this sport (None = no limit)."""
    return RULES.get(sport or SPORT, RULES["NBA"])["gap"]


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def verdict(side: str, odds: Any, pin_flag: Any, pin_gap: Any, blend_ev: Any = None, stat: Any = None,
            sport: Optional[str] = None, model_edge: Any = None) -> Dict[str, str]:
    """{'level', 'headline', 'why'} for betting `side` at `odds` (see module docstring and RULES for the rule).
    `model_edge` = the model's chance minus DraftKings' no-vig chance for `side`, in points (sets STRONG / PASS in NBA)."""
    o, gap, ev, edge = _num(odds), _num(pin_gap), _num(blend_ev), _num(model_edge)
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
                "why": f"Pinnacle agrees{g} at minus odds (the rule that {rule['evidence']}), and the market-blended EV is +{ev:.1f}% too. "
                       "Check injury news and that the DraftKings price hasn't moved."}
    return {"level": BET, "headline": f"{BET}: {side} at {o:+.0f}" if o is not None else f"{BET}: {side}",
            "why": f"Pinnacle agrees{g} at minus odds: the rule that {rule['evidence']}. "
                   "Check injury news and that the DraftKings price hasn't moved."
                   + (" A gap this big can also mean news, so a quick check matters." if gap is not None and abs(gap) > RULE_GAP else "")}


def column(side: pd.Series, odds: pd.Series, pin_flag: pd.Series, pin_gap: pd.Series, blend_ev: pd.Series,
           stat: Optional[pd.Series] = None, sport: Optional[str] = None, model_edge: Optional[pd.Series] = None) -> pd.Series:
    """The verdict level for each row of a table."""
    stats = stat if stat is not None else pd.Series("", index=side.index)
    edges = model_edge if model_edge is not None else pd.Series(np.nan, index=side.index)
    return pd.Series([verdict(s, o, f, g, e, st_, sport, me)["level"]
                      for s, o, f, g, e, st_, me in zip(side, odds, pin_flag, pin_gap, blend_ev, stats, edges)],
                     index=side.index, dtype=object)


def render(st: Any, v: Mapping[str, str]) -> None:
    """The verdict box shown above an evaluation."""
    show = getattr(st, {BET: "success", STRONG: "success", FADE: "error", LEAN: "info"}.get(v["level"], "warning"))
    show(f"### {v['headline']}\n{v['why']}")
