"""
One plain verdict per prop: BET / STRONG BET / FADE / PASS, from the rule your graded props support.

Evidence (3,119 graded NBA props, Nov 19-28 2026): the model alone lost ~6% and DraftKings' price beat it on every stat, but
picks where Pinnacle agreed with the side shown by 2.5 points or less, at minus odds, won 62% (+10% ROI, in both halves).
Plus money lost 22%; Pinnacle "Disagrees" lost 10%, "Flat" 12%; agrees gaps over 2.5 lost money.

    BET         Pinnacle agrees with the side, gap <= RULE_GAP points, minus odds
    STRONG BET  BET, and the market-blended EV is also positive
    FADE        the evidence says this kind of pick loses: Pinnacle disagrees or is flat, plus money, or a gap over RULE_GAP.
                Fade = don't bet it. It does NOT mean bet the other side (that loses to the juice too).
    PASS        not enough to judge: no Pinnacle price for this prop
NFL (1,046 graded props, Nov 19-27): Pinnacle agrees won 59% (+8%) and big gaps did not lose, so the NFL rule has no gap cap;
receiving-yards Overs always fade (-20%). See RULES.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

RULE_GAP = 2.5
BET, STRONG, FADE, PASS = "✅ BET", "⭐ STRONG BET", "🚫 FADE", "⏸️ PASS"
# Per-sport rule. NBA: agrees gaps over 2.5 lost money. NFL (1,046 graded props, Nov 19-27): big agrees gaps did NOT lose
# (+7% to +17%), so no cap; receiving-yards Overs lost 20% (148 picks), even with Pinnacle agreeing (-12%), so they always fade.
RULES: Dict[str, Dict[str, Any]] = {
    "NBA": {"gap": RULE_GAP, "fade": {}, "evidence": "won 62% (+10%) in your graded NBA props"},
    "NFL": {"gap": None, "fade": {("RECEIVING YARDS", "Over"): "Receiving-yards Overs lost 20% in your graded NFL props (148 picks), "
                                                               "even when Pinnacle agreed (-12%)."},
            "evidence": "won 59% (+8%) in your graded NFL props (mostly one strong Thanksgiving slate: still being proven)"},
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
            sport: Optional[str] = None) -> Dict[str, str]:
    """{'level', 'headline', 'why'} for betting `side` at `odds` (see module docstring and RULES for the rule)."""
    o, gap, ev = _num(odds), _num(pin_gap), _num(blend_ev)
    flag = str(pin_flag or "").strip()
    rule = RULES.get(sport or SPORT, RULES["NBA"])
    bad = rule["fade"].get((str(stat or "").strip().upper(), str(side)))
    if bad:
        return {"level": FADE, "headline": f"{FADE}: don't bet the {side}", "why": bad}
    if o is not None and o >= 100:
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
    if ev is not None and ev > 0:
        return {"level": STRONG, "headline": f"{STRONG}: {side} at {o:+.0f}" if o is not None else f"{STRONG}: {side}",
                "why": f"Pinnacle agrees{g} at minus odds (the rule that {rule['evidence']}), and the market-blended EV is +{ev:.1f}% too. "
                       "Check injury news and that the DraftKings price hasn't moved."}
    return {"level": BET, "headline": f"{BET}: {side} at {o:+.0f}" if o is not None else f"{BET}: {side}",
            "why": f"Pinnacle agrees{g} at minus odds: the rule that {rule['evidence']}. "
                   "Check injury news and that the DraftKings price hasn't moved."
                   + (" A gap this big can also mean news, so a quick check matters." if gap is not None and abs(gap) > RULE_GAP else "")}


def column(side: pd.Series, odds: pd.Series, pin_flag: pd.Series, pin_gap: pd.Series, blend_ev: pd.Series,
           stat: Optional[pd.Series] = None, sport: Optional[str] = None) -> pd.Series:
    """The verdict level for each row of a table."""
    stats = stat if stat is not None else pd.Series("", index=side.index)
    return pd.Series([verdict(s, o, f, g, e, st_, sport)["level"] for s, o, f, g, e, st_ in zip(side, odds, pin_flag, pin_gap, blend_ev, stats)],
                     index=side.index, dtype=object)


def render(st: Any, v: Mapping[str, str]) -> None:
    """The verdict box shown above an evaluation."""
    show = {BET: st.success, STRONG: st.success, FADE: st.error}.get(v["level"], st.warning)
    show(f"### {v['headline']}\n{v['why']}")
