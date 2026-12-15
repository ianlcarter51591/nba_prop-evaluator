"""📏 Recent form line under the verdict: last-5 median and mean, and how often he stayed Under / went Over this line lately.

For context only (the 🧭 test found 'last-5 median vs the line' does not beat the market), so it never changes the verdict.
    L5 median / mean   = median / mean of his last 5 games this season (DNPs excluded)
    Under k of n       = games below the line among his last 5 and last 10 (pushes count as neither)
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd


def summary(values: Sequence[float], line: float) -> Optional[Dict[str, float]]:
    """Last-5 median / mean and Under / Over counts over the last 5 and 10 values (oldest -> newest). None with < 3 games."""
    x = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(float)
    if len(x) < 3:
        return None
    l5, l10, ln = x[-5:], x[-10:], float(line)
    return {"n5": float(len(l5)), "n10": float(len(l10)), "median5": float(np.median(l5)), "mean5": float(np.mean(l5)),
            "under5": float((l5 < ln).sum()), "over5": float((l5 > ln).sum()),
            "under10": float((l10 < ln).sum()), "over10": float((l10 > ln).sum()), "last5": [float(v) for v in l5]}


def text(s: Optional[Dict[str, Any]], line: float, side: str = "Under") -> str:
    """One caption line; '' when there is no summary."""
    if not s:
        return ""
    n5, n10 = int(s["n5"]), int(s["n10"])
    games = ", ".join(f"{v:g}" for v in s["last5"])
    key = "under" if side != "Over" else "over"
    word = "Under" if key == "under" else "Over"
    return (f"📏 Last {n5}: {games} · median {s['median5']:g}, mean {s['mean5']:.1f} vs line {float(line):g} · "
            f"{word} in {int(s[key + '5'])} of {n5} (last {n10}: {int(s[key + '10'])} of {n10}). Context only: recent form alone "
            "didn't beat the market in your tests.")


def render(st: Any, values: Sequence[float], line: float, side: str = "Under") -> None:
    t = text(summary(values, line), line, side)
    if t:
        st.caption(t)
