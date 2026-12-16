"""Minutes backtest: how far off the minutes projection is, and which fix would help.

Math
----
Baseline (what the app does today), for game t of a player-season with N games before it:
    ewma_t = sum_k decay^(k-1) * M_{t-k} / sum_k decay^(k-1),  k = 1..min(window, N)
    pred_t = (N * ewma_t + n0 * M20_prior) / (N + n0)          (M20_prior = last season's final-20 average; absent -> ewma_t)
Residual e_t = actual_t - pred_t.  Accuracy = MAE, bias (mean e), RMSE.

Fast-change rule (tested on a grid): L3 = mean of the last 3 games.
    if (L3 - pred) <= -D  ("drop")  or  >= +D  ("rise"):  pred' = pred + w * (L3 - pred)
Gain = mean(|e| - |e'|) with a player-clustered standard error; "real" only if gain > 2 SE.

Minutes methods (same prior blend for each, only the recent-games estimate changes):
    current  ewma_t (above)
    median   median(M_{t-1..t-10})
    capped   EWMA of clip(M_{t-k}, med - CAP_MIN, med + CAP_MIN), med = median(M_{t-1..t-10}): one short night (foul trouble,
             blowout, injury exit) moves it at most CAP_MIN minutes; a run of short nights still pulls it down.
Scored by MAE, overall and after a sharp drop (L3 <= pred - DROP_CASE): the "two 24-minute games" case.

Blowouts: mean residual by role (projected minutes) and final margin bucket. To turn that into a pre-game adjustment
from a spread S, assume final margin ~ Normal(S, MARGIN_SD):
    adj(S) = sum_b P(|margin| in b | S) * rbar_b  -  rbar_role
(the baseline already contains the role's usual share of blowouts, so only the difference from average is added).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

MIN_GAMES: int = 5                                   # games before t needed to score it
MARGIN_EDGES: Tuple[float, ...] = (0.0, 10.0, 15.0, 20.0, 1e9)
MARGIN_LABELS: Tuple[str, ...] = ("0-9", "10-14", "15-19", "20+")
ROLE_EDGES: Tuple[float, ...] = (0.0, 20.0, 28.0, 1e9)
ROLE_LABELS: Tuple[str, ...] = ("Bench <20", "Rotation 20-28", "Starter 28+")
MARGIN_SD: float = 12.5                              # NBA final margin around the closing spread
SPREADS: Tuple[float, ...] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
DROP_GRID: Tuple[float, ...] = (3.0, 4.0, 6.0)
W_GRID: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
DIRECTIONS: Tuple[str, ...] = ("drop", "rise", "both")
CAP_MIN: float = 6.0
DROP_CASE: float = 4.0
METHODS: Tuple[Tuple[str, str], ...] = (("PRED", "Current EWMA"), ("PRED_MED", "Median of last 10"), ("PRED_CAP", f"Capped EWMA (±{CAP_MIN:g} min)"))


def predictions(frame: pd.DataFrame, decay: float, window: int, n0: float) -> pd.DataFrame:
    """One row per scorable player-game: ACTUAL, PRED (the app's minutes formula), LAST3, N, MARGIN, ROLE."""
    cols = ["PID", "SEASON", "DATE", "X_MINUTES"] + (["MARGIN"] if "MARGIN" in frame else [])
    f = frame[cols].rename(columns={"X_MINUTES": "M"}).copy()
    f["MARGIN"] = pd.to_numeric(f.get("MARGIN", np.nan), errors="coerce")
    f = f.sort_values(["PID", "SEASON", "DATE"]).reset_index(drop=True)
    g = f.groupby(["PID", "SEASON"])["M"]
    lags = np.column_stack([g.shift(k).to_numpy(float) for k in range(1, window + 1)])     # (rows, window)
    w = decay ** np.arange(window, dtype=float)
    have = ~np.isnan(lags)
    ewma = np.nansum(np.where(have, lags, 0.0) * w, axis=1) / np.where(have.any(1), (have * w).sum(1), np.nan)
    f["N"] = g.cumcount()
    f["LAST3"] = lags[:, :3].mean(axis=1) if window >= 3 else np.nan           # NaN until 3 games exist
    prior = (f.groupby(["PID", "SEASON"])["M"].apply(lambda s: s.tail(20).mean()).rename("M20").reset_index())
    prior["SEASON"] = prior["SEASON"] + 1
    f = f.merge(prior, on=["PID", "SEASON"], how="left")
    n = f["N"].to_numpy(float)
    m20 = f["M20"].to_numpy(float)
    med10 = pd.DataFrame(lags).median(axis=1, skipna=True).to_numpy(float)
    capped = np.clip(lags, (med10 - CAP_MIN)[:, None], (med10 + CAP_MIN)[:, None])
    cap_ewma = np.nansum(np.where(have, capped, 0.0) * w, axis=1) / np.where(have.any(1), (have * w).sum(1), np.nan)
    blend = lambda est: np.where(np.isnan(m20), est, (n * est + n0 * np.nan_to_num(m20)) / (n + n0))
    f["EWMA"] = ewma
    f["PRED"] = blend(ewma)
    f["PRED_MED"] = blend(med10)
    f["PRED_CAP"] = blend(cap_ewma)
    f = f[(f["N"] >= MIN_GAMES) & f["PRED"].notna()].rename(columns={"M": "ACTUAL"}).copy()
    f["RESID"] = f["ACTUAL"] - f["PRED"]
    f["ROLE"] = pd.cut(f["PRED"], ROLE_EDGES, labels=ROLE_LABELS, right=False).astype(str)
    f["MARGIN_BIN"] = pd.cut(f["MARGIN"], MARGIN_EDGES, labels=MARGIN_LABELS, right=False).astype(str)
    return f.reset_index(drop=True)


def _clustered_mean(x: np.ndarray, groups: np.ndarray) -> Tuple[float, float]:
    """Mean of x and its standard error clustered by group."""
    if len(x) == 0:
        return float("nan"), float("nan")
    m = float(x.mean())
    sums = pd.Series(x - m).groupby(groups).sum().to_numpy()
    return m, float(math.sqrt((sums ** 2).sum()) / len(x))


def accuracy(p: pd.DataFrame) -> pd.DataFrame:
    """MAE / bias / RMSE of the current minutes projection, overall and by role."""
    def row(name: str, d: pd.DataFrame) -> Dict[str, Any]:
        e = d["RESID"].to_numpy(float)
        return {"GROUP": name, "N": len(d), "MAE": float(np.abs(e).mean()), "BIAS": float(e.mean()),
                "RMSE": float(np.sqrt((e ** 2).mean())), "WITHIN_3_MIN_%": float((np.abs(e) <= 3).mean() * 100)}
    rows = [row("All", p)] + [row(r, p[p["ROLE"] == r]) for r in ROLE_LABELS if (p["ROLE"] == r).any()]
    return pd.DataFrame(rows)


def method_table(p: pd.DataFrame) -> pd.DataFrame:
    """MAE / bias of each minutes method, overall and after a sharp drop, with the gain vs the current EWMA (player-clustered SE)."""
    drop = (p["LAST3"] <= p["PRED"] - DROP_CASE).to_numpy(bool)
    base = np.abs(p["ACTUAL"] - p["PRED"]).to_numpy(float)
    rows: List[Dict[str, Any]] = []
    for col, name in METHODS:
        e = (p["ACTUAL"] - p[col]).to_numpy(float)
        gain, se = _clustered_mean(base - np.abs(e), p["PID"].to_numpy())
        gd, sd = _clustered_mean((base - np.abs(e))[drop], p["PID"].to_numpy()[drop]) if drop.any() else (np.nan, np.nan)
        rows.append({"METHOD": name, "N": len(p), "MAE": float(np.abs(e).mean()), "BIAS": float(e.mean()),
                     "GAIN_VS_CURRENT": gain, "Z": gain / se if se > 0 else np.nan,
                     "N_AFTER_DROP": int(drop.sum()), "MAE_AFTER_DROP": float(np.abs(e[drop]).mean()) if drop.any() else np.nan,
                     "BIAS_AFTER_DROP": float(e[drop].mean()) if drop.any() else np.nan, "GAIN_AFTER_DROP": gd,
                     "Z_AFTER_DROP": gd / sd if sd and sd > 0 else np.nan})
    return pd.DataFrame(rows)


def blowout_table(p: pd.DataFrame) -> pd.DataFrame:
    """Mean residual (actual - projected minutes) by role and final-margin bucket, player-clustered SE."""
    d = p[p["MARGIN"].notna()]
    rows: List[Dict[str, Any]] = []
    for (role, b), sub in d.groupby(["ROLE", "MARGIN_BIN"], observed=True):
        mean, se = _clustered_mean(sub["RESID"].to_numpy(float), sub["PID"].to_numpy())
        rows.append({"ROLE": role, "MARGIN": b, "N": len(sub), "SHARE_%": len(sub) / max((d["ROLE"] == role).sum(), 1) * 100,
                     "RESID_MIN": mean, "SE": se})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["MARGIN"] = pd.Categorical(out["MARGIN"], MARGIN_LABELS, ordered=True)
    out["ROLE"] = pd.Categorical(out["ROLE"], ROLE_LABELS, ordered=True)
    return out.sort_values(["ROLE", "MARGIN"]).reset_index(drop=True)


def _phi(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def margin_probs(spread: float, sd: float = MARGIN_SD) -> np.ndarray:
    """P(|final margin| in each MARGIN bucket) when margin ~ Normal(spread, sd)."""
    e = np.array(MARGIN_EDGES[:-1] + (np.inf,), dtype=float)
    lo, hi = e[:-1], e[1:]
    p = (_phi((hi - spread) / sd) - _phi((lo - spread) / sd)) + (_phi((-lo - spread) / sd) - _phi((-hi - spread) / sd))
    return p / p.sum()


def spread_adjustment(p: pd.DataFrame, table: pd.DataFrame, spreads: Sequence[float] = SPREADS, sd: float = MARGIN_SD) -> pd.DataFrame:
    """Implied pre-game minutes adjustment by role and absolute spread (vs that role's average game)."""
    if table.empty:
        return pd.DataFrame()
    piv = table.pivot_table(index="ROLE", columns="MARGIN", values="RESID_MIN", observed=False).reindex(columns=list(MARGIN_LABELS))
    base = p[p["MARGIN"].notna()].groupby("ROLE")["RESID"].mean()
    probs = np.vstack([margin_probs(abs(s), sd) for s in spreads])                    # (spreads, bins)
    out = pd.DataFrame(index=[r for r in ROLE_LABELS if r in piv.index])
    for i, s in enumerate(spreads):
        out[f"SPREAD_{s:g}"] = [float(np.nansum(probs[i] * piv.loc[r].to_numpy(float)) - base.get(r, 0.0)) for r in out.index]
    return out.reset_index(names="ROLE")


def fast_change_grid(p: pd.DataFrame, drops: Sequence[float] = DROP_GRID, weights: Sequence[float] = W_GRID,
                     directions: Sequence[str] = DIRECTIONS) -> pd.DataFrame:
    """Every (direction, threshold D, weight w) for the last-3 rule: MAE gain vs today's projection, clustered SE."""
    d = p[p["LAST3"].notna()]
    gap = (d["LAST3"] - d["PRED"]).to_numpy(float)
    actual, pred, pid = d["ACTUAL"].to_numpy(float), d["PRED"].to_numpy(float), d["PID"].to_numpy()
    base_err = np.abs(actual - pred)
    rows: List[Dict[str, Any]] = []
    for direction in directions:
        for D in drops:
            hit = {"drop": gap <= -D, "rise": gap >= D, "both": np.abs(gap) >= D}[direction]
            for wt in weights:
                new_err = np.abs(actual - (pred + wt * gap * hit))
                gain, se = _clustered_mean(base_err - new_err, pid)
                trig = hit.sum()
                rows.append({"DIRECTION": direction, "D_MIN": D, "WEIGHT": wt, "TRIGGERED": int(trig),
                             "TRIG_%": trig / max(len(d), 1) * 100,
                             "MAE_TRIGGERED_OLD": float(base_err[hit].mean()) if trig else np.nan,
                             "MAE_TRIGGERED_NEW": float(new_err[hit].mean()) if trig else np.nan,
                             "GAIN_MIN": gain, "SE": se, "Z": gain / se if se > 0 else np.nan})
    out = pd.DataFrame(rows)
    out["REAL"] = out["Z"] >= 2.0
    return out.sort_values("GAIN_MIN", ascending=False).reset_index(drop=True)


def report(frame: pd.DataFrame, decay: float, window: int, n0: float) -> Dict[str, pd.DataFrame]:
    """All minutes-backtest tables from one backtest frame."""
    p = predictions(frame, decay, window, n0)
    if p.empty:
        raise ValueError("no scorable player-games (need 5+ prior games in a season)")
    bt = blowout_table(p)
    return {"pred": p, "accuracy": accuracy(p), "blowout": bt, "spread": spread_adjustment(p, bt),
            "fast": fast_change_grid(p), "methods": method_table(p)}


def verdict_lines(rep: Dict[str, pd.DataFrame]) -> List[str]:
    """Plain-English takeaways."""
    lines: List[str] = []
    acc = rep["accuracy"].set_index("GROUP")
    lines.append(f"Today's minutes projection is off by **{acc.loc['All', 'MAE']:.1f} min** on average "
                 f"(bias {acc.loc['All', 'BIAS']:+.1f}); {acc.loc['All', 'WITHIN_3_MIN_%']:.0f}% of games within 3 minutes.")
    m = rep.get("methods")
    if m is not None and not m.empty:
        win = m.sort_values("MAE").iloc[0]
        if win["METHOD"] == METHODS[0][1] or not (win["Z"] >= 2.0):
            lines.append(f"⏱️ Minutes method: **keep the current EWMA** (best alternative {m.iloc[1:]['MAE'].min():.2f} vs "
                         f"{m.iloc[0]['MAE']:.2f} min MAE; no alternative is better by 2+ SE).")
        else:
            lines.append(f"⏱️ Minutes method: **{win['METHOD']} wins** — MAE {win['MAE']:.2f} vs {m.iloc[0]['MAE']:.2f} min "
                         f"(z = {win['Z']:.1f}); after a sharp drop {win['MAE_AFTER_DROP']:.1f} vs {m.iloc[0]['MAE_AFTER_DROP']:.1f} min.")
    fast = rep["fast"]
    best = fast.iloc[0] if not fast.empty else None
    if best is not None and bool(best["REAL"]) and best["GAIN_MIN"] > 0:
        lines.append(f"✅ Last-3 rule helps: {best['DIRECTION']} ≥ {best['D_MIN']:g} min, weight {best['WEIGHT']:g} → "
                     f"{best['GAIN_MIN']:+.3f} min MAE overall (z = {best['Z']:.1f}); on the {int(best['TRIGGERED']):,} triggered games "
                     f"{best['MAE_TRIGGERED_OLD']:.1f} → {best['MAE_TRIGGERED_NEW']:.1f}.")
    elif best is not None:
        lines.append(f"❌ No last-3 rule beats today's projection by 2+ SE (best: {best['DIRECTION']} ≥ {best['D_MIN']:g}, "
                     f"weight {best['WEIGHT']:g}, {best['GAIN_MIN']:+.3f} min, z = {best['Z']:.1f}). Keep the EWMA.")
    sp = rep["spread"]
    if not sp.empty and "SPREAD_12" in sp:
        st_row = sp[sp["ROLE"] == "Starter 28+"]
        if not st_row.empty:
            lines.append(f"Blowout risk: a starter in a 12-point-spread game projects {float(st_row['SPREAD_12'].iloc[0]):+.1f} min "
                         f"vs his average game ({float(st_row['SPREAD_0'].iloc[0]):+.1f} at a pick'em).")
    return lines


def render(st: Any, load_frame: Callable[[], pd.DataFrame], decay: float, window: int, n0: float) -> None:
    """Streamlit section: run the minutes backtest on the B2B backtest dataset (free ESPN data, no Odds API credits)."""
    ss = st.session_state
    st.markdown("### ⏱️ Minutes backtest")
    st.markdown("Scores the app's minutes projection on every rotation player-game in the seasons above (free ESPN data, "
                "**no Odds API credits**), then tests two fixes: a faster reaction to sudden minutes changes (last 3 games) "
                "and a blowout adjustment from the spread. Blowout buckets use the **final** margin; the spread table converts "
                f"that to a pre-game adjustment assuming the margin lands within ±{MARGIN_SD:g} pts of the spread (1 SD).")
    if st.button("⏱️ Run minutes backtest", key="run_minbt"):
        with st.spinner("Loading logs (cached after the first run) and scoring minutes projections…"):
            try:
                ss["min_bt"] = report(load_frame(), decay, window, n0)
            except Exception as e:
                ss["min_bt"] = None
                st.error(f"Minutes backtest failed: {e}")
    rep = ss.get("min_bt")
    if not rep:
        return
    for line in verdict_lines(rep):
        st.markdown(line)
    st.markdown("**Accuracy of today's projection**")
    st.dataframe(rep["accuracy"].round(2), use_container_width=True, hide_index=True)
    if "methods" in rep:
        st.markdown(f"**Minutes methods** (AFTER_DROP = games right after his last 3 averaged {DROP_CASE:g}+ min below projection)")
        st.dataframe(rep["methods"].round(3), use_container_width=True, hide_index=True)
    st.markdown("**Last-3 rule grid** (GAIN_MIN > 0 = better; REAL = z ≥ 2)")
    st.dataframe(rep["fast"].round(3), use_container_width=True, hide_index=True)
    if rep["blowout"].empty:
        st.info("No final margins in the data (ESPN didn't return scores), so the blowout tables are skipped.")
        return
    st.markdown("**Minutes vs projection by final margin** (negative = played less than projected)")
    st.dataframe(rep["blowout"].round(2), use_container_width=True, hide_index=True)
    st.markdown("**Implied pre-game adjustment by spread** (minutes vs that role's average game)")
    st.dataframe(rep["spread"].round(2), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download player-game minutes (CSV)", rep["pred"].to_csv(index=False).encode(),
                       "minutes_backtest_nba.csv", "text/csv", key="dl_minbt")
    st.caption("Starting-lineup news can't be backtested here: ESPN game logs don't say who started.")
