"""Model backtest on saved historical props (0 credits): does the MODEL's edge beat DraftKings' price?

Logic
-----
Props   : the DraftKings + Pinnacle props saved by the 💰 historical odds backtest (odds_backtest), graded with ACTUAL.
Model   : the app's evaluate function with game logs cut off BEFORE each game day (no look-ahead). Opponent, injury and Vegas
          adjustments are OFF: their tables only exist as of today and would leak the future into October games.
Side    : the side with the higher model EV (as the live app picks it).
Edge    : EDGE = model chance - DraftKings no-vig chance for that side (percentage points).
Verdict : verdict.verdict(side, odds, Pinnacle flag, Pinnacle gap, calibrated EV, model edge), flag rebuilt like pin_check.assess:
          side gap g = GAP_OVER (Over) or -GAP_OVER (Under); dead zone 1 pt (2 pts on converted lines);
          g >= dead -> Agrees, g <= -dead -> Disagrees, else Flat.
Money   : 1 unit at DraftKings' price for the model's side; NEEDED_% = mean(100 / decimal) = break-even win %.
Compare : on props every variant evaluated (pushes dropped), Over chances p_m (model) and p_k (market), outcome y = Over won:
          log-loss L(p) = -mean(y ln p + (1-y) ln(1-p));  W_FIT = argmin over w in {0, .05, ..., 1} of L(blend(p_m, p_k, w)),
          blend = sigmoid(w logit p_m + (1-w) logit p_k).  W_FIT > 0 means the variant adds information the market lacks.
"""
from __future__ import annotations

import io
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

import verdict as vd

MIN_ODDS, MAX_ODDS = -160.0, -100.0
EDGE_BINS = [-np.inf, 0.0, 5.0, 10.0, 15.0, np.inf]
EDGE_LABELS = ["Negative", "0-5", "5-10", "10-15", "Over 15"]
PROB_BINS = [0.0, 50.0, 55.0, 60.0, 65.0, 70.0, 101.0]
PROB_LABELS = ["<50%", "50-55%", "55-60%", "60-65%", "65-70%", "70%+"]
RESULT_COLS = ["PROP_ID", "SIDE", "ODDS", "P_MODEL", "P_MARKET", "EDGE", "EV_PCT", "FLAG", "PIN_GAP", "VERDICT", "ERROR", "VEGAS"]
CHUNK_SAVE = 50


def pin_flag(side: pd.Series, gap_over: pd.Series, status: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """(flag, side gap) per row, the way pin_check.assess builds them."""
    g_over = pd.to_numeric(gap_over, errors="coerce")
    g = pd.Series(np.where(side.astype(str) == "Over", g_over, -g_over), index=side.index)
    st = status.astype(str)
    dead = np.where(st == "Converted line", 2.0, 1.0)
    priced = st.isin(["Same line", "Converted line"]) & g.notna()
    flag = np.where(~priced, np.where(st == "Different line", "Different line", "No Pinnacle"),
                    np.where(g >= dead, "Agrees", np.where(g <= -dead, "Disagrees", "Flat")))
    return pd.Series(flag, index=side.index), g.where(priced)


def evaluate_rows(props: pd.DataFrame, evaluate: Callable[[Mapping[str, Any]], Dict[str, Any]],
                  progress: Optional[Callable[[int, int], None]] = None,
                  save: Optional[Callable[[pd.DataFrame], None]] = None) -> pd.DataFrame:
    """Run the model on each prop (dict with PLAYER, STAT, LINE, OVER, UNDER, DAY) -> RESULT_COLS (VERDICT filled later)."""
    out: List[Dict[str, Any]] = []
    total = len(props)
    for i, r in enumerate(props.to_dict("records")):
        try:
            res = evaluate(r)
        except Exception as e:                       # one bad prop must not stop the run
            res = {"error": str(e)}
        if "error" in res or not res.get("sides"):
            out.append({"PROP_ID": r["PROP_ID"], "ERROR": str(res.get("error", "no result"))[:120]})
        else:
            s = res["sides"]
            side = "Over" if s["Over"]["ev_pct"] >= s["Under"]["ev_pct"] else "Under"
            out.append({"PROP_ID": r["PROP_ID"], "SIDE": side, "ODDS": s[side]["odds"], "P_MODEL": s[side]["p_model"],
                        "P_MARKET": s[side]["p_market"], "EDGE": s[side]["edge_pp"], "EV_PCT": s[side]["ev_pct"], "ERROR": "",
                        "VEGAS": 1 if res.get("vegas") else 0})
        if progress:
            progress(i + 1, total)
        if save and (i + 1) % CHUNK_SAVE == 0:
            save(pd.DataFrame(out, columns=RESULT_COLS))
    return pd.DataFrame(out, columns=RESULT_COLS)


def with_verdicts(model: pd.DataFrame, props: pd.DataFrame, sport: str = "NBA") -> pd.DataFrame:
    """Model rows joined to their props, with FLAG, PIN_GAP and the rebuilt VERDICT."""
    m = model[model["ERROR"].fillna("").astype(str) == ""].drop(columns=["FLAG", "PIN_GAP", "VERDICT"], errors="ignore")
    keep = ["PROP_ID", "DAY", "GAME", "PLAYER", "STAT", "LINE", "OVER", "UNDER", "PIN_STATUS", "GAP_OVER", "ACTUAL"]
    d = m.merge(props[[c for c in keep if c in props.columns]], on="PROP_ID", how="left")
    if d.empty:
        return d.assign(FLAG=[], PIN_GAP=[], VERDICT=[])
    d["FLAG"], d["PIN_GAP"] = pin_flag(d["SIDE"], d["GAP_OVER"], d["PIN_STATUS"])
    d["CAL_EV"] = vd.calibrated_ev(d["P_MODEL"], d["P_MARKET"], d["ODDS"])
    d["VERDICT"] = [vd.verdict(s, o, f, g, ce, st, sport, e)["level"]
                    for s, o, f, g, ce, st, e in zip(d["SIDE"], d["ODDS"], d["FLAG"], d["PIN_GAP"], d["CAL_EV"], d["STAT"], d["EDGE"])]
    return d


def graded(d: pd.DataFrame) -> pd.DataFrame:
    """Rows with ACTUAL: WIN / LOSS / PUSH, UNITS and NEED at DraftKings' price, EDGE and probability buckets, ODDS_OK."""
    g = d.copy()
    for c in ("LINE", "ACTUAL", "ODDS", "EDGE", "P_MODEL"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g[g["ACTUAL"].notna() & g["ODDS"].notna()]
    over = g["SIDE"].eq("Over")
    push = g["ACTUAL"].eq(g["LINE"])
    win = np.where(over, g["ACTUAL"] > g["LINE"], g["ACTUAL"] < g["LINE"]) & ~push
    o = g["ODDS"]
    dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
    g["WIN"], g["LOSS"], g["PUSH"] = win.astype(int), (~win & ~push).astype(int), push.astype(int)
    g["UNITS"] = np.where(g["WIN"] == 1, dec - 1.0, np.where(g["LOSS"] == 1, -1.0, 0.0))
    g["NEED"] = 100.0 / dec
    g["EDGE_BAND"] = pd.cut(g["EDGE"], EDGE_BINS, labels=EDGE_LABELS)
    g["P_BAND"] = pd.cut(g["P_MODEL"], PROB_BINS, labels=PROB_LABELS, right=False)
    g["ODDS_OK"] = o.between(MIN_ODDS, MAX_ODDS)
    return g


def summary(d: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """PICKS, W, L, P, WIN_%, NEEDED_%, AVG_MODEL_%, UNITS, ROI_% per group."""
    cols = by + ["PICKS", "W", "L", "P", "WIN_%", "NEEDED_%", "AVG_MODEL_%", "UNITS", "ROI_%"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    g = d.groupby(by, observed=True)
    out = g.agg(PICKS=("WIN", "size"), W=("WIN", "sum"), L=("LOSS", "sum"), P=("PUSH", "sum"), UNITS=("UNITS", "sum"),
                AVG_MODEL_=("P_MODEL", "mean")).reset_index()
    need = d[d["PUSH"] == 0].groupby(by, observed=True)["NEED"].mean().rename("NEEDED_%").reset_index()
    out = out.merge(need, on=by, how="left")
    n = out["W"] + out["L"]
    out["WIN_%"] = (100.0 * out["W"] / n.where(n > 0)).round(1)
    out["NEEDED_%"] = out["NEEDED_%"].round(1)
    out["AVG_MODEL_%"] = out.pop("AVG_MODEL_").round(1)
    out["ROI_%"] = (100.0 * out["UNITS"] / out["PICKS"]).round(1)
    out["UNITS"] = out["UNITS"].round(2)
    return out[cols]


def report(d: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Tables for the page (model side, DraftKings price -160 to -100 unless noted)."""
    g = graded(d)
    ok = g[g["ODDS_OK"]]
    pin = ok[ok["FLAG"].isin(["Agrees", "Flat", "Disagrees"])]
    return {
        "verdict": summary(g, ["VERDICT"]),
        "edge": summary(ok, ["EDGE_BAND"]),
        "edge_pin": summary(pin, ["EDGE_BAND", "FLAG"]),
        "stat": summary(ok[ok["EDGE"] >= 5.0], ["STAT"]),
        "calibration": summary(g, ["P_BAND"]),
    }


W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def _over_probs(d: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Model and market Over chances (0-1) from the model side's P_MODEL / P_MARKET (%)."""
    over = d["SIDE"].astype(str).eq("Over").to_numpy()
    pm, pk = pd.to_numeric(d["P_MODEL"], errors="coerce").to_numpy(float), pd.to_numeric(d["P_MARKET"], errors="coerce").to_numpy(float)
    return np.where(over, pm, 100.0 - pm) / 100.0, np.where(over, pk, 100.0 - pk) / 100.0


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def log_loss_curve(y: np.ndarray, pm: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """Log-loss of blend(pm, pk, w) for every w in W_GRID (vectorized: grid x props)."""
    z = W_GRID[:, None] * _logit(pm)[None, :] + (1.0 - W_GRID[:, None]) * _logit(pk)[None, :]
    p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-4, 1 - 1e-4)
    return -np.mean(y[None, :] * np.log(p) + (1.0 - y[None, :]) * np.log(1.0 - p), axis=1)


def compare(results: Mapping[str, pd.DataFrame], props: pd.DataFrame) -> pd.DataFrame:
    """One row per variant on the props EVERY variant evaluated: PROPS, LOGLOSS_MARKET, LOGLOSS_MODEL, W_FIT, LOGLOSS_BEST,
    plus the model side's record at -160..-100 when its raw edge is 5+ points (WIN_%, NEEDED_%, ROI_%)."""
    cols = ["VARIANT", "PROPS", "VEGAS_%", "LOGLOSS_MARKET", "LOGLOSS_MODEL", "W_FIT", "LOGLOSS_BEST", "EDGE5_PICKS", "EDGE5_WIN_%",
            "EDGE5_NEEDED_%", "EDGE5_ROI_%"]
    ok = {k: v[v["ERROR"].fillna("").astype(str) == ""] for k, v in results.items() if v is not None and not v.empty}
    if not ok:
        return pd.DataFrame(columns=cols)
    act = props.assign(_A=pd.to_numeric(props["ACTUAL"], errors="coerce"), _L=pd.to_numeric(props["LINE"], errors="coerce"))
    act = act[act["_A"].notna() & (act["_A"] != act["_L"])]
    common = set(act["PROP_ID"].astype(str))
    for v in ok.values():
        common &= set(v["PROP_ID"].astype(str))
    rows = []
    for name, v in ok.items():
        d = v[v["PROP_ID"].astype(str).isin(common)].merge(act[["PROP_ID", "_A", "_L", "STAT", "LINE", "ACTUAL", "PIN_STATUS",
                                                                  "GAP_OVER", "DAY", "GAME", "PLAYER", "OVER", "UNDER"]],
                                                            on="PROP_ID", how="inner")
        if d.empty:
            continue
        pm, pk = _over_probs(d)
        y = (d["_A"] > d["_L"]).to_numpy(float)
        curve = log_loss_curve(y, pm, pk)
        g = graded(d.drop(columns=["_A", "_L"]))
        e5 = g[g["ODDS_OK"] & (g["EDGE"] >= 5.0)]
        n5 = int(e5["WIN"].sum() + e5["LOSS"].sum())
        vg = pd.to_numeric(d["VEGAS"], errors="coerce") if "VEGAS" in d else pd.Series(dtype=float)
        rows.append({"VARIANT": name, "PROPS": int(len(d)), "VEGAS_%": round(100.0 * float(vg.fillna(0).mean()), 1) if len(vg) else 0.0,
                     "LOGLOSS_MARKET": round(float(curve[0]), 4),
                     "LOGLOSS_MODEL": round(float(curve[-1]), 4), "W_FIT": float(W_GRID[int(np.argmin(curve))]),
                     "LOGLOSS_BEST": round(float(curve.min()), 4), "EDGE5_PICKS": int(len(e5)),
                     "EDGE5_WIN_%": round(100.0 * e5["WIN"].sum() / n5, 1) if n5 else None,
                     "EDGE5_NEEDED_%": round(float(e5.loc[e5["PUSH"] == 0, "NEED"].mean()), 1) if n5 else None,
                     "EDGE5_ROI_%": round(100.0 * e5["UNITS"].sum() / len(e5), 1) if len(e5) else None})
    return pd.DataFrame(rows, columns=cols)


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")


def file_for(name: str, first: bool, base: str = "model_backtest_nba") -> str:
    """Saved-results file per variant (the first variant keeps the original name so earlier runs still load)."""
    return f"{base}.csv" if first else f"{base}_{_slug(name)}.csv"


def to_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False)


def from_text(text: Optional[str]) -> pd.DataFrame:
    if not text or not text.strip():
        return pd.DataFrame(columns=RESULT_COLS)
    d = pd.read_csv(io.StringIO(text), dtype={"PROP_ID": str, "ERROR": str})
    for c in RESULT_COLS:
        if c not in d:
            d[c] = np.nan
    return d[RESULT_COLS]


def render(st: Any, props: pd.DataFrame,
           evaluate: Union[Callable[[Mapping[str, Any]], Dict[str, Any]], Mapping[str, Callable[[Mapping[str, Any]], Dict[str, Any]]]],
           load_text: Callable[[str], Optional[str]], save_text: Callable[[str, str, bool], None],
           name: str = "model_backtest_nba.csv", sport: str = "NBA") -> None:
    """🧠 Model backtest expander. `evaluate` is one evaluator or {variant name: evaluator}; variants are compared side by side."""
    variants: Dict[str, Callable[[Mapping[str, Any]], Dict[str, Any]]] = (
        dict(evaluate) if isinstance(evaluate, Mapping) else {"Core model": evaluate})
    names = list(variants)
    base = name[:-4] if name.endswith(".csv") else name
    files = {n: file_for(n, i == 0, base) for i, n in enumerate(names)}
    with st.expander("🧠 Model backtest on those props (0 credits): does the model's edge beat DraftKings?", expanded=False):
        st.caption("Runs your model on each saved historical prop using only game logs from BEFORE that game (NFL: before that week), "
                   "then grades its side at DraftKings' price and rebuilds the verdict with the saved Pinnacle prices. Adjustments whose "
                   "data only exists as of today are off. Uses no Odds API credits.")
        if props is None or props.empty:
            st.info("Run the 💰 historical odds backtest first: this uses the props it saved.")
            return
        for n in names:
            k = f"mbt_results::{n}"
            if k not in st.session_state:
                st.session_state[k] = from_text(load_text(files[n]))
        pick = st.radio("Model version", names, horizontal=True, key="mbt_variant") if len(names) > 1 else names[0]
        pick = pick if pick in variants else names[0]
        key = f"mbt_results::{pick}"
        res: pd.DataFrame = st.session_state[key]
        graded_props = props[pd.to_numeric(props["ACTUAL"], errors="coerce").notna() & (props["FAV_SIDE"].astype(str) != "")]
        todo = graded_props[~graded_props["PROP_ID"].astype(str).isin(res["PROP_ID"].astype(str))]
        st.caption(f"{pick}: {len(res)} of {len(graded_props)} graded props with a Pinnacle price evaluated · {len(todo)} to go.")
        c1, c2, c3 = st.columns(3)
        per_run = int(c1.number_input("Props per run", 50, 2000, 400, 50, key="mbt_per_run"))
        if c2.button("▶️ Evaluate next props", key="mbt_run", disabled=todo.empty):
            bar = st.progress(0.0, text="Running the model…")
            prev = res.copy()

            def keep(part: pd.DataFrame) -> None:
                save_text(files[pick], to_text(pd.concat([prev, part], ignore_index=True)), False)

            new = evaluate_rows(todo.head(per_run), variants[pick], lambda i, n: bar.progress(i / max(n, 1), text=f"{i} of {n} props"), keep)
            res = pd.concat([prev, new], ignore_index=True) if not prev.empty else new
            st.session_state[key] = res
            save_text(files[pick], to_text(res), True)
            bar.empty()
            bad = int((new["ERROR"].fillna("").astype(str) != "").sum())
            st.success(f"Evaluated {len(new)} props" + (f" ({bad} couldn't be evaluated: missing game logs or opponent)" if bad else "") + ".")
        if c3.checkbox("Allow reset", key="mbt_allow") and c3.button("🗑️ Reset this version", key="mbt_reset"):
            st.session_state[key] = pd.DataFrame(columns=RESULT_COLS)
            save_text(files[pick], "", True)
            st.rerun()
        if len(names) > 1:
            cmp_tab = compare({n: st.session_state[f"mbt_results::{n}"] for n in names}, props)
            if len(cmp_tab):
                st.markdown("**Versions compared on the same props** (lower log-loss = better chances; W_FIT = weight the model earns "
                            "against the market, 0 = adds nothing)")
                st.dataframe(cmp_tab, use_container_width=True, hide_index=True)
                if len(cmp_tab) == len(names) and cmp_tab["PROPS"].min() < 300:
                    st.caption("Fewer than 300 shared props: finish evaluating every version before trusting the comparison.")
        if res.empty:
            return
        tabs = report(with_verdicts(res, props, sport))
        if tabs["verdict"].empty:
            st.info("No graded results yet.")
            return
        st.markdown(f"**{pick}: rebuilt verdicts** (model side, any price)")
        st.dataframe(tabs["verdict"], use_container_width=True, hide_index=True)
        st.markdown("**By model edge** (model chance − DraftKings fair chance; −160 to −100)")
        st.dataframe(tabs["edge"], use_container_width=True, hide_index=True)
        st.markdown("**Model edge × Pinnacle**")
        st.dataframe(tabs["edge_pin"], use_container_width=True, hide_index=True)
        st.markdown("**By stat** (model edge 5+ points)")
        st.dataframe(tabs["stat"], use_container_width=True, hide_index=True)
        st.markdown("**Calibration** (does a 60% model pick win about 60%?)")
        st.dataframe(tabs["calibration"], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download this version (CSV)", to_text(with_verdicts(res, props, sport)),
                           file_name=f"{files[pick][:-4]}_full.csv", key="mbt_dl")
        st.caption("A group has an edge only if WIN_% beats NEEDED_% over a few hundred picks. Calibration: if AVG_MODEL_% is far above "
                   "WIN_%, the model is overconfident and its edges are mostly noise.")
