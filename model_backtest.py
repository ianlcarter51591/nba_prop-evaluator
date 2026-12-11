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
"""
from __future__ import annotations

import io
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

import verdict as vd

MIN_ODDS, MAX_ODDS = -160.0, -100.0
EDGE_BINS = [-np.inf, 0.0, 5.0, 10.0, 15.0, np.inf]
EDGE_LABELS = ["Negative", "0-5", "5-10", "10-15", "Over 15"]
PROB_BINS = [0.0, 50.0, 55.0, 60.0, 65.0, 70.0, 101.0]
PROB_LABELS = ["<50%", "50-55%", "55-60%", "60-65%", "65-70%", "70%+"]
RESULT_COLS = ["PROP_ID", "SIDE", "ODDS", "P_MODEL", "P_MARKET", "EDGE", "EV_PCT", "FLAG", "PIN_GAP", "VERDICT", "ERROR"]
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
                        "P_MARKET": s[side]["p_market"], "EDGE": s[side]["edge_pp"], "EV_PCT": s[side]["ev_pct"], "ERROR": ""})
        if progress:
            progress(i + 1, total)
        if save and (i + 1) % CHUNK_SAVE == 0:
            save(pd.DataFrame(out, columns=RESULT_COLS))
    return pd.DataFrame(out, columns=RESULT_COLS)


def with_verdicts(model: pd.DataFrame, props: pd.DataFrame) -> pd.DataFrame:
    """Model rows joined to their props, with FLAG, PIN_GAP and the rebuilt VERDICT."""
    m = model[model["ERROR"].fillna("").astype(str) == ""].drop(columns=["FLAG", "PIN_GAP", "VERDICT"], errors="ignore")
    keep = ["PROP_ID", "DAY", "GAME", "PLAYER", "STAT", "LINE", "OVER", "UNDER", "PIN_STATUS", "GAP_OVER", "ACTUAL"]
    d = m.merge(props[[c for c in keep if c in props.columns]], on="PROP_ID", how="left")
    if d.empty:
        return d.assign(FLAG=[], PIN_GAP=[], VERDICT=[])
    d["FLAG"], d["PIN_GAP"] = pin_flag(d["SIDE"], d["GAP_OVER"], d["PIN_STATUS"])
    d["CAL_EV"] = vd.calibrated_ev(d["P_MODEL"], d["P_MARKET"], d["ODDS"])
    d["VERDICT"] = [vd.verdict(s, o, f, g, ce, st, "NBA", e)["level"]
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


def render(st: Any, props: pd.DataFrame, evaluate: Callable[[Mapping[str, Any]], Dict[str, Any]],
           load_text: Callable[[str], Optional[str]], save_text: Callable[[str, str, bool], None],
           name: str = "model_backtest_nba.csv") -> None:
    """🧠 Model backtest expander."""
    key = "mbt_results"
    with st.expander("🧠 Model backtest on those props (0 credits): does the model's edge beat DraftKings?", expanded=False):
        st.caption("Runs your model on each saved historical prop using only game logs from BEFORE that game, then grades its side at "
                   "DraftKings' price and rebuilds the verdict with the saved Pinnacle prices. Opponent, injury and Vegas adjustments are "
                   "off (their data only exists as of today). Uses no Odds API credits.")
        if props is None or props.empty:
            st.info("Run the 💰 historical odds backtest first: this uses the props it saved.")
            return
        if key not in st.session_state:
            st.session_state[key] = from_text(load_text(name))
        res: pd.DataFrame = st.session_state[key]
        graded_props = props[pd.to_numeric(props["ACTUAL"], errors="coerce").notna() & (props["FAV_SIDE"].astype(str) != "")]
        todo = graded_props[~graded_props["PROP_ID"].astype(str).isin(res["PROP_ID"].astype(str))]
        st.caption(f"{len(res)} of {len(graded_props)} graded props with a Pinnacle price evaluated · {len(todo)} to go.")
        c1, c2, c3 = st.columns(3)
        per_run = int(c1.number_input("Props per run", 50, 2000, 400, 50, key="mbt_per_run"))
        if c2.button("▶️ Evaluate next props", key="mbt_run", disabled=todo.empty):
            bar = st.progress(0.0, text="Running the model…")
            base = res.copy()

            def keep(part: pd.DataFrame) -> None:
                save_text(name, to_text(pd.concat([base, part], ignore_index=True)), False)

            new = evaluate_rows(todo.head(per_run), evaluate, lambda i, n: bar.progress(i / max(n, 1), text=f"{i} of {n} props"), keep)
            res = pd.concat([base, new], ignore_index=True) if not base.empty else new
            st.session_state[key] = res
            save_text(name, to_text(res), True)
            bar.empty()
            bad = int((new["ERROR"].fillna("").astype(str) != "").sum())
            st.success(f"Evaluated {len(new)} props" + (f" ({bad} couldn't be evaluated: missing game logs)" if bad else "") + ".")
        if c3.checkbox("Allow reset", key="mbt_allow") and c3.button("🗑️ Reset", key="mbt_reset"):
            st.session_state[key] = pd.DataFrame(columns=RESULT_COLS)
            save_text(name, "", True)
            st.rerun()
        if res.empty:
            return
        tabs = report(with_verdicts(res, props))
        if tabs["verdict"].empty:
            st.info("No graded results yet.")
            return
        st.markdown("**Rebuilt verdicts** (model side, any price)")
        st.dataframe(tabs["verdict"], use_container_width=True, hide_index=True)
        st.markdown("**By model edge** (model chance − DraftKings fair chance; −160 to −100)")
        st.dataframe(tabs["edge"], use_container_width=True, hide_index=True)
        st.markdown("**Model edge × Pinnacle**")
        st.dataframe(tabs["edge_pin"], use_container_width=True, hide_index=True)
        st.markdown("**By stat** (model edge 5+ points)")
        st.dataframe(tabs["stat"], use_container_width=True, hide_index=True)
        st.markdown("**Calibration** (does a 60% model pick win about 60%?)")
        st.dataframe(tabs["calibration"], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download model backtest (CSV)", to_text(with_verdicts(res, props)), file_name="model_backtest_nba_full.csv",
                           key="mbt_dl")
        st.caption("A group has an edge only if WIN_% beats NEEDED_% over a few hundred picks. Calibration: if AVG_MODEL_% is far above "
                   "WIN_%, the model is overconfident and its edges are mostly noise.")
