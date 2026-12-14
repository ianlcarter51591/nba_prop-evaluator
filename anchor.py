"""🧭 Market-anchored model: start from the market's price and move it only by signals that beat the market out of sample.

Math
----
p_mkt    = Pinnacle no-vig P(Over) when Pinnacle priced the prop, else DraftKings' no-vig P(Over).
z_i      = signal i from games BEFORE the game day, standardized with the training mean / sd, clipped to +-3.
logit p  = logit p_mkt + sum_i beta_i * z_i     (logistic regression with the market as a fixed offset, ridge penalty LAMBDA)
Fit      : Newton / IRLS on decided props (pushes dropped), y = 1 if ACTUAL > LINE.
Validate : walk-forward by date. Game days are cut into FOLDS chronological blocks; train on blocks before k, test on block k.
           GAIN = market log-loss - anchored log-loss on the test props (per prop; > 0 means it beats the market).
Select   : forward selection on GAIN. A signal stays only if it adds at least MIN_GAIN and its beta keeps the same sign in every
           test fold. Then the kept set must clear Z = GAIN / SE >= MIN_Z, SE = sd(per-prop log-loss saving) / sqrt(n),
           or nothing is kept (a gain that small is indistinguishable from luck). If nothing passes, the anchored chance IS the market's and every side is -EV at DraftKings (honest PASS).
Live     : p_anchor from the saved fit; EV per side at DraftKings' price; anchored projection mu = L + sigma * PhiInv(p_anchor).
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass, field
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LAMBDA = 2.0                 # ridge penalty on standardized betas
FOLDS = 5                    # chronological blocks (first is training only)
MIN_GAIN = 0.0005            # log-loss gain per prop a signal must add out of sample
MIN_Z = 2.0                  # ...and the whole set's gain must be at least 2 standard errors above 0 (not luck)
CLIP = 3.0
EPS = 1e-4

SIGNALS: Dict[str, str] = {
    "OVER_LEAN": "General lean to the Over (+) or Under (-) beyond the market",
    "L5_VS_LINE": "Median of the last 5 games minus the line, in standard deviations",
    "SEASON_VS_LINE": "This season's average minus the line, in standard deviations",
    "HIT_L10": "Share of the last 10 games over this line, minus 50%",
    "USAGE_TREND": "Minutes / volume in the last 3 games vs the last 10, in standard deviations",
    "N_GAMES": "Games played this season (log)",
    "REST": "Days of rest before the game (capped at 4)",
    "B2B": "Second night of a back-to-back",
    "HOME": "Home game",
}
SPORT_SIGNALS: Dict[str, Tuple[str, ...]] = {
    "NBA": tuple(SIGNALS),
    "NFL": ("OVER_LEAN", "L5_VS_LINE", "SEASON_VS_LINE", "HIT_L10", "USAGE_TREND", "N_GAMES"),
}


# --------------------------------------------------------------------------- signals

def features(logs: pd.DataFrame, stat_col: str, usage_col: Optional[str], line: float, day: Any,
             cur_col: str = "SEASON", cur_value: str = "current", date_col: Optional[str] = "DATE") -> Dict[str, float]:
    """Signals for one prop from `logs` = the player's games BEFORE the game (oldest -> newest). Missing pieces -> NaN."""
    out: Dict[str, float] = {k: np.nan for k in SIGNALS}
    out["OVER_LEAN"] = 1.0
    if logs is None or logs.empty or stat_col not in logs:
        return out
    x = pd.to_numeric(logs[stat_col], errors="coerce").to_numpy(float)
    ok = np.isfinite(x)
    if "MINUTES" in logs:
        ok &= pd.to_numeric(logs["MINUTES"], errors="coerce").fillna(0).to_numpy(float) > 0      # NBA: games actually played
    g = logs[ok]
    x = x[ok]
    if len(x) < 3:
        return out
    cur = (g[cur_col].astype(str) == cur_value).to_numpy() if cur_col in g else np.ones(len(g), bool)
    season = x[cur] if cur.sum() >= 3 else x
    sd = max(float(np.std(x[-20:], ddof=1)) if len(x) >= 3 else 1.0, 0.5)
    line = float(line)
    out["L5_VS_LINE"] = (float(np.median(x[-5:])) - line) / sd
    out["SEASON_VS_LINE"] = (float(np.mean(season)) - line) / sd
    out["HIT_L10"] = float(np.mean(x[-10:] > line)) - 0.5
    out["N_GAMES"] = float(np.log1p(cur.sum()))
    ucol = usage_col if usage_col and usage_col in g else stat_col
    u = pd.to_numeric(g[ucol], errors="coerce").to_numpy(float)
    u = u[np.isfinite(u)]
    if len(u) >= 4:
        out["USAGE_TREND"] = (float(np.mean(u[-3:])) - float(np.mean(u[-10:]))) / max(float(np.std(u[-10:], ddof=1)), 0.5)
    if date_col and date_col in g:
        last = pd.to_datetime(g[date_col].astype(str).str[:10], errors="coerce").max()
        d = pd.to_datetime(str(day)[:10], errors="coerce")
        if pd.notna(last) and pd.notna(d):
            rest = float((d - last).days)
            out["REST"], out["B2B"] = min(rest, 4.0), float(rest <= 1.0)
    return out


def home_flag(game: Any, team_hint: Any = None) -> float:
    """1 / 0 when the player's team is known in 'Away @ Home', else NaN (filled with the mean = no effect)."""
    if not team_hint or "@" not in str(game):
        return np.nan
    away, home = [s.strip().lower() for s in str(game).split("@", 1)]
    t = str(team_hint).strip().lower()
    return 1.0 if t and t in home else 0.0 if t and t in away else np.nan


def market_p_over(props: pd.DataFrame) -> pd.Series:
    """Pinnacle's no-vig P(Over) (0-1) when present, else DraftKings' no-vig P(Over)."""
    pin = pd.to_numeric(props.get("PIN_P_OVER"), errors="coerce") if "PIN_P_OVER" in props else pd.Series(np.nan, index=props.index)
    dk = pd.to_numeric(props.get("DK_P_OVER"), errors="coerce") if "DK_P_OVER" in props else pd.Series(np.nan, index=props.index)
    if dk.isna().all() and {"OVER", "UNDER"} <= set(props.columns):
        dk = pd.Series(100.0 * novig_over(props["OVER"], props["UNDER"]), index=props.index)
    return (pin.fillna(dk) / 100.0).clip(0.02, 0.98)


def implied(american: Any) -> np.ndarray:
    a = np.asarray(pd.to_numeric(pd.Series(np.atleast_1d(american)), errors="coerce"), float)
    return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def decimal(american: Any) -> np.ndarray:
    a = np.asarray(pd.to_numeric(pd.Series(np.atleast_1d(american)), errors="coerce"), float)
    return np.where(a < 0, 1.0 + 100.0 / -a, 1.0 + a / 100.0)


def novig_over(over: Any, under: Any) -> np.ndarray:
    po, pu = implied(over), implied(under)
    return po / (po + pu)


# --------------------------------------------------------------------------- fitting

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sig(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_offset(X: np.ndarray, y: np.ndarray, off: np.ndarray, lam: float = LAMBDA, iters: int = 30) -> np.ndarray:
    """Ridge logistic regression with a fixed offset, by Newton / IRLS. X standardized, no intercept (OVER_LEAN is the intercept)."""
    k = X.shape[1]
    b = np.zeros(k)
    if k == 0:
        return b
    for _ in range(iters):
        p = _sig(off + X @ b)
        w = p * (1 - p)
        grad = X.T @ (y - p) - lam * b
        hess = (X * w[:, None]).T @ X + lam * np.eye(k)
        step = np.linalg.solve(hess, grad)
        b = b + step
        if np.max(np.abs(step)) < 1e-7:
            break
    return b


@dataclass
class Scaler:
    mean: Dict[str, float]
    sd: Dict[str, float]

    @classmethod
    def fit(cls, df: pd.DataFrame, cols: Sequence[str]) -> "Scaler":
        m = {c: float(df[c].mean()) if df[c].notna().any() else 0.0 for c in cols}
        s = {c: float(df[c].std()) if df[c].notna().sum() > 1 and df[c].std() > 0 else 1.0 for c in cols}
        for c in cols:
            if c == "OVER_LEAN":
                m[c], s[c] = 0.0, 1.0                     # the constant: no centering
        return cls(m, s)

    def transform(self, df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
        if not cols:
            return np.zeros((len(df), 0))
        z = np.column_stack([((pd.to_numeric(df[c], errors="coerce") - self.mean[c]) / self.sd[c]).fillna(0.0).to_numpy(float)
                             for c in cols])
        return np.clip(z, -CLIP, CLIP)


def training_frame(feats: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fitting: a market chance, a decided result. Adds Y (Over won) and OFF (market logit)."""
    d = feats.copy()
    for c in ("ACTUAL", "LINE", "P_MKT"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["ACTUAL"].notna() & d["LINE"].notna() & d["P_MKT"].notna() & (d["ACTUAL"] != d["LINE"])]
    d["Y"] = (d["ACTUAL"] > d["LINE"]).astype(float)
    d["OFF"] = _logit(d["P_MKT"].to_numpy(float))
    return d.sort_values("DAY").reset_index(drop=True)


def _folds(days: pd.Series, k: int = FOLDS) -> np.ndarray:
    """Chronological block number (0..k-1) per row, by game day."""
    u = np.sort(days.astype(str).unique())
    block = {d: min(k - 1, int(i * k / max(1, len(u)))) for i, d in enumerate(u)}
    return days.astype(str).map(block).to_numpy(int)


def walk_forward(d: pd.DataFrame, cols: Sequence[str], k: int = FOLDS, lam: float = LAMBDA) -> Dict[str, Any]:
    """Out-of-sample test of `cols`: test log-losses (market, anchored), per-fold betas and the test predictions."""
    fold = _folds(d["DAY"], k)
    y, off = d["Y"].to_numpy(float), d["OFF"].to_numpy(float)
    pred = np.full(len(d), np.nan)
    betas: List[np.ndarray] = []
    for f in range(1, k):
        tr, te = fold < f, fold == f
        if tr.sum() < 30 or te.sum() == 0:
            continue
        sc = Scaler.fit(d[tr], cols)
        b = fit_offset(sc.transform(d[tr], cols), y[tr], off[tr], lam)
        betas.append(b)
        pred[te] = _sig(off[te] + sc.transform(d[te], cols) @ b)
    te = np.isfinite(pred)
    if not te.any():
        return {"n": 0, "market": np.nan, "anchored": np.nan, "gain": np.nan, "se": np.nan, "betas": betas, "pred": pred}
    pm, pa = np.clip(_sig(off[te]), EPS, 1 - EPS), np.clip(pred[te], EPS, 1 - EPS)
    ll = lambda p: -(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    diff = ll(pm) - ll(pa)                                                   # per-prop saving
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else np.nan
    return {"n": int(te.sum()), "market": float(ll(pm).mean()), "anchored": float(ll(pa).mean()), "gain": float(diff.mean()),
            "se": se, "betas": betas, "pred": pred}


def _stable(betas: List[np.ndarray], j: int) -> bool:
    s = np.sign([b[j] for b in betas])
    return len(s) > 0 and bool(np.all(s == s[0])) and s[0] != 0


@dataclass
class AnchorFit:
    """What the app saves and uses live."""
    sport: str
    signals: List[str] = field(default_factory=list)
    beta: List[float] = field(default_factory=list)
    mean: Dict[str, float] = field(default_factory=dict)
    sd: Dict[str, float] = field(default_factory=dict)
    n: int = 0
    test_n: int = 0
    gain: float = 0.0
    se: float = float("nan")
    z_rejected: float = float("nan")
    market_ll: float = float("nan")
    anchored_ll: float = float("nan")
    fitted_at: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: Optional[str]) -> Optional["AnchorFit"]:
        if not text:
            return None
        try:
            return cls(**json.loads(text))
        except (ValueError, TypeError):
            return None

    @property
    def active(self) -> bool:
        return bool(self.signals)

    def predict(self, feats: pd.DataFrame, p_mkt: Any) -> np.ndarray:
        off = _logit(np.asarray(p_mkt, float))
        if not self.active:
            return _sig(off)
        z = Scaler(self.mean, self.sd).transform(feats, self.signals)
        return _sig(off + z @ np.asarray(self.beta, float))

    def contributions(self, feats: Mapping[str, float]) -> pd.DataFrame:
        """Each kept signal's push on the Over, in logit units (+ = toward the Over)."""
        if not self.active:
            return pd.DataFrame(columns=["SIGNAL", "VALUE", "PUSH"])
        f = pd.DataFrame([dict(feats)])
        z = Scaler(self.mean, self.sd).transform(f, self.signals)[0]
        return pd.DataFrame({"SIGNAL": self.signals, "VALUE": [f[s].iloc[0] for s in self.signals],
                             "PUSH": np.round(z * np.asarray(self.beta), 3)})


def select(d: pd.DataFrame, candidates: Sequence[str], k: int = FOLDS, lam: float = LAMBDA,
           min_gain: float = MIN_GAIN) -> Tuple[List[str], pd.DataFrame]:
    """Forward selection on out-of-sample gain. Returns (kept signals, table of every candidate's solo and added gain)."""
    solo = {c: walk_forward(d, [c], k, lam) for c in candidates}
    rows = [{"SIGNAL": c, "WHAT": SIGNALS.get(c, ""), "SOLO_GAIN": r["gain"], "STABLE_SIGN": _stable(r["betas"], 0)} for c, r in solo.items()]
    kept: List[str] = []
    base = 0.0
    added: Dict[str, float] = {}
    pool = [c for c in candidates]
    while pool:
        trials = {c: walk_forward(d, kept + [c], k, lam) for c in pool}
        best = max(trials, key=lambda c: (trials[c]["gain"] if np.isfinite(trials[c]["gain"]) else -np.inf))
        r = trials[best]
        if not np.isfinite(r["gain"]) or r["gain"] - base < min_gain or not _stable(r["betas"], len(kept)):
            break
        added[best] = r["gain"] - base
        base = r["gain"]
        kept.append(best)
        pool.remove(best)
    tab = pd.DataFrame(rows)
    tab["ADDED_GAIN"] = tab["SIGNAL"].map(added)
    tab["KEPT"] = tab["SIGNAL"].isin(kept)
    return kept, tab.sort_values(["KEPT", "SOLO_GAIN"], ascending=[False, False]).reset_index(drop=True)


def fit(feats: pd.DataFrame, sport: str, stamp: str = "", candidates: Optional[Sequence[str]] = None) -> Tuple[AnchorFit, pd.DataFrame, Dict[str, Any]]:
    """Select signals out of sample, then refit the kept ones on everything. Returns (fit, candidate table, test report)."""
    d = training_frame(feats)
    cands = [c for c in (candidates or SPORT_SIGNALS.get(sport, tuple(SIGNALS))) if c in d.columns]
    if len(d) < 100:
        return AnchorFit(sport=sport, n=len(d), fitted_at=stamp), pd.DataFrame(), {"n": 0}
    kept, tab = select(d, cands)
    wf = walk_forward(d, kept)
    z = wf["gain"] / wf["se"] if kept and np.isfinite(wf.get("se", np.nan)) and wf["se"] > 0 else 0.0
    if kept and z < MIN_Z:                                                     # too small to tell from luck: keep nothing
        tab = tab.assign(KEPT=False)
        kept = []
        wf = {**walk_forward(d, kept), "rejected_z": z}
    sc = Scaler.fit(d, kept)
    b = fit_offset(sc.transform(d, kept), d["Y"].to_numpy(float), d["OFF"].to_numpy(float))
    af = AnchorFit(sport=sport, signals=list(kept), beta=[float(v) for v in b], mean={c: sc.mean[c] for c in kept},
                   sd={c: sc.sd[c] for c in kept}, n=len(d), test_n=wf["n"], gain=float(wf["gain"]) if kept else 0.0,
                   se=float(wf.get("se", np.nan)), z_rejected=float(wf.get("rejected_z", np.nan)),
                   market_ll=float(wf["market"]), anchored_ll=float(wf["anchored"]), fitted_at=stamp)
    return af, tab, {**wf, "frame": d}


def test_bets(d: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Out-of-sample bets the anchored chance would make: the side with EV > 0 at DraftKings' price, 1 unit each."""
    t = d.assign(P=pred)
    t = t[np.isfinite(t["P"])]
    if t.empty or not {"OVER", "UNDER"} <= set(t.columns):
        return pd.DataFrame(columns=["BETS", "W", "L", "WIN_%", "ROI_%"])
    ev_o = t["P"] * decimal(t["OVER"]) - 1
    ev_u = (1 - t["P"]) * decimal(t["UNDER"]) - 1
    over = ev_o >= ev_u
    ev = np.where(over, ev_o, ev_u)
    bet = t[ev > 0]
    if bet.empty:
        return pd.DataFrame([{"BETS": 0, "W": 0, "L": 0, "WIN_%": np.nan, "ROI_%": np.nan}])
    o = over[ev > 0]
    win = np.where(o, bet["Y"] == 1, bet["Y"] == 0)
    dec = np.where(o, decimal(bet["OVER"]), decimal(bet["UNDER"]))
    units = np.where(win, dec - 1, -1.0)
    return pd.DataFrame([{"BETS": len(bet), "W": int(win.sum()), "L": int((~win).sum()), "WIN_%": round(100 * win.mean(), 1),
                          "ROI_%": round(100 * units.mean(), 1)}])


# --------------------------------------------------------------------------- live

def anchored_view(af: Optional[AnchorFit], feats: Mapping[str, float], p_mkt_over: float, over: float, under: float,
                  line: float, sd: Optional[float] = None) -> Dict[str, Any]:
    """Anchored P(Over), EV per side at DraftKings' price and the anchored projection mean."""
    f = pd.DataFrame([dict(feats)])
    p = float(af.predict(f, [p_mkt_over])[0]) if af else float(p_mkt_over)
    ev = {"Over": 100.0 * (p * float(decimal(over)[0]) - 1.0), "Under": 100.0 * ((1 - p) * float(decimal(under)[0]) - 1.0)}
    best = max(ev, key=ev.get)
    mu = float(line) + float(sd) * NormalDist().inv_cdf(min(max(p, 0.01), 0.99)) if sd and np.isfinite(sd) else None
    return {"p_over": p, "p_mkt_over": float(p_mkt_over), "ev": ev, "best": best, "edge": ev[best] > 0, "mu": mu,
            "push": af.contributions(feats) if af else pd.DataFrame(), "active": bool(af and af.active)}


def recent_sd(logs: pd.DataFrame, stat_col: str) -> Optional[float]:
    """Spread of the last 20 games (for the anchored projection)."""
    if logs is None or logs.empty or stat_col not in logs:
        return None
    x = pd.to_numeric(logs[stat_col], errors="coerce").dropna().to_numpy(float)[-20:]
    return max(float(np.std(x, ddof=1)), 0.5) if len(x) >= 3 else None


# --------------------------------------------------------------------------- building signals for the backtest props

def build(props: pd.DataFrame, feature_fn: Callable[[Mapping[str, Any]], Dict[str, float]],
          progress: Optional[Callable[[float, str], None]] = None, done: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Signals for every graded backtest prop (resumes: rows already in `done` are kept). Per-prop errors leave NaNs."""
    p = props.copy()
    p["ACTUAL"] = pd.to_numeric(p["ACTUAL"], errors="coerce")
    p = p[p["ACTUAL"].notna()]
    if "STAT" in p:
        p = p[~p["STAT"].astype(str).str.upper().str.contains("ANYTIME")]
    have = set(done["PROP_ID"].astype(str)) if done is not None and not done.empty else set()
    todo = p[~p["PROP_ID"].astype(str).isin(have)]
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(todo.to_dict("records")):
        try:
            f = feature_fn(r)
        except Exception:
            f = {k: np.nan for k in SIGNALS}
        rows.append({"PROP_ID": str(r["PROP_ID"]), **f})
        if progress and (i % 25 == 0 or i == len(todo) - 1):
            progress((i + 1) / max(1, len(todo)), f"{i + 1} of {len(todo)} props")
    new = pd.DataFrame(rows, columns=["PROP_ID", *SIGNALS])
    keep = ["PROP_ID", "DAY", "GAME", "PLAYER", "STAT", "LINE", "OVER", "UNDER", "ACTUAL"]
    base = p[[c for c in keep if c in p.columns]].assign(P_MKT=market_p_over(p).to_numpy(), PROP_ID=p["PROP_ID"].astype(str))
    sig = new if done is None or done.empty else pd.concat([done[["PROP_ID", *[c for c in SIGNALS if c in done]]], new], ignore_index=True)
    return base.merge(sig.drop_duplicates("PROP_ID", keep="last"), on="PROP_ID", how="inner")


# --------------------------------------------------------------------------- page

def render_fit(st: Any, sport: str, props: pd.DataFrame, feature_fn: Callable[[Mapping[str, Any]], Dict[str, float]],
               load_text: Callable[[str], Optional[str]], save_text: Callable[[str, str, bool], None], stamp: str) -> None:
    """🧭 expander in the Backtest tab: build signals for the graded backtest props, then fit and validate."""
    fname, jname = f"anchor_signals_{sport.lower()}.csv", f"anchor_fit_{sport.lower()}.json"
    with st.expander(f"🧭 Market-anchored model ({sport}): which signals beat the market?", expanded=False):
        st.caption("Starts every prop at the market's no-vig chance (Pinnacle, else DraftKings) and tests each signal on LATER days than "
                   "it was fitted on. Only signals that beat the market out of sample are kept and used live. 0 credits.")
        key = f"anchor_sig_{sport}"
        if key not in st.session_state:
            t = load_text(fname)
            st.session_state[key] = pd.read_csv(io.StringIO(t), dtype={"PROP_ID": str, "DAY": str}) if t else pd.DataFrame()
        sig: pd.DataFrame = st.session_state[key]
        graded = int(pd.to_numeric(props.get("ACTUAL"), errors="coerce").notna().sum()) if not props.empty else 0
        st.caption(f"{graded} graded backtest props · signals built for {len(sig)}.")
        c1, c2 = st.columns(2)
        if c1.button("1️⃣ Build signals", key=f"{key}_build", disabled=graded == 0):
            bar = st.progress(0.0, text="Reading game logs…")
            sig = build(props, feature_fn, progress=lambda f, m: bar.progress(min(1.0, f), text=m), done=sig)
            bar.empty()
            st.session_state[key] = sig
            save_text(fname, sig.to_csv(index=False), True)
            st.success(f"Signals ready for {len(sig)} props.")
        if c2.button("2️⃣ Fit & validate", key=f"{key}_fit", disabled=sig.empty):
            af, tab, rep = fit(sig, sport, stamp)
            save_text(jname, af.to_json(), True)
            st.session_state[f"anchor_fit_{sport}"] = af
            st.session_state[f"{key}_report"] = (af, tab, rep)
        if f"{key}_report" not in st.session_state:
            return
        af, tab, rep = st.session_state[f"{key}_report"]
        if rep.get("n", 0) == 0:
            st.info("Need at least 100 graded props with a market price to fit.")
            return
        st.markdown(f"**Out-of-sample test** ({af.test_n} props on later days): market log-loss **{af.market_ll:.4f}** vs "
                    f"anchored **{af.anchored_ll:.4f}** (lower is better).")
        if af.active:
            st.success(f"✅ Kept: {', '.join(af.signals)} (gain {af.gain:.4f} ± {af.se:.4f} per prop). These now adjust the live 🧭 view.")
        elif np.isfinite(af.z_rejected):
            st.warning(f"A signal set improved the test a little (z = {af.z_rejected:.1f}), but under {MIN_Z:g} standard errors: too small "
                       "to tell from luck, so nothing is kept. The live 🧭 view equals the market (PASS).")
        else:
            st.warning("No signal beat the market out of sample. The live 🧭 view will equal the market, so it will say PASS: "
                       "nothing in these signals is something DraftKings hasn't already priced.")
        st.dataframe(tab.round(4), use_container_width=True, hide_index=True)
        st.caption("SOLO_GAIN / ADDED_GAIN = log-loss saved per prop on later days (+ = beats the market). STABLE_SIGN = the signal pushed "
                   "the same way in every test block.")
        st.markdown("**Bets it would have made out of sample** (side with EV > 0 at DraftKings' price, 1 unit each)")
        st.dataframe(test_bets(rep["frame"], rep["pred"]), use_container_width=True, hide_index=True)


def render_live(st: Any, view: Optional[Dict[str, Any]]) -> None:
    """One compact panel under the verdict on the Evaluate tab."""
    if not view:
        return
    ev, b = view["ev"], view["best"]
    mu = f" · anchored projection **{view['mu']:.1f}**" if view.get("mu") is not None else ""
    head = (f"🧭 **Market-anchored:** P(Over) {100 * view['p_over']:.1f}% (market {100 * view['p_mkt_over']:.1f}%){mu} · "
            f"EV at DraftKings: Over {ev['Over']:+.1f}%, Under {ev['Under']:+.1f}%")
    if not view["active"]:
        st.caption(head + " · no tested signal beats the market yet, so this equals the market (PASS).")
    elif view["edge"]:
        st.success(head + f" · ✅ **{b}** has a tested edge.")
    else:
        st.caption(head + " · no edge after tested signals (PASS).")
    if view["active"] and not view["push"].empty:
        st.caption("Pushes (+ = toward the Over): " + ", ".join(f"{r.SIGNAL} {r.PUSH:+.2f}" for r in view["push"].itertuples()))
