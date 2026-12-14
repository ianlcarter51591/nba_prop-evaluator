"""🚨 Stale-line test: when Pinnacle moves and DraftKings doesn't follow, does betting DraftKings win?

Data
----
Late  = the 💰 odds backtest's saved props (DraftKings + Pinnacle LEAD_HOURS before each game, already graded).
Early = one more snapshot EARLY_HOURS before the same games (this module, 10 credits per market per game).

Math (everything at the LATE DraftKings line L, so moved lines compare fairly; pin_check converts other lines)
----
PIN_MOVE = Pinnacle no-vig P(Over | L) late - early, in percentage points (+ = toward the Over)
DK_MOVE  = DraftKings no-vig P(Over | L) late - early
FOLLOW   = DK_MOVE in Pinnacle's direction:  sign(PIN_MOVE) * DK_MOVE
DK_STATUS: FOLLOW < 1 -> "Stale (DK didn't follow)", 1 <= FOLLOW < |PIN_MOVE| / 2 -> "DK partly followed", else "DK followed"
Bet      = Pinnacle's direction (Over if PIN_MOVE > 0) at DraftKings' LATE price, 1 unit; only |PIN_MOVE| >= MIN_MOVE.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import odds_backtest as ob
import pin_check

EARLY_HOURS = 8.0
MIN_MOVE = 2.0
MOVE_BINS = [2.0, 4.0, 6.0, np.inf]
MOVE_LABELS = ["Pinnacle moved 2-4", "Pinnacle moved 4-6", "Pinnacle moved 6+"]
EARLY_COLS = ["EVENT_ID", "PLAYER", "STAT", "E_LINE", "E_OVER", "E_UNDER", "E_PIN_LINE", "E_PIN_OVER", "E_PIN_UNDER"]
LOG_COLS = ["EVENT_ID", "DAY", "MARKET", "COST", "STATUS", "AT"]


def snapshot_at(commence: str, hours: float) -> str:
    t = pd.Timestamp(commence)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return (t - pd.Timedelta(hours=float(hours))).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_early(sport: ob.Sport, event_id: str, commence: str, labels: Sequence[str], hours: float, api_key: str,
                get: ob.Getter) -> Tuple[pd.DataFrame, int, Mapping[str, Any]]:
    """Early DraftKings + Pinnacle pairs for one game (DraftKings' main line, Pinnacle's nearest)."""
    keys = ",".join(sport.markets[l] for l in labels)
    status, body, headers = get(f"{ob.BASE_URL}/sports/{sport.sport_key}/events/{event_id}/odds",
                                {"apiKey": api_key, "date": snapshot_at(commence, hours), "markets": keys, "bookmakers": ob.BOOKS,
                                 "oddsFormat": "american", "dateFormat": "iso"})
    ob._check(status, body)
    pairs = ob.pair(ob.outcomes(body, {sport.markets[l]: l for l in labels}))
    early = pd.DataFrame({"EVENT_ID": str(event_id), "PLAYER": pairs["PLAYER"], "STAT": pairs["STAT"], "E_LINE": pairs["LINE"],
                          "E_OVER": pairs["OVER"], "E_UNDER": pairs["UNDER"], "E_PIN_LINE": pairs["PIN_LINE"],
                          "E_PIN_OVER": pairs["PIN_OVER"], "E_PIN_UNDER": pairs["PIN_UNDER"]}, columns=EARLY_COLS)
    return early, ob._cost(headers, ob.CREDITS_PER_MARKET * len(labels)), headers


@dataclass
class StaleStore:
    log: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=LOG_COLS))
    early: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=EARLY_COLS))

    @property
    def spent(self) -> int:
        return int(pd.to_numeric(self.log["COST"], errors="coerce").fillna(0).sum())

    def done(self) -> set:
        return set(zip(self.log["EVENT_ID"].astype(str), self.log["MARKET"].astype(str)))

    def to_text(self) -> Tuple[str, str]:
        return self.log.to_csv(index=False), self.early.to_csv(index=False)

    @classmethod
    def from_text(cls, log_text: Optional[str], early_text: Optional[str]) -> "StaleStore":
        def read(t: Optional[str], cols: List[str]) -> pd.DataFrame:
            if not t or not t.strip():
                return pd.DataFrame(columns=cols)
            d = pd.read_csv(io.StringIO(t), dtype={"EVENT_ID": str, "DAY": str})
            return d.reindex(columns=cols)
        return cls(read(log_text, LOG_COLS), read(early_text, EARLY_COLS))


def games(late: ob.Store, labels: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Games in the late backtest that have props in `labels`: EVENT_ID, DAY, COMMENCE, oldest first."""
    found = late.log[late.log["KIND"] == "found"][["EVENT_ID", "DAY", "COMMENCE"]].drop_duplicates("EVENT_ID")
    has = late.props[late.props["STAT"].isin(list(labels))]["EVENT_ID"].astype(str).unique()
    g = found[found["EVENT_ID"].astype(str).isin(has) & found["DAY"].astype(str).between(start, end)]
    return g.sort_values(["DAY", "COMMENCE"]).reset_index(drop=True)


def run_batch(sport: ob.Sport, late: ob.Store, store: StaleStore, api_key: str, labels: Sequence[str], start: str, end: str,
              hours: float, batch_budget: int, cap: int, save: Callable[[StaleStore], None], get: Optional[ob.Getter] = None,
              on_headers: Optional[Callable[[Mapping[str, Any]], None]] = None) -> ob.BatchReport:
    """Fetch the early snapshot for every (game, market) not done yet, oldest first, within the batch budget and total cap."""
    rep = ob.BatchReport()
    get = get or ob.http_get
    done = store.done()
    try:
        for g in games(late, labels, start, end).itertuples(index=False):
            need = [l for l in labels if (str(g.EVENT_ID), l) not in done]
            if not need:
                continue
            cost_est = ob.CREDITS_PER_MARKET * len(need)
            if rep.spent + cost_est > batch_budget:
                rep.stopped = f"Batch budget reached ({rep.spent} of {batch_budget} credits)."
                break
            if store.spent + cost_est > cap:
                rep.stopped = f"Total cap reached ({store.spent} of {cap} credits)."
                break
            early, cost, hdr = fetch_early(sport, str(g.EVENT_ID), str(g.COMMENCE), need, hours, api_key, get)
            if on_headers:
                on_headers(hdr)
            store.early = early if store.early.empty else pd.concat([store.early, early], ignore_index=True)
            share = cost / len(need)
            store.log = pd.concat([store.log, pd.DataFrame([{"EVENT_ID": str(g.EVENT_ID), "DAY": str(g.DAY), "MARKET": l, "COST": share,
                                                             "STATUS": f"{int((early['STAT'] == l).sum())} props", "AT": ob._stamp()}
                                                            for l in need], columns=LOG_COLS)], ignore_index=True)
            rep.spent, rep.games, rep.props = rep.spent + cost, rep.games + 1, rep.props + len(early)
            save(store)
        else:
            rep.stopped = rep.stopped or "All games done."
    except ob.HistoricalError as e:
        rep.stopped, rep.errors = str(e), [str(e)]
    except Exception as e:  # network and parsing: keep what was saved
        rep.stopped, rep.errors = f"Error: {e}", [str(e)]
    return rep


def moves(late_props: pd.DataFrame, early: pd.DataFrame) -> pd.DataFrame:
    """Late props joined to their early snapshot with PIN_MOVE, DK_MOVE, FOLLOW, DK_STATUS and the bet side."""
    if late_props.empty or early.empty:
        return pd.DataFrame()
    l = late_props.assign(_K=late_props["PLAYER"].map(pin_check.norm), EVENT_ID=late_props["EVENT_ID"].astype(str))
    e = early.assign(_K=early["PLAYER"].map(pin_check.norm), EVENT_ID=early["EVENT_ID"].astype(str)).drop(columns="PLAYER")
    m = l.merge(e.drop_duplicates(["EVENT_ID", "_K", "STAT"], keep="last"), on=["EVENT_ID", "_K", "STAT"], how="inner")
    num = ["LINE", "OVER", "UNDER", "PIN_P_OVER", "DK_P_OVER", "ACTUAL", *EARLY_COLS[3:]]
    for c in num:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    at = lambda line, o, u, pl, po, pu, s: pin_check.cross(line, o, u, pl, po, pu, s).get("PIN_P_OVER")
    m["E_PIN_P_OVER"] = pd.to_numeric(pd.Series([at(a, b, c, d, e_, f, g) for a, b, c, d, e_, f, g in
                                                 zip(m["LINE"], m["OVER"], m["UNDER"], m["E_PIN_LINE"], m["E_PIN_OVER"], m["E_PIN_UNDER"], m["STAT"])],
                                                index=m.index), errors="coerce")
    m["E_DK_P_OVER"] = pd.to_numeric(pd.Series([at(a, b, c, d, e_, f, g) for a, b, c, d, e_, f, g in
                                                zip(m["LINE"], m["OVER"], m["UNDER"], m["E_LINE"], m["E_OVER"], m["E_UNDER"], m["STAT"])],
                                               index=m.index), errors="coerce")
    m["PIN_MOVE"] = m["PIN_P_OVER"] - m["E_PIN_P_OVER"]
    m["DK_MOVE"] = m["DK_P_OVER"] - m["E_DK_P_OVER"]
    m["FOLLOW"] = np.sign(m["PIN_MOVE"]) * m["DK_MOVE"]
    big = m["PIN_MOVE"].abs()
    m["DK_STATUS"] = np.select([m["FOLLOW"] < 1.0, m["FOLLOW"] < big / 2.0], ["Stale (DK didn't follow)", "DK partly followed"],
                               "DK followed")
    m["SIDE"] = np.where(m["PIN_MOVE"] > 0, "Over", "Under")
    m["ODDS"] = np.where(m["SIDE"] == "Over", m["OVER"], m["UNDER"])
    m["MOVE_BUCKET"] = pd.cut(big, MOVE_BINS, labels=MOVE_LABELS, right=False)
    return m.drop(columns="_K")


def graded_bets(m: pd.DataFrame) -> pd.DataFrame:
    """Bets with |PIN_MOVE| >= MIN_MOVE and a result: WIN/LOSS/PUSH, UNITS at DraftKings' late price, NEED, ODDS_OK."""
    if m.empty:
        return m
    d = m[(m["PIN_MOVE"].abs() >= MIN_MOVE) & m["ACTUAL"].notna() & m["DK_MOVE"].notna() & m["ODDS"].notna()].copy()
    if d.empty:
        return d
    over = d["SIDE"].eq("Over")
    push = d["ACTUAL"].eq(d["LINE"])
    win = np.where(over, d["ACTUAL"] > d["LINE"], d["ACTUAL"] < d["LINE"]) & ~push
    o = d["ODDS"].to_numpy(float)
    dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
    d["WIN"], d["LOSS"], d["PUSH"] = win.astype(int), (~win & ~push).astype(int), push.astype(int)
    d["UNITS"] = np.where(d["WIN"] == 1, dec - 1.0, np.where(d["LOSS"] == 1, -1.0, 0.0))
    d["NEED"] = 100.0 / dec
    d["ODDS_OK"] = d["ODDS"].between(ob.MIN_ODDS, ob.MAX_ODDS)
    return d


def report(m: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    d = graded_bets(m)
    if d.empty:
        empty = ob.summary(pd.DataFrame(), ["DK_STATUS"])
        return {"status": empty, "stale_move": empty, "stale_side": empty, "stale_ok": empty}
    stale = d[d["DK_STATUS"].str.startswith("Stale")]
    return {"status": ob.summary(d, ["DK_STATUS"]), "stale_move": ob.summary(stale, ["MOVE_BUCKET"]),
            "stale_side": ob.summary(stale, ["SIDE"]), "stale_ok": ob.summary(stale[stale["ODDS_OK"]], ["MOVE_BUCKET"])}


def render(st: Any, sport: ob.Sport, api_key: str, default_markets: Sequence[str],
           load_text: Callable[[str], Optional[str]], save_text: Callable[[str, str, bool], None],
           on_headers: Optional[Callable[[Mapping[str, Any]], None]] = None, credits_left: Optional[float] = None) -> None:
    """🚨 Stale-line test expander (needs the 💰 odds backtest's saved and graded props)."""
    late: Optional[ob.Store] = st.session_state.get(f"obt_{sport.name}")
    key, base = f"stale_{sport.name}", f"stale_{sport.name.lower()}"
    with st.expander(f"🚨 Stale-line test ({sport.name}): Pinnacle moved, DraftKings didn't. Does it win?", expanded=False):
        st.caption(f"Adds an earlier snapshot to the 💰 backtest's games and grades DraftKings bets in the direction Pinnacle moved. "
                   f"Cost: {ob.CREDITS_PER_MARKET} credits per market per game. Progress is saved after every game.")
        if late is None or late.props.empty:
            st.info("Run the 💰 historical odds backtest first: this test reuses its games, late prices and results.")
            return
        if key not in st.session_state:
            st.session_state[key] = StaleStore.from_text(load_text(f"{base}_log.csv"), load_text(f"{base}_early.csv"))
        store: StaleStore = st.session_state[key]

        def save(s: StaleStore, force: bool = False) -> None:
            lt, et = s.to_text()
            save_text(f"{base}_log.csv", lt, force)
            save_text(f"{base}_early.csv", et, force)

        have = [m for m in sport.markets if m in set(late.props["STAT"].astype(str))]
        labels = st.multiselect("Markets", have, default=[m for m in default_markets if m in have], key=f"{key}_mk")
        days = late.props["DAY"].astype(str)
        c1, c2, c3 = st.columns(3)
        start = str(c1.date_input("From", pd.Timestamp(days.min()).date(), key=f"{key}_from"))
        end = str(c2.date_input("To", pd.Timestamp(days.max()).date(), key=f"{key}_to"))
        hours = float(c3.number_input("Early snapshot (hours before)", 4.0, 24.0, EARLY_HOURS, 1.0, key=f"{key}_hrs"))
        c4, c5 = st.columns(2)
        batch = int(c4.number_input("Credits per batch", 50, 5000, 1000, 50, key=f"{key}_batch"))
        cap = int(c5.number_input("Total cap", 50, 20000, 3000, 50, key=f"{key}_cap"))
        todo = games(late, labels, start, end)
        left_n = sum(1 for e in todo["EVENT_ID"].astype(str) for l in labels if (e, l) not in store.done())
        acct = f" · account: {credits_left:,.0f} left" if credits_left is not None else ""
        st.caption(f"{len(todo)} games in range · about {left_n * ob.CREDITS_PER_MARKET:,} credits to finish · spent so far "
                   f"{store.spent:,} of {cap:,}{acct}.")
        if st.button("▶️ Run next batch", key=f"{key}_run", disabled=not api_key or not labels):
            with st.spinner("Pulling early prices…"):
                rep = run_batch(sport, late, store, api_key, labels, start, end, hours, batch, cap, save, on_headers=on_headers)
            save(store, True)
            (st.error if rep.errors else st.success)(f"Batch done: {rep.games} games, {rep.props} props, {rep.spent} credits. {rep.stopped}")
        m = moves(late.props, store.early)
        if m.empty:
            st.info("No early prices yet. Press ▶️ Run next batch.")
            return
        tabs = report(m)
        st.caption(f"{len(m)} props with both snapshots · {int((m['PIN_MOVE'].abs() >= MIN_MOVE).sum())} where Pinnacle moved "
                   f"{MIN_MOVE:g}+ points.")
        st.markdown("**Did DraftKings follow Pinnacle?** (bet Pinnacle's direction at DraftKings' late price, 1 unit, any price)")
        st.dataframe(tabs["status"], use_container_width=True, hide_index=True)
        st.markdown("**Stale lines by size of Pinnacle's move**")
        st.dataframe(tabs["stale_move"], use_container_width=True, hide_index=True)
        st.markdown("**Stale lines at −160 to −100 only** (your price rule)")
        st.dataframe(tabs["stale_ok"], use_container_width=True, hide_index=True)
        st.markdown("**Stale lines: Over vs Under**")
        st.dataframe(tabs["stale_side"], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download stale-line data (CSV)", m.to_csv(index=False), file_name=f"{base}_moves.csv", key=f"{key}_dl")
        st.caption("An edge shows up as WIN_% above NEEDED_% for 'Stale' over a few hundred bets, ideally growing with the size of the move.")
