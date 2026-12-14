"""Historical odds backtest: do Pinnacle-vs-DraftKings gaps win at DraftKings' price? (paid Odds API key; NBA and NFL apps).

Logic
-----
Data   : for each past game, ONE snapshot of DraftKings + Pinnacle player props LEAD_HOURS before the start.
         Cost (The Odds API): listing a day's games = 1 credit; one game's props = 10 credits x number of markets.
Gap    : pin_check.cross() gives Pinnacle's no-vig Over chance at DraftKings' line (same line, or converted like the live app)
         and DraftKings' no-vig Over chance.  GAP_OVER = PIN_P_OVER - DK_P_OVER (percentage points).
         The side Pinnacle favors (FAV_SIDE) is Over if GAP_OVER > 0 else Under;  GAP = |GAP_OVER|.
Grade  : the app's own game-log grader supplies ACTUAL.  Win = ACTUAL beats DraftKings' line on FAV_SIDE; equal = push.
Money  : 1 unit at DraftKings' price for FAV_SIDE: win -> decimal - 1, loss -> -1, push -> 0.
         NEEDED_% = mean(100 / decimal) over decided picks = break-even win % at those prices.
Guard  : before every call, spent_in_batch + next_cost <= batch budget AND spent_total + next_cost <= cap; the real cost is read
         back from the x-requests-last header.  Progress (log + props) is saved after every game so a restart wastes nothing.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import pin_check

BASE_URL = "https://api.the-odds-api.com/v4/historical"
ET = ZoneInfo("America/New_York")
BOOKS = "draftkings,pinnacle"
LEAD_HOURS = 2.0
LIST_HOUR_UTC = 13                     # list a day's games at 8-9 AM ET (before any NFL London kickoff)
CREDITS_PER_MARKET = 10
CREDITS_PER_LISTING = 1
MIN_ODDS, MAX_ODDS = -160.0, -100.0    # the user's price rules
GAP_BINS = [0.0, 1.0, 2.5, 5.0, np.inf]
GAP_LABELS = ["Flat (<1)", "Agrees 1-2.5 (your rule)", "Big gap 2.5-5", "Huge gap >5"]
LOG_COLS = ["KIND", "DAY", "EVENT_ID", "GAME", "COMMENCE", "COST", "STATUS", "AT", "MARKETS"]   # MARKETS: "|"-joined labels a game fetch asked for
PROP_COLS = ["PROP_ID", "DAY", "EVENT_ID", "GAME", "PLAYER", "STAT", "LINE", "OVER", "UNDER", "PIN_LINE", "PIN_OVER", "PIN_UNDER",
             "PIN_STATUS", "PIN_P_OVER", "DK_P_OVER", "GAP_OVER", "FAV_SIDE", "GAP", "FAV_ODDS", "ACTUAL"]

Getter = Callable[[str, Mapping[str, Any]], Tuple[int, Any, Mapping[str, Any]]]


@dataclass(frozen=True)
class Sport:
    """Per-app settings."""

    name: str                              # "NBA" | "NFL"
    sport_key: str                         # The Odds API sport key
    markets: Mapping[str, str]             # stat label (as the app's grader expects) -> Odds API market key
    default_markets: Tuple[str, ...]
    default_start: date
    default_end: date
    default_cap: int
    store_name: str = field(default="")

    @property
    def file(self) -> str:
        """Base name of the saved files."""
        return self.store_name or f"odds_backtest_{self.name.lower()}"


class HistoricalError(Exception):
    """API refused the request (bad key, free plan, or out of credits)."""


# --------------------------------------------------------------------------- HTTP

def http_get(url: str, params: Mapping[str, Any]) -> Tuple[int, Any, Mapping[str, Any]]:
    """GET -> (status, json or text, headers)."""
    r = requests.get(url, params=dict(params), timeout=25)
    try:
        body: Any = r.json()
    except ValueError:
        body = r.text
    return r.status_code, body, r.headers


def _cost(headers: Mapping[str, Any], estimate: int) -> int:
    """Credits the call really used (x-requests-last), else the estimate."""
    try:
        return int(float(headers.get("x-requests-last")))       # type: ignore[arg-type]
    except (TypeError, ValueError):
        return estimate


def _check(status: int, body: Any) -> None:
    """Raise a readable HistoricalError for refused calls."""
    if status == 200:
        return
    msg = body.get("message", "") if isinstance(body, dict) else str(body)[:200]
    if status in (401, 403) or "plan" in msg.lower() or "historical" in msg.lower():
        raise HistoricalError(f"The Odds API refused historical odds ({status}): {msg}. Historical odds need a PAID plan key "
                              "in ODDS_API_KEY.")
    if status == 429 or "quota" in msg.lower() or "credits" in msg.lower():
        raise HistoricalError(f"Out of credits or rate-limited ({status}): {msg}")
    raise HistoricalError(f"The Odds API error ({status}): {msg}")


def list_day(sport: Sport, day: date, api_key: str, get: Getter = http_get) -> Tuple[pd.DataFrame, int, Mapping[str, Any]]:
    """Games that start on `day` (ET): EVENT_ID, GAME, COMMENCE (UTC ISO). Costs 1 credit."""
    at = datetime(day.year, day.month, day.day, LIST_HOUR_UTC, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status, body, headers = get(f"{BASE_URL}/sports/{sport.sport_key}/events", {"apiKey": api_key, "date": at, "dateFormat": "iso"})
    _check(status, body)
    rows = (body or {}).get("data") or [] if isinstance(body, dict) else []
    ev = pd.DataFrame([{"EVENT_ID": e.get("id"), "GAME": f"{e.get('away_team', '')} @ {e.get('home_team', '')}",
                        "COMMENCE": e.get("commence_time")} for e in rows], columns=["EVENT_ID", "GAME", "COMMENCE"])
    if not ev.empty:
        et_day = pd.to_datetime(ev["COMMENCE"], utc=True, errors="coerce").dt.tz_convert(ET).dt.date
        ev = ev[et_day == day].drop_duplicates("EVENT_ID").reset_index(drop=True)
    return ev, _cost(headers, CREDITS_PER_LISTING), headers


def snapshot_time(commence: str) -> str:
    """ISO time LEAD_HOURS before the start."""
    t = pd.Timestamp(commence)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return (t - pd.Timedelta(hours=LEAD_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_game(sport: Sport, event_id: str, commence: str, labels: Sequence[str], api_key: str,
               get: Getter = http_get) -> Tuple[Any, int, Mapping[str, Any]]:
    """Raw historical props payload for one game. Costs 10 credits x markets."""
    keys = ",".join(sport.markets[l] for l in labels)
    status, body, headers = get(f"{BASE_URL}/sports/{sport.sport_key}/events/{event_id}/odds",
                                {"apiKey": api_key, "date": snapshot_time(commence), "markets": keys, "bookmakers": BOOKS,
                                 "oddsFormat": "american", "dateFormat": "iso"})
    _check(status, body)
    return body, _cost(headers, CREDITS_PER_MARKET * len(labels)), headers


# --------------------------------------------------------------------------- parsing

def _implied(american: pd.Series) -> pd.Series:
    """American odds -> implied probability (vectorized)."""
    a = pd.to_numeric(american, errors="coerce")
    return pd.Series(np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0)), index=a.index)


DK_YES_HOLD = 1.20        # a Yes-only book (DraftKings anytime TD) prices the missing No with this much hold, like the live app
SHARP_YES_HOLD = 1.06     # Pinnacle's hold when it posts Yes only


def is_yes_market(stat: Any) -> bool:
    """Yes/No markets (anytime TD scorer): the bet is Yes, graded as ACTUAL > 0.5."""
    return "ANYTIME" in str(stat).upper()


def estimated_no(yes: pd.Series, hold: Any) -> np.ndarray:
    """American price for the missing No side: (1 - P(Yes)) x hold, capped at 95%."""
    p_yes = _implied(pd.to_numeric(yes, errors="coerce")).to_numpy()
    p_no = np.clip(np.maximum(1.0 - p_yes, 0.05) * np.asarray(hold, dtype=float), None, 0.95)
    return np.round(np.where(p_no >= 0.5, -100.0 * p_no / (1.0 - p_no), 100.0 * (1.0 - p_no) / p_no))


def outcomes(payload: Any, market_to_label: Mapping[str, str]) -> pd.DataFrame:
    """Payload -> one row per (BOOK, PLAYER, STAT, LINE) with OVER and UNDER prices; MAIN marks each book's main line."""
    data = payload.get("data", payload) if isinstance(payload, dict) else {}
    rows: List[Dict[str, Any]] = [
        {"BOOK": b.get("key"), "PLAYER": o.get("description") or "", "STAT": market_to_label.get(m.get("key"), ""),
         "SIDE": str(o.get("name", "")).title(), "LINE": o.get("point"), "PRICE": o.get("price")}
        for b in (data or {}).get("bookmakers", []) or [] for m in b.get("markets", []) or [] for o in m.get("outcomes", []) or []
    ]
    cols = ["BOOK", "PLAYER", "STAT", "LINE", "OVER", "UNDER", "MAIN"]
    if not rows:
        return pd.DataFrame(columns=cols)
    o = pd.DataFrame(rows)
    o = o[o["STAT"] != ""]
    if o.empty:
        return pd.DataFrame(columns=cols)
    yes_no = o["SIDE"].isin(["Yes", "No"])                       # anytime TD: Yes = Over 0.5, No = Under 0.5
    o["SIDE"] = o["SIDE"].replace({"Yes": "Over", "No": "Under"})
    o["LINE"] = pd.to_numeric(o["LINE"], errors="coerce")
    o.loc[yes_no & o["LINE"].isna(), "LINE"] = 0.5
    o = o[o["SIDE"].isin(["Over", "Under"]) & (o["STAT"] != "") & (o["PLAYER"] != "")]
    w = o.pivot_table(index=["BOOK", "PLAYER", "STAT", "LINE"], columns="SIDE", values="PRICE", aggfunc="first").reset_index()
    w.columns.name = None
    w = w.rename(columns={"Over": "OVER", "Under": "UNDER"})
    for c in ("OVER", "UNDER"):
        if c not in w:
            w[c] = np.nan
    if w.empty:
        return pd.DataFrame(columns=cols)
    yes_only = (w["STAT"].map(is_yes_market).astype(bool) & w["OVER"].notna() & w["UNDER"].isna()).to_numpy()
    juice = np.where(w["BOOK"].eq("draftkings"), DK_YES_HOLD, SHARP_YES_HOLD)
    if yes_only.any():
        w.loc[yes_only, "UNDER"] = estimated_no(w.loc[yes_only, "OVER"], juice[yes_only])
    w = w.dropna(subset=["OVER", "UNDER"])
    w["_BAL"] = (_implied(w["OVER"]) - _implied(w["UNDER"])).abs()
    w["MAIN"] = w.groupby(["BOOK", "PLAYER", "STAT"])["_BAL"].transform("min").eq(w["_BAL"])
    return w.drop(columns="_BAL")[cols]


def pair(outs: pd.DataFrame) -> pd.DataFrame:
    """DraftKings main line per player/stat joined to Pinnacle's nearest line, plus the gap (see module notes)."""
    cols = ["PLAYER", "STAT", "LINE", "OVER", "UNDER", "PIN_LINE", "PIN_OVER", "PIN_UNDER", "PIN_STATUS", "PIN_P_OVER", "DK_P_OVER",
            "GAP_OVER", "FAV_SIDE", "GAP", "FAV_ODDS"]
    if outs.empty:
        return pd.DataFrame(columns=cols)
    dk = outs[(outs["BOOK"] == "draftkings") & outs["MAIN"]].drop_duplicates(["PLAYER", "STAT"])
    pin = outs[outs["BOOK"] == "pinnacle"].copy()
    if dk.empty:
        return pd.DataFrame(columns=cols)
    dk = dk.assign(_K=dk["PLAYER"].map(pin_check.norm))
    pin = pin.assign(_K=pin["PLAYER"].map(pin_check.norm)).rename(columns={"LINE": "PIN_LINE", "OVER": "PIN_OVER", "UNDER": "PIN_UNDER"})
    m = dk.merge(pin[["_K", "STAT", "PIN_LINE", "PIN_OVER", "PIN_UNDER"]], on=["_K", "STAT"], how="left")
    m["_D"] = (m["PIN_LINE"] - m["LINE"]).abs().fillna(np.inf)
    m = m.sort_values("_D").drop_duplicates(["PLAYER", "STAT"]).sort_index()
    cx = [pin_check.cross(l, o, u, pl, po, pu, s) for l, o, u, pl, po, pu, s in
          zip(m["LINE"], m["OVER"], m["UNDER"], m["PIN_LINE"], m["PIN_OVER"], m["PIN_UNDER"], m["STAT"])]
    m["PIN_STATUS"] = [c["STATUS"] for c in cx]
    m["PIN_P_OVER"] = pd.to_numeric(pd.Series([c["PIN_P_OVER"] for c in cx], index=m.index), errors="coerce")
    m["DK_P_OVER"] = pd.to_numeric(pd.Series([c["DK_P_OVER"] for c in cx], index=m.index), errors="coerce")
    m["GAP_OVER"] = m["PIN_P_OVER"] - m["DK_P_OVER"]
    m["FAV_SIDE"] = np.where(m["GAP_OVER"].isna(), "", np.where(m["GAP_OVER"] > 0, "Over", "Under"))
    m["GAP"] = m["GAP_OVER"].abs()
    m["FAV_ODDS"] = np.where(m["FAV_SIDE"] == "Over", m["OVER"], np.where(m["FAV_SIDE"] == "Under", m["UNDER"], np.nan))
    return m[cols].reset_index(drop=True)


# --------------------------------------------------------------------------- store

@dataclass
class Store:
    """Saved progress: a call LOG (listings + games, with their cost) and the PROPS found."""

    log: pd.DataFrame
    props: pd.DataFrame

    @classmethod
    def empty(cls) -> "Store":
        return cls(pd.DataFrame(columns=LOG_COLS), pd.DataFrame(columns=PROP_COLS))

    @property
    def spent(self) -> int:
        """Credits used so far."""
        return int(pd.to_numeric(self.log["COST"], errors="coerce").fillna(0).sum())

    def listed_days(self) -> set:
        return set(self.log.loc[self.log["KIND"] == "list", "DAY"].astype(str))

    def fetched_events(self) -> set:
        return set(self.log.loc[self.log["KIND"] == "game", "EVENT_ID"].astype(str))

    def fetched_markets(self) -> Dict[str, set]:
        """Markets already pulled per game: the MARKETS each fetch asked for, plus (older saves without MARKETS) the stats it saved."""
        g = self.log[self.log["KIND"] == "game"]
        asked = (g.assign(_M=g["MARKETS"].fillna("").astype(str).str.split("|")).explode("_M")
                 .loc[lambda d: d["_M"] != "", ["EVENT_ID", "_M"]])
        saved = self.props[["EVENT_ID", "STAT"]].rename(columns={"STAT": "_M"})
        both = pd.concat([asked, saved], ignore_index=True).astype(str)
        out: Dict[str, set] = {str(e): set() for e in g["EVENT_ID"].astype(str)}
        for e, m in both.groupby("EVENT_ID")["_M"]:
            out[str(e)] = set(m)
        return out

    def pending_games(self, labels: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Listed games still missing any of `labels` (any fetch at all when None), oldest first; MISSING = labels to pull."""
        g = self.log[self.log["KIND"] == "found"].sort_values(["DAY", "COMMENCE"]).drop_duplicates("EVENT_ID").copy()
        have = self.fetched_markets()
        want = list(labels or [])
        g["MISSING"] = [tuple(l for l in want if l not in have.get(str(e), set())) if want else (() if str(e) in have else ("*",))
                        for e in g["EVENT_ID"].astype(str)]
        return g[g["MISSING"].map(len) > 0]

    def empty_games(self) -> int:
        """Games fetched that returned no DraftKings props at all."""
        g = self.log[self.log["KIND"] == "game"]
        return int(len(set(g["EVENT_ID"].astype(str)) - set(self.props["EVENT_ID"].astype(str))))

    def to_text(self) -> Tuple[str, str]:
        return self.log.to_csv(index=False), self.props.to_csv(index=False)

    @classmethod
    def from_text(cls, log_text: Optional[str], props_text: Optional[str]) -> "Store":
        def read(t: Optional[str], cols: List[str]) -> pd.DataFrame:
            if not t or not t.strip():
                return pd.DataFrame(columns=cols)
            d = pd.read_csv(io.StringIO(t), dtype={"EVENT_ID": str, "DAY": str, "PROP_ID": str})
            for c in cols:
                if c not in d:
                    d[c] = np.nan
            return d[cols]
        return cls(read(log_text, LOG_COLS), read(props_text, PROP_COLS))


def _stamp() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M")


def _append(df: pd.DataFrame, rows: List[Dict[str, Any]], cols: List[str]) -> pd.DataFrame:
    add = pd.DataFrame(rows, columns=cols)
    return add if df.empty else pd.concat([df, add], ignore_index=True)


# --------------------------------------------------------------------------- runner

@dataclass
class BatchReport:
    """What one batch did."""

    spent: int = 0
    games: int = 0
    props: int = 0
    stopped: str = ""
    errors: List[str] = field(default_factory=list)


def run_batch(sport: Sport, store: Store, api_key: str, start: date, end: date, labels: Sequence[str], batch_budget: int,
              cap: int, save: Callable[[Store], None], get: Optional[Getter] = None,
              on_headers: Optional[Callable[[Mapping[str, Any]], None]] = None,
              progress: Optional[Callable[[str], None]] = None) -> BatchReport:
    """List unlisted days, then fetch unfetched games, oldest first, until the batch budget, the cap or the range runs out."""
    rep = BatchReport()
    get = get or http_get                     # looked up at call time (tests and retries can swap it)
    if not labels:
        rep.stopped = "Pick at least one market."
        return rep

    def room(next_cost: int) -> bool:
        if rep.spent + next_cost > batch_budget:
            rep.stopped = f"Batch budget reached ({rep.spent} of {batch_budget} credits)."
            return False
        if store.spent + next_cost > cap:
            rep.stopped = f"Total cap reached ({store.spent} of {cap} credits)."
            return False
        return True

    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    try:
        while True:
            pend = store.pending_games(labels)
            pend = pend[pend["DAY"].astype(str).between(start.isoformat(), end.isoformat())]
            if not pend.empty:
                g = pend.iloc[0]
                need = list(g["MISSING"])              # only the markets this game doesn't have yet
                if not room(CREDITS_PER_MARKET * len(need)):
                    break
                if progress:
                    progress(f"{g['DAY']} · {g['GAME']} · {', '.join(need)}")
                body, cost, hdr = fetch_game(sport, str(g["EVENT_ID"]), str(g["COMMENCE"]), need, api_key, get)
                if on_headers:
                    on_headers(hdr)
                pairs = pair(outcomes(body, {sport.markets[l]: l for l in need}))      # only the markets asked for: no duplicates
                pairs.insert(0, "GAME", g["GAME"])
                pairs.insert(0, "EVENT_ID", str(g["EVENT_ID"]))
                pairs.insert(0, "DAY", str(g["DAY"]))
                pairs.insert(0, "PROP_ID", pairs["EVENT_ID"] + "|" + pairs["PLAYER"].astype(str) + "|" + pairs["STAT"].astype(str))
                pairs["ACTUAL"] = np.nan
                store.props = pairs[PROP_COLS] if store.props.empty else pd.concat([store.props, pairs[PROP_COLS]], ignore_index=True)
                store.log = _append(store.log, [{"KIND": "game", "DAY": str(g["DAY"]), "EVENT_ID": str(g["EVENT_ID"]), "GAME": g["GAME"],
                                                 "COMMENCE": g["COMMENCE"], "COST": cost, "STATUS": f"{len(pairs)} props", "AT": _stamp(),
                                                 "MARKETS": "|".join(need)}],
                                    LOG_COLS)
                rep.spent, rep.games, rep.props = rep.spent + cost, rep.games + 1, rep.props + len(pairs)
                save(store)
                continue
            todo = [d for d in days if d.isoformat() not in store.listed_days()]
            if not todo:
                rep.stopped = rep.stopped or "Date range finished."
                break
            if not room(CREDITS_PER_LISTING):
                break
            d = todo[0]
            if progress:
                progress(f"Listing games on {d.isoformat()}")
            ev, cost, hdr = list_day(sport, d, api_key, get)
            if on_headers:
                on_headers(hdr)
            rows = [{"KIND": "list", "DAY": d.isoformat(), "EVENT_ID": "", "GAME": "", "COMMENCE": "", "COST": cost,
                     "STATUS": f"{len(ev)} games", "AT": _stamp()}]
            rows += [{"KIND": "found", "DAY": d.isoformat(), "EVENT_ID": str(e.EVENT_ID), "GAME": e.GAME, "COMMENCE": e.COMMENCE,
                      "COST": 0, "STATUS": "", "AT": _stamp()} for e in ev.itertuples(index=False)]
            store.log = _append(store.log, rows, LOG_COLS)
            rep.spent += cost
            save(store)
    except HistoricalError as e:
        rep.stopped = str(e)
        rep.errors.append(str(e))
    except requests.RequestException as e:
        rep.stopped = f"Network error: {e}"
        rep.errors.append(str(e))
    return rep


def grade(store: Store, grade_fn: Callable[[pd.DataFrame], pd.Series], today: str, chunk_players: int = 20,
          progress: Optional[Callable[[float, str], None]] = None, errors: Optional[List[str]] = None) -> int:
    """Fill ACTUAL for ungraded props on days before `today` with the app's grader, a few players at a time. Returns rows graded.
    Props need a Pinnacle side, except Yes markets (anytime TD), which are graded as Yes bets either way. Grader errors go to `errors`."""
    p = store.props
    priced = p["FAV_SIDE"].fillna("").astype(str).isin(["Over", "Under"]) | p["STAT"].map(is_yes_market)
    due = p[p["ACTUAL"].isna() & (p["DAY"].astype(str) < today) & priced]
    players = list(dict.fromkeys(due["PLAYER"]))
    done = 0
    for i in range(0, len(players), max(1, chunk_players)):
        names = players[i:i + chunk_players]
        part = due[due["PLAYER"].isin(names)][["PROP_ID", "PLAYER", "STAT", "DAY"]]
        try:
            act = pd.to_numeric(grade_fn(part), errors="coerce")
        except Exception as e:  # one bad chunk must not stop the rest; say why
            act = pd.Series(dtype=float)
            if errors is not None:
                errors.append(f"{', '.join(map(str, names[:3]))}…: {type(e).__name__}: {e}")
        act = act.dropna()
        if len(act):
            idx = p["PROP_ID"].isin(act.index)
            p.loc[idx, "ACTUAL"] = p.loc[idx, "PROP_ID"].map(act).to_numpy()
            done += int(idx.sum())
        if progress:
            progress(min(1.0, (i + len(names)) / max(1, len(players))), f"Graded {done} props")
    store.props = p
    return done


# --------------------------------------------------------------------------- results

def results(props: pd.DataFrame) -> pd.DataFrame:
    """Graded props with the side Pinnacle favors: WIN/LOSS/PUSH, UNITS at DraftKings' price, GAP_BUCKET, ODDS_OK."""
    d = props.copy()
    for c in ("LINE", "ACTUAL", "GAP", "FAV_ODDS"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["ACTUAL"].notna() & d["GAP"].notna() & d["FAV_SIDE"].isin(["Over", "Under"]) & ~d["STAT"].map(is_yes_market)]
    over = d["FAV_SIDE"].eq("Over")
    push = d["ACTUAL"].eq(d["LINE"])
    win = np.where(over, d["ACTUAL"] > d["LINE"], d["ACTUAL"] < d["LINE"]) & ~push
    o = d["FAV_ODDS"]
    dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
    d["WIN"], d["LOSS"], d["PUSH"] = win.astype(int), (~win & ~push).astype(int), push.astype(int)
    d["UNITS"] = np.where(d["WIN"] == 1, dec - 1.0, np.where(d["LOSS"] == 1, -1.0, 0.0))
    d["NEED"] = 100.0 / dec
    d["GAP_BUCKET"] = pd.cut(d["GAP"], GAP_BINS, labels=GAP_LABELS, right=False)
    d["ODDS_OK"] = o.between(MIN_ODDS, MAX_ODDS)
    return d


TD_EV_BINS = [-np.inf, 0.0, 5.0, 10.0, np.inf]
TD_EV_LABELS = ["Pinnacle says -EV", "0-5% +EV", "5-10% +EV", "10%+ +EV"]


def td_results(props: pd.DataFrame) -> pd.DataFrame:
    """Graded anytime-TD props, always the YES side at DraftKings' Yes price (the bet you can actually place).
    PIN_EV_YES = Pinnacle's no-vig Yes chance x DraftKings' decimal Yes price - 1, in %; TD_BUCKET groups it."""
    d = props[props["STAT"].map(is_yes_market)].copy()
    for c in ("LINE", "ACTUAL", "OVER", "PIN_P_OVER"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["ACTUAL"].notna() & d["OVER"].notna()]
    o = d["OVER"]
    dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
    win = d["ACTUAL"] > 0.5
    d["WIN"], d["LOSS"], d["PUSH"] = win.astype(int), (~win).astype(int), 0
    d["UNITS"] = np.where(win, dec - 1.0, -1.0)
    d["NEED"] = 100.0 / dec
    d["PIN_EV_YES"] = (d["PIN_P_OVER"] / 100.0 * dec - 1.0) * 100.0
    d["TD_BUCKET"] = np.where(d["PIN_EV_YES"].isna(), "No Pinnacle price",
                              pd.cut(d["PIN_EV_YES"], TD_EV_BINS, labels=TD_EV_LABELS, right=False).astype(str))
    d["ALL"] = "Every DraftKings Yes"
    d["PRICE_BAND"] = pd.cut(o, [-np.inf, -150, 100, 200, 350, np.inf],
                             labels=["-150 or shorter", "-149 to +100", "+101 to +200", "+201 to +350", "+351 and longer"])
    return d


def summary(d: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """PICKS, W, L, P, WIN_%, NEEDED_%, UNITS, ROI_% per group (1 unit each)."""
    cols = list(by) + ["PICKS", "W", "L", "P", "WIN_%", "NEEDED_%", "UNITS", "ROI_%"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    g = d.groupby(list(by), observed=True)
    out = g.agg(PICKS=("WIN", "size"), W=("WIN", "sum"), L=("LOSS", "sum"), P=("PUSH", "sum"), UNITS=("UNITS", "sum")).reset_index()
    need = d[d["PUSH"] == 0].groupby(list(by), observed=True)["NEED"].mean().rename("NEEDED_%").reset_index()
    out = out.merge(need, on=list(by), how="left")
    dec_n = out["W"] + out["L"]
    out["WIN_%"] = (100.0 * out["W"] / dec_n.where(dec_n > 0)).round(1)
    out["NEEDED_%"] = out["NEEDED_%"].round(1)
    out["ROI_%"] = (100.0 * out["UNITS"] / out["PICKS"]).round(1)
    out["UNITS"] = out["UNITS"].round(2)
    return out[cols]


def report(props: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The tables the page shows (all on the side Pinnacle favors, -160 to -100 unless noted)."""
    d = results(props)
    ok = d[d["ODDS_OK"]]
    agree = ok[ok["GAP"] >= 1.0]
    big = ok[ok["GAP"] >= 2.5]
    return {
        "gap": summary(ok, ["GAP_BUCKET"]),
        "gap_status": summary(big.assign(LINE_TYPE=np.where(big["PIN_STATUS"] == "Converted line", "Converted line", "Same line")),
                              ["GAP_BUCKET", "LINE_TYPE"]),
        "stat": summary(agree, ["STAT", "GAP_BUCKET"]),
        "side": summary(agree, ["FAV_SIDE", "GAP_BUCKET"]),
        "all_odds": summary(d, ["GAP_BUCKET"]),
        **_td_tables(td_results(props)),
    }


def _td_tables(t: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Anytime-TD Yes tables: overall, by Pinnacle EV, by DraftKings price."""
    return {"td_all": summary(t, ["ALL"]), "td_ev": summary(t, ["TD_BUCKET"]), "td_price": summary(t, ["PRICE_BAND"])}


# --------------------------------------------------------------------------- page

def render(st: Any, sport: Sport, api_key: str, grade_fn: Callable[[pd.DataFrame], pd.Series], today: str,
           load_text: Callable[[str], Optional[str]], save_text: Callable[[str, str, bool], None],
           on_headers: Optional[Callable[[Mapping[str, Any]], None]] = None, credits_left: Optional[float] = None) -> None:
    """💰 Historical odds backtest expander."""
    key = f"obt_{sport.name}"
    with st.expander(f"💰 Historical odds backtest ({sport.name}): do Pinnacle gaps win at DraftKings?", expanded=False):
        st.caption(f"Pulls past DraftKings + Pinnacle props {LEAD_HOURS:g} hours before each game, grades them with your game logs and "
                   "shows win %, ROI and break-even by gap size. Needs a PAID Odds API key. Cost: 1 credit per day listed + "
                   f"{CREDITS_PER_MARKET} credits per market per game. Progress is saved after every game.")
        if key not in st.session_state:
            st.session_state[key] = Store.from_text(load_text(f"{sport.file}_log.csv"), load_text(f"{sport.file}_props.csv"))
        store: Store = st.session_state[key]

        def save(s: Store, force: bool = False) -> None:
            lt, pt = s.to_text()
            save_text(f"{sport.file}_log.csv", lt, force)
            save_text(f"{sport.file}_props.csv", pt, force)

        c1, c2 = st.columns(2)
        start = c1.date_input("From", sport.default_start, key=f"{key}_from")
        end = c2.date_input("To", sport.default_end, key=f"{key}_to")
        labels = st.multiselect("Markets", list(sport.markets), default=list(sport.default_markets), key=f"{key}_mk")
        c3, c4 = st.columns(2)
        batch = int(c3.number_input("Credits per batch", 50, 5000, 1000, 50, key=f"{key}_batch"))
        cap = int(c4.number_input("Total cap (all batches)", 50, 20000, sport.default_cap, 50, key=f"{key}_cap"))
        left = f" · account: {credits_left:,.0f} left" if credits_left is not None else ""
        st.caption(f"Spent on this backtest so far: {store.spent:,} of {cap:,} credits{left}. "
                   f"About {CREDITS_PER_MARKET * len(labels)} credits per game with {len(labels)} market(s).")
        b1, b2, b3 = st.columns(3)
        if b1.button("▶️ Run next batch", key=f"{key}_run", disabled=not api_key or not labels or end < start):
            status = st.empty()
            rep = run_batch(sport, store, api_key, start, end, labels, batch, cap, save, on_headers=on_headers,
                            progress=lambda m: status.caption(f"Fetching: {m}"))
            status.empty()
            save(store, True)
            (st.error if rep.errors else st.success)(
                f"Batch done: {rep.games} games, {rep.props} props, {rep.spent} credits. {rep.stopped}")
        if b2.button("📝 Grade results", key=f"{key}_grade", disabled=store.props.empty):
            bar = st.progress(0.0, text="Fetching game logs…")
            errs: List[str] = []
            n = grade(store, grade_fn, today, progress=lambda f, m: bar.progress(f, text=m), errors=errs)
            bar.empty()
            save(store, True)
            st.success(f"Graded {n} props.")
            if errs:
                st.warning(f"{len(errs)} group(s) of players failed to grade. First errors:\n\n" + "\n\n".join(errs[:3]))
            left = int((store.props["ACTUAL"].isna() & (store.props["DAY"].astype(str) < today)).sum())
            if left:
                st.caption(f"{left} props still ungraded (player not found in the game logs, didn't play, or no Pinnacle side).")
        if b3.checkbox("Allow reset", key=f"{key}_allow") and b3.button("🗑️ Reset data", key=f"{key}_reset"):
            st.session_state[key] = Store.empty()
            save(st.session_state[key], True)
            st.rerun()

        p = store.props
        if p.empty:
            st.info("No data yet. Set the dates and markets, then press ▶️ Run next batch.")
            return
        graded_n = int(pd.to_numeric(p["ACTUAL"], errors="coerce").notna().sum())
        found = int(store.log.loc[store.log["KIND"] == "found", "EVENT_ID"].nunique())
        st.caption(f"{found} games listed · {p['EVENT_ID'].nunique()} with props · {store.empty_games()} returned no DraftKings props · "
                   f"{len(p)} props · {int((p['FAV_SIDE'].astype(str) != '').sum())} with a Pinnacle price · {graded_n} graded.")
        st.download_button("⬇️ Download call log (CSV)", store.log.to_csv(index=False), file_name=f"{sport.file}_log.csv",
                           key=f"{key}_dl_log")
        tabs = report(p)
        if tabs["gap"].empty and tabs["td_all"].empty:
            st.info("Press 📝 Grade results once the games are over to see win % and ROI.")
            return
        if not tabs["td_all"].empty:
            st.markdown("**🏈 Anytime TD: betting YES at DraftKings' price** (1 unit each)")
            st.dataframe(tabs["td_all"], use_container_width=True, hide_index=True)
            st.caption("By how good Pinnacle's price says DraftKings' Yes is (+EV = Pinnacle thinks the TD is likelier than DraftKings pays for)")
            st.dataframe(tabs["td_ev"], use_container_width=True, hide_index=True)
            st.caption("By DraftKings' Yes price")
            st.dataframe(tabs["td_price"], use_container_width=True, hide_index=True)
        if tabs["gap"].empty:
            return
        st.markdown("**By gap size** (side Pinnacle favors, DraftKings price −160 to −100, 1 unit each)")
        st.dataframe(tabs["gap"], use_container_width=True, hide_index=True)
        st.markdown("**Big gaps: same line vs converted line**")
        st.dataframe(tabs["gap_status"], use_container_width=True, hide_index=True)
        st.markdown("**By stat** (gaps of 1+ points)")
        st.dataframe(tabs["stat"], use_container_width=True, hide_index=True)
        st.markdown("**Over vs Under** (gaps of 1+ points)")
        st.dataframe(tabs["side"], use_container_width=True, hide_index=True)
        with st.popover("Any price (incl. plus money and < −160)") if hasattr(st, "popover") else st.container():
            st.dataframe(tabs["all_odds"], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download backtest props (CSV)", p.to_csv(index=False), file_name=f"{sport.file}_props.csv",
                           key=f"{key}_dl")
        st.caption("Compare WIN_% with NEEDED_%: a group only has an edge if it beats its break-even over a few hundred picks. "
                   "This tests the Pinnacle-gap signal on its own (the model's verdict can't be rebuilt for past days).")
