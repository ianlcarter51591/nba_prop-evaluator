"""
Consensus fair price: what the whole market (not just Pinnacle) thinks a DraftKings prop is worth.  (Information and tracking
only: it does not change the projection or the verdict until it has earned it in graded picks.)

Math
----
Per book b that prices the same player and stat (every book except DraftKings):
    q_b = multiplicative no-vig Over chance at the book's line L_b       q = imp(over) / (imp(over) + imp(under))
    if L_b != DraftKings' line, q_b is moved to DraftKings' line with pin_check.convert_over (Poisson for small count lines,
    Normal with a stat-specific spread otherwise; lines too far apart are dropped). A book with several lines keeps the one
    closest to DraftKings'.
Books are pooled in log-odds space with weights (Pinnacle 2, every other book 1):
    CONS_P_OVER = sigmoid( sum_b w_b * logit(q_b) / sum_b w_b )
For a side S (Over / Under):
    CONS_P_SIDE = CONS_P_OVER or 1 - CONS_P_OVER          DK_P_SIDE = DraftKings' own no-vig chance of S
    CONS_GAP    = 100 * (CONS_P_SIDE - DK_P_SIDE)          (points; > 0 = the market rates S more likely than DraftKings does)
    CONS_EV_%   = 100 * (CONS_P_SIDE * decimal(DraftKings price of S) - 1)
FLAG: "Agrees" if CONS_GAP >= FLAG_PP, "Disagrees" if <= -FLAG_PP, else "Flat"; fewer than MIN_BOOKS books = "Few books".

Cost: The Odds API charges one credit per market per 10 bookmakers, so asking for DraftKings + Pinnacle + 8 more books in the
same request costs the same as DraftKings + Pinnacle alone (CONSENSUS_BOOKS has exactly 10 keys).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

import pin_check

# Exactly 10 keys = 1 credit per market. DraftKings first (the book you bet), Pinnacle second (the sharp anchor).
CONSENSUS_BOOKS = ("draftkings", "pinnacle", "fanduel", "betmgm", "williamhill_us", "betrivers", "fanatics", "espnbet",
                   "betonlineag", "bovada")
FALLBACK_BOOKS = ("draftkings", "pinnacle")
BOOK_WEIGHT: Dict[str, float] = {"pinnacle": 2.0}       # every other book: 1.0
MIN_BOOKS = 2              # need at least this many books besides DraftKings for a consensus
FLAG_PP = 1.0              # same dead zone as the Pinnacle check
BOOK_COLS = ["Book", "Player", "Line", "Over", "Under"]


def books_param(consensus: bool) -> str:
    """The bookmakers query value: all 10 consensus books, or DraftKings + Pinnacle."""
    return ",".join(CONSENSUS_BOOKS if consensus else FALLBACK_BOOKS)


def summarize(board: Optional[pd.DataFrame], book_col: str = "Book", side_col: str = "Outcome", price_col: str = "Price") -> pd.DataFrame:
    """Every non-DraftKings book's two-way price per player and line: Book, Player, Line, Over, Under (pairs with both prices).
    NBA boards use Book / Outcome / Price; NFL boards Bookmaker / Side / Odds (pass those names)."""
    if board is None or board.empty or not {book_col, side_col, price_col} <= set(board.columns):
        return pd.DataFrame(columns=BOOK_COLS)
    b = board.assign(Book=board[book_col].astype(str).str.lower())
    b = b[~b["Book"].str.contains("draftkings")]
    if b.empty:
        return pd.DataFrame(columns=BOOK_COLS)
    o = b[side_col].astype(str).str.lower()
    side = np.where(o.str.contains("over"), "Over", np.where(o.str.contains("under"), "Under", ""))
    b = b.assign(_S=side, Line=pd.to_numeric(b["Line"], errors="coerce"), Price=pd.to_numeric(b[price_col], errors="coerce"))
    b = b[(b["_S"] != "") & b["Line"].notna() & b["Price"].notna()]
    if b.empty:
        return pd.DataFrame(columns=BOOK_COLS)
    wide = b.pivot_table(index=["Book", "Player", "Line"], columns="_S", values="Price", aggfunc="first").reset_index()
    for c in ("Over", "Under"):
        if c not in wide.columns:
            wide[c] = np.nan
    return wide.dropna(subset=["Over", "Under"])[BOOK_COLS].reset_index(drop=True)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fair_over(books: Optional[pd.DataFrame], name: str, dk_line: float, stat: Optional[str] = None) -> Dict[str, Any]:
    """Consensus no-vig Over chance (0-1) at DraftKings' line for one player: {'p_over', 'n', 'books'} (p_over nan when no book)."""
    out: Dict[str, Any] = {"p_over": float("nan"), "n": 0, "books": ""}
    if books is None or books.empty:
        return out
    hit = books[books["Player"].map(pin_check.norm) == pin_check.norm(name)]
    if hit.empty:
        return out
    hit = hit.assign(_D=(pd.to_numeric(hit["Line"], errors="coerce") - float(dk_line)).abs()).sort_values("_D")
    hit = hit.drop_duplicates("Book", keep="first")                       # each book's line closest to DraftKings'
    q = np.array([pin_check.novig_over(o, u) for o, u in zip(hit["Over"], hit["Under"])], dtype=float)
    lines = pd.to_numeric(hit["Line"], errors="coerce").to_numpy(dtype=float)
    same = np.abs(lines - float(dk_line)) < 1e-9
    moved = np.array([qq if s else pin_check.convert_over(qq, ln, float(dk_line), stat) for qq, ln, s in zip(q, lines, same)], dtype=float)
    ok = np.isfinite(moved) & (moved > 0) & (moved < 1)
    if not ok.any():
        return out
    w = hit["Book"].map(lambda k: BOOK_WEIGHT.get(str(k), 1.0)).to_numpy(dtype=float)[ok]
    p = float(1.0 / (1.0 + np.exp(-(w * _logit(moved[ok])).sum() / w.sum())))
    return {"p_over": p, "n": int(ok.sum()), "books": ", ".join(hit["Book"].to_numpy()[ok].astype(str))}


def assess(side: str, line: float, over: float, under: float, fair: Mapping[str, Any]) -> Dict[str, Any]:
    """FLAG, CONS_P_SIDE (%), CONS_GAP (points), CONS_EV (%), CONS_N and CONS_P_OVER (%) for one side of a DraftKings prop."""
    s_over = str(side).strip().lower() not in ("under", "no")
    n, p = int(fair.get("n") or 0), float(fair.get("p_over", float("nan")))
    base: Dict[str, Any] = {"FLAG": "No books", "CONS_P_OVER": None, "CONS_P_SIDE": None, "CONS_GAP": None, "CONS_EV": None,
                            "CONS_N": n, "CONS_BOOKS": str(fair.get("books", ""))}
    if n == 0 or not np.isfinite(p):
        return base
    dq = pin_check.novig_over(over, under)
    ps = p if s_over else 1.0 - p
    ds = (dq if s_over else 1.0 - dq) if np.isfinite(dq) else float("nan")
    gap = 100.0 * (ps - ds) if np.isfinite(ds) else float("nan")
    d = pin_check._dec(over if s_over else under)
    flag = "Few books" if n < MIN_BOOKS else ("Flat" if not np.isfinite(gap) or abs(gap) < FLAG_PP else ("Agrees" if gap > 0 else "Disagrees"))
    base.update(FLAG=flag, CONS_P_OVER=100.0 * p, CONS_P_SIDE=100.0 * ps, CONS_GAP=gap if np.isfinite(gap) else None,
                CONS_EV=100.0 * (ps * d - 1.0) if np.isfinite(d) else None)
    return base


def for_player(books: Optional[pd.DataFrame], name: str, line: float, over: float, under: float, side: str,
               stat: Optional[str] = None) -> Dict[str, Any]:
    """assess() for a named player against summarize()'s table (handles a missing table)."""
    return assess(side, line, over, under, fair_over(books, name, line, stat))


def side_columns(d: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
    """Vectorised CONS_FLAG / CONS_GAP / CONS_EV for snapshot rows on any side, from the saved CONS_P_OVER, CONS_N and DraftKings
    prices (OVER_ODDS / UNDER_ODDS). Used to grade the consensus on the side that was actually picked."""
    p = pd.to_numeric(d.get("CONS_P_OVER"), errors="coerce") / 100.0
    n = pd.to_numeric(d.get("CONS_N"), errors="coerce").fillna(0)
    o, u = pd.to_numeric(d["OVER_ODDS"], errors="coerce"), pd.to_numeric(d["UNDER_ODDS"], errors="coerce")
    imp = lambda a: np.where(a > 0, 100.0 / (a + 100.0), -a / (-a + 100.0))
    io, iu = imp(o), imp(u)
    dq = io / (io + iu)
    is_over = side.astype(str).str.lower().isin(["over", "yes"]).to_numpy()
    ps = np.where(is_over, p, 1 - p)
    ds = np.where(is_over, dq, 1 - dq)
    price = np.where(is_over, o, u)
    dec = np.where(price > 0, 1 + price / 100.0, 1 + 100.0 / np.abs(price))
    gap = 100.0 * (ps - ds)
    flag = np.select([p.isna().to_numpy() | (n.to_numpy() == 0), n.to_numpy() < MIN_BOOKS, gap >= FLAG_PP, gap <= -FLAG_PP],
                     ["", "Few books", "Agrees", "Disagrees"], "Flat")
    return pd.DataFrame({"CONS_FLAG": flag, "CONS_GAP": gap, "CONS_EV": 100.0 * (ps * dec - 1.0)}, index=d.index)


BOOK_NAMES: Dict[str, str] = {"draftkings": "DraftKings", "pinnacle": "Pinnacle", "fanduel": "FanDuel", "betmgm": "BetMGM",
                              "williamhill_us": "Caesars", "betrivers": "BetRivers", "fanatics": "Fanatics", "espnbet": "ESPN Bet",
                              "betonlineag": "BetOnline", "bovada": "Bovada"}


def fair_american(p: float) -> Optional[float]:
    """No-vig chance (0-1) -> fair American odds (None outside 0-1)."""
    if not np.isfinite(p) or p <= 0.0 or p >= 1.0:
        return None
    return round(-100.0 * p / (1.0 - p)) if p >= 0.5 else round(100.0 * (1.0 - p) / p)


def book_table(books: Optional[pd.DataFrame], name: str, dk_line: float, dk_over: float, dk_under: float,
               stat: Optional[str] = None) -> pd.DataFrame:
    """📊 Other books panel: DraftKings, then every other book's line and prices for this player with its no-vig Over chance AT ITS
    OWN LINE and moved to DraftKings' line, then the consensus row (fair odds at DraftKings' line). Empty when no book priced him.
    Columns: Book, Line, Over, Under, Fair Over % (own line), Fair Over % at DK line."""
    cols = ["Book", "Line", "Over", "Under", "Fair Over % (own line)", "Fair Over % at DK line"]
    if books is None or books.empty:
        return pd.DataFrame(columns=cols)
    hit = books[books["Player"].map(pin_check.norm) == pin_check.norm(name)]
    if hit.empty:
        return pd.DataFrame(columns=cols)
    hit = hit.assign(_D=(pd.to_numeric(hit["Line"], errors="coerce") - float(dk_line)).abs()).sort_values(["_D", "Book"])
    hit = hit.drop_duplicates("Book", keep="first")          # one row per book: its line nearest DraftKings' (drops alt-line ladders)
    lines = pd.to_numeric(hit["Line"], errors="coerce").to_numpy(dtype=float)
    q = np.array([pin_check.novig_over(o, u) for o, u in zip(hit["Over"], hit["Under"])], dtype=float)
    at_dk = np.array([qq if abs(ln - float(dk_line)) < 1e-9 else pin_check.convert_over(qq, ln, float(dk_line), stat)
                      for qq, ln in zip(q, lines)], dtype=float)
    others = pd.DataFrame({"Book": hit["Book"].map(lambda k: BOOK_NAMES.get(str(k), str(k))).to_numpy(), "Line": lines,
                           "Over": pd.to_numeric(hit["Over"], errors="coerce").to_numpy(),
                           "Under": pd.to_numeric(hit["Under"], errors="coerce").to_numpy(),
                           "Fair Over % (own line)": np.round(100.0 * q, 1), "Fair Over % at DK line": np.round(100.0 * at_dk, 1)})
    dq = float(pin_check.novig_over(dk_over, dk_under))
    dk = pd.DataFrame([{"Book": "DraftKings (you bet here)", "Line": float(dk_line), "Over": float(dk_over), "Under": float(dk_under),
                        "Fair Over % (own line)": round(100.0 * dq, 1), "Fair Over % at DK line": round(100.0 * dq, 1)}])
    fair = fair_over(books, name, dk_line, stat)
    p = float(fair.get("p_over", float("nan")))
    cons = pd.DataFrame([{"Book": f"Consensus ({int(fair.get('n') or 0)} books, Pinnacle x2)", "Line": float(dk_line),
                          "Over": fair_american(p), "Under": fair_american(1.0 - p) if np.isfinite(p) else None,
                          "Fair Over % (own line)": round(100.0 * p, 1) if np.isfinite(p) else None,
                          "Fair Over % at DK line": round(100.0 * p, 1) if np.isfinite(p) else None}])
    return pd.concat([dk, others, cons], ignore_index=True)[cols]


def outlier_note(table: pd.DataFrame, dk_line: float) -> str:
    """Plain-English read of where DraftKings' line sits against the other books ('' when there are none)."""
    o = table[~table["Book"].astype(str).str.startswith(("DraftKings", "Consensus"))]
    if o.empty:
        return ""
    lines = pd.to_numeric(o["Line"], errors="coerce").dropna()
    med = float(lines.median())
    higher, lower = int((lines < dk_line).sum()), int((lines > dk_line).sum())
    if dk_line > med:
        return (f"DraftKings' line ({dk_line:g}) is HIGHER than most books (typical {med:g}; {higher} of {len(lines)} lower): "
                "extra cushion for an Under, worse number for an Over.")
    if dk_line < med:
        return (f"DraftKings' line ({dk_line:g}) is LOWER than most books (typical {med:g}; {lower} of {len(lines)} higher): "
                "worse number for an Under, extra cushion for an Over.")
    return f"DraftKings' line matches the typical line ({med:g}); any gap comes from the prices (juice), a weaker signal."


def render_books(st: Any, books: Optional[pd.DataFrame], name: str, dk_line: float, dk_over: float, dk_under: float,
                 stat: Optional[str] = None) -> None:
    """Expander under the verdict: every book's line and price for this prop, plus the consensus fair odds."""
    t = book_table(books, name, dk_line, dk_over, dk_under, stat)
    if t.empty:
        return
    with st.expander(f"📊 Other books ({len(t) - 2}) and the consensus fair price", expanded=False):
        note = outlier_note(t, float(dk_line))
        if note:
            st.caption(note)
        st.dataframe(t, use_container_width=True, hide_index=True)
        st.caption("Fair Over % = the chance with the book's juice removed. 'At DK line' moves other lines to DraftKings' number so "
                   "they compare directly. The consensus row's odds are the fair price: DraftKings paying more than that on your side "
                   "is value. Gaps of 5+ points usually mean news or bad data (they lost ~20% in your scans).")

