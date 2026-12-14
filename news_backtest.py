"""New-absence test (0 credits): when a regular is NEWLY out, do his teammates' props beat DraftKings' price 2 hours before tip?

Logic
-----
Regular   : as of game day D, >= MIN_GAMES games before D and mean minutes >= REG_MPG over his last LAST_N games before D.
Team days : days on which >= MIN_PLAYERS of the team's roster logged rotation minutes (league logs keep >= 10-minute games only).
New       : a regular who played the team's previous game (within PREV_DAYS days) and has no row on D.
Known     : a regular who also missed the previous game (the books have had at least a game to price it).
Missing   : sum of the absent regulars' recent minutes per game.  Prop group for every OTHER player on the team that day:
            "New absence 30+ min" | "New absence <30 min" | "Known absences only" | "Full roster".
Grade     : each prop on BOTH sides at DraftKings' price (-160 to -100): win -> decimal - 1, loss -> -1, push dropped;
            NEEDED_% = mean(100 / decimal).  If DraftKings under-adjusts, teammates' Overs in the "New absence" groups win
            more than NEEDED_%.
Caveat    : team = CURRENT roster (a player traded since the game is placed on his new team); a scratch announced days ago
            and one announced an hour before tip look the same in game logs, so any real edge is diluted here.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import pin_check

REG_MPG = 24.0
MIN_GAMES = 3
LAST_N = 10
MIN_PLAYERS = 5
PREV_DAYS = 10
BIG_MISSING = 30.0
MIN_ODDS, MAX_ODDS = -160.0, -100.0
GROUPS = ["New absence 30+ min", "New absence <30 min", "Known absences only", "Full roster"]


def roster_frame(rosters: Mapping[str, Sequence[Tuple[str, str]]], team_names: Optional[Mapping[str, str]] = None) -> pd.DataFrame:
    """{team id: [(player id, name)]} -> PID, NAME, KEY (normalized name), TEAM (team name when known, else id)."""
    rows = [{"PID": str(pid), "NAME": name, "TEAM": (team_names or {}).get(tid, tid)} for tid, r in rosters.items() for pid, name in r]
    df = pd.DataFrame(rows, columns=["PID", "NAME", "TEAM"]).drop_duplicates("PID")
    df["KEY"] = df["NAME"].map(pin_check.norm)
    return df


def absences(league: pd.DataFrame, roster: pd.DataFrame, days: Sequence[str]) -> pd.DataFrame:
    """TEAM, DATE, NEW (names), NEW_MIN, KNOWN (names), KNOWN_MIN for each team game on `days` (see module notes)."""
    cols = ["TEAM", "DATE", "NEW", "NEW_MIN", "KNOWN", "KNOWN_MIN"]
    if league.empty or roster.empty:
        return pd.DataFrame(columns=cols)
    g = league[["PID", "DATE", "MINUTES"]].assign(PID=lambda x: x["PID"].astype(str), DATE=lambda x: x["DATE"].astype(str))
    g = g.merge(roster[["PID", "TEAM", "NAME"]], on="PID", how="inner").sort_values(["PID", "DATE"])
    g["MINUTES"] = pd.to_numeric(g["MINUTES"], errors="coerce")
    g["PRIOR_MPG"] = g.groupby("PID")["MINUTES"].transform(lambda s: s.shift(1).rolling(LAST_N, min_periods=1).mean())
    g["PRIOR_N"] = g.groupby("PID").cumcount()
    team_days = g.groupby(["TEAM", "DATE"])["PID"].nunique()
    team_days = team_days[team_days >= MIN_PLAYERS].reset_index()[["TEAM", "DATE"]].sort_values(["TEAM", "DATE"])
    team_days["PREV"] = team_days.groupby("TEAM")["DATE"].shift(1)
    want = team_days[team_days["DATE"].isin(set(map(str, days)))]
    played = g.groupby(["TEAM", "DATE"])["PID"].apply(set).to_dict()
    by_pid = {pid: grp for pid, grp in g.groupby("PID")}
    members = roster.groupby("TEAM")["PID"].apply(list).to_dict()
    out: List[Dict[str, Any]] = []
    for team, day, prev in want[["TEAM", "DATE", "PREV"]].itertuples(index=False):
        today = played.get((team, day), set())
        prev_ok = isinstance(prev, str) and (pd.Timestamp(day) - pd.Timestamp(prev)).days <= PREV_DAYS
        before_prev = played.get((team, prev), set()) if prev_ok else set()
        new, known = [], []
        for pid in members.get(team, []):
            if pid in today or pid not in by_pid:
                continue
            hist = by_pid[pid]
            hist = hist[hist["DATE"] < day]
            if len(hist) < MIN_GAMES:
                continue
            mpg = float(hist["MINUTES"].tail(LAST_N).mean())
            if mpg < REG_MPG:
                continue
            (new if (prev_ok and pid in before_prev) else known).append((str(hist["NAME"].iloc[-1]), mpg))
        out.append({"TEAM": team, "DATE": day, "NEW": "; ".join(n for n, _ in new), "NEW_MIN": round(sum(m for _, m in new), 1),
                    "KNOWN": "; ".join(n for n, _ in known), "KNOWN_MIN": round(sum(m for _, m in known), 1)})
    return pd.DataFrame(out, columns=cols)


def flag_props(props: pd.DataFrame, roster: pd.DataFrame, absent: pd.DataFrame) -> pd.DataFrame:
    """Props with TEAM, GROUP, NEW, NEW_MIN, KNOWN (absent players themselves are dropped)."""
    p = props.copy()
    p["KEY"] = p["PLAYER"].map(pin_check.norm)
    p = p.merge(roster[["KEY", "TEAM"]].drop_duplicates("KEY"), on="KEY", how="left")
    p = p.merge(absent.rename(columns={"DATE": "DAY"}), on=["TEAM", "DAY"], how="left")
    for c in ("NEW", "KNOWN"):
        p[c] = p[c].fillna("")
    p["NEW_MIN"] = pd.to_numeric(p["NEW_MIN"], errors="coerce").fillna(0.0)
    has_team_day = p["TEAM"].notna() & p["DAY"].isin(set(absent["DATE"])) if len(absent) else pd.Series(False, index=p.index)
    p["GROUP"] = np.select(
        [~has_team_day, p["NEW"] != "", p["KNOWN"] != ""],
        ["", np.where(p["NEW_MIN"] >= BIG_MISSING, GROUPS[0], GROUPS[1]), GROUPS[2]], default=GROUPS[3])
    out_names = (p["NEW"] + "; " + p["KNOWN"]).str.lower()
    is_absent = [str(n).lower() in o for n, o in zip(p["PLAYER"], out_names)]
    return p[(p["GROUP"] != "") & ~np.asarray(is_absent, bool)].drop(columns=["KEY"])


def both_sides(p: pd.DataFrame) -> pd.DataFrame:
    """One row per prop and side, graded at DraftKings' price (pushes and prices outside -160..-100 dropped)."""
    if p.empty:
        return pd.DataFrame(columns=list(p.columns) + ["SIDE", "ODDS", "WIN", "UNITS", "NEED"])
    a = pd.to_numeric(p["ACTUAL"], errors="coerce")
    line = pd.to_numeric(p["LINE"], errors="coerce")
    parts = []
    for side, col in (("Over", "OVER"), ("Under", "UNDER")):
        o = pd.to_numeric(p[col], errors="coerce")
        win = (a > line) if side == "Over" else (a < line)
        dec = np.where(o < 0, 1.0 + 100.0 / -o, 1.0 + o / 100.0)
        parts.append(p.assign(SIDE=side, ODDS=o, WIN=win.astype(int), UNITS=np.where(win, dec - 1.0, -1.0), NEED=100.0 / dec,
                              _OK=a.notna() & (a != line) & o.between(MIN_ODDS, MAX_ODDS)))
    d = pd.concat(parts, ignore_index=True)
    return d[d.pop("_OK")]


def summary(d: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """PICKS, W, L, WIN_%, NEEDED_%, UNITS, ROI_% per group (1 unit each)."""
    cols = by + ["PICKS", "W", "L", "WIN_%", "NEEDED_%", "UNITS", "ROI_%"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    g = d.groupby(by, observed=True).agg(PICKS=("WIN", "size"), W=("WIN", "sum"), NEED=("NEED", "mean"), UNITS=("UNITS", "sum")).reset_index()
    g["L"] = g["PICKS"] - g["W"]
    g["WIN_%"] = (100.0 * g["W"] / g["PICKS"]).round(1)
    g["NEEDED_%"] = g.pop("NEED").round(1)
    g["ROI_%"] = (100.0 * g["UNITS"] / g["PICKS"]).round(1)
    g["UNITS"] = g["UNITS"].round(2)
    return g[cols]


def run(props: pd.DataFrame, league: pd.DataFrame, roster: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Every table the page shows."""
    graded = props[pd.to_numeric(props["ACTUAL"], errors="coerce").notna()]
    absent = absences(league, roster, sorted(graded["DAY"].astype(str).unique()))
    flagged = flag_props(graded, roster, absent)
    d = both_sides(flagged)
    d["GROUP"] = pd.Categorical(d["GROUP"], GROUPS, ordered=True)
    new = d[d["GROUP"].isin(GROUPS[:2])]
    return {"group_side": summary(d, ["GROUP", "SIDE"]), "stat": summary(new, ["STAT", "SIDE"]), "absences": absent,
            "props": flagged, "matched": pd.DataFrame({"PROPS": [len(graded)], "WITH_TEAM": [int(flagged["TEAM"].notna().sum())]})}


def render(st: Any, props: pd.DataFrame, load_league: Callable[[], pd.DataFrame], load_roster: Callable[[], pd.DataFrame]) -> None:
    """🚑 New-absence test expander."""
    with st.expander("🚑 New-absence test (0 credits): do teammates' props beat DraftKings when a regular is newly out?", expanded=False):
        st.caption(f"Uses the saved historical props. A regular ({REG_MPG:.0f}+ min/g) who played the team's previous game but sits this "
                   "one is a NEW absence; one already out last game is KNOWN. Teammates' props are graded on both sides at DraftKings' "
                   "price 2 hours before tip. Game logs can't tell a scratch announced an hour before tip from one announced days "
                   "earlier, so a real edge would look smaller here than it is.")
        if props is None or props.empty:
            st.info("Run the 💰 historical odds backtest first: this uses the props it saved.")
            return
        if st.button("▶️ Run new-absence test", key="nbt_run"):
            with st.spinner("Loading league game logs (about a minute the first time)…"):
                st.session_state["nbt_tabs"] = run(props, load_league(), load_roster())
        tabs: Optional[Dict[str, pd.DataFrame]] = st.session_state.get("nbt_tabs")
        if not tabs:
            return
        m = tabs["matched"].iloc[0]
        n_new = int((tabs["absences"]["NEW"] != "").sum()) if len(tabs["absences"]) else 0
        st.caption(f"{int(m['WITH_TEAM'])} of {int(m['PROPS'])} graded props matched to a team · {n_new} team-games with a new absence.")
        st.markdown("**By group and side** (DraftKings price −160 to −100, 1 unit each)")
        st.dataframe(tabs["group_side"], use_container_width=True, hide_index=True)
        st.markdown("**New absences by stat**")
        st.dataframe(tabs["stat"], use_container_width=True, hide_index=True)
        with st.popover("Team-games with absences") if hasattr(st, "popover") else st.container():
            st.dataframe(tabs["absences"][tabs["absences"]["NEW"].astype(str) != ""], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download flagged props (CSV)", tabs["props"].to_csv(index=False), file_name="new_absence_props.csv",
                           key="nbt_dl")
        st.caption("An angle is real only if WIN_% beats NEEDED_% over a few hundred picks in the NEW groups and not in Full roster.")
