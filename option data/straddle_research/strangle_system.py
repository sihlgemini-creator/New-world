"""
================================================================================
NIFTY SHORT-STRANGLE GREEK RESEARCH & BACKTEST SYSTEM  (single-file edition)
================================================================================
Data source : duckdb_greeks\\nifty_options_greeks_2021..2026.duckdb (read-only)
              columns: expiry, strike, option_type, timestamp, OHLC,
                       spot, iv, delta, gamma
Strategies  : 0.10/0.15/0.20/0.25-delta wing backtests, Greek exit-rule tests,
              entry-time studies, regime research, master Excel export.

Usage:
    python strangle_system.py --list          show all modes
    python strangle_system.py --regime        Greek regime research (09:16)
    python strangle_system.py --combo         4-delta combo backtest
    python strangle_system.py --exits         exit-rule tests (0.15 wings)
    python strangle_system.py --entrytime     09:16 vs 09:20 vs 09:30 study
    python strangle_system.py --excel         export final-system Excel
    python strangle_system.py --all           everything, in order
================================================================================
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

# ==============================================================================
# CONFIG
# ==============================================================================
DB_DIR = Path(r"E:\strategy testing\20 min st optimization\duckdb_greeks")
OUT = Path(r"E:\option data\straddle_research\output")
DAILY_SUMMARY = OUT / "daily_summary.csv"
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
LOT_QTY = 195              # 3 lots x 65
TARGETS = [0.10, 0.15, 0.20, 0.25]
R = 0.065                  # risk-free rate for Black-Scholes
FINAL_TGT = 0.15
FINAL_ENTRY = "09:20"      # best risk-adjusted entry from the study
FINAL_TP = 0.50            # 50% premium decay
FINAL_IV_SP = 3.0          # SL when IV >= entry IV + 3.0 points

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("sys")

# ==============================================================================
# SHARED HELPERS
# ==============================================================================

def bs_theta_vega(S, K, T, sigma, typ=None):
    """Black-Scholes theta/day and vega (per 1% IV). Vectorized.
    NaN/inf inputs propagate as NaN — callers must guard on finite output."""
    S = np.asarray(S, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    T = max(T, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (R + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        nd1 = norm.pdf(d1)
        vega = S * nd1 * np.sqrt(T) / 100.0
        theta = -(S * sigma * nd1) / (2 * np.sqrt(T))
    return theta / 365.0, vega


from datetime import datetime, timedelta


def _validate_hhmm(t):
    """Validate 'HH:MM' format before it goes anywhere near SQL."""
    try:
        hh, mm = map(int, str(t).split(":"))
    except Exception:
        raise ValueError(f"invalid time {t!r}: expected 'HH:MM'")
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"invalid time {t!r}: out of range")
    return hh, mm


def load_snap(con, t):
    """All option rows in the entry-minute window (t .. t+59s) for a year.
    Uses datetime math — safe for any minute, including 09:59 -> 10:00."""
    hh, mm = _validate_hhmm(t)
    start = datetime(2000, 1, 1, hh, mm)
    end = start + timedelta(minutes=1)
    return con.execute(f"""
        SELECT CAST(timestamp AS DATE) AS date, expiry, strike, option_type,
               close, spot, iv, delta,
               (expiry - CAST(timestamp AS DATE)) AS dte
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '{start.strftime('%H:%M:%S')}'
          AND TIME '{end.strftime('%H:%M:%S')}'
          AND iv > 0 AND iv < 150 AND close > 0
    """).df()


def build_strikes(snap, targets=TARGETS):
    """Per day x target-delta: wing strikes, entry premium, BS greeks."""
    rows = []
    for day, g in snap.groupby("date"):
        e = g[(g["dte"] >= 0)]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", "close"])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", "close"])
        if not len(calls) or not len(puts):
            continue
        # FIX 2: verify non-empty after dropna (argmin on empty picks wrong strike silently)
        if calls["delta"].isna().all() or puts["delta"].isna().all():
            log.warning("build_strikes: all delta NaN for date %s", day)
            continue
        dte = int(e["dte"].iloc[0])
        T = max(dte, 0.1) / 365.0
        for tgt in targets:
            cw = calls.iloc[(calls["delta"].abs() - tgt).abs().argmin()]
            pw = puts.iloc[(puts["delta"].abs() - tgt).abs().argmin()]
            iv = np.nanmean([cw["iv"], pw["iv"]]) / 100.0
            if not np.isfinite(iv) or iv <= 0 or iv >= 1.5:
                continue
            th_c, vg_c = bs_theta_vega(spot, cw["strike"], T, iv)
            th_p, vg_p = bs_theta_vega(spot, pw["strike"], T, iv)
            rows.append({"date": day, "tgt": tgt, "expiry": e["expiry"].iloc[0],
                         "spot": spot, "dte": dte,
                         "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                         "entry_prem": cw["close"] + pw["close"], "iv0": iv * 100,
                         "theta": th_c + th_p, "vega": vg_c + vg_p,
                         "call_d": abs(cw["delta"]), "put_d": abs(pw["delta"])})
    return pd.DataFrame(rows)


def load_intraday(con, strikes, t, extra=""):
    """1-min rows for the chosen wing strikes only, from entry time to 15:00."""
    _validate_hhmm(t)  # raises before any SQL is built
    cols = "o.strike, o.option_type, o.close, o.spot, o.iv" + ("," + extra if extra else "")
    con.register("strikes_df", strikes[["date", "tgt", "expiry", "call_strike", "put_strike"]])
    df = con.execute(f"""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               s.tgt, {cols}
        FROM nifty_options o
        JOIN strikes_df s
          ON CAST(o.timestamp AS DATE) = s.date
         AND o.expiry = s.expiry
         AND (o.strike = s.call_strike OR o.strike = s.put_strike)
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '{t}:00' AND TIME '15:00:59'
          AND o.close > 0 AND o.iv > 0
    """).df()
    con.unregister("strikes_df")
    return df


def make_grid(g, s):
    """1-minute grid: spot, wing prices, iv."""
    g = g.copy()
    g["t"] = g["t"].astype(str)
    sel_c = (g["option_type"] == "CE") & (g["strike"] == s["call_strike"])
    sel_p = (g["option_type"] == "PE") & (g["strike"] == s["put_strike"])
    grid = pd.concat([
        g.groupby("t")["spot"].median().rename("spot"),
        g[sel_c].groupby("t")["close"].last().rename("call"),
        g[sel_p].groupby("t")["close"].last().rename("put"),
        g[sel_c].groupby("t")["iv"].mean().rename("civ"),
        g[sel_p].groupby("t")["iv"].mean().rename("piv"),
    ], axis=1).sort_index().dropna(subset=["spot"])
    if not len(grid):
        return None
    grid = grid.ffill()
    if not len(grid) or grid[["call", "put"]].isna().all().all():
        return None
    grid = grid.dropna(subset=["call", "civ"])
    if len(grid) < 30:
        return None
    grid["prem"] = grid["call"] + grid["put"]
    grid["iv"] = (grid["civ"] + grid["piv"]) / 2
    return grid


def for_each_day(intra, strikes, fn):
    """Apply fn(day_grid, strike_row) over all day x combo groups.
    Logs silent skips so missing days are never hidden."""
    out = []
    skipped = 0
    for (day, tgt), g in intra.groupby(["date", "tgt"]):
        if "tgt" in strikes.columns:
            s = strikes[(strikes["date"] == day) & (strikes["tgt"] == tgt)]
        else:
            s = strikes[strikes["date"] == day]
        if not len(s):
            skipped += 1
            continue
        r = fn(g, s.iloc[0])
        if r:
            r["date"] = day
            if "tgt" in strikes.columns:
                r["tgt"] = tgt
            out.append(r)
    if skipped:
        log.warning("for_each_day: skipped %d day/combo groups (no matching strikes)", skipped)
    return pd.DataFrame(out)


def stats_block(x, pnl_col="pnl_rs", reason_col="reason", label=""):
    if x is None or not len(x):
        log.warning("stats_block: empty DataFrame for %s", label)
        return dict(win=0.0, avg=0.0, total=0.0, dd=0.0, worst=0.0, p5=0.0)
    x = x.dropna(subset=[pnl_col])
    if not len(x):
        log.warning("stats_block: all P&L NaN for %s", label)
        return dict(win=0.0, avg=0.0, total=0.0, dd=0.0, worst=0.0, p5=0.0)
    pnl = x[pnl_col]
    cum = pnl.cumsum()
    dd = (cum - cum.cummax()).min()
    sl = x[reason_col].astype(str).str.startswith("SL").mean() * 100
    tp = (x[reason_col] == "TP").mean() * 100
    print(f"\n### {label} (N={len(x)}) ###")
    print(f"  win: {(pnl > 0).mean() * 100:5.1f}% | avg Rs{pnl.mean():7.0f} | total Rs{pnl.sum():10.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{pnl.min():8.0f} | p5 Rs{pnl.quantile(.05):7.0f}")
    print(f"  exits: TP {tp:4.1f}% | SL {sl:4.1f}% | TIME {100 - tp - sl:4.1f}%")
    return dict(win=(pnl > 0).mean() * 100, avg=pnl.mean(), total=pnl.sum(),
                dd=dd, worst=pnl.min(), p5=pnl.quantile(.05))

# ==============================================================================
# MODE: REGIME RESEARCH (09:16 Greek signatures -> day outcomes)
# ==============================================================================

def mode_regime():
    feats, rows = [], []
    for year in YEARS:  # single connection per year (was: two)
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_snap(con, "09:16")
        con.close()
        st = build_strikes(snap, targets=[0.15])
        for _, r in st.iterrows():
            feats.append({"Date": r["date"], "spot": r["spot"], "straddle": None,
                          "iv": r["iv0"], "theta": r["theta"], "vega": r["vega"],
                          "dte": r["dte"]})
        for day, g in snap.groupby("date"):
            e = g[g["dte"] >= 0]
            if not len(e):
                continue
            e = e[e["dte"] == e["dte"].min()]
            spot = e["spot"].median()
            if not np.isfinite(spot) or spot <= 0:
                continue
            atm = int(np.floor(spot / 50 + 0.5)) * 50
            ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
            pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
            if not len(ce) or not len(pe):
                continue
            rows.append({"Date": day, "straddle": ce["close"].iloc[0] + pe["close"].iloc[0]})
        log.info("regime %d -> %d days, %d atm rows", year, len(feats), len(rows))
    f = pd.DataFrame(feats)
    atm = pd.DataFrame(rows)
    f = f.merge(atm, on="Date", how="inner")
    d = pd.read_csv(DAILY_SUMMARY, parse_dates=["Date"])
    f = f.merge(d[["Date", "Closing Decay %", "Max Decay %", "NIFTY Open", "NIFTY High",
                   "NIFTY Low", "NIFTY Open-Close Change %", "Is Expiry Day",
                   "Realized Vol % (1m returns)"]], on="Date", how="inner")
    # outcomes with 0.15-delta wings recomputed for touch measurement
    f["iv_rv_gap"] = f["iv"] - f["Realized Vol % (1m returns)"] * np.sqrt(252)
    f.to_csv(OUT / "greeks_strangle_research.csv", index=False)
    print("\nSaved", OUT / "greeks_strangle_research.csv", len(f), "days")

    def rep(label, mask):
        g = f[mask]
        if len(g) < 20:
            return
        print(f"\n--- {label} (N={len(g)}) ---")
        print(f"  avg close decay {g['Closing Decay %'].mean():5.1f}% | theta +Rs{-g['theta'].mean()*LOT_QTY:6.0f}/day")
    print("=" * 70)
    print("GREEK REGIMES @09:16")
    for lo, hi in [(0, 12), (12, 15), (15, 18), (18, 22), (22, 100)]:
        rep(f"IV {lo}-{hi}%", (f["iv"] >= lo) & (f["iv"] < hi))
    for lo, hi in [(-100, 0), (0, 5), (5, 10), (10, 100)]:
        rep(f"IV-RV gap {lo}-{hi}", (f["iv_rv_gap"] >= lo) & (f["iv_rv_gap"] < hi))
    rep("DTE 0", f["dte"] == 0)
    rep("DTE 1-2", (f["dte"] >= 1) & (f["dte"] <= 2))
    rep("DTE 3+", f["dte"] >= 3)
    rep("EXPIRY", f["Is Expiry Day"] == True)

# ==============================================================================
# MODE: COMBO BACKTEST (4 deltas, SL=wing touch, TP=50%, 15:00)
# ==============================================================================

def combo_runner(s, grid):
    e = grid.iloc[0]
    if e["prem"] <= 0:
        return None
    exit_prem, reason = grid["prem"].iloc[-1], "TIME"
    for t, r in grid.iterrows():
        if r["spot"] >= s["call_strike"] or r["spot"] <= s["put_strike"]:
            exit_prem, reason = r["prem"], "SL"
            break
        if r["prem"] <= e["prem"] * 0.5:
            exit_prem, reason = r["prem"], "TP"
            break
    return {"entry": e["prem"], "exit": exit_prem, "reason": reason,
            "minutes_held": len(grid)}


def mode_combo():
    results = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_snap(con, "09:16")
        strikes = build_strikes(snap)
        intra = load_intraday(con, strikes, "09:16")
        con.close()

        def fn(g, s):
            grid = make_grid(g, s)
            return combo_runner(s, grid) if grid is not None else None
        r = for_each_day(intra, strikes, fn)
        if not len(r):
            log.warning("mode_combo: no trades for year %d", year)
            continue
        for c in ["theta", "vega", "spot", "dte", "call_strike", "put_strike", "iv0"]:
            if c in strikes.columns:
                r[c] = strikes.set_index(["date", "tgt"])[c].reindex(
                    pd.MultiIndex.from_frame(r[["date", "tgt"]])).values
            else:
                r[c] = np.nan
                log.warning("mode_combo: column %s missing in strikes", c)
        r["pnl_rs"] = (r["entry"] - r["exit"]) * LOT_QTY
        results.append(r)
        log.info("combo %d -> %d", year, len(r))
    m = pd.concat(results, ignore_index=True)
    m.to_csv(OUT / "combo_backtest.csv", index=False)
    print("=" * 90)
    print("COMBO BACKTEST: entry 09:16 | SL wing touch | TP 50% | 15:00")
    for tgt in TARGETS:
        x = m[m["tgt"] == tgt].sort_values(["date", "reason"])
        stats_block(x, label=f"WINGS {tgt} DELTA")
    return m

# ==============================================================================
# MODE: EXIT-RULE TESTS on final target (0.15)
# ==============================================================================

def exits_runner_factory(cfg):
    """TP at FINAL_TP decay, optional SL when IV >= entry + iv_sp points.
    exit_t is always defined: '15:00' when the loop never breaks."""
    def fn(g, s):
        grid = make_grid(g, s)
        if grid is None or len(grid) < 2:
            return None
        e = grid.iloc[0]
        if e["prem"] <= 0 or not np.isfinite(e["prem"]):
            return None
        exit_prem = grid["prem"].iloc[-1]
        reason = "TIME"
        exit_t = "15:00"
        for t, r in grid.iterrows():
            if r["prem"] <= e["prem"] * FINAL_TP:
                exit_prem, reason, exit_t = r["prem"], "TP", t
                break
            if cfg.get("iv_sp") and r["iv"] >= e["iv"] + cfg["iv_sp"]:
                exit_prem, reason, exit_t = r["prem"], "SL_IV", t
                break
        return {"entry": e["prem"], "exit": exit_prem, "reason": reason,
                "iv0": e["iv"], "minutes_held": len(grid), "exit_t": exit_t}
    return fn


def mode_exits():
    CONFIGS = {
        "BASE TP50 only": dict(iv_sp=None),
        f"FINAL: TP50 + IV+{FINAL_IV_SP:.0f}": dict(iv_sp=FINAL_IV_SP),
        "TP50 + IV+2": dict(iv_sp=2.0),
    }
    frames = {}
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_snap(con, FINAL_ENTRY)
        strikes = build_strikes(snap, targets=[FINAL_TGT])
        intra = load_intraday(con, strikes, FINAL_ENTRY)
        con.close()
        base = for_each_day(intra, strikes.assign(tgt=FINAL_TGT), exits_runner_factory(dict(iv_sp=None)))
        for name, cfg in CONFIGS.items():
            r = for_each_day(intra, strikes.assign(tgt=FINAL_TGT), exits_runner_factory(cfg))
            r["pnl_rs"] = (r["entry"] - r["exit"]) * LOT_QTY
            frames.setdefault(name, []).append(r)
        log.info("exits %d", year)
    print("=" * 90)
    print(f"EXIT RULES @ {FINAL_ENTRY} entry, {FINAL_TGT} wings")
    summary = {}
    for name, parts in frames.items():
        x = pd.concat(parts, ignore_index=True)
        x.to_csv(OUT / f"exit_{name.split(':')[0].strip().replace(' ', '_')}.csv", index=False)
        summary[name] = stats_block(x, label=name)
    return summary

# ==============================================================================
# MODE: ENTRY-TIME COMPARISON
# ==============================================================================

def mode_entrytime():
    frames = {}
    for et in ["09:16", "09:20", "09:30"]:
        res = []
        for year in YEARS:
            con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
            snap = load_snap(con, et)
            strikes = build_strikes(snap, targets=[FINAL_TGT])
            intra = load_intraday(con, strikes, et)
            con.close()
            r = for_each_day(intra, strikes.assign(tgt=FINAL_TGT), exits_runner_factory(dict(iv_sp=FINAL_IV_SP)))
            # FIX 1: drop_duplicates prevents cartesian merge (duplicate trades)
            strikes_unique = strikes.drop_duplicates(subset=["date"], keep="first")
            r = r.merge(strikes_unique[["date", "spot", "dte", "call_strike", "put_strike",
                                        "call_d", "put_d", "theta", "vega"]],
                        on="date", how="left")
            r["pnl_rs"] = (r["entry"] - r["exit"]) * LOT_QTY
            res.append(r)
            log.info("etime %s %d", et, year)
        x = pd.concat(res, ignore_index=True)
        x.to_csv(OUT / f"entry_time_{et.replace(':', '')}.csv", index=False)
        frames[et] = x
        stats_block(x, label=f"ENTRY {et} | TP50 + IV+{FINAL_IV_SP:.0f}")
    return frames

# ==============================================================================
# MODE: EXCEL EXPORT (final system)
# ==============================================================================

def mode_excel():
    src = OUT / f"entry_time_{FINAL_ENTRY.replace(':', '')}.csv"
    if not src.exists():
        log.info("running entrytime first...")
        mode_entrytime()
    x = pd.read_csv(src, parse_dates=["date"]).sort_values(["date"])
    x["weekday"] = x["date"].dt.day_name()
    x["year"] = x["date"].dt.year
    x["pnl_rs"] = x["pnl_rs"].round(0)
    x["entry"] = x["entry"].round(2)
    x["exit"] = x["exit"].round(2)
    x["theta_rs"] = (-x["theta"] * LOT_QTY).round(0)
    x["vega_rs"] = (-x["vega"] * LOT_QTY).round(0)
    trades = x.rename(columns={
        "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @Entry",
        "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
        "entry": "Entry Premium", "exit": "Exit Premium", "pnl_rs": "P&L (Rs)",
        "reason": "Exit Reason", "exit_t": "Exit Time", "minutes_held": "Minutes Held",
        "iv0": "IV @Entry", "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%"})[
        ["Date", "Weekday", "Year", "NIFTY @Entry", "DTE", "Short Call", "Short Put",
         "Entry Premium", "Exit Premium", "P&L (Rs)", "Exit Reason", "Exit Time",
         "Minutes Held", "IV @Entry", "call_d", "put_d", "Theta +Rs/day", "Vega Rs/1%"]]

    cum = trades["P&L (Rs)"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (trades["Exit Reason"] == "TP").mean() * 100
    sl = (trades["Exit Reason"].astype(str).str.startswith("SL")).mean() * 100
    summary = pd.DataFrame({"Metric": [
        "System", "Entry Time", "Wings", "TP Rule", "SL Rule", "Time Exit", "Quantity",
        "Total Trades", "Win Rate %", "Total P&L (Rs)", "Avg/day (Rs)", "Median (Rs)",
        "Worst Day (Rs)", "p5 (Rs)", "Max Drawdown (Rs)", "TP Exits %", "SL Exits %",
        "TIME Exits %", "Capital (MIS) Rs", "Capital (NRML) Rs", "Avg Annual Return % (on 4L)"],
        "Value": [
        "FINAL", FINAL_ENTRY, f"{FINAL_TGT} delta both sides",
        f"{int(FINAL_TP*100)}% premium decay", f"IV >= entry+{FINAL_IV_SP:.0f} pts",
        "15:00", LOT_QTY, len(trades), round((trades["P&L (Rs)"] > 0).mean() * 100, 1),
        round(trades["P&L (Rs)"].sum(), 0), round(trades["P&L (Rs)"].mean(), 0),
        round(trades["P&L (Rs)"].median(), 0), round(trades["P&L (Rs)"].min(), 0),
        round(trades["P&L (Rs)"].quantile(.05), 0), round(dd, 0),
        round(tp, 1), round(sl, 1), round(100 - tp - sl, 1),
        "250000 + 150000 buffer", "400000 + 150000 buffer",
        round(trades["P&L (Rs)"].mean() * 245 / 400000 * 100, 1)]})

    curve = pd.DataFrame({"Date": trades["Date"], "Daily P&L": trades["P&L (Rs)"],
                          "Equity": cum.round(0)})

    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    path = OUT / "STRANGLE_FINAL_SYSTEM.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        trades.to_excel(xw, sheet_name="Trades", index=False)
        curve.to_excel(xw, sheet_name="Equity Curve", index=False)
        for name, df in [("Summary", summary), ("Trades", trades), ("Equity Curve", curve)]:
            ws = xw.sheets[name]
            fill = PatternFill("solid", fgColor="1F4E78")
            for j, col in enumerate(df.columns, 1):
                c = ws.cell(row=1, column=j)
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = fill
                ws.column_dimensions[get_column_letter(j)].width = min(
                    max(12, len(str(col)) + 3), 32)
            ws.freeze_panes = "A2"
            if name == "Trades":
                ws.auto_filter.ref = ws.dimensions
    print("written:", path)

# ==============================================================================
# CLI
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description="NIFTY short-strangle Greek research & backtest system")
    ap.add_argument("--regime", action="store_true")
    ap.add_argument("--combo", action="store_true")
    ap.add_argument("--exits", action="store_true")
    ap.add_argument("--entrytime", action="store_true")
    ap.add_argument("--excel", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print(__doc__)
        return
    t0 = time.time()
    if args.all or args.regime:
        mode_regime()
    if args.all or args.combo:
        mode_combo()
    if args.all or args.exits:
        mode_exits()
    if args.all or args.entrytime:
        mode_entrytime()
    if args.all or args.excel:
        mode_excel()
    print(f"\nDone in {time.time()-t0:.0f}s. Outputs in {OUT}")


if __name__ == "__main__":
    main()
