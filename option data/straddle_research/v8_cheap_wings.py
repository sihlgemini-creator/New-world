"""V8 = V7 + cheap-day wing: straddle<130 -> sell 0.10d wings (instead of skipping).
All other V7 filters apply to BOTH buckets:
  IV 10-40 | IV>=yest real RV | IV>20d histRV+3 | position theta > 4000
Exports PERFECT_TRADES_V8_CHEAPWINGS.xlsx.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v8")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0
GAP_MIN = 3.0
THETA_MIN = 4000

rv = pd.read_csv(OUT / "realized_vol_history.csv", parse_dates=["date"]).set_index("date")


def build_day_strikes(snap):
    """per day: straddle + strikes for both 0.10 and 0.15."""
    rows = []
    for day, g in snap.groupby("date"):
        e = g[(g["dte"] >= 0)]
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
        straddle = ce["close"].iloc[0] + pe["close"].iloc[0]
        dte = int(e["dte"].iloc[0])
        T = max(dte, 0.1) / 365.0
        tgt = 0.10 if straddle < 130 else 0.15
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", "close"])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", "close"])
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - tgt).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - tgt).abs().argmin()]
        iv = np.nanmean([cw["iv"], pw["iv"]])
        if not np.isfinite(iv) or iv <= 0 or iv >= 150:
            continue
        th_c, vg_c = ss.bs_theta_vega(spot, cw["strike"], T, iv / 100)
        th_p, vg_p = ss.bs_theta_vega(spot, pw["strike"], T, iv / 100)
        r = rv.loc[day] if day in rv.index else None
        rows.append({"date": day, "expiry": e["expiry"].iloc[0], "tgt": tgt, "spot": spot,
                     "dte": dte, "straddle": straddle,
                     "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                     "entry_prem": cw["close"] + pw["close"], "iv0": iv,
                     "theta": th_c + th_p, "vega": vg_c + vg_p,
                     "prev_rv": r["prev_rv_ann"] if r is not None else np.nan,
                     "hist_rv": r["hist_rv_ann"] if r is not None else np.nan})
    return pd.DataFrame(rows)


def main():
    sel_rows = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        st = build_day_strikes(snap)
        con.close()
        # NORMAL days (>=130): full V7 filters
        nrm = st[(st["straddle"] >= 130) & (st["iv0"] >= 10) & (st["iv0"] <= 40)]
        nrm = nrm[(nrm["prev_rv"].notna()) & (nrm["iv0"] >= nrm["prev_rv"])]
        nrm = nrm[(nrm["iv0"] - nrm["hist_rv"]) > GAP_MIN]
        nrm["theta_rs"] = -nrm["theta"] * LOT_QTY
        nrm = nrm[nrm["theta_rs"] > THETA_MIN]
        # CHEAP days (<130): ONLY IV band + histRV gap (no theta, no yest-RV)
        chp = st[(st["straddle"] < 130) & (st["iv0"] >= 10) & (st["iv0"] <= 40)]
        chp = chp[(chp["hist_rv"].notna()) & ((chp["iv0"] - chp["hist_rv"]) > GAP_MIN)]
        chp["theta_rs"] = -chp["theta"] * LOT_QTY
        st = pd.concat([nrm, chp], ignore_index=True)
        sel_rows.append(st)
        log.info("%d -> %d pass", year, len(st))
    sel = pd.concat(sel_rows, ignore_index=True)

    trades = []
    for year in YEARS:
        sub = sel[sel["date"].dt.year == year]
        if not len(sub):
            continue
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        intra = ss.load_intraday(con, sub, ENTRY)
        con.close()
        for day, g in intra.groupby("date"):
            s = sub[sub["date"] == day]
            if not len(s):
                continue
            grid = ss.make_grid(g, s.iloc[0])
            if grid is None:
                continue
            e = grid.iloc[0]
            if e["prem"] <= 0:
                continue
            exit_prem, reason, exit_t = grid["prem"].iloc[-1], "TIME", "15:00"
            for t, r in grid.iterrows():
                if r["prem"] <= e["prem"] * (1 - TP):
                    exit_prem, reason, exit_t = r["prem"], "TP", t
                    break
                if r["iv"] >= e["iv"] + IV_SP:
                    exit_prem, reason, exit_t = r["prem"], "SL_IV", t
                    break
            row = dict(s.iloc[0])
            row.update({"entry": e["prem"], "exit": exit_prem, "reason": reason, "exit_t": exit_t})
            row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
            trades.append(row)
        log.info("bt %d -> %d", year, len(trades))
    m = pd.DataFrame(trades).sort_values("date").reset_index(drop=True)

    def stats(x, label):
        if not len(x):
            print(f"\n### {label}: NO TRADES ###")
            return None
        cum = x["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
        print(f"\n### {label} (N={len(x)}) ###")
        print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | ret/DD {x['pnl_rs'].sum()/abs(dd):.2f}")
        print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}% | "
              f"theta +Rs{x['theta_rs'].mean():.0f} | vega Rs{x['vega'].mean()*LOT_QTY:.0f}")
        return dd

    print("=" * 100)
    print("V9: >=130 days -> full V7 filters | <130 days -> ONLY IV 10-40 + histRV gap>3")
    print("=" * 100)
    cheap = m[m["tgt"] == 0.10]
    normal = m[m["tgt"] == 0.15]
    stats(m, "V8 ALL (combined)")
    stats(normal, "NORMAL days (>=130, 0.15d)")
    stats(cheap, "CHEAP days (<130, 0.10d) <- new bucket")

    # export
    x = m.copy()
    x["weekday"] = x["date"].dt.day_name()
    x["theta_rs2"] = (-x["theta"] * LOT_QTY).round(0)
    t = x.rename(columns={
        "date": "Date", "weekday": "Weekday", "spot": "NIFTY @09:20", "dte": "DTE",
        "call_strike": "Short Call", "put_strike": "Short Put", "straddle": "ATM Straddle",
        "tgt": "Wing Delta", "entry": "Entry Prem", "exit": "Exit Prem",
        "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
        "iv0": "IV @Entry", "hist_rv": "Hist RV 20d", "theta_rs2": "Theta +Rs/day"})[
        ["Date", "Weekday", "NIFTY @09:20", "ATM Straddle", "Wing Delta", "DTE",
         "Short Put", "Short Call", "Entry Prem", "Exit Prem", "P&L (Rs)",
         "Exit Reason", "Exit Time", "IV @Entry", "Hist RV 20d", "Theta +Rs/day"]]
    t.insert(3, "Entry Time", ENTRY)
    t = t.round({"Entry Prem": 2, "Exit Prem": 2})
    t["P&L (Rs)"] = t["P&L (Rs)"].round(0)
    cum = t["P&L (Rs)"].cumsum()
    dd = (cum - cum.cummax()).min()
    summary = pd.DataFrame({"Metric": ["SYSTEM", "Trades", "Win %", "Total Rs", "Avg/day Rs",
                                       "Worst Rs", "Max DD Rs", "Return/DD"],
                            "Value": ["V8 - V7 + cheap 0.10d wings", len(t),
                                      round((t["P&L (Rs)"] > 0).mean() * 100, 1),
                                      round(t["P&L (Rs)"].sum(), 0), round(t["P&L (Rs)"].mean(), 0),
                                      round(t["P&L (Rs)"].min(), 0), round(dd, 0),
                                      round(t["P&L (Rs)"].sum() / abs(dd), 1)]})
    path = OUT / "PERFECT_TRADES_V9_ALLTRADES.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in [("Summary", summary), ("Trades", t),
                         ("Equity Curve", pd.DataFrame({"Date": t["Date"], "P&L": t["P&L (Rs)"], "Equity": cum.round(0)}))]:
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            fill = PatternFill("solid", fgColor="1F4E78")
            for j, col in enumerate(df.columns, 1):
                c = ws.cell(row=1, column=j)
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = fill
                ws.column_dimensions[get_column_letter(j)].width = min(max(12, len(str(col)) + 3), 34)
            ws.freeze_panes = "A2"
            if name == "Trades":
                ws.auto_filter.ref = ws.dimensions
    print("\nwritten:", path)


if __name__ == "__main__":
    main()
