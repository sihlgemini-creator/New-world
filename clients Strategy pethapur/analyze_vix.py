"""How India VIX impacts the TP70+SL100 strategy (2024-2026 trades).

Joins VIX (minute close, last quote at/before the timestamp) onto each closed
structure of results/tp70_2024_2026/trade_ledger.csv and reports:
  - P&L stats bucketed by VIX at entry
  - P&L stats bucketed by VIX change during the trade
  - same split by exit reason (SHORT_SL trades vs SHORT_TP trades)
"""
import pandas as pd

vix = pd.read_csv("INDIA VIX_minute.csv", parse_dates=["date"])
vix = vix.sort_values("date").set_index("date")["close"]

def vix_at(ts):
    ts = pd.Timestamp(ts)
    sub = vix.loc[:ts]
    return sub.iloc[-1] if len(sub) else None

t = pd.read_csv(r"results/tp70_2024_2026/trade_ledger.csv")
t = t[t.status.isin(["COMPLETED", "CLOSED"])].copy()
t["entry_time"] = pd.to_datetime(t.entry_time)
t["exit_time"] = pd.to_datetime(t.exit_time)
t["vix_entry"] = t.entry_time.map(vix_at)
t["vix_exit"] = t.exit_time.map(vix_at)
t["vix_chg"] = t.vix_exit - t.vix_entry
t["ret"] = t.realized_net_pnl

out = []
def block(df, label):
    if not len(df):
        return
    out.append({
        "bucket": label, "trades": len(df),
        "net_pnl": round(df.ret.sum(), 0),
        "avg_pnl": round(df.ret.mean(), 0),
        "win_rate": round((df.ret > 0).mean(), 3),
        "n_SL": int(df.exit_reason.str.contains("SL").sum()),
        "avg_vix_chg": round(df.vix_chg.mean(), 2),
    })

t["vix_bucket"] = pd.cut(t.vix_entry, [0, 11, 13, 15, 18, 100],
                         labels=["<11", "11-13", "13-15", "15-18", ">18"])
for b, df in t.groupby("vix_bucket", observed=True):
    block(df, f"VIX@entry {b}")

t["chg_bucket"] = pd.cut(t.vix_chg, [-100, -2, -0.5, 0.5, 2, 100],
                         labels=["VIX fell >2", "fell 0.5-2", "flat +/-0.5", "rose 0.5-2", "VIX rose >2"])
for b, df in t.groupby("chg_bucket", observed=True):
    block(df, f"{b}")

block(t[t.exit_reason.str.contains("SL", na=False)], "ALL SHORT_SL exits")
block(t[t.exit_reason.str.contains("TP", na=False)], "ALL SHORT_TP exits")

r = pd.DataFrame(out)
r.to_csv(r"results/tp70_2024_2026/vix_impact.csv", index=False)
print(r.to_string(index=False))

# monthly VIX level vs monthly P&L
t["month"] = t.exit_time.dt.to_period("M")
mm = t.groupby("month").agg(pnl=("ret", "sum"), vix=("vix_entry", "mean"),
                            sl=("exit_reason", lambda s: s.str.contains("SL").sum()))
mm["pnl"] = mm.pnl.round(0); mm["vix"] = mm.vix.round(1)
print("\nMonthly: avg entry VIX vs net P&L")
print(mm.to_string())
corr = mm[["pnl", "vix"]].corr().iloc[0, 1]
print(f"\ncorrelation(monthly net P&L, avg entry VIX) = {corr:.2f}")
