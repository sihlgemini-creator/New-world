"""Master Trade Generator & Report Builder for Top 6 Strategies (2021 - 2026)

Runs the audited V2 simulation engine across the 6 selected strategies:
Intraday:
  1. RSI @ 13m Continuation (Fixed SL + 1:3 RR)
  2. CMO @ 19m Zero-Line Cross (Fixed SL + 1:3 RR)
  3. RSI @ 19m Continuation (Fixed SL + 1:3 RR)

Positional:
  4. RSI @ 19m Continuation + Pure ATR Trailing Stop (1R step, 1x ATR shift)
  5. CMO @ 15m Zero-Line Cross + Pure ATR Trailing Stop (1R step, 1x ATR shift)
  6. CMO @ 17m Zero-Line Cross (Fixed SL + 1:3 RR)

Generates individual CSV trade logs + a Master Excel Report.
"""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Add v2 directory to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v2.data import load_1m, load_tf
from v2.compute import compute, clear_cache
from v2.signals import build, archetypes_for
from v2.streams import make_stream, tf_train_mask
from v2.sim import sim_intra, sim_pos
import v2.config as config

OUT_DIR = Path(__file__).resolve().parent

def run_strategy_backtest(strat_cfg, d1m):
    track = strat_cfg["track"]
    tf = strat_cfg["tf"]
    ind_name = strat_cfg["indicator"]
    params = strat_cfg["params"]
    arch = strat_cfg["arch"]
    rr = strat_cfg["rr"]
    trail_cfg = strat_cfg["trail_cfg"]
    
    tdf = load_tf(tf)
    close_tf = tdf["close"].to_numpy(np.float64)
    tm_tf = tf_train_mask(tf, d1m["n_days"], d1m["split_of_day"])
    
    rec_info = {"level": 1, "n_outputs": 1}
    outs = compute(ind_name, rec_info, params, tf)
    
    lo_tf, sh_tf = build(outs, close_tf, tm_tf, arch)
    
    idx, dr, sl, dropped = make_stream(tf, lo_tf, sh_tf)
    if len(idx) == 0:
        return pd.DataFrame()
        
    sl_pts = sl
    tp_pts = sl * rr
    
    xi_ = np.array([], dtype=np.int64)
    xd_ = np.array([], dtype=np.int8)
    
    o = d1m["o"]
    h = d1m["h"]
    l = d1m["l"]
    c = d1m["c"]
    minute = d1m["minute"]
    day_id = d1m["day_id"]
    bar_split = d1m["split_of_bar"]
    
    if track == "intraday":
        trades_raw = sim_intra(
            o, h, l, c, minute, day_id, bar_split,
            idx, dr, sl_pts, tp_pts,
            config.ENTRY_AFTER, config.ENTRY_CUTOFF, config.SQUAREOFF, -1,
            xi_, xd_, trail_cfg["mode"], trail_cfg["act_r"], trail_cfg["dist"], 0
        )
    else:
        trades_raw = sim_pos(
            o, h, l, c, minute, day_id, bar_split,
            idx, dr, sl_pts, tp_pts, config.ENTRY_AFTER, -1,
            config.MAX_HOLD_POS, xi_, xd_, trail_cfg["mode"], trail_cfg["act_r"], trail_cfg["dist"]
        )
        
    if len(trades_raw) == 0:
        return pd.DataFrame()
        
    df1m_raw = pd.read_parquet(config.DATA / "nifty_1m.parquet")
    dt_arr = df1m_raw["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").values
    
    reason_map = {
        0: "Take Profit Hit",
        1: "Stop Loss / Trailing SL Hit",
        2: "Intraday EOD Square-Off",
        3: "End of Data Flush",
        4: "Max Hold Time Limit Exceeded",
        5: "Signal Reversal Exit",
        6: "Time Exit"
    }
    
    trade_records = []
    for row in trades_raw:
        entry_idx = int(row[0])
        exit_idx = int(row[1])
        pos_dir = "LONG" if int(row[2]) == 1 else "SHORT"
        entry_px = float(row[3])
        exit_px = float(row[4])
        pts = float(row[5])
        mfe = float(row[6])
        mae = float(row[7])
        reason_code = int(row[8])
        
        entry_time = str(dt_arr[entry_idx]) if entry_idx < len(dt_arr) else f"Bar_{entry_idx}"
        exit_time = str(dt_arr[exit_idx]) if exit_idx < len(dt_arr) else f"Bar_{exit_idx}"
        
        pnl_pct = (pts / entry_px) * 100.0
        
        trade_records.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "direction": pos_dir,
            "entry_price": round(entry_px, 2),
            "exit_price": round(exit_px, 2),
            "pnl_points": round(pts, 2),
            "pnl_pct": round(pnl_pct, 4),
            "exit_reason": reason_map.get(reason_code, f"Code_{reason_code}"),
            "mfe_pts": round(mfe, 2),
            "mae_pts": round(mae, 2),
            "holding_bars_1m": exit_idx - entry_idx
        })
        
    df_trades = pd.DataFrame(trade_records)
    df_trades["cumulative_pnl_pts"] = df_trades["pnl_points"].cumsum().round(2)
    df_trades.insert(0, "trade_id", np.arange(1, len(df_trades) + 1))
    return df_trades


def main():
    print("=" * 80)
    print("GENERATING DETAILED TRADE LOGS FOR TOP 6 STRATEGIES (2021 - 2026)")
    print("=" * 80)
    
    d1m = load_1m()
    
    strategies = [
        # Intraday
        {
            "id": "INTRADAY_1",
            "name": "RSI @ 13m Continuation (Fixed SL + 1:3 RR)",
            "track": "intraday",
            "tf": 13,
            "indicator": "RSI",
            "params": {"timeperiod": 30},
            "arch": "cont",
            "rr": 3.0,
            "trail_cfg": {"mode": 0, "act_r": 0.0, "dist": 0.0},
            "filename": "INTRADAY_STRATEGY_1_RSI_13m_TRADES.csv"
        },
        {
            "id": "INTRADAY_2",
            "name": "CMO @ 19m Zero-Line Cross (Fixed SL + 1:3 RR)",
            "track": "intraday",
            "tf": 19,
            "indicator": "CMO",
            "params": {"timeperiod": 14},
            "arch": "hist0",
            "rr": 3.0,
            "trail_cfg": {"mode": 0, "act_r": 0.0, "dist": 0.0},
            "filename": "INTRADAY_STRATEGY_2_CMO_19m_TRADES.csv"
        },
        {
            "id": "INTRADAY_3",
            "name": "RSI @ 19m Continuation (Fixed SL + 1:3 RR)",
            "track": "intraday",
            "tf": 19,
            "indicator": "RSI",
            "params": {"timeperiod": 30},
            "arch": "cont",
            "rr": 3.0,
            "trail_cfg": {"mode": 0, "act_r": 0.0, "dist": 0.0},
            "filename": "INTRADAY_STRATEGY_3_RSI_19m_TRADES.csv"
        },
        # Positional
        {
            "id": "POSITIONAL_1",
            "name": "RSI @ 19m Continuation + Pure ATR Trail",
            "track": "positional",
            "tf": 19,
            "indicator": "RSI",
            "params": {"timeperiod": 30},
            "arch": "cont",
            "rr": 3.0,
            "trail_cfg": {"mode": 2, "act_r": 1.0, "dist": 1.0},
            "filename": "POSITIONAL_STRATEGY_1_RSI_19m_ATR_TRAIL_TRADES.csv"
        },
        {
            "id": "POSITIONAL_2",
            "name": "CMO @ 15m Zero-Line Cross + Pure ATR Trail",
            "track": "positional",
            "tf": 15,
            "indicator": "CMO",
            "params": {"timeperiod": 14},
            "arch": "hist0",
            "rr": 3.0,
            "trail_cfg": {"mode": 2, "act_r": 1.0, "dist": 1.0},
            "filename": "POSITIONAL_STRATEGY_2_CMO_15m_ATR_TRAIL_TRADES.csv"
        },
        {
            "id": "POSITIONAL_3",
            "name": "CMO @ 17m Zero-Line Cross (Fixed SL + 1:3 RR)",
            "track": "positional",
            "tf": 17,
            "indicator": "CMO",
            "params": {"timeperiod": 14},
            "arch": "hist0",
            "rr": 3.0,
            "trail_cfg": {"mode": 0, "act_r": 0.0, "dist": 0.0},
            "filename": "POSITIONAL_STRATEGY_3_CMO_17m_FIXED_TRADES.csv"
        }
    ]
    
    excel_path = OUT_DIR / "ALL_6_STRATEGIES_MASTER_TRADE_REPORT.xlsx"
    summary_rows = []
    
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for s in strategies:
            print(f"\n[+] Backtesting & extracting trade log for: {s['name']}...")
            df_t = run_strategy_backtest(s, d1m)
            
            # Save individual CSV
            csv_path = OUT_DIR / s["filename"]
            df_t.to_csv(csv_path, index=False)
            print(f"    -> Saved CSV: {csv_path.name} ({len(df_t)} trades)")
            
            # Write sheet in Excel
            sheet_name = s["id"]
            df_t.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Compute performance stats
            win_mask = df_t["pnl_points"] > 0
            wins = win_mask.sum()
            losses = (df_t["pnl_points"] < 0).sum()
            wr = (wins / len(df_t)) * 100.0 if len(df_t) > 0 else 0.0
            total_pts = df_t["pnl_points"].sum()
            avg_pts = df_t["pnl_points"].mean()
            
            gross_win = df_t[win_mask]["pnl_points"].sum()
            gross_loss = abs(df_t[~win_mask]["pnl_points"].sum())
            pf = gross_win / gross_loss if gross_loss > 0 else np.nan
            
            cum = df_t["cumulative_pnl_pts"]
            peak = cum.cummax()
            dd = peak - cum
            max_dd = dd.max()
            
            summary_rows.append({
                "Strategy ID": s["id"],
                "Strategy Name": s["name"],
                "Track": s["track"].upper(),
                "Timeframe": f"{s['tf']}m",
                "Indicator": s["indicator"],
                "Total Trades": len(df_t),
                "Win Rate (%)": round(wr, 2),
                "Profit Factor": round(pf, 2),
                "Total PnL (pts)": round(total_pts, 2),
                "Avg PnL / Trade (pts)": round(avg_pts, 2),
                "Max Drawdown (pts)": round(max_dd, 2)
            })
            
        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_excel(writer, sheet_name="SUMMARY", index=False)
        
    print("\n" + "=" * 80)
    print("SUCCESS: ALL TRADE LOGS AND MASTER EXCEL REPORT GENERATED!")
    print(f"Master Excel Deliverable: {excel_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
