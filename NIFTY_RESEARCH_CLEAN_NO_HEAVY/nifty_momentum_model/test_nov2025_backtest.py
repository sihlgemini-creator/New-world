"""
Pure 20M Simulation strictly from 2025-11-03 (Genuine Continuous Volume Period)
=============================================================================
Strategy: Positional 20M | OBV_Mom + MFI_Mom | SL: 1.75x ATR | RR: 1.5 | Trailing: None
Timeline: 2025-11-03 to 2026-08-25
"""
import pandas as pd
import numpy as np
import talib
from pathlib import Path

DATA_20M_CSV = Path(r"D:\volume testing\NIFTY_RESAMPLED_1_20M\NIFTY_SPOT_20M_2021_LATEST.csv")
OUTPUT_CSV = Path(r"D:\volume testing\nifty_momentum_model\reports\OBV_MFI_20M_POST_NOV2025_TRADE_LIST.csv")

def run_nov2025_pure_backtest():
    raw = pd.read_csv(DATA_20M_CSV, low_memory=False)
    raw.columns = [c.lower().strip() for c in raw.columns]
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    raw = raw.sort_values("datetime").reset_index(drop=True)
    
    # Filter strictly from 2025-11-03
    df = raw[raw["datetime"] >= pd.Timestamp("2025-11-03")].reset_index(drop=True)
    
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)
    dt = df["datetime"].values
    
    mins = (df["datetime"].dt.hour * 60 + df["datetime"].dt.minute).values
    dates = pd.factorize(df["datetime"].dt.date)[0]
    
    # Indicators on 20M
    obv = talib.OBV(c, v)
    obv_ema = talib.EMA(obv, 20)
    mfi = talib.MFI(h, l, c, v, 14)
    atr = talib.ATR(h, l, c, 14)
    
    long_cond = (obv > obv_ema) & (mfi > 50.0)
    short_cond = (obv < obv_ema) & (mfi < 50.0)
    
    n = len(df)
    pos = 0 # 0=FLAT, 1=LONG, -1=SHORT
    entry_p = sl_p = tp_p = 0.0
    entry_bar = entry_day = 0
    trade_list = []
    
    for i in range(n):
        # 1. Exit Evaluation on 20M Bar
        if pos != 0:
            bh, bl, bc, bo = h[i], l[i], c[i], o[i]
            bd = dates[i]
            ex_reason = None
            ex_p = 0.0
            
            if pos == 1:
                if bl <= sl_p:
                    ex_reason = "SL Hit"
                    ex_p = sl_p if bo > sl_p else bo
                elif bh >= tp_p:
                    ex_reason = "TP Hit"
                    ex_p = tp_p if bo < tp_p else bo
                elif bd - entry_day >= 4:
                    ex_reason = "Max 4 Days Hold"
                    ex_p = bc
            else:
                if bh >= sl_p:
                    ex_reason = "SL Hit"
                    ex_p = sl_p if bo < sl_p else bo
                elif bl <= tp_p:
                    ex_reason = "TP Hit"
                    ex_p = tp_p if bo > tp_p else bo
                elif bd - entry_day >= 4:
                    ex_reason = "Max 4 Days Hold"
                    ex_p = bc
                    
            if ex_reason is not None:
                gross_pts = pos * (ex_p - entry_p)
                net_pts = gross_pts - 4.0 # Flat 4.0 friction
                trade_list.append({
                    "Trade_Num": len(trade_list) + 1,
                    "Direction": "LONG" if pos == 1 else "SHORT",
                    "Entry_Time": str(pd.Timestamp(dt[entry_bar])),
                    "Entry_Price": round(entry_p, 2),
                    "Exit_Time": str(pd.Timestamp(dt[i])),
                    "Exit_Price": round(ex_p, 2),
                    "Stop_Loss": round(sl_p, 2),
                    "Take_Profit": round(tp_p, 2),
                    "Exit_Reason": ex_reason,
                    "Holding_20M_Bars": i - entry_bar,
                    "Gross_Points": round(gross_pts, 2),
                    "Net_Points": round(net_pts, 2),
                })
                pos = 0
                
        # 2. Entry on Next Bar Open
        if pos == 0 and (i + 1 < n):
            bm = mins[i]
            if 559 <= bm <= 900: # 09:20 to 15:00
                if long_cond[i]:
                    pos = 1
                    entry_bar = i + 1
                    entry_p = o[entry_bar]
                    entry_day = dates[entry_bar]
                    init_risk = max(atr[i] * 1.75, 15.0)
                    sl_p = entry_p - init_risk
                    tp_p = entry_p + init_risk * 1.5
                elif short_cond[i]:
                    pos = -1
                    entry_bar = i + 1
                    entry_p = o[entry_bar]
                    entry_day = dates[entry_bar]
                    init_risk = max(atr[i] * 1.75, 15.0)
                    sl_p = entry_p + init_risk
                    tp_p = entry_p - init_risk * 1.5

    df_out = pd.DataFrame(trade_list)
    df_out["Cumulative_Net_Points"] = df_out["Net_Points"].cumsum().round(2)
    df_out.to_csv(OUTPUT_CSV, index=False)
    
    pnl = df_out["Net_Points"].values
    wins = pnl > 0
    nw = int(wins.sum())
    nl = int((~wins).sum())
    
    gross_w = float(pnl[wins].sum()) if nw > 0 else 0.0
    gross_l = float(abs(pnl[~wins].sum())) if nl > 0 else 1e-6
    pf = gross_w / gross_l
    
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(cum)
    max_dd = float((cum - peak).min())
    
    print("\n" + "=" * 75)
    print("  PURE 20M SIMULATION (2025-11-03 ONWARD — 100% CLEAN VOLUME)")
    print("=" * 75)
    print(f"  Total Trades        : {len(df_out)}")
    print(f"  Winning Trades      : {nw} ({nw/len(df_out)*100:.2f}%)")
    print(f"  Losing Trades       : {nl} ({nl/len(df_out)*100:.2f}%)")
    print(f"  Profit Factor (PF)  : {pf:.3f}")
    print(f"  Avg Winning Trade   : +{pnl[wins].mean():.2f} pts")
    print(f"  Avg Losing Trade    : -{abs(pnl[~wins].mean()):.2f} pts")
    print(f"  Win / Loss Ratio    : {pnl[wins].mean() / abs(pnl[~wins].mean()):.2f}x")
    print(f"  Expectancy / Trade  : +{pnl.mean():.2f} NIFTY pts (after 4.0 pt friction)")
    print(f"  Total Net Profit    : +{pnl.sum():.2f} NIFTY Points")
    print(f"  Max Drawdown (DD)   : {max_dd:.2f} pts")
    print("=" * 75)
    print(f"\nExit Reasons Breakdown:")
    print(df_out['Exit_Reason'].value_counts())
    print(f"\nTrade list saved to: {OUTPUT_CSV}")
    print("\nFirst 10 Trades:")
    print(df_out.head(10)[["Trade_Num", "Direction", "Entry_Time", "Entry_Price", "Exit_Time", "Exit_Price", "Exit_Reason", "Net_Points", "Cumulative_Net_Points"]])
    print("\nLast 10 Trades:")
    print(df_out.tail(10)[["Trade_Num", "Direction", "Entry_Time", "Entry_Price", "Exit_Time", "Exit_Price", "Exit_Reason", "Net_Points", "Cumulative_Net_Points"]])

if __name__ == "__main__":
    run_nov2025_pure_backtest()
