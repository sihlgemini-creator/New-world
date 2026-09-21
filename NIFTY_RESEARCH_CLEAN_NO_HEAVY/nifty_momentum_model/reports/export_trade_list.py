"""
Generate Detailed Trade Log for:
Positional 20M | OBV_Mom + MFI_Mom | SL: 1.75x ATR | RR: 1.5 | Trailing: None
"""
import pandas as pd
import numpy as np
import talib
from pathlib import Path

DATA_CSV = Path(r"D:\volume testing\NIFTY_RESAMPLED_1_20M\NIFTY_SPOT_20M_2021_LATEST.csv")
PARQUET_1M = Path(r"D:\volume testing\Ta-lib universal backtest - Code Only\v2_exhaustive_research\data\nifty_1m.parquet")
OUTPUT_CSV = Path(r"D:\volume testing\nifty_momentum_model\reports\OBV_MFI_20M_TRADE_LIST.csv")

def generate_trade_list():
    df1m = pd.read_parquet(PARQUET_1M)
    df1m["datetime"] = pd.to_datetime(df1m["datetime"])
    df1m = df1m.sort_values("datetime").reset_index(drop=True)
    
    df20 = pd.read_csv(DATA_CSV, low_memory=False)
    df20.columns = [c.lower().strip() for c in df20.columns]
    df20["datetime"] = pd.to_datetime(df20["datetime"])
    df20 = df20.sort_values("datetime").reset_index(drop=True)
    
    # Indicators on 20M
    c20 = df20["close"].values.astype(float)
    h20 = df20["high"].values.astype(float)
    l20 = df20["low"].values.astype(float)
    v20 = df20["volume"].values.astype(float)
    
    obv = talib.OBV(c20, v20)
    obv_ema = talib.EMA(obv, 20)
    mfi = talib.MFI(h20, l20, c20, v20, 14)
    atr = talib.ATR(h20, l20, c20, 14)
    
    long_cond = (obv > obv_ema) & (mfi > 50.0)
    short_cond = (obv < obv_ema) & (mfi < 50.0)
    
    # Map to 1m
    m_1m = len(df1m)
    dt1m_vals = df1m["datetime"].values
    tf_close_dt = (df20["datetime"] + pd.Timedelta(minutes=20)).values
    idx_1m = np.searchsorted(dt1m_vals, tf_close_dt, side="left")
    valid_map = (idx_1m < m_1m) & (dt1m_vals[np.clip(idx_1m, 0, m_1m - 1)] == tf_close_dt)
    
    entries_1m = np.zeros(m_1m, dtype=np.int8)
    sl_dist_1m = np.zeros(m_1m, dtype=np.float64)
    
    for i_20 in range(len(df20)):
        if valid_map[i_20]:
            k = idx_1m[i_20]
            if long_cond[i_20]:
                entries_1m[k] = 1
                sl_dist_1m[k] = max(atr[i_20] * 1.75, 15.0)
            elif short_cond[i_20]:
                entries_1m[k] = -1
                sl_dist_1m[k] = max(atr[i_20] * 1.75, 15.0)
                
    # 1m bar arrays
    o = df1m["open"].values
    h = df1m["high"].values
    l = df1m["low"].values
    c = df1m["close"].values
    dt = df1m["datetime"].values
    mins = (df1m["datetime"].dt.hour * 60 + df1m["datetime"].dt.minute).values
    dates = pd.factorize(df1m["datetime"].dt.date)[0]
    
    # Simulation
    pos = 0
    entry_p = sl_p = tp_p = 0.0
    entry_bar = entry_day = 0
    trade_list = []
    
    for i in range(m_1m):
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
                net_pts = gross_pts - 4.0 # 4.0 friction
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
                    "Holding_Minutes": i - entry_bar,
                    "Gross_Points": round(gross_pts, 2),
                    "Net_Points": round(net_pts, 2),
                })
                pos = 0
                
        if pos == 0 and entries_1m[i] != 0:
            bm = mins[i]
            if 559 <= bm <= 900:
                pos = entries_1m[i]
                entry_p = o[i]
                entry_bar = i
                entry_day = dates[i]
                sl_d = sl_dist_1m[i]
                if pos == 1:
                    sl_p = entry_p - sl_d
                    tp_p = entry_p + sl_d * 1.5
                else:
                    sl_p = entry_p + sl_d
                    tp_p = entry_p - sl_d * 1.5

    df_out = pd.DataFrame(trade_list)
    df_out["Cumulative_Net_Points"] = df_out["Net_Points"].cumsum().round(2)
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"Generated {len(df_out)} trades and saved to {OUTPUT_CSV}")
    print("\nFirst 10 Trades Preview:")
    print(df_out.head(10)[["Trade_Num", "Direction", "Entry_Time", "Entry_Price", "Exit_Time", "Exit_Price", "Exit_Reason", "Net_Points", "Cumulative_Net_Points"]])
    print("\nLast 10 Trades Preview:")
    print(df_out.tail(10)[["Trade_Num", "Direction", "Entry_Time", "Entry_Price", "Exit_Time", "Exit_Price", "Exit_Reason", "Net_Points", "Cumulative_Net_Points"]])

if __name__ == "__main__":
    generate_trade_list()
