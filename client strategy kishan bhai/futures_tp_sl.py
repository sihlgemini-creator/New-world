"""TP/SL combo sweep on NIFTY futures signal trades.

For each trade (entry at futures open of entry candle, signal exit at reverse
signal candle open), apply fixed % stop-loss and take-profit. TP and SL are
swept from 0.2% to 3.0% in 0.2% steps (all combos). If a candle's high/low
hits both TP and SL, SL is assumed first (conservative). If neither is hit
before the reverse signal, exit at the signal price.
"""
import pandas as pd
import numpy as np
import itertools

FUT_FILE = "NSE_NIFTY1!, 30 (1).csv"
CONFIGS = {
    "config1_240M_30M": "signals_config1_240M_30M.csv",
    "config2_30M_30M": "signals_config2_30M_30M.csv",
}

fut = pd.read_csv(FUT_FILE)
fut["time"] = pd.to_datetime(fut["time"]).dt.tz_localize(None)
fut = fut.set_index("time").sort_index()
times = fut.index
high = fut["high"].values
low = fut["low"].values
openp = fut["open"].values


def get_segments(sig_file):
    """Return list of (side, entry_idx, exit_idx) segments in futures-bar indices."""
    sig = pd.read_csv(sig_file)
    sig["entry_time"] = pd.to_datetime(sig["Trade_Entry_Time_Next_Candle_Open"])
    idx_map = {t: i for i, t in enumerate(times)}
    segs = []
    pos = None
    for _, s in sig.iterrows():
        i = idx_map.get(s["entry_time"])
        if i is None:
            continue
        side = s["Signal_Type"]
        if pos is None:
            pos = (side, i)
        elif side != pos[0]:
            segs.append((pos[0], pos[1], i))  # side, entry_idx, exit_idx
            pos = (side, i)
    return segs


def simulate(segments, tp_pct, sl_pct):
    pnls = []
    for side, ei, xi in segments:
        entry = openp[ei]
        tp = entry * (1 + tp_pct / 100) if side == "BUY" else entry * (1 - tp_pct / 100)
        sl = entry * (1 - sl_pct / 100) if side == "BUY" else entry * (1 + sl_pct / 100)
        exit_price = None
        for j in range(ei, xi + 1):
            h, l = high[j], low[j]
            if side == "BUY":
                if l <= sl:  # conservative: SL first if both hit
                    exit_price = sl
                    break
                if h >= tp:
                    exit_price = tp
                    break
            else:
                if h >= sl:
                    exit_price = sl
                    break
                if l <= tp:
                    exit_price = tp
                    break
        if exit_price is None:
            exit_price = openp[xi]
        pnl = (exit_price - entry) if side == "BUY" else (entry - exit_price)
        pnls.append(pnl)
    return np.array(pnls)


def metrics(pnls):
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    return {
        "total_pnl": round(pnls.sum(), 1),
        "accuracy_%": round(100 * len(wins) / len(pnls), 2),
        "RR": round(wins.mean() / abs(losses.mean()), 2) if len(wins) and len(losses) else None,
        "PF": round(wins.sum() / abs(losses.sum()), 2) if len(losses) and losses.sum() != 0 else None,
    }


pcts = [round(0.2 * x, 1) for x in range(1, 16)]  # 0.2 .. 3.0
all_rows = []
for name, f in CONFIGS.items():
    segs = get_segments(f)
    rows = []
    for tp, sl in itertools.product(pcts, pcts):
        m = metrics(simulate(segs, tp, sl))
        rows.append({"config": name, "TP_%": tp, "SL_%": sl, **m})
    df = pd.DataFrame(rows)
    df.to_csv(f"tpsl_sweep_{name}.csv", index=False)
    all_rows.append(df)

    print(f"\n===== {name} : TOP 10 by Total PnL =====")
    print(df.nlargest(10, "total_pnl").to_string(index=False))
    print(f"\n----- {name} : TOP 5 within TP<=2% & SL<=2% -----")
    sub = df[(df["TP_%"] <= 2.0) & (df["SL_%"] <= 2.0)]
    print(sub.nlargest(5, "total_pnl").to_string(index=False))
    print(f"\n----- {name} : symmetric 3% TP / 3% SL -----")
    print(df[(df["TP_%"] == 3.0) & (df["SL_%"] == 3.0)].to_string(index=False))

pd.concat(all_rows).to_csv("tpsl_sweep_all.csv", index=False)
