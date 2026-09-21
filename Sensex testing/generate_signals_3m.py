"""
Generate Sensex 3m Virat Bharat Buy/Sell signals using the EXACT existing
strategy logic. No backtesting, no SL/TP, no P&L.

Parameters: vb_per=58, vb_mult=6.4
Outputs: sensex_3m_signals.csv, sensex_3m_signals.xlsx
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.vb_strategy import compute_ema, load_csv


def compute_smoothrng(x: np.ndarray, t: int, m: float) -> np.ndarray:
    """Identical to optimizer.vb_strategy.compute_smoothrng."""
    diff = np.abs(x - np.roll(x, 1))
    diff[0] = np.nan
    avrng = compute_ema(diff, t)
    return compute_ema(avrng, t * 2 - 1) * m


def compute_rngfilt(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Identical to optimizer.vb_strategy.compute_rngfilt."""
    n = len(x)
    rf = np.full(n, np.nan)
    for i in range(n):
        if np.isnan(x[i]) or np.isnan(r[i]):
            continue
        if i == 0 or np.isnan(rf[i - 1]):
            rf[i] = x[i]
        else:
            prev = rf[i - 1]
            if x[i] > prev:
                rf[i] = prev if (x[i] - r[i] < prev) else (x[i] - r[i])
            else:
                rf[i] = prev if (x[i] + r[i] > prev) else (x[i] + r[i])
    return rf


def compute_vb_signals_full(src: np.ndarray, per: int, mult: float) -> dict:
    """
    Exact copy of compute_vb_signals with extra intermediate outputs.
    Returns: long_sig, short_sig, range_filter, up_counter, down_counter.
    """
    smrng = compute_smoothrng(src, per, mult)
    filt = compute_rngfilt(src, smrng)
    n = len(src)
    up = np.zeros(n)
    dn = np.zeros(n)
    for i in range(1, n):
        if np.isnan(filt[i]) or np.isnan(filt[i - 1]):
            continue
        if filt[i] > filt[i - 1]:
            up[i] = up[i - 1] + 1
            dn[i] = 0
        elif filt[i] < filt[i - 1]:
            up[i] = 0
            dn[i] = dn[i - 1] + 1
        else:
            up[i] = up[i - 1]
            dn[i] = dn[i - 1]

    longCond = np.zeros(n, bool)
    shortCond = np.zeros(n, bool)
    for i in range(1, n):
        if np.isnan(src[i]) or np.isnan(filt[i]):
            continue
        longCond[i] = (src[i] > filt[i]) and (src[i] != src[i - 1]) and (up[i] > 0)
        shortCond[i] = (src[i] < filt[i]) and (src[i] != src[i - 1]) and (dn[i] > 0)

    CondIni = np.zeros(n)
    long_sig = np.zeros(n, bool)
    short_sig = np.zeros(n, bool)
    for i in range(1, n):
        if longCond[i]:
            CondIni[i] = 1
        elif shortCond[i]:
            CondIni[i] = -1
        else:
            CondIni[i] = CondIni[i - 1]
        long_sig[i] = longCond[i] and CondIni[i - 1] == -1
        short_sig[i] = shortCond[i] and CondIni[i - 1] == 1

    return {
        "long_sig": long_sig,
        "short_sig": short_sig,
        "range_filter": filt,
        "up_counter": up,
        "down_counter": dn,
    }


def main() -> int:
    data_dir = Path("sensex spot")
    df = load_csv(data_dir / "SENSEX_3m.csv")

    vb_per = 58
    vb_mult = 6.4
    src = df["close"].values.astype(np.float64)

    sigs = compute_vb_signals_full(src, vb_per, vb_mult)

    out = pd.DataFrame({
        "Datetime": df["Datetime"],
        "Close": df["close"],
        "Buy Signal": sigs["long_sig"],
        "Sell Signal": sigs["short_sig"],
        "Virat Bharat Period": vb_per,
        "Virat Bharat Multiplier": vb_mult,
        "Range Filter Value": sigs["range_filter"],
        "Up Counter": sigs["up_counter"].astype(int),
        "Down Counter": sigs["down_counter"].astype(int),
    })

    csv_path = Path("sensex_3m_signals.csv")
    xlsx_path = Path("sensex_3m_signals.xlsx")
    out.to_csv(csv_path, index=False)
    out.to_excel(xlsx_path, index=False)

    n_buy = int(sigs["long_sig"].sum())
    n_sell = int(sigs["short_sig"].sum())
    print(f"Total bars    : {len(df)}")
    print(f"Buy signals   : {n_buy}")
    print(f"Sell signals  : {n_sell}")
    print(f"CSV saved     : {csv_path.resolve()}")
    print(f"Excel saved   : {xlsx_path.resolve()}")

    # Show first 20 signal rows
    sig_rows = out[(out["Buy Signal"]) | (out["Sell Signal"])].head(20)
    print("\nFirst 20 signal rows:")
    print(sig_rows.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
