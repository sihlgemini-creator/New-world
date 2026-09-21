"""Verify Numba signal generation matches pure-Python exactly."""
import numpy as np
import pandas as pd
from pathlib import Path
import time

import vb_strategy as vbs


def compute_vb_signals_python(src, per, mult):
    """Pure-python copy of compute_vb_signals for validation."""
    smrng = vbs.compute_smoothrng(src, per, mult)
    filt = vbs.compute_rngfilt(src, smrng)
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

    return long_sig, short_sig


def main():
    csv_path = Path("sensex spot/SENSEX_3m.csv")
    df = pd.read_csv(csv_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    src = df["Close"].values.astype(np.float64)

    print(f"Loaded {len(src)} 3m candles")
    print(f"Numba available: {vbs.HAS_NUMBA}")

    # Pure python timing
    t0 = time.time()
    py_long, py_short = compute_vb_signals_python(src, 58, 6.4)
    py_time = time.time() - t0
    print(f"Pure Python: {py_time:.3f}s  buys={py_long.sum()}  sells={py_short.sum()}")

    # Numba timing (first call includes compile)
    t0 = time.time()
    nb_long, nb_short = vbs.compute_vb_signals(src, 58, 6.4)
    nb_time1 = time.time() - t0
    print(f"Numba 1st call (compile): {nb_time1:.3f}s")

    t0 = time.time()
    nb_long, nb_short = vbs.compute_vb_signals(src, 58, 6.4)
    nb_time2 = time.time() - t0
    print(f"Numba 2nd call: {nb_time2:.3f}s  buys={nb_long.sum()}  sells={nb_short.sum()}")

    match = np.array_equal(py_long, nb_long) and np.array_equal(py_short, nb_short)
    print(f"Signal match: {match}")
    if not match:
        diff_long = np.where(py_long != nb_long)[0]
        diff_short = np.where(py_short != nb_short)[0]
        print(f"Differing long bars: {diff_long[:10]}")
        print(f"Differing short bars: {diff_short[:10]}")
        raise SystemExit(1)
    print("OK — Numba signals identical to pure-Python.")


if __name__ == "__main__":
    main()
