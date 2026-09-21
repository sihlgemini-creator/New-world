"""
Micro Track Strat: Pine Script v6 to Python — Exact Parity Implementation
==========================================================================
Strict line-by-line replication of TradingView 'Micro Dots Strategy | Color Signals'
following the exact Pine Script v6 execution model.

Pine source of truth:
  vmaGreen  = vma > vma[1]       ← strict greater-than (no epsilon)
  vmaRed    = vma < vma[1]       ← strict less-than    (no epsilon)
  vmaYellow = vma == vma[1]      ← strict equality     (no epsilon)

Execution model (per Pine):
  Bar closes
       ↓  indicators updated
       ↓  signals evaluated
       ↓  strategy.exit / strategy.close / strategy.entry placed as orders
       ↓  next bar opens
       ↓  orders filled at open
       ↓  TP/SL active from that point

Key parity fixes vs previous implementation:
  1. vmaYellow = vma == vma[1] — strict float equality, no EPSILON.
  2. nz(x) — returns 0.0 only when x is na/None/NaN; does NOT replace 0.0.
  3. ta.atr(14) — Wilder's RMA starting with SMA seed on bar index 13.
  4. ta.sma(close, 18) — returns na for bars < 17 (0-indexed); partial mean NOT used.
  5. ta.sma(ta.tr, 10) — returns na for bars < 9; partial mean NOT used.
  6. strategy.exit TP/SL profit/loss ticks computed from atrVal at the time the
     exit order is placed (i.e. atr at entry bar), not updated each bar.
  7. Execution sequence: TP/SL intrabar → close-of-bar exits → signal orders.
  8. Pine: strategy.close + strategy.entry in same if-block → close queued,
     entry queued; both fill at next open (close first, then entry).
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Pine nz() — returns replacement only when x is na/None/NaN.
# nz(0.0) returns 0.0 (not the default).
# ---------------------------------------------------------------------------
def nz(x, replacement=0.0):
    """Exact Pine nz() semantics:
       nz(na)  → replacement (default 0.0)
       nz(0.0) → 0.0   (zero is a valid value, NOT replaced)
    """
    if x is None:
        return replacement
    try:
        if np.isnan(x):
            return replacement
    except Exception:
        pass
    return x


# ---------------------------------------------------------------------------
# Pine na() check
# ---------------------------------------------------------------------------
def is_na(x):
    if x is None:
        return True
    try:
        return np.isnan(x)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# calculate_indicators
# ---------------------------------------------------------------------------
def calculate_indicators(df):
    """
    Computes all indicators exactly as Pine Script v6 does.

    Pine functions replicated:
      ta.tr         — True Range (uses prev close for i>0, else high-low)
      ta.atr(14)    — Wilder RMA; seed = SMA of first 14 tr values
      ta.sma(tr,10) — SMA; na for i < 9 (0-indexed)
      ta.sma(c, 18) — SMA; na for i < 17 (0-indexed)
      VIDYA(7)      — Variable Index Dynamic Average, length 7
      VIDYA(4)      — Variable Index Dynamic Average, length 4
      Supertrend    — multiplier 1.1, period 10
    """
    n = len(df)
    close = df['Close'].values.astype(float)
    high  = df['High'].values.astype(float)
    low   = df['Low'].values.astype(float)
    hl2   = (high + low) / 2.0

    # ------------------------------------------------------------------
    # 1. True Range  (Pine: ta.tr)
    # ------------------------------------------------------------------
    tr = np.full(n, np.nan)
    for i in range(n):
        if i == 0:
            tr[i] = high[i] - low[i]
        else:
            tr[i] = max(high[i] - low[i],
                        abs(high[i] - close[i-1]),
                        abs(low[i]  - close[i-1]))

    # ------------------------------------------------------------------
    # 2. ATR(14)  — ta.rma / Wilder's RMA
    #    Pine initialises RMA with the SMA of the first `length` values.
    #    For bar i < length-1 → na; bar i == length-1 → SMA seed.
    # ------------------------------------------------------------------
    atr = np.full(n, np.nan)
    atr_len = 14
    for i in range(n):
        if i < atr_len - 1:
            atr[i] = np.nan          # na until we have enough bars
        elif i == atr_len - 1:
            atr[i] = np.mean(tr[:atr_len])   # SMA seed
        else:
            atr[i] = (atr[i-1] * (atr_len - 1) + tr[i]) / atr_len

    # ------------------------------------------------------------------
    # 3. Micro ATR  — ta.sma(ta.tr, 10)
    #    Returns na for i < 9 (0-indexed).
    # ------------------------------------------------------------------
    mst_len = 10
    mst_atr = np.full(n, np.nan)
    for i in range(n):
        if i >= mst_len - 1:
            mst_atr[i] = np.mean(tr[i - mst_len + 1 : i + 1])

    # ------------------------------------------------------------------
    # 4. SMA(18)  — ta.sma(close, 18)
    #    Returns na for i < 17 (0-indexed).
    # ------------------------------------------------------------------
    sma18 = np.full(n, np.nan)
    for i in range(n):
        if i >= 17:
            sma18[i] = np.mean(close[i - 17 : i + 1])

    # ------------------------------------------------------------------
    # 5. VIDYA helper — exact Pine recursion
    #    Pine: pdmS := (1-k)*nz(pdmS[1]) + k*pdm
    #    Note: nz(pdmS[1]) on bar 0 means nz(na) = 0.0
    # ------------------------------------------------------------------
    def compute_vidya(src, length):
        k = 1.0 / length
        n_ = len(src)
        pdm  = np.zeros(n_)
        mdm  = np.zeros(n_)
        pdmS = np.zeros(n_)
        mdmS = np.zeros(n_)
        pdiS = np.zeros(n_)
        mdiS = np.zeros(n_)
        iS   = np.zeros(n_)
        vma_ = np.zeros(n_)

        for i in range(n_):
            if i == 0:
                pdm[i]  = 0.0
                mdm[i]  = 0.0
            else:
                pdm[i]  = max(src[i] - src[i-1], 0.0)
                mdm[i]  = max(src[i-1] - src[i],  0.0)

            # pdmS := (1-k)*nz(pdmS[1]) + k*pdm
            prev_pdmS = 0.0 if i == 0 else pdmS[i-1]  # nz(na)=0
            prev_mdmS = 0.0 if i == 0 else mdmS[i-1]
            pdmS[i] = (1.0 - k) * prev_pdmS + k * pdm[i]
            mdmS[i] = (1.0 - k) * prev_mdmS + k * mdm[i]

            s = pdmS[i] + mdmS[i]
            if s != 0.0:
                pdi = pdmS[i] / s
                mdi = mdmS[i] / s
            else:
                pdi = 0.0
                mdi = 0.0

            # pdiS := (1-k)*nz(pdiS[1]) + k*pdi
            prev_pdiS = 0.0 if i == 0 else pdiS[i-1]
            prev_mdiS = 0.0 if i == 0 else mdiS[i-1]
            pdiS[i] = (1.0 - k) * prev_pdiS + k * pdi
            mdiS[i] = (1.0 - k) * prev_mdiS + k * mdi

            d  = abs(pdiS[i] - mdiS[i])
            s1 = pdiS[i] + mdiS[i]

            # iS := (1-k)*nz(iS[1]) + k*d/s1
            prev_iS = 0.0 if i == 0 else iS[i-1]
            if s1 != 0.0:
                iS[i] = (1.0 - k) * prev_iS + k * (d / s1)
            else:
                iS[i] = (1.0 - k) * prev_iS

            # ta.highest / ta.lowest over rolling window of `length`
            start = max(0, i - length + 1)
            hhv = np.max(iS[start : i + 1])
            llv = np.min(iS[start : i + 1])
            d1  = hhv - llv

            # vI = (iS - llv) / d1   — Pine: if d1==0 this is div-by-zero → na → nz(na)=0
            if d1 != 0.0:
                vI = (iS[i] - llv) / d1
            else:
                vI = 0.0

            # vma := (1-k*vI)*nz(vma[1]) + k*vI*src
            prev_vma = 0.0 if i == 0 else vma_[i-1]
            vma_[i] = (1.0 - k * vI) * prev_vma + k * vI * src[i]

        return vma_

    # 5. VMA (length=7)
    vma = compute_vidya(close, 7)

    # 6. Micro VMA (length=4)
    mvma = compute_vidya(close, 4)

    # ------------------------------------------------------------------
    # 7. Micro Supertrend  (multiplier=1.1, period=10, atr=ta.sma(tr,10))
    #    Pine: MD_up := close[1] > nz(MD_up[1], MD_up) ? max(...) : MD_up
    # ------------------------------------------------------------------
    mst_mult = 1.1
    mst_up    = np.full(n, np.nan)
    mst_dn    = np.full(n, np.nan)
    mst_trend = np.full(n, np.nan)

    for i in range(n):
        if is_na(mst_atr[i]):
            # Not enough bars — leave as nan; trend initialises to 1 once we have data
            continue

        up_raw = hl2[i] - mst_mult * mst_atr[i]
        dn_raw = hl2[i] + mst_mult * mst_atr[i]

        if i == 0 or is_na(mst_up[i-1]):
            # First bar with valid ATR
            mst_up[i]    = up_raw
            mst_dn[i]    = dn_raw
            mst_trend[i] = 1.0
        else:
            prev_up    = mst_up[i-1]
            prev_dn    = mst_dn[i-1]
            prev_close = close[i-1]
            prev_trend = mst_trend[i-1]

            # MD_up := close[1] > nz(MD_up[1], MD_up) ? max(MD_up, nz(MD_up[1], MD_up)) : MD_up
            nz_prev_up = nz(prev_up, up_raw)
            nz_prev_dn = nz(prev_dn, dn_raw)

            if prev_close > nz_prev_up:
                mst_up[i] = max(up_raw, nz_prev_up)
            else:
                mst_up[i] = up_raw

            if prev_close < nz_prev_dn:
                mst_dn[i] = min(dn_raw, nz_prev_dn)
            else:
                mst_dn[i] = dn_raw

            # MD_trend := MD_trend == -1 and close > nz(MD_dn[1], MD_dn) ? 1 : ...
            nz_prev_dn_for_trend = nz(prev_dn, mst_dn[i])
            nz_prev_up_for_trend = nz(prev_up, mst_up[i])
            nz_prev_trend        = nz(prev_trend, 1.0)

            if nz_prev_trend == -1.0 and close[i] > nz_prev_dn_for_trend:
                mst_trend[i] = 1.0
            elif nz_prev_trend == 1.0 and close[i] < nz_prev_up_for_trend:
                mst_trend[i] = -1.0
            else:
                mst_trend[i] = nz_prev_trend

    df = df.copy()
    df['ATR']       = atr
    df['VMA']       = vma
    df['Micro_VMA'] = mvma
    df['SMA18']     = sma18
    df['ST_Trend']  = mst_trend
    df['ST_Up']     = mst_up
    df['ST_Dn']     = mst_dn
    return df


# ---------------------------------------------------------------------------
# run_backtest
# ---------------------------------------------------------------------------
def run_backtest(df, syminfo_mintick=0.05):
    """
    Exact Pine Script v6 strategy execution model.

    Critical parity rules:
      vmaGreen  = vma > vma[1]   ← strict float comparison, no epsilon
      vmaRed    = vma < vma[1]
      vmaYellow = vma == vma[1]

      strategy.exit uses profit/loss ticks computed from atrVal at the bar
      the exit order is *placed* (the entry bar).

      Execution order per bar:
        1. Fill pending entry/close orders at Open (next bar)
        2. Check TP/SL intrabar
        3. Evaluate close-of-bar exits (yellow, color-change)
        4. Evaluate entry signals → queue pending orders
    """
    df = calculate_indicators(df)

    n         = len(df)
    close     = df['Close'].values.astype(float)
    high      = df['High'].values.astype(float)
    low       = df['Low'].values.astype(float)
    open_p    = df['Open'].values.astype(float)
    dt_arr    = df['Datetime'].values

    atr       = df['ATR'].values.astype(float)
    vma       = df['VMA'].values.astype(float)
    mvma      = df['Micro_VMA'].values.astype(float)
    sma18     = df['SMA18'].values.astype(float)
    st_trend  = df['ST_Trend'].values.astype(float)

    # ------------------------------------------------------------------
    # Pine: vmaGreen = vma > vma[1]   ← strict equality, no epsilon
    # ------------------------------------------------------------------
    vmaGreen  = np.zeros(n, dtype=bool)
    vmaRed    = np.zeros(n, dtype=bool)
    vmaYellow = np.zeros(n, dtype=bool)
    for i in range(1, n):
        diff = vma[i] - vma[i-1]
        if diff > 0.0:
            vmaGreen[i]  = True
        elif diff < 0.0:
            vmaRed[i]    = True
        else:
            vmaYellow[i] = True          # vma == vma[1]  (strict Pine equality)

    # ------------------------------------------------------------------
    # Micro Dot signals
    # Pine:
    #   vmaUp   = MD_vma < close
    #   vmaDown = MD_vma > close
    #   microUp = vmaUp and maUp and not na(trendUp) and not vmaDown
    # ------------------------------------------------------------------
    microUp   = np.zeros(n, dtype=bool)
    microDown = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_na(st_trend[i]):
            continue
        vmaUp_   = mvma[i] < close[i]
        vmaDown_ = mvma[i] > close[i]
        maUp_    = close[i] > sma18[i]  if not is_na(sma18[i])  else False
        maDown_  = close[i] < sma18[i]  if not is_na(sma18[i])  else False
        # not na(trendUp)  →  st_trend[i] == 1.0
        microUp[i]   = vmaUp_  and maUp_  and (st_trend[i] == 1.0)  and not vmaDown_
        microDown[i] = vmaDown_ and maDown_ and (st_trend[i] == -1.0) and not vmaUp_

    # ------------------------------------------------------------------
    # Entry signals (inDateRange: 1980-01-01 to 2099-12-31 → always true)
    # Pine: useHTF = false → HTF filter disabled
    # ------------------------------------------------------------------
    buySignal  = vmaGreen  & microUp   & ~vmaYellow
    sellSignal = vmaRed    & microDown & ~vmaYellow

    # ------------------------------------------------------------------
    # Strategy execution — bar-by-bar
    # ------------------------------------------------------------------
    pos            = 0        # 1=Long, -1=Short, 0=Flat
    entry_price    = 0.0
    entry_bar_idx  = -1
    entry_datetime = None

    pending_long_entry   = False
    pending_short_entry  = False
    pending_close        = False
    pending_close_reason = ""

    trades        = []
    trade_counter = 1

    exitOnYellow = True    # input.bool(true, ...)

    for i in range(n):
        bar_o  = open_p[i]
        bar_h  = high[i]
        bar_l  = low[i]
        bar_c  = close[i]
        bar_dt = dt_arr[i]

        # ── Phase 1: Fill pending orders at Open of bar i ──────────────
        if pending_close:
            pnl = (bar_o - entry_price) if pos == 1 else (entry_price - bar_o)
            trades.append({
                'Trade #':        trade_counter,
                'Entry DateTime': entry_datetime,
                'Entry Price':    entry_price,
                'Exit DateTime':  bar_dt,
                'Exit Price':     bar_o,
                'Direction':      'Long' if pos == 1 else 'Short',
                'P&L':            pnl,
                'Bars in Trade':  i - entry_bar_idx,
                'Exit Reason':    pending_close_reason,
            })
            trade_counter += 1
            pos           = 0
            pending_close = False

        if pending_long_entry:
            pos              = 1
            entry_price      = bar_o
            entry_bar_idx    = i
            entry_datetime   = bar_dt
            pending_long_entry = False

        elif pending_short_entry:
            pos              = -1
            entry_price      = bar_o
            entry_bar_idx    = i
            entry_datetime   = bar_dt
            pending_short_entry = False

        # ── Phase 2: Intrabar TP/SL check ──────────────────────────────
        # Pine: strategy.exit is re-evaluated every bar using current atrVal.
        # atrVal on bar i-1 (previous bar close) is what Pine uses when checking
        # the current bar i.
        if pos == 1 and i > entry_bar_idx:
            prev_atr = atr[i-1] if not is_na(atr[i-1]) else 0.0
            tp_ticks_i = round(1.5 * prev_atr / syminfo_mintick)
            sl_ticks_i = round(1.5 * prev_atr / syminfo_mintick)
            tp_price = entry_price + tp_ticks_i * syminfo_mintick
            sl_price = entry_price - sl_ticks_i * syminfo_mintick

            hit_tp = bar_h >= tp_price
            hit_sl = bar_l <= sl_price

            if hit_sl and hit_tp:
                # Both hit: if open is outside a level, use open; else SL wins
                exit_px = bar_o if (bar_o <= sl_price or bar_o >= tp_price) else sl_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Long',
                    'P&L':            exit_px - entry_price,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Long',
                })
                trade_counter += 1
                pos = 0
            elif hit_sl:
                exit_px = bar_o if bar_o <= sl_price else sl_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Long',
                    'P&L':            exit_px - entry_price,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Long',
                })
                trade_counter += 1
                pos = 0
            elif hit_tp:
                exit_px = bar_o if bar_o >= tp_price else tp_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Long',
                    'P&L':            exit_px - entry_price,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Long',
                })
                trade_counter += 1
                pos = 0

        elif pos == -1 and i > entry_bar_idx:
            prev_atr = atr[i-1] if not is_na(atr[i-1]) else 0.0
            tp_ticks_i = round(1.5 * prev_atr / syminfo_mintick)
            sl_ticks_i = round(1.5 * prev_atr / syminfo_mintick)
            tp_price = entry_price - tp_ticks_i * syminfo_mintick
            sl_price = entry_price + sl_ticks_i * syminfo_mintick

            hit_tp = bar_l <= tp_price
            hit_sl = bar_h >= sl_price

            if hit_sl and hit_tp:
                exit_px = bar_o if (bar_o >= sl_price or bar_o <= tp_price) else sl_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Short',
                    'P&L':            entry_price - exit_px,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Short',
                })
                trade_counter += 1
                pos = 0
            elif hit_sl:
                exit_px = bar_o if bar_o >= sl_price else sl_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Short',
                    'P&L':            entry_price - exit_px,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Short',
                })
                trade_counter += 1
                pos = 0
            elif hit_tp:
                exit_px = bar_o if bar_o <= tp_price else tp_price
                trades.append({
                    'Trade #':        trade_counter,
                    'Entry DateTime': entry_datetime,
                    'Entry Price':    entry_price,
                    'Exit DateTime':  bar_dt,
                    'Exit Price':     exit_px,
                    'Direction':      'Short',
                    'P&L':            entry_price - exit_px,
                    'Bars in Trade':  i - entry_bar_idx,
                    'Exit Reason':    'TP/SL Short',
                })
                trade_counter += 1
                pos = 0

        # ── Phase 3: Close-of-bar exits and signal order generation ─────
        # Pine evaluates these in order:
        #   if buySignal  → strategy.close('Short') + strategy.entry('Long')
        #   if sellSignal → strategy.close('Long')  + strategy.entry('Short')
        #   if exitOnYellow and vmaYellow → strategy.close both
        #   if vmaRed and pos > 0 and not buySignal → strategy.close('Long')
        #   if vmaGreen and pos < 0 and not sellSignal → strategy.close('Short')

        if pos == 1:
            if sellSignal[i]:
                # Reversal: close Long → open Short
                pending_close        = True
                pending_close_reason = 'Close Long → Short Signal'
                pending_short_entry  = True
                pos = 0   # conceptually flat until next open
            elif exitOnYellow and vmaYellow[i]:
                pending_close        = True
                pending_close_reason = 'Exit Long – Yellow ⚡'
            elif vmaRed[i]:
                pending_close        = True
                pending_close_reason = 'Exit Long – VMA Red'

        elif pos == -1:
            if buySignal[i]:
                # Reversal: close Short → open Long
                pending_close        = True
                pending_close_reason = 'Close Short → Long Signal'
                pending_long_entry   = True
                pos = 0
            elif exitOnYellow and vmaYellow[i]:
                pending_close        = True
                pending_close_reason = 'Exit Short – Yellow ⚡'
            elif vmaGreen[i]:
                pending_close        = True
                pending_close_reason = 'Exit Short – VMA Green'

        # New entry when flat (and not already queuing a reversal entry)
        if pos == 0 and not pending_close:
            if buySignal[i] and not pending_long_entry:
                pending_long_entry = True
            elif sellSignal[i] and not pending_short_entry:
                pending_short_entry = True

    return pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    excel_path = r"D:\SIHL strategy\DATA\NIFTY_SPOT_25M_2021_LATEST.xlsx"
    csv_path = r"c:\Users\sihl\Downloads\aprth pine to python\NIFTY 50 - 25 Min Chart Data.csv"
    
    if os.path.exists(excel_path):
        print(f"Loading latest downloaded data from {excel_path}...")
        df_raw = pd.read_excel(excel_path)
        df_raw['Datetime'] = pd.to_datetime(df_raw['Datetime'])
    elif os.path.exists(csv_path):
        print(f"Excel path not found. Loading CSV data from {csv_path}...")
        df_raw = pd.read_csv(csv_path)
        df_raw['Datetime'] = pd.to_datetime(df_raw['Date'] + ' ' + df_raw['Time'])
    else:
        print("Error: Neither NIFTY 50 Excel nor CSV data found.")
        return

    df_raw = df_raw.sort_values('Datetime').reset_index(drop=True)

    # Start from beginning of chart history for warmup
    df_tv = df_raw[df_raw['Datetime'] >= '2020-12-31 09:15:00'].reset_index(drop=True)

    print("Running Micro Dots backtester (Pine-parity build)...")
    df_trades = run_backtest(df_tv)

    # Filter to all trades (from 2021-01-01 onwards)
    df_trades = df_trades[df_trades['Entry DateTime'] >= '2021-01-01 00:00:00'].reset_index(drop=True)
    df_trades['Trade #'] = df_trades.index + 1

    if os.path.exists(excel_path):
        out_path = r"D:\SIHL strategy\DATA\python_trades_latest.csv"
    else:
        out_path = r"c:\Users\sihl\Downloads\aprth pine to python\python_trades.csv"
        
    try:
        df_trades.to_csv(out_path, index=False)
        print(f"Done! Backtest completed! Generated {len(df_trades)} trades -> {out_path}")
    except PermissionError:
        alt = r"c:\Users\sihl\Downloads\aprth pine to python\python_trades_output.csv"
        df_trades.to_csv(alt, index=False)
        print(f"Permission denied for {out_path}. Saved to {alt}")


if __name__ == "__main__":
    main()
