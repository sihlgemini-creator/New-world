import pandas as pd
import numpy as np
import os
import time
import logging

# ==================================================================
# XAUUSD Hawkes Signal Optimization
# FIXED Hawkes model -> optimize SIGNAL RULES only (full dataset)
# Signal at candle T close; Entry at candle T+1 OPEN.
# No train/test split. No walk-forward. No order flow.
#
# Optimization dimensions (bands, incl. "any"):
#   normalized_intensity band, hawkes_intensity band, intensity_score band,
#   |intensity_change_1| threshold, |price_momentum| threshold, structure.
# Dollar P&L per trade with configurable position size.
# ==================================================================

OUTPUT_DIR = r'E:\strategy testing\XAUUSD_Hawkes_Signal_Optimization'
INPUT_XLSX = r'E:\strategy testing\XAUUSD_Hawkes_Backtest\XAUUSD_Hawkes_Backtest.xlsx'
INPUT_SHEET = 'Hawkes_Intensity'

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, "signal_optimization.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("XAUUSDHawkesSignalOpt")

# ------------------------- CONFIG ---------------------------------
MIN_BUY_SIGNALS = 100        # minimum sample size (configurable)
MIN_SELL_SIGNALS = 100
EVAL_HORIZON = 8             # horizon used for rule ranking (candles)
HORIZONS = [1, 2, 4, 8, 12, 16]
MAX_HORIZON = max(HORIZONS)

# Normalized-intensity bands (None = any)
NI_BANDS = [None, (None, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, None)]
# Hawkes-intensity bands (raw intensity units; None = any)
HI_BANDS = [None, (None, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, None)]
# Intensity-score bands (score is discrete 0..7; None = any)
SC_BANDS = [None, (0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, None)]
# |intensity_change_1| and |price_momentum| thresholds (None = any)
IC_QUANTILES = [0.50, 0.70, 0.85, 0.95]
MOM_QUANTILES = [0.50, 0.70, 0.85, 0.95]

ATR_PERIOD = 14
EMA_PERIOD = 20
EMA_TREND_PERIOD = 100
FLAT_EPS = 1e-12

# Dollar P&L settings (XAUUSD standard lot = 100 oz)
LOT_SIZE_OZ = 100            # oz per lot
NUM_LOTS = 1                 # number of lots per trade
TRANSACTION_COST_USD = 0.0   # per-trade cost in USD (spread+commission)

# Composite score weights
W_BUY_WR, W_SELL_WR, W_RETURN, W_BALANCE = 0.40, 0.40, 0.10, 0.10
RET_REF = 0.0005             # 5 bps avg/trade -> full return score


# ==================================================================
# 1. DATA
# ==================================================================
def load_data():
    logger.info(f"Loading {INPUT_XLSX} (sheet: {INPUT_SHEET})...")
    df = pd.read_excel(INPUT_XLSX, sheet_name=INPUT_SHEET)
    df.columns = df.columns.str.strip().str.lower()

    if 'datetime' not in df.columns:
        raise ValueError("Input must contain a 'datetime' column.")
    df['datetime'] = pd.to_datetime(df['datetime'])
    dup = int(df['datetime'].duplicated().sum())
    df = df.sort_values('datetime').drop_duplicates(subset='datetime', keep='first')
    df = df.set_index('datetime')

    need = ['open', 'high', 'low', 'close', 'hawkes_intensity',
            'normalized_intensity', 'intensity_score']
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("\n----- INPUT DATA REPORT -----")
    print(f"Detected columns: {list(df.columns)}")
    print(f"Number of rows: {len(df):,}")
    print(f"First timestamp: {df.index.min()}")
    print(f"Last timestamp:  {df.index.max()}")
    print(f"Duplicate timestamps removed: {dup}")
    print(f"Timeframe: 15M (unchanged)")
    print("------------------------------\n")
    return df


# ==================================================================
# 3. CAUSAL FEATURES (current + previous candles only)
# ==================================================================
def compute_features(df):
    out = df.copy()
    c = out['close']

    # Hawkes-derived
    out['intensity_change_1'] = out['hawkes_intensity'] - out['hawkes_intensity'].shift(1)
    out['intensity_change_2'] = out['hawkes_intensity'] - out['hawkes_intensity'].shift(2)
    out['intensity_change_4'] = out['hawkes_intensity'] - out['hawkes_intensity'].shift(4)
    out['intensity_acceleration'] = out['intensity_change_1'] - out['intensity_change_1'].shift(1)
    prev_i = out['hawkes_intensity'].shift(1).replace(0, np.nan)
    out['intensity_percent_change'] = (out['intensity_change_1'] / prev_i) * 100

    # Price-derived
    out['return_1'] = c.pct_change(1)
    out['return_2'] = c.pct_change(2)
    out['return_4'] = c.pct_change(4)
    out['return_8'] = c.pct_change(8)
    out['price_momentum'] = c.pct_change(4)

    tr = pd.concat([
        out['high'] - out['low'],
        (out['high'] - c.shift(1)).abs(),
        (out['low'] - c.shift(1)).abs()
    ], axis=1).max(axis=1)
    out['atr'] = tr.rolling(ATR_PERIOD).mean()
    out['atr_percentage'] = out['atr'] / c * 100
    out['ema'] = c.ewm(span=EMA_PERIOD, adjust=False).mean()
    out['ema_distance'] = (c - out['ema']) / c * 100
    out['ema_trend'] = c.ewm(span=EMA_TREND_PERIOD, adjust=False).mean()
    return out


# ==================================================================
# 8. FORWARD OUTCOMES + DOLLAR P&L (evaluation ONLY)
# ==================================================================
def compute_outcomes(df):
    """Direction-adjusted returns and dollar P&L from ENTRY = next candle OPEN."""
    close = df['close'].to_numpy(dtype=float)
    open_ = df['open'].to_numpy(dtype=float)
    high = df['high'].to_numpy(dtype=float)
    low = df['low'].to_numpy(dtype=float)
    n = len(df)
    oz = LOT_SIZE_OZ * NUM_LOTS

    entry = np.full(n, np.nan)
    entry[:-1] = open_[1:]                     # entry = open of candle T+1

    buy_rets, buy_pnls = {}, {}
    for h in HORIZONS:
        r = np.full(n, np.nan)
        r[:n - h] = close[h:] / entry[:n - h] - 1.0   # BUY: (Close[T+h]-Entry)/Entry
        buy_rets[h] = r
        buy_pnls[h] = r * entry * oz - TRANSACTION_COST_USD   # dollars

    # Max favorable / adverse movement over MAX_HORIZON candles (from entry)
    hmax = np.full(n, np.nan)
    lmin = np.full(n, np.nan)
    for i in range(n - 1):
        end = min(i + 1 + MAX_HORIZON, n)
        hmax[i] = high[i + 1:end].max()
        lmin[i] = low[i + 1:end].min()
    mfm_buy = hmax / entry - 1.0               # best up-move for BUY
    mam_buy = 1.0 - lmin / entry               # worst down-move for BUY

    return entry, buy_rets, buy_pnls, mfm_buy, mam_buy


def classify(r):
    if np.isnan(r):
        return 'NOT_AVAILABLE'
    if r > FLAT_EPS:
        return 'WIN'
    if r < -FLAT_EPS:
        return 'LOSS'
    return 'FLAT'


# ==================================================================
# 11-12. RULE GRID (band-based, all Hawkes features)
# ==================================================================
def band_text(band, name):
    if band is None:
        return f"{name}: any"
    lo, hi = band
    if lo is None:
        return f"{name} < {hi:g}"
    if hi is None:
        return f"{name} >= {lo:g}"
    if lo == hi:
        return f"{name} = {lo:g}"
    return f"{name} {lo:g}-{hi:g}"


def band_mask(x, band):
    if band is None:
        return np.ones(len(x), dtype=bool)
    lo, hi = band
    m = np.ones(len(x), dtype=bool)
    if lo is not None:
        m &= x >= lo
    if hi is not None:
        m &= x <= hi
    return m


STRUCTURES = ['A', 'B', 'D', 'F', 'H']
STRUCTURE_DESC = {
    'A': 'Filter only (no directional condition)',
    'B': 'Intensity increasing vs decreasing',
    'D': 'Positive vs negative momentum',
    'F': 'Increasing + up-momentum vs decreasing + down-momentum',
    'H': 'Decreasing + down-momentum vs increasing + up-momentum (contrarian)',
}


def build_rules(ic_thresholds, mom_thresholds):
    rules = []
    rid = 0
    for ni_band in NI_BANDS:
        for hi_band in HI_BANDS:
            for sc_band in SC_BANDS:
                for th_ic in [None] + ic_thresholds:
                    for th_mom in [None] + mom_thresholds:
                        for structure in STRUCTURES:
                            uses_ic = structure in 'BFH'
                            uses_mom = structure in 'DFH'
                            if not uses_ic and th_ic is not None:
                                continue
                            if not uses_mom and th_mom is not None:
                                continue
                            rules.append(dict(rule_id=rid, structure=structure,
                                              ni_band=ni_band, hi_band=hi_band,
                                              sc_band=sc_band,
                                              th_ic=th_ic if uses_ic else None,
                                              th_mom=th_mom if uses_mom else None))
                            rid += 1
    return rules


def rule_masks(rule, ni, hi, sc, d1, mom):
    """Return (buy_mask, sell_mask). Both directions always tested."""
    base = (band_mask(ni, rule['ni_band']) &
            band_mask(hi, rule['hi_band']) &
            band_mask(sc, rule['sc_band']))
    th_ic = rule['th_ic'] if rule['th_ic'] is not None else 0.0
    th_mom = rule['th_mom'] if rule['th_mom'] is not None else 0.0
    up_chg, dn_chg = d1 > th_ic, d1 < -th_ic
    up_mom, dn_mom = mom > th_mom, mom < -th_mom

    s = rule['structure']
    if s == 'A':
        return base, base
    if s == 'B':
        return base & up_chg, base & dn_chg
    if s == 'D':
        return base & up_mom, base & dn_mom
    if s == 'F':
        return base & up_chg & up_mom, base & dn_chg & dn_mom
    if s == 'H':
        return base & dn_chg & dn_mom, base & up_chg & up_mom
    raise ValueError(s)


def rule_logic_text(rule):
    parts = [band_text(rule['ni_band'], 'normalized_intensity'),
             band_text(rule['hi_band'], 'hawkes_intensity'),
             band_text(rule['sc_band'], 'intensity_score')]
    if rule['th_ic'] is not None:
        parts.append(f"|intensity_change_1| > {rule['th_ic']:.6g}")
    if rule['th_mom'] is not None:
        parts.append(f"|price_momentum| > {rule['th_mom']:.6g}")
    return f"[{STRUCTURE_DESC[rule['structure']]}] " + " AND ".join(parts)


# ==================================================================
# 13-14. RULE EVALUATION + COMPOSITE SCORE
# ==================================================================
def side_stats(mask, ret_dir, pnl_dir, mfm_dir, mam_dir, valid_entry):
    m = mask & valid_entry & ~np.isnan(ret_dir)
    n = int(m.sum())
    if n == 0:
        return dict(n=0, win_rate=np.nan, avg=np.nan, med=np.nan,
                    mfm=np.nan, mam=np.nan, flat=0, pnl_total=0.0, pnl_avg=np.nan)
    r = ret_dir[m]
    wins = int((r > FLAT_EPS).sum())
    losses = int((r < -FLAT_EPS).sum())
    flat = int((np.abs(r) <= FLAT_EPS).sum())
    denom = wins + losses
    return dict(
        n=n,
        win_rate=wins / denom if denom else np.nan,
        avg=float(np.mean(r)),
        med=float(np.median(r)),
        mfm=float(np.nanmean(mfm_dir[m])),
        mam=float(np.nanmean(mam_dir[m])),
        flat=flat,
        pnl_total=float(np.nansum(pnl_dir[m])),
        pnl_avg=float(np.nanmean(pnl_dir[m])),
    )


def evaluate_rules(rules, feat, entry, buy_rets, buy_pnls, mfm_buy, mam_buy):
    ni = feat['normalized_intensity'].to_numpy(dtype=float)
    hi = feat['hawkes_intensity'].to_numpy(dtype=float)
    sc = feat['intensity_score'].to_numpy(dtype=float)
    d1 = feat['intensity_change_1'].to_numpy(dtype=float)
    mom = feat['price_momentum'].to_numpy(dtype=float)
    valid_entry = ~np.isnan(entry)

    rb = buy_rets[EVAL_HORIZON]
    rs = -rb
    pb = buy_pnls[EVAL_HORIZON]
    ps = -pb
    mfm_s, mam_s = mam_buy, mfm_buy

    rows = []
    for rule in rules:
        bm, sm = rule_masks(rule, ni, hi, sc, d1, mom)
        b = side_stats(bm, rb, pb, mfm_buy, mam_buy, valid_entry)
        s = side_stats(sm, rs, ps, mfm_s, mam_s, valid_entry)

        rejected = (b['n'] < MIN_BUY_SIGNALS) or (s['n'] < MIN_SELL_SIGNALS)
        n_adequacy = min(1.0, min(b['n'], s['n']) / max(MIN_BUY_SIGNALS, MIN_SELL_SIGNALS))
        mx = max(b['n'], s['n'])
        balance = min(b['n'], s['n']) / mx if mx else 0.0
        if np.isnan(b['win_rate']) or np.isnan(s['win_rate']):
            composite = 0.0
        else:
            ret_score = np.clip(((b['avg'] + s['avg']) / 2) / RET_REF, 0, 1)
            composite = 100 * n_adequacy * (
                W_BUY_WR * b['win_rate'] + W_SELL_WR * s['win_rate']
                + W_RETURN * ret_score + W_BALANCE * balance
            )

        rows.append({
            'Rule ID': rule['rule_id'],
            'Structure': rule['structure'],
            'NI Band': band_text(rule['ni_band'], 'NI'),
            'HI Band': band_text(rule['hi_band'], 'HI'),
            'SC Band': band_text(rule['sc_band'], 'SC'),
            'Intensity Change Threshold': round(rule['th_ic'], 8) if rule['th_ic'] is not None else 'any',
            'Momentum Threshold': round(rule['th_mom'], 8) if rule['th_mom'] is not None else 'any',
            'Signal Logic': rule_logic_text(rule),
            'Eval Horizon': EVAL_HORIZON,
            'BUY Signals': b['n'],
            'SELL Signals': s['n'],
            'BUY Win Rate': b['win_rate'],
            'SELL Win Rate': s['win_rate'],
            'BUY Average Return': b['avg'],
            'SELL Average Return': s['avg'],
            'BUY Median Return': b['med'],
            'SELL Median Return': s['med'],
            'BUY Max Favorable': b['mfm'],
            'BUY Max Adverse': b['mam'],
            'SELL Max Favorable': s['mfm'],
            'SELL Max Adverse': s['mam'],
            'BUY Flat': b['flat'],
            'SELL Flat': s['flat'],
            'BUY Total P&L ($)': round(b['pnl_total'], 2),
            'SELL Total P&L ($)': round(s['pnl_total'], 2),
            'Total P&L ($)': round(b['pnl_total'] + s['pnl_total'], 2),
            'BUY Avg P&L/Trade ($)': round(b['pnl_avg'], 2) if not np.isnan(b['pnl_avg']) else np.nan,
            'SELL Avg P&L/Trade ($)': round(s['pnl_avg'], 2) if not np.isnan(s['pnl_avg']) else np.nan,
            'Signal Frequency (per 1000 candles)': (b['n'] + s['n']) / len(feat) * 1000,
            'Meets Min Sample': not rejected,
            'Composite Score': composite,
        })
    res = pd.DataFrame(rows)
    res = res.sort_values('Composite Score', ascending=False).reset_index(drop=True)
    return res


# ==================================================================
# 15. SIGNAL STRENGTH (0-100, NOT a probability)
# ==================================================================
def signal_strength(rule, ni, hi, sc, d1, mom, accel, is_buy):
    w_sum, s_sum = 0.0, 0.0

    def add(weight, value):
        nonlocal w_sum, s_sum
        w_sum += weight
        s_sum = s_sum + weight * np.clip(np.asarray(value, dtype=float), 0, 1)

    if rule['ni_band'] is not None:
        lo, hi_b = rule['ni_band']
        span = (hi_b if hi_b is not None else 1.0) - (lo if lo is not None else 0.0)
        pos = (ni - (lo if lo is not None else 0.0)) / max(span, 1e-9)
        add(30, pos)
    else:
        add(30, ni)
    if rule['hi_band'] is not None:
        lo, hi_b = rule['hi_band']
        span = (hi_b if hi_b is not None else 20.0) - (lo if lo is not None else 0.0)
        pos = (hi - (lo if lo is not None else 0.0)) / max(span, 1e-9)
        add(20, pos)
    else:
        add(20, hi / 20.0)
    add(20, sc / 7.0)
    if rule['th_ic'] is not None:
        add(15, (np.abs(d1) - rule['th_ic']) / max(2 * rule['th_ic'], 1e-9))
    if rule['th_mom'] is not None:
        add(15, (np.abs(mom) - rule['th_mom']) / max(2 * rule['th_mom'], 1e-9))
    agree = (accel > 0) if is_buy else (accel < 0)
    add(10, np.asarray(agree, dtype=float))
    return 100.0 * s_sum / w_sum


# ==================================================================
# 20. STATISTICS
# ==================================================================
def horizon_stats(mask, buy_rets, buy_pnls, label_prefix):
    rows = {}
    for h in HORIZONS:
        r_dir = buy_rets[h] if label_prefix == 'BUY' else -buy_rets[h]
        p_dir = buy_pnls[h] if label_prefix == 'BUY' else -buy_pnls[h]
        m = mask & ~np.isnan(r_dir)
        r, p = r_dir[m], p_dir[m]
        n = len(r)
        if n == 0:
            continue
        wins = int((r > FLAT_EPS).sum())
        losses = int((r < -FLAT_EPS).sum())
        flat = n - wins - losses
        rows[h] = dict(
            n=n, wins=wins, losses=losses, flat=flat,
            win_rate=wins / (wins + losses) if (wins + losses) else np.nan,
            avg=float(np.mean(r)), med=float(np.median(r)),
            pos_pct=wins / n, neg_pct=losses / n, flat_pct=flat / n,
            pnl_total=float(np.sum(p)), pnl_avg=float(np.mean(p)),
            pnl_best=float(np.max(p)), pnl_worst=float(np.min(p)),
        )
    return rows


# ==================================================================
# 22. LOOK-AHEAD AUDIT
# ==================================================================
def audit(feat_full, best_rule, buy_rets, entry):
    # (a) Truncation test: features/signals recomputed on truncated data must
    #     match the full run exactly at the same rows.
    feat_cols = ['intensity_change_1', 'intensity_change_2', 'intensity_change_4',
                 'intensity_acceleration', 'intensity_percent_change',
                 'return_1', 'return_2', 'return_4', 'return_8', 'price_momentum',
                 'atr', 'atr_percentage', 'ema_distance']
    ni = feat_full['normalized_intensity'].to_numpy(dtype=float)
    hi = feat_full['hawkes_intensity'].to_numpy(dtype=float)
    sc = feat_full['intensity_score'].to_numpy(dtype=float)
    d1 = feat_full['intensity_change_1'].to_numpy(dtype=float)
    mom = feat_full['price_momentum'].to_numpy(dtype=float)
    bm_full, sm_full = rule_masks(best_rule, ni, hi, sc, d1, mom)

    raw_cols = ['open', 'high', 'low', 'close', 'volume',
                'hawkes_intensity', 'normalized_intensity', 'intensity_score']
    for cut in [20000, 50000, 80000, 110000]:
        sub = feat_full[raw_cols].iloc[:cut].copy()
        f_sub = compute_features(sub)
        bm_s, sm_s = rule_masks(
            best_rule,
            f_sub['normalized_intensity'].to_numpy(dtype=float),
            f_sub['hawkes_intensity'].to_numpy(dtype=float),
            f_sub['intensity_score'].to_numpy(dtype=float),
            f_sub['intensity_change_1'].to_numpy(dtype=float),
            f_sub['price_momentum'].to_numpy(dtype=float))
        last = cut - 1
        for ccol in feat_cols:
            a = f_sub[ccol].iloc[-1]
            b = feat_full[ccol].iloc[last]
            assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-12, \
                f"CAUSALITY VIOLATION in '{ccol}' at truncation {cut}"
        assert bool(bm_s[-1]) == bool(bm_full[last]), f"Signal mismatch (BUY) at cut {cut}"
        assert bool(sm_s[-1]) == bool(sm_full[last]), f"Signal mismatch (SELL) at cut {cut}"
    logger.info("Causality truncation test passed (4 cut points).")

    # (b) Entry indexing test: entry must be candle T+1 OPEN, returns from entry.
    close = feat_full['close'].to_numpy(dtype=float)
    open_ = feat_full['open'].to_numpy(dtype=float)
    rng = np.random.default_rng(7)
    n = len(feat_full)
    for i in rng.integers(0, n - MAX_HORIZON - 2, size=100):
        assert entry[i] == open_[i + 1], f"Entry is not T+1 open at row {i}"
        r1 = close[i + 1] / open_[i + 1] - 1.0
        assert abs(buy_rets[1][i] - r1) < 1e-15, f"Return_1 formula wrong at row {i}"
    logger.info("Entry indexing test passed (100 sampled rows).")

    # (c) Forward returns must be NaN at the tail (no fabricated returns).
    assert np.isnan(buy_rets[EVAL_HORIZON][-EVAL_HORIZON:]).all()
    print("LOOK-AHEAD BIAS CHECK: PASS")


# ==================================================================
# EXCEL HELPERS
# ==================================================================
def style_sheet(writer, sheet_name):
    from openpyxl.styles import Font, PatternFill, Alignment
    ws = writer.sheets[sheet_name]
    header_fill = PatternFill("solid", fgColor="1F3864")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
    for column_cells in ws.columns:
        max_length = 0
        letter = column_cells[0].column_letter
        for cell in list(column_cells)[:200]:
            try:
                max_length = max(max_length, len(str(cell.value)) if cell.value is not None else 0)
            except Exception:
                pass
        ws.column_dimensions[letter].width = min(max_length + 2, 40)
    ws.freeze_panes = "A2"


# ==================================================================
# MAIN
# ==================================================================
def main():
    t0 = time.time()
    df = load_data()
    feat = compute_features(df)
    entry, buy_rets, buy_pnls, mfm_buy, mam_buy = compute_outcomes(feat)

    # ---- adaptive threshold grids (full-dataset optimization) ----
    ic_vals = sorted(feat['intensity_change_1'].abs()
                     .quantile(IC_QUANTILES).tolist())
    mom_vals = sorted(feat['price_momentum'].abs()
                      .quantile(MOM_QUANTILES).tolist())
    logger.info(f"Intensity-change thresholds (|dI1| quantiles): "
                f"{[round(v, 4) for v in ic_vals]}")
    logger.info(f"Momentum thresholds (|ret_4| quantiles): "
                f"{[round(v, 6) for v in mom_vals]}")

    # ---- rule optimization (FULL DATASET) ----
    rules = build_rules(ic_vals, mom_vals)
    logger.info(f"Testing {len(rules)} signal rules at horizon {EVAL_HORIZON}...")
    res = evaluate_rules(rules, feat, entry, buy_rets, buy_pnls, mfm_buy, mam_buy)
    eligible = res[res['Meets Min Sample']]
    if eligible.empty:
        raise RuntimeError("No rule satisfies the minimum signal requirement.")
    best_row = eligible.iloc[0]
    best_rule = next(r for r in rules if r['rule_id'] == best_row['Rule ID'])
    logger.info(f"Best rule: ID {best_rule['rule_id']} "
                f"(structure {best_rule['structure']}), composite {best_row['Composite Score']:.2f}")

    # ---- audit before producing final output ----
    audit(feat, best_rule, buy_rets, entry)

    # ---- final signals on the complete dataset ----
    ni = feat['normalized_intensity'].to_numpy(dtype=float)
    hi = feat['hawkes_intensity'].to_numpy(dtype=float)
    sc = feat['intensity_score'].to_numpy(dtype=float)
    d1 = feat['intensity_change_1'].to_numpy(dtype=float)
    mom = feat['price_momentum'].to_numpy(dtype=float)
    accel = feat['intensity_acceleration'].to_numpy(dtype=float)
    bm, sm = rule_masks(best_rule, ni, hi, sc, d1, mom)

    sig = feat.reset_index().rename(columns={'datetime': 'Signal Time'})
    sig['Signal Candle'] = np.arange(len(sig))
    sig['Signal'] = np.where(bm, 'BUY', np.where(sm, 'SELL', 'NO_TRADE'))
    strength = np.zeros(len(sig))
    strength[bm] = signal_strength(best_rule, ni[bm], hi[bm], sc[bm], d1[bm], mom[bm], accel[bm], True)
    strength[sm] = signal_strength(best_rule, ni[sm], hi[sm], sc[sm], d1[sm], mom[sm], accel[sm], False)
    sig['Signal Strength'] = np.round(strength, 1)

    sig['Entry Time'] = sig['Signal Time'].shift(-1)
    sig['Entry Price'] = entry
    for h in HORIZONS:
        r = np.where(bm, buy_rets[h], np.where(sm, -buy_rets[h], np.nan))
        sig[f'Return_{h}'] = np.round(r * 100, 4)       # percent
        sig[f'Result_{h}'] = [classify(x / 100) for x in sig[f'Return_{h}']]
        p = np.where(bm, buy_pnls[h], np.where(sm, -buy_pnls[h], np.nan))
        sig[f'P&L_{h} ($)'] = np.round(p, 2)

    # cumulative P&L at the evaluation horizon (closed trades, chronological)
    pnl_eval = sig[f'P&L_{EVAL_HORIZON} ($)'].to_numpy(dtype=float)
    valid_pnl = ~np.isnan(pnl_eval)
    cum = np.full(len(sig), np.nan)
    cum[valid_pnl] = np.cumsum(pnl_eval[valid_pnl])
    sig['Cumulative P&L ($)'] = np.round(cum, 2)

    sig = sig.rename(columns={
        'open': 'Signal Open', 'high': 'Signal High', 'low': 'Signal Low',
        'close': 'Signal Close', 'hawkes_intensity': 'Hawkes Intensity',
        'normalized_intensity': 'Normalized Intensity',
        'intensity_change_1': 'Intensity Change',
        'intensity_change_2': 'Intensity Change 2',
        'intensity_change_4': 'Intensity Change 4',
        'intensity_acceleration': 'Intensity Acceleration',
        'intensity_percent_change': 'Intensity Percent Change',
        'price_momentum': 'Price Momentum', 'atr': 'ATR',
        'atr_percentage': 'ATR Percentage', 'ema_distance': 'EMA Distance',
    })

    signal_cols = ['Signal Time', 'Signal Candle', 'Signal Open', 'Signal High',
                   'Signal Low', 'Signal Close',
                   'Hawkes Intensity', 'Normalized Intensity', 'Intensity Score',
                   'Intensity Change', 'Intensity Change 2', 'Intensity Change 4',
                   'Intensity Acceleration', 'Intensity Percent Change',
                   'Price Momentum', 'return_1', 'return_2', 'return_4', 'return_8',
                   'ATR', 'ATR Percentage', 'EMA Distance',
                   'Signal', 'Signal Strength', 'Entry Time', 'Entry Price']
    signal_cols += [f'Return_{h}' for h in HORIZONS]
    signal_cols += [f'Result_{h}' for h in HORIZONS]
    signal_cols += [f'P&L_{h} ($)' for h in HORIZONS]
    signal_cols += ['Cumulative P&L ($)']
    sig_out = sig[[c for c in signal_cols if c in sig.columns]].copy()
    sig_out['Intensity Percent Change'] = sig_out['Intensity Percent Change'].round(4)

    # ---- statistics ----
    bmask = sig['Signal'].to_numpy() == 'BUY'
    smask = sig['Signal'].to_numpy() == 'SELL'
    bstats = horizon_stats(bmask, buy_rets, buy_pnls, 'BUY')
    sstats = horizon_stats(smask, buy_rets, buy_pnls, 'SELL')

    def side_overall(mask, prefix):
        mfm = mfm_buy if prefix == 'BUY' else mam_buy
        mam = mam_buy if prefix == 'BUY' else mfm_buy
        s = horizon_stats(mask, buy_rets, buy_pnls, prefix)
        agg = s.get(EVAL_HORIZON, {})
        return agg, float(np.nanmean(mfm[mask])), float(np.nanmean(mam[mask]))

    b_agg, b_mfm, b_mam = side_overall(bmask, 'BUY')
    s_agg, s_mfm, s_mam = side_overall(smask, 'SELL')

    stat_rows = []

    def add(section, metric, b, s_, comb=None):
        stat_rows.append({'Section': section, 'Metric': metric,
                          'BUY': b, 'SELL': s_, 'Combined': comb})

    add('Summary', 'Total signals', int(bmask.sum()), int(smask.sum()),
        int(bmask.sum() + smask.sum()))
    add('Summary', f'Total P&L @h{EVAL_HORIZON} ($)',
        round(b_agg.get('pnl_total', 0), 2), round(s_agg.get('pnl_total', 0), 2),
        round(b_agg.get('pnl_total', 0) + s_agg.get('pnl_total', 0), 2))
    add('Summary', 'Avg P&L per Trade ($)',
        round(b_agg.get('pnl_avg', np.nan), 2), round(s_agg.get('pnl_avg', np.nan), 2))
    add('Summary', 'Best Trade ($)',
        round(b_agg.get('pnl_best', np.nan), 2), round(s_agg.get('pnl_best', np.nan), 2))
    add('Summary', 'Worst Trade ($)',
        round(b_agg.get('pnl_worst', np.nan), 2), round(s_agg.get('pnl_worst', np.nan), 2))

    for h in HORIZONS:
        bb, ss = bstats.get(h, {}), sstats.get(h, {})
        add(f'Horizon {h}', 'Signals', bb.get('n', 0), ss.get('n', 0))
        add(f'Horizon {h}', 'Win Rate (excl. FLAT)',
            round(bb.get('win_rate', np.nan), 4) if bb else np.nan,
            round(ss.get('win_rate', np.nan), 4) if ss else np.nan)
        add(f'Horizon {h}', 'Average Return %',
            round(bb.get('avg', np.nan) * 100, 4) if bb else np.nan,
            round(ss.get('avg', np.nan) * 100, 4) if ss else np.nan)
        add(f'Horizon {h}', 'Median Return %',
            round(bb.get('med', np.nan) * 100, 4) if bb else np.nan,
            round(ss.get('med', np.nan) * 100, 4) if ss else np.nan)
        add(f'Horizon {h}', 'Positive %',
            round(bb.get('pos_pct', np.nan), 4) if bb else np.nan,
            round(ss.get('pos_pct', np.nan), 4) if ss else np.nan)
        add(f'Horizon {h}', 'Negative %',
            round(bb.get('neg_pct', np.nan), 4) if bb else np.nan,
            round(ss.get('neg_pct', np.nan), 4) if ss else np.nan)
        add(f'Horizon {h}', 'Flat %',
            round(bb.get('flat_pct', np.nan), 4) if bb else np.nan,
            round(ss.get('flat_pct', np.nan), 4) if ss else np.nan)
        add(f'Horizon {h}', 'Total P&L ($)',
            round(bb.get('pnl_total', np.nan), 2) if bb else np.nan,
            round(ss.get('pnl_total', np.nan), 2) if ss else np.nan,
            round((bb.get('pnl_total', 0) or 0) + (ss.get('pnl_total', 0) or 0), 2))
    add('Movement', 'Max Favorable Movement %', round(b_mfm * 100, 4), round(s_mfm * 100, 4))
    add('Movement', 'Max Adverse Movement %', round(b_mam * 100, 4), round(s_mam * 100, 4))

    # ATR-based success table (eval horizon)
    atr_frac = (feat['atr'].to_numpy(dtype=float) / entry)
    stat_rows.append({'Section': 'ATR Success', 'Metric': '', 'BUY': '', 'SELL': '', 'Combined': ''})
    for k in [0.25, 0.50, 0.75, 1.00]:
        rbh = buy_rets[EVAL_HORIZON]
        nb_mask = bmask & ~np.isnan(rbh)
        ns_mask = smask & ~np.isnan(rbh)
        ok_b = int((rbh[nb_mask] > k * atr_frac[nb_mask]).sum())
        ok_s = int(((-rbh)[ns_mask] > k * atr_frac[ns_mask]).sum())
        add('ATR Success', f'Success > {k} ATR (%)',
            round(ok_b / nb_mask.sum() * 100, 2) if nb_mask.sum() else np.nan,
            round(ok_s / ns_mask.sum() * 100, 2) if ns_mask.sum() else np.nan)

    stats_df = pd.DataFrame(stat_rows)

    # ---- final rule sheet ----
    fr = best_rule
    final_rule_rows = [
        {'Item': 'LABEL', 'Value': 'FULL DATASET OPTIMIZATION RESULT (NOT out-of-sample)'},
        {'Item': 'Rule ID', 'Value': fr['rule_id']},
        {'Item': 'Structure', 'Value': f"{fr['structure']} - {STRUCTURE_DESC[fr['structure']]}"},
        {'Item': 'Eval Horizon (candles)', 'Value': EVAL_HORIZON},
        {'Item': 'BUY RULE', 'Value': rule_logic_text(fr) + '  ->  BUY; entry = next candle OPEN'},
        {'Item': 'SELL RULE', 'Value': rule_logic_text(fr) + '  ->  SELL; entry = next candle OPEN'},
        {'Item': 'NI Band', 'Value': band_text(fr['ni_band'], 'normalized_intensity')},
        {'Item': 'HI Band', 'Value': band_text(fr['hi_band'], 'hawkes_intensity')},
        {'Item': 'SC Band', 'Value': band_text(fr['sc_band'], 'intensity_score')},
        {'Item': 'Intensity Change Threshold', 'Value': fr['th_ic']},
        {'Item': 'Momentum Threshold', 'Value': fr['th_mom']},
        {'Item': 'Composite Score', 'Value': round(best_row['Composite Score'], 3)},
        {'Item': 'BUY Signals', 'Value': int(best_row['BUY Signals'])},
        {'Item': 'SELL Signals', 'Value': int(best_row['SELL Signals'])},
        {'Item': 'BUY Win Rate', 'Value': round(best_row['BUY Win Rate'], 4)},
        {'Item': 'SELL Win Rate', 'Value': round(best_row['SELL Win Rate'], 4)},
        {'Item': 'Total P&L ($)', 'Value': best_row['Total P&L ($)']},
        {'Item': 'Position Size', 'Value': f'{NUM_LOTS} lot(s) x {LOT_SIZE_OZ} oz '
                                           f'({NUM_LOTS * LOT_SIZE_OZ} oz per trade)'},
        {'Item': 'Transaction Cost', 'Value': f'${TRANSACTION_COST_USD:.2f} per trade'},
        {'Item': 'Signal Timing', 'Value': 'Signal at candle T close; Entry at candle T+1 OPEN; '
                                           'returns and P&L measured from entry price.'},
        {'Item': 'NO_TRADE', 'Value': 'Candles not matching BUY/SELL conditions are NO_TRADE.'},
    ]
    final_rule_df = pd.DataFrame(final_rule_rows)

    # ---- signal analysis sheet ----
    ana_rows = []
    sig_mask = bmask | smask
    sig_dir_ret = np.where(bmask, buy_rets[EVAL_HORIZON], -buy_rets[EVAL_HORIZON])
    sig_dir_pnl = np.where(bmask, buy_pnls[EVAL_HORIZON], -buy_pnls[EVAL_HORIZON])

    def ana_block(dimension, bucket, m):
        n = int(m.sum())
        if n < 30:
            return
        r = sig_dir_ret[m.astype(bool)]
        p = sig_dir_pnl[m.astype(bool)]
        ok = ~np.isnan(r)
        r, p = r[ok], p[ok]
        if len(r) == 0:
            return
        ana_rows.append({'Dimension': dimension, 'Bucket': str(bucket),
                         'Signals': n, 'Win Rate': round(float((r > 0).mean()), 4),
                         'Avg Return %': round(float(np.mean(r)) * 100, 4),
                         'Total P&L ($)': round(float(np.sum(p)), 2)})

    # by signal strength bucket
    sb = pd.cut(sig['Signal Strength'], bins=[-1, 20, 40, 60, 80, 100],
                labels=['0-20', '20-40', '40-60', '60-80', '80-100'])
    for bucket in sb.cat.categories:
        ana_block('Signal Strength', bucket, (sig_mask & (sb == bucket).to_numpy()))

    # by intensity range
    ib = pd.cut(ni, bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 1.0],
                labels=['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0'])
    for bucket in ib.categories:
        ana_block('Intensity Range', bucket, (sig_mask & np.asarray(ib == bucket)))

    # by intensity score band
    sbb = pd.cut(sc, bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.5],
                 labels=['0', '1', '2', '3', '4', '5', '6+'])
    for bucket in sbb.categories:
        ana_block('Intensity Score', bucket, (sig_mask & np.asarray(sbb == bucket)))

    # by forward horizon (final rule)
    for h in HORIZONS:
        r = np.where(bmask, buy_rets[h], -buy_rets[h])
        m = sig_mask & ~np.isnan(r)
        rr = r[m]
        ana_rows.append({'Dimension': 'Forward Horizon', 'Bucket': f'{h} candles',
                         'Signals': int(m.sum()),
                         'Win Rate': round(float((rr > 0).mean()), 4),
                         'Avg Return %': round(float(np.mean(rr)) * 100, 4),
                         'Total P&L ($)': round(float(np.sum(
                             np.where(bmask, buy_pnls[h], -buy_pnls[h])[m])), 2)})

    # by market condition (trend x volatility regime)
    trend_up = (feat['close'] > feat['ema_trend']).to_numpy()
    high_vol = (feat['atr_percentage'] > feat['atr_percentage'].median()).to_numpy()
    for tname, tm in [('Uptrend', trend_up), ('Downtrend', ~trend_up)]:
        for vname, vm in [('HighVol', high_vol), ('LowVol', ~high_vol)]:
            ana_block('Market Condition', f'{tname}-{vname}', sig_mask & tm & vm)

    analysis_df = pd.DataFrame(ana_rows)

    # ---- console summary ----
    print("\n===== XAUUSD HAWKES SIGNAL OPTIMIZATION =====")
    print("LABEL: FULL DATASET OPTIMIZATION RESULT (not out-of-sample)\n")
    print(f"Rules tested: {len(res)} (eligible: {len(eligible)})")
    print(f"Best Rule ID: {fr['rule_id']} | Structure {fr['structure']} | "
          f"Composite: {best_row['Composite Score']:.2f}\n")
    print("BUY RULE :", rule_logic_text(fr))
    print("SELL RULE:", rule_logic_text(fr), "\n")
    print(f"Total signals : {int(bmask.sum() + smask.sum()):,} "
          f"(BUY {int(bmask.sum()):,} / SELL {int(smask.sum()):,})")
    print(f"BUY  win rate @{EVAL_HORIZON}: {b_agg.get('win_rate', np.nan):.4f} | "
          f"avg {b_agg.get('avg', np.nan) * 100:.4f}% | "
          f"P&L ${b_agg.get('pnl_total', 0):,.2f}")
    print(f"SELL win rate @{EVAL_HORIZON}: {s_agg.get('win_rate', np.nan):.4f} | "
          f"avg {s_agg.get('avg', np.nan) * 100:.4f}% | "
          f"P&L ${s_agg.get('pnl_total', 0):,.2f}")
    print(f"COMBINED P&L @h{EVAL_HORIZON}: "
          f"${b_agg.get('pnl_total', 0) + s_agg.get('pnl_total', 0):,.2f} "
          f"({NUM_LOTS} lot x {LOT_SIZE_OZ} oz, cost ${TRANSACTION_COST_USD}/trade)")
    print("Look-Ahead Bias: PASS")
    print("==============================================\n")

    # ---- excel output ----
    xlsx = os.path.join(OUTPUT_DIR, 'XAUUSD_Hawkes_Optimized_Signals.xlsx')
    tmp = xlsx + '.tmp.xlsx'
    logger.info("Writing Excel (5 sheets)...")
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        sig_out.to_excel(writer, sheet_name='Signals', index=False)
        style_sheet(writer, 'Signals')
        res.to_excel(writer, sheet_name='Rule_Optimization', index=False)
        style_sheet(writer, 'Rule_Optimization')
        final_rule_df.to_excel(writer, sheet_name='Final_Rule', index=False)
        style_sheet(writer, 'Final_Rule')
        stats_df.to_excel(writer, sheet_name='Statistics', index=False)
        style_sheet(writer, 'Statistics')
        analysis_df.to_excel(writer, sheet_name='Signal_Analysis', index=False)
        style_sheet(writer, 'Signal_Analysis')

    if os.path.exists(xlsx):
        done = False
        for attempt in range(5):
            try:
                os.remove(xlsx)
                done = True
                break
            except PermissionError:
                logger.warning(f"[LOCK] {xlsx} open (attempt {attempt + 1}/5)")
                time.sleep(2)
        if not done:
            raise PermissionError(f"Close {xlsx} and re-run.")
    os.rename(tmp, xlsx)
    logger.info(f"Excel saved: {xlsx}")
    logger.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
