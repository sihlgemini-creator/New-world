import pandas as pd
import numpy as np
import os
import time
import logging

# Configure Structured Logging
LOG_DIR = os.path.join(r'E:\strategy testing', 'XAUUSD_Hawkes_Backtest')
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "hawkes_backtest.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("XAUUSDHawkesBacktest")

# ------------------------------------------------------------------
# Model Parameters (identical to the original Hawkes model)
# ------------------------------------------------------------------
K = 1.5
VOL_MULTIPLIER = 1.5
ROLLING_WINDOW = 20
DECAY = 0.8
WARMUP_CANDLES = 1000
NORM_WINDOW = 200
VOL_MEAN_WINDOW = 300  # historical vol-mean horizon used by the original model

WEIGHTS = {
    "large_return": 1.0,
    "volatility_spike": 1.0,
    "breakout": 2.0,
    "breakdown": 2.0,
    "momentum_burst": 1.0
}

DATA_DIR = r'E:\strategy testing\XAU_Yearly_Data\XAUUSD_HISTDATA\15m'
EXPECTED_TIMEFRAME_MIN = 15


class XAUUSDHawkesBacktester:
    """
    Hawkes intensity model on XAUUSD 15-minute data.
    Produces Event Score -> Hawkes Intensity -> Normalized Hawkes Intensity.
    No trading logic, no forward returns, no look-ahead.
    """

    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. INPUT DATA
    # ------------------------------------------------------------------
    def load_data(self):
        csv_files = sorted(
            os.path.join(self.data_dir, f)
            for f in os.listdir(self.data_dir)
            if f.lower().endswith('.csv')
        )
        if not csv_files:
            raise ValueError(f"No CSV files found in {self.data_dir}")

        frames = []
        for f in csv_files:
            df = pd.read_csv(f)
            df.columns = df.columns.str.strip().str.lower()
            frames.append(df)
            logger.info(f"Loaded {len(df):>7,} rows from {os.path.basename(f)}")

        df = pd.concat(frames, ignore_index=True)

        # Detect timestamp column: 'datetime' or 'date' + 'time'
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True)
        elif 'date' in df.columns and 'time' in df.columns:
            df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str), dayfirst=True)
            df = df.drop(columns=['date', 'time'], errors='ignore')
        else:
            raise ValueError("Input must contain a 'datetime' column or both 'date' and 'time' columns.")

        # Normalize column names (lowercase, stripped) - already done above.
        # Report data quality
        missing_ohlc = int(df[['open', 'high', 'low', 'close']].isna().any(axis=1).sum())
        dup_ts = int(df['datetime'].duplicated().sum())

        print("\n----- INPUT DATA REPORT -----")
        print(f"Detected columns: {list(df.columns)}")
        print(f"Number of rows: {len(df):,}")
        print(f"First timestamp: {df['datetime'].min()}")
        print(f"Last timestamp:  {df['datetime'].max()}")
        print(f"Missing OHLC values: {missing_ohlc}")
        print(f"Duplicate timestamps: {dup_ts}")
        print("------------------------------\n")

        # Clean: sort chronologically, drop duplicates & rows with missing OHLC
        df = df.sort_values('datetime').drop_duplicates(subset='datetime', keep='first')
        df = df.dropna(subset=['open', 'high', 'low', 'close'])
        df = df.set_index('datetime')

        if 'volume' not in df.columns:
            df['volume'] = 0

        # Keep original timezone (none assumed); no IST conversion.
        return df[['open', 'high', 'low', 'close', 'volume']]

    # ------------------------------------------------------------------
    # 2. TIMEFRAME VERIFICATION
    # ------------------------------------------------------------------
    def verify_timeframe(self, df):
        diffs = df.index.to_series().diff().dropna().dt.total_seconds() / 60.0
        if diffs.empty:
            print("ERROR: Input data is not 15-minute XAUUSD data.")
            raise SystemExit(1)
        detected_min = diffs.mode().iloc[0]
        print(f"Detected timeframe: {detected_min:g} minute(s) (median gap: {diffs.median():g} min, max gap: {diffs.max():g} min)")
        if detected_min != EXPECTED_TIMEFRAME_MIN:
            print("ERROR: Input data is not 15-minute XAUUSD data.")
            print(f"       Expected {EXPECTED_TIMEFRAME_MIN}-minute candles, detected {detected_min:g}-minute candles.")
            print("       The model does NOT resample input data. Provide 15-minute data to proceed.")
            raise SystemExit(1)

    # ------------------------------------------------------------------
    # 3-7. HAWKES MODEL (vectorized but strictly causal)
    # ------------------------------------------------------------------
    def compute_hawkes(self, df):
        out = df.copy()

        out['log_return'] = np.log(out['close'] / out['close'].shift(1))
        out['rolling_vol'] = out['log_return'].rolling(window=ROLLING_WINDOW).std()
        out['vol_mean'] = out['rolling_vol'].rolling(window=VOL_MEAN_WINDOW).mean()

        # --- Event detection ---
        # Large return: |log_return| > K * rolling_volatility
        out['large_return'] = (out['log_return'].abs() > K * out['rolling_vol']).fillna(False).astype(int)

        # Volatility spike: rolling_vol > vol_mean * VOL_MULTIPLIER
        out['volatility_spike'] = (out['rolling_vol'] > out['vol_mean'] * VOL_MULTIPLIER).fillna(False).astype(int)

        # Breakout / Breakdown: current close vs PREVIOUS rolling max/min
        # (shift(1) excludes the current candle -> no look-ahead)
        previous_rolling_max = out['close'].rolling(window=ROLLING_WINDOW).max().shift(1)
        previous_rolling_min = out['close'].rolling(window=ROLLING_WINDOW).min().shift(1)
        out['breakout'] = (out['close'] > previous_rolling_max).fillna(False).astype(int)
        out['breakdown'] = (out['close'] < previous_rolling_min).fillna(False).astype(int)

        # Momentum burst: 3 consecutive positive or negative returns
        lr = out['log_return']
        pos_burst = (lr > 0) & (lr.shift(1) > 0) & (lr.shift(2) > 0)
        neg_burst = (lr < 0) & (lr.shift(1) < 0) & (lr.shift(2) < 0)
        out['momentum_burst'] = (pos_burst | neg_burst).fillna(False).astype(int)

        # --- Intensity score (weighted events) ---
        out['intensity_score'] = (
            WEIGHTS['large_return'] * out['large_return'] +
            WEIGHTS['volatility_spike'] * out['volatility_spike'] +
            WEIGHTS['breakout'] * out['breakout'] +
            WEIGHTS['breakdown'] * out['breakdown'] +
            WEIGHTS['momentum_burst'] * out['momentum_burst']
        )

        # --- Recursive Hawkes intensity: I_t = DECAY * I_{t-1} + score_t ---
        scores = out['intensity_score'].to_numpy(dtype=float)
        hawkes = np.zeros(len(out))
        for t in range(1, len(out)):
            hawkes[t] = DECAY * hawkes[t - 1] + scores[t]
        out['hawkes_intensity'] = hawkes

        # --- Normalized intensity (trailing window, current candle included;
        #     min/max come ONLY from data up to the current candle) ---
        roll_min = out['hawkes_intensity'].rolling(window=NORM_WINDOW, min_periods=1).min()
        roll_max = out['hawkes_intensity'].rolling(window=NORM_WINDOW, min_periods=1).max()
        denom = roll_max - roll_min
        norm = np.where(denom > 0, (out['hawkes_intensity'] - roll_min) / denom, 0.0)
        out['normalized_intensity'] = norm

        return out

    # ------------------------------------------------------------------
    # 10. LOOK-AHEAD BIAS AUDIT
    # ------------------------------------------------------------------
    def audit_look_ahead(self, df, result, n_samples=50):
        """Recompute model values at sampled candles using ONLY data up to
        that candle; must match the vectorized output exactly."""
        rng = np.random.default_rng(42)
        closes = df['close'].to_numpy(dtype=float)
        n = len(df)
        lo = WARMUP_CANDLES + max(ROLLING_WINDOW, VOL_MEAN_WINDOW, NORM_WINDOW) + 5
        sample_idx = rng.integers(lo, n, size=n_samples)

        cols = ['log_return', 'rolling_vol', 'vol_mean', 'large_return',
                'volatility_spike', 'breakout', 'breakdown', 'momentum_burst',
                'intensity_score', 'hawkes_intensity', 'normalized_intensity']

        for i in sample_idx:
            hist_close = closes[:i + 1]           # current + previous candles only
            log_ret = np.log(hist_close[1:] / hist_close[:-1])

            # rolling vol / vol mean (pandas default std, ddof=1)
            rv = pd.Series(log_ret).rolling(ROLLING_WINDOW).std()
            vm = rv.rolling(VOL_MEAN_WINDOW).mean()

            rolling_vol = rv.iloc[-1]
            vol_mean = vm.iloc[-1]

            events = {
                'large_return': int(abs(log_ret[-1]) > K * rolling_vol),
                'volatility_spike': int(rolling_vol > vol_mean * VOL_MULTIPLIER),
                'breakout': int(hist_close[-1] > hist_close[-(ROLLING_WINDOW + 1):-1].max()),
                'breakdown': int(hist_close[-1] < hist_close[-(ROLLING_WINDOW + 1):-1].min()),
                'momentum_burst': int(
                    (log_ret[-1] > 0 and log_ret[-2] > 0 and log_ret[-3] > 0) or
                    (log_ret[-1] < 0 and log_ret[-2] < 0 and log_ret[-3] < 0)
                ),
            }
            score = sum(WEIGHTS[k] * v for k, v in events.items())

            # full sequential Hawkes recursion up to candle i
            scores_full = result['intensity_score'].to_numpy(dtype=float)[:i + 1]
            h = np.zeros(i + 1)
            for t in range(1, i + 1):
                h[t] = DECAY * h[t - 1] + scores_full[t]
            hawkes_i = h[-1]

            win = h[-NORM_WINDOW:]
            mn, mx = win.min(), win.max()
            norm_i = (hawkes_i - mn) / (mx - mn) if mx > mn else 0.0

            expected = {
                'log_return': log_ret[-1],
                'rolling_vol': rolling_vol,
                'vol_mean': vol_mean,
                'hawkes_intensity': hawkes_i,
                'normalized_intensity': norm_i,
                **events,
                'intensity_score': score,
            }
            for c, exp_val in expected.items():
                got = result.iloc[i][c]
                tol = 1e-10 if result[c].dtype != object else 0
                if abs(float(got) - float(exp_val)) > tol:
                    raise AssertionError(
                        f"LOOK-AHEAD/MISMATCH at row {i} column '{c}': "
                        f"vectorized={got}, sequential-recompute={exp_val}"
                    )
        logger.info(f"Look-ahead audit passed on {n_samples} sampled candles.")

    # ------------------------------------------------------------------
    # 12. EXCEL OUTPUT
    # ------------------------------------------------------------------
    def save_excel(self, df_out, output_file):
        temp_file = output_file + ".tmp.xlsx"
        try:
            from openpyxl.styles import Font, PatternFill, Alignment
            with pd.ExcelWriter(temp_file, engine='openpyxl') as writer:
                df_out.to_excel(writer, sheet_name='Hawkes_Intensity', index=False)
                ws = writer.sheets['Hawkes_Intensity']

                header_fill = PatternFill("solid", fgColor="1F3864")
                header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center")

                for column_cells in ws.columns:
                    max_length = 0
                    column_letter = column_cells[0].column_letter
                    for cell in column_cells[:200]:  # sample first rows for width
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except Exception:
                            pass
                    ws.column_dimensions[column_letter].width = min(max_length + 2, 25)

                ws.freeze_panes = "A2"

            # Atomic swap with retries (file may be open in Excel)
            if os.path.exists(output_file):
                success = False
                for attempt in range(5):
                    try:
                        os.remove(output_file)
                        success = True
                        break
                    except PermissionError:
                        logger.warning(f"[LOCK] File open: {output_file} (Attempt {attempt + 1}/5)")
                        time.sleep(2)
                if not success:
                    raise PermissionError(f"Could not replace {output_file}; close it and re-run.")
            os.rename(temp_file, output_file)
            logger.info(f"Excel saved: {output_file}")
        except Exception as e:
            logger.error(f"Excel write error: {e}")
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

    # ------------------------------------------------------------------
    # MAIN RUN
    # ------------------------------------------------------------------
    def run(self):
        t0 = time.time()
        df = self.load_data()
        self.verify_timeframe(df)

        result = self.compute_hawkes(df)

        # Look-ahead bias audit (samples recomputed with past data only)
        self.audit_look_ahead(df, result)
        print("LOOK-AHEAD BIAS CHECK: PASS")

        # --- Warmup: insufficient-history candles are not valid model output ---
        total_candles = len(result)
        if total_candles <= WARMUP_CANDLES:
            raise ValueError(f"Not enough candles ({total_candles}) for warmup of {WARMUP_CANDLES}.")
        output = result.iloc[WARMUP_CANDLES:].copy()
        logger.info(f"Warmup candles excluded from output: {WARMUP_CANDLES}")

        # --- Output columns (exactly as specified) ---
        out_cols = ['open', 'high', 'low', 'close', 'volume',
                    'log_return', 'rolling_vol', 'vol_mean',
                    'large_return', 'volatility_spike', 'breakout', 'breakdown',
                    'momentum_burst', 'intensity_score', 'hawkes_intensity',
                    'normalized_intensity']
        output = output[out_cols]
        output.index.name = 'datetime'

        # --- 11. CSV output ---
        csv_path = os.path.join(self.output_dir, 'xauusd_hawkes_processed.csv')
        output.to_csv(csv_path)
        logger.info(f"CSV saved: {csv_path}")

        # --- 12. Excel output ---
        xlsx_path = os.path.join(self.output_dir, 'XAUUSD_Hawkes_Backtest.xlsx')
        self.save_excel(output.reset_index(), xlsx_path)

        # --- 13. Model summary ---
        ev_counts = {k: int(output[k].sum()) for k in WEIGHTS}
        hi = output['hawkes_intensity']
        ni = output['normalized_intensity']

        print("\n========== XAUUSD HAWKES MODEL ==========\n")
        print("Instrument: XAUUSD")
        print("Timeframe: 15M\n")
        print(f"Start: {output.index[0]}")
        print(f"End:   {output.index[-1]}")
        print(f"Total Candles: {total_candles:,}")
        print(f"Output Candles (post-warmup): {len(output):,}\n")
        print(f"Warmup Candles: {WARMUP_CANDLES}\n")
        print(f"K: {K}")
        print(f"VOL_MULTIPLIER: {VOL_MULTIPLIER}")
        print(f"ROLLING_WINDOW: {ROLLING_WINDOW}")
        print(f"DECAY: {DECAY}")
        print(f"NORM_WINDOW: {NORM_WINDOW}\n")
        print("Event Counts:")
        print(f"Large Return:      {ev_counts['large_return']:,}")
        print(f"Volatility Spike:  {ev_counts['volatility_spike']:,}")
        print(f"Breakout:          {ev_counts['breakout']:,}")
        print(f"Breakdown:         {ev_counts['breakdown']:,}")
        print(f"Momentum Burst:    {ev_counts['momentum_burst']:,}\n")
        print("Intensity:")
        print(f"Minimum: {hi.min():.4f}")
        print(f"Maximum: {hi.max():.4f}")
        print(f"Mean:    {hi.mean():.4f}")
        print(f"Median:  {hi.median():.4f}\n")
        print("Normalized Intensity:")
        print(f"Minimum: {ni.min():.4f}")
        print(f"Maximum: {ni.max():.4f}")
        print(f"Mean:    {ni.mean():.4f}")
        print(f"Median:  {ni.median():.4f}\n")
        print("Look-Ahead Bias: PASS")
        print("==========================================")
        logger.info(f"Model run complete in {time.time() - t0:.1f}s. "
                    f"This is a Hawkes intensity model only - not a trading strategy.")


if __name__ == "__main__":
    backtester = XAUUSDHawkesBacktester(
        data_dir=DATA_DIR,
        output_dir=LOG_DIR
    )
    backtester.run()
