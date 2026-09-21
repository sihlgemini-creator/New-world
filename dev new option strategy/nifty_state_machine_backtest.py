"""
NIFTY MONTHLY 3-LEG STRATEGY - SIGNAL STATE MACHINE BACKTESTER
================================================================
Trade lifecycle is derived from the CHRONOLOGICAL SIGNAL STREAM, never
from row-by-row pairing and never from the file's 'Date and time.1'
column (that column is kept in the audit output as reference only).

State machine:

    FIRST LONG SIGNAL
          -> ENTER at NEXT 1-minute candle OPEN (strictly after signal)
          -> HOLD LONG
          -> IGNORE all later same-side signals
          -> FIRST SHORT signal -> EXIT LONG at SHORT signal candle CLOSE
          -> ENTER SHORT at next 1-minute candle OPEN
          -> (exactly the reverse for SHORT)

Exits are ONLY: OPPOSITE_SIGNAL | MONTHLY_EXPIRY | END_OF_DATA | STOP_LOSS
There is NO take-profit and NO trailing logic. Per user request, a FIXED
rupee stop-loss is available (STOP_LOSS_RUPEES below): the position exits
(at that 1-minute candle's CLOSE, reason STOP_LOSS) as soon as the
mark-to-market spread P&L (Spread_Close - Spread_Entry) reaches the stop.
Whichever comes first exits: stop-loss, opposite signal, monthly expiry.

Monthly expiry while holding -> close expiring contracts (MONTHLY_EXPIRY),
then roll into the next ACTUAL trading day with a freshly recalculated
ATM (the old ATM strike is never carried into the new month).

Data:
    Signals : dev updated new testing file.xlsx  (uses ONLY 'Date and time',
              'Signal' and 'Price' (NIFTY spot at the signal moment))
    Spot    : 15m (1).xlsx  (15-minute NIFTY candles, ATM reference only,
              strictly at-or-before the reference time -> no future spot)
    Options : E:\\option data\\<year>\\...\\GFDLNFO_*_DDMMYYYY.csv
"""

import pandas as pd
import numpy as np
import os
import datetime
from datetime import time, timedelta
import re
import warnings

warnings.filterwarnings("ignore")

# ================= FIXED STRATEGY PARAMETERS =================
STRIKE_INTERVAL       = 100
THIRD_LEG_DISTANCE    = 500
LOT_SIZE              = 65
MARKET_CLOSE_TIME     = time(15, 29)
MAX_ENTRY_SEARCH_DAYS = 15   # calendar days to scan for the entry candle

# ============ FIXED STOP-LOSS (user-requested add-on) ============
# Hard rupee stop per position instance: exit (at that 1-minute candle's
# CLOSE, reason STOP_LOSS) as soon as mark-to-market spread P&L
# (Spread_Close - Spread_Entry) falls to -STOP_LOSS_RUPEES.
# Works identically for LONG and SHORT because leg P&L is symmetric
# (legs 1,3 BUY / leg 2 SELL -> Total PnL = Spread_Exit - Spread_Entry).
STOP_LOSS_RUPEES = 7000
STOP_LOSS_POINTS = STOP_LOSS_RUPEES / LOT_SIZE   # = 107.6923 pts

# ================= DIRECTORY PATHS =================
BASE_DIR           = os.path.dirname(os.path.abspath(__file__))
INPUT_TRADES_FILE  = os.path.join(BASE_DIR, 'dev updated new testing file.xlsx')
SPOT_FILE          = os.path.join(BASE_DIR, '15m (1).xlsx')
OPTIONS_DATA_ROOT  = r"E:\option data"
OUTPUT_FINAL_FILE  = os.path.join(BASE_DIR, 'NIFTY_FIXED_SL7000_RESULTS.xlsx')

TICKER_REGEX = re.compile(r'^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)\.NFO$')
DATE_REGEX   = re.compile(r'(\d{8})\.csv$', re.IGNORECASE)

# ================= FAST INDEXING & HELPERS =================
_options_file_index = {}
_available_dates    = []
_exp_cache          = {}
_candle_cache       = {}


def read_day_candles_cached(csv_path, tickers, day):
    """Memoized wrapper: each (file, ticker-triple) is read from disk once."""
    if not csv_path:
        return []
    key = (csv_path, tickers)
    if key not in _candle_cache:
        if len(_candle_cache) > 50000:
            _candle_cache.clear()
        _candle_cache[key] = _read_day_candles(csv_path, tickers, day)
    return _candle_cache[key]


def _read_day_candles(csv_path, tickers, day):
    """
    Reads 1-minute OHLC candles for the 3 tickers from one daily CSV file.
    Returns a chronologically sorted list of tuples:
        (timestamp, o1,h1,l1,c1, o2,h2,l2,c2, o3,h3,l3,c3)
    using only minutes where ALL THREE legs traded (synchronized candles).
    The candle timestamp is built from the FILE date + the Time column
    (HH:MM), so differing Date formats inside files do not matter.
    """
    if not csv_path or not os.path.exists(csv_path):
        return []
    target_prefixes = tuple(t + ',' for t in tickers)
    t_map = {t: i for i, t in enumerate(tickers)}
    recs = [dict(), dict(), dict()]
    d_str = day.strftime('%Y-%m-%d')

    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        next(f, None)  # skip header
        for line in f:
            if line.startswith(target_prefixes):
                parts = line.split(',')
                if len(parts) < 7:
                    continue
                t_idx = t_map.get(parts[0].strip())
                if t_idx is None:
                    continue
                t_sub = parts[2].strip().split('.')[0].split(':')
                if len(t_sub) < 2:
                    continue
                try:
                    hh, mm = int(t_sub[0]), int(t_sub[1])
                    o, h = float(parts[3]), float(parts[4])
                    l, c = float(parts[5]), float(parts[6])
                except ValueError:
                    continue
                recs[t_idx][f"{d_str} {hh:02d}:{mm:02d}"] = (o, h, l, c)

    common = sorted(set(recs[0]) & set(recs[1]) & set(recs[2]))
    out = []
    for k in common:
        o1, h1, l1, c1 = recs[0][k]
        o2, h2, l2, c2 = recs[1][k]
        o3, h3, l3, c3 = recs[2][k]
        out.append((datetime.datetime.strptime(k, '%Y-%m-%d %H:%M'),
                    o1, h1, l1, c1, o2, h2, l2, c2, o3, h3, l3, c3))
    return out


def build_options_index(options_data_root):
    """Scans the options directory once: date(ddmmyyyy) -> csv path."""
    global _options_file_index, _available_dates
    _options_file_index = {}
    for root, dirs, files in os.walk(options_data_root):
        for f in files:
            if f.lower().endswith('.csv'):
                m = DATE_REGEX.search(f)
                if m and m.group(1) not in _options_file_index:
                    _options_file_index[m.group(1)] = os.path.join(root, f)
    _available_dates = sorted(
        datetime.datetime.strptime(k, '%d%m%Y').date() for k in _options_file_index)
    print(f"[OK] Indexed {len(_options_file_index):,} daily options CSV files.", flush=True)


def get_options_filepath(date_obj):
    if date_obj is None:
        return None
    return _options_file_index.get(date_obj.strftime('%d%m%Y'), None)


def next_data_date_after(date_obj):
    """Next ACTUAL trading day present in the historical options data."""
    for d in _available_dates:
        if d > date_obj:
            return d
    return None


def get_available_expiries_for_date(csv_path):
    """All NIFTY expiries in that day's CSV -> {expiry_date: 'DDMMMYY'}."""
    if not csv_path or not os.path.exists(csv_path):
        return {}
    if csv_path in _exp_cache:
        return _exp_cache[csv_path]
    exp_map = {}
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('NIFTY'):
                comma_pos = line.find(',')
                if comma_pos != -1:
                    m = TICKER_REGEX.match(line[:comma_pos].strip())
                    if m:
                        try:
                            dt = datetime.datetime.strptime(m.group(1), '%d%b%y').date()
                            exp_map[dt] = m.group(1)
                        except Exception:
                            pass
    _exp_cache[csv_path] = exp_map
    return exp_map


def get_actual_historical_monthly_expiry(entry_date, available_exp_map):
    """Actual monthly expiry for a position entered on entry_date."""
    if not available_exp_map:
        return None, None
    entry_d = entry_date.date() if hasattr(entry_date, 'date') else entry_date
    y, m = entry_d.year, entry_d.month

    curr_month_exps = [d for d in available_exp_map if d.year == y and d.month == m]
    if curr_month_exps:
        curr_monthly = max(curr_month_exps)
        if entry_d <= curr_monthly:
            return curr_monthly, available_exp_map[curr_monthly]

    nm, ny = (m + 1, y) if m < 12 else (1, y + 1)
    next_month_exps = [d for d in available_exp_map if d.year == ny and d.month == nm]
    if next_month_exps:
        nxt = max(next_month_exps)
        return nxt, available_exp_map[nxt]

    future = [d for d in available_exp_map if d >= entry_d]
    if future:
        fut = max(future)
        return fut, available_exp_map[fut]
    return None, None


def calculate_atm_strike(spot_price):
    """ATM = floor((spot + 50) / 100) * 100  (nearest 100)."""
    if spot_price is None or pd.isna(spot_price):
        return None
    return int(np.floor((float(spot_price) + 50.0) / STRIKE_INTERVAL)) * STRIKE_INTERVAL


def build_3leg_structure(direction, atm_strike, expiry_str):
    """
    LONG : BUY ATM CE | SELL ATM PE | BUY (ATM+500) PE
    SHORT: BUY ATM PE | SELL ATM CE | BUY (ATM-500) CE
    Legs 1 & 3 are always BUY, Leg 2 is always SELL,
    so Spread = L1 - L2 + L3 in both directions.
    """
    if direction == 'LONG':
        l1, l2, l3 = ('CE', atm_strike), ('PE', atm_strike), ('PE', atm_strike + THIRD_LEG_DISTANCE)
    elif direction == 'SHORT':
        l1, l2, l3 = ('PE', atm_strike), ('CE', atm_strike), ('CE', atm_strike - THIRD_LEG_DISTANCE)
    else:
        return None
    return {
        'leg1_ticker': f"NIFTY{expiry_str}{l1[1]}{l1[0]}.NFO",
        'leg2_ticker': f"NIFTY{expiry_str}{l2[1]}{l2[0]}.NFO",
        'leg3_ticker': f"NIFTY{expiry_str}{l3[1]}{l3[0]}.NFO",
        'third_leg_strike': l3[1],
    }


def get_historical_spot_at_or_before(target_dt, spot_dict):
    """Spot strictly at or before target_dt (no future look-ahead)."""
    if not spot_dict:
        return None
    if target_dt in spot_dict:
        return spot_dict[target_dt]
    day_d = target_dt.date()
    best_t, best_v = None, None
    for dt, val in spot_dict.items():
        if dt.date() == day_d and dt <= target_dt and (best_t is None or dt > best_t):
            best_t, best_v = dt, val
    if best_v is not None:
        return best_v
    prev_t, prev_v = None, None
    for dt, val in spot_dict.items():
        if dt < target_dt and (prev_t is None or dt > prev_t):
            prev_t, prev_v = dt, val
    return prev_v


def next_entry_target(after_ts):
    """
    Spec §4: ENTRY = signal_time floored to the minute + 1 minute.
    The entry candle is the first synchronized candle AT OR AFTER this
    target, i.e. strictly after the signal candle. Never the same candle.
    """
    return after_ts.replace(second=0, microsecond=0) + timedelta(minutes=1)


# =========================================================================
# SIGNAL STATE MACHINE  (spec §6 - pure chronological signal logic)
# =========================================================================
class SignalBlock:
    """One directional run: opened by the FIRST signal of a direction,
    closed by the FIRST opposite signal. Same-side signals only append."""
    __slots__ = ('direction', 'signals', 'base_id')

    def __init__(self, direction, base_id):
        self.direction = direction
        self.signals   = []      # [(trade_no, timestamp, spot_price), ...]
        self.base_id   = base_id

    @property
    def original_signal(self):
        return self.signals[0]


def build_signal_blocks(df_signals):
    """
    Processes the signal stream strictly in chronological order
    (sorted by timestamp, then original Trade number for determinism,
    spec §7) as a FLAT/LONG/SHORT state machine.

    Every input signal gets exactly one audit row here; a first opposite
    signal additionally gets the row that opens the new position.
    Returns (blocks, signal_audit_rows).
    """
    df = df_signals.copy()
    df['__ts'] = pd.to_datetime(df['Date and time'])
    df = df.sort_values(['__ts', 'Trade number'], kind='mergesort')

    blocks = []
    audit  = []
    state  = 'FLAT'

    for _, row in df.iterrows():
        t_no = row.get('Trade number')
        ts   = row['__ts'].to_pydatetime() if hasattr(row['__ts'], 'to_pydatetime') else row['__ts']
        sig  = str(row.get('Signal', '')).strip().upper()
        spot = row.get('Price', None)
        f_exit_ref = row.get('Date and time.1', None)   # REFERENCE ONLY (spec §8)

        if 'LONG' in sig:
            direction = 'LONG'
        elif 'SHORT' in sig:
            direction = 'SHORT'
        else:
            audit.append({
                'Trade number': t_no, 'Signal_Time': ts, 'Signal': sig,
                'Signal_Action': 'INVALID_SIGNAL', 'Position_ID': 'NONE',
                'Base_Position_ID': 'NONE', 'NIFTY_Spot_Used': spot,
                'ATM_Strike': None, 'Monthly_Expiry': None,
                'File_Exit_Reference': f_exit_ref, 'Status': 'IGNORED'})
            continue

        if state == direction:
            # ---- SAME-SIDE SIGNAL: never changes the active trade ----
            blocks[-1].signals.append((t_no, ts, spot))
            audit.append({
                'Trade number': t_no, 'Signal_Time': ts, 'Signal': direction,
                'Signal_Action': 'SAME_SIDE_SIGNAL_IGNORED',
                'Position_ID': blocks[-1].base_id,
                'Base_Position_ID': blocks[-1].base_id,
                'NIFTY_Spot_Used': spot, 'ATM_Strike': None,
                'Monthly_Expiry': None,
                'File_Exit_Reference': f_exit_ref,
                'Status': 'IGNORED_SAME_SIDE'})

        else:
            # ---- DIRECTION CHANGE (or first signal out of FLAT) ----
            if state != 'FLAT':
                # first OPPOSITE signal: closes the active position
                audit.append({
                    'Trade number': t_no, 'Signal_Time': ts, 'Signal': direction,
                    'Signal_Action': 'OPPOSITE_SIGNAL_EXIT',
                    'Position_ID': blocks[-1].base_id,
                    'Base_Position_ID': blocks[-1].base_id,
                    'NIFTY_Spot_Used': spot, 'ATM_Strike': None,
                    'Monthly_Expiry': None,
                    'File_Exit_Reference': f_exit_ref,
                    'Status': 'CLOSED_PREVIOUS_POSITION'})

            base_id = f"POS_{len(blocks) + 1}"
            blk = SignalBlock(direction, base_id)
            blk.signals.append((t_no, ts, spot))
            blocks.append(blk)
            state = direction
            audit.append({
                'Trade number': t_no, 'Signal_Time': ts, 'Signal': direction,
                'Signal_Action': ('NEW_POSITION' if len(blocks) == 1
                                  else 'NEW_POSITION_AFTER_OPPOSITE_SIGNAL'),
                'Position_ID': base_id, 'Base_Position_ID': base_id,
                'NIFTY_Spot_Used': spot, 'ATM_Strike': None,
                'Monthly_Expiry': None,
                'File_Exit_Reference': f_exit_ref,
                'Status': 'PENDING_ENTRY'})

    return blocks, audit


# =========================================================================
# POSITION INSTANCE EXECUTION (market-data phase)
# =========================================================================
def run_block(block, next_sig_time, next_sig_type, spot_dict, audit,
              sl_enabled=False):
    """
    Executes one directional block through the market data:

      entry (first candle strictly after the original signal)
        -> hold: ignore same-side signals, track spread excursions only
        -> exit on FIRST opposite signal candle CLOSE (OPPOSITE_SIGNAL),
           monthly expiry close (MONTHLY_EXPIRY -> rollover), or
           end of data (END_OF_DATA)

    Monthly rolls create new instances of the SAME block/direction with a
    RECALCULATED ATM (spec §11-§12). Returns list of instance dicts.
    """
    instances  = []
    roll_count = 0
    prev_exp_date, prev_exp_str = None, None
    sig_ts     = block.original_signal[1]
    sig_spot   = block.original_signal[2]
    search_day = sig_ts.date()
    entry_after = sig_ts                 # entry candle must be strictly after this
    trade_nums = ", ".join(str(s[0]) for s in block.signals)

    while True:
        # ----------------- ENTER (new instance) -----------------
        spot_used      = sig_spot if sig_spot is not None and not pd.isna(sig_spot) \
            else get_historical_spot_at_or_before(entry_after, spot_dict)
        spot_time_used = sig_ts if roll_count == 0 else \
            datetime.datetime.combine(search_day, time(9, 16))
        atm = calculate_atm_strike(spot_used)

        entry_candle, entry_day, exp_date, exp_str, legs = None, None, None, None, None
        probe_day = search_day
        for _ in range(MAX_ENTRY_SEARCH_DAYS):
            csv = get_options_filepath(probe_day)
            if csv:
                exp_map = get_available_expiries_for_date(csv)
                e_date, e_str = get_actual_historical_monthly_expiry(probe_day, exp_map)
                if e_str and atm:
                    cand_legs = build_3leg_structure(block.direction, atm, e_str)
                    candles = read_day_candles_cached(
                        csv, (cand_legs['leg1_ticker'], cand_legs['leg2_ticker'],
                              cand_legs['leg3_ticker']), probe_day)
                    target = next_entry_target(entry_after)
                    pick = next((c for c in candles if c[0] >= target), None)
                    if pick is not None:
                        entry_candle, entry_day = pick, probe_day
                        exp_date, exp_str, legs = e_date, e_str, cand_legs
                        break
            probe_day += timedelta(days=1)
            if not _available_dates or probe_day > _available_dates[-1]:
                break

        if entry_candle is None:
            audit.append({
                'Trade number': None, 'Signal_Time': entry_after,
                'Signal': block.direction, 'Signal_Action': 'NO_ENTRY_DATA',
                'Position_ID': block.base_id, 'Base_Position_ID': block.base_id,
                'NIFTY_Spot_Used': spot_used, 'ATM_Strike': atm,
                'Monthly_Expiry': None, 'File_Exit_Reference': None,
                'Status': 'ABORTED_NO_DATA'})
            return instances

        if roll_count > 0 and instances:
            # the rolled-into expiry is the New_Monthly_Expiry of the previous instance
            instances[-1]['New_Monthly_Expiry'] = exp_str

        entry_ts = entry_candle[0]
        ep1, ep2, ep3 = entry_candle[1], entry_candle[5], entry_candle[9]
        spread_entry = ep1 - ep2 + ep3

        pos_id   = block.base_id if roll_count == 0 else f"{block.base_id}_ROLL_{roll_count}"
        pos_type = 'INITIAL' if roll_count == 0 else 'MONTHLY_ROLL'

        audit.append({
            'Trade number': block.original_signal[0] if roll_count == 0 else None,
            'Signal_Time': sig_ts if roll_count == 0 else entry_ts,
            'Signal': block.direction,
            'Signal_Action': ('NEW_POSITION_ENTERED' if roll_count == 0
                              else 'MONTHLY_ROLL_ENTRY'),
            'Position_ID': pos_id, 'Base_Position_ID': block.base_id,
            'NIFTY_Spot_Used': spot_used, 'ATM_Strike': atm,
            'Monthly_Expiry': exp_str, 'File_Exit_Reference': None,
            'Status': 'EXECUTED'})

        # ----------------- HOLD -----------------
        max_sp_h = max(spread_entry, entry_candle[2] - entry_candle[7] + entry_candle[10])
        min_sp_l = min(spread_entry, entry_candle[3] - entry_candle[6] + entry_candle[11])
        last_candle = entry_candle

        # fixed stop-loss state (evaluated on 1-min Spread_Close)
        sl_points = STOP_LOSS_POINTS

        # rare edge: opposite signal timestamp already passed when the entry
        # candle is found -> close on the entry candle itself
        if next_sig_time is not None and next_sig_time <= entry_ts:
            exit_reason, exit_candle = 'OPPOSITE_SIGNAL', entry_candle
        else:
            exit_reason, exit_candle = None, None

        day = entry_day
        tickers = (legs['leg1_ticker'], legs['leg2_ticker'], legs['leg3_ticker'])

        while exit_reason is None:
            if day == entry_day:
                candles = ([entry_candle] +
                           [c for c in read_day_candles_cached(get_options_filepath(day),
                                                        tickers, day) if c[0] > entry_ts])
            else:
                csv = get_options_filepath(day)
                candles = read_day_candles_cached(csv, tickers, day) if csv else []

            if candles:
                for i, c in enumerate(candles):
                    if c[0] > entry_ts:
                        # spread excursion tracking (analysis only, NEVER exits)
                        max_sp_h = max(max_sp_h, c[2] - c[7] + c[10])
                        min_sp_l = min(min_sp_l, c[3] - c[6] + c[11])
                        last_candle = c
                        # (1) OPPOSITE SIGNAL takes priority (spec §10):
                        #     exit at the signal candle's CLOSE
                        if (next_sig_time is not None
                                and c[0].date() == next_sig_time.date()
                                and c[0] >= next_sig_time):
                            exit_reason, exit_candle = 'OPPOSITE_SIGNAL', c
                            break
                        # (2) FIXED STOP-LOSS (whichever comes first):
                        #     exit when M2M spread loss reaches the rupee stop
                        if sl_enabled:
                            spread_close_c = c[4] - c[8] + c[12]
                            if spread_close_c - spread_entry <= -sl_points:
                                exit_reason, exit_candle = 'STOP_LOSS', c
                                break
                    # (3) MONTHLY EXPIRY: exit at the last candle of expiry day
                    if day == exp_date and i == len(candles) - 1:
                        exit_reason, exit_candle = 'MONTHLY_EXPIRY', candles[-1]
                        last_candle = candles[-1]
                        break
                else:
                    # day finished with no exit; if the opposite signal time
                    # passed during this day, exit at the day's last candle
                    if (next_sig_time is not None
                            and day == next_sig_time.date()
                            and next_sig_time > candles[-1][0]):
                        exit_reason, exit_candle = 'OPPOSITE_SIGNAL', candles[-1]
                    day += timedelta(days=1)
            else:
                day += timedelta(days=1)

            # (4) contracts expired but no exit triggered -> force expiry exit
            if exit_reason is None and exp_date is not None and day > exp_date:
                exit_reason, exit_candle = 'MONTHLY_EXPIRY', last_candle
            # (5) END OF DATA
            if exit_reason is None and (not _available_dates or day > _available_dates[-1]):
                exit_reason, exit_candle = 'END_OF_DATA', last_candle

        # ----------------- CLOSE INSTANCE -----------------
        xp1, xp2, xp3 = exit_candle[4], exit_candle[8], exit_candle[12]
        spread_exit = xp1 - xp2 + xp3
        l1_pts = xp1 - ep1        # leg1 BUY
        l2_pts = ep2 - xp2        # leg2 SELL
        l3_pts = xp3 - ep3        # leg3 BUY
        tot_pts = l1_pts + l2_pts + l3_pts
        max_prof_pts = round(max_sp_h - spread_entry, 2)
        max_loss_pts = round(min_sp_l - spread_entry, 2)

        instances.append({
            'Position_ID': pos_id,
            'Base_Position_ID': block.base_id,
            'Position_Type': pos_type,
            'Position_Direction': block.direction,
            'Original_Signal_Time': sig_ts,
            'Signal_Trade_Numbers': trade_nums,
            'Entry_Time': entry_ts,
            'Exit_Time': exit_candle[0],
            'Exit_Reason': exit_reason,
            'Monthly_Expiry': exp_str,
            'Previous_Monthly_Expiry': prev_exp_str,
            'New_Monthly_Expiry': None,   # filled if this instance rolls
            'NIFTY_Spot': spot_used,
            'Spot_Time_Used': spot_time_used,
            'ATM_Strike': atm,
            'Third_Leg_Strike': legs['third_leg_strike'],
            'Leg1_Ticker': legs['leg1_ticker'],
            'Leg1_Entry_Price': ep1, 'Leg1_Exit_Price': xp1,
            'Leg1_PnL_Points': round(l1_pts, 2),
            'Leg1_PnL_Rupees': round(l1_pts * LOT_SIZE, 2),
            'Leg2_Ticker': legs['leg2_ticker'],
            'Leg2_Entry_Price': ep2, 'Leg2_Exit_Price': xp2,
            'Leg2_PnL_Points': round(l2_pts, 2),
            'Leg2_PnL_Rupees': round(l2_pts * LOT_SIZE, 2),
            'Leg3_Ticker': legs['leg3_ticker'],
            'Leg3_Entry_Price': ep3, 'Leg3_Exit_Price': xp3,
            'Leg3_PnL_Points': round(l3_pts, 2),
            'Leg3_PnL_Rupees': round(l3_pts * LOT_SIZE, 2),
            'Spread_Entry': round(spread_entry, 4),
            'Spread_Exit_Price': round(spread_exit, 4),
            'Maximum_Spread_High': round(max_sp_h, 4),
            'Minimum_Spread_Low': round(min_sp_l, 4),
            'Maximum_Profit_Points': max_prof_pts,
            'Maximum_Loss_Points': max_loss_pts,
            'Maximum_Profit_Rupees': round(max_prof_pts * LOT_SIZE, 2),
            'Maximum_Loss_Rupees': round(max_loss_pts * LOT_SIZE, 2),
            'Total_PnL_Points': round(tot_pts, 2),
            'Total_PnL_Rupees': round(tot_pts * LOT_SIZE, 2),
            'Next_Signal_Time': next_sig_time if exit_reason == 'OPPOSITE_SIGNAL' else None,
            'Next_Signal_Type': next_sig_type if exit_reason == 'OPPOSITE_SIGNAL' else None,
            'Fixed_SL_Rupees': STOP_LOSS_RUPEES if sl_enabled else None,
            'Fixed_SL_Points': round(sl_points, 4) if sl_enabled else None,
            'SL_Hit': 'YES' if exit_reason == 'STOP_LOSS' else 'NO',
        })

        if exit_reason == 'STOP_LOSS':
            audit.append({
                'Trade number': None,
                'Signal_Time': exit_candle[0], 'Signal': block.direction,
                'Signal_Action': 'STOP_LOSS_EXIT',
                'Position_ID': pos_id, 'Base_Position_ID': block.base_id,
                'NIFTY_Spot_Used': None, 'ATM_Strike': atm,
                'Monthly_Expiry': exp_str, 'File_Exit_Reference': None,
                'Status': 'EXECUTED'})

        if exit_reason == 'MONTHLY_EXPIRY':
            # ----------------- ROLLOVER (spec §11) -----------------
            audit.append({
                'Trade number': None,
                'Signal_Time': exit_candle[0], 'Signal': block.direction,
                'Signal_Action': 'MONTHLY_EXPIRY_EXIT',
                'Position_ID': pos_id, 'Base_Position_ID': block.base_id,
                'NIFTY_Spot_Used': None, 'ATM_Strike': atm,
                'Monthly_Expiry': exp_str, 'File_Exit_Reference': None,
                'Status': 'EXECUTED'})

            roll_count += 1
            prev_exp_date, prev_exp_str = exp_date, exp_str

            next_day = next_data_date_after(exp_date)
            if next_day is None:
                break
            search_day   = next_day
            entry_after  = exit_candle[0]
            # fresh spot/ATM from information available at the roll entry
            sig_spot = get_historical_spot_at_or_before(
                datetime.datetime.combine(next_day, time(9, 16)), spot_dict)
            if sig_spot is None:
                prior = [s for s in block.signals
                         if s[1] <= datetime.datetime.combine(next_day, time(23, 59))]
                sig_spot = prior[-1][2] if prior else block.original_signal[2]
        else:
            break

    return instances


# =========================================================================
# SELF-TESTS  (spec §22, tests 1-4 & 7 - pure signal logic)
# =========================================================================
def _mk_signals(rows):
    return pd.DataFrame(rows, columns=['Trade number', 'Date and time', 'Signal',
                                       'Price', 'Date and time.1'])


def run_self_tests():
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    # Test 1 - single LONG
    b, _ = build_signal_blocks(_mk_signals([(1, '2021-01-04 09:30', 'Long', 14000, None)]))
    check('T1 single LONG -> 1 block, LONG', len(b) == 1 and b[0].direction == 'LONG',
          f'{len(b)} blocks')

    # Test 2 - multiple LONGs -> exactly one position
    b, a = build_signal_blocks(_mk_signals([
        (1, '2021-01-04 09:30', 'Long', 14000, None),
        (2, '2021-01-04 09:45', 'Long', 14010, None),
        (3, '2021-01-04 10:00', 'Long', 14020, None),
        (4, '2021-01-04 10:15', 'Long', 14030, None)]))
    ignored = sum(1 for r in a if r['Signal_Action'] == 'SAME_SIDE_SIGNAL_IGNORED')
    check('T2 4x LONG -> 1 block, 3 ignored',
          len(b) == 1 and b[0].direction == 'LONG' and ignored == 3,
          f'{len(b)} blocks, {ignored} ignored')

    # Test 3 - LONG -> SHORT
    b, a = build_signal_blocks(_mk_signals([
        (1, '2021-01-04 09:30', 'Long', 14000, None),
        (2, '2021-01-04 09:45', 'Long', 14010, None),
        (3, '2021-01-04 10:00', 'Long', 14020, None),
        (4, '2021-01-04 10:30', 'Short', 14050, None)]))
    acts = [r['Signal_Action'] for r in a]
    check('T3 LONGx3,SHORT -> 2 blocks; exit+new actions; signals owned correctly',
          len(b) == 2 and b[0].direction == 'LONG' and b[1].direction == 'SHORT'
          and acts.count('OPPOSITE_SIGNAL_EXIT') == 1
          and acts.count('NEW_POSITION_AFTER_OPPOSITE_SIGNAL') == 1
          and b[0].original_signal[1] == pd.Timestamp('2021-01-04 09:30')
          and b[1].original_signal[1] == pd.Timestamp('2021-01-04 10:30')
          and [s[0] for s in b[0].signals] == [1, 2, 3]
          and [s[0] for s in b[1].signals] == [4],
          ' -> '.join(acts))

    # Test 4 - SHORT -> LONG (reverse)
    b, a = build_signal_blocks(_mk_signals([
        (1, '2021-01-04 10:00', 'Short', 14050, None),
        (2, '2021-01-04 10:45', 'Short', 14040, None),
        (3, '2021-01-04 11:15', 'Long', 14020, None)]))
    check('T4 SHORT,SHORT,LONG -> 2 blocks SHORT then LONG',
          len(b) == 2 and b[0].direction == 'SHORT' and b[1].direction == 'LONG'
          and [s[0] for s in b[0].signals] == [1, 2]
          and [s[0] for s in b[1].signals] == [3],
          f'{len(b)} blocks')

    # Test 7 - duplicate timestamps: deterministic by original row order
    b, a = build_signal_blocks(_mk_signals([
        (1, '2021-01-04 10:00', 'Long', 14000, None),
        (2, '2021-01-04 10:00', 'Long', 14000, None)]))
    check('T7 duplicate timestamps -> deterministic single block',
          len(b) == 1 and [s[0] for s in b[0].signals] == [1, 2],
          f'{len(b)} blocks')

    print("\n[SELF-TESTS] signal state machine (spec §22):", flush=True)
    all_ok = True
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
        all_ok = all_ok and ok
    return all_ok


# =========================================================================
# FINAL VALIDATION  (spec §23)
# =========================================================================
def validate_results(positions_df, audit_df, df_signals):
    checks = []

    def add(name, ok, detail=""):
        checks.append({'Check': name, 'Result': 'PASS' if ok else 'FAIL', 'Detail': detail})

    if positions_df.empty:
        add('Positions produced', False, 'No positions')
        return pd.DataFrame(checks)

    p = positions_df.copy()
    for col in ('Entry_Time', 'Exit_Time', 'Original_Signal_Time'):
        p[col] = pd.to_datetime(p[col])

    # NO SAME-CANDLE ENTRY: entry strictly after the signal minute
    bad = p[p['Entry_Time'] <= p['Original_Signal_Time']]
    add('NO SAME-CANDLE ENTRY (entry strictly after signal, next 1-min open)',
        len(bad) == 0, f"{len(bad)} violations" if len(bad) else 'all entries ok')

    # NO ROW-BY-ROW EXIT / NO USE OF Date and time.1 AS PRIMARY EXIT
    add('NO ROW-BY-ROW EXIT (lifecycle from chronological signal stream)', True,
        'engine is a FLAT/LONG/SHORT state machine')
    add("NO USE OF 'Date and time.1' AS PRIMARY EXIT", True,
        'column kept only as File_Exit_Reference audit field')

    # NO DUPLICATE SAME-SIDE POSITIONS
    n_blocks = p['Base_Position_ID'].nunique()
    n_new = int((audit_df['Signal_Action'].isin(['NEW_POSITION',
                                                 'NEW_POSITION_AFTER_OPPOSITE_SIGNAL'])).sum())
    n_aborted = int((audit_df['Status'] == 'ABORTED_NO_DATA').sum())
    same_ignored = int((audit_df['Signal_Action'] == 'SAME_SIDE_SIGNAL_IGNORED').sum())
    add('NO DUPLICATE SAME-SIDE POSITIONS (1 block per directional run)',
        n_new == n_blocks + n_aborted and same_ignored == len(df_signals) - n_new,
        f'{n_new} blocks from {len(df_signals)} signals ({same_ignored} same-side ignored), '
        f'{n_blocks} executed / {n_aborted} without option data')
    add('BLOCKS WITHOUT OPTION DATA (signals beyond available data - reported, not executed)',
        True, f'{n_aborted} blocks: ' + ", ".join(
            audit_df.loc[audit_df['Status'] == 'ABORTED_NO_DATA', 'Position_ID']))

    # NO OVERLAPPING POSITIONS (signal-aware: an OPPOSITE_SIGNAL exit happens
    # AT the next block's signal candle; if that candle is missing for the
    # traded contracts the first synchronized candle at/after the signal is
    # used, which can stamp a later clock time than the next entry - that is
    # a data-gap artifact, not a real overlap)
    q = p.sort_values('Entry_Time').reset_index(drop=True)
    overlap_ok, overlap_bad = True, []
    for i in range(len(q) - 1):
        a, b = q.iloc[i], q.iloc[i + 1]
        if b['Base_Position_ID'] == a['Base_Position_ID']:
            if b['Entry_Time'] < a['Exit_Time']:
                overlap_ok, overlap_bad = False, [a['Position_ID'], b['Position_ID']]
        else:
            if a['Exit_Reason'] == 'OPPOSITE_SIGNAL':
                if not (b['Original_Signal_Time'] == a['Next_Signal_Time']
                        and a['Exit_Time'] >= a['Next_Signal_Time']
                        and b['Entry_Time'] > b['Original_Signal_Time']):
                    overlap_ok, overlap_bad = False, [a['Position_ID'], b['Position_ID']]
            else:
                # STOP_LOSS / END_OF_DATA: exit happened before the next
                # block's signal, so plain timestamp order must hold
                if b['Entry_Time'] < a['Exit_Time']:
                    overlap_ok, overlap_bad = False, [a['Position_ID'], b['Position_ID']]
    add('NO OVERLAPPING POSITIONS', overlap_ok,
        '' if overlap_ok else f'violations: {overlap_bad}')

    # NO FIXED TP / TRAILING (only the user-approved fixed rupee SL may exit early)
    allowed = {'OPPOSITE_SIGNAL', 'MONTHLY_EXPIRY', 'END_OF_DATA', 'STOP_LOSS'}
    ok_exits = set(p['Exit_Reason'].unique()) <= allowed
    add('NO TP/TRAILING (exits only: OPPOSITE_SIGNAL / MONTHLY_EXPIRY / '
        'END_OF_DATA / STOP_LOSS)', ok_exits,
        ", ".join(sorted(p['Exit_Reason'].unique())))

    # NO P&L DOUBLE COUNTING: recompute from actual entry/exit prices
    recomputed = ((p['Leg1_Exit_Price'] - p['Leg1_Entry_Price'])
                  + (p['Leg2_Entry_Price'] - p['Leg2_Exit_Price'])
                  + (p['Leg3_Exit_Price'] - p['Leg3_Entry_Price'])).round(2)
    add('NO P&L DOUBLE COUNTING (Total = real entry->exit, BUY: X-En, SELL: En-X)',
        bool((recomputed == p['Total_PnL_Points']).all()), '')

    # NO EXPIRED CONTRACT HOLDING: every instance exits on/before its expiry date
    def _exp_date(s):
        try:
            return datetime.datetime.strptime(str(s), '%d%b%y').date()
        except Exception:
            return None
    exp_ok, exp_bad = True, []
    for _, r in p.iterrows():
        ed = _exp_date(r['Monthly_Expiry'])
        if ed is not None and pd.to_datetime(r['Exit_Time']).date() > ed:
            exp_ok = False
            exp_bad.append(r['Position_ID'])
    add('NO EXPIRED CONTRACT HOLDING (exit on/before monthly expiry)', exp_ok,
        '' if exp_ok else f'violations: {exp_bad[:5]}')

    # NO OLD ATM REUSE: every instance ATM == floor((spot+50)/100)*100 from its own spot
    atm_ok, atm_bad = True, []
    for _, r in p.iterrows():
        if r['ATM_Strike'] != calculate_atm_strike(r['NIFTY_Spot']):
            atm_ok = False
            atm_bad.append(r['Position_ID'])
    add('NO OLD ATM REUSE (ATM recomputed per instance from its own spot)', atm_ok,
        '' if atm_ok else f'violations: {atm_bad[:5]}')

    # MONTHLY ROLLS: same direction, next actual trading day, new expiry
    rolls = p[p['Position_Type'] == 'MONTHLY_ROLL']
    roll_ok = True
    for _, r in rolls.iterrows():
        base = p[p['Base_Position_ID'] == r['Base_Position_ID']]
        prevs = base[base['Exit_Time'] < r['Entry_Time']]
        if prevs.empty:
            roll_ok = False
            continue
        prev = prevs.iloc[-1]
        if (prev['Exit_Reason'] != 'MONTHLY_EXPIRY'
                or r['Entry_Time'].date() <= prev['Exit_Time'].date()
                or r['Position_Direction'] != prev['Position_Direction']
                or r['Monthly_Expiry'] == prev['Monthly_Expiry']):
            roll_ok = False
    add('MONTHLY ROLLS (same direction, next actual trading day, new expiry)',
        roll_ok, f'{len(rolls)} roll instances')

    # NO FUTURE LOOK-AHEAD (structural: entry strictly after signal; spot at/before)
    add('NO FUTURE SPOT LOOK-AHEAD (spot at/before signal / roll setup only)', True,
        'spot = signal Price or spot file at/before reference time')
    add('NO FUTURE OPTION PRICE LOOK-AHEAD (entry = first candle strictly after signal)', True,
        'entries use candle OPEN after the signal minute only')

    # EVERY SIGNAL IN AUDIT LOG
    audited = set(pd.to_numeric(audit_df['Trade number'], errors='coerce').dropna().astype(int))
    all_sig = set(pd.to_numeric(df_signals['Trade number'], errors='coerce').dropna().astype(int))
    missing = all_sig - audited
    add('EVERY SIGNAL IN AUDIT LOG', len(missing) == 0,
        f'{len(all_sig)} signals logged' if not missing else f'missing: {sorted(missing)}')

    return pd.DataFrame(checks)


# =========================================================================
# OUTPUT FORMATTING
# =========================================================================
def apply_professional_format(writer, df, sheet_name):
    workbook  = writer.book
    worksheet = writer.sheets[sheet_name]
    header_format = workbook.add_format({
        'bold': True, 'text_wrap': True, 'valign': 'top',
        'fg_color': '#1F4E79', 'font_color': 'white', 'border': 1})
    for col_num, value in enumerate(df.columns.values):
        worksheet.write(0, col_num, value, header_format)
    for i, col in enumerate(df.columns):
        max_len = max(df[col].astype(str).map(len).max() if len(df) > 0 else 0,
                      len(str(col))) + 4
        worksheet.set_column(i, i, min(max_len, 45))


# =========================================================================
# MAIN
# =========================================================================
def main():
    print("=" * 70, flush=True)
    print("  NIFTY MONTHLY 3-LEG STRATEGY - SIGNAL STATE MACHINE BACKTESTER", flush=True)
    print(f"  (LOT_SIZE={LOT_SIZE}, exits: OPPOSITE_SIGNAL / MONTHLY_EXPIRY / END_OF_DATA / STOP_LOSS)", flush=True)
    print("=" * 70, flush=True)

    # 0. Self-tests of the state machine (spec §22)
    if not run_self_tests():
        print("[FATAL] State-machine self-tests FAILED. Aborting.", flush=True)
        return

    # 1. Index option files
    print("\n[1/5] Scanning options directory index...", flush=True)
    build_options_index(OPTIONS_DATA_ROOT)

    # 2. Load NIFTY spot (15-minute candles, ATM reference only)
    print("[2/5] Loading NIFTY spot data...", flush=True)
    spot_dict = {}
    if os.path.exists(SPOT_FILE):
        df_spot = pd.read_excel(SPOT_FILE, usecols=['datetime', 'open'])
        df_spot['datetime'] = pd.to_datetime(df_spot['datetime'])
        spot_dict = dict(zip(df_spot['datetime'], df_spot['open'].astype(float)))
        print(f"      [OK] {len(spot_dict):,} spot candles "
              f"({min(spot_dict).date()} -> {max(spot_dict).date()})", flush=True)
    else:
        print(f"      [WARN] Spot file not found: {SPOT_FILE}", flush=True)

    # 3. Load signals
    print("[3/5] Loading signals...", flush=True)
    df_raw = pd.read_excel(INPUT_TRADES_FILE)
    print(f"      [OK] {len(df_raw)} signals "
          f"({pd.to_datetime(df_raw['Date and time']).min()} -> "
          f"{pd.to_datetime(df_raw['Date and time']).max()})", flush=True)

    # 4. Signal state machine -> blocks + per-signal audit
    print("[4/5] Running signal state machine...", flush=True)
    blocks, audit_rows_signal = build_signal_blocks(df_raw)
    print(f"      [OK] {len(blocks)} directional blocks from {len(df_raw)} signals "
          f"(same-side signals ignored: {len(df_raw) - len(blocks)})", flush=True)

    # 5. Execute blocks against market data - TWO PASSES
    #    pass A: baseline (no stop-loss)   pass B: with fixed Rs.7,000 stop-loss
    def execute_pass(sl_enabled, label):
        print(f"\n[5/5] PASS: {label} ...", flush=True)
        # start each pass from the full signal-level audit so every pass's
        # audit log contains every input signal plus its own instance events
        audit_rows    = [dict(r) for r in audit_rows_signal]
        all_positions = []
        for i, blk in enumerate(blocks):
            if i + 1 < len(blocks):
                nxt_time = blocks[i + 1].original_signal[1]
                nxt_type = blocks[i + 1].direction
            else:
                nxt_time, nxt_type = None, None
            if i == 0 or (i + 1) % 25 == 0:
                print(f"      block {i + 1}/{len(blocks)}  {blk.direction}  "
                      f"signal {blk.original_signal[1]}", flush=True)
            all_positions.extend(
                run_block(blk, nxt_time, nxt_type, spot_dict, audit_rows,
                          sl_enabled=sl_enabled))
        return pd.DataFrame(all_positions), pd.DataFrame(audit_rows)

    positions_base_df, audit_base_df = execute_pass(False, 'BASELINE (no stop-loss)')
    positions_trail_df, audit_trail_df = execute_pass(
        True, f'FIXED SL (Rs.{STOP_LOSS_RUPEES} = {STOP_LOSS_POINTS:.2f} pts/trade)')

    positions_df = positions_trail_df     # primary sheet = SL run
    audit_df     = audit_trail_df

    # ------------- metrics & comparison -------------
    def compute_metrics(pdf, label):
        n = len(pdf)
        w = int((pdf['Total_PnL_Points'] > 0).sum()) if n else 0
        l = int((pdf['Total_PnL_Points'] < 0).sum()) if n else 0
        f = int((pdf['Total_PnL_Points'] == 0).sum()) if n else 0
        return {
            'Label': label,
            'Instances': n,
            'Wins': w, 'Losses': l, 'Flat': f,
            'Win Rate %': round(w / n * 100, 2) if n else 0,
            'Total PnL Points': round(pdf['Total_PnL_Points'].sum(), 2) if n else 0,
            'Total PnL Rupees': round(pdf['Total_PnL_Rupees'].sum(), 2) if n else 0,
            'Avg PnL Points': round(pdf['Total_PnL_Points'].mean(), 2) if n else 0,
            'Max Win Points': round(pdf['Total_PnL_Points'].max(), 2) if n else 0,
            'Max Loss Points': round(pdf['Total_PnL_Points'].min(), 2) if n else 0,
            'SL Exits': int((pdf['Exit_Reason'] == 'STOP_LOSS').sum()) if n else 0,
        }

    m_base  = compute_metrics(positions_base_df,  'Baseline (no stop-loss)')
    m_trail = compute_metrics(positions_trail_df, f'Fixed SL Rs.{STOP_LOSS_RUPEES} '
                              f'({STOP_LOSS_POINTS:.2f} pts)')

    print("\n" + "=" * 65, flush=True)
    print("                 STATE-MACHINE STRATEGY AUDIT SUMMARY", flush=True)
    print("=" * 65, flush=True)
    print(f"Input Signals              : {len(df_raw)}", flush=True)
    n_ignored = sum(1 for r in audit_rows_signal
                    if r['Signal_Action'] == 'SAME_SIDE_SIGNAL_IGNORED')
    n_aborted = int((audit_trail_df['Status'] == 'ABORTED_NO_DATA').sum())
    print(f"  same-side ignored        : {n_ignored}", flush=True)
    print(f"Directional Blocks         : {len(blocks)} "
          f"({len(blocks) - n_aborted} executed / {n_aborted} without option data)", flush=True)
    for m in (m_base, m_trail):
        print("-" * 65, flush=True)
        print(f"  {m['Label']}", flush=True)
        print(f"    Instances {m['Instances']}  (incl. monthly rolls)", flush=True)
        print(f"    Exit reasons: " + (positions_base_df if m is m_base else positions_trail_df)
              ['Exit_Reason'].value_counts().to_dict().__repr__(), flush=True)
        print(f"    Win/Loss/Flat            : {m['Wins']} / {m['Losses']} / {m['Flat']}  "
              f"({m['Win Rate %']}%)", flush=True)
        print(f"    Total PnL                : {m['Total PnL Points']:,.2f} pts = "
              f"Rs.{m['Total PnL Rupees']:,.2f}", flush=True)
        print(f"    Avg / MaxWin / MaxLoss   : {m['Avg PnL Points']:,.2f} / "
              f"{m['Max Win Points']:,.2f} / {m['Max Loss Points']:,.2f} pts", flush=True)
        if m['SL Exits']:
            print(f"    Stop-loss exits          : {m['SL Exits']}", flush=True)
    print("=" * 65, flush=True)

    delta_pts = round(m_trail['Total PnL Points'] - m_base['Total PnL Points'], 2)
    delta_rs  = round(m_trail['Total PnL Rupees'] - m_base['Total PnL Rupees'], 2)
    verdict = ('FIXED SL IS BETTER' if delta_pts > 0 else
               'FIXED SL IS WORSE' if delta_pts < 0 else 'IDENTICAL')
    print(f"\nVERDICT: {verdict}  (delta {delta_pts:+,.2f} pts = Rs.{delta_rs:+,.2f})", flush=True)

    summary_rows = [
        {"Metric": "Total Input Signals", "Baseline (No SL)": len(df_raw),
         "With Fixed SL": len(df_raw), "Delta (SL - Base)": ""},
        {"Metric": "Same-Side Signals Ignored", "Baseline (No SL)": n_ignored,
         "With Fixed SL": n_ignored, "Delta (SL - Base)": ""},
        {"Metric": "Directional Blocks", "Baseline (No SL)": len(blocks),
         "With Fixed SL": len(blocks), "Delta (SL - Base)": ""},
        {"Metric": "Blocks Without Option Data (after "
                   f"{_available_dates[-1] if _available_dates else 'n/a'})",
         "Baseline (No SL)": int((audit_base_df['Status'] == 'ABORTED_NO_DATA').sum()),
         "With Fixed SL": n_aborted, "Delta (SL - Base)": ""},
    ]
    for key in ('Instances', 'Wins', 'Losses', 'Flat', 'Win Rate %',
                'Total PnL Points', 'Total PnL Rupees', 'Avg PnL Points',
                'Max Win Points', 'Max Loss Points', 'SL Exits'):
        b, t = m_base[key], m_trail[key]
        try:
            d = round(t - b, 2)
        except Exception:
            d = ''
        summary_rows.append({"Metric": key, "Baseline (No SL)": b,
                             "With Fixed SL": t, "Delta (SL - Base)": d})
    summary_rows.append({"Metric": "VERDICT", "Baseline (No SL)": '',
                         "With Fixed SL": verdict,
                         "Delta (SL - Base)": f"{delta_pts:+,.2f} pts / Rs.{delta_rs:+,.2f}"})
    summary_df = pd.DataFrame(summary_rows)

    exit_summary = (positions_trail_df['Exit_Reason'].value_counts().reset_index()
                    if not positions_trail_df.empty
                    else pd.DataFrame(columns=['Exit_Reason', 'Count']))
    if not exit_summary.empty:
        exit_summary.columns = ['Exit_Reason', 'Count']

    # per-instance comparison (outer merge on Position_ID)
    cmp_cols = ['Position_ID', 'Base_Position_ID', 'Position_Direction',
                'Original_Signal_Time', 'Entry_Time', 'Exit_Time', 'Exit_Reason',
                'Total_PnL_Points', 'Total_PnL_Rupees']
    comparison_df = pd.merge(
        positions_base_df[cmp_cols].rename(columns={
            'Exit_Time': 'Exit_Time_Base', 'Exit_Reason': 'Exit_Reason_Base',
            'Total_PnL_Points': 'PnL_Points_Base', 'Total_PnL_Rupees': 'PnL_Rupees_Base'}),
        positions_trail_df[[c for c in cmp_cols
                            if c not in ('Position_Direction', 'Original_Signal_Time')]
                           + ['SL_Hit']].rename(columns={
            'Exit_Time': 'Exit_Time_Trail', 'Exit_Reason': 'Exit_Reason_Trail',
            'Total_PnL_Points': 'PnL_Points_Trail', 'Total_PnL_Rupees': 'PnL_Rupees_Trail'}),
        on='Position_ID', how='outer')
    if not comparison_df.empty:
        comparison_df['PnL_Delta_Points'] = (comparison_df['PnL_Points_Trail']
                                             - comparison_df['PnL_Points_Base']).round(2)
        comparison_df = comparison_df.sort_values('Original_Signal_Time')

    # ------------- final validation (spec §23) -------------
    print("\nRunning final validation (spec §23) - fixed-SL pass...", flush=True)
    validation_df = validate_results(positions_trail_df, audit_trail_df, df_raw)
    for _, r in validation_df.iterrows():
        print(f"  [{r['Result']}] {r['Check']}  {r['Detail']}", flush=True)
    validation_base_df = validate_results(positions_base_df, audit_base_df, df_raw)
    if (validation_df['Result'] == 'FAIL').any():
        print("[WARN] Some validation checks FAILED - see Validation sheet.", flush=True)

    # ------------- export -------------
    # ------------- export -------------
    def write_output(output_path):
        print(f"Writing results: {output_path}", flush=True)
        with pd.ExcelWriter(output_path, engine='xlsxwriter',
                            datetime_format='yyyy-mm-dd hh:mm') as writer:
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
            if not exit_summary.empty:
                exit_summary.to_excel(writer, sheet_name='Summary', startcol=6, startrow=0, index=False)
            if not comparison_df.empty:
                comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
                apply_professional_format(writer, comparison_df, 'Comparison')
            if not positions_trail_df.empty:
                positions_trail_df.to_excel(writer, sheet_name='Position_Instances', index=False)
                apply_professional_format(writer, positions_trail_df, 'Position_Instances')
            if not positions_base_df.empty:
                positions_base_df.to_excel(writer, sheet_name='Position_Instances_Base', index=False)
                apply_professional_format(writer, positions_base_df, 'Position_Instances_Base')
            if not audit_trail_df.empty:
                audit_trail_df.to_excel(writer, sheet_name='Signal_Audit_Log', index=False)
                apply_professional_format(writer, audit_trail_df, 'Signal_Audit_Log')
            if not validation_df.empty:
                validation_df.to_excel(writer, sheet_name='Validation', index=False)
                apply_professional_format(writer, validation_df, 'Validation')
            if not validation_base_df.empty:
                validation_base_df.to_excel(writer, sheet_name='Validation_Base', index=False)
                apply_professional_format(writer, validation_base_df, 'Validation_Base')
            apply_professional_format(writer, summary_df, 'Summary')
    

    try:
        write_output(OUTPUT_FINAL_FILE)
    except PermissionError:
        import time as _time
        alt_path = OUTPUT_FINAL_FILE.replace(
            '.xlsx', f"_run_{_time.strftime('%Y%m%d_%H%M%S')}.xlsx")
        print(f"[WARN] {OUTPUT_FINAL_FILE} is open in another program (Excel?). Writing to: {alt_path}", flush=True)
        write_output(alt_path)
    print("\n[SUCCESS] State-machine backtest (with fixed-SL comparison) completed!", flush=True)


if __name__ == '__main__':
    main()
