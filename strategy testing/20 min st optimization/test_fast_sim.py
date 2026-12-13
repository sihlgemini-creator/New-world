import numpy as np
from numba import njit
import time
from nifty_resample_engine import load_stitched_1m, build_candles
from backtester import MarketData, SimConfig, build_market_data, run_simulation, R_BASELINE_TIMEOUT, R_SAME_SIDE
from supertrend import supertrend_vectorized

@njit
def fast_sim(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, W):
    n_fvg = len(fvg_side)
    n_tf = len(c_tf_end)
    
    raw_buy = 0
    raw_sell = 0
    conf_buy = 0
    conf_sell = 0
    superseded = 0
    same_side = 0
    expired = 0
    pending_open = 0
    
    wc_counts = np.zeros(11, dtype=np.int64)
    delay_sum = 0.0
    
    last_kept = 0
    pending_active = False
    pending_side = 0
    pending_open_time = 0
    pending_wc = 0
    
    tf_ptr = 0
    
    for fp in range(n_fvg):
        side = fvg_side[fp]
        T20 = fvg_end[fp]
        
        if side == 1:
            raw_buy += 1
        else:
            raw_sell += 1
            
        # step pending with candles completing strictly before T20
        while tf_ptr < n_tf and c_tf_end[tf_ptr] < T20:
            if pending_active and c_tf_end[tf_ptr] > pending_open_time:
                pending_wc += 1
                st_c = dirs[tf_ptr]
                if st_c == pending_side:
                    # confirmed
                    if pending_side == 1:
                        conf_buy += 1
                    else:
                        conf_sell += 1
                    wc_counts[pending_wc] += 1
                    delay_min = (c_tf_end[tf_ptr] - pending_open_time) / 60000000000.0
                    delay_sum += delay_min
                    last_kept = pending_side
                    pending_active = False
                elif pending_wc >= W:
                    # expired
                    expired += 1
                    pending_active = False
            tf_ptr += 1
            
        # alternating filter
        if pending_active and side == pending_side:
            pass
        elif last_kept == side and not pending_active:
            same_side += 1
            continue
            
        last_kept = side
        
        # immediate check: latest completed candle strictly before T20
        j0 = fvg_j0[fp]
        st_now = dirs[j0] if j0 >= 0 else 0
        
        if pending_active:
            superseded += 1
            pending_active = False
            
        if st_now == side:
            # immediate confirmation
            if side == 1:
                conf_buy += 1
            else:
                conf_sell += 1
            wc_counts[0] += 1
            last_kept = side
            pending_active = False
        elif W == 0:
            expired += 1
            pending_active = False
        else:
            pending_active = True
            pending_side = side
            pending_open_time = T20
            pending_wc = 0
            
    # resolve trailing pending
    while pending_active and tf_ptr < n_tf:
        if c_tf_end[tf_ptr] > pending_open_time:
            pending_wc += 1
            st_c = dirs[tf_ptr]
            if st_c == pending_side:
                if pending_side == 1:
                    conf_buy += 1
                else:
                    conf_sell += 1
                wc_counts[pending_wc] += 1
                delay_min = (c_tf_end[tf_ptr] - pending_open_time) / 60000000000.0
                delay_sum += delay_min
                last_kept = pending_side
                pending_active = False
            elif pending_wc >= W:
                expired += 1
                pending_active = False
        tf_ptr += 1
        
    if pending_active:
        pending_open = 1
        
    conf_total = conf_buy + conf_sell
    return (raw_buy + raw_sell, same_side, conf_buy, conf_sell, conf_total, 
            expired, superseded, pending_open, wc_counts, delay_sum)

if __name__ == "__main__":
    print("Compiling fast_sim...")
    df1m = load_stitched_1m('NIFTY_1M_STITCHED_2021_2026.parquet')
    c10 = build_candles(df1m, 10)
    c20 = build_candles(df1m, 20)
    md = build_market_data(c10, c20, None)
    h, l, c = c10['high'].to_numpy(), c10['low'].to_numpy(), c10['close'].to_numpy()
    _, dirs = supertrend_vectorized(h, l, c, 10, 3.0)

    fvg_side = md.fvg_dir.astype(np.int8)
    fvg_end = md.c20_end[md.fvg_i20].astype(np.int64)
    fvg_j0 = md.idx10_before_fvg.astype(np.int64)
    c10_end_i64 = md.c10_end.astype(np.int64)
    dirs_i8 = dirs.astype(np.int8)

    # warm up JIT
    fast_sim(fvg_side, fvg_end, fvg_j0, c10_end_i64, dirs_i8, 4)

    t0 = time.time()
    for _ in range(100):
        res_fast = fast_sim(fvg_side, fvg_end, fvg_j0, c10_end_i64, dirs_i8, 4)
    t_fast = (time.time() - t0) / 100.0

    t0 = time.time()
    res_slow = run_simulation(md, SimConfig(dirs, None, confirm_window=4), md.c20_start[0], md.c10_end[-1])
    t_slow = time.time() - t0

    print(f"Fast time: {t_fast*1000:.3f} ms | Slow time: {t_slow*1000:.3f} ms (Speedup: {t_slow/t_fast:.0f}x)")
    print("Fast:", res_fast[0], "same_side:", res_fast[1], "conf:", res_fast[4], "exp:", res_fast[5], "sup:", res_fast[6], "pen:", res_fast[7])
    print("Slow:", res_slow["raw_total"], "same_side:", res_slow["rejected_same_side"], "conf:", res_slow["confirmed_total"], "exp:", res_slow["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0), "sup:", res_slow["superseded"], "pen:", res_slow["pending_open"])

