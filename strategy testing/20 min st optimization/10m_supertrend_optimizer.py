#!/usr/bin/env python3
"""
10m_supertrend_optimizer.py

Dedicated optimization of ONLY the 10-minute Supertrend settings and the
confirmation waiting window for the existing 20M FVG strategy.

FIXED (never touched): 20M FVG logic, alternating filter, pending replacement
rules, baseline single-Supertrend confirmation condition, no HTF filter.
VARIED: 10M Supertrend (ATR length x multiplier) and the maximum number of
completed 10-minute candles a pending signal may wait for confirmation.

Grid (configurable below):
    ATR length : 5..30 step 1              (26 values)
    Multiplier : 1.0..6.0 step 0.25        (21 values)
    Wait window: 0,1,2,3,4,5,6,7,8,10 completed 10M candles
    -> 546 parameter combos x 10 windows = 5,460 simulations per period.

Each (combo, window) is simulated INDEPENDENTLY (pending-slot interactions make
different windows non-identical), on identical data and rules:
    TRAIN 2021-01-01..2023-12-31 | VALIDATION 2024 | OOS 2025-01-01..data end
FULL-period descriptive stats are computed only for shortlisted candidates.

No exit/stop-loss model exists in the strategy, so no P&L/win-rate is invented;
ranking uses signal statistics only (stated limitation in the report).

Outputs:
    10m_supertrend_optimization_results.csv   (every combo x window x period)
    10m_supertrend_best_configurations.csv    (three recommendations + original)
    10m_supertrend_signal_details.csv         (per-signal detail, FULL period,
                                               original + recommended configs)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_resample_engine import build_candles, load_stitched_1m
from supertrend import STSeriesCache
from backtester import SimConfig, build_market_data, run_simulation, R_BASELINE_TIMEOUT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("Opt10M")

BASE = Path(__file__).resolve().parent
DATA_PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"
CACHE_DIR = BASE / "st_cache"

# ---- configurable search space -------------------------------------------
ATR_LENGTHS = list(range(5, 31, 1))
MULTIPLIERS = [round(1.0 + 0.25 * i, 2) for i in range(int((6.0 - 1.0) / 0.25) + 1)]
WAIT_WINDOWS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]

ORIGINAL = dict(length=10, mult=3.0, wait=4)   # existing production setting

TRAIN = (np.datetime64("2021-01-01"), np.datetime64("2024-01-01"))
VAL = (np.datetime64("2024-01-01"), np.datetime64("2025-01-01"))
# OOS/FULL ends are derived from the dataset, never hardcoded end dates.

MIN_CONFIRMED_TRAIN = 20     # eligibility floor, avoids tiny-sample winners
SHORTLIST = 25               # candidates carried to FULL-period evaluation
VACUOUS_IMMEDIATE_PCT = 95.0  # >95% immediate agreement => the filter accepts
                              # nearly every signal at once and filters nothing
SELECTION_ONLY = os.environ.get("OPT10M_SELECTION_ONLY") == "1"


def score(res: dict) -> float:
    """Balanced signal-quality score: confirmation rate x log(1+count) - delay penalty."""
    if res["confirmed_total"] < MIN_CONFIRMED_TRAIN:
        return -1.0
    return (res["confirmation_pct"] * np.log1p(res["confirmed_total"])
            - 0.05 * res["avg_delay_min"])


def run_one(md, dirs, wait, period, collect=False):
    return run_simulation(md, SimConfig(dirs, None, confirm_window=wait,
                                        collect_events=collect), *period)


def row(period, length, mult, wait, res) -> dict:
    hist = res["confirm_wc_hist"]
    immediate = hist.get(0, 0)
    delayed = res["confirmed_total"] - immediate
    expired = res["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0)
    decided = res["confirmed_total"] + expired
    return dict(
        period=period, atr_length=length, multiplier=mult, wait_candles=wait,
        total_signals=decided,
        immediate_confirmed=immediate,
        delayed_confirmed=delayed,
        confirmed_total=res["confirmed_total"],
        expired_signals=expired,
        confirmation_pct=round(100.0 * res["confirmed_total"] / decided, 2) if decided else 0.0,
        avg_wait_candles=round(res["avg_wait_candles"], 3),
        median_wait_candles=res["median_wait_candles"],
        avg_delay_min=round(res["avg_delay_min"], 1),
        superseded=res["superseded"],
        pending_open=res["pending_open"],
        confirmed_buy=res["confirmed_buy"],
        confirmed_sell=res["confirmed_sell"],
        first_conf_at=hist,
        score=round(score(res), 3),
    )


def main() -> None:
    t_all = time.time()
    log.info("Loading 1-minute data and building candles ...")
    df1m = load_stitched_1m(DATA_PARQUET)
    data_end = df1m.index[-1] + pd.Timedelta(days=1)
    OOS = (np.datetime64("2025-01-01"), np.datetime64(data_end))
    FULL = (np.datetime64("2021-01-01"), np.datetime64(data_end))
    PERIODS = {"TRAIN": TRAIN, "VALIDATION": VAL, "OOS": OOS}
    log.info("Data: %s -> %s", df1m.index[0], df1m.index[-1])

    c10 = build_candles(df1m, 10)   # complete candles only
    c20 = build_candles(df1m, 20)
    md = build_market_data(c10, c20, None)
    log.info("Candles: 10M=%d 20M=%d | raw FVG signals=%d", len(c10), len(c20), len(md.fvg_i20))

    # ---- precompute all 10M Supertrend direction series (cached on disk) ----
    cache = STSeriesCache(CACHE_DIR)
    h, l, c = c10["high"].to_numpy(), c10["low"].to_numpy(), c10["close"].to_numpy()
    t0 = time.time()
    dirs_map = {}
    for ln in ATR_LENGTHS:
        for m in MULTIPLIERS:
            dirs_map[(ln, m)] = cache.get("10M", ln, m, h, l, c)[1]
    log.info("Precomputed %d Supertrend series in %.0fs", len(dirs_map), time.time() - t0)

    # ---- grid sweep: every combo x window x period, independently ----------
    results_csv = BASE / "10m_supertrend_optimization_results.csv"
    if SELECTION_ONLY and results_csv.exists():
        results = pd.read_csv(results_csv)
        log.info("SELECTION_ONLY: loaded %d grid rows from %s", len(results), results_csv)
    else:
        rows = []
        n_total = len(dirs_map) * len(WAIT_WINDOWS) * len(PERIODS)
        n_done = 0
        t0 = time.time()
        for (ln, m), dirs in dirs_map.items():
            for w in WAIT_WINDOWS:
                for pname, pbounds in PERIODS.items():
                    res = run_one(md, dirs, w, pbounds)
                    rows.append(row(pname, ln, m, w, res))
                n_done += len(PERIODS)
            if ln % 5 == 0:
                log.info("ATR length %d done | %d/%d sims | %.0fs elapsed",
                         ln, n_done, n_total, time.time() - t0)
        results = pd.DataFrame(rows)
        results.to_csv(results_csv, index=False)
        log.info("Grid complete: %d simulations in %.1f min", len(results), (time.time() - t0) / 60)

    # ---- selection: TRAIN ranking -> VALIDATION stability -> OOS check -----
    train = results[results["period"] == "TRAIN"].copy()
    val = results[results["period"] == "VALIDATION"].copy()
    oos = results[results["period"] == "OOS"].copy()

    # --- vacuous-filter detection -----------------------------------------
    # A hyper-reactive Supertrend (e.g. length 5 / mult 1.0) already matches
    # the FVG direction ~100% of the time at the signal event: confirmation
    # rate ~100% means the check accepts everything and filters nothing.
    w0 = train[train["wait_candles"] == 0].copy()
    w0["immediate_share"] = 100.0 * w0["immediate_confirmed"] / w0["total_signals"].clip(lower=1)
    vacuous = set(zip(w0.loc[w0["immediate_share"] > VACUOUS_IMMEDIATE_PCT, "atr_length"],
                      w0.loc[w0["immediate_share"] > VACUOUS_IMMEDIATE_PCT, "multiplier"]))
    log.info("Non-filtering (vacuous) combos excluded from recommendations: %d", len(vacuous))
    train = train.copy()
    train["vacuous"] = [(a, m) in vacuous for a, m in zip(train["atr_length"], train["multiplier"])]

    raw_winner = train.sort_values("score", ascending=False).iloc[0]  # disclosed, not auto-selected
    eligible = train[(train["confirmed_total"] >= MIN_CONFIRMED_TRAIN) & (~train["vacuous"])]
    top_train = eligible.sort_values("score", ascending=False).head(SHORTLIST)
    key = ["atr_length", "multiplier", "wait_candles"]

    val_map = val.set_index(key)["score"]
    oos_map = {k: r for k, r in oos.set_index(key).iterrows()}

    cand_rows = []
    for r in top_train.itertuples():
        k = (r.atr_length, r.multiplier, r.wait_candles)
        res_full = run_one(md, dirs_map[(r.atr_length, r.multiplier)], r.wait_candles, FULL)
        o = oos_map.get(k)
        cand_rows.append(dict(
            atr_length=r.atr_length, multiplier=r.multiplier, wait_candles=r.wait_candles,
            train_score=r.score, train_conf_pct=r.confirmation_pct, train_confirmed=r.confirmed_total,
            val_score=round(float(val_map.get(k, np.nan)), 3),
            val_conf_pct=float(val.set_index(key)["confirmation_pct"].get(k, np.nan)),
            full_confirmed=res_full["confirmed_total"],
            full_conf_pct=round(res_full["confirmation_pct"], 2),
            full_avg_wait=round(res_full["avg_wait_candles"], 2),
            oos_confirmed=int(o["confirmed_total"]),
            oos_conf_pct=float(o["confirmation_pct"]),
            oos_avg_wait=float(o["avg_wait_candles"]),
        ))
    cand = pd.DataFrame(cand_rows)

    # stability filter: validation score must not collapse vs train
    cand["stable"] = cand["val_score"] >= 0.7 * cand["train_score"]
    stable = cand[cand["stable"] & (cand["oos_confirmed"] >= MIN_CONFIRMED_TRAIN)]
    pool = stable if len(stable) else cand[cand["oos_confirmed"] >= MIN_CONFIRMED_TRAIN]

    recs = []
    if len(pool):
        # 1) FAST confirmation: best eligible config with a 0-1 candle window
        #    (searched across ALL eligible rows, not only the shortlist)
        fast_cand = eligible[eligible["wait_candles"] <= 1].copy()
        fast_cand["val_score"] = [float(val_map.get((a, m, w), np.nan))
                                  for a, m, w in zip(fast_cand["atr_length"],
                                                     fast_cand["multiplier"],
                                                     fast_cand["wait_candles"])]
        fast_stable = fast_cand[fast_cand["val_score"] >= 0.7 * fast_cand["score"]]
        fast_pool = fast_stable if len(fast_stable) else fast_cand
        if len(fast_pool):
            r0 = fast_pool.sort_values("score", ascending=False).iloc[0]
            k0 = (r0["atr_length"], r0["multiplier"], r0["wait_candles"])
            if k0 in set(zip(cand["atr_length"], cand["multiplier"], cand["wait_candles"])):
                recs.append(("FAST", cand.set_index(key).loc[k0]))
            else:
                res_full = run_one(md, dirs_map[(int(k0[0]), float(k0[1]))], int(k0[2]), FULL)
                o = oos_map.get(k0)
                recs.append(("FAST", pd.Series(dict(
                    atr_length=k0[0], multiplier=k0[1], wait_candles=k0[2],
                    train_score=r0["score"], train_conf_pct=r0["confirmation_pct"],
                    train_confirmed=r0["confirmed_total"],
                    val_score=r0["val_score"],
                    val_conf_pct=float(val.set_index(key)["confirmation_pct"].get(k0, np.nan)),
                    full_confirmed=res_full["confirmed_total"],
                    full_conf_pct=round(res_full["confirmation_pct"], 2),
                    full_avg_wait=round(res_full["avg_wait_candles"], 2),
                    oos_confirmed=int(o["confirmed_total"]), oos_conf_pct=float(o["confirmation_pct"]),
                    oos_avg_wait=float(o["avg_wait_candles"])))))
        # 2) BALANCED: best train score with delay penalty across all windows
        r = pool.sort_values(["train_score"], ascending=False).iloc[0]
        recs.append(("BALANCED", r))
        # 3) MAXIMUM confirmation: most confirmed signals (delay disclosed)
        r = pool.sort_values(["full_confirmed", "full_conf_pct"], ascending=False).iloc[0]
        recs.append(("MAX_CONFIRMATION", r))
    else:
        log.warning("No eligible candidate met the minimum-sample requirement.")

    # disclosure row: the raw grid winner (usually a vacuous non-filtering combo)
    log.warning("Raw grid winner (NOT auto-recommended): ST(%d,%.2f) wait=%d "
                "train_conf%%=%.2f score=%.1f %s",
                raw_winner["atr_length"], raw_winner["multiplier"], raw_winner["wait_candles"],
                raw_winner["confirmation_pct"], raw_winner["score"],
                "[vacuous filter]" if raw_winner["vacuous"] else "")

    orig_train = train[(train["atr_length"] == ORIGINAL["length"]) &
                       (train["multiplier"] == ORIGINAL["mult"]) &
                       (train["wait_candles"] == ORIGINAL["wait"])]
    if len(orig_train):
        r = orig_train.iloc[0]
        res_full = run_one(md, dirs_map[(ORIGINAL["length"], ORIGINAL["mult"])],
                           ORIGINAL["wait"], FULL)
        o = oos_map.get((ORIGINAL["length"], ORIGINAL["mult"], ORIGINAL["wait"]))
        recs.append(("ORIGINAL_BASELINE", pd.Series(dict(
            atr_length=ORIGINAL["length"], multiplier=ORIGINAL["mult"], wait_candles=ORIGINAL["wait"],
            train_score=r["score"], train_conf_pct=r["confirmation_pct"], train_confirmed=r["confirmed_total"],
            val_score=float(val_map.get((ORIGINAL["length"], ORIGINAL["mult"], ORIGINAL["wait"]), np.nan)),
            val_conf_pct=float(val.set_index(key)["confirmation_pct"].get(
                (ORIGINAL["length"], ORIGINAL["mult"], ORIGINAL["wait"]), np.nan)),
            full_confirmed=res_full["confirmed_total"], full_conf_pct=round(res_full["confirmation_pct"], 2),
            full_avg_wait=round(res_full["avg_wait_candles"], 2),
            oos_confirmed=int(o["confirmed_total"]), oos_conf_pct=float(o["confirmation_pct"]),
            oos_avg_wait=float(o["avg_wait_candles"])))))

    # raw grid winner disclosure (vacuous filters are shown but not recommended)
    krw = (raw_winner["atr_length"], raw_winner["multiplier"], raw_winner["wait_candles"])
    res_full_rw = run_one(md, dirs_map[(int(krw[0]), float(krw[1]))], int(krw[2]), FULL)
    o_rw = oos_map.get(krw)
    recs.append(("RAW_GRID_WINNER_NOT_RECOMMENDED", pd.Series(dict(
        atr_length=krw[0], multiplier=krw[1], wait_candles=krw[2],
        train_score=raw_winner["score"], train_conf_pct=raw_winner["confirmation_pct"],
        train_confirmed=raw_winner["confirmed_total"],
        val_score=float(val_map.get(krw, np.nan)),
        val_conf_pct=float(val.set_index(key)["confirmation_pct"].get(krw, np.nan)),
        full_confirmed=res_full_rw["confirmed_total"],
        full_conf_pct=round(res_full_rw["confirmation_pct"], 2),
        full_avg_wait=round(res_full_rw["avg_wait_candles"], 2),
        oos_confirmed=int(o_rw["confirmed_total"]), oos_conf_pct=float(o_rw["confirmation_pct"]),
        oos_avg_wait=float(o_rw["avg_wait_candles"])))))

    best = pd.DataFrame([dict(recommendation=name, **{k: r[k] for k in [
        "atr_length", "multiplier", "wait_candles", "train_score", "train_conf_pct",
        "train_confirmed", "val_score", "val_conf_pct", "full_confirmed", "full_conf_pct",
        "full_avg_wait", "oos_confirmed", "oos_conf_pct", "oos_avg_wait"]})
        for name, r in recs])
    best.to_csv(BASE / "10m_supertrend_best_configurations.csv", index=False)
    log.info("Recommendations:\n%s", best.to_string(index=False))

    # ---- per-signal detail for original + recommendations (FULL period) ----
    detail_frames = []
    for name, r in recs:
        ln, m, w = int(r["atr_length"]), float(r["multiplier"]), int(r["wait_candles"])
        res = run_one(md, dirs_map[(ln, m)], w, FULL, collect=True)
        d = pd.DataFrame(res["events"])
        if len(d):
            d.insert(0, "config", f"{name} ST({ln},{m}) wait={w}")
            detail_frames.append(d)
    if detail_frames:
        pd.concat(detail_frames, ignore_index=True).to_csv(
            BASE / "10m_supertrend_signal_details.csv", index=False)

    log.info("All done in %.1f min", (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
