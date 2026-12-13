#!/usr/bin/env python3
"""
run_experiments.py

Orchestrates the full study:
  Baseline (original 10M ST(10,3.0) only) vs
  Experiment A (10M+30M), B (10M+45M), C (10M+60M) dual-Supertrend filters.

Runs stage-1 proxy pruning, stage-2 joint grid backtests on TRAIN, stability
selection on VALIDATION and frozen-parameter evaluation on OOS. Writes the
15-sheet Excel report strategy_optimization_report.xlsx.

Signal statistics only - the strategy has no exit/SL logic, so no P&L,
win-rate or drawdown figures are reported (per spec section 9).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from nifty_resample_engine import build_candles
from supertrend import STSeriesCache, supertrend_vectorized, classify_dual
from backtester import SimConfig, build_market_data, run_simulation, R_SAME_SIDE
from optimizer import (CandleSet, load_candles, stage1_proxy_scores, stage2_grid,
                       dual_dirs, combo_key, composite_score,
                       FAST_LENGTHS, FAST_MULTS, SLOW_LENGTHS, SLOW_MULTS,
                       ALL_LENGTHS, ALL_MULTS, TOP_K, STAGE2_VALIDATION_POOL,
                       MIN_VAL_CONFIRMED, TRAIN, VAL, OOS, FULL,
                       EXPERIMENTS, BASE, CACHE_DIR)

OUT_XLSX = BASE / "strategy_optimization_report.xlsx"
PERIODS = {"TRAIN": TRAIN, "VALIDATION": VAL, "OOS": OOS, "FULL": FULL}

FAST_COMBOS = [(l, m) for l in FAST_LENGTHS for m in FAST_MULTS]
SLOW_COMBOS = [(l, m) for l in SLOW_LENGTHS for m in SLOW_MULTS]


# ---------------------------------------------------------------------------
def stats_row(label: str, res: Dict, baseline_confirmed: int | None = None) -> Dict:
    reduction = ""
    if baseline_confirmed:
        reduction = 100.0 * (1.0 - res["confirmed_total"] / baseline_confirmed)
    return dict(
        config=label,
        raw_buy=res["raw_buy"], raw_sell=res["raw_sell"], raw_total=res["raw_total"],
        confirmed_buy=res["confirmed_buy"], confirmed_sell=res["confirmed_sell"],
        confirmed_total=res["confirmed_total"],
        rejected_total=res["rejected_total"],
        rejected_same_side=res["rejected_same_side"],
        confirmation_pct=round(res["confirmation_pct"], 2),
        buy_conf_pct=round(res["buy_conf_pct"], 2),
        sell_conf_pct=round(res["sell_conf_pct"], 2),
        avg_signals_per_day=round(res["avg_signals_per_day"], 3),
        avg_delay_min=round(res["avg_delay_min"], 1),
        signal_reduction_vs_baseline_pct=(round(reduction, 1) if reduction != "" else ""),
        rejection_reasons=str(res["rejection_reasons"]),
    )


def params_str(ck: Tuple, hk: Tuple | None) -> str:
    s = f"10M fast=({ck[0]},{ck[1]}) slow=({ck[2]},{ck[3]})"
    if hk:
        s += f" | HTF fast=({hk[0]},{hk[1]}) slow=({hk[2]},{hk[3]})"
    return s


# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    print("=" * 70)
    print("20M FVG + TWO-TIMEFRAME SUPERTREND STUDY")
    print("=" * 70)

    # ---------------- data ----------------
    print("\n[1/7] Loading candles ...")
    cs: CandleSet = load_candles()
    print(f"  10M={len(cs.c10)}  20M={len(cs.c20)}  30M={len(cs.htf[30])}  "
          f"45M={len(cs.htf[45])}  60M={len(cs.htf[60])}")
    thin = cs.gaps[cs.gaps["is_thin"]]
    print(f"  trading days={len(cs.gaps)}  thin days (<300 1-min rows)={len(thin)}")

    cache = STSeriesCache(CACHE_DIR)

    # ---------------- ST precompute ----------------
    print("\n[2/7] Precomputing Supertrend grid (cached to disk) ...")
    t0 = time.time()
    tf_frames = {"10M": cs.c10, "30M": cs.htf[30], "45M": cs.htf[45], "60M": cs.htf[60]}
    n_pre = 0
    for tf_name, df in tf_frames.items():
        h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        for ln in ALL_LENGTHS:
            for m in ALL_MULTS:
                cache.get(tf_name, ln, m, h, l, c)
                n_pre += 1
        print(f"  {tf_name}: {len(ALL_LENGTHS) * len(ALL_MULTS)} series done")
    print(f"  total {n_pre} series in {time.time() - t_start:.1f}s")

    md_base = build_market_data(cs.c10, cs.c20, None)
    md_exp = {name: build_market_data(cs.c10, cs.c20, cs.htf[tf]) for name, tf in EXPERIMENTS.items()}
    print(f"  raw FVG events detected on 20M: {len(md_base.fvg_i20)} "
          f"(BUY={int((md_base.fvg_dir == 1).sum())}, SELL={int((md_base.fvg_dir == -1).sum())})")

    # ---------------- baseline ----------------
    print("\n[3/7] Baseline (original strategy: single 10M ST 10/3.0) ...")
    h10, l10, c10 = cs.c10["high"].to_numpy(), cs.c10["low"].to_numpy(), cs.c10["close"].to_numpy()
    base_dirs = cache.get("10M", 10, 3.0, h10, l10, c10)[1]
    baseline_res = {p: run_simulation(md_base, SimConfig(base_dirs, None, collect_events=(p == "FULL")), *b)
                    for p, b in PERIODS.items()}
    base_full = baseline_res["FULL"]
    print(f"  FULL: raw={base_full['raw_total']} confirmed={base_full['confirmed_total']} "
          f"conf%={base_full['confirmation_pct']:.1f}")

    # ---------------- stage 1 ----------------
    print("\n[4/7] Stage-1 proxy scoring of dual-ST combos per timeframe ...")
    tops: Dict[int, pd.DataFrame] = {}
    stage1_sheets = []
    for tf, df in [(10, cs.c10), (30, cs.htf[30]), (45, cs.htf[45]), (60, cs.htf[60])]:
        s1 = stage1_proxy_scores(df, f"{tf}M", cache, FAST_COMBOS, SLOW_COMBOS)
        tops[tf] = s1.head(TOP_K)
        s1["timeframe"] = f"{tf}M"
        stage1_sheets.append(s1.head(50))
        print(f"  {tf}M: scored {len(s1)} combos, best proxy={s1.iloc[0]['proxy_score']:.4f}")

    # ---------------- stage 2 + walk-forward per experiment ----------------
    print("\n[5/7] Stage-2 grid backtests + walk-forward selection ...")
    exp_results: Dict[str, Dict] = {}
    grid_sheets = []

    # precompute dual dirs for top combos
    dirs10 = {combo_key(r.fast_len, r.fast_mult, r.slow_len, r.slow_mult):
              dual_dirs(cs.c10, "10M", cache, (r.fast_len, r.fast_mult), (r.slow_len, r.slow_mult))
              for r in tops[10].itertuples()}

    for name, tf in EXPERIMENTS.items():
        t0 = time.time()
        dirs_htf = {combo_key(r.fast_len, r.fast_mult, r.slow_len, r.slow_mult):
                    dual_dirs(cs.htf[tf], f"{tf}M", cache, (r.fast_len, r.fast_mult), (r.slow_len, r.slow_mult))
                    for r in tops[tf].itertuples()}

        grid = stage2_grid(md_exp[name], dirs10, dirs_htf, tops[10], tops[tf],
                           wait_for_alignment=True, period=TRAIN)
        grid["experiment"] = name
        grid_sheets.append(grid)

        # validation selection among top train configs
        pool = grid.head(STAGE2_VALIDATION_POOL)
        val_rows = []
        for r in pool.itertuples():
            ck = (r.st10_fast_len, r.st10_fast_mult, r.st10_slow_len, r.st10_slow_mult)
            hk = (r.htf_fast_len, r.htf_fast_mult, r.htf_slow_len, r.htf_slow_mult)
            res = run_simulation(md_exp[name], SimConfig(dirs10[ck], dirs_htf[hk]), *VAL)
            val_rows.append(dict(idx=r.Index, val_score=composite_score(res),
                                 val_confirmed=res["confirmed_total"],
                                 val_conf_pct=res["confirmation_pct"]))
        val_df = pd.DataFrame(val_rows)
        stable = val_df[val_df["val_confirmed"] >= MIN_VAL_CONFIRMED]
        chosen_idx = int((stable if len(stable) else val_df).sort_values("val_score", ascending=False).iloc[0]["idx"])
        chosen = grid.loc[chosen_idx]
        ck = (int(chosen.st10_fast_len), chosen.st10_fast_mult, int(chosen.st10_slow_len), chosen.st10_slow_mult)
        hk = (int(chosen.htf_fast_len), chosen.htf_fast_mult, int(chosen.htf_slow_len), chosen.htf_slow_mult)

        per_period = {}
        for p, b in PERIODS.items():
            per_period[p] = run_simulation(
                md_exp[name], SimConfig(dirs10[ck], dirs_htf[hk], collect_events=(p == "FULL")), *b)
        # immediate-reject variant (configurable waiting behaviour)
        no_wait = run_simulation(md_exp[name],
                                 SimConfig(dirs10[ck], dirs_htf[hk], wait_for_alignment=False), *FULL)

        exp_results[name] = dict(tf=tf, ck=ck, hk=hk, grid=grid, val=val_df,
                                 per_period=per_period, no_wait=no_wait)
        print(f"  {name}: {len(grid)} configs in {time.time() - t0:.0f}s | chosen {params_str(ck, hk)}")
        print(f"    OOS: confirmed={per_period['OOS']['confirmed_total']} "
              f"conf%={per_period['OOS']['confirmation_pct']:.1f}")

    # ---------------- shared 10M vs independent ----------------
    print("\n[6/7] Shared-10M configuration analysis ...")
    # candidate shared 10M combos = the three independently chosen ones
    cand_10m = sorted({exp_results[n]["ck"] for n in EXPERIMENTS})
    shared_scores = {}
    for cand in cand_10m:
        tot = 0.0
        for name in EXPERIMENTS:
            hk = exp_results[name]["hk"]
            tf = exp_results[name]["tf"]
            dh = dual_dirs(cs.htf[tf], f"{tf}M", cache, hk[:2], hk[2:])
            res = run_simulation(md_exp[name], SimConfig(dirs10.get(cand) if cand in dirs10 else dual_dirs(cs.c10, "10M", cache, cand[:2], cand[2:]), dh), *TRAIN)
            tot += composite_score(res)
        shared_scores[cand] = tot
    shared_10m = max(shared_scores, key=shared_scores.get)
    print(f"  shared 10M combo: fast=({shared_10m[0]},{shared_10m[1]}) slow=({shared_10m[2]},{shared_10m[3]})")
    shared_full = {}
    for name in EXPERIMENTS:
        hk = exp_results[name]["hk"]
        tf = exp_results[name]["tf"]
        dh = dual_dirs(cs.htf[tf], f"{tf}M", cache, hk[:2], hk[2:])
        d10 = dirs10[shared_10m] if shared_10m in dirs10 else dual_dirs(cs.c10, "10M", cache, shared_10m[:2], shared_10m[2:])
        shared_full[name] = run_simulation(md_exp[name], SimConfig(d10, dh), *FULL)

    # ---------------- report ----------------
    print("\n[7/7] Writing Excel report ...")
    write_report(cs, baseline_res, exp_results, shared_10m, shared_full,
                 grid_sheets, stage1_sheets)
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {OUT_XLSX}")


# ---------------------------------------------------------------------------
def write_report(cs: CandleSet, baseline_res: Dict, exp_results: Dict,
                 shared_10m: Tuple, shared_full: Dict,
                 grid_sheets: List[pd.DataFrame], stage1_sheets: List[pd.DataFrame]) -> None:
    base_full = baseline_res["FULL"]

    # 1 Baseline
    df_base = pd.DataFrame([stats_row(f"Baseline_{p}", baseline_res[p]) for p in PERIODS])

    # 2-4 experiments
    exp_sheets = {}
    for name, r in exp_results.items():
        rows = [stats_row(f"{name}_{p}", r["per_period"][p], base_full["confirmed_total"]) for p in PERIODS]
        nw = stats_row(f"{name}_FULL_no_wait", r["no_wait"], base_full["confirmed_total"])
        df = pd.DataFrame(rows + [nw])
        hdr = pd.DataFrame({"setting": ["10M fast", "10M slow", "HTF fast", "HTF slow", "HTF timeframe"],
                            "value": [f"({r['ck'][0]},{r['ck'][1]})", f"({r['ck'][2]},{r['ck'][3]})",
                                      f"({r['hk'][0]},{r['hk'][1]})", f"({r['hk'][2]},{r['hk'][3]})",
                                      f"{r['tf']}M"]})
        exp_sheets[name] = (hdr, df)

    # 5 optimization
    df_grid = pd.concat(grid_sheets, ignore_index=True)
    df_s1 = pd.concat(stage1_sheets, ignore_index=True)

    # 6 best configurations
    bc_rows = []
    for name, r in exp_results.items():
        bc_rows.append(dict(experiment=name, mode="independent_10M",
                            st10_fast_len=r["ck"][0], st10_fast_mult=r["ck"][1],
                            st10_slow_len=r["ck"][2], st10_slow_mult=r["ck"][3],
                            htf_tf_min=r["tf"], htf_fast_len=r["hk"][0], htf_fast_mult=r["hk"][1],
                            htf_slow_len=r["hk"][2], htf_slow_mult=r["hk"][3],
                            full_confirmed=r["per_period"]["FULL"]["confirmed_total"],
                            full_conf_pct=round(r["per_period"]["FULL"]["confirmation_pct"], 2),
                            oos_confirmed=r["per_period"]["OOS"]["confirmed_total"],
                            oos_conf_pct=round(r["per_period"]["OOS"]["confirmation_pct"], 2)))
        sf = shared_full[name]
        bc_rows.append(dict(experiment=name, mode="shared_10M",
                            st10_fast_len=shared_10m[0], st10_fast_mult=shared_10m[1],
                            st10_slow_len=shared_10m[2], st10_slow_mult=shared_10m[3],
                            htf_tf_min=r["tf"], htf_fast_len=r["hk"][0], htf_fast_mult=r["hk"][1],
                            htf_slow_len=r["hk"][2], htf_slow_mult=r["hk"][3],
                            full_confirmed=sf["confirmed_total"],
                            full_conf_pct=round(sf["confirmation_pct"], 2),
                            oos_confirmed="", oos_conf_pct=""))
    df_bc = pd.DataFrame(bc_rows)

    # 7 signal comparison (FULL)
    comp_rows = [stats_row("Baseline", base_full)]
    for name, r in exp_results.items():
        comp_rows.append(stats_row(name, r["per_period"]["FULL"], base_full["confirmed_total"]))
    df_comp = pd.DataFrame(comp_rows)

    # 8/9/10/11 events
    def events_df(decision=None, side=None):
        frames = []
        e0 = pd.DataFrame([{**e, "source": "Baseline"} for e in base_full["events"]])
        frames.append(e0)
        for name, r in exp_results.items():
            frames.append(pd.DataFrame([{**e, "source": name} for e in r["per_period"]["FULL"]["events"]]))
        df = pd.concat(frames, ignore_index=True)
        if decision is not None:
            df = df[df["decision"] == decision]
        if side is not None:
            df = df[df["signal_direction"] == side]
        return df

    df_buy = events_df("EXECUTED", "BUY")
    df_sell = events_df("EXECUTED", "SELL")
    df_rej = events_df("REJECTED")

    audit_frames = []
    for name, r in exp_results.items():
        pa = pd.DataFrame([{**e, "source": name} for e in r["per_period"]["FULL"]["pending_audit"]])
        audit_frames.append(pa)
    df_audit = pd.concat(audit_frames, ignore_index=True) if audit_frames else pd.DataFrame()

    # 12 candle audit
    ca_rows = [dict(item="candles_10M", value=len(cs.c10)),
               dict(item="candles_20M", value=len(cs.c20)),
               dict(item="candles_30M", value=len(cs.htf[30])),
               dict(item="candles_45M", value=len(cs.htf[45])),
               dict(item="candles_60M", value=len(cs.htf[60])),
               dict(item="trading_days", value=len(cs.gaps)),
               dict(item="thin_days_lt_300min", value=int(cs.gaps["is_thin"].sum()))]
    df_ca = pd.DataFrame(ca_rows)
    df_thin = cs.gaps[cs.gaps["is_thin"]].reset_index()[["date", "weekday", "n_minutes"]]

    # 13 monthly performance (confirmed signal counts)
    exec_all = events_df("EXECUTED")
    if len(exec_all):
        exec_all = exec_all.copy()
        exec_all["month"] = pd.to_datetime(exec_all["confirmation_time"]).dt.to_period("M").astype(str)
        df_month = exec_all.pivot_table(index="month", columns="source", values="decision",
                                        aggfunc="count", fill_value=0).reset_index()
    else:
        df_month = pd.DataFrame()

    # 14 walk-forward
    wf_rows = []
    for name, r in exp_results.items():
        for p in ("TRAIN", "VALIDATION", "OOS"):
            wf_rows.append(stats_row(f"{name}_{p}", r["per_period"][p], base_full["confirmed_total"]))
    df_wf = pd.DataFrame(wf_rows)

    # 15 final ranking
    rank_rows = []
    cand = {"Baseline": base_full}
    cand.update({n: r["per_period"]["FULL"] for n, r in exp_results.items()})
    oos = {"Baseline": baseline_res["OOS"]}
    oos.update({n: r["per_period"]["OOS"] for n, r in exp_results.items()})
    for n in cand:
        rank_score = oos[n]["confirmation_pct"] * np.log1p(oos[n]["confirmed_total"])
        rank_rows.append(dict(config=n,
                              full_conf_pct=round(cand[n]["confirmation_pct"], 2),
                              full_confirmed=cand[n]["confirmed_total"],
                              oos_conf_pct=round(oos[n]["confirmation_pct"], 2),
                              oos_confirmed=oos[n]["confirmed_total"],
                              oos_buy_conf_pct=round(oos[n]["buy_conf_pct"], 2),
                              oos_sell_conf_pct=round(oos[n]["sell_conf_pct"], 2),
                              avg_delay_min=round(cand[n]["avg_delay_min"], 1),
                              rank_score=round(float(rank_score), 2)))
    df_rank = pd.DataFrame(rank_rows).sort_values("rank_score", ascending=False).reset_index(drop=True)
    df_rank.insert(0, "rank", df_rank.index + 1)
    exps_only = df_rank[df_rank["config"] != "Baseline"]
    best_overall = exps_only.iloc[0]["config"] if len(exps_only) else "n/a"
    best_buy = exps_only.sort_values("oos_buy_conf_pct", ascending=False).iloc[0]["config"] if len(exps_only) else "n/a"
    best_sell = exps_only.sort_values("oos_sell_conf_pct", ascending=False).iloc[0]["config"] if len(exps_only) else "n/a"
    best_confrate = exps_only.sort_values("oos_conf_pct", ascending=False).iloc[0]["config"] if len(exps_only) else "n/a"
    df_verdict = pd.DataFrame([
        dict(category="Best overall combination (OOS quality x frequency)", winner=best_overall),
        dict(category="Best BUY signal combination (OOS BUY confirmation)", winner=best_buy),
        dict(category="Best SELL signal combination (OOS SELL confirmation)", winner=best_sell),
        dict(category="Highest OOS confirmation rate", winner=best_confrate),
        dict(category="Profit factor / drawdown", winner="n/a - strategy has no exit/SL logic; signal stats only"),
        dict(category="Note", winner="Ranking uses out-of-sample confirmation rate x log(1+signals); highest win rate is NOT auto-selected"),
    ])

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl", mode="w") as w:
        df_base.to_excel(w, sheet_name="Baseline_Results", index=False)
        exp_names = {"A_10M_30M": "Experiment_A_10M_30M",
                     "B_10M_45M": "Experiment_B_10M_45M",
                     "C_10M_60M": "Experiment_C_10M_60M"}
        for name, (hdr, df) in exp_sheets.items():
            hdr.to_excel(w, sheet_name=exp_names[name], index=False, startrow=0)
            df.to_excel(w, sheet_name=exp_names[name], index=False, startrow=len(hdr) + 2)
        df_grid.to_excel(w, sheet_name="Supertrend_Optimization", index=False)
        df_s1.to_excel(w, sheet_name="Supertrend_Optimization", index=False,
                       startrow=len(df_grid) + 3)
        df_bc.to_excel(w, sheet_name="Best_Configurations", index=False)
        df_comp.to_excel(w, sheet_name="Signal_Comparison", index=False)
        df_buy.to_excel(w, sheet_name="BUY_Signals", index=False)
        df_sell.to_excel(w, sheet_name="SELL_Signals", index=False)
        df_rej.to_excel(w, sheet_name="Rejected_Signals", index=False)
        df_audit.to_excel(w, sheet_name="Pending_Signal_Audit", index=False)
        df_ca.to_excel(w, sheet_name="Candle_Audit", index=False, startrow=0)
        df_thin.to_excel(w, sheet_name="Candle_Audit", index=False, startrow=len(df_ca) + 2)
        df_month.to_excel(w, sheet_name="Monthly_Performance", index=False)
        df_wf.to_excel(w, sheet_name="Walk_Forward_Results", index=False)
        df_rank.to_excel(w, sheet_name="Final_Ranking", index=False, startrow=0)
        df_verdict.to_excel(w, sheet_name="Final_Ranking", index=False, startrow=len(df_rank) + 2)

if __name__ == "__main__":
    main()
