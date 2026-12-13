"""End-to-end 3-stage VI pipeline runner.

Stage 1: volume_imbalance_engine.VolumeImbalance (Advanced, Engulf) -> zones
Stage 2: vi_quality_filter.score_quality        -> zones_quality
Stage 3: vi_signal_engine.generate_candidates   -> signal_candidates
         vi_backtest optimization + selection    -> best config, OOS eval

Outputs under e:\\strategy testing\\XAUUSD_VI_Signal_Optimization\\
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from volume_imbalance_engine import VIConfig, VolumeImbalance
from vi_quality_filter import QualityConfig, score_quality, summarize
from vi_signal_engine import SignalConfig, generate_candidates
import vi_backtest as bt

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "OANDA_XAUUSD, 15 (1).csv")
OUT_DIR = os.path.join(BASE, "XAUUSD_VI_Signal_Optimization")

VI_ARGS = dict(vi_type="Advanced", vi_mitigation_type="Engulf")


def load_bars(path: str = DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"time": "datetime"})
    # uniform +05:30 offset -> parse keeping the offset (utc=False), consistent
    df["datetime"] = pd.to_datetime(df["datetime"], utc=False)
    df = df.sort_values("datetime").reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    return df


# PART 2: exact required columns of the final candidate DataFrame
REQUIRED_CANDIDATE_COLUMNS = [
    "zone_id", "created_bar", "vi_created_time", "direction", "vi_type",
    "vi_top", "vi_bottom", "quality_score", "quality_grade",
    "body_efficiency", "clv", "clv_dir", "rvol", "volume_expansion",
    "zone_size", "zone_size_pct", "retest_bar", "retest_time",
    "retest_dist", "f_touch", "f_enter", "f_rejection", "f_closeout",
    "rej_open", "rej_high", "rej_low", "rej_close", "rej_body_efficiency",
    "rej_clv", "rej_valid", "confirmed", "confirmation_bar", "signal_bar",
    "signal_time", "entry_price", "entry_price_filled", "gap_filled",
    "close_at_signal", "ema_fast", "ema_slow", "ema20", "ema50", "ema100",
    "ema200", "trend_20_50", "trend_50_100", "trend_50_200",
    "first_signal",
]


def build_stages(bars: pd.DataFrame, verbose: bool = False):
    """Stages 1-5 shared by the split pipeline and full-history mode:
    VI engine -> VI Price Quality Score -> candidates -> PART 2 merge +
    column validation -> PART 3 final signals (confirmed & first_signal,
    unique per zone). Returns the full tuple of stage artifacts."""
    def _v(msg):
        if verbose:
            print(msg)

    _v(f"      {len(bars)} bars  {bars['datetime'].iloc[0]} .. "
       f"{bars['datetime'].iloc[-1]}")
    engine = VolumeImbalance(VIConfig(**VI_ARGS))
    zones = engine.run(bars)
    _v(f"      {len(zones)} zones created (Advanced, Engulf)")

    zq = score_quality(zones, bars, QualityConfig())
    qstats = summarize(zq)

    cand, lifecycle = generate_candidates(zones, bars, SignalConfig())

    # PART 2 merge + column validation
    merge_cols = ["zone_id", "quality_score", "quality_grade",
                  "body_efficiency", "clv", "clv_dir", "rvol",
                  "volume_expansion", "zone_size", "zone_size_pct"]
    corrected = cand.merge(zq[merge_cols], on="zone_id", how="left",
                           validate="many_to_one")
    missing = [c for c in REQUIRED_CANDIDATE_COLUMNS if c not in corrected.columns]
    if missing:
        raise ValueError(
            f"PART 2 column check FAILED — missing columns: {missing}; "
            f"present: {sorted(corrected.columns)}")
    corrected = corrected[REQUIRED_CANDIDATE_COLUMNS + [
        c for c in corrected.columns if c not in REQUIRED_CANDIDATE_COLUMNS]]

    # PART 3: final signals = confirmed & first_signal; must be unique per zone
    final_signals = corrected[(corrected["confirmed"] == True) &  # noqa: E712
                              (corrected["first_signal"] == True)].copy()  # noqa: E712
    if not final_signals["zone_id"].is_unique:
        raise AssertionError(
            "PART 3 FAILED: zone_id not unique among final signals")
    return zones, zq, qstats, cand, lifecycle, corrected, final_signals


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[1/8] loading bars from {DATA_CSV}")
    bars = load_bars()
    i_train_end, i_val_end = bt.split_bounds(len(bars))
    n_train = i_train_end
    n_val = i_val_end - i_train_end
    n_oos = len(bars) - i_val_end

    print("[2-5/8] VI engine + quality + candidates + merge (build_stages)")
    zones, zq, qstats, cand, lifecycle, corrected, final_signals = \
        build_stages(bars, verbose=True)
    zones.to_csv(os.path.join(OUT_DIR, "zones_raw.csv"), index=False)
    zq.to_csv(os.path.join(OUT_DIR, "zones_quality.csv"), index=False)
    qstats.to_csv(os.path.join(OUT_DIR, "quality_stats.csv"), index=False)
    lifecycle.to_csv(os.path.join(OUT_DIR, "zone_lifecycle_stats.csv"),
                     index=False)
    corrected.to_csv(os.path.join(OUT_DIR, "corrected_candidates.csv"),
                     index=False)
    final_signals.to_csv(os.path.join(OUT_DIR, "final_signals.csv"),
                         index=False)
    print(f"      candidates={len(corrected)} confirmed={len(final_signals)} "
          f"unique_zones={final_signals['zone_id'].nunique()} "
          f"duplicates_removed=0 (early-stop, one per zone)")

    print("[6/8] PART 19 pre-optimizer assertions (14 checks)")
    cfg = bt.BacktestConfig()
    bt.preflight_assertions(final_signals, bars, zq, cfg)
    print("      all 14 assertions PASSED")

    print("[7/8] optimization grid + selection + split-aware OOS evaluation")
    results, ctx = bt.run_optimization(final_signals, bars, cfg)
    results.to_csv(os.path.join(OUT_DIR, "optimization_results.csv"),
                   index=False)
    best, eligible = bt.select_best(results)
    if best is None:
        print("      WARNING: no combo passed the TRAIN selection rule; "
              "falling back to best validation expectancy with >=30 train trades")
        sub = results[results["train_total_trades"] >= 30].copy()
        sub = sub.sort_values(["val_expectancy_r", "val_profit_factor"],
                              ascending=False)
        best = sub.iloc[0] if len(sub) else results.sort_values(
            "val_expectancy_r", ascending=False).iloc[0]
    chosen = {k: best[k] for k in
              ("vi_type", "quality", "body_eff", "trend", "retest",
               "sl_mode", "rr")}
    print(f"      chosen config: {chosen}")

    summary = bt.evaluate_chosen(ctx["master"], ctx["blocks"], best,
                                 ctx["i_train_end"], ctx["i_val_end"], cfg)

    # chosen-config trades (split-aware), split CSVs, exclusion counts
    master = ctx["master"]
    sel = (
        np.isin(master["vi_type"], list(bt.VI_TYPE_SETS[chosen["vi_type"]]))
        & (master["quality_score"] >= chosen["quality"])
        & (master["rej_body_efficiency"] >= chosen["body_eff"])
        & bt._retest_mask(master, chosen["retest"], cfg)
    )
    if chosen["trend"] != "OFF":
        sel &= master[f"trend_{chosen['trend']}"].to_numpy(dtype=bool)
    sig_best = master.loc[sel].copy()
    tcfg = bt.BacktestConfig(sl_mode=chosen["sl_mode"], rr=float(chosen["rr"]),
                             max_risk_pct=cfg.max_risk_pct,
                             rej_clv_long_min=cfg.rej_clv_long_min,
                             rej_clv_short_max=cfg.rej_clv_short_max)
    trades = bt.simulate_trades(sig_best, bars, tcfg)
    sb = trades["signal_bar"].to_numpy()
    trades["split"] = np.where(sb < ctx["i_train_end"], "TRAIN",
                               np.where(sb < ctx["i_val_end"], "VAL", "OOS"))
    split_files = {"TRAIN": "trades_train.csv", "VAL": "trades_validation.csv",
                   "OOS": "trades_oos.csv"}
    excl_counts = {}
    for sp, fname in split_files.items():
        part = trades[trades["split"] == sp]
        part.to_csv(os.path.join(OUT_DIR, fname), index=False)
        excl_counts[sp] = {
            "SPLIT_END": int((part["trade_status"] == "SPLIT_END").sum()),
            "INVALID_SL": int((part["trade_status"] == "INVALID_SL").sum()),
            "RISK_TOO_LARGE": int((part["trade_status"] == "RISK_TOO_LARGE").sum()),
            "gap_fills": int(part["gap_filled"].sum()),
        }
    metrics = bt.compute_metrics(trades)

    print("[8/8] sensitivity + final_strategy_report + report + xlsx")
    sens = bt.sensitivity_analysis(ctx["master"], ctx["blocks"], best,
                                   ctx["is_val"], cfg)
    sens.to_csv(os.path.join(OUT_DIR, "sensitivity_results.csv"), index=False)

    oos_row = summary.loc[summary["split"] == "OOS"].iloc[0]
    rule = bt.SELECTION_RULE
    oos_pass = bool(
        oos_row["trades"] >= rule["min_trades"]
        and oos_row["win_rate"] >= rule["min_win_rate"]
        and oos_row["avg_rr_realized"] >= rule["min_avg_rr"]
        and oos_row["profit_factor"] >= rule["min_profit_factor"]
        and oos_row["expectancy_r"] > 0)

    write_strategy_report_csv(chosen, summary, metrics, oos_pass, sens,
                              trades, excl_counts, OUT_DIR)
    write_report(bars, zones, qstats, cand, lifecycle, chosen, summary,
                 metrics, oos_pass, sens, results, eligible, trades,
                 excl_counts, OUT_DIR, n_train, n_val, n_oos)

    # Excel workbook (openpyxl confirmed available)
    try:
        import openpyxl  # noqa: F401
        xlsx = os.path.join(OUT_DIR, "XAUUSD_VI_Signal_Optimization.xlsx")
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            qstats.to_excel(xw, sheet_name="quality_stats", index=False)
            lifecycle.to_excel(xw, sheet_name="lifecycle", index=False)
            summary.to_excel(xw, sheet_name="best_split_summary", index=False)
            sens.to_excel(xw, sheet_name="sensitivity", index=False)
            pd.DataFrame([chosen]).to_excel(xw, sheet_name="best_config",
                                            index=False)
            top = (results.sort_values("val_expectancy_r", ascending=False)
                   .head(10000))
            top.to_excel(xw, sheet_name="optimization_top10k", index=False)
        print(f"      Excel workbook written: {xlsx}")
    except ImportError:
        print("      openpyxl not available -- Excel skipped (CSVs complete)")

    # PART 20: exact summary block
    print("\n==================== SUMMARY ====================")
    print(f"DATA: total_bars={len(bars)} | TRAIN={n_train} VAL={n_val} "
          f"OOS={n_oos} | volume=NO")
    print(f"VI: zones={len(zones)} | T1={int((zones['vi_type']=='Type1').sum())} "
          f"T2={int((zones['vi_type']=='Type2').sum())} "
          f"T3={int((zones['vi_type']=='Type3').sum())} | "
          f"bullish={int((zones['direction']=='bullish').sum())} "
          f"bearish={int((zones['direction']=='bearish').sum())}")
    print(f"SIGNALS: candidates={len(corrected)} confirmed={len(final_signals)} "
          f"unique_zones={final_signals['zone_id'].nunique()} "
          f"duplicates_removed=0 (early-stop)")
    for sp in ("TRAIN", "VAL", "OOS"):
        row = summary.loc[summary["split"] == sp].iloc[0]
        ex = excl_counts[sp]
        print(f"------------------------- {sp} -------------------------")
        print(f"trades={int(row['trades'])} win_rate={row['win_rate']:.3f} "
              f"avg_winner={row['avg_winner_r']:.3f}R "
              f"avg_loser={row['avg_loser_r']:.3f}R "
              f"realized_RR={row['avg_rr_realized']:.3f} "
              f"expectancy={row['expectancy_r']:+.3f}R "
              f"PF={row['profit_factor']:.2f} "
              f"maxDD={row['max_drawdown_r']:.2f}R netR={row['net_r']:+.2f}")
        print(f"(excluded: SPLIT_END={ex['SPLIT_END']} "
              f"INVALID_SL={ex['INVALID_SL']} "
              f"RISK_TOO_LARGE={ex['RISK_TOO_LARGE']} "
              f"gap_fills={ex['gap_fills']})")
    print(f"chosen_config={chosen}")
    print(f"OOS selection rule passed: {oos_pass}")
    print(f"DONE in {time.time() - t0:.1f}s. Outputs in {OUT_DIR}")


def write_strategy_report_csv(chosen, summary, metrics, oos_pass, sens,
                              trades, excl_counts, out_dir):
    """final_strategy_report.csv — key/value summary of the final strategy."""
    rows = []
    for k, v in chosen.items():
        rows.append({"section": "config", "key": k, "value": v})
    for _, r in summary.iterrows():
        for k in ("signals", "trades", "win_rate", "avg_winner_r",
                  "avg_loser_r", "avg_rr_realized", "expectancy_r",
                  "profit_factor", "net_r", "net_pct", "max_drawdown_r",
                  "sharpe_per_trade"):
            rows.append({"section": f"metrics_{r['split']}", "key": k,
                         "value": r[k]})
    for k, v in metrics.items():
        rows.append({"section": "metrics_all_resolved", "key": k, "value": v})
    for sp, d in excl_counts.items():
        for k, v in d.items():
            rows.append({"section": f"excluded_{sp}", "key": k, "value": v})
    rows.append({"section": "verdict", "key": "oos_selection_rule_passed",
                 "value": oos_pass})
    rows.append({"section": "volume", "key": "volume_available", "value": "NO"})
    rows.append({"section": "volume", "key": "rvol_used_in_grid",
                 "value": "NO (removed: dataset has no volume)"})
    rows.append({"section": "volume", "key": "warning",
                 "value": "Volume-based filtering is disabled because the "
                          "input dataset contains no volume."})
    rows.append({"section": "zones", "key": "unique_zones_traded",
                 "value": int(trades["zone_id"].nunique())})
    rows.append({"section": "backtest_type",
                 "key": "label",
                 "value": "SIGNAL QUALITY BACKTEST -- NOT PORTFOLIO SIMULATION"})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "final_strategy_report.csv"),
                              index=False)


def write_report(bars, zones, qstats, cand, lifecycle, chosen, summary,
                 metrics, oos_pass, sens, results, eligible, trades,
                 excl_counts, out_dir, n_train, n_val, n_oos):
    def stat(name):
        row = qstats.loc[qstats["stat"] == name, "value"]
        return row.iloc[0] if len(row) else "n/a"

    def lc(name):
        row = lifecycle.loc[lifecycle["stat"] == name, "value"]
        return row.iloc[0] if len(row) else "n/a"

    oos = summary.loc[summary["split"] == "OOS"].iloc[0]
    train = summary.loc[summary["split"] == "TRAIN"].iloc[0]
    val = summary.loc[summary["split"] == "VAL"].iloc[0]
    n_split_end = sum(d["SPLIT_END"] for d in excl_counts.values())
    verdicts = {dim: g.loc[g["chosen"], "verdict"].iloc[0]
                for dim, g in sens.groupby("dimension")
                if g["chosen"].any()}

    rep = []
    rep.append("# XAUUSD 15m Volume Imbalance — Signal Optimization Report\n")
    rep.append("**SIGNAL QUALITY BACKTEST — NOT PORTFOLIO SIMULATION.** "
               "Overlapping trades allowed; net R is not a portfolio return.\n")
    rep.append("## 1. Overview\n"
               "3-stage quant pipeline: Pine v6-parity Volume Imbalance engine "
               "(Advanced, Engulf mitigation) -> VI Price Quality Score (OHLC-"
               "based, no volume) -> retest/confirmation signal engine -> "
               "split-aware trade simulation and train/validation/OOS "
               "optimization (50/25/25 chronological).\n")
    rep.append("## 2. Data\n"
               f"- {len(bars)} x 15m bars, {bars['datetime'].iloc[0]} .. "
               f"{bars['datetime'].iloc[-1]} (OANDA XAUUSD)\n"
               f"- Split by bar index: TRAIN {n_train} / VAL {n_val} / "
               f"OOS {n_oos} bars.\n"
               "- Columns: OHLC only. **Volume availability: NO — there is no "
               "volume data anywhere in this dataset.**\n")
    rep.append("## 3. Volume neutralization & RVOL\n"
               "- WARNING: **Volume-based filtering is disabled because the "
               "input dataset contains no volume.**\n"
               "- `rvol` and `volume_expansion` are emitted as 1.0 (neutral); "
               "`volume_score` is NaN and excluded from the VI Price Quality "
               "Score (weights renormalized: candle 25 / efficiency 20 / "
               "clv 15 / zone 40).\n"
               "- **Was RVOL used? NO.** The RVOL dimension was removed from "
               "the optimization grid entirely (it cannot affect selection).\n")
    rep.append("## 4. Zone detection results\n"
               f"- Total zones: {len(zones)} "
               f"(bullish {stat('zones_bullish')}, bearish {stat('zones_bearish')})\n"
               f"- Type1 {stat('zones_Type1')} / Type2 {stat('zones_Type2')} / "
               f"Type3 {stat('zones_Type3')}\n")
    rep.append("## 5. VI Price Quality Score distribution (OHLC-based)\n"
               f"- Grades: A+ {stat('zones_grade_A+')} / A {stat('zones_grade_A')} / "
               f"B {stat('zones_grade_B')} / NO TRADE {stat('zones_grade_NO_TRADE')}\n"
               f"- Mean {float(stat('mean_quality_score')):.1f}, "
               f"median {float(stat('median_quality_score')):.1f}\n")
    rep.append("## 6. Signal lifecycle\n"
               f"- Retest events recorded: {len(cand)}; confirmed signals "
               f"(first per zone, early-stop): {int(cand['confirmed'].sum())}\n"
               f"- Zones never retested: {lc('never_retested')} / retested but "
               f"failed: {lc('retested_failed')} / candidate never confirmed: "
               f"{lc('candidate_never_confirmed')} / confirmed: "
               f"{lc('zones_confirmed')}\n")
    rep.append("## 7. Optimization design\n"
               f"- Grid: {len(results)} combos (vi_type x quality x body_eff x "
               "trend x retest_mode x sl_mode x rr); RVOL absent.\n"
               f"- TRAIN gate: >= {bt.SELECTION_RULE['min_trades']} trades, "
               f"win_rate >= {bt.SELECTION_RULE['min_win_rate']:.0%}, realized "
               f"avg RR >= {bt.SELECTION_RULE['min_avg_rr']}, PF >= "
               f"{bt.SELECTION_RULE['min_profit_factor']}, expectancy > 0; "
               f"combos passing: {len(eligible)}\n"
               "- Ranked on VALIDATION (expectancy -> PF -> maxDD -> trades); "
               "OOS evaluated once, never for selection.\n"
               "- Split-aware simulation: a trade may only use bars inside its "
               "own split; unresolved at the boundary -> SPLIT_END and "
               f"excluded from metrics ({n_split_end} such trades). "
               "Sharpe is per-trade, not annualized.\n")
    rep.append("## 8. Best configuration (all params)\n"
               f"```\n{chosen}\n```\n")
    rep.append("## 9. TRAIN performance (chosen config)\n"
               f"```\n{train.to_string()}\n```\n")
    rep.append("## 10. VALIDATION performance (chosen config)\n"
               f"```\n{val.to_string()}\n```\n")
    rep.append("## 11. OOS performance (chosen config — the only trustworthy "
               "numbers)\n"
               f"```\n{oos.to_string()}\n```\n")
    rep.append("## 12. Selection-rule verdict\n"
               f"- OOS passed full selection rule: **{oos_pass}**\n"
               f"- Unique zones traded (chosen config): "
               f"{trades['zone_id'].nunique()}\n"
               f"- Unresolved split-boundary trades excluded: {n_split_end} "
               "(SPLIT_END); INVALID_SL / RISK_TOO_LARGE also excluded, see "
               "final_strategy_report.csv.\n")
    rep.append("## 13. Parameter sensitivity & robust-vs-overfit verdict\n"
               "Per-dimension neighbors' VAL expectancy in "
               "`sensitivity_results.csv`. Verdicts:\n")
    for dim, v in verdicts.items():
        rep.append(f"- {dim}: **{v}**")
    rep.append("\n## Final trading rule (plain English)\n"
               f"1. Detect {chosen['vi_type']} volume-imbalance zones "
               "(Advanced mode, Engulf mitigation).\n"
               f"2. Keep zones with VI Price Quality Score >= {chosen['quality']} "
               f"and rejection-candle body efficiency >= {chosen['body_eff']}"
               + (f", with directional rejection CLV cut "
                  f"(long >= {tcfg.rej_clv_long_min} / short <= "
                  f"{tcfg.rej_clv_short_max})" if chosen['retest'] == "rejection"
                  else "") + ".\n"
               f"3. Wait for a retest of the zone (mode: {chosen['retest']}).\n"
               f"4. {'Apply trend filter ' + str(chosen['trend']) + '.' if chosen['trend'] != 'OFF' else 'No trend filter.'}\n"
               "5. Enter on the NEXT bar only if it reaches the rejection "
               "candle's high (long) / low (short); gap-throughs fill at the "
               "open.\n"
               f"6. Stop: {chosen['sl_mode']} variant; target: {chosen['rr']}x "
               "risk; time-exit after 96 bars. One trade per zone.\n")
    rep.append("## Pseudocode\n"
               "```\n"
               "zones = detect_vi_zones(Advanced, Engulf)          # Pine parity\n"
               "score each zone's creation candle (VI Price Quality Score)\n"
               "for each zone z (scan stops at first confirmed signal):\n"
               "    for t = created+1 .. min(created+96, mitigation):\n"
               "        if retest event: record 4 mode flags + candle metrics\n"
               "        if t+1 reaches rejection high/low (or gaps through):\n"
               "            signal(entry=level or gap open); STOP scanning z\n"
               "filter signals: vi_type, quality>=q, body_eff>=b (+rej CLV),\n"
               "                 trend, retest mode\n"
               "simulate per split: SL per sl_mode, TP = entry +/- rr*risk,\n"
               "    tie -> loss, time exit at 96 bars, never cross split;\n"
               "    SPLIT_END / INVALID_SL / RISK_TOO_LARGE excluded\n"
               "select on TRAIN gate, rank on VAL, evaluate once on OOS\n"
               "```\n")
    rep.append("## Honest caveats\n"
               "- SIGNAL QUALITY BACKTEST — NOT PORTFOLIO SIMULATION: trades "
               "may overlap; net R != real portfolio return.\n"
               "- Volume information is unavailable; the quality score uses "
               "candle geometry only.\n"
               "- Train/validation numbers come from grid selection on those "
               "periods; only OOS is an honest forward estimate.\n")

    with open(os.path.join(out_dir, "final_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep))


if __name__ == "__main__":
    main()
