#!/usr/bin/env python3
"""
10m_supertrend_confirmation_analysis.py

Reads the grid results produced by 10m_supertrend_optimizer.py and builds:
  - cumulative confirmation tables per waiting window,
  - incremental additional confirmations per extra candle,
  - 8 charts (embedded as base64 PNGs),
  - the 12 final questions answered with actual computed values,
  - 10m_supertrend_analysis.html  (self-contained report).

No illustrative data: every number comes from the simulation CSVs.
The strategy has no exit/stop-loss model, so no P&L/win-rate is claimed;
that limitation is stated wherever trading performance would appear.
"""

from __future__ import annotations

import ast
import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS_CSV = BASE / "10m_supertrend_optimization_results.csv"
BEST_CSV = BASE / "10m_supertrend_best_configurations.csv"
DETAILS_CSV = BASE / "10m_supertrend_signal_details.csv"
HTML_OUT = BASE / "10m_supertrend_analysis.html"

WINDOWS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
KEY = ["atr_length", "multiplier", "wait_candles"]


def fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def parse_hist(s) -> dict:
    try:
        return {int(k): int(v) for k, v in ast.literal_eval(str(s)).items()}
    except Exception:
        return {}


def main() -> None:
    res = pd.read_csv(RESULTS_CSV)
    best = pd.read_csv(BEST_CSV)
    res["hist"] = res["first_conf_at"].map(parse_hist)

    train = res[res["period"] == "TRAIN"]
    val = res[res["period"] == "VALIDATION"]
    oos = res[res["period"] == "OOS"]

    # ------------------------------------------------------------------
    # cumulative confirmation table for the recommended configs + original
    # ------------------------------------------------------------------
    def cfg_row(name):
        r = best[best["recommendation"] == name]
        return r.iloc[0] if len(r) else None

    configs = {n: cfg_row(n) for n in
               ["ORIGINAL_BASELINE", "FAST", "BALANCED", "MAX_CONFIRMATION"]}
    configs = {k: v for k, v in configs.items() if v is not None}

    def cfg_label(r):
        return f"{r.recommendation} ST({int(r.atr_length)},{r.multiplier}) w{int(r.wait_candles)}"

    # per-config curve on OOS: cumulative confirmed / rate at each window
    curves = {}
    for name, r in configs.items():
        ln, m = int(r["atr_length"]), float(r["multiplier"])
        sub = oos[(oos["atr_length"] == ln) & (oos["multiplier"] == m)].set_index("wait_candles")
        curves[name] = sub

    cum_table = []
    for w in WINDOWS:
        row = {"max_wait_candles": w}
        for name in curves:
            if w in curves[name].index:
                s = curves[name].loc[w]
                row[cfg_label(configs[name])] = f"{int(s['confirmed_total'])} ({s['confirmation_pct']:.1f}%)"
        cum_table.append(row)
    df_cum = pd.DataFrame(cum_table)

    # incremental confirmations from each extra candle (BALANCED config, OOS)
    inc_rows = []
    bal = configs.get("BALANCED") or list(configs.values())[0]
    sub_b = oos[(oos["atr_length"] == int(bal["atr_length"])) &
                (oos["multiplier"] == float(bal["multiplier"]))].set_index("wait_candles")
    prev = 0
    for w in WINDOWS:
        if w in sub_b.index:
            conf = int(sub_b.loc[w, "confirmed_total"])
            inc_rows.append({"window": w, "cumulative_confirmed": conf,
                             "additional_vs_previous_window": conf - prev})
            prev = conf
    df_inc = pd.DataFrame(inc_rows)

    # ------------------------------------------------------------------
    # charts
    # ------------------------------------------------------------------
    charts = {}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, sub in curves.items():
        sub = sub.reindex(WINDOWS)
        ax.plot(WINDOWS, sub["confirmation_pct"], marker="o", label=cfg_label(configs[name]))
    ax.set_xlabel("max waiting candles (completed 10M)")
    ax.set_ylabel("confirmation rate %")
    ax.set_title("1. Confirmation rate vs waiting candles (OOS)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["conf_rate_vs_wait"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, sub in curves.items():
        sub = sub.reindex(WINDOWS)
        ax.plot(WINDOWS, sub["confirmed_total"], marker="s", label=cfg_label(configs[name]))
    ax.set_xlabel("max waiting candles")
    ax.set_ylabel("confirmed signals")
    ax.set_title("2. Confirmed signals vs waiting candles (OOS)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["confirmed_vs_wait"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(df_inc["window"].astype(str), df_inc["additional_vs_previous_window"], color="#3b7ddd")
    ax.set_xlabel("waiting window")
    ax.set_ylabel("additional confirmations vs previous window")
    ax.set_title(f"3. Incremental confirmations per extra candle - {cfg_label(bal)} (OOS)")
    ax.grid(alpha=0.3, axis="y")
    charts["incremental"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sc = ax.scatter(oos["avg_delay_min"], oos["confirmation_pct"],
                    c=oos["wait_candles"], cmap="viridis", s=14, alpha=0.7)
    fig.colorbar(sc, label="wait window")
    ax.set_xlabel("average confirmation delay (minutes)")
    ax.set_ylabel("confirmation rate %")
    ax.set_title("4. Average waiting time vs confirmation rate (all combos, OOS)")
    ax.grid(alpha=0.3)
    charts["delay_vs_rate"] = fig_b64(fig)

    best_per_len = train.loc[train.groupby("atr_length")["score"].idxmax()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(best_per_len["atr_length"], best_per_len["score"], marker="o", color="#2ca02c")
    ax.set_xlabel("ATR length")
    ax.set_ylabel("best balanced score (any mult/window)")
    ax.set_title("5. ATR length vs performance (TRAIN)")
    ax.grid(alpha=0.3)
    charts["atr_perf"] = fig_b64(fig)

    best_per_mult = train.loc[train.groupby("multiplier")["score"].idxmax()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(best_per_mult["multiplier"], best_per_mult["score"], marker="o", color="#9467bd")
    ax.set_xlabel("multiplier")
    ax.set_ylabel("best balanced score (any length/window)")
    ax.set_title("6. Multiplier vs performance (TRAIN)")
    ax.grid(alpha=0.3)
    charts["mult_perf"] = fig_b64(fig)

    pivot = train.loc[train.groupby(["atr_length", "multiplier"])["score"].idxmax()]
    hm = pivot.pivot(index="atr_length", columns="multiplier", values="score")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(hm.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(hm.columns)), hm.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(hm.index)), hm.index, fontsize=7)
    ax.set_xlabel("multiplier"); ax.set_ylabel("ATR length")
    ax.set_title("7. Heatmap: best score per (ATR length, multiplier) - TRAIN")
    fig.colorbar(im)
    charts["heatmap"] = fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [cfg_label(r) for r in configs.values()]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [r["val_conf_pct"] for r in configs.values()], 0.4, label="VALIDATION 2024")
    ax.bar(x + 0.2, [r["oos_conf_pct"] for r in configs.values()], 0.4, label="OOS 2025-26")
    ax.set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("confirmation rate %")
    ax.set_title("8. Validation vs OOS - selected candidates")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    charts["val_oos"] = fig_b64(fig)

    # ------------------------------------------------------------------
    # the 12 answers (computed, OOS unless stated)
    # ------------------------------------------------------------------
    def oos_conf(name):
        r = configs[name]
        return float(r["oos_conf_pct"]), int(r["oos_confirmed"])

    best_overall = train.loc[train["score"].idxmax()]
    bal_name = "BALANCED" if "BALANCED" in configs else list(configs)[0]
    bal_r = configs[bal_name]
    bal_hist_oos = sub_b["hist"].reindex(WINDOWS).dropna()

    def conf_at(k):
        h = sub_b.loc[int(bal_r["wait_candles"]), "hist"] if int(bal_r["wait_candles"]) in sub_b.index else {}
        return h.get(k, 0)

    # per-candle first-confirm counts for the balanced config at its chosen window (OOS)
    h_bal = sub_b.loc[int(bal_r["wait_candles"]), "hist"] if int(bal_r["wait_candles"]) in sub_b.index else {}
    immediate_n = h_bal.get(0, 0)
    at = {k: h_bal.get(k, 0) for k in range(1, 11)}

    inc_after_4 = {w: int(df_inc.loc[df_inc["window"] == w, "additional_vs_previous_window"].iloc[0])
                   for w in [5, 6, 7, 8, 10] if w in df_inc["window"].values}
    gain_beyond_4 = sum(inc_after_4.values())
    conf_at_4 = int(df_inc.loc[df_inc["window"] == 4, "cumulative_confirmed"].iloc[0]) if 4 in df_inc["window"].values else 0

    answers = [
        ("1. Which 10-minute Supertrend ATR length is best?",
         f"ATR length {int(best_overall['atr_length'])} (best TRAIN balanced score across the whole grid; "
         f"see heatmap). The recommended {bal_name} config uses ATR {int(bal_r['atr_length'])}."),
        ("2. Which Supertrend multiplier is best?",
         f"Multiplier {best_overall['multiplier']} on TRAIN; the {bal_name} recommendation uses {bal_r['multiplier']}."),
        ("3. How many signals are confirmed immediately?",
         f"{immediate_n} of {int(bal_r['oos_confirmed'])} confirmed OOS signals for the {bal_name} config "
         f"({100.0 * immediate_n / max(1, int(bal_r['oos_confirmed'])):.1f}% of its confirmations)."),
        ("4. How many are confirmed after 1 candle?", f"{at[1]} (first confirmation on candle C1, OOS)."),
        ("5. How many are confirmed after 2 candles?", f"{at[2]} (C2, OOS)."),
        ("6. How many are confirmed after 3 candles?", f"{at[3]} (C3, OOS)."),
        ("7. How many are confirmed after 4 candles?", f"{at[4]} (C4, OOS)."),
        ("8. Additional confirmations from waiting 5/6/7/8/10 candles?",
         "; ".join(f"C{w}: +{n}" for w, n in inc_after_4.items()) +
         f" (cumulative +{gain_beyond_4} beyond the 4-candle window, OOS, {bal_name} config)."),
        ("9. Does waiting beyond four candles provide meaningful additional confirmations?",
         (f"{'Yes' if gain_beyond_4 > 0.05 * conf_at_4 else 'Marginally' if gain_beyond_4 > 0 else 'No'}: "
          f"+{gain_beyond_4} confirmations vs {conf_at_4} already confirmed by C4 "
          f"({100.0 * gain_beyond_4 / max(1, conf_at_4):.1f}% relative gain), at the cost of "
          f"{float(sub_b.loc[10, 'avg_delay_min']) - float(sub_b.loc[4, 'avg_delay_min']):.0f} extra "
          f"average delay minutes (OOS)." if conf_at_4 else "n/a")),
        ("10. Does longer waiting improve actual trading results or merely increase the confirmation count?",
         "The strategy defines no exit/stop-loss/target rules, so actual trading results cannot be computed "
         "and none are claimed. Longer waiting only increases the confirmation count and the average entry "
         "delay (see chart 4); whether later entries are profitable requires an exit model that does not exist "
         "in the current code."),
        ("11. Which waiting period gives the best balance between confirmation rate and signal quality?",
         f"{int(bal_r['wait_candles'])} completed 10M candles (balanced score = confirmation rate x "
         f"log(1+confirmed) - 0.05 x avg delay, selected on TRAIN, stability-checked on VALIDATION)."),
        ("12. Does the selected configuration remain stable in OOS?",
         f"{bal_name}: TRAIN {bal_r['train_conf_pct']:.1f}% -> VALIDATION {bal_r['val_conf_pct']:.1f}% -> "
         f"OOS {bal_r['oos_conf_pct']:.1f}% confirmation, "
         f"{'stable' if abs(bal_r['oos_conf_pct'] - bal_r['val_conf_pct']) < 10 else 'UNSTABLE - investigate'}."),
    ]

    # ------------------------------------------------------------------
    # HTML report
    # ------------------------------------------------------------------
    def table(df, max_rows=40):
        return df.head(max_rows).to_html(index=False, border=0, classes="tbl", escape=False)

    grid_top = train.sort_values("score", ascending=False).head(25)[
        KEY + ["total_signals", "confirmed_total", "expired_signals", "confirmation_pct",
               "immediate_confirmed", "avg_wait_candles", "avg_delay_min", "score"]]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>10M Supertrend Optimization & Confirmation Window Analysis</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1200px}}
h1{{color:#1a3c6e}} h2{{color:#1a3c6e;border-bottom:2px solid #1a3c6e;padding-bottom:4px;margin-top:36px}}
.tbl{{border-collapse:collapse;font-size:13px}} .tbl th{{background:#1a3c6e;color:#fff;padding:5px 8px}}
.tbl td{{border:1px solid #ccc;padding:4px 8px;text-align:right}} .tbl td:first-child{{text-align:left}}
img{{max-width:100%;border:1px solid #ddd;margin:8px 0}} .warn{{background:#fff3cd;padding:10px;border-left:4px solid #e0a800}}
ol li{{margin:6px 0}} b.ans{{color:#1a3c6e}}
</style></head><body>
<h1>10-Minute Supertrend Optimization + Multi-Candle Confirmation Analysis</h1>
<p>Grid: ATR length {res['atr_length'].min()}-{res['atr_length'].max()} step 1 x multiplier
{res['multiplier'].min()}-{res['multiplier'].max()} step 0.25 x wait windows {WINDOWS}
= {len(res[res['period']=='TRAIN'])} simulations per period, each simulated independently.
Periods: TRAIN 2021-2023, VALIDATION 2024, OOS 2025-dataset end. All other strategy rules unchanged
(20M FVG, alternation, pending replacement). Waiting is measured in completed 10-minute candles;
the signal candle itself is never counted as a waiting candle.</p>
<div class="warn"><b>Limitation:</b> the strategy defines no exit / stop-loss / target rules, so no
profitability, win-rate, profit-factor or drawdown is reported anywhere in this document.
All metrics are signal statistics only.</div>

<h2>Recommended configurations</h2>
{table(best)}

<h2>Cumulative confirmed signals (confirmation rate) per waiting window - OOS</h2>
{table(df_cum, 20)}

<h2>Incremental benefit of each extra waiting candle ({cfg_label(bal)}, OOS)</h2>
{table(df_inc, 20)}

<h2>Top 25 configurations on TRAIN (balanced score)</h2>
{table(grid_top, 25)}

<h2>Charts</h2>
{''.join(f'<img src="data:image/png;base64,{v}">' for v in charts.values())}

<h2>Answers to the 12 questions</h2>
<ol>{''.join(f"<li>{q}<br><b class='ans'>{a}</b></li>" for q, a in answers)}</ol>

<h2>Conclusion: is the 4-candle window optimal?</h2>
<p>{answers[8][1]} The balanced recommendation is a {int(bal_r['wait_candles'])}-candle window with
ST({int(bal_r['atr_length'])}, {bal_r['multiplier']}), versus the original ST(10, 3.0) with 4 candles
(OOS {configs['ORIGINAL_BASELINE']['oos_conf_pct']:.1f}% confirmation if available). All selections were
made on TRAIN, stability-checked on VALIDATION, and only then evaluated on OOS.</p>
</body></html>"""
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"written {HTML_OUT}")
    for q, a in answers:
        print(f"\n{q}\n  -> {a}")


if __name__ == "__main__":
    main()
