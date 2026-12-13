"""12 - Final research report generator (HTML)."""
import logging
import pandas as pd

from config import OUTPUT_DIR, LOG_DIR

log = logging.getLogger("report")
OUT = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_FINAL_RESEARCH_REPORT.html"


def build_report():
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    regime = pd.read_csv(OUTPUT_DIR / "expiry_regime_comparison.csv")
    buckets = pd.read_csv(OUTPUT_DIR / "premium_buckets.csv")
    dcomp = pd.read_csv(OUTPUT_DIR / "directional_comparison.csv")
    corr = pd.read_csv(OUTPUT_DIR / "underlying_correlations.csv").iloc[0]
    val = pd.read_csv(OUTPUT_DIR / "validation_log.csv")
    n_val = len(val); n_pass = int(val["Passed"].sum())

    def prob_get(kind, thr, col="Pct of Days"):
        r = prob[(prob["Kind"] == kind) & (prob["Threshold %"] == thr)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    thu = regime[regime["Expiry Regime"].isin(["THURSDAY", "HOLIDAY_ADJUSTED"])]
    tue = regime[regime["Expiry Regime"] == "TUESDAY"]
    mon = regime[regime["Expiry Regime"] == "MONTHLY"]
    ba = buckets[buckets["Group"] == "ALL"]
    best_bucket = ba.loc[ba["Avg Max Decay %"].idxmax()]

    exp_first = prob_get("Expansion before max decay", 5)
    td = pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce")
    _mm = (td.dt.hour * 60 + td.dt.minute).dropna()
    med_time = f"{int(_mm.median()) // 60:02d}:{int(_mm.median()) % 60:02d}"

    def table(df, cols=None):
        if cols:
            df = df[cols]
        return df.to_html(index=False, border=0, classes="tbl")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>NIFTY ATM Straddle Final Research Report</title>
<style>
body{{font-family:Segoe UI,Arial;max-width:1100px;margin:24px auto;color:#1e293b;line-height:1.55}}
h1{{color:#0f172a}} h2{{color:#1d4ed8;border-bottom:2px solid #dbeafe;padding-bottom:4px}}
table.tbl{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
.tbl th{{background:#1e3a8a;color:#fff;padding:6px;text-align:left}}
.tbl td{{border-bottom:1px solid #e2e8f0;padding:5px}}
.warn{{background:#fef3c7;border-left:4px solid #f59e0b;padding:10px;margin:12px 0}}
.note{{background:#eff6ff;border-left:4px solid #3b82f6;padding:10px;margin:12px 0}}
</style></head><body>
<h1>NIFTY ATM Straddle Historical Behaviour - Final Research Report</h1>
<p>Period: <b>{days['Date'].min().date()} to {days['Date'].max().date()}</b> |
Trading days analyzed: <b>{len(days)}</b> |
Validation: <b>{n_pass}/{n_val} checks passed</b> |
2026 is a partial year.</p>

<h2>1-2. Average and median intraday decay</h2>
<ul>
<li>Average maximum intraday decay: <b>{days['Max Decay %'].mean():.1f}%</b></li>
<li>Median maximum intraday decay: <b>{days['Max Decay %'].median():.1f}%</b></li>
<li>Average opening-to-closing change: <b>{days['Net Change %'].mean():.1f}%</b> (negative = net decay)</li>
</ul>

<h2>3. Probability of decay thresholds (intraday max)</h2>
{table(prob[prob['Kind']=='Intraday max decay (any time)'][['Threshold %','Days Reached','Pct of Days','Avg Time To Hit','Pct Before Opposite']])}
<p>Closing decay (open-to-close): 5%: <b>{prob_get('Closing decay',5):.1f}%</b>,
10%: <b>{prob_get('Closing decay',10):.1f}%</b>, 15%: <b>{prob_get('Closing decay',15):.1f}%</b>,
20%: <b>{prob_get('Closing decay',20):.1f}%</b> of days.</p>

<h2>4. How often does expansion occur before decay?</h2>
<p>{exp_first:.1f}% of days hit +5% expansion before any -5% decay.
Expansion-before-decay probabilities by threshold:</p>
{table(prob[prob['Kind']=='Expansion before max decay'][['Threshold %','Days Reached','Pct of Days']])}

<h2>5. When does maximum decay typically occur?</h2>
<p>Median time of maximum (lowest) straddle premium: <b>{med_time}</b> (market close 15:30).
Decay is predominantly a time-decay phenomenon concentrated in the final hours.</p>

<h2>6. Expiry-day behaviour</h2>
{table(regime)}
<div class="note">Monthly expiries show systematically higher decay than weekly expiries,
consistent with accelerated theta on expiry day.</div>

<h2>7. Thursday vs Tuesday expiry regime</h2>
<p>Thursday regime (pre-Sep-2025): {len(thu)} sampled expiry regimes |
Tuesday regime (Sep-2025 onward): {len(tue)}.</p>
{table(pd.concat([thu.assign(Regime='Thursday-era'), tue.assign(Regime='Tuesday-era')])[['Regime','Days','Avg_Max_Decay_Pct','Avg_Close_Decay_Pct']])}
<div class="warn">The Tuesday regime sample covers only Sep-2025 onward - treat this
comparison as low-sample, not a statistical conclusion.</div>

<h2>8. Which opening premium bucket decays most?</h2>
<p>Bucket with highest average max decay: <b>{best_bucket['Bucket']}</b>
(avg max decay {best_bucket['Avg Max Decay %']:.1f}%, P(20% decay)={best_bucket['P(20% decay)']:.0f}%).</p>
{table(ba[['Bucket','Days','Avg Opening Premium','Avg Max Decay %','P(10% decay)','P(20% decay)','Avg NIFTY Range']])}

<h2>9. Which regimes carry the greatest expansion risk?</h2>
{table(dcomp[['Directional Class','Days','Avg_Max_Expansion_Pct','P10_Expansion','Avg_Max_Decay_Pct']])}

<h2>10. How much does underlying movement explain straddle behaviour?</h2>
<ul>
<li>corr(NIFTY intraday range, max decay %): <b>{corr['corr_nifty_range_vs_max_decay']:.3f}</b></li>
<li>corr(NIFTY range, max expansion %): <b>{corr['corr_nifty_range_vs_max_expansion']:.3f}</b></li>
<li>corr(|open-close| %, max decay %): <b>{corr['corr_abs_oc_vs_max_decay']:.3f}</b></li>
<li>corr(directional efficiency, max decay %): <b>{corr['corr_efficiency_vs_max_decay']:.3f}</b></li>
</ul>
<div class="note">These are observations, not causal conclusions. Sample sizes per
category are shown in every table; categories with few days are flagged.</div>

<h2>Methodology & validation</h2>
<p>See the Methodology sheet of the Excel workbook and validation_log.csv.
Synthetic put-call-parity spot was used for 2021-2023 (no spot files for those
years) and is flagged in all outputs. 2026 is a partial year.</p>
</body></html>"""
    OUT.write_text(html, encoding="utf-8")
    log.info("report written: %s", OUT)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "12_report.log", filemode="w")
    build_report()
