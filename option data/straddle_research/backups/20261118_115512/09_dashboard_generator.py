"""09 - Interactive offline HTML dashboard (Plotly, self-contained)."""
import json
import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR

log = logging.getLogger("dashboard")

DASH = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_RESEARCH_DASHBOARD.html"


def fig_to_div(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_dashboard(max_explorer_days=None):
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    dwd = pd.read_csv(OUTPUT_DIR / "daily_with_directional.csv", parse_dates=["Date"])
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    tb = pd.read_csv(OUTPUT_DIR / "time_based_long.csv", parse_dates=["Date"])
    buckets = pd.read_csv(OUTPUT_DIR / "premium_buckets.csv")
    regime = pd.read_csv(OUTPUT_DIR / "expiry_regime_comparison.csv")
    yearly = days.groupby("Year").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100)).reset_index()

    divs = {}

    # 1. Executive overview
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Max Decay % Distribution", "Net Change % Distribution",
        "Opening Premium by Year", "Max Decay % by Year"))
    fig.add_trace(go.Histogram(x=days["Max Decay %"], nbinsx=60), 1, 1)
    fig.add_trace(go.Histogram(x=days["Net Change %"], nbinsx=60), 1, 2)
    fig.add_trace(go.Box(x=days["Year"], y=days["Opening Straddle"]), 2, 1)
    fig.add_trace(go.Box(x=days["Year"], y=days["Max Decay %"]), 2, 2)
    fig.update_layout(height=700, showlegend=False)
    divs["overview"] = fig_to_div(fig)

    # 2. Daily behaviour scatter
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days["Date"], y=days["Max Decay %"], mode="markers",
                             name="Max decay %", opacity=0.5))
    fig.add_trace(go.Scatter(x=days["Date"], y=days["Max Expansion %"], mode="markers",
                             name="Max expansion %", opacity=0.5))
    fig.update_layout(title="Daily Max Decay / Expansion %", height=450)
    divs["daily"] = fig_to_div(fig)

    # 3. Intraday decay curve (avg % from open by minute)
    curves = {}
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        s = pd.read_parquet(p)
        o = s["open"].iloc[0]
        r = (s["close"] / o - 1) * 100
        for t, v in r.items():
            curves.setdefault(t, []).append(v)
    tser = pd.Series({t: np.mean(v) for t, v in curves.items()}).sort_index()
    fig = go.Figure(go.Scatter(x=tser.index, y=tser.values, mode="lines",
                               name="Avg % from open"))
    fig.update_layout(title="Average Intraday Straddle Decay Curve (all days)",
                      height=450)
    divs["decay_curve"] = fig_to_div(fig)

    # 4. Fixed vs rolling (avg decay difference on sample of days)
    diffs = []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet"))[:400]:
        date = p.stem[15:]
        rp = CACHE_DIR / f"straddle_roll_{date}.parquet"
        if not rp.exists():
            continue
        f = pd.read_parquet(p)["close"]
        r = pd.read_parquet(rp)["close"]
        diffs.append(((r / f - 1) * 100).mean())
    fig = go.Figure(go.Histogram(x=diffs, nbinsx=50,
                                 name="Avg rolling-vs-fixed premium diff %"))
    fig.update_layout(title="Rolling ATM vs Fixed ATM (avg premium difference % per day)",
                      height=420)
    divs["fixed_vs_roll"] = fig_to_div(fig)

    # 5. Expiry regime comparison
    fig = go.Figure()
    fig.add_trace(go.Bar(x=regime["Expiry Regime"], y=regime["Avg_Max_Decay_Pct"],
                         name="Avg max decay %"))
    fig.add_trace(go.Bar(x=regime["Expiry Regime"], y=-regime["Avg_Close_Decay_Pct"],
                         name="Avg close decay %"))
    fig.update_layout(title="Expiry Regime Comparison", barmode="group", height=420)
    divs["expiry"] = fig_to_div(fig)

    # 6. Probability curves
    fig = go.Figure()
    for kind, g in prob[prob["Kind"].str.contains("decay", case=False)].groupby("Kind"):
        fig.add_trace(go.Scatter(x=g["Threshold %"], y=g["Pct of Days"],
                                 mode="lines+markers", name=kind))
    fig.update_layout(title="Decay Probability Curves", height=420)
    divs["decay_prob"] = fig_to_div(fig)

    fig = go.Figure()
    for kind, g in prob[prob["Kind"].str.contains("expansion", case=False)].groupby("Kind"):
        fig.add_trace(go.Scatter(x=g["Threshold %"], y=g["Pct of Days"],
                                 mode="lines+markers", name=kind))
    fig.update_layout(title="Expansion Probability Curves", height=420)
    divs["exp_prob"] = fig_to_div(fig)

    # 7. Time of max decay
    tm = pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.hour * 60 + \
         pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.minute
    fig = go.Figure(go.Histogram(x=tm.dropna(), nbinsx=38,
                                 name="Time of Max Decay (minutes from midnight)"))
    fig.update_layout(title="Time of Maximum Decay", height=420)
    divs["time_decay"] = fig_to_div(fig)

    # 8. Buckets
    fig = go.Figure()
    ba = buckets[buckets["Group"] == "ALL"]
    fig.add_trace(go.Bar(x=ba["Bucket"], y=ba["Avg Max Decay %"], name="Avg max decay %"))
    fig.add_trace(go.Bar(x=ba["Bucket"], y=ba["P(20% decay)"], name="P(20% decay)"))
    fig.update_layout(title="Opening Premium Buckets (all days)", barmode="group", height=450)
    divs["buckets"] = fig_to_div(fig)

    # 9. Directional
    dcomp = pd.read_csv(OUTPUT_DIR / "directional_comparison.csv")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dcomp["Directional Class"], y=dcomp["Avg_Max_Decay_Pct"],
                         name="Avg max decay %"))
    fig.add_trace(go.Bar(x=dcomp["Directional Class"], y=dcomp["Avg_Max_Expansion_Pct"],
                         name="Avg max expansion %"))
    fig.update_layout(title="Directional vs Non-Directional", barmode="group", height=420)
    divs["directional"] = fig_to_div(fig)

    # 10. Yearly / weekday
    fig = make_subplots(rows=1, cols=2, subplot_titles=("By Year", "By Weekday"))
    fig.add_trace(go.Bar(x=yearly["Year"], y=yearly["Avg_Max_Decay_Pct"]), 1, 1)
    wd = days.groupby("Weekday")["Max Decay %"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    fig.add_trace(go.Bar(x=wd.index, y=wd.values), 1, 2)
    fig.update_layout(height=420, showlegend=False)
    divs["yearly"] = fig_to_div(fig)

    # ---- Day explorer data ----
    explorer = {}
    plist = sorted(CACHE_DIR.glob("straddle_fixed_*.parquet"))
    if max_explorer_days:
        plist = plist[:: max(1, len(plist) // max_explorer_days)]
    for p in plist:
        date = p.stem[15:]
        s = pd.read_parquet(p)
        o = s["open"].iloc[0]
        rec = {
            "time": list(s.index),
            "open": s["open"].round(2).tolist(),
            "high": s["high"].round(2).tolist(),
            "low": s["low"].round(2).tolist(),
            "close": s["close"].round(2).tolist(),
            "spot": s["spot"].round(2).tolist(),
            "pct": ((s["close"] / o - 1) * 100).round(2).tolist(),
            "strike": int(s["strike"].iloc[0]),
        }
        ce_p = CACHE_DIR / f"day_{date}.parquet"
        d0 = dwd[dwd["Date"] == pd.Timestamp(date)]
        rec["meta"] = {
            "expiry": str(d0["Nearest Expiry"].iloc[0])[:10] if len(d0) else "",
            "is_expiry": bool(d0["Is Expiry Day"].iloc[0]) if len(d0) else None,
            "opening": round(float(o), 2),
        }
        explorer[date] = rec
    # CE/PE component series for explorer
    for p in sorted(CACHE_DIR.glob("day_*.parquet")):
        date = p.stem[4:]
        if date not in explorer:
            continue
        df = pd.read_parquet(p)
        k = explorer[date]["strike"]
        exp = df["expiry"].min()
        df = df[(df["expiry"] == exp) & (df["strike"] == k)]
        ce = df[df.otype == "CE"].set_index("time")["close"]
        pe = df[df.otype == "PE"].set_index("time")["close"]
        t = explorer[date]["time"]
        explorer[date]["ce"] = ce.reindex(t).round(2).tolist()
        explorer[date]["pe"] = pe.reindex(t).round(2).tolist()

    filters = {
        "dates": sorted(explorer.keys()),
        "years": sorted(days["Year"].unique().tolist()),
        "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        "regimes": sorted(days["Expiry Regime"].unique().tolist()),
    }

    html = TEMPLATE
    html = html.replace("/*PLOTLY_JS*/", get_plotlyjs())
    for k, v in divs.items():
        html = html.replace(f"<!--DIV:{k}-->", v)
    html = html.replace("/*EXPLORER_DATA*/", json.dumps(explorer))
    html = html.replace("/*FILTERS*/", json.dumps(filters))
    DASH.write_text(html, encoding="utf-8")
    log.info("dashboard written: %s (%d explorer days)", DASH, len(explorer))


TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NIFTY ATM Straddle Research Dashboard</title>
<style>
body{font-family:Segoe UI,Arial;margin:0;background:#0f172a;color:#e2e8f0}
header{padding:18px 28px;background:#1e293b}
nav{position:sticky;top:0;background:#1e293b;z-index:9;padding:8px 20px;display:flex;gap:14px;flex-wrap:wrap}
nav a{color:#93c5fd;text-decoration:none;font-size:13px}
section{padding:20px 28px;border-top:1px solid #334155}
h2{color:#93c5fd}
select,button{background:#334155;color:#e2e8f0;border:1px solid #475569;padding:6px 10px;border-radius:4px}
.kpi{display:inline-block;background:#1e293b;padding:14px 20px;margin:6px;border-radius:8px}
.kpi b{font-size:22px;color:#4ade80}
</style></head><body>
<header><h1>NIFTY ATM Straddle Historical Research Dashboard</h1>
<div>2021-2026 | 1-minute GFDL data | Fixed & Rolling ATM straddles</div></header>
<nav>
<a href="#overview">Overview</a><a href="#daily">Daily</a><a href="#decay">Decay</a>
<a href="#fixedroll">Fixed vs Rolling</a><a href="#expiry">Expiry</a>
<a href="#probs">Probabilities</a><a href="#timedecay">Time of Max Decay</a>
<a href="#buckets">Buckets</a><a href="#directional">Directional</a>
<a href="#yearly">Yearly/Weekday</a><a href="#explorer">Day Explorer</a>
</nav>
<section id="overview"><h2>Executive Overview</h2><!--DIV:overview--></section>
<section id="daily"><h2>Historical Daily Straddle Behaviour</h2><!--DIV:daily--></section>
<section id="decay"><h2>Intraday Straddle Decay Curve</h2><!--DIV:decay_curve--></section>
<section id="fixedroll"><h2>Fixed ATM vs Rolling ATM</h2><!--DIV:fixed_vs_roll--></section>
<section id="expiry"><h2>Expiry Day Behaviour</h2><!--DIV:expiry--></section>
<section id="probs"><h2>Decay / Expansion Probability Curves</h2>
<h3>Decay</h3><!--DIV:decay_prob--><h3>Expansion</h3><!--DIV:exp_prob--></section>
<section id="timedecay"><h2>Time of Maximum Decay</h2><!--DIV:time_decay--></section>
<section id="buckets"><h2>Opening Premium Analysis</h2><!--DIV:buckets--></section>
<section id="directional"><h2>Directional vs Non-Directional</h2><!--DIV:directional--></section>
<section id="yearly"><h2>Yearly & Weekday Comparison</h2><!--DIV:yearly--></section>
<section id="explorer"><h2>Individual Trading Day Explorer</h2>
<div id="kpis"></div>
<p><select id="daySel" onchange="renderDay()"></select></p>
<div id="chart"></div>
<script>
const EXPLORER = /*EXPLORER_DATA*/;
const FILTERS = /*FILTERS*/;
const sel = document.getElementById('daySel');
FILTERS.dates.forEach(d=>{const o=document.createElement('option');o.value=d;o.textContent=d;sel.appendChild(o);});
function renderDay(){
  const d = sel.value, r = EXPLORER[d]; if(!r) return;
  document.getElementById('kpis').innerHTML =
    `<span class=kpi>Opening <b>${r.meta.opening}</b></span>`+
    `<span class=kpi>Strike <b>${r.strike}</b></span>`+
    `<span class=kpi>Nearest Expiry <b>${r.meta.expiry}</b></span>`+
    `<span class=kpi>Expiry Day <b>${r.meta.is_expiry}</b></span>`;
  const trace=(ys,name)=>{let a=[],b=[];ys.forEach((v,i)=>{if(v!==null&&v!==undefined){a.push(r.time[i]);b.push(v);}});return {x:a,y:b,name};};
  const data=[
    {x:r.time,y:r.spot,name:'NIFTY spot',yaxis:'y2',type:'scatter',mode:'lines',line:{color:'#94a3b8'}},
    trace(r.ce,'ATM CE'),trace(r.pe,'ATM PE'),trace(r.close,'Straddle'),
    trace(r.pct,'% from open'),
  ];
  data[3].line={width:3}; data[4].yaxis='y3';
  Plotly.react('chart',data,{height:650,
    yaxis:{title:'Premium'},
    yaxis2:{title:'NIFTY',overlaying:'y',side:'right',showgrid:false},
    yaxis3:{title:'%',overlaying:'y',side:'right',position:0.95,showgrid:false},
    margin:{r:80}});
}
sel.value = FILTERS.dates[Math.floor(FILTERS.dates.length/2)];
renderDay();
</script></section>
<script>/*PLOTLY_JS*/</script>
</body></html>"""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "09_dash.log", filemode="w")
    build_dashboard()
