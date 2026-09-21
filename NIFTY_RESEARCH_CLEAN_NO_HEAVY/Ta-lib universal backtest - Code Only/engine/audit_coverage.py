"""
audit_coverage — full research coverage / pruning audit (docs/10).
Reads ONLY existing artifacts (registry, coverage logs, result parquets).
No strategy re-runs. Writes final_outputs/AUDIT_COVERAGE.xlsx and prints
the summary numbers used in the final answer.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final_outputs"

reg = json.load(open(ROOT / "indicator_registry" / "master_registry.json"))
fns = reg["functions"]
act = [f for f in fns if f["status"] == "active"]
cells = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
s1cov = pd.read_csv(ROOT / "reports" / "stage1_coverage.csv")
s1b = pd.read_parquet(ROOT / "individual_results" / "s1b_merged.parquet")
s2 = pd.read_parquet(ROOT / "pair_results" / "stage2_merged.parquet")

print("=" * 70)
print("1. UNIVERSE")
print("enumerated:", reg["total_enumerated"], "active:", reg["total_active"],
      "dup:", sum(1 for f in fns if f["status"] == "duplicate"),
      "excluded:", sum(1 for f in fns if f["status"] == "excluded"))
reasons = Counter()
for f in fns:
    if f["status"] == "duplicate":
        reasons["duplicate of another library's function"] += 1
    elif f["status"] == "excluded":
        r = f.get("exclude_reason") or "unknown"
        if r.startswith("duplicate of"):
            r = "duplicate"
        if r.startswith("call failed under pandas"):
            r = "not callable in installed library version"
        reasons[r] += 1
for k, v in reasons.most_common():
    print(f"  {v:4d}  {k}")

have_cells = set(cells["name"])
no_cells = sorted(set(f["name"] for f in act) - have_cells)
print("active without stage-2 cells (failed P1 >=150 train trades gate):",
      len(no_cells), no_cells)

# ---------- per-indicator stage matrix ----------
b3 = pd.read_parquet(ROOT / "triple_results" / "beam3.parquet")
b4 = pd.read_parquet(ROOT / "four_way_results" / "beam4.parquet")
b5 = pd.read_parquet(ROOT / "five_way_results" / "beam5.parquet")
cell2name = cells.set_index("cell_id")["name"]


def beam_names(df):
    out = set()
    for r in df.itertuples():
        out.add(cell2name.get(int(r.trigger)))
        for c in json.loads(r.filters):
            out.add(cell2name.get(int(c)))
    return out


n3, n4, n5 = beam_names(b3), beam_names(b4), beam_names(b5)
s2_structs = s2[["indA", "indB"]].drop_duplicates()
in_s2 = set(s2_structs["indA"]) | set(s2_structs["indB"])
rrA = pd.read_parquet(ROOT / "rr_results" / "rrA_merged.parquet")
rr_cells = set(rrA["cell_id"])
rr_inds = set(cells[cells["cell_id"].isin(rr_cells)]["name"])

mat = []
for f in sorted(act, key=lambda x: x["name"]):
    nm = f["name"]
    cov = s1cov[s1cov["name"] == nm]
    mat.append({
        "indicator": nm, "library": f["library"],
        "stage1_configs_evaluated": int(cov["evaluated"].sum()) if len(cov) else 0,
        "stage2_eligible": nm in have_cells,
        "stage2_tested": nm in in_s2,
        "n_cells": int((cells["name"] == nm).sum()),
        "stage3_beam_member": nm in n3, "stage4_beam_member": nm in n4,
        "stage5_beam_member": nm in n5,
        "rr_exit_phase_tested": nm in rr_inds,
        "reason_if_not": "" if nm in have_cells else
        "no config passed P1 (>=150 train trades) -> no cells -> not in pair universe; still stage-1 tested",
    })
mat = pd.DataFrame(mat)
print("\nstage matrix: s2 eligible", mat["stage2_eligible"].sum(),
      "| beam3/4/5 members", len(n3), len(n4), len(n5),
      "| rr-phase indicators", len(rr_inds))

# ---------- stage-1 per-indicator actual ranges ----------
rng = []
for nm, g in s1b.groupby("name"):
    prs = {}
    for p in g["params"].dropna().unique():
        try:
            d = json.loads(p)
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    prs.setdefault(k, set()).add(v)
        except Exception:
            pass
    prng = "; ".join(f"{k}: {min(v)}-{max(v)} ({len(v)} vals)"
                     for k, v in sorted(prs.items()))
    rng.append({"indicator": nm, "param_ranges_tested": prng,
                "tfs_tested": ",".join(str(x) for x in sorted(g["tf"].unique())),
                "archetypes_tested": ",".join(sorted(g["archetype"].unique())),
                "configs_tested": int(g[["params", "tf", "archetype"]]
                                       .drop_duplicates().shape[0]),
                "backtests_rows": len(g)})
rng = pd.DataFrame(rng)
print("\nstage1: possible", int(s1cov["total_possible"].sum()),
      "axis-generated", int(s1cov["axis_configs"].sum()),
      "evaluated configs", int(s1cov["evaluated"].sum()),
      "eval rows", len(s1b),
      "| indicators:", s1b["name"].nunique(),
      "| tfs:", sorted(s1b["tf"].unique()),
      "| archetypes:", sorted(s1b["archetype"].unique()),
      "| long trades", int(s1b["long_trades"].sum()),
      "| short trades", int(s1b["short_trades"].sum()))

# ---------- stage-2 ----------
n_ind = cells["name"].nunique()
possible_pairs = n_ind * (n_ind - 1) // 2 + n_ind
tested_structs = len(s2_structs)
tested_set = set(map(tuple, s2_structs.values.tolist()))
missing = []
names = sorted(have_cells)
for i, a in enumerate(names):
    for b in names[i:]:
        if (a, b) not in tested_set and (b, a) not in tested_set:
            missing.append((a, b))
print("\nstage2: indicators", n_ind, "possible structs", possible_pairs,
      "tested", tested_structs, "missing", len(missing), missing[:10])
print("arch eval counts:", s2["arch"].value_counts().to_dict())
print("self-pair evals:", int(s2["self_pair"].sum()),
      "distinct self structures:",
      s2[s2["self_pair"]][["indA"]].drop_duplicates().shape[0])
ctf = cells.set_index("cell_id")["tf"]
s2["tfA"] = s2["cellA"].map(ctf); s2["tfB"] = s2["cellB"].map(ctf)
xt = s2[s2["tfA"] != s2["tfB"]]
print("cross-tf evals:", len(xt), "cross-tf structures:",
      xt[["indA", "indB"]].drop_duplicates().shape[0],
      "| joint evals total:", len(s2),
      "max evals per structure:", int(s2.groupby(["indA", "indB"]).size().max()))

# ---------- stages 3-5 ----------
print("\nbeam evals: s3 169,200 s4 168,300 s5 167,400 (from run logs);"
      " retained per level:", len(b3), len(b4), len(b5))

# ---------- 865 breakdown ----------
vi = pd.read_parquet(ROOT / "selection" / "intraday_validated.parquet")
vp = pd.read_parquet(ROOT / "selection" / "positional_validated.parquet")
print("\nvalidated: intraday", len(vi), "positional", len(vp))
for df, tag in ((vi, "intra"), (vp, "pos")):
    is_pair = pd.Series(False, index=df.index)
    if "arch" in df.columns:
        is_pair = is_pair | df["arch"].notna()
    if "exit_cell" in df.columns:
        is_pair = is_pair | (df["exit_cell"] >= 0)
    print(f"  {tag}: 1-indicator {int((~is_pair).sum())}, 2-indicator {int(is_pair.sum())}")

# ---------- trade-count-only failures ----------
gi = vi[(vi["full_win_rate"] >= 0.60) & (vi["val_win_rate"] >= 0.57)
        & (vi["test_win_rate"] >= 0.57) & (vi["full_profit_factor"] >= 1.3)]
gp = vp[(vp["full_win_rate"] > 0.65) & (vp["val_win_rate"] >= 0.62)
        & (vp["test_win_rate"] >= 0.62) & (vp["full_profit_factor"] >= 1.3)]
print("\nWR/PF-passing but failed ONLY trade count: intraday",
      int((gi["full_trades"] < 800).sum()), "of", len(gi),
      "| positional", int((gp["full_trades"] < 800).sum()), "of", len(gp))

# ---------- frontier ----------
fr_i = vi[["full_trades", "full_avg_points", "full_win_rate",
           "full_profit_factor"]].assign(track="intraday")
fr_p = vp[["full_trades", "full_avg_points", "full_win_rate",
           "full_profit_factor"]].assign(track="positional")
frontier = pd.concat([fr_i, fr_p])
band = frontier[(frontier["track"] == "positional")
                & (frontier["full_avg_points"] >= 100)]
print("positional candidates with avg>=100pts:", len(band),
      "| of those, trades>=800:", int((band["full_trades"] >= 800).sum()),
      "| max trades among them:", int(band["full_trades"].max()) if len(band) else 0)
ib = frontier[(frontier["track"] == "intraday")]
print("intraday avg-points distribution of >=800-trade candidates:",
      ib[ib["full_trades"] >= 800]["full_avg_points"].describe().round(2).to_dict())

# ---------- trailing universe-wide ----------
rrC = pd.read_parquet(ROOT / "rr_results" / "rrC_merged.parquet")
trows = []
for df, track in ((rrA, "intraday"), (rrC, "positional")):
    for cid, g in df.groupby("cell_id"):
        f = g[g["mode"] == "fixed"]
        t = g[g["mode"].isin(["be_trail", "trail"])]
        if len(f) and len(t):
            fb = f.loc[f["expectancy"].idxmax()]
            tb = t.loc[t["expectancy"].idxmax()]
            trows.append({"track": track, "cell_id": cid,
                          "fixed_exp": fb["expectancy"], "trail_exp": tb["expectancy"],
                          "fixed_wr": fb["win_rate"], "trail_wr": tb["win_rate"],
                          "fixed_dd": fb["max_dd"], "trail_dd": tb["max_dd"],
                          "trail_better": tb["expectancy"] > fb["expectancy"]})
trail_uni = pd.DataFrame(trows)
print("\ntrailing universe-wide:", trail_uni.groupby("track")["trail_better"]
      .agg(["sum", "count", "mean"]).to_string())

# ---------- MAVP empirical audit ----------
import talib
from engine.common import load_tf
df20 = load_tf(17)
c = df20["close"].to_numpy(dtype=float)
per = np.full(len(c), 14.0)
mavp_inv = talib.MAVP(c, per, minperiod=46, maxperiod=30, matype=0)
cmp = {}
for p in (14, 30, 46):
    ref = talib.SMA(c, timeperiod=p)
    same = np.nanmax(np.abs(mavp_inv - ref))
    cmp[f"SMA({p})"] = float(same)
print("\nMAVP(periods=const14, min=46, max=30) max abs diff vs:", cmp)

# ---------- excel ----------
with pd.ExcelWriter(OUT / "AUDIT_COVERAGE.xlsx", engine="openpyxl") as xw:
    mat.to_excel(xw, sheet_name="INDICATOR_STAGE_MATRIX", index=False)
    rng.to_excel(xw, sheet_name="STAGE1_ACTUAL_RANGES", index=False)
    frontier.to_excel(xw, sheet_name="TRADECOUNT_POINTS_FRONTIER", index=False)
    trail_uni.to_excel(xw, sheet_name="TRAILING_UNIVERSE", index=False)
    pd.DataFrame(trows and trows[:0]).to_excel  # placeholder no-op
    gi[gi["full_trades"] < 800].to_excel(
        xw, sheet_name="FAILED_ONLY_TRADECOUNT_I", index=False)
    gp[gp["full_trades"] < 800].to_excel(
        xw, sheet_name="FAILED_ONLY_TRADECOUNT_P", index=False)
    pd.read_parquet(ROOT / "selection" / "trailing_value_intraday.parquet") \
        .to_excel(xw, sheet_name="TRAILING_FINALIST_I", index=False)
    pd.read_parquet(ROOT / "selection" / "trailing_value_positional.parquet") \
        .to_excel(xw, sheet_name="TRAILING_FINALIST_P", index=False)
    pd.read_parquet(ROOT / "fixed_split" / "execution_audit.parquet") \
        .to_excel(xw, sheet_name="EXECUTION_AUDIT", index=False)
print("\nwrote", OUT / "AUDIT_COVERAGE.xlsx")
