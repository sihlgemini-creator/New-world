"""
select800 — final selection under the file-12 hard benchmark.

Gates (full period unless noted):
  intraday   : >= 800 completed trades, win_rate >= 0.60
  positional : >= 800 completed trades, win_rate > 0.65,
               realized avg points target band 100-300, max hold 4 days

For every shortlisted candidate (train-screen buffer):
  full / train / val / test metrics, monthly trade-frequency distribution,
  holding stats, execution perturbations (+1m delay, SL/TP +/-20%),
  Monte-Carlo DD, trailing incremental-value comparison.
TOP 20 per track (max 4 per indicator family for diversity, documented),
then frozen-param rolling walk-forward (504d/126d, 7 windows) for the
TOP 20, and re-optimization WF for the #1 winners.

Outputs to selection/.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import (ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                           load_1m)
from engine.metrics import metrics
from engine.sim import simulate_intraday_ex, simulate_positional_ex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "selection"
OUT.mkdir(exist_ok=True)
CELLS = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
CELL_IDX = CELLS.set_index("cell_id")
MAX_HOLD_4D = 1500

D = load_1m()
EMPTY_I = np.empty(0, np.int64)
EMPTY_D = np.empty(0, np.int8)


def load_stream(cid):
    z = np.load(ROOT / "signal_store" / f"cell_{cid}.npz")
    return z["idx"], z["dir"], z["sl"]


def combine_and(a, b):
    ia, da, sa = a
    ib, db, sb = b
    common, iax, ibx = np.intersect1d(ia, ib, return_indices=True)
    if len(common) == 0:
        return None
    d = da[iax]
    same = d == db[ibx]
    if not same.any():
        return None
    return common[same], d[same], np.minimum(sa[iax][same], sb[ibx][same])


def combine_filt(filt, trig):
    fi, fd, fs = filt
    ti, td, ts = trig
    if len(fi) == 0 or len(ti) == 0:
        return None
    pos = np.searchsorted(fi, ti, side="right") - 1
    ok = pos >= 0
    if not ok.any():
        return None
    last_dir = np.zeros(len(ti), np.int8)
    last_dir[ok] = fd[pos[ok]]
    m = ok & (last_dir == td)
    if not m.any():
        return None
    return ti[m], td[m], ts[m]


def cand_stream(row):
    """Rebuild entry/exit streams for a candidate row."""
    if row.get("arch") and not pd.isna(row.get("arch")):
        A, B = load_stream(int(row["cell_id"])), load_stream(int(row["cell_b"]))
        out = {"and": combine_and(A, B), "filt_ab": combine_filt(A, B),
               "filt_ba": combine_filt(B, A)}[row["arch"]]
        return out, None
    entry = load_stream(int(row["cell_id"]))
    xcell = row.get("exit_cell", -1)
    exit_s = None
    if row["mode"] == "reversal":
        exit_s = entry
    elif row["mode"] == "x_reversal" and xcell is not None and int(xcell) >= 0:
        exit_s = load_stream(int(xcell))
    return entry, exit_s


def run(row, split, delay=0, sl_mult=1.0, tp_mult=1.0, track="intraday"):
    entry, exit_s = cand_stream(row)
    if entry is None:
        return None
    ei, ed, es = entry
    ei = np.clip(ei + delay, 0, D["n"] - 1).astype(np.int64)
    sl = (es * sl_mult).astype(np.float64)
    tp = (es * float(row["rr"]) * tp_mult).astype(np.float64)
    if exit_s is not None:
        xi, xd = exit_s[0], exit_s[1]
    else:
        xi, xd = EMPTY_I, EMPTY_D
    tm = {"be_trail": 1, "trail": 2}.get(row["mode"], 0)
    if track == "intraday":
        return simulate_intraday_ex(D["o"], D["h"], D["l"], D["c"],
                                    D["minute"], D["day_id"], D["split_of_bar"],
                                    ei, ed, sl, tp, ENTRY_ALLOWED_AFTER,
                                    ENTRY_CUTOFF, SQUAREOFF_MIN, split,
                                    xi, xd, tm, float(row["trail_act"]),
                                    float(row["trail_dist"]))
    return simulate_positional_ex(D["o"], D["h"], D["l"], D["c"],
                                  D["minute"], D["day_id"], D["split_of_bar"],
                                  ei, ed, sl, tp, ENTRY_ALLOWED_AFTER, split,
                                  MAX_HOLD_4D, xi, xd, tm,
                                  float(row["trail_act"]),
                                  float(row["trail_dist"]))


def describe(row):
    c = CELL_IDX.loc[int(row["cell_id"])]
    s = f"{c['name']} {c['params']} @{c['tf']}m/{c['archetype']}"
    if row.get("arch") and not pd.isna(row.get("arch")):
        cb = CELL_IDX.loc[int(row["cell_b"])]
        s += f" {row['arch']} {cb['name']} {cb['params']} @{cb['tf']}m/{cb['archetype']}"
    xc = row.get("exit_cell", -1)
    if row["mode"] == "x_reversal" and xc is not None and int(xc) >= 0:
        x = CELL_IDX.loc[int(xc)]
        s += f" || EXIT {x['name']} {x['params']} @{x['tf']}m/{x['archetype']}"
    return s


def monthly_stats(rec):
    """Trade-frequency distribution over calendar months of the full period."""
    days = D["days"]
    months = pd.PeriodIndex([str(x)[:7] for x in days], freq="M")
    all_months = pd.period_range(months[0], months[-1], freq="M")
    if rec is None or len(rec) == 0:
        return {"months": len(all_months), "trades_per_month_mean": 0.0,
                "trades_per_month_min": 0, "trades_per_month_max": 0,
                "zero_trade_months": len(all_months)}
    cnt = pd.Series(rec[:, 9].astype(int)).map(
        lambda i: months[i]).value_counts()
    cnt = cnt.reindex(all_months, fill_value=0)
    return {"months": len(all_months),
            "trades_per_month_mean": float(cnt.mean()),
            "trades_per_month_min": int(cnt.min()),
            "trades_per_month_max": int(cnt.max()),
            "trades_per_month_std": float(cnt.std()),
            "zero_trade_months": int((cnt == 0).sum())}


def hold_stats(rec, track):
    if rec is None or len(rec) == 0:
        return {}
    bars = rec[:, 1] - rec[:, 0]
    out = {"hold_bars_mean": float(bars.mean()),
           "hold_bars_p50": float(np.median(bars)),
           "hold_bars_p90": float(np.percentile(bars, 90)),
           "hold_bars_max": float(bars.max())}
    if track == "positional":
        out["hold_days_mean"] = float(bars.mean() / 375.0)
        out["hold_days_p90"] = float(np.percentile(bars, 90) / 375.0)
    return out


def validate(df, track, train_wr_min, train_trades_min, top_n=400):
    df = df[(df["trades"] >= train_trades_min) & (df["win_rate"] >= train_wr_min)]
    df = df.sort_values("score", ascending=False).head(top_n)
    rows = []
    recs_full = {}
    for r in df.to_dict("records"):
        base = {k: r.get(k) for k in
                ("cell_id", "cell_b", "arch", "mode", "rr", "trail_act",
                 "trail_dist", "exit_cell") if k in r}
        base["description"] = describe(r)
        ok = True
        for split, tag in ((-1, "full"), (0, "train"), (1, "val"), (2, "test")):
            rec = run(r, split, track=track)
            if rec is None or len(rec) == 0:
                ok = False
                break
            m = metrics(rec)
            for k in ("trades", "win_rate", "avg_points", "median_points",
                      "profit_factor", "expectancy", "max_dd", "total_points",
                      "avg_hold_min", "max_consec_losses", "forced_exit_pct",
                      "pct_tp", "pct_sl", "long_win_rate", "short_win_rate",
                      "sharpe_trade"):
                base[f"{tag}_{k}"] = m.get(k)
            if split == -1:
                recs_full[len(rows)] = rec
                base.update(monthly_stats(rec))
                base.update(hold_stats(rec, track))
        if ok:
            rows.append(base)
    out = pd.DataFrame(rows)
    return out, recs_full


def add_perturbations(out, track):
    rows = []
    for i, r in enumerate(out.to_dict("records")):
        b = {}
        for tag, kw in (("delay1", {"delay": 1}),
                        ("sl80", {"sl_mult": 0.8}), ("sl120", {"sl_mult": 1.2}),
                        ("tp80", {"tp_mult": 0.8}), ("tp120", {"tp_mult": 1.2})):
            rec = run(r, 0, track=track, **kw)
            m = metrics(rec)
            b[f"pert_{tag}_exp"] = m.get("expectancy")
            b[f"pert_{tag}_wr"] = m.get("win_rate")
        rec = run(r, -1, track=track)
        pts = rec[:, 5]
        rng = np.random.default_rng(42)
        dds = []
        for _ in range(500):
            sh = rng.permutation(pts)
            eq = np.cumsum(sh)
            dds.append(float((np.maximum.accumulate(eq) - eq).max()))
        b["mc_dd_median"] = float(np.median(dds))
        b["mc_dd_p95"] = float(np.percentile(dds, 95))
        srt = np.sort(pts)[::-1]
        b["top5pct_share"] = float(
            srt[:max(1, len(pts) // 20)].sum() / max(pts.sum(), 1e-9))
        rows.append(b)
    return pd.concat([out.reset_index(drop=True),
                      pd.DataFrame(rows)], axis=1)


def frozen_wf(top, track):
    """Frozen-param rolling walk-forward: 504d train context / 126d test,
    roll 126d -> 7 windows, params frozen (stricter than re-optimized WF)."""
    days = D["days"]
    n_days = len(days)
    tr_w, te_w, step = 504, 126, 126
    day_id = D["day_id"]
    rows = []
    for r in top.to_dict("records"):
        entry, exit_s = cand_stream(r)
        if entry is None:
            continue
        ei = entry[0]
        for start in range(0, n_days - tr_w - te_w + 1, step):
            te_days = set(range(start + tr_w, start + tr_w + te_w))
            msk = np.isin(day_id[ei], list(te_days))
            if msk.sum() == 0:
                continue
            # run with entries masked to the test window only
            e2 = (entry[0][msk], entry[1][msk], entry[2][msk])
            rec = run_stream(e2, exit_s, r, track)
            if rec is None or len(rec) == 0:
                continue
            m = metrics(rec)
            m.update({"description": describe(r)[:90],
                      "wf_train_start": str(days[start]),
                      "wf_test_start": str(days[start + tr_w]),
                      "wf_test_end": str(days[min(start + tr_w + te_w - 1,
                                                  n_days - 1)])})
            rows.append(m)
    return pd.DataFrame(rows)


def run_stream(entry, exit_s, r, track):
    ei, ed, es = entry
    sl = es.astype(np.float64)
    tp = (es * float(r["rr"])).astype(np.float64)
    if exit_s is not None:
        xi, xd = exit_s[0], exit_s[1]
    else:
        xi, xd = EMPTY_I, EMPTY_D
    tm = {"be_trail": 1, "trail": 2}.get(r["mode"], 0)
    if track == "intraday":
        return simulate_intraday_ex(D["o"], D["h"], D["l"], D["c"],
                                    D["minute"], D["day_id"], D["split_of_bar"],
                                    ei, ed, sl, tp, ENTRY_ALLOWED_AFTER,
                                    ENTRY_CUTOFF, SQUAREOFF_MIN, -1,
                                    xi, xd, tm, float(r["trail_act"]),
                                    float(r["trail_dist"]))
    return simulate_positional_ex(D["o"], D["h"], D["l"], D["c"],
                                  D["minute"], D["day_id"], D["split_of_bar"],
                                  ei, ed, sl, tp, ENTRY_ALLOWED_AFTER, -1,
                                  MAX_HOLD_4D, xi, xd, tm,
                                  float(r["trail_act"]),
                                  float(r["trail_dist"]))


def rank_and_gate(v, track, max_per_family=4):
    if track == "intraday":
        g = v[(v["full_trades"] >= 800) & (v["full_win_rate"] >= 0.60)
              & (v["val_win_rate"] >= 0.57) & (v["test_win_rate"] >= 0.57)
              & (v["full_profit_factor"] >= 1.3)]
    else:
        g = v[(v["full_trades"] >= 800) & (v["full_win_rate"] > 0.65)
              & (v["val_win_rate"] >= 0.62) & (v["test_win_rate"] >= 0.62)
              & (v["full_profit_factor"] >= 1.3)]
    if len(g) == 0:
        return g
    g = g.copy()
    # collapse exact-duplicate exit modes (be_trail == trail when the
    # break-even floor never binds, e.g. act == dist); prefer "trail"
    g["mode_rank"] = g["mode"].map({"trail": 0, "be_trail": 1}).fillna(2)
    g = g.sort_values("mode_rank")
    g = g.drop_duplicates(
        subset=["description", "full_trades", "full_win_rate",
                "full_avg_points"], keep="first")
    g["final_score"] = (g["full_expectancy"]
                        * g["full_profit_factor"].clip(upper=3.0)
                        * 1.0 / (1.0 + g["full_max_dd"] / 1500.0)
                        * np.minimum(g[["val_win_rate", "test_win_rate"]]
                                     .min(axis=1) / 0.60, 1.5))
    g["family"] = g["description"].str.split(" ").str[0]
    g = g.sort_values("final_score", ascending=False)
    g.to_parquet(OUT / f"ranked_all_{track}.parquet", index=False)
    g["fam_rank"] = g.groupby("family").cumcount()
    return g[g["fam_rank"] < max_per_family].drop(columns=["fam_rank"])


def trailing_value(v, track):
    """For every cell, compare best fixed-RR result vs best trailing result
    (same cell, train+full metrics) -> does trailing add incremental value?"""
    rows = []
    for (cid), grp in v.groupby("cell_id"):
        fixed = grp[grp["mode"] == "fixed"]
        trailed = grp[grp["mode"].isin(["be_trail", "trail"])]
        if len(fixed) == 0 or len(trailed) == 0:
            continue
        f = fixed.loc[fixed["full_expectancy"].idxmax()] if "full_expectancy" in fixed else None
        t = trailed.loc[trailed["full_expectancy"].idxmax()] if "full_expectancy" in trailed else None
        if f is None or t is None:
            continue
        rows.append({"cell_id": cid, "track": track,
                     "fixed_exp": f["full_expectancy"],
                     "fixed_wr": f["full_win_rate"],
                     "fixed_trades": f["full_trades"],
                     "trail_exp": t["full_expectancy"],
                     "trail_wr": t["full_win_rate"],
                     "trail_trades": t["full_trades"],
                     "trail_mode": t["mode"],
                     "trail_act": t["trail_act"],
                     "trail_dist": t["trail_dist"],
                     "incremental_exp": t["full_expectancy"] - f["full_expectancy"]})
    return pd.DataFrame(rows)


def reopt_wf(winner, track):
    """Re-optimization walk-forward for the #1 winner: per rolling window,
    re-pick each involved indicator's cell among its top-3 cells (window train
    only), frozen exit architecture, then test on the unseen 126d window."""
    days = D["days"]
    n_days = len(days)
    tr_w, te_w, step = 504, 126, 126
    day_id = D["day_id"]
    top3 = (CELLS.sort_values("score", ascending=False)
            .groupby("name", as_index=False).head(3))
    by_ind = {}
    for r in top3.to_dict("records"):
        by_ind.setdefault(r["name"], []).append(int(r["cell_id"]))
    c1 = CELL_IDX.loc[int(winner["cell_id"])]
    inds = [c1["name"]]
    if winner.get("arch") and not pd.isna(winner.get("arch")):
        inds.append(CELL_IDX.loc[int(winner["cell_b"])]["name"])
    variants = [by_ind.get(n, [int(winner["cell_id"])])[:3] for n in inds]
    import itertools
    rows = []
    for start in range(0, n_days - tr_w - te_w + 1, step):
        tr_days = set(range(start, start + tr_w))
        te_days = set(range(start + tr_w, start + tr_w + te_w))
        best, best_sc = None, -1e18
        for combo in itertools.product(*variants):
            row = dict(winner)
            row["cell_id"] = combo[0]
            if len(combo) > 1:
                row["cell_b"] = combo[1]
            try:
                entry, exit_s = cand_stream(row)
            except FileNotFoundError:
                continue
            if entry is None:
                continue
            msk = np.isin(day_id[entry[0]], list(tr_days))
            if msk.sum() < 100:
                continue
            rec = run_stream((entry[0][msk], entry[1][msk], entry[2][msk]),
                             exit_s, row, track)
            if rec is None or len(rec) == 0:
                continue
            m = metrics(rec)
            sc = m["expectancy"] * min(m.get("profit_factor", 1), 3.0)
            if sc > best_sc:
                best_sc, best = sc, (combo, row, exit_s)
        if best is None:
            continue
        combo, row, _ = best
        try:
            entry, exit_s = cand_stream(row)
        except FileNotFoundError:
            continue
        if entry is None:
            continue
        msk = np.isin(day_id[entry[0]], list(te_days))
        if msk.sum() == 0:
            continue
        rec = run_stream((entry[0][msk], entry[1][msk], entry[2][msk]),
                         exit_s, row, track)
        if rec is None or len(rec) == 0:
            continue
        m = metrics(rec)
        m.update({"wf_train_start": str(days[start]),
                  "wf_test_start": str(days[start + tr_w]),
                  "wf_test_end": str(days[min(start + tr_w + te_w - 1,
                                              n_days - 1)]),
                  "chosen_cells": json.dumps([int(x) for x in combo])})
        rows.append(m)
    return pd.DataFrame(rows)


def main():
    # ---------------- intraday ----------------
    a = pd.read_parquet(ROOT / "rr_results" / "rrA_merged.parquet")
    b = pd.read_parquet(ROOT / "rr_results" / "rrB_merged.parquet")
    intra = pd.concat([a, b], ignore_index=True)
    v, _ = validate(intra, "intraday", train_wr_min=0.57,
                    train_trades_min=420, top_n=450)
    print("intraday validated rows:", len(v))
    v = add_perturbations(v, "intraday")
    v.to_parquet(OUT / "intraday_validated.parquet", index=False)
    top = rank_and_gate(v, "intraday")
    print("intraday passing 800+/WR gates:", len(top))
    top.head(20).to_parquet(OUT / "top20_intraday.parquet", index=False)
    tv = trailing_value(v, "intraday")
    tv.to_parquet(OUT / "trailing_value_intraday.parquet", index=False)
    if len(top):
        wf = frozen_wf(top.head(20), "intraday")
        wf.to_parquet(OUT / "wf_intraday.parquet", index=False)
        print(wf.groupby("description")[["win_rate", "expectancy"]]
              .mean().head(5).to_string())
        rw = reopt_wf(top.iloc[0], "intraday")
        rw.to_parquet(OUT / "wf_reopt_intraday_winner.parquet", index=False)
        print("re-opt WF winner windows:", len(rw),
              "mean OOS WR %.3f" % rw["win_rate"].mean() if len(rw) else "")

    # ---------------- positional ----------------
    c = pd.read_parquet(ROOT / "rr_results" / "rrC_merged.parquet")
    cp = pd.read_parquet(ROOT / "rr_results" / "rrCp_merged.parquet")
    pos = pd.concat([c, cp], ignore_index=True)
    vp, _ = validate(pos, "positional", train_wr_min=0.62,
                     train_trades_min=420, top_n=450)
    print("positional validated rows:", len(vp))
    vp = add_perturbations(vp, "positional")
    vp.to_parquet(OUT / "positional_validated.parquet", index=False)
    topp = rank_and_gate(vp, "positional")
    print("positional passing 800+/WR gates:", len(topp))
    topp.head(20).to_parquet(OUT / "top20_positional.parquet", index=False)
    tvp = trailing_value(vp, "positional")
    tvp.to_parquet(OUT / "trailing_value_positional.parquet", index=False)
    if len(topp):
        wfp = frozen_wf(topp.head(20), "positional")
        wfp.to_parquet(OUT / "wf_positional.parquet", index=False)
        rwp = reopt_wf(topp.iloc[0], "positional")
        rwp.to_parquet(OUT / "wf_reopt_positional_winner.parquet", index=False)
        print("re-opt WF pos winner windows:", len(rwp),
              "mean OOS WR %.3f" % rwp["win_rate"].mean() if len(rwp) else "")

    verdict = {"intraday_qualifying": int(len(top)),
               "positional_qualifying": int(len(topp))}
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(verdict)


if __name__ == "__main__":
    main()
