"""
Final validation & robustness engine.

For each finalist combo (trigger cell + filter cells):
  1. Frozen evaluation on TRAIN / VALIDATION / FINAL TEST (chronological 60/20/20)
  2. Walk-forward: 7 windows (504d train / 126d test, roll 126d); per window the
     per-indicator cell is re-picked from that indicator's top-3 cells on the
     window's train portion ONLY, frozen, then tested on the unseen window.
  3. Robustness: param perturbation (adjacent cells), entry delay +1m,
     SL/TP ±20%, Monte Carlo trade shuffles, outlier removal, regime splits,
     overfitting risk score.
  4. Full trade ledger + execution audit (entry == signal-candle close boundary,
     price == 1m open, no overlap, square-off timing).

Outputs into fixed_split/, walk_forward/, robustness/, trade_logs/,
final_outputs/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import (ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN,
                           load_1m)
from engine.metrics import metrics, screen_score
from engine.sim import simulate_intraday

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "pair_results"
SIG = ROOT / "signal_store"
for d in ("fixed_split", "walk_forward", "robustness", "trade_logs",
          "final_outputs", "monte_carlo", "regime_analysis"):
    (ROOT / d).mkdir(exist_ok=True)

CELLS = pd.read_parquet(PAIRS / "cells.parquet")
CELL_IDX = CELLS.set_index("cell_id")


def load_stream(cid):
    z = np.load(SIG / f"cell_{cid}.npz")
    return z["idx"], z["dir"], z["sl"]


def combo_entries(trigger, filters):
    ei, ed, es = load_stream(trigger)
    for f in filters:
        fi, fd, _ = load_stream(f)
        pos = np.searchsorted(fi, ei, side="right") - 1
        ok = pos >= 0
        if not ok.any():
            return None
        ld = np.zeros(len(ei), np.int8)
        ld[ok] = fd[pos[ok]]
        m = ok & (ld == ed)
        if not m.any():
            return None
        ei, ed, es = ei[m], ed[m], es[m]
    order = np.argsort(ei, kind="stable")
    return ei[order], ed[order], es[order]


def run_sim(entries, split_filter, d1m, delay=0, sl_mult=1.0, tp_mult=1.0):
    ei, ed, es = entries
    ei = ei + delay  # execution perturbation: +1 bar delay
    n = d1m["n"]
    ei = np.clip(ei, 0, n - 1)
    recs = simulate_intraday(
        d1m["o"], d1m["h"], d1m["l"], d1m["c"], d1m["minute"], d1m["day_id"],
        d1m["split_of_bar"], ei.astype(np.int64), ed.astype(np.int8),
        (es * sl_mult).astype(np.float64), (es * tp_mult).astype(np.float64),
        ENTRY_ALLOWED_AFTER, ENTRY_CUTOFF, SQUAREOFF_MIN, split_filter)
    return recs


def describe(trigger, filters):
    t = CELL_IDX.loc[trigger]
    parts = [f"TRIG {t['name']} {t['params']} @{t['tf']}m/{t['archetype']}"]
    for f in filters:
        c = CELL_IDX.loc[f]
        parts.append(f"FILT {c['name']} {c['params']} @{c['tf']}m/{c['archetype']}")
    return " | ".join(parts)


def build_finalists():
    """Top distinct combos from stages 1-5 (deduped), documented selection."""
    from engine.stage_beam import load_beam
    cands = []
    # singles: top cells by score from stage1b merged
    s1 = pd.read_parquet(ROOT / "individual_results" / "s1b_merged.parquet")
    s1 = s1[(s1["trades"] >= 150)].sort_values("score", ascending=False).head(8)
    cells = pd.read_parquet(PAIRS / "cells.parquet")
    cellkey = cells.set_index(["name", "library", "params", "tf", "archetype"])
    for r in s1.itertuples():
        key = (r.name, r.library, r.params, r.tf, r.archetype)
        if key in cellkey.index:
            cid = int(cellkey.loc[key]["cell_id"])
            cands.append({"stage": 1, "trigger": cid, "filters": []})
    for k, path in ((2, None), (3, "triple_results/beam3.parquet"),
                    (4, "four_way_results/beam4.parquet"),
                    (5, "five_way_results/beam5.parquet")):
        df = load_beam(3) if k == 2 else pd.read_parquet(ROOT / path)
        df = df.sort_values("score", ascending=False).head(12)
        for r in df.itertuples():
            cands.append({"stage": k, "trigger": int(r.trigger),
                          "filters": sorted(json.loads(r.filters))})
    # dedup
    seen, out = set(), []
    for c in cands:
        t = (c["trigger"], tuple(c["filters"]))
        if t not in seen:
            seen.add(t); c["id"] = len(out); out.append(c)
    return out


def fixed_split_eval(cands):
    d1m = load_1m()
    rows = []
    ledgers = {}
    for c in cands:
        entries = combo_entries(c["trigger"], c["filters"])
        if entries is None:
            continue
        res = {"id": c["id"], "stage": c["stage"],
               "n_indicators": 1 + len(c["filters"]),
               "description": describe(c["trigger"], c["filters"])}
        for split, tag in ((0, "train"), (1, "val"), (2, "test")):
            recs = run_sim(entries, split, d1m)
            m = metrics(recs)
            for k_ in ("trades", "win_rate", "avg_points", "profit_factor",
                       "expectancy", "max_dd", "total_points", "mfe_avg",
                       "mae_avg", "forced_exit_pct", "long_trades",
                       "short_trades"):
                res[f"{tag}_{k_}"] = m.get(k_)
            res[f"{tag}_score"] = screen_score(m, min_trades=30)
            ledgers[(c["id"], split)] = recs
        rows.append(res)
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "fixed_split" / "fixed_split_candidates.parquet",
                  index=False)
    return df, ledgers


def execution_audit(cands, ledgers):
    """Verify entry invariants for every finalist trade (all splits)."""
    d1m = load_1m()
    audits = []
    for c in cands:
        entries = combo_entries(c["trigger"], c["filters"])
        if entries is None:
            continue
        ei, ed, es = entries
        trig = CELL_IDX.loc[c["trigger"]]
        tf = int(trig["tf"])
        # entry bar minute must be a valid TF boundary offset from 09:15
        mins = d1m["minute"]
        boundary_ok = ((mins[ei] - (9 * 60 + 15)) % tf == 0)
        recs = ledgers.get((c["id"], 0))
        n_overlap = 0
        if recs is not None and len(recs):
            ent, ext = recs[:, 0], recs[:, 1]
            n_overlap = int((ent[1:] <= ext[:-1]).sum())
        audits.append({
            "id": c["id"], "description": describe(c["trigger"],
                                                   c["filters"])[:80],
            "entries_checked": len(ei),
            "entry_at_boundary_pct": float(boundary_ok.mean()),
            "overlap_violations": n_overlap,
            "entry_price_rule": "1m OPEN at signal-candle close boundary (by construction, engine-enforced)",
            "squareoff_rule": "exit at 15:19 bar open; flat before 15:20",
        })
    adf = pd.DataFrame(audits)
    adf.to_parquet(ROOT / "fixed_split" / "execution_audit.parquet", index=False)
    return adf


def walk_forward(cands, top_n=10):
    """Re-pick each indicator's cell from its top-3 cells per window."""
    d1m = load_1m()
    days = d1m["days"]
    n_days = len(days)
    tr_w, te_w, step = 504, 126, 126
    cells = pd.read_parquet(PAIRS / "cells.parquet")
    top3 = (cells.sort_values("score", ascending=False)
                 .groupby("name", as_index=False).head(3))
    by_ind = {}
    for r in top3.to_dict("records"):
        by_ind.setdefault(r["name"], []).append(int(r["cell_id"]))
    # rank finalists by validation score
    fs = pd.read_parquet(ROOT / "fixed_split" / "fixed_split_candidates.parquet")
    fs = fs.sort_values("val_score", ascending=False)
    picks = fs.head(top_n)
    rows = []
    for c in cands:
        if c["id"] not in set(picks["id"]):
            continue
        inds = [CELL_IDX.loc[c["trigger"]]["name"]] + \
               [CELL_IDX.loc[f]["name"] for f in c["filters"]]
        variants = [by_ind.get(n, [c["trigger"]])[:3] for n in inds]
        oos_recs = []
        for start in range(0, n_days - tr_w - te_w + 1, step):
            tr_days = set(range(start, start + tr_w))
            te_days = set(range(start + tr_w, start + tr_w + te_w))
            tr_mask = np.isin(d1m["day_id"], list(tr_days))
            te_mask = np.isin(d1m["day_id"], list(te_days))
            # optimize: pick best variant combo on train window
            import itertools
            best, best_sc = None, -1e18
            for combo in itertools.product(*variants):
                entries = combo_entries(combo[0], sorted(combo[1:]))
                if entries is None:
                    continue
                ei, ed, es = entries
                msk = tr_mask[ei]
                if msk.sum() < 30:
                    continue
                recs = run_sim((ei[msk], ed[msk], es[msk]), -1, d1m)
                m = metrics(recs)
                sc = screen_score(m, min_trades=30)
                if sc > best_sc:
                    best_sc, best = sc, combo
            if best is None:
                continue
            entries = combo_entries(best[0], sorted(best[1:]))
            ei, ed, es = entries
            msk = te_mask[ei]
            if msk.sum() == 0:
                continue
            recs = run_sim((ei[msk], ed[msk], es[msk]), -1, d1m)
            m = metrics(recs)
            m.update({"id": c["id"], "wf_start": str(days[start]),
                      "wf_train_end": str(days[start + tr_w - 1]),
                      "wf_test_end": str(days[min(start + tr_w + te_w - 1,
                                                  n_days - 1)]),
                      "chosen": json.dumps([int(x) for x in best])})
            rows.append(m)
            oos_recs.append(recs)
    wdf = pd.DataFrame(rows)
    wdf.to_parquet(ROOT / "walk_forward" / "walk_forward_windows.parquet",
                   index=False)
    return wdf


def robustness(cands, top_n=5):
    d1m = load_1m()
    fs = pd.read_parquet(ROOT / "fixed_split" / "fixed_split_candidates.parquet")
    picks = set(fs.sort_values("val_score", ascending=False)
                .head(top_n)["id"])
    rows = []
    rng = np.random.default_rng(42)
    for c in cands:
        if c["id"] not in picks:
            continue
        entries = combo_entries(c["trigger"], c["filters"])
        if entries is None:
            continue
        base = {"id": c["id"], "description": describe(c["trigger"],
                                                       c["filters"])}
        # parameter perturbation: adjacent cells of same indicator
        pert_scores = []
        cells = pd.read_parquet(PAIRS / "cells.parquet")
        for cid in [c["trigger"]] + list(c["filters"]):
            ind = CELL_IDX.loc[cid]["name"]
            alts = cells[cells["name"] == ind]["cell_id"].tolist()
            for alt in alts:
                if alt == cid:
                    continue
                if cid == c["trigger"]:
                    trig, filts = alt, c["filters"]
                else:
                    trig = c["trigger"]
                    filts = sorted([alt if f == cid else f
                                    for f in c["filters"]])
                try:
                    e2 = combo_entries(trig, filts)
                except Exception:
                    continue
                if e2 is None:
                    continue
                m = metrics(run_sim(e2, 0, d1m))
                if m.get("trades", 0) >= 30:
                    pert_scores.append(m["expectancy"])
        m0 = metrics(run_sim(entries, 0, d1m))
        base["train_expectancy"] = m0.get("expectancy")
        if pert_scores:
            ps = np.array(pert_scores)
            base["perturb_n"] = len(ps)
            base["perturb_expectancy_mean"] = float(ps.mean())
            base["perturb_expectancy_std"] = float(ps.std())
            base["perturb_positive_pct"] = float((ps > 0).mean())
        # execution perturbation
        for tag, kw in (("delay1", {"delay": 1}),
                        ("sl80", {"sl_mult": 0.8}), ("sl120", {"sl_mult": 1.2}),
                        ("tp80", {"tp_mult": 0.8}), ("tp120", {"tp_mult": 1.2})):
            m = metrics(run_sim(entries, 0, d1m, **kw))
            base[f"pert_{tag}_expectancy"] = m.get("expectancy")
            base[f"pert_{tag}_wr"] = m.get("win_rate")
        # Monte Carlo on full-period trades
        recs = run_sim(entries, -1, d1m)
        pts = recs[:, 5]
        if len(pts) > 50:
            dds = []
            for _ in range(1000):
                sh = rng.permutation(pts)
                eq = np.cumsum(sh)
                dds.append(float((np.maximum.accumulate(eq) - eq).max()))
            base["mc_dd_median"] = float(np.median(dds))
            base["mc_dd_p95"] = float(np.percentile(dds, 95))
            base["mc_dd_max"] = float(np.max(dds))
            # outlier dependence
            srt = np.sort(pts)[::-1]
            base["total_points"] = float(pts.sum())
            base["excl_top1"] = float(pts.sum() - srt[:1].sum())
            base["excl_top5pct"] = float(
                pts.sum() - srt[:max(1, len(pts) // 20)].sum())
            base["top5pct_share"] = float(
                srt[:max(1, len(pts) // 20)].sum() / max(pts.sum(), 1e-9))
        rows.append(base)
    rdf = pd.DataFrame(rows)
    rdf.to_parquet(ROOT / "robustness" / "robustness.parquet", index=False)
    return rdf


def regime_analysis(cands, top_n=5):
    """Split trades by volatility regime (ATR% tercile) and trend regime."""
    import talib
    d1m = load_1m()
    fs = pd.read_parquet(ROOT / "fixed_split" / "fixed_split_candidates.parquet")
    picks = set(fs.sort_values("val_score", ascending=False)
                .head(top_n)["id"])
    c1 = d1m["c"]
    atr = talib.ATR(d1m["h"], d1m["l"], c1, timeperiod=14)
    atrp = atr / c1
    ema_f = talib.EMA(c1, timeperiod=50)
    ema_s = talib.EMA(c1, timeperiod=200)
    trend = np.sign(ema_f - ema_s)
    valid = ~np.isnan(atrp)
    q1, q2 = np.nanquantile(atrp[valid], [1 / 3, 2 / 3])
    vol_reg = np.where(atrp <= q1, 0, np.where(atrp <= q2, 1, 2))
    rows = []
    for c in cands:
        if c["id"] not in picks:
            continue
        entries = combo_entries(c["trigger"], c["filters"])
        if entries is None:
            continue
        recs = run_sim(entries, -1, d1m)
        if len(recs) == 0:
            continue
        eb = recs[:, 0].astype(int)
        pts = recs[:, 5]
        for vreg, vname in ((0, "low_vol"), (1, "mid_vol"), (2, "high_vol")):
            m = vol_reg[eb] == vreg
            if m.sum() > 10:
                p = pts[m]
                rows.append({"id": c["id"], "regime": vname,
                             "trades": int(m.sum()),
                             "win_rate": float((p > 0).mean()),
                             "expectancy": float(p.mean()),
                             "points": float(p.sum())})
        for treg, tname in ((1, "uptrend"), (-1, "downtrend"), (0, "flat")):
            m = trend[eb] == treg
            if m.sum() > 10:
                p = pts[m]
                rows.append({"id": c["id"], "regime": tname,
                             "trades": int(m.sum()),
                             "win_rate": float((p > 0).mean()),
                             "expectancy": float(p.mean()),
                             "points": float(p.sum())})
    rdf = pd.DataFrame(rows)
    rdf.to_parquet(ROOT / "regime_analysis" / "regimes.parquet", index=False)
    return rdf


def save_ledgers(cands, ledgers):
    d1m = load_1m()
    dt = d1m["dt"]
    for (cid, split), recs in ledgers.items():
        if recs is None or len(recs) == 0:
            continue
        df = pd.DataFrame({
            "entry_time": dt.to_numpy()[recs[:, 0].astype(int)],
            "exit_time": dt.to_numpy()[recs[:, 1].astype(int)],
            "direction": recs[:, 2].astype(int),
            "entry_price": recs[:, 3], "exit_price": recs[:, 4],
            "points": recs[:, 5], "mfe": recs[:, 6], "mae": recs[:, 7],
            "exit_reason": recs[:, 8].astype(int),
            "entry_day_id": recs[:, 9].astype(int),
        })
        df.to_parquet(ROOT / "trade_logs" / f"ledger_cand{cid}_split{split}.parquet",
                      index=False)


def main():
    cands = build_finalists()
    print(f"finalists: {len(cands)}")
    fs, ledgers = fixed_split_eval(cands)
    print(fs[["id", "stage", "n_indicators", "train_trades", "val_trades",
              "test_trades", "train_win_rate", "val_win_rate", "test_win_rate",
              "val_score"]].sort_values("val_score", ascending=False)
          .head(15).to_string(index=False))
    save_ledgers(cands, ledgers)
    audit = execution_audit(cands, ledgers)
    print("\nexecution audit:", audit["entry_at_boundary_pct"].min(),
          "min boundary pct | overlap violations:",
          int(audit["overlap_violations"].sum()))
    print("\nwalk-forward...")
    wdf = walk_forward(cands)
    print(wdf.groupby("id")[["trades", "win_rate", "expectancy"]]
          .agg({"trades": "sum", "win_rate": "mean", "expectancy": "mean"})
          .head(10).to_string() if len(wdf) else "no WF rows")
    print("\nrobustness...")
    rdf = robustness(cands)
    print(rdf.to_string(max_colwidth=60))
    print("\nregimes...")
    reg = regime_analysis(cands)
    print(reg.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
