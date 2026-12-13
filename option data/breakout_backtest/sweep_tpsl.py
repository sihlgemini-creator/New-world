"""
TP/SL combo sweep for the NIFTY breakout backtest.

For every (TP, SL) combo in the 5..100 range (step 5 by default => 400 combos),
re-runs the exact engine logic (bt.run_contract) on the contracts selected at
9:15. Selection, breakout and entry do not depend on TP/SL, so the selected
contracts' 1-minute series are cached once (selected_cache.pkl) and each combo
is simulated in-process in seconds.

Run:  python sweep_tpsl.py [--step 5] [--lo 5] [--hi 100]
Outputs: outputs/tpsl_sweep.csv (sorted by net P&L desc), outputs/tpsl_heatmap.png
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd

import backtest as bt

CACHE = os.path.join(bt.BASE, "selected_cache.pkl")


def build_cache(cfg):
    """One pass over all days: select the 2 strikes (1 CE + 1 PE) per day and
    store their session 1-min series. Independent of TP/SL."""
    log = []
    files = bt.find_data_files(cfg, log)
    items = []  # (date_str, ticker, meta, sub_df)
    t0 = time.time()
    for i, path in enumerate(files):
        date_str = path[-12:-4]
        try:
            df, issues, counts = bt.load_day(path, cfg)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        first_m = bt.t2m(cfg["session"]["first_time"])
        groups = dict(tuple(df.groupby("Ticker")))
        if not any(first_m in set(g["_m"]) for g in groups.values()):
            continue
        day_log = []
        selected, diag = bt.select_contracts(df, cfg, day_log)
        for r in selected:
            sub = groups.get(r["Ticker"])
            if sub is not None:
                items.append((date_str, r["Ticker"],
                              {"expiry": r["expiry"], "strike": r["strike"], "cp": r["cp"]},
                              sub))
        if (i + 1) % 100 == 0:
            print(f"cache: {i+1}/{len(files)} days, {len(items)} contracts, "
                  f"{time.time()-t0:.0f}s", flush=True)
    return items


def simulate(items, cfg, sl, tp):
    cfg = {**cfg, "strategy": {**cfg["strategy"], "sl_points": sl, "target_points": tp}}
    trades = []
    for date_str, ticker, meta, sub in items:
        tr = bt.run_contract(ticker, sub, cfg, date_str, meta, [])
        if tr:
            trades.append(tr)
    bt.apply_costs_and_pnl(trades, cfg)
    if not trades:
        return dict(trades=0, wins=0, losses=0, win_rate=np.nan, net=0.0,
                    profit_factor=np.nan, max_dd=0.0)
    df = bt.trades_frame(trades)
    wins = df[df["result"] == "WIN"]["net"]
    losses = df[df["result"] == "LOSS"]["net"]
    gp, gl = wins.sum(), -losses.sum()
    eq = df.sort_values(["date", "entry_time", "ticker"])["net"].cumsum()
    return dict(trades=len(df), wins=int((df["result"] == "WIN").sum()),
                losses=int((df["result"] == "LOSS").sum()),
                win_rate=round(100 * (df["result"] == "WIN").mean(), 2),
                net=round(float(df["net"].sum()), 2),
                profit_factor=round(float(gp / gl), 3) if gl > 0 else np.nan,
                max_dd=round(float((eq - eq.cummax()).min()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=int, default=5)
    ap.add_argument("--hi", type=int, default=100)
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args()

    cfg = bt.load_config()
    bt.validate_config({**cfg, "strategy": {**cfg["strategy"],
                                            "sl_points": max(args.lo, 5),
                                            "target_points": max(args.lo, 5)}})
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            items = pickle.load(f)
        print(f"loaded cache: {len(items)} contract-days")
    else:
        items = build_cache(cfg)
        with open(CACHE, "wb") as f:
            pickle.dump(items, f)
        print(f"cache built: {len(items)} contract-days")

    rows = []
    grid = list(range(args.lo, args.hi + 1, args.step))
    t0 = time.time()
    for tp in grid:
        for sl in grid:
            r = simulate(items, cfg, sl, tp)
            rows.append({"TP_points": tp, "SL_points": sl, **r})
        print(f"TP={tp} done ({time.time()-t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows).sort_values("net", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.join(bt.BASE, "outputs"), exist_ok=True)
    out.to_csv(os.path.join(bt.BASE, "outputs", "tpsl_sweep.csv"), index=False)

    # heatmap of net P&L
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = out.pivot(index="SL_points", columns="TP_points", values="net")
    plt.figure(figsize=(12, 8))
    plt.imshow(piv.values, aspect="auto", origin="lower", cmap="RdYlGn",
               extent=[min(grid) - args.step/2, max(grid) + args.step/2,
                       min(grid) - args.step/2, max(grid) + args.step/2])
    plt.colorbar(label="Net P&L (points, qty=1)")
    plt.xlabel("TP (points)"); plt.ylabel("SL (points)")
    plt.title("TP/SL sweep - NIFTY breakout, 2024-2026, zero costs")
    plt.tight_layout()
    plt.savefig(os.path.join(bt.BASE, "outputs", "tpsl_heatmap.png"), dpi=120)
    plt.close()

    print("\n=== TOP 10 COMBOS ===")
    print(out.head(10).to_string(index=False))
    print("\n=== BOTTOM 5 ===")
    print(out.tail(5).to_string(index=False))
    print("\nfull table: outputs/tpsl_sweep.csv | heatmap: outputs/tpsl_heatmap.png")


if __name__ == "__main__":
    main()
