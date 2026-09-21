import warnings
warnings.filterwarnings("ignore")
import itertools
import numpy as np
import pandas as pd
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

df = load_csv("sensex spot/SENSEX_5m.csv")

# Coarse grid search to see if ANY parameter combination passes filters
pers = [10, 20, 30, 40, 60, 80, 100, 120]
mults = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
sls = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
tps = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0]
qtys = [10, 20]

results = []
count = 0
for per, mult, sl, tp, qty in itertools.product(pers, mults, sls, tps, qtys):
    trades, equity, _ = run_backtest(df, vb_per=per, vb_mult=mult, use_sltp=True, sl_pct=sl, tp_pct=tp, qty_pct=qty)
    m = compute_metrics(trades, equity, df["Datetime"], 100_000)
    count += 1
    if m["passed_filters"]:
        results.append({"per": per, "mult": mult, "sl": sl, "tp": tp, "qty": qty,
                        "trades": m["total_trades"], "wr": m["win_rate"], "pf": m["profit_factor"],
                        "cagr": m["cagr"], "dd": m["max_drawdown"], "score": m["score"]})
    if count % 100 == 0:
        print(f"  tested {count}, found {len(results)} passing")

print(f"\nTotal tested: {count}")
print(f"Passing filters: {len(results)}")
if results:
    df_res = pd.DataFrame(results).sort_values("score", ascending=False)
    print(df_res.head(20).to_string(index=False))
else:
    print("No parameter combinations passed filters.")
