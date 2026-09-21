import warnings
warnings.filterwarnings("ignore")
import itertools
import numpy as np
import pandas as pd
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

df = load_csv("sensex spot/SENSEX_5m.csv")

# Focused grid
pers = [10, 14, 18, 22, 26, 30]
mults = [1.0, 1.5, 2.0, 2.5, 3.0]
sls = [0.5, 1.0, 1.5, 2.0]
tps = [1.0, 1.5, 2.0, 2.5, 3.0]
qtys = [10, 15]

results = []
count = 0
for per, mult, sl, tp, qty in itertools.product(pers, mults, sls, tps, qtys):
    trades, equity, _ = run_backtest(df, vb_per=per, vb_mult=mult, use_sltp=True, sl_pct=sl, tp_pct=tp, qty_pct=qty)
    m = compute_metrics(trades, equity, df["Datetime"], 100_000)
    count += 1
    results.append({"per": per, "mult": mult, "sl": sl, "tp": tp, "qty": qty,
                    "trades": m["total_trades"], "wr": m["win_rate"], "pf": m["profit_factor"],
                    "cagr": m["cagr"], "dd": m["max_drawdown"], "score": m["score"], "passed": m["passed_filters"]})

print(f"Total tested: {count}")
print(f"Passing filters: {sum(r['passed'] for r in results)}")
df_res = pd.DataFrame(results).sort_values("score", ascending=False)
print("\nTop 20 by score:")
print(df_res.head(20).to_string(index=False))
print("\nTop 10 by PF:")
print(df_res.sort_values("pf", ascending=False).head(10).to_string(index=False))
print("\nTop 10 by WR:")
print(df_res.sort_values("wr", ascending=False).head(10).to_string(index=False))
