import pandas as pd
from pathlib import Path

rep_dir = Path(r"D:\volume testing\nifty_momentum_model\reports")

for d in [1, 2, 3, 4, 5]:
    fp = rep_dir / f"DEPTH_{d}_RESULTS.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        print(f"\n=======================================================")
        print(f"  DEPTH {d} ({d}-INDICATOR COMBINATIONS) — {len(df):,} VALID CONFIGS")
        print(f"=======================================================")
        
        print("  Top Intraday:")
        intra = df[df["style"] == "Intraday"].sort_values("profit_factor", ascending=False).head(3)
        for _, r in intra.iterrows():
            print(f"    * [{r['tf']}] {r['indicators']} | SL: {r['sl_mult']}x ATR, RR: {r['rr']} | Trail: {r['trailing']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']:.1f}")

        print("  Top Positional:")
        pos = df[df["style"] == "Positional"].sort_values("profit_factor", ascending=False).head(3)
        for _, r in pos.iterrows():
            print(f"    * [{r['tf']}] {r['indicators']} | SL: {r['sl_mult']}x ATR, RR: {r['rr']} | Trail: {r['trailing']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']:.1f}")

# Also check overall trade count distribution
all_fp = rep_dir / "DISCOVERY_ALL_STRATEGIES.csv"
df_all = pd.read_csv(all_fp)
print(f"\nTotal Configurations Evaluated: {len(df_all):,}")
print("Trades Count Stats (N): min =", df_all['n'].min(), "median =", df_all['n'].median(), "max =", df_all['n'].max())
high_trades = df_all[df_all['n'] >= 300].sort_values("profit_factor", ascending=False)
print(f"Configurations with >= 300 Trades: {len(high_trades):,}")
if not high_trades.empty:
    print("Top High Trade Count Strategies:")
    for _, r in high_trades.head(5).iterrows():
        print(f"  * [{r['style']} {r['tf']}] {r['indicators']} | Trades: {r['n']} | WR: {r['win_rate']*100:.1f}% | PF: {r['profit_factor']} | Exp: +{r['expectancy']} pts | Net: +{r['net_pnl']:.1f}")
