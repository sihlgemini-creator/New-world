import warnings
warnings.filterwarnings("ignore")
from optimizer.vb_strategy import load_csv, run_backtest
from optimizer.metrics import compute_metrics

for tf in [1,2,3,4,5,10,15,30]:
    try:
        df = load_csv(f"sensex spot/SENSEX_{tf}m.csv")
        trades, equity, _ = run_backtest(df, vb_per=58, vb_mult=6.4, use_sltp=True, sl_pct=1.5, tp_pct=3.0, qty_pct=10)
        m = compute_metrics(trades, equity, df["Datetime"], 100_000)
        print(f"{tf:2d}m | bars={len(df):6d} | trades={m['total_trades']:4d} | WR={m['win_rate']:5.1%} | PF={m['profit_factor']:4.2f} | CAGR={m['cagr']:6.2f}% | DD={m['max_drawdown']:5.2%} | score={m['score']:.4f}")
    except Exception as e:
        print(f"{tf}m error: {e}")
