import pandas as pd

df = pd.read_csv('multi_timeframe_supertrend_results.csv')

# The 21 exact configurations from the screenshot:
configs = [
    # 1. 3M ATR 5 Mult 5.50 Wait 6
    (3, 5, 5.5, 6),
    # 2. 3M ATR 5 Mult 5.75 Wait 0
    (3, 5, 5.75, 0),
    # 3. 3M ATR 5 Mult 6.00 Wait 3
    (3, 5, 6.0, 3),
    # 4. 3M ATR 14 Mult 5.75 Wait 4
    (3, 14, 5.75, 4),
    # 5. 3M ATR 15 Mult 4.75 Wait 4
    (3, 15, 4.75, 4),
    # 6. 4M ATR 13 Mult 4.50 Wait 7
    (4, 13, 4.5, 7),
    # 7. 4M ATR 17 Mult 5.00 Wait 7
    (4, 17, 5.0, 7),
    # 8. 5M ATR 5 Mult 4.50 Wait 5
    (5, 5, 4.5, 5),
    # 9. 7M ATR 5 Mult 3.00 Wait 3
    (7, 5, 3.0, 3),
    # 10. 7M ATR 13 Mult 3.50 Wait 5
    (7, 13, 3.5, 5),
    # 11. 8M ATR 11 Mult 2.75 Wait 5 (or Mult 3.0? let's check)
    (8, 11, 2.75, 5),
    # 12. 8M ATR 14 Mult 3.25 Wait 6
    (8, 14, 3.25, 6),
    # 13. 9M ATR 7 Mult 2.75 Wait 8
    (9, 7, 2.75, 8),
    # 14. 9M ATR 11 Mult 2.75 Wait 4
    (9, 11, 2.75, 4),
    # 15. 10M ATR 9 Mult 2.50 Wait 4
    (10, 9, 2.5, 4),
    # 16. 11M ATR 15 Mult 2.50 Wait 4 (or 2.75? let's check)
    (11, 15, 2.5, 4),
    # 17. 11M ATR 25 Mult 2.75 Wait 4
    (11, 25, 2.75, 4),
    # 18. 13M ATR 20 Mult 2.00 Wait 2
    (13, 20, 2.0, 2),
    # 19. 15M ATR 10 Mult 3.00 Wait 5
    (15, 10, 3.0, 5),
    # 20. 15M ATR 14 Mult 2.50 Wait 4 (or 6? let's check)
    (15, 14, 2.5, 4),
    # 21. 15M ATR 30 Mult 2.25 Wait 5
    (15, 30, 2.25, 5)
]

for idx, (tf, ln, m, w) in enumerate(configs, 1):
    sub = df[(df['timeframe'] == tf) & (df['atr_length'] == ln) & (df['multiplier'] == m) & (df['wait_candles'] == w)]
    if not sub.empty:
        r = sub.iloc[0]
        print(f"Setting {idx:2d}: {tf:2d}M ATR {ln:2d} Mult {m:4.2f} Wait {w:2d} -> Confirmed: {r['confirmed_total']} (Buy: {r['confirmed_buy']}, Sell: {r['confirmed_sell']}), Win/Conf%: {r['confirmation_pct']}%, Expired: {r['expired']}, Superseded: {r['superseded']}")
    else:
        print(f"Setting {idx:2d}: {tf:2d}M ATR {ln:2d} Mult {m:4.2f} Wait {w:2d} NOT FOUND")
