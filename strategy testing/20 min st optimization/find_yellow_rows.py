import pandas as pd

df = pd.read_csv('multi_timeframe_supertrend_results.csv')

# Let's inspect the entire dataframe matching rows where confirmed_total matches what is visible in screenshot:
visible_confs = [
    1702,  # row 206?
    1449,  # row 211
    1539,  # row 225
    1526,  # row 294
    1777,  # row 481
    1715,  # row 1017
    1497,  # row 1060
    1575,  # row 2173
    1709,  # row 4117
    1584,  # row 5989
    1621,  # row 1500?
    1634,  # row 2216
    1789,  # row 5505
    1667,  # row 7505
    1720,  # row 8038
    1649,  # row 0430
    1554,  # row 2751
    1633,  # row 8573
    1389,  # row 8322
    1495,  # row 4223
    1621   # row 7909
]

print("Searching for exact rows matching the screenshot...")
for i, r in df.iterrows():
    csv_row_num = i + 2
    # Check if this row matches one of the screenshot rows
    # In screenshot:
    # 206: TF 3, ATR 5, Mult 4.5, Wait ...
    # 211: TF 3, ATR 5, Mult 5.75, Wait 0
    # 225: TF 3, ATR 5, Mult ... Wait 3 or 4
    # 294: TF 3, ATR 14, Mult 5.75, Wait 4
    # 481: TF 3, ATR 15, Mult 4.75, Wait 4
    if r['confirmed_total'] in visible_confs:
        # Check if row index ends with the visible row digits:
        # e.g. str(csv_row_num) ends with the visible numbers
        s_num = str(csv_row_num)
        if any(s_num.endswith(sub) for sub in ["206", "211", "225", "294", "481", "017", "060", "173", "117", "989", "500", "216", "505", "038", "430", "751", "573", "322", "223", "909"]):
            print(f"Row {csv_row_num:5d}: TF={r['timeframe']:2d}M, ATR={r['atr_length']:2d}, Mult={r['multiplier']:4.2f}, Wait={r['wait_candles']:2d} | Conf={r['confirmed_total']} (Buy {r['confirmed_buy']}, Sell {r['confirmed_sell']}), ConfPct={r['confirmation_pct']}%, AvgDelay={r['avg_delay_min']}m")
