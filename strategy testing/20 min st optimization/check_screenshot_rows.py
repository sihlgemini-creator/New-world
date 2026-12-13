import pandas as pd

df = pd.read_csv('multi_timeframe_supertrend_results.csv')

# Let's inspect rows matching each visible line in the image:
# In the image, there are 21 rows shown in yellow:
# Row 1 in yellow: Row 206 -> TF=3, ATR=5, Mult=?, Wait=?
# Row 2 in yellow: Row 211 -> TF=3, ATR=5, Mult=5.75, Wait=0
# Row 3 in yellow: Row 225 -> TF=3, ATR=5, Mult=?, Wait=3
# Row 4 in yellow: Row 2294 -> TF=3, ATR=14, Mult=5.75, Wait=4
# Row 5 in yellow: Row 2481 -> TF=3, ATR=15, Mult=4.75, Wait=4
# Row 6 in yellow: Row 8017 -> TF=4, ATR=13, Mult=4.5, Wait=7
# Row 7 in yellow: Row 10060 -> TF=4, ATR=17, Mult=5, Wait=7
# Row 8 in yellow: Row 12173 -> TF=5, ATR=5, Mult=4.5, Wait=5
# Row 9 in yellow: Row 24117 -> TF=7, ATR=5, Mult=3, Wait=3
# Row 10 in yellow: Row 25989 -> TF=7, ATR=13, Mult=3.5, Wait=5
# Row 11 in yellow: Row 31500 -> TF=8, ATR=11, Mult=3, Wait=5
# Row 12 in yellow: Row 32216 -> TF=8, ATR=14, Mult=3.25, Wait=6
# Row 13 in yellow: Row ? -> TF=9, ATR=7, Mult=2.75, Wait=8
# Row 14 in yellow: Row 37505 -> TF=9, ATR=11, Mult=2.75, Wait=4
# Row 15 in yellow: Row 43038 -> TF=10, ATR=9, Mult=2.5, Wait=4
# Row 16 in yellow: Row 50430 -> TF=11, ATR=15, Mult=2.5 or 2.75, Wait=4
# Row 17 in yellow: Row 52751 -> TF=11, ATR=25, Mult=2.75, Wait=4
# Row 18 in yellow: Row 63573 -> TF=13, ATR=20, Mult=2, Wait=2
# Row 19 in yellow: Row 73322 -> TF=15, ATR=10, Mult=3, Wait=5
# Row 20 in yellow: Row 74223 -> TF=15, ATR=14, Mult=2.5, Wait=4 or 6
# Row 21 in yellow: Row 77909 -> TF=15, ATR=30, Mult=2.25, Wait=5

row_indices = [
    206, 211, 225, 2294, 2481, 8017, 10060, 12173, 24117, 25989, 
    31500, 32216, 35505, 37505, 43038, 50430, 52751, 63573, 73322, 74223, 77909
]

matched_rows = []
for r_num in row_indices:
    idx = r_num - 2
    if 0 <= idx < len(df):
        r = df.iloc[idx]
        matched_rows.append(r)
        print(f"Excel Row {r_num:5d}: TF={r['timeframe']:2d}M, ATR={r['atr_length']:2d}, Mult={r['multiplier']:4.2f}, Wait={r['wait_candles']:2d} | Conf={r['confirmed_total']} (Buy={r['confirmed_buy']}, Sell={r['confirmed_sell']}), Pct={r['confirmation_pct']}%, Delay={r['avg_delay_min']}m")

df_matched = pd.DataFrame(matched_rows)
print(f"Total matched settings: {len(df_matched)}")
