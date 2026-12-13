import pandas as pd

df = pd.read_excel('fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx', sheet_name='3M ATR15 M4.75 W4', skiprows=26)
sub = df.iloc[1030:1085]
for idx, r in sub.iterrows():
    print(f"{r['Trade #']}\t{r['Signal Direction']}\t{r['Trade Date']}\t{r['Selection Time']}\t{r['Entry Timestamp']}\t{r['Entry Price']}\t{r['Sell Leg']}")
