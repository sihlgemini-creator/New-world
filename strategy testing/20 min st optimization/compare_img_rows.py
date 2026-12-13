import pandas as pd
df = pd.read_excel('fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx', sheet_name='3M ATR15 M4.75 W4', skiprows=26)
sub = df.loc[1032:1077]
img_trades = [1033, 1034, 1036, 1037, 1039, 1040, 1041, 1042, 1043, 1044, 1045, 1047, 1048, 1052, 1053, 1056, 1057, 1060, 1062, 1064, 1065, 1068, 1075, 1076, 1077, 1078]
for idx, r in sub.iterrows():
    in_img = r['Trade #'] in img_trades
    mark = '*** IN IMG ***' if in_img else '--- NOT IN IMG ---'
    print(f"{r['Trade #']} {r['Signal Direction']} {r['Trade Date']} {r['Entry Timestamp']} Entry={r['Entry Price']} ExitType={r['Exit Type']} PnL={r['Option PnL']} Outcome={r['Trade Outcome']} {mark}")
