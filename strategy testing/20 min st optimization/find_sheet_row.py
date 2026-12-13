import pandas as pd

xl = pd.ExcelFile('fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx')
for s in xl.sheet_names[1:]:
    df = pd.read_excel(xl, sheet_name=s, skiprows=26)
    sub = df[df['Trade Date'].astype(str).str.contains('2026-08-20')]
    if not sub.empty:
        r = sub.iloc[0]
        print(f"{s}: Trade #={r['Trade #']}, SelTime={r['Selection Time']}, EntryTS={r['Entry Timestamp']}, EntryPr={r['Entry Price']}")
