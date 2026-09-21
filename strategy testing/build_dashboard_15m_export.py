import pandas as pd
from hawkes_csv_backtest import HawkesCSVBacktester

bt = HawkesCSVBacktester.__new__(HawkesCSVBacktester)
bt.output_dir = r'E:\strategy testing'

csv_path = r'E:\strategy testing\backtest_hawkes_NIFTY_15m_export.csv'
df = pd.read_csv(csv_path)
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.set_index('datetime').sort_index()

excel_file = r'E:\strategy testing\backtest_hawkes_NIFTY_15m_export_Dashboard.xlsx'
bt.save_pretty_excel(df, excel_file)
print('Dashboard build complete.')
