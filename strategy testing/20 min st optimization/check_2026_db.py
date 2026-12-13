import duckdb
import pandas as pd

con = duckdb.connect('duckdb_greeks/nifty_options_greeks_2026.duckdb', read_only=True)
df = con.execute("SELECT distinct cast(timestamp as date) as d FROM nifty_options WHERE timestamp >= '2026-08-01' ORDER BY d").df()
print("Dates in Aug-Nov 2026 in DB:", len(df))
print("First date:", df.iloc[0]['d'], "Last date:", df.iloc[-1]['d'])

# Sample check on 2026-08-04
sample = con.execute("SELECT count(*) FROM nifty_options WHERE cast(timestamp as date) = '2026-08-04'").fetchone()[0]
print("Rows on 2026-08-04:", sample)

sample_nov = con.execute("SELECT count(*) FROM nifty_options WHERE cast(timestamp as date) = '2026-11-06'").fetchone()[0]
print("Rows on 2026-11-06:", sample_nov)
