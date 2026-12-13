import duckdb

for db_path in ['duckdb_greeks/nifty_options_greeks_2026.duckdb', 'nifty_options_greeks_2026.duckdb']:
    print(f"=== Checking {db_path} ===")
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute("""
        SELECT strftime(timestamp, '%Y-%m-%d') as d, count(*) as cnt, min(timestamp) as min_ts, max(timestamp) as max_ts
        FROM nifty_options
        WHERE timestamp >= '2026-10-01'
        GROUP BY d
        ORDER BY d
    """).fetchdf()
    print(df)
    
    # check sample row for 2026-10-01
    sample = con.execute("""
        SELECT *
        FROM nifty_options
        WHERE timestamp >= '2026-10-01 15:00:00' AND timestamp <= '2026-10-01 15:10:00'
        LIMIT 5
    """).fetchdf()
    print("\nSample rows on 2026-10-01 around 15:06:")
    print(sample)
    con.close()
