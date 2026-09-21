import duckdb
import os

db_path = os.path.join("market_data", "market_data.duckdb")
if os.path.exists(db_path):
    conn = duckdb.connect(db_path, read_only=True)
    try:
        print("--- master_15m.RELIANCE Sample ---")
        res_15m = conn.execute("SELECT Datetime FROM master_15m.RELIANCE ORDER BY Datetime LIMIT 30").fetchall()
        for r in res_15m:
            print(r[0])
            
        print("\n--- tf_4h.RELIANCE Sample ---")
        res_4h = conn.execute("SELECT Datetime FROM tf_4h.RELIANCE ORDER BY Datetime LIMIT 15").fetchall()
        for r in res_4h:
            print(r[0])
    finally:
        conn.close()
