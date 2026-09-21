import duckdb
import os

db_path = r"e:\automation stocks folders\market_data\market_data.duckdb"
print("DB size:", os.path.getsize(db_path))

conn = duckdb.connect(db_path, read_only=True)
tables = conn.execute("SHOW TABLES").fetchall()
print("Tables:", tables)

for t in tables:
    t_name = t[0]
    print(f"\nTable: {t_name}")
    try:
        schema = conn.execute(f"DESCRIBE {t_name}").fetchall()
        print("Schema:")
        for col in schema:
            print("  ", col)
        row_count = conn.execute(f"SELECT COUNT(*) FROM {t_name}").fetchone()[0]
        print(f"Row count: {row_count}")
        
        # Sample rows
        sample = conn.execute(f"SELECT * FROM {t_name} LIMIT 3").fetchdf()
        print("Sample rows:")
        print(sample)
    except Exception as e:
        print("Error describing table:", e)

conn.close()
