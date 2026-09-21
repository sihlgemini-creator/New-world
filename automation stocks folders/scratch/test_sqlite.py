import sqlite3
import duckdb
import os

db_path = r"e:\automation stocks folders\data\output_converted\5m.db"
print("File exists:", os.path.exists(db_path))
print("Size:", os.path.getsize(db_path))

# Method 1: Try SQLite3
print("\n--- Trying SQLite3 ---")
try:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # List tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 10")
    tables = cursor.fetchall()
    print("SQLite3 tables (first 10):", tables)
    cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'")
    cnt = cursor.fetchone()[0]
    print("SQLite3 total tables:", cnt)
    
    if cnt > 0:
        t_name = tables[0][0]
        cursor.execute(f"PRAGMA table_info({t_name})")
        print(f"Schema of {t_name} (sqlite3):", cursor.fetchall())
        cursor.execute(f"SELECT COUNT(*) FROM {t_name}")
        print(f"Row count of {t_name} (sqlite3):", cursor.fetchone()[0])
        cursor.execute(f"SELECT * FROM {t_name} LIMIT 3")
        print("Sample data:")
        print(cursor.fetchall())
    conn.close()
except Exception as e:
    print("SQLite3 failed:", e)

# Method 2: Try DuckDB
print("\n--- Trying DuckDB ---")
try:
    conn = duckdb.connect(db_path, read_only=True)
    # Check tables directly
    tables = conn.execute("SHOW TABLES").fetchall()
    print("DuckDB tables (first 10):", tables[:10])
    print("DuckDB total tables:", len(tables))
    conn.close()
except Exception as e:
    print("DuckDB failed:", e)
