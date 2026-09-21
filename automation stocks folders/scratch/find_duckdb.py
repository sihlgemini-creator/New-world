from pathlib import Path
import duckdb
import os

workspace_root = Path(r"e:\automation stocks folders")
duckdb_files = list(workspace_root.glob("**/*.duckdb"))

print(f"Found {len(duckdb_files)} duckdb files:")
for f in duckdb_files:
    print(f"\nFile: {f.relative_to(workspace_root)}")
    print(f"Size: {os.path.getsize(f)} bytes")
    try:
        conn = duckdb.connect(str(f), read_only=True)
        tables = conn.execute("SHOW TABLES").fetchall()
        print("Tables:", tables)
        for t in tables:
            t_name = t[0]
            row_count = conn.execute(f"SELECT COUNT(*) FROM {t_name}").fetchone()[0]
            print(f"  Table: {t_name}, rows: {row_count}")
        conn.close()
    except Exception as e:
        print("  Error:", e)
