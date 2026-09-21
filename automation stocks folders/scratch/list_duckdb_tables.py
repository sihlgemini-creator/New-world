import duckdb
import os

db_path = os.path.join("market_data", "market_data.duckdb")
print("Database path:", db_path)
print("Exists:", os.path.exists(db_path))

if os.path.exists(db_path):
    conn = duckdb.connect(db_path, read_only=True)
    try:
        # Get schemas
        schemas = conn.execute("SELECT schema_name FROM information_schema.schemata").fetchall()
        print("\nSchemas:")
        for schema in schemas:
            print("-", schema[0])
            
        # Get table count per schema
        print("\nTable counts per schema:")
        res = conn.execute("""
            SELECT table_schema, count(*) 
            FROM information_schema.tables 
            GROUP BY table_schema
        """).fetchall()
        for r in res:
            print(f"- Schema '{r[0]}': {r[1]} tables")
            
        # Show tables in one of the schemas
        for r in res:
            schema = r[0]
            if schema not in ('information_schema', 'pg_catalog', 'system_metadata'):
                tables = conn.execute(f"SELECT table_name FROM information_schema.tables WHERE table_schema = ? LIMIT 5", [schema]).fetchall()
                print(f"\nSample tables in '{schema}':")
                for t in tables:
                    # check structure
                    col_info = conn.execute(f"DESCRIBE \"{schema}\".\"{t[0]}\"").fetchall()
                    cols = [f"{c[0]} ({c[1]})" for c in col_info]
                    cnt = conn.execute(f"SELECT count(*) FROM \"{schema}\".\"{t[0]}\"").fetchone()[0]
                    print(f"  - {t[0]}: {cnt} rows, columns: {', '.join(cols)}")
    finally:
        conn.close()
