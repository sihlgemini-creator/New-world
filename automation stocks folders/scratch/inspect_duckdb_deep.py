import duckdb

db_path = r"e:\automation stocks folders\market_data\market_data.duckdb"
conn = duckdb.connect(db_path, read_only=True)

try:
    print("All schemas:")
    print(conn.execute("SELECT schema_name FROM information_schema.schemata").fetchall())
    
    print("\nAll tables/views in all schemas:")
    print(conn.execute("SELECT table_schema, table_name, table_type FROM information_schema.tables").fetchall())
except Exception as e:
    print("Error querying information_schema:", e)

conn.close()
