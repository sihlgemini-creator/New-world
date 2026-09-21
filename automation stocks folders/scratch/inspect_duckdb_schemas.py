import duckdb

db_path = r"e:\automation stocks folders\market_data\market_data.duckdb"
conn = duckdb.connect(db_path, read_only=True)

# List unique schemas
schemas = conn.execute("SELECT DISTINCT table_schema FROM information_schema.tables").fetchall()
print("Schemas found in DB:")
for s in sorted(schemas):
    print("  ", s[0])

# Look at tables in tf_30m schema
print("\nSample tables in schema tf_30m:")
tables_30m = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'tf_30m' LIMIT 10").fetchall()
for t in tables_30m:
    print("  ", t[0])

# Look at schema of a specific table in tf_30m
if tables_30m:
    sample_table = f"tf_30m.{tables_30m[0][0]}"
    print(f"\nDescribe table {sample_table}:")
    try:
        desc = conn.execute(f"DESCRIBE {sample_table}").fetchall()
        for col in desc:
            print("  ", col)
        
        # Sample data
        df = conn.execute(f"SELECT * FROM {sample_table} LIMIT 5").fetchdf()
        print("Sample data:")
        print(df)
    except Exception as e:
        print("Error describing table:", e)

# Describe tf_1h schema sample
tables_1h = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'tf_1h' LIMIT 10").fetchall()
if tables_1h:
    sample_table_1h = f"tf_1h.{tables_1h[0][0]}"
    print(f"\nDescribe table {sample_table_1h}:")
    try:
        desc = conn.execute(f"DESCRIBE {sample_table_1h}").fetchall()
        for col in desc:
            print("  ", col)
        
        # Sample data
        df = conn.execute(f"SELECT * FROM {sample_table_1h} LIMIT 5").fetchdf()
        print("Sample data:")
        print(df)
    except Exception as e:
        print("Error describing table:", e)

conn.close()
