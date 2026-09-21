import duckdb

db_path = r"e:\automation stocks folders\market_data\market_data.duckdb"
conn = duckdb.connect(db_path, read_only=True)

# Count tables in master_15m
tables = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'master_15m'").fetchall()
print(f"Total tables in schema master_15m: {len(tables)}")
if len(tables) > 0:
    print("First 10 tables:")
    for t in tables[:10]:
        print("  ", t[0])
    
    # Describe first table
    t_name = tables[0][0]
    full_name = f'"master_15m"."{t_name}"'
    print(f"\nDescribing table {full_name}:")
    try:
        desc = conn.execute(f"DESCRIBE {full_name}").fetchall()
        for col in desc:
            print("  ", col)
        
        row_count = conn.execute(f"SELECT COUNT(*) FROM {full_name}").fetchone()[0]
        print(f"Row count: {row_count}")
        
        # Sample data
        df = conn.execute(f"SELECT * FROM {full_name} LIMIT 5").fetchdf()
        print("Sample data:")
        print(df)
    except Exception as e:
        print("Error:", e)

conn.close()
