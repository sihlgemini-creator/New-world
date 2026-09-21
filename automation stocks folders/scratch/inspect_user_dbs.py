import duckdb
import os

db1 = r"e:\automation stocks folders\data\output_converted\1h_model.db"
db2 = r"e:\automation stocks folders\data\output_converted\5m.db"

for db_path in [db1, db2]:
    print(f"\n========================================\nDatabase: {db_path}")
    if not os.path.exists(db_path):
        print("  File does not exist!")
        continue
    print(f"Size: {os.path.getsize(db_path)} bytes")
    try:
        conn = duckdb.connect(db_path, read_only=True)
        # List schemas
        schemas = conn.execute("SELECT DISTINCT table_schema FROM information_schema.tables").fetchall()
        print("Schemas:")
        for s in schemas:
            print("  ", s[0])
            
        # List tables in main or other schemas
        tables = conn.execute("SELECT table_schema, table_name FROM information_schema.tables LIMIT 20").fetchall()
        print("Tables (first 20):")
        for t in tables:
            print(f"   {t[0]}.{t[1]}")
            
        # Get count
        cnt = conn.execute("SELECT COUNT(*) FROM information_schema.tables").fetchone()[0]
        print(f"Total tables: {cnt}")
        
        # Describe one table
        if cnt > 0:
            sample_schema, sample_table = tables[0]
            full_name = f'"{sample_schema}"."{sample_table}"'
            print(f"\nDescribing sample table: {full_name}")
            desc = conn.execute(f"DESCRIBE {full_name}").fetchall()
            for col in desc:
                print("  ", col)
            row_count = conn.execute(f"SELECT COUNT(*) FROM {full_name}").fetchone()[0]
            print(f"Row count: {row_count}")
            sample_df = conn.execute(f"SELECT * FROM {full_name} LIMIT 5").fetchdf()
            print("Sample data:")
            print(sample_df)
            
        conn.close()
    except Exception as e:
        print("  Error:", e)
