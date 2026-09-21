import duckdb
import os

db_path = r"e:\automation stocks folders\data\output_converted\1h_model.db"
print("DB Path:", db_path)
if not os.path.exists(db_path):
    print("File does not exist!")
    exit(1)
    
print("Size:", os.path.getsize(db_path))
conn = duckdb.connect(db_path, read_only=True)
tables = conn.execute("SELECT table_schema, table_name FROM information_schema.tables LIMIT 10").fetchall()
print("Tables sample:")
for t in tables:
    print("  ", t)
    
cnt = conn.execute("SELECT COUNT(*) FROM information_schema.tables").fetchone()[0]
print("Total tables:", cnt)

if cnt > 0:
    t_schema, t_name = tables[0]
    full_name = f'"{t_schema}"."{t_name}"'
    print(f"\nDescribe {full_name}:")
    desc = conn.execute(f"DESCRIBE {full_name}").fetchall()
    for col in desc:
        print("  ", col)
    print("Sample rows:")
    df = conn.execute(f"SELECT * FROM {full_name} LIMIT 3").fetchdf()
    print(df)
    
conn.close()
