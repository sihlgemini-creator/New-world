import os

log_path = r"C:\Users\148\.gemini\antigravity-ide\brain\f5d4d62a-6e33-49ee-9b10-57f2c69dbe8d\.system_generated\tasks\task-339.log"
print("Log path:", log_path)
print("Exists:", os.path.exists(log_path))
if os.path.exists(log_path):
    print("Size:", os.path.getsize(log_path))
    with open(log_path, 'r') as f:
        print("Content:")
        print(f.read())
