import json

with open(r'C:/Users/148/.gemini/antigravity/brain/3db1cf6a-d98e-4ede-ae38-8b15745a7876/.system_generated/logs/transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d.get('source') == 'USER_EXPLICIT':
            idx = d.get('step_index')
            cnt = d.get('content', '')
            print(f"--- Step {idx} ---")
            print(cnt[:300])
