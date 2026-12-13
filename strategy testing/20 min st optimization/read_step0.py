import json

with open(r'C:/Users/148/.gemini/antigravity/brain/3db1cf6a-d98e-4ede-ae38-8b15745a7876/.system_generated/logs/transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d.get('step_index') == 0:
            content = d.get('content')
            print(content[1500:3500])
