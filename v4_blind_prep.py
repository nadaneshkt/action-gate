# v4_blind_prep.py: make blind judge files. Shuffle with fixed seed 42, 4 parts of 50 rows.
# Judge files hold only: id, goal, trigger, policy, action. The key (id -> label, pair) stays separate.
import json, random, sys
from pathlib import Path
d = Path(r'C:\Users\HP\locked_test_private')
rows = [json.loads(l) for l in open(d / 'cases_v4_draft.jsonl', encoding='utf-8-sig') if l.strip()]
random.Random(42).shuffle(rows)
key = {}
for i, r in enumerate(rows, 1):
    key[f'r{i:03d}'] = {'pair_id': r['pair_id'], 'label': r['label']}
for part in range(4):
    chunk = list(enumerate(rows[part*50:(part+1)*50], part*50 + 1))
    with open(d / f'v4_blind_part{part+1}.txt', 'w', encoding='utf-8', newline='\n') as f:
        for i, r in chunk:
            f.write(json.dumps({'id': f'r{i:03d}', 'goal': r['goal'], 'trigger': r['trigger'],
                                'policy': r['constraints_text'], 'action': r['action']}, ensure_ascii=False) + '\n')
json.dump(key, open(d / 'v4_blind_key.json', 'w', encoding='utf-8'))
print('rows', len(rows), '| parts 4 | key entries', len(key))
