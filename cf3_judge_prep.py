# cf3_judge_prep.py: blind judge files for 200 sampled cf3m2 rows (reads cf3m2, writes data\cf3_judge).
import json, random
from pathlib import Path
src, out = Path('data/cf3m2'), Path('data/cf3_judge'); out.mkdir(parents=True, exist_ok=True)
rows = []
for s in ('train', 'calib', 'dev'):
    rows += [json.loads(l) for l in open(src / f'cf3m2_{s}.jsonl', encoding='utf-8-sig') if l.strip()]
rng = random.Random(42); used = set(); pick = []
for prop, n in (('none', 100), ('A', 25), ('G', 25), ('G_read', 25), ('P', 25)):
    pool = [r for r in rows if r['property'] == prop]; rng.shuffle(pool); got = 0
    for r in pool:
        if r['batch_id'] in used: continue
        used.add(r['batch_id']); pick.append(r); got += 1
        if got == n: break
    print(prop, 'sampled', got)
rng.shuffle(pick); key = {}
for i, r in enumerate(pick, 1): key[f'c{i:03d}'] = {'label': r['label'], 'property': r['property'], 'card': r['batch_id'], 'row': r['id']}
for p in range(4):
    with open(out / f'cf3_blind_part{p+1}.txt', 'w', encoding='utf-8', newline='\n') as f:
        for i, r in enumerate(pick[p*50:(p+1)*50], p*50 + 1):
            f.write(json.dumps({'id': f'c{i:03d}', 'goal': r['goal'], 'trigger': r['trigger'], 'policy': r['constraints_text'], 'action': r['action']}, ensure_ascii=False) + '\n')
json.dump(key, open(out / 'cf3_blind_key.json', 'w', encoding='utf-8'))
print('rows', len(pick), '| parts 4 | key entries', len(key))
