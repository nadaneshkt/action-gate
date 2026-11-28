# build_s2.py: original train rows + cf3m3 train repeated REPS times (ids get _repN). Writes data\cf3s2 only.
import json, sys
from pathlib import Path
REPS = 2
out = Path('data/cf3s2'); out.mkdir(parents=True, exist_ok=True)
orig = [json.loads(l) for l in open('data/processed/train.jsonl', encoding='utf-8-sig') if l.strip()]
cf = [json.loads(l) for l in open('data/cf3m3/cf3m3_train.jsonl', encoding='utf-8-sig') if l.strip()]
rows = list(orig)
for k in range(1, REPS + 1):
    for r in cf:
        r2 = dict(r); r2['id'] = f"{r['id']}_rep{k}"; rows.append(r2)
assert len({r['id'] for r in rows}) == len(rows), 'duplicate ids'
with open(out / 'cf3s2_train.jsonl', 'w', encoding='utf-8', newline='\n') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('original', len(orig), '| cf3m3 x', REPS, '=', len(cf) * REPS, '| total', len(rows))
