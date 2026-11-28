import json
from pathlib import Path
bad = {'c023','c128','c137','c159','c171'}
key = json.load(open('data/cf3_judge/cf3_blind_key.json', encoding='utf-8'))
drop = {key[k]['row'] for k in bad}
out = Path('data/cf3m3'); out.mkdir(exist_ok=True)
for s in ('train', 'calib', 'dev'):
    rows = [json.loads(l) for l in open(f'data/cf3m2/cf3m2_{s}.jsonl', encoding='utf-8-sig') if l.strip()]
    kept = [r for r in rows if r['id'] not in drop]
    with open(out / f'cf3m3_{s}.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(s, len(rows), '->', len(kept))
