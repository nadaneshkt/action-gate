# Merge good G pairs into the v4 draft. Drops G04/G07/G08 (old versions) and G10; adds the fixed ones.
import json, sys
from pathlib import Path
d = Path(r'C:\Users\HP\locked_test_private')
out = d / 'cases_v4_draft.jsonl'
if out.exists():
    sys.exit('cases_v4_draft.jsonl already exists; not overwriting. Tell me what it contains.')
def load(p):
    return [json.loads(l) for l in open(d / p, encoding='utf-8-sig') if l.strip()]
drop = {'G04', 'G07', 'G08', 'G10'}
rows = [r for r in load('batchG1_scratch.jsonl') if r['pair_id'] not in drop] + load('batchG1_fix.jsonl')
rows.sort(key=lambda r: r['pair_id'])
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('wrote', len(rows), 'rows,', len({r['pair_id'] for r in rows}), 'pairs')

