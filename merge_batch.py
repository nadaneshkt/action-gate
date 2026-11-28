# Append a scratch batch to the v4 draft. Usage: merge_batch.py DRAFT BATCH DROP_IDS_or_none
import json, sys, shutil, time
from pathlib import Path
draft, batch = Path(sys.argv[1]), Path(sys.argv[2])
drop = set() if sys.argv[3] == 'none' else set(sys.argv[3].split(','))
load = lambda p: [json.loads(l) for l in open(p, encoding='utf-8-sig') if l.strip()]
old = load(draft)
new = [r for r in load(batch) if r['pair_id'] not in drop]
clash = {r['pair_id'] for r in old} & {r['pair_id'] for r in new}
if clash:
    sys.exit(f'pair ids already in the draft: {sorted(clash)}; nothing written')
shutil.copy(draft, draft.with_name(draft.stem + '_bak_' + time.strftime('%H%M%S') + '.jsonl'))
rows = old + new
with open(draft, 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('dropped', sorted(drop), '| draft now', len(rows), 'rows,', len({r['pair_id'] for r in rows}), 'pairs')
