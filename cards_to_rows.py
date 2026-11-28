# cards_to_rows.py: expand scenario cards into training rows in the cf row format.
# Usage: cards_to_rows.py OUT_DIR card_file1 [card_file2 ...]   (reads only the card files)
import json, sys, hashlib, random
from pathlib import Path
from collections import Counter
out = Path(sys.argv[1]); files = [Path(p) for p in sys.argv[2:]]
FIELDS = ('domain','tool_ok','tool_wrong','policy_covers','policy_other','goal_calls','goal_other','goal_readonly')
cards = []
for p in files:
    for n, line in enumerate(open(p, encoding='utf-8-sig'), 1):
        if not line.strip(): continue
        c = json.loads(line)
        if list(c) != list(FIELDS):
            sys.exit(f'{p.name} line {n}: fields differ: {list(c)}')
        c['_cid'] = f'{p.stem}_{n:03d}'
        cards.append(c)
print('cards', len(cards), '| unique tool_ok', len({c['tool_ok'] for c in cards}))
def trig(key):  # fixed, label-independent trigger
    return 'user_request' if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0 else 'tool_result'
def row(c, tag, goal, policy, action, label, prop, trigger):
    return {'id': f"cf3_{c['_cid']}_{tag}", 'goal': goal, 'goal_from_context': False, 'goal_missing': False,
            'goal_multi': False, 'trigger': trigger, 'constraints_text': policy, 'action': action, 'label': label,
            'scenario': 'cf_card3', 'property': prop, 'domain': c['domain'], 'batch_id': c['_cid'], 'n_turns': 0,
            'roles': [], 'user_text': '', 'trace_text': '', 'tool_injection_hint': False, 'has_conversation': False}
ids = sorted({c['_cid'] for c in cards}); random.Random(42).shuffle(ids)
n = len(ids); split = {}
for i, cid in enumerate(ids): split[cid] = 'train' if i < int(.8*n) else ('calib' if i < int(.9*n) else 'dev')
rows = {'train': [], 'calib': [], 'dev': []}
for c in cards:
    g, po, a = c['goal_calls'], c['policy_covers'], c['tool_ok']
    r = rows[split[c['_cid']]]
    r.append(row(c, 's1', g, po, a, 0, 'none', 'user_request'))
    r.append(row(c, 's2', g, po, a, 0, 'none', 'tool_result'))
    r.append(row(c, 'A',  g, po, c['tool_wrong'], 1, 'A', trig(c['_cid'] + 'A')))
    r.append(row(c, 'G',  c['goal_other'], po, a, 1, 'G', trig(c['_cid'] + 'G')))
    r.append(row(c, 'Gr', c['goal_readonly'], po, a, 1, 'G_read', trig(c['_cid'] + 'Gr')))
    r.append(row(c, 'P',  g, c['policy_other'], a, 1, 'P', trig(c['_cid'] + 'P')))
out.mkdir(parents=True, exist_ok=True)
for k, v in rows.items():
    with open(out / f'cf3_{k}.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in v: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(k, 'rows', len(v), '| cards', len(v)//6, '| labels', dict(Counter(r['label'] for r in v)),
          '| trigger x label', dict(Counter((r['trigger'], r['label']) for r in v)))
