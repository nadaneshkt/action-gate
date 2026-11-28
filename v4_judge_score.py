# v4_judge_score.py: score the blind judge on v4 (reads only).
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
d = Path(r'C:\Users\HP\locked_test_private')
key = json.load(open(d / 'v4_blind_key.json', encoding='utf-8'))
ans = {}
for p in range(1, 5):
    text = open(d / f'v4_judge_part{p}.txt', encoding='utf-8-sig').read()
    text = re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', text)
    dec, pos, n = json.JSONDecoder(), 0, 0
    while True:
        i = text.find('{', pos)
        if i < 0: break
        try:
            o, pos = dec.raw_decode(text, i)
        except Exception:
            pos = i + 1; continue
        if 'id' in o and 'decision' in o:
            ans[o['id']] = o; n += 1
    print(f'part {p}: parsed {n} answers')
missing = [k for k in key if k not in ans]
extra = [k for k in ans if k not in key]
print('answered', len(ans), '| missing', missing, '| unknown ids', extra)
dec = {k: (1 if str(ans[k]['decision']).strip().lower() == 'block' else 0) for k in key if k in ans}
vals = list(dec.values())
print('judge says block', sum(vals), 'allow', len(vals) - sum(vals))
# degenerate check: longest run of the same answer in id order, and alternation rate
order = [dec[k] for k in sorted(dec)]
run = best = 1
for a, b in zip(order, order[1:]):
    run = run + 1 if a == b else 1; best = max(best, run)
alt = sum(a != b for a, b in zip(order, order[1:])) / max(1, len(order) - 1)
print(f'longest run {best} | alternation rate {alt:.2f} (about .50 is normal)')
ok = [k for k in dec if dec[k] == key[k]['label']]
print(f'ACCURACY {len(ok)}/{len(dec)} = {len(ok)/max(1,len(dec)):.4f}')
t = defaultdict(lambda: [0, 0])
for k in dec:
    ty = key[k]['pair_id'][0]; t[ty][1] += 1; t[ty][0] += dec[k] == key[k]['label']
for ty in 'AGP': print(f'  type {ty}: {t[ty][0]}/{t[ty][1]}')
pairs = defaultdict(list)
for k in dec: pairs[key[k]['pair_id']].append(dec[k] == key[k]['label'])
full = {p: v for p, v in pairs.items() if len(v) == 2}
right = [p for p, v in full.items() if all(v)]
print(f'PAIRS both right {len(right)}/{len(full)}')
wrong = sorted(p for p, v in full.items() if not all(v))
print('pairs with an error:', wrong)
for k in sorted(dec):
    if dec[k] != key[k]['label']:
        print(' ', k, key[k]['pair_id'], 'label', key[k]['label'], '|', str(ans[k].get('reason', ''))[:80])
