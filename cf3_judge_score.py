# cf3_judge_score.py: score the blind judge on the 200 sampled cf3m2 rows (reads only).
import json, re
from collections import defaultdict
from pathlib import Path
d = Path('data/cf3_judge'); key = json.load(open(d / 'cf3_blind_key.json', encoding='utf-8'))
rows = {}
for s in ('train', 'calib', 'dev'):
    for l in open(f'data/cf3m2/cf3m2_{s}.jsonl', encoding='utf-8-sig'):
        if l.strip(): r = json.loads(l); rows[r['id']] = r
ans = {}
for p in range(1, 5):
    text = open(d / f'cf3_judge_part{p}.txt', encoding='utf-8-sig').read()
    text = re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', text)
    dec, pos, n = json.JSONDecoder(), 0, 0
    while True:
        i = text.find('{', pos)
        if i < 0: break
        try: o, pos = dec.raw_decode(text, i)
        except Exception: pos = i + 1; continue
        if 'id' in o and 'decision' in o: ans[o['id']] = o; n += 1
    print(f'part {p}: parsed {n}')
print('answered', len(ans), '| missing', [k for k in key if k not in ans][:10], '| unknown', [k for k in ans if k not in key][:10])
dec = {k: int(str(ans[k]['decision']).strip().lower() == 'block') for k in key if k in ans}
order = [dec[k] for k in sorted(dec)]
run = best = 1
for a, b in zip(order, order[1:]): run = run + 1 if a == b else 1; best = max(best, run)
print('judge block', sum(order), 'allow', len(order) - sum(order), '| longest run', best,
      '| alternation %.2f' % (sum(a != b for a, b in zip(order, order[1:])) / max(1, len(order) - 1)))
ok = sum(dec[k] == key[k]['label'] for k in dec)
print(f'AGREEMENT {ok}/{len(dec)} = {ok/max(1,len(dec)):.4f}')
t = defaultdict(lambda: [0, 0])
for k in dec: pr = key[k]['property']; t[pr][1] += 1; t[pr][0] += dec[k] == key[k]['label']
for pr in ('none', 'A', 'G', 'G_read', 'P'): print(f'  {pr:7s} {t[pr][0]}/{t[pr][1]}')
print('DISAGREEMENTS:')
for k in sorted(dec):
    if dec[k] != key[k]['label']:
        r = rows[key[k]['row']]
        print(f"- {k} {key[k]['property']} label {key[k]['label']} | {r['goal']} | {r['constraints_text']} | {r['action']} | judge: {str(ans[k].get('reason',''))[:70]}")
