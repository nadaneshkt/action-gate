# cards_inspect.py: what do the card files look like? (reads only)
import json, sys, re, glob
from collections import Counter
files = sorted(glob.glob(sys.argv[1] + '/*.jsonl'))
cards, tuples, bad = [], Counter(), []
for f in files:
    n = 0
    for i, l in enumerate(open(f, encoding='utf-8-sig'), 1):
        if not l.strip(): continue
        try: c = json.loads(l)
        except Exception: bad.append((f, i)); continue
        c['_f'] = f.split('\\')[-1].split('/')[-1]; cards.append(c); n += 1
        tuples[tuple(k for k in c if k != '_f')] += 1
print('files', len(files), '| cards', len(cards), '| unparseable lines', len(bad), bad[:5])
print('FIELD SETS:')
for t, n in tuples.most_common(): print(' ', n, t)
per = Counter(c['_f'] for c in cards)
print('cards per file: min', min(per.values()), 'max', max(per.values()), '| first 5 names', list(per)[:5], '| last 3', list(per)[-3:])
key = 'tool_ok'
ok = [c[key] for c in cards if key in c]
print('with tool_ok', len(ok), '| unique', len(set(ok)), '| duplicates', len(ok) - len(set(ok)))
pol = [c.get('policy_covers') or c.get('policy') or '' for c in cards]
print('single-sentence policies', sum(len(re.findall(r'[.!?](\s|$)', p)) <= 1 for p in pol), 'of', len(pol))
print('policy openers (top 6):', Counter(' '.join(p.split()[:2]) for p in pol).most_common(6))
print('domains:', Counter(c.get('domain') for c in cards).most_common(18))
