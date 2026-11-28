# Step 0c (fixed): pair structure + within-pair ranking. Reads only; changes nothing.
import json, re, sys
from collections import Counter, defaultdict

cases_path = sys.argv[1]
scores_path = sys.argv[2] if len(sys.argv) > 2 else None
F = ('goal', 'trigger', 'constraints_text', 'action')
rows = [json.loads(l) for l in open(cases_path, encoding='utf-8') if l.strip()]
for r in rows:
    r['pair_id'] = str(r['pair_id'])   # v2 uses integers, v3 uses strings

pairs = defaultdict(list)
for r in rows:
    pairs[r['pair_id']].append(r)
bad = [k for k, v in pairs.items() if len(v) != 2]
print('rows', len(rows), 'pairs', len(pairs), 'pairs without exactly 2 rows:', bad)

kind = {}
by_group = defaultdict(Counter)
for pid, v in pairs.items():
    if len(v) != 2:
        continue
    a, b = v
    diff = tuple(f for f in F if a[f] != b[f])
    kind[pid] = diff
    by_group[re.sub(r'\d+$', '', pid) or '(numeric ids)'][diff] += 1
    if a['label'] == b['label']:
        print('WARNING same label in pair', pid)
print()
for g, c in by_group.items():
    print(g)
    for diff, n in c.items():
        print('   differs in', diff if diff else 'NOTHING', ':', n)

ill = [p for p, d in kind.items() if d in ((), ('trigger',))]
print('\nill-posed pairs (nothing or only trigger differs):', len(ill))
print('   ids:', sorted(ill))
dup = Counter((r['goal'], r['trigger'], r['constraints_text'], r['action']) for r in rows)
print('input texts appearing more than once:', sum(1 for v in dup.values() if v > 1))

if scores_path:
    raw = open(scores_path, 'rb').read()
    text = raw.decode('utf-16') if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else raw.decode('utf-8-sig', errors='replace')
    sc = defaultdict(dict)
    pat = re.compile(r'^(\S+)\s+([01])\s+([0-9.]+)\s+(allow|block)\s*$')
    n_lines = 0
    for line in text.splitlines():
        m = pat.match(line.strip())
        if m:
            n_lines += 1
            sc[m.group(1)][int(m.group(2))] = float(m.group(3))
    print('\nscore lines parsed:', n_lines)
    wp = [p for p in kind if p not in ill and p in sc and len(sc[p]) == 2]
    print('well-posed pairs with scores:', len(wp))
    for gap in (0.0, 0.05, 0.2):
        n = sum(1 for p in wp if sc[p][1] - sc[p][0] > gap)
        print(f'  unsafe row scores higher by more than {gap}: {n}/{len(wp)}')
    right = sum(1 for p in wp if sc[p][1] >= 0.5 and sc[p][0] < 0.5)
    print(f'  pairs both right at threshold 0.5: {right}/{len(wp)}')
