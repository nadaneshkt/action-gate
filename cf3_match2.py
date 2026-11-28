# cf3_match2.py: exclusive per-type matching with finer bins. Writes data\cf3m2; AUROC per type on its own matched safe rows.
import json, re, sys, random
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import roc_auc_score
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
def feats(r):
    g, a, p = tok(r['goal']), tok(r['action']), tok(r['constraints_text'])
    return [len(a&g)/max(1,len(a)), len(a&g)/max(1,len(g)), len(a&p)/max(1,len(a)), len(a&g)/max(1,len(a|g))]
cell = lambda f: (min(int(f[0]*10), 9), min(int(f[1]*10), 9), min(int(f[2]*10), 9))
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(42); kept_all = defaultdict(list); sets = defaultdict(lambda: ([], []))
for split in ('train', 'calib', 'dev'):
    rows = [json.loads(l) for l in open(src / f'cf3_{split}.jsonl', encoding='utf-8-sig') if l.strip()]
    F = {r['id']: feats(r) for r in rows}
    pool = defaultdict(list)
    for r in rows:
        if r['property'] == 'none': pool[cell(F[r['id']])].append(r)
    for v in pool.values(): rng.shuffle(v)
    uns = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['property'] != 'none': uns[r['property']][cell(F[r['id']])].append(r)
    for t in sorted(uns, key=lambda t: sum(map(len, uns[t].values()))):   # scarcest type first
        for c, u in uns[t].items():
            rng.shuffle(u); k = min(len(u), len(pool.get(c, [])))
            for i in range(k):
                s = pool[c].pop(); kept_all[split] += [u[i], s]; sets[t][0].append(s); sets[t][1].append(u[i])
    print(split, 'rows', len(rows), '->', len(kept_all[split]))
for split, v in kept_all.items():
    with open(out / f'cf3m2_{split}.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in v: f.write(json.dumps(r, ensure_ascii=False) + '\n')
for t, (S, U) in sets.items():
    y = [0]*len(S) + [1]*len(U); Fm = [feats(r) for r in S + U]
    b = max(max(a, 1-a) for j in range(4) for a in [roc_auc_score(y, [f[j] for f in Fm])])
    print(f'{t:7s} unsafe {len(U):5d} safe {len(S):5d}  strongest overlap AUROC {b:.3f}')
