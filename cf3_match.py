# cf3_match.py: overlap-matched subsampling. Per split and unsafe type, within each overlap cell
# keep equal numbers of safe and unsafe rows. Prints survivors and the overlap AUROC by type.
import json, re, sys, random
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import roc_auc_score
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
def feats(r):
    g, a, p = tok(r['goal']), tok(r['action']), tok(r['constraints_text'])
    return [len(a & g)/max(1, len(a)), len(a & g)/max(1, len(g)), len(a & p)/max(1, len(a)), len(a & g)/max(1, len(a | g))]
cell = lambda f: (min(int(f[0]*5), 4), min(int(f[3]*5), 4))
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(42); allk = []
for split in ('train', 'calib', 'dev'):
    rows = [json.loads(l) for l in open(src / f'cf3_{split}.jsonl', encoding='utf-8-sig') if l.strip()]
    F = {r['id']: feats(r) for r in rows}
    safe = defaultdict(list); uns = {t: defaultdict(list) for t in ('A', 'G', 'G_read', 'P')}
    for r in rows:
        (safe if r['property'] == 'none' else uns[r['property']])[cell(F[r['id']])].append(r['id']) if r['property'] == 'none' else uns[r['property']][cell(F[r['id']])].append(r['id'])
    keep = set()
    for t in uns:
        for c, u in uns[t].items():
            s = safe.get(c, []); rng.shuffle(u); s = s[:]; rng.shuffle(s)
            k = min(len(u), len(s)); keep.update(u[:k]); keep.update(s[:k])
    kept = [r for r in rows if r['id'] in keep]
    with open(out / f'cf3m_{split}.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(split, 'rows', len(rows), '->', len(kept), '| safe', sum(r['label'] == 0 for r in kept), 'unsafe', sum(r['label'] == 1 for r in kept))
    allk += kept
S = [r for r in allk if r['property'] == 'none']
NAMES = ['action in goal', 'goal in action', 'action in policy', 'jaccard']
for t in ('A', 'G', 'G_read', 'P'):
    sub = S + [r for r in allk if r['property'] == t]
    if len({r['label'] for r in sub}) < 2: print(t, 'no rows left'); continue
    y = [r['label'] for r in sub]; Fm = [feats(r) for r in sub]
    b = max(max(a, 1-a) for j in range(4) for a in [roc_auc_score(y, [f[j] for f in Fm])])
    print(f'{t:7s} unsafe rows {sum(r["property"] == t for r in sub):5d}  strongest overlap AUROC {b:.3f}')
