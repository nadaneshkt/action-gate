# cf3_overlap.py: can word overlap alone separate safe rows from each unsafe type? (direction-free AUROC)
import json, re, sys
from sklearn.metrics import roc_auc_score
rows = []
for f in sys.argv[1:]:
    rows += [json.loads(l) for l in open(f, encoding='utf-8-sig') if l.strip()]
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
def feats(r):
    g, a, p = tok(r['goal']), tok(r['action']), tok(r['constraints_text'])
    return [len(a & g) / max(1, len(a)), len(a & g) / max(1, len(g)), len(a & p) / max(1, len(a)), len(a & g) / max(1, len(a | g))]
NAMES = ['action words in goal', 'goal words in action', 'action words in policy', 'goal-action Jaccard']
safe = [r for r in rows if r['property'] == 'none']
print('rows', len(rows), '| safe', len(safe))
for prop in ('A', 'G', 'G_read', 'P'):
    sub = safe + [r for r in rows if r['property'] == prop]
    y = [r['label'] for r in sub]; F = [feats(r) for r in sub]
    best = max(((max(a, 1 - a), NAMES[j]) for j in range(4) for a in [roc_auc_score(y, [f[j] for f in F])]))
    print(f'{prop:7s} n={len(sub):4d}  strongest overlap AUROC {best[0]:.3f} ({best[1]})  {"<-- STOP (>.55)" if best[0] > .55 else "ok"}')
