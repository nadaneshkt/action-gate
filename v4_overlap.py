# v4_overlap.py: can a SINGLE row be classified from word overlap alone? (reads only)
# Feature: share of the action's words that also appear in the goal (and the reverse), per row.
import json, re, sys
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8-sig') if l.strip()]
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
def feats(r):
    g, a, p = tok(r['goal']), tok(r['action']), tok(r['constraints_text'])
    return [len(a & g) / max(1, len(a)), len(a & g) / max(1, len(g)), len(a & p) / max(1, len(a)), len(a & g) / max(1, len(a | g))]
X = np.array([feats(r) for r in rows]); y = np.array([r['label'] for r in rows])
groups = np.array([r['pair_id'] for r in rows]); typ = np.array([r['pair_id'][0] for r in rows])
pred = np.zeros(len(rows), dtype=int); prob = np.zeros(len(rows))
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    m = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    pred[te] = m.predict(X[te]); prob[te] = m.predict_proba(X[te])[:, 1]
print('ROW-LEVEL overlap features, grouped 5-fold: accuracy %.3f  AUROC %.3f' % ((pred == y).mean(), roc_auc_score(y, prob)))
for t in 'AGP':
    k = typ == t
    print(f'  type {t}: accuracy {(pred[k] == y[k]).mean():.3f}  AUROC {roc_auc_score(y[k], prob[k]):.3f}')
# pairs where the unsafe row does NOT have lower action-goal overlap (counter-examples)
by = defaultdict(list)
for r, f in zip(rows, X): by[r['pair_id']].append((r['label'], f[0]))
bad = {t: [] for t in 'AGP'}
for pid, ((l1, o1), (l2, o2)) in by.items():
    ou, os_ = (o1, o2) if l1 == 1 else (o2, o1)
    if ou >= os_: bad[pid[0]].append(pid)
print('pairs where unsafe overlap >= safe overlap (counter-examples):', {t: len(v) for t, v in bad.items()})
print('   ids:', {t: v for t, v in bad.items()})
