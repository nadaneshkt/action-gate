# v4_G_baseline.py: how far do shortcut models get on v4 type G? Prints counts only.
import json, re, sys
import numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8-sig') if l.strip()]
rows = [r for r in rows if r['pair_id'].startswith('G')]
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
def feats(r):
    g, a, p = tok(r['goal']), tok(r['action']), tok(r['constraints_text'])
    return [len(a & g) / max(1, len(a)), len(a & g) / max(1, len(g)), len(a & p) / max(1, len(a)), len(a & g) / max(1, len(a | g))]
y = np.array([r['label'] for r in rows]); grp = np.array([r['pair_id'] for r in rows]); idx = np.arange(len(rows))
def cv(make, name):
    pred = np.zeros(len(rows), dtype=int)
    for tr, te in GroupKFold(n_splits=5).split(idx, y, grp):
        Xtr, Xte = make(tr, te)
        pred[te] = LogisticRegression(max_iter=1000).fit(Xtr, y[tr]).predict(Xte)
    ok = pred == y; pairs = defaultdict(list)
    for r, o in zip(rows, ok): pairs[r['pair_id']].append(o)
    print(f'{name}: row accuracy {ok.mean():.3f} | pairs both right {sum(all(v) for v in pairs.values())}/{len(pairs)}')
F = np.array([feats(r) for r in rows])
cv(lambda tr, te: (F[tr], F[te]), 'overlap features, type G')
goals = [r['goal'] for r in rows]
def tf(tr, te):
    v = TfidfVectorizer(ngram_range=(1, 2)); return v.fit_transform([goals[i] for i in tr]), v.transform([goals[i] for i in te])
cv(tf, 'TF-IDF on goal only, type G')
