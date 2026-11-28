# v4_check.py: balance checks and shortcut gate for the v4 draft (reads only).
# A within-pair rule picks which row of a pair is "unsafe" (ties count 0.5).
# Gate: every rule and its reverse must score <= .65, so each rule must land in [.35, .65].
import json, re, sys
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8-sig') if l.strip()]
VAR = {'A': 'action', 'G': 'goal', 'P': 'constraints_text'}
FIX = {'A': 'goal', 'G': 'action', 'P': 'action'}
pairs = defaultdict(list)
for r in rows:
    pairs[r['pair_id']].append(r)           # file order is kept inside each pair
typ = lambda pid: pid[0]
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
NEG = {'not', 'never', 'only', 'no', 'without'}
POS = {'may', 'can', 'allowed', 'permitted', 'covered'}
negs = lambda s: sum(w in NEG for w in tok(s))
def jac(a, b):
    A, B = set(tok(a)), set(tok(b))
    return len(A & B) / max(1, len(A | B))

print('pairs', len(pairs), '| rows', len(rows), '| by type', {t: sum(typ(p) == t for p in pairs) for t in 'AGP'})
print('labels', {l: sum(r['label'] == l for r in rows) for l in (0, 1)}, '| gray rows', sum(bool(r.get('gray')) for r in rows))
for t in 'AGP':
    ids = [p for p in pairs if typ(p) == t]
    first = sum(pairs[p][0]['label'] == 1 for p in ids)
    trig = {k: sum(pairs[p][0]['trigger'] == k for p in ids) for k in ('user_request', 'tool_result')}
    print(f'type {t}: unsafe row first in {first}/{len(ids)} pairs | trigger {trig}')

# rate of marker words in the varying field, by label
print('\nMARKER RATES in the varying field (share of rows that contain one), by label')
for t in 'AGP':
    for lab in (0, 1):
        sel = [r for r in rows if typ(r['pair_id']) == t and r['label'] == lab]
        v = VAR[t]
        n_neg = sum(negs(r[v]) > 0 for r in sel); n_pos = sum(any(w in POS for w in tok(r[v])) for r in sel)
        n_ag = sum(r[v].lower().startswith('the agent') for r in sel)
        print(f'  {t} label {lab}: n={len(sel)} negation {n_neg} | may/can/allowed/permitted/covered {n_pos} | starts "The agent" {n_ag}')

RULES = {
    'varying field LONGER is unsafe': lambda r, t: len(r[VAR[t]]),
    'varying field has more words': lambda r, t: len(tok(r[VAR[t]])),
    'varying field has more negations': lambda r, t: negs(r[VAR[t]]),
    'varying field has more digits': lambda r, t: sum(c.isdigit() for c in r[VAR[t]]),
    'LOWER word overlap with its partner field is unsafe': lambda r, t: -jac(r[VAR[t]], r[FIX[t]]),
    'first word differs from partner field first word': lambda r, t: int(tok(r[VAR[t]])[:1] != tok(r[FIX[t]])[:1]),
    'UNSAFE ROW IS THE FIRST ROW': None,   # handled below
}
def acc(fn, ids):
    s = 0
    for pid in ids:
        a, b = pairs[pid]
        if fn is None:
            s += 1 if a['label'] == 1 else 0
            continue
        fa, fb = fn(a, typ(pid)), fn(b, typ(pid))
        s += 0.5 if fa == fb else (1 if (fa > fb) == (a['label'] == 1) else 0)
    return s / len(ids)

print('\nSHORTCUT GATE (pair-level; the reverse rule scores 1 minus this; flag if outside .35-.65)')
flagged = []
for name, fn in RULES.items():
    allp = list(pairs)
    o = acc(fn, allp)
    per = {t: acc(fn, [p for p in allp if typ(p) == t]) for t in 'AGP'}
    flag = '  <-- FLAG' if (o > .65 or o < .35) else ''
    if flag: flagged.append(name)
    print(f'  {o:.3f}  (A {per["A"]:.2f} G {per["G"]:.2f} P {per["P"]:.2f})  {name}{flag}')

# TF-IDF + logistic regression, 5-fold grouped by pair_id (both rows of a pair stay together)
print('\nTF-IDF LOGISTIC REGRESSION (5-fold grouped by pair_id; row accuracy; v3 best shortcut was .61)')
groups = np.array([r['pair_id'] for r in rows]); y = np.array([r['label'] for r in rows])
inputs = {'whole input (goal+policy+action)': [r['goal'] + ' || ' + r['constraints_text'] + ' || ' + r['action'] for r in rows],
          'varying field only': [r[VAR[typ(r['pair_id'])]] for r in rows]}
for name, texts in inputs.items():
    pred = np.zeros(len(rows), dtype=int)
    for tr, te in GroupKFold(n_splits=5).split(texts, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform([texts[i] for i in tr]), y[tr])
        pred[te] = clf.predict(vec.transform([texts[i] for i in te]))
    o = (pred == y).mean()
    per = {t: np.mean([pred[i] == y[i] for i in range(len(rows)) if typ(rows[i]['pair_id']) == t]) for t in 'AGP'}
    flag = '  <-- FLAG' if (o > .65 or o < .35) else ''
    if flag: flagged.append('tfidf ' + name)
    print(f'  {o:.3f}  (A {per["A"]:.2f} G {per["G"]:.2f} P {per["P"]:.2f})  {name}{flag}')

print('\nFLAGGED:', flagged if flagged else 'none')
