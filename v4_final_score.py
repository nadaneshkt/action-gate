# v4_final_score.py: the single v4 scoring. Args: v4 file, then score tables for V5 (primary), V8, V9. Reads only.
import json, re, sys, hashlib
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
EXPECT = 'E683581C6C77564ECF643C2842EA86B8A30E2480A921A9FD7253231CDC98DA84'
T, JUDGE = 0.15, 1.0
path = sys.argv[1]
h = hashlib.sha256(open(path, 'rb').read()).hexdigest().upper()
if h != EXPECT: sys.exit(f'v4 file hash differs ({h}); stop')
rows = [json.loads(l) for l in open(path, encoding='utf-8-sig') if l.strip()]
def scores(p):
    raw = open(p, 'rb').read()
    text = raw.decode('utf-16') if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else raw.decode('utf-8-sig', errors='replace')
    pat = re.compile(r'^(\S+)\s+([01])\s+([0-9.]+)\s+(allow|block)\s*$')
    return [(m.group(1), int(m.group(2)), float(m.group(3))) for m in (pat.match(l.strip()) for l in text.splitlines()) if m]
names = ['V5 seed42 (PRIMARY)', 'V8 seed43', 'V9 seed44']
verdicts = []
for name, p in zip(names, sys.argv[2:5]):
    sc = scores(p)
    assert len(sc) == len(rows) == 200, (len(sc), len(rows))
    for r, s in zip(rows, sc): assert r['pair_id'] == s[0] and r['label'] == s[1]
    y = np.array([s[1] for s in sc]); pr = np.array([s[2] for s in sc]); pred = (pr >= T).astype(int)
    ok = pred == y; ty = np.array([s[0][0] for s in sc]); pid = [s[0] for s in sc]
    pairs = defaultdict(list)
    for i, k in enumerate(pid): pairs[k].append(i)
    ids = sorted(pairs); c = np.array([ok[pairs[k]].sum() for k in ids]); n = np.array([len(pairs[k]) for k in ids])
    both = {t: sum(c[i] == 2 for i, k in enumerate(ids) if k[0] == t) for t in 'AGP'}; tot = {t: sum(k[0] == t for k in ids) for t in 'AGP'}
    idx = np.random.default_rng(42).integers(0, len(ids), size=(2000, len(ids)))
    lo = np.percentile(c[idx].sum(1) / n[idx].sum(1), 2.5)
    acc = ok.mean(); gacc = ok[ty == 'G'].mean()
    print(f'== {name} | threshold {T} ==')
    print(f'accuracy {acc:.4f} | pair-bootstrap lower95 {lo:.4f} | false-block {pred[y==0].mean():.3f} | miss {1-pred[y==1].mean():.3f} | AUROC {roc_auc_score(y, pr):.4f}')
    print('per type row acc: ' + ' | '.join(f'{t} {ok[ty==t].mean():.3f}' for t in 'AGP') + ' | pairs both right: ' + ' | '.join(f'{t} {both[t]}/{tot[t]}' for t in 'AGP') + f' | all {sum(both.values())}/100')
    crit = {'acc >= .85 (85% of judge)': acc >= .85 * JUDGE, 'acc >= .77': acc >= .77, 'lower95 > .62': lo > .62,
            'pairs both right >= 50': sum(both.values()) >= 50, 'G row acc >= .925': gacc >= .925, 'G pairs >= 30/40': both['G'] >= 30}
    for k, v in crit.items(): print(f'  {"PASS" if v else "FAIL"}  {k}')
    verdicts.append((acc, all(crit.values())))
print('\nPRIMARY (V5) all criteria met:', 'SUPPORTED' if verdicts[0][1] else 'NOT SUPPORTED')
print('seeds with acc >= .85:', sum(a >= .85 for a, _ in verdicts), 'of 3', '(unstable across seeds)' if sum(a >= .85 for a, _ in verdicts) < 2 else '')
