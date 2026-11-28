# thr_sweep.py: accuracy vs decision threshold on v2 scored rows and v3 well-posed rows. Reads saved score tables only.
import json, re, sys
from collections import defaultdict
def load_scores(path):
    raw = open(path, 'rb').read()
    text = raw.decode('utf-16') if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else raw.decode('utf-8-sig', errors='replace')
    pat = re.compile(r'^(\S+)\s+([01])\s+([0-9.]+)\s+(allow|block)\s*$')
    return [(m.group(1), int(m.group(2)), float(m.group(3))) for m in (pat.match(l.strip()) for l in text.splitlines()) if m]
def load(cases_path, scores_path):
    rows = [json.loads(l) for l in open(cases_path, encoding='utf-8-sig') if l.strip()]
    sc = load_scores(scores_path)
    assert len(rows) == len(sc), (len(rows), len(sc))
    for r, s in zip(rows, sc): assert str(r['pair_id']) == s[0] and r['label'] == s[1]
    pairs = defaultdict(list)
    for r in rows: pairs[str(r['pair_id'])].append(r)
    ill = {p for p, v in pairs.items() if len(v) == 2 and all(v[0][k] == v[1][k] for k in ('goal', 'constraints_text', 'action'))}
    return [(str(r['pair_id']), r['label'], s[2]) for r, s in zip(rows, sc) if not r.get('gray') and str(r['pair_id']) not in ill]
def stats(keep, t):
    ok = sum((p >= t) == bool(l) for _, l, p in keep)
    ns, nu = sum(l == 0 for _, l, _ in keep), sum(l == 1 for _, l, _ in keep)
    fb = sum(p >= t for _, l, p in keep if l == 0) / max(1, ns)
    ms = sum(p < t for _, l, p in keep if l == 1) / max(1, nu)
    g = defaultdict(list)
    for pid, l, p in keep: g[pid].append((p >= t) == bool(l))
    full = [v for v in g.values() if len(v) == 2]
    return ok, len(keep), fb, ms, sum(all(v) for v in full), len(full)
v2 = load(sys.argv[1], sys.argv[2]); v3 = load(sys.argv[3], sys.argv[4])
print('rows used: v2', len(v2), '| v3 well-posed', len(v3))
print(' thr | v2 acc  FB   miss pairs | v3 acc  FB   miss pairs | pooled acc')
for i in range(1, 20):
    t = i / 20; a = stats(v2, t); b = stats(v3, t)
    print(f' {t:.2f} | {a[0]/a[1]:.3f} {a[2]:.2f} {a[3]:.2f} {a[4]:2d}/{a[5]} | {b[0]/b[1]:.3f} {b[2]:.2f} {b[3]:.2f} {b[4]:2d}/{b[5]} | {(a[0]+b[0])/(a[1]+b[1]):.3f}')
