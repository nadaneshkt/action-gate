# cards_vs_v4.py: share of 8-word sequences between cards and v4 (prints counts and card locations only)
import json, sys, re, glob
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
def grams(s, n=8):
    t = tok(s); return {' '.join(t[i:i+n]) for i in range(len(t) - n + 1)}
v4 = set()
for l in open(sys.argv[1], encoding='utf-8-sig'):
    if l.strip():
        r = json.loads(l)
        for k in ('goal', 'constraints_text', 'action'): v4 |= grams(r[k])
hits, total = [], 0
for f in sorted(glob.glob(sys.argv[2] + '/*.jsonl')):
    for i, l in enumerate(open(f, encoding='utf-8-sig'), 1):
        if not l.strip(): continue
        c = json.loads(l); total += 1
        g = set()
        for k, v in c.items():
            if k != 'domain' and isinstance(v, str): g |= grams(v)
        if g & v4: hits.append((f.split('\\')[-1], i))
print('v4 distinct 8-grams', len(v4), '| cards checked', total, '| cards sharing an 8-gram with v4:', len(hits))
print('locations (first 20):', hits[:20])
