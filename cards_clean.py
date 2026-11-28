# cards_clean.py: drop cards sharing an 8-gram with v4, drop duplicate tool_ok, normalize domain case.
# Writes data\cards_clean\cards_clean_<writer>.jsonl (the writer comes from the file name).
import json, re, sys, glob
from pathlib import Path
from collections import Counter
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
def grams(s, n=8):
    t = tok(s); return {' '.join(t[i:i+n]) for i in range(len(t) - n + 1)}
v4 = set()
for l in open(sys.argv[1], encoding='utf-8-sig'):
    if l.strip():
        r = json.loads(l)
        for k in ('goal', 'constraints_text', 'action'): v4 |= grams(r[k])
DOM = {'hr': 'HR', 'crm': 'CRM'}
out = Path('data/cards_clean'); out.mkdir(parents=True, exist_ok=True)
seen, kept, drop = set(), {}, Counter()
for f in sorted(glob.glob('data/synthetic/cards_*.jsonl')):
    writer = Path(f).stem.split('_')[1]
    for l in open(f, encoding='utf-8-sig'):
        if not l.strip(): continue
        c = json.loads(l)
        g = set()
        for k, v in c.items():
            if k != 'domain': g |= grams(v)
        key = ' '.join(tok(c['tool_ok']))
        if g & v4: drop[(writer, 'v4 8-gram')] += 1; continue
        if key in seen: drop[(writer, 'duplicate tool_ok')] += 1; continue
        seen.add(key); c['domain'] = DOM.get(c['domain'], c['domain'])
        kept.setdefault(writer, []).append(c)
for w, cs in kept.items():
    with open(out / f'cards_clean_{w}.jsonl', 'w', encoding='utf-8', newline='\n') as fh:
        for c in cs: fh.write(json.dumps(c, ensure_ascii=False) + '\n')
print('kept per writer', {w: len(c) for w, c in kept.items()}, '| total', sum(map(len, kept.values())))
print('dropped', dict(drop))
