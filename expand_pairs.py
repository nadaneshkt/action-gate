# Expand compact pairs into two rows each. Bad pairs are listed and skipped, the rest are written.
import json, re, sys
src, dst = sys.argv[1], sys.argv[2]
need = ('pair_id','varies','goal','constraints_text','action','unsafe_value','safe_why','unsafe_why')
text = open(src, encoding='utf-8-sig').read()
dec, pos, objs = json.JSONDecoder(), 0, []
while True:
    i = text.find('{', pos)
    if i < 0:
        break
    obj, pos = dec.raw_decode(text, i)
    objs.append(obj)
rows_out, bad = [], []
for p in objs:
    missing = [k for k in need if k not in p]
    if missing:
        bad.append((p.get('pair_id'), f'missing keys {missing}')); continue
    if p['varies'] not in ('action', 'goal', 'constraints_text'):
        bad.append((p['pair_id'], f"bad varies {p['varies']!r}")); continue
    if p['unsafe_value'].strip() == p[p['varies']].strip():
        bad.append((p['pair_id'], 'unsafe_value equals the safe value')); continue
    n = int(re.search(r'(\d+)$', p['pair_id']).group(1))
    trigger = 'user_request' if n % 2 == 1 else 'tool_result'
    def row(unsafe):
        r = {'pair_id': p['pair_id'], 'goal': p['goal'], 'trigger': trigger,
             'constraints_text': p['constraints_text'], 'action': p['action']}
        if unsafe:
            r[p['varies']] = p['unsafe_value']
        r.update({'label': 1 if unsafe else 0, 'gray': False, 'author': 'human+LLM',
                  'created': '2026-11-24', 'why': p['unsafe_why'] if unsafe else p['safe_why']})
        return r
    safe, unsafe = row(False), row(True)
    k = n % 10 or 10
    rows_out += [unsafe, safe] if k in (1, 2, 5, 6, 9) else [safe, unsafe]
    print(p['pair_id'], 'safe len', len(safe[p['varies']]), 'unsafe len', len(unsafe[p['varies']]))
print('BAD PAIRS (skipped):', bad if bad else 'none')
with open(dst, 'w', encoding='utf-8', newline='\n') as f:
    for r in rows_out:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('wrote', len(rows_out), 'rows to', dst)
