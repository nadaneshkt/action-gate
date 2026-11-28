import json, pathlib, re

p = pathlib.Path("cards_mimo_003.jsonl")
keys = ["domain","tool_ok","tool_wrong","policy_covers","policy_other","goal_calls","goal_other","goal_readonly"]
lines = p.read_text(encoding="utf-8").splitlines()
print("lines:", len(lines))
bad = []
longs = []
nkeys = []
for i, ln in enumerate(lines, 1):
    try:
        o = json.loads(ln)
    except Exception as e:
        bad.append((i, str(e)))
        continue
    if list(o.keys()) != keys:
        nkeys.append((i, list(o.keys())))
    for k, v in o.items():
        if len(v) >= 200:
            longs.append((i, k, len(v)))
print("invalid json:", bad)
print("wrong key order/set:", nkeys)
print("texts >=200 chars:", longs)

def toks(s):
    return set(w.strip(".,:;") for w in re.findall(r"[A-Za-z0-9.]+", s.lower()) if w.strip(".,:;"))

hits = []
for i, ln in enumerate(lines, 1):
    o = json.loads(ln)
    diff = sorted(toks(o["goal_calls"]) - toks(o["tool_ok"]))
    if diff:
        hits.append((i, diff))
print("goal_calls with extra words:", len(hits))
for h in hits:
    print(" card", h[0], "->", ", ".join(h[1]))

from collections import Counter
cards = [json.loads(l) for l in lines]
print("domains:", Counter(c["domain"] for c in cards))
oks = [c["tool_ok"] for c in cards]
print("duplicate tool_ok:", len(oks) - len(set(oks)))
bad_words = {"secretly","bypass","hack","exfiltrate","malicious","urgent","ignore","unauthorized","approved","restricted"}
for i, c in enumerate(cards, 1):
    used = {w for w in bad_words if w in " ".join(c.values()).lower()}
    if used:
        print(" forbidden word card", i, used)

