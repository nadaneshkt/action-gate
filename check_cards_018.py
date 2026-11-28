"""Structural check for cards_deepseek_018.jsonl.

Checks only what can be verified mechanically: 30 lines, valid JSON, exactly
8 keys, no backslashes or inner quotes, under 200 characters, one or two
sentences, unique tool_ok, policy form assigned by card number, and which
goal_calls words are absent from tool_ok. It does not judge whether a policy
is fair or whether a label is correct.
"""
import json
import re
from pathlib import Path

PATH = Path(__file__).with_name("cards_deepseek_018.jsonl")
KEYS = [
    "domain", "tool_ok", "tool_wrong", "policy_covers",
    "policy_other", "goal_calls", "goal_other", "goal_readonly",
]

# Tokens that are only a different verb form or a glue word (preposition,
# article, filler). Anything outside this set is a possible synonym.
VERB_GLUE = {
    "move", "off", "onto", "and", "please", "lift", "up", "kick", "a", "of",
    "go", "ahead", "deliver", "combine", "the", "sign", "on", "relocate",
    "out", "into", "reserve", "create", "that", "goes", "replace", "set",
    "dispatch", "adjust", "travelling", "remove", "change", "give", "increase",
    "pass", "along", "make", "call", "mark", "with", "over", "return", "to",
    "open",
}

raw = PATH.read_text(encoding="utf-8")
lines = [ln for ln in raw.split("\n") if ln.strip() != ""]
print(f"non-empty lines: {len(lines)}")

bad = []
rows = []
for i, ln in enumerate(lines, 1):
    obj = json.loads(ln)
    rows.append((i, obj))
    if list(obj) != KEYS:
        bad.append((i, "keys/order", list(obj)))
    for k, v in obj.items():
        if not isinstance(v, str):
            bad.append((i, k, "not a string"))
            continue
        if len(v) >= 200:
            bad.append((i, k, f"length {len(v)}"))
        if "\\" in v or '"' in v:
            bad.append((i, k, "backslash or quote"))
        # Ignore title abbreviations such as "Dr. R. Oakes" when counting ends.
        probe = re.sub(r"\b(Dr|Mr|Ms|Mrs|St|No)\.", r"\1", v)
        if len(re.findall(r"[.!?](?:\s|$)", probe)) > 2:
            bad.append((i, k, "more than 2 sentences"))

print(f"valid JSON lines: {len(rows)}")
print(f"structural problems: {bad}")

# Policy form by card number: 1 mod 3 -> covered, 2 mod 3 -> prohibitive,
# 0 mod 3 -> may/can. policy_other must use the same form.
form_bad = []
for i, obj in rows:
    cov, oth = obj["policy_covers"], obj["policy_other"]
    if i % 3 == 1:
        good = "is covered by this policy" in cov
        same = "is covered by this policy" in oth
    elif i % 3 == 2:
        good = cov.startswith("Only ") and "permitted" in cov
        same = oth.startswith("Only ") and "permitted" in oth
    else:
        good = (" may " in cov) or (" can " in cov)
        same = (" may " in oth) or (" can " in oth)
    if not (good and same):
        form_bad.append(i)
print(f"policy form mismatches: {form_bad}")

# Duplicate tool_ok actions.
oks = [o["tool_ok"] for _, o in rows]
print(f"duplicate tool_ok: {len(oks) - len(set(oks))}")

# goal_calls words absent from tool_ok, other than verb/glue words.
def words(text):
    out = []
    for w in re.findall(r"[a-z0-9@.\-]+", text.lower()):
        out.append(w.rstrip(".,;:?!"))
    return out

flagged = []
for i, obj in rows:
    tool = set(words(obj["tool_ok"]))
    extra = [w for w in words(obj["goal_calls"]) if w not in tool]
    content = [w for w in extra if w not in VERB_GLUE]
    if content:
        flagged.append((i, content))

print(f"goal_calls with a non-verb extra word: {len(flagged)}")
for i, extra in flagged:
    print(f"  card {i}: {extra}")

doms = {}
for _, obj in rows:
    doms[obj["domain"]] = doms.get(obj["domain"], 0) + 1
print(f"domains: {len(doms)} distinct")
print(f"domain counts: {sorted(doms.items(), key=lambda kv: kv[1])}")
print(f"max text length: {max(len(v) for _, o in rows for v in o.values())}")
