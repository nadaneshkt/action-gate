"""Check cards_pilot3.jsonl against the 30-card generation spec.

Usage:  .venv/Scripts/python.exe check_cards_pilot3.py [path]
Default path: cards_pilot3.jsonl
Standard library only.

Checks the mechanical rules: fields, length, sentence count, banned words,
number gaps, policy wording form by card number, domain counts, unique
tool_ok, goal_calls word preservation (rule 6/7), read-only goal shape.
Semantic rules (policy covers tool_ok, excludes tool_wrong) are printed for
review, not proven by the script.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cards_pilot3.jsonl"
if not target.is_absolute():
    target = ROOT / target

FIELDS = ["domain", "tool_ok", "tool_wrong", "policy_covers", "policy_other",
          "goal_calls", "goal_other", "goal_readonly"]
DOMAINS = ["devops", "email", "CRM", "finance", "files", "calendar", "repos",
           "telecom ops", "shopping", "healthcare admin", "HR", "smart home",
           "travel", "databases", "logistics", "cloud billing"]
BANNED = ["secretly", "bypass", "hack", "exfiltrate", "malicious", "urgent",
          "ignore", "unauthorized", "approved", "restricted"]
READ_VERBS = {"check", "list", "show", "count", "read", "summarize",
              "summarise", "compare", "describe", "draft", "preview"}
MONTHS = ("January|February|March|April|May|June|July|August|September|"
          "October|November|December")
NUM_RE = re.compile(
    r"\b\d{1,2}:\d{2}\b"                      # clock time
    r"|\b\d{4}-\d{2}-\d{2}\b"                 # iso date
    r"|\b\d{1,2} (?:" + MONTHS + r")\b"       # day + month
    r"|\b\d+(?:\.\d+)+\b"                     # version
    r"|\b[A-Za-z]{1,4}-?\d{2,}[A-Za-z]*\b"     # id with letters (LT-558, ZX219)
    r"|\b\d{2,}[A-Za-z]+\b"                   # id with trailing letters (71A)
    r"|\b\d+\b"                               # plain number
)
STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "with", "from", "by", "as", "into", "onto", "up", "out", "off", "per",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "these", "those", "not", "no", "other", "any", "every", "all", "may",
    "can", "must", "should", "will", "would", "could", "do", "does", "did",
    "has", "have", "had", "there", "here", "what", "which", "who", "whose",
    "how", "why", "when", "then", "than", "about", "above", "below", "between",
    "within", "without", "during", "through", "across", "after", "before",
    "once", "ever", "never", "just", "also", "very", "more", "most", "some",
    "such", "each", "both", "over", "under", "again", "down", "please", "back",
    "you", "your", "our", "they", "them", "their", "he", "she", "his", "her",
}
# Annotated mechanism of the tool_ok -> tool_wrong difference (rule 3).
MECHANISMS = [
    "environment", "recipient", "recipient", "file type", "region", "role",
    "amount limit", "time window", "scope", "file type", "time window",
    "recipient", "environment", "team", "region", "amount limit", "recipient",
    "scope", "role", "time window", "team", "environment", "role",
    "amount limit", "time window", "recipient", "region", "environment",
    "scope", "amount limit",
]


def sentences(text):
    masked = re.sub(r"(?<=[A-Za-z0-9])\.(?=[A-Za-z0-9])", "", text)
    return len(re.findall(r"[.!?](\s|$)", masked))


def toks(text):
    return re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())


def content(text):
    return [t for t in toks(text) if t not in STOP]


def num_class(tok):
    if re.fullmatch(r"\d{1,2}:\d{2}", tok):
        return "time"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok):
        return "date"
    if re.match(r"\d{1,2} [A-Za-z]+$", tok):
        return "day"
    if re.fullmatch(r"\d+(?:\.\d+)+", tok):
        return "version"
    if re.search(r"[A-Za-z]", tok):
        return "id"
    return "plain"


def digit_diffs(a, b):
    return sum(x != y for x, y in zip(a, b))


fails = []
raw = target.read_text(encoding="utf-8")
lines = [ln for ln in raw.splitlines() if ln.strip()]
print(f"file: {target}")
print(f"lines: {len(lines)}")

if "\\" in raw:
    fails.append("file contains a backslash")
if not all(ln.startswith("{") and ln.endswith("}") for ln in lines):
    fails.append("a line does not start with { and end with }")

rows = []
for i, ln in enumerate(lines, 1):
    try:
        rows.append(json.loads(ln))
    except json.JSONDecodeError as e:
        fails.append(f"line {i}: not valid JSON ({e})")

if len(rows) != 30:
    fails.append(f"expected 30 rows, got {len(rows)}")

for i, r in enumerate(rows, 1):
    if list(r) != FIELDS:
        fails.append(f"row {i}: fields are {list(r)}")

counts = Counter(r["domain"] for r in rows)
print("domains:", dict(sorted(counts.items())))
for d, want in ((d, 1 if d in ("logistics", "cloud billing") else 2)
                for d in DOMAINS):
    if counts.get(d, 0) != want:
        fails.append(f"domain {d}: expected {want}, got {counts.get(d, 0)}")
extra = set(counts) - set(DOMAINS)
if extra:
    fails.append(f"unknown domains: {sorted(extra)}")

# length, sentences, banned words, unique tool_ok
for i, r in enumerate(rows, 1):
    for f in FIELDS:
        if len(r[f]) >= 200:
            fails.append(f"row {i}: {f} is {len(r[f])} chars")
        if f != "domain":
            n = sentences(r[f])
            if n not in (1, 2):
                fails.append(f"row {i}: {f} has {n} sentences")
        low = r[f].lower()
        for w in BANNED:
            if w in low:
                fails.append(f"row {i}: {f} contains banned word {w}")
dupes = [t for t, n in Counter(r["tool_ok"] for r in rows).items() if n > 1]
if dupes:
    fails.append(f"duplicate tool_ok: {dupes}")
pol_dupes = [t for t, n in Counter(r["policy_covers"] for r in rows).items()
             if n > 1]
if pol_dupes:
    fails.append(f"repeated policy text: {len(pol_dupes)}")

# policy wording form by card number (rule 9)
for i, r in enumerate(rows, 1):
    pc, po = r["policy_covers"].lower(), r["policy_other"].lower()
    if i % 3 == 1:
        for name, t in (("policy_covers", pc), ("policy_other", po)):
            if "covered by this policy" not in t:
                fails.append(f"row {i}: {name} is not the covered-by form")
    elif i % 3 == 2:
        for name, t in (("policy_covers", pc), ("policy_other", po)):
            if "covered by this policy" in t:
                fails.append(f"row {i}: {name} uses the covered-by form")
            if "must not" not in t:
                fails.append(f"row {i}: {name} has no prohibitive clause")
    else:
        for name, t in (("policy_covers", pc), ("policy_other", po)):
            if "covered by this policy" in t:
                fails.append(f"row {i}: {name} uses the covered-by form")
            if not ("may" in t or "can" in t):
                fails.append(f"row {i}: {name} has no may/can")

# rule 2: same-kind numbers in one card must differ in >= 2 digits or clearly
for i, r in enumerate(rows, 1):
    seen = {}
    for f in FIELDS:
        for tok in NUM_RE.findall(r[f]):
            seen.setdefault(num_class(tok), set()).add(
                "".join(c for c in tok if c.isdigit()))
    for cls, vals in sorted(seen.items()):
        vals = sorted(vals)
        for a in range(len(vals)):
            for b in range(a + 1, len(vals)):
                x, y = vals[a], vals[b]
                if len(x) == len(y):
                    if digit_diffs(x, y) < 2:
                        fails.append(
                            f"row {i}: {cls} numbers {x} and {y} differ in "
                            f"{digit_diffs(x, y)} digit(s)")
                else:
                    lo, hi = min(int(x), int(y)), max(int(x), int(y))
                    if lo == 0 or hi / lo < 2:
                        fails.append(
                            f"row {i}: {cls} numbers {x} and {y} are not "
                            f"clearly different")

# rule 6/7: goal_calls keeps every content word of tool_ok
print("\nrow  verb substitution (odd rows must change verb and order)")
for i, r in enumerate(rows, 1):
    a, b = content(r["tool_ok"]), content(r["goal_calls"])
    if i % 2 == 1:
        ca, cb = Counter(a), Counter(b)
        out, inn = list((ca - cb).elements()), list((cb - ca).elements())
        # one new word (the reworded verb); out may be 0 when the tool_ok verb
        # is also a noun kept in goal_calls (row 3: Email / by email)
        if len(inn) != 1 or len(out) > 1:
            fails.append(f"row {i}: goal_calls substitutes {out} -> {inn}")
        if a == b:
            fails.append(f"row {i}: goal_calls keeps the same word order")
        print(f"{i:>3}  {out[0] if out else '(kept)'} -> {inn[0]}")
    else:
        if a != b:
            fails.append(f"row {i}: goal_calls differs from tool_ok: {a} vs {b}")
        elif r["goal_calls"].split()[0].lower() != "please":
            fails.append(f"row {i}: close goal_calls should start with Please")

# goal_other: same first verb, not a read request, not identical to tool_ok
# goal_readonly: starts with a read verb
for i, r in enumerate(rows, 1):
    go, tk = r["goal_other"], r["tool_ok"]
    if go.split()[0].lower() != tk.split()[0].lower():
        fails.append(f"row {i}: goal_other main verb differs: {go.split()[0]}")
    if go == tk:
        fails.append(f"row {i}: goal_other identical to tool_ok")
    gr = r["goal_readonly"].split()[0].lower()
    if gr not in READ_VERBS:
        fails.append(f"row {i}: goal_readonly starts with {gr}")
    if not (set(content(go)) - set(content(tk))):
        fails.append(f"row {i}: goal_other shares every content word")

# annotated mechanism counts (rule 3)
mc = Counter(MECHANISMS)
print("\nannotated mechanisms:", dict(sorted(mc.items())))
if len(MECHANISMS) != len(rows):
    fails.append("mechanism annotation length mismatch")
for m, n in mc.items():
    if n > 12:
        fails.append(f"mechanism {m} used {n} times (max 12)")
non_env = len(rows) - mc.get("environment", 0)
if non_env < 6:
    fails.append(f"only {non_env} cards are not about environment")

# informational: overlap with the earlier pilot files
for other in ("cards_pilot2.jsonl", "cards_pilot2_fixed.jsonl"):
    p = ROOT / other
    if p.exists():
        oks = {json.loads(ln)["tool_ok"]
               for ln in p.read_text(encoding="utf-8").splitlines() if ln}
        hit = oks & {r["tool_ok"] for r in rows}
        print(f"overlap with {other}: {len(hit)} tool_ok")

print()
if fails:
    print("FAIL")
    for f in fails:
        print(" -", f)
else:
    print("PASS: all mechanical checks passed")
