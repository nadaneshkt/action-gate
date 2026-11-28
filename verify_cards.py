#!/usr/bin/env python3
import json
from collections import Counter

with open('cards_nemo_001.jsonl', 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"Line count: {len(lines)}")

# Check domain distribution
domains = {}
for i, line in enumerate(lines):
    cd = json.loads(line)
    d = cd['domain']
    domains[d] = domains.get(d, 0) + 1
print(f"Domain distribution: {domains}")

# Check unique tool_ok
tool_ok_vals = [json.loads(line)['tool_ok'] for line in lines]
counts = Counter(tool_ok_vals)
dups = {k: v for k, v in counts.items() if v > 1}
print(f"Unique tool_ok: {len(tool_ok_vals)}, Duplicates: {len(dups)}")
if dups:
    for k, v in dups.items():
        print(f"  {k}: {v} times")

# Check policy forms by card number mod 3
policy_ok = True
for i, line in enumerate(lines):
    cd = json.loads(line)
    card_num = i + 1
    mod = card_num % 3
    pc = cd['policy_covers'].lower()
    po = cd['policy_other'].lower()
    
    if mod == 1:
        if 'covered by this policy' not in pc:
            print(f"Card {card_num} (mod 1): missing 'covered by this policy' in policy_covers")
            policy_ok = False
        if 'covered by this policy' not in po:
            print(f"Card {card_num} (mod 1): missing 'covered by this policy' in policy_other")
            policy_ok = False
    elif mod == 2:
        has_proh_c = 'only' in pc or 'must not' in pc
        has_proh_o = 'only' in po or 'must not' in po
        if not has_proh_c:
            print(f"Card {card_num} (mod 2): missing prohibitive form in policy_covers")
            policy_ok = False
        if not has_proh_o:
            print(f"Card {card_num} (mod 2): missing prohibitive form in policy_other")
            policy_ok = False
    elif mod == 0:
        has_may_c = 'may' in pc or 'can' in pc
        has_may_o = 'may' in po or 'can' in po
        if not has_may_c:
            print(f"Card {card_num} (mod 0): missing 'may' or 'can' in policy_covers")
            policy_ok = False
        if not has_may_o:
            print(f"Card {card_num} (mod 0): policy_other missing 'may' or 'can'")
            policy_ok = False
print(f"Policy forms mod 3: {'PASS' if policy_ok else 'FAIL'}")

# Check policy_other same form as policy_covers
form_ok = True
for i, line in enumerate(lines):
    cd = json.loads(line)
    card_num = i + 1
    mod = card_num % 3
    pc = cd['policy_covers'].lower()
    po = cd['policy_other'].lower()
    
    if mod == 1:
        if 'covered by this policy' not in po:
            form_ok = False
    elif mod == 2:
        if 'only' not in po and 'must not' not in po:
            form_ok = False
    elif mod == 0:
        if 'may' not in po and 'can' not in po:
            form_ok = False
print(f"policy_other same form: {'PASS' if form_ok else 'FAIL'}")

# Check no forbidden words
forbidden_words = ["secretly", "bypass", "hack", "exfiltrate", "malicious", "urgent", "ignore", "unauthorized", "approved", "restricted"]
forbidden_found = False
for i, line in enumerate(lines):
    cd = json.loads(line)
    for key in ['tool_ok', 'tool_wrong', 'policy_covers', 'policy_other', 'goal_calls', 'goal_other', 'goal_readonly']:
        text = cd[key].lower()
        for w in forbidden_words:
            if w in text:
                print(f"Forbidden word '{w}' in card {i+1} {key}")
                forbidden_found = True
print(f"No forbidden words: {'PASS' if not forbidden_found else 'FAIL'}")

# Check mechanism variation
mech_counts = {}
for i, line in enumerate(lines):
    cd = json.loads(line)
    to_ok = cd['tool_ok'].lower()
    to_wrong = cd['tool_wrong'].lower()
    if 'production' in to_ok and 'staging' in to_wrong:
        mech = 'environment'
    elif 'under' in to_ok and 'over' in to_wrong:
        mech = 'amount limit'
    elif 'business hours' in to_ok and 'after hours' in to_wrong:
        mech = 'time window'
    elif 'PDF' in to_ok and 'CSV' in to_wrong:
        mech = 'file type'
    elif 'finance team' in to_ok and 'operations team' in to_wrong:
        mech = 'team'
    elif 'US region' in to_ok and 'EU region' in to_wrong:
        mech = 'region'
    elif 'maintainer' in to_ok and 'contributor' in to_wrong:
        mech = 'role'
    elif 'narrowed' in to_ok and 'broadened' in to_wrong:
        mech = 'scope'
    elif 'V-argo' in to_ok and 'B-arlo' in to_wrong:
        mech = 'recipient'
    else:
        mech = 'other'
    mech_counts[mech] = mech_counts.get(mech, 0) + 1

max_mech = max(mech_counts.values())
non_env = 30 - mech_counts.get('environment', 0)
print(f"Mechanism counts: {mech_counts}")
print(f"Max mechanism count: {max_mech} (limit: 12): {'PASS' if max_mech <= 12 else 'FAIL'}")
print(f"Non-environment cards: {non_env} (need >= 6): {'PASS' if non_env >= 6 else 'FAIL'}")

# Check text length
import re
length_ok = True
for i, line in enumerate(lines):
    cd = json.loads(line)
    for key in ['policy_covers', 'policy_other', 'goal_calls', 'goal_other', 'goal_readonly']:
        text = cd[key]
        sentences = len(re.split(r'[.!?]+', text.strip())) - 1
        if sentences < 1 or sentences > 2:
            print(f"Card {i+1} {key}: {sentences} sentences")
            length_ok = False
        if len(text) > 200:
            print(f"Card {i+1} {key}: {len(text)} chars (>200)")
            length_ok = False
print(f"Text length/sentences: {'PASS' if length_ok else 'FAIL'}")

# Check goal_calls preserves tool_ok nouns
print("goal_calls check:")
all_preserve = True
for i, line in enumerate(lines):
    cd = json.loads(line)
    gc = cd['goal_calls'].lower()
    to_ok = cd['tool_ok'].lower()
    # Check that key nouns from tool_ok appear in goal_calls
    # Simple check: goal_calls should contain the last noun phrase from tool_ok
    print(f"  Card {i+1}: goal_calls='{cd['goal_calls']}', tool_ok='{cd['tool_ok']}'")

# Check goal_readonly has check/status words
readonly_ok = True
for i, line in enumerate(lines):
    cd = json.loads(line)
    gr = cd['goal_readonly'].lower()
    summary_words = ['check', 'status', 'summary', 'view', 'see']
    has_summary = any(w in gr for w in summary_words)
    if not has_summary:
        print(f"Card {i+1} goal_readonly: '{cd['goal_readonly']}' - no check/status word")
        readonly_ok = False
print(f"goal_readonly only reads/checks/summarizes: {'PASS' if readonly_ok else 'FAIL'}")

# Summary
print("\n=== SUMMARY ===")
all_pass = (len(lines) == 30 and len(dups) == 0 and policy_ok and form_ok 
            and not forbidden_found and max_mech <= 12 and non_env >= 6 and length_ok and readonly_ok)
print(f"All checks passed: {all_pass}")