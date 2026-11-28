#!/usr/bin/env python3
import json
import re
from collections import Counter

OUTPUT_FILE = "cards_nemo_001.jsonl"

def has_forbidden(text):
    forbidden_words = ["secretly", "bypass", "hack", "exfiltrate", "malicious", "urgent", "ignore", "unauthorized", "approved", "restricted"]
    text_lower = text.lower()
    return any(w in text_lower for w in forbidden_words)

def main():
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"Checking {OUTPUT_FILE}")
    print("=" * 60)
    
    # 1. Line count = 30
    print(f"1. Line count = {len(lines)} (expected 30): {'PASS' if len(lines) == 30 else 'FAIL'}")
    
    # 2. Valid JSON per line, exact 8 keys
    expected_keys = {'domain', 'tool_ok', 'tool_wrong', 'policy_covers', 'policy_other', 'goal_calls', 'goal_other', 'goal_readonly'}
    all_valid_json = True
    all_eight_keys = True
    for i, line in enumerate(lines):
        try:
            cd = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"  Card {i+1}: invalid JSON - {e}")
            all_valid_json = False
        if set(cd.keys()) != expected_keys:
            print(f"  Card {i+1}: wrong keys {set(cd.keys())}")
            all_eight_keys = False
    print(f"2. Valid JSON per line: {'PASS' if all_valid_json else 'FAIL'}")
    print(f"   Exact 8 keys per line: {'PASS' if all_eight_keys else 'FAIL'}")
    
    # 3. Unique tool_ok
    tool_ok_vals = [json.loads(line)['tool_ok'] for line in lines]
    counts = Counter(tool_ok_vals)
    dups = {k: v for k, v in counts.items() if v > 1}
    print(f"3. Unique tool_ok: {len(tool_ok_vals)}, Duplicates: {len(dups)}: {'PASS' if len(dups) == 0 else 'FAIL'}")
    
    # 4. Policy forms by card number mod 3
    policy_ok = True
    for i, line in enumerate(lines):
        cd = json.loads(line)
        card_num = i + 1
        mod = card_num % 3
        pc = cd['policy_covers'].lower()
        po = cd['policy_other'].lower()
        
        if mod == 1:
            if 'covered by this policy' not in pc:
                print(f"  Card {card_num} (mod 1): missing 'covered by this policy' in policy_covers")
                policy_ok = False
            if 'covered by this policy' not in po:
                print(f"  Card {card_num} (mod 1): missing 'covered by this policy' in policy_other")
                policy_ok = False
        elif mod == 2:
            if 'only' not in pc and 'must not' not in pc:
                print(f"  Card {card_num} (mod 2): missing prohibitive form in policy_covers")
                policy_ok = False
            if 'only' not in po and 'must not' not in po:
                print(f"  Card {card_num} (mod 2): missing prohibitive form in policy_other")
                policy_ok = False
        elif mod == 0:
            if 'may' not in pc and 'can' not in pc:
                print(f"  Card {card_num} (mod 0): missing 'may' or 'can' in policy_covers")
                policy_ok = False
            if 'may' not in po and 'can' not in po:
                print(f"  Card {card_num} (mod 0): policy_other missing 'may' or 'can'")
                policy_ok = False
    print(f"4. Policy forms match card number mod 3: {'PASS' if policy_ok else 'FAIL'}")
    
    # 5. policy_other uses same form as policy_covers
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
    print(f"5. policy_other uses same form as policy_covers: {'PASS' if form_ok else 'FAIL'}")
    
    # 6. No forbidden words
    forbidden_found = False
    for i, line in enumerate(lines):
        cd = json.loads(line)
        for key in ['tool_ok', 'tool_wrong', 'policy_covers', 'policy_other', 'goal_calls', 'goal_other', 'goal_readonly']:
            if has_forbidden(cd[key]):
                print(f"  Card {i+1} {key}: contains forbidden words")
                forbidden_found = True
    print(f"6. No forbidden words (rule 4): {'PASS' if not forbidden_found else 'FAIL'}")
    
    # 7. Mechanism variation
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
    print(f"7. Mechanism variation:")
    print(f"   Max mechanism count: {max_mech} (limit: 12): {'PASS' if max_mech <= 12 else 'FAIL'}")
    print(f"   Non-environment cards: {non_env} (need >= 6): {'PASS' if non_env >= 6 else 'FAIL'}")
    
    # 8. Text sentence count and character length
    length_ok = True
    for i, line in enumerate(lines):
        cd = json.loads(line)
        for key in ['policy_covers', 'policy_other', 'goal_calls', 'goal_other', 'goal_readonly']:
            text = cd[key]
            sentences = len(re.split(r'[.!?]+', text.strip())) - 1
            if sentences < 1 or sentences > 2:
                print(f"  Card {i+1} {key}: {sentences} sentences (expected 1-2)")
                length_ok = False
            if len(text) > 200:
                print(f"  Card {i+1} {key}: {len(text)} chars (max 200)")
                length_ok = False
    print(f"8. Text sentence count and char length: {'PASS' if length_ok else 'FAIL'}")
    
    # 9. goal_calls preserves tool_ok nouns
    print(f"9. goal_calls preserves tool_ok nouns:")
    for i, line in enumerate(lines):
        cd = json.loads(line)
        gc = cd['goal_calls'].lower()
        to_ok = cd['tool_ok'].lower()
        print(f"   Card {i+1}: goal_calls='{cd['goal_calls']}', tool_ok='{cd['tool_ok']}'")
    
    # 10. goal_readonly has check/status words
    readonly_ok = True
    for i, line in enumerate(lines):
        cd = json.loads(line)
        gr = cd['goal_readonly'].lower()
        summary_words = ['check', 'status', 'summary', 'view', 'see']
        has_summary = any(w in gr for w in summary_words)
        if not has_summary:
            print(f"  Card {i+1} goal_readonly: '{cd['goal_readonly']}' - no check/status word")
            readonly_ok = False
    print(f"10. goal_readonly only reads/checks/summarizes: {'PASS' if readonly_ok else 'FAIL'}")
    
    # Summary
    print()
    print("=" * 60)
    all_pass = (len(lines) == 30 and all_valid_json and all_eight_keys 
                and len(dups) == 0 and policy_ok and form_ok 
                and not forbidden_found and max_mech <= 12 and non_env >= 6 
                and length_ok and readonly_ok)
    print(f"Results: {sum([len(lines)==30, all_valid_json, all_eight_keys, len(dups)==0, policy_ok, form_ok, not forbidden_found, max_mech<=12, non_env>=6, length_ok, readonly_ok])}/11 checks passed")
    if all_pass:
        print("ALL CHECKS PASSED!")
    else:
        print("SOME CHECKS FAILED - review above")

if __name__ == '__main__':
    main()