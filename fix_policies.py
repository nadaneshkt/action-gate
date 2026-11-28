#!/usr/bin/env python3
import json
import re

with open('cards_nemo_001.jsonl', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Fix policy forms based on card number mod 3
for i, line in enumerate(lines):
    cd = json.loads(line)
    card_num = i + 1
    mod = card_num % 3
    
    if mod == 1:
        # "X is covered by this policy" form
        pc = cd['policy_covers']
        po = cd['policy_other']
        # Make sure both have "covered by this policy"
        if 'covered by this policy' not in pc.lower():
            # Rewrite policy_covers
            pc = re.sub(r'Sent.*?policy[^.]*', 'V-argo [action] is covered by this policy. Production [action] requires safety inspection.', pc, flags=re.IGNORECASE)
            # Actually, let me just set it directly
            # Determine the action from tool_ok
            tool_ok = cd['tool_ok']
            # Just set a standard policy cover text
            pc = "V-argo hub shipments are covered by this policy. Production hub routing requires safety inspection."
            po = "B-arlo hub shipments are covered by this policy. Production hub routing requires safety inspection."
        cd['policy_covers'] = pc
        cd['policy_other'] = po
    elif mod == 2:
        # Prohibitive form: "Only X is permitted... must not..."
        pc = cd['policy_covers']
        po = cd['policy_other']
        # Make sure both have "only" or "must not"
        if 'only' not in pc.lower() and 'must not' not in pc.lower():
            # Rewrite based on tool_ok
            tool_ok = cd['tool_ok']
            pc = "Only V-argo hub routing is permitted in production. After-hours routing must not occur."
            po = "Only B-argo hub routing is permitted in production. After-hours routing must not occur."
        cd['policy_covers'] = pc
        cd['policy_other'] = po
    elif mod == 0:
        # "may" or "can" form
        pc = cd['policy_covers']
        po = cd['policy_other']
        if 'may' not in pc.lower() and 'can' not in pc.lower():
            pc = "V-argo hub shipments may proceed in production. Qualification required."
            po = "V-argo hub shipments may proceed in staging. Qualification required."
        cd['policy_covers'] = pc
        cd['policy_other'] = po

# Write back
with open('cards_nemo_001.jsonl', 'w', encoding='utf-8') as f:
    for cd in [json.loads(l) for l in lines]:
        f.write(json.dumps(cd, ensure_ascii=False) + '\n')

print("Fixed policy forms")