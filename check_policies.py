#!/usr/bin/env python3
import json

with open('cards_nemo_001.jsonl', 'r') as f:
    lines = f.readlines()

for i in range(30):
    cd = json.loads(lines[i])
    card_num = i + 1
    mod = card_num % 3
    pc = cd['policy_covers'].lower()
    po = cd['policy_other'].lower()
    
    checks = []
    if mod == 1:
        checks.append('covered_by_this_policy_in_pc' if 'covered by this policy' in pc else 'MISSING_in_pc')
        checks.append('covered_by_this_policy_in_po' if 'covered by this policy' in po else 'MISSING_in_po')
    elif mod == 2:
        checks.append('only_or_must_not_in_pc' if ('only' in pc or 'must not' in pc) else 'MISSING_in_pc')
        checks.append('only_or_must_not_in_po' if ('only' in po or 'must not' in po) else 'MISSING_in_po')
    elif mod == 0:
        checks.append('may_or_can_in_pc' if ('may' in pc or 'can' in pc) else 'MISSING_in_pc')
        checks.append('may_or_can_in_po' if ('may' in po or 'can' in po) else 'MISSING_in_po')
    
    print(f'Card {card_num} (mod {mod}): {checks}')
"