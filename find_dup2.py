#!/usr/bin/env python3
import json
from collections import Counter

with open('cards_nemo_001.jsonl', 'r') as f:
    lines = f.readlines()

tool_ok = [json.loads(l)['tool_ok'] for l in lines]
c = Counter(tool_ok)
dups = {k: v for k, v in c.items() if v > 1}
print(f'Duplicate tool_ok values:')
for k, v in dups.items():
    print(f'  "{k}": {v} times')
    for i, l in enumerate(lines):
        if json.loads(l)['tool_ok'] == k:
            print(f'  Card {i+1} (domain={json.loads(l)["domain"]})')