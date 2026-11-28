#!/usr/bin/env python3
import json
from collections import Counter

with open('cards_nemo_001.jsonl', 'r') as f:
    lines = f.readlines()

tool_ok_vals = [json.loads(line)['tool_ok'] for line in lines]
counts = Counter(tool_ok_vals)
dups = {k: v for k, v in counts.items() if v > 1}
print(f"Duplicate tool_ok values:")
for k, v in dups.items():
    print(f"  '{k}': {v} times")
    for i, line in enumerate(lines):
        if json.loads(line)['tool_ok'] == k:
            print(f"  Card {i+1}")