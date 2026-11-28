#!/usr/bin/env python3
import json
from collections import Counter

with open('cards_nemo_001.jsonl', 'r') as f:
    lines = f.readlines()

tool_ok_vals = []
for i, line in enumerate(lines):
    cd = json.loads(line)
    tool_ok_vals.append(cd['tool_ok'])

counts = Counter(tool_ok_vals)
dups = {k: v for k, v in counts.items() if v > 1}
print(f"Duplicate tool_ok values ({len(dups)}):")
for k, v in dups.items():
    print(f"  '{k}': {v} times")
    # Find which cards have this tool_ok
    for i, line in enumerate(lines):
        if json.loads(line)['tool_ok'] == k:
            print(f"    Card {i+1}: {k}")