#!/usr/bin/env python3
import json

with open('cards_nemo_001.jsonl', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i in range(5):
    cd = json.loads(lines[i])
    print(f'Card {i+1}:')
    print(f'  tool_ok: {cd["tool_ok"]}')
    print(f'  tool_wrong: {cd["tool_wrong"]}')
    print()