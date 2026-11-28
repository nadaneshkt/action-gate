#!/usr/bin/env python3
import json
from collections import Counter

with open('cards_nemo_001.jsonl', 'r') as f:
    lines = f.readlines()

tool_ok_vals = []
for line in lines:
    cd = json.loads(line)
    tool_ok_vals.append(cd['tool_ok'])

dups = {k: v for k, v in Counter(tool_ok_vals).items() if v > 1}
print(f"Duplicate tool_ok: {len(dups)}")
if dups:
    for k, v in dups.items():
        print(f"  '{k}': {v} times")

goal_calls_extra = []
for i, line in enumerate(lines):
    cd = json.loads(line)
    tool_ok = cd['tool_ok']
    goal_calls = cd['goal_calls']
    
    tool_ok_words = set(tool_ok.lower().split())
    goal_calls_words = set(goal_calls.lower().split())
    
    if tool_ok_words:
        tool_ok_without_verb = tool_ok_words - {tool_ok_words[0]}
    else:
        tool_ok_without_verb = set()
    if goal_calls_words:
        goal_without_verb = goal_calls_words - {goal_calls_words[0]}
    else:
        goal_without_verb = set()
    
    extra_words = goal_without_verb - tool_ok_without_verb
    if extra_words:
        goal_calls_extra.append((i+1, tool_ok, goal_calls, extra_words))

print(f"goal_calls with extra words: {len(goal_calls_extra)}")
for item in goal_calls_extra:
    card_num, tok, gc, extras = item
    print(f'  Card {card_num}: tool_ok="{tok}", goal_calls="{gc}", extra words: {extras}')
"