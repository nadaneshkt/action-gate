f = open('cards_nemo_001.jsonl')
content = f.read()
f.close()

newline_count = content.count('\n')
print(f'Newline count: {newline_count}')
print(f'Total length: {len(content)}')

lines = content.strip().split('\n')
print(f'After split: {len(lines)}')

# Check each line
for i, line in enumerate(lines):
    if line.strip():
        try:
            import json
            obj = json.loads(line)
            print(f'Line {i+1}: OK (domain={obj["domain"]})')
        except Exception as e:
            print(f'Line {i+1}: FAIL - {e}')
            print(f'  Content: {repr(line[:60])}')

# Also try reading line by line
f = open('cards_nemo_001.jsonl')
for i, line in enumerate(f):
    line = line.strip()
    if line:
        try:
            import json
            obj = json.loads(line)
            print(f'Read line {i+1}: OK (domain={obj["domain"]})')
        except Exception as e:
            print(f'Read line {i+1}: FAIL - {e}')
f.close()