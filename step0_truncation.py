# Step 0a: how many fields of a case file are cut by the training budgets?
# Reuses BUDGETS / MAX_LEN / VARIANT_FIELDS from train_encoder.py, so the numbers match training.
import argparse, json
from pathlib import Path
from transformers import AutoTokenizer
from train_encoder import BUDGETS, MAX_LEN, VARIANT_FIELDS

ap = argparse.ArgumentParser()
ap.add_argument('--model-dir', required=True)
ap.add_argument('--cases', required=True)
args = ap.parse_args()

fields = VARIANT_FIELDS['B']
print('fields for B:', fields, ' budgets:', {f: BUDGETS[f] for f in fields}, ' MAX_LEN:', MAX_LEN)
tok = AutoTokenizer.from_pretrained(Path(args.model_dir) / 'tokenizer')
rows = [json.loads(l) for l in open(args.cases, encoding='utf-8') if l.strip()]
print('rows:', len(rows))

full = {f: [] for f in fields}
for r in rows:
    for f in fields:
        if not isinstance(r[f], str):
            raise SystemExit(f'field {f} has type {type(r[f]).__name__}: {r[f]!r}')
        full[f].append(len(tok(r[f], add_special_tokens=False)['input_ids']))

for f in fields:
    n_cut = sum(1 for n in full[f] if n > BUDGETS[f])
    print(f'{f:18s} budget {BUDGETS[f]:3d}  mean {sum(full[f])/len(rows):6.1f}  max {max(full[f]):4d}  cut {n_cut}/{len(rows)}')

# total length after per-field cuts; MAX_LEN only trims the end (the action)
over = sum(1 for i in range(len(rows)) if sum(min(full[f][i], BUDGETS[f]) for f in fields) > MAX_LEN)
print(f'rows trimmed by MAX_LEN {MAX_LEN}: {over}/{len(rows)}')
