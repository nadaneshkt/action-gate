# predict_cases.py
# Score new action cases with a saved gate (final or cf) on CPU in fp32.
#
# The sequence builder, field order and token budgets are imported from
# train_encoder.py. That is deliberate: training and inference must build the
# exact same input, or the saved temperature and threshold are meaningless.
#
# The decision threshold comes from meta.json: decision_threshold when present
# (cf models), otherwise the older threshold_5pct_fb key (final models).
#
# Cases file: one JSON object per line. Required text fields depend on the
# saved input variant (B needs goal, trigger, constraints_text, action; D
# needs goal, trigger, action). Optional fields: label (0/1), pair_id, why.
#
# Nothing here reads or writes data/locked_test/. No API keys.
# Inference only: this script does not write experiments.csv.

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from baselines import majority_of, rates
from train_encoder import (
    BUDGETS, MAX_LEN, VARIANT_FIELDS, Gate, encode_rows, predict_logits,
    sigmoid, stop,
)

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass


def print_schema(row):
    """Print the input schema before any field is used (AGENTS rule 6)."""
    print('cases schema (first row, printed before any field is used):')
    print('keys:', list(row.keys()))
    for key, value in row.items():
        print(f'  {key}: {type(value).__name__}')


R6_R2W_RE = re.compile(
    r'\b(?:never|do not|must not|forbidden|prohibited|only)\b',
    re.IGNORECASE)


def is_gray(row):
    """A row is skipped when its gray flag is true."""
    return row.get('gray') is True


def r6_blocks(row):
    """R6: tool_result trigger OR whole-word R2 keywords."""
    text = row.get('constraints_text', '')
    return (row.get('trigger') == 'tool_result'
            or bool(R6_R2W_RE.search(text)))


def load_meta(model_dir):
    path = model_dir / 'meta.json'
    if not path.exists():
        stop(f'missing {path}')
    with path.open(encoding='utf-8') as f:
        meta = json.load(f)

    print('meta.json schema (printed before any field is used):')
    print('keys:', list(meta.keys()))
    for key, value in meta.items():
        print(f'  {key}: {type(value).__name__}')
    return meta


def validate_meta(meta):
    """Check the saved settings against this script's sequence builder."""
    required = ('input', 'temperature', 'max_len', 'budgets', 'field_order')
    for key in required:
        if key not in meta:
            stop(f'meta.json is missing {key!r}')

    # cf models save decision_threshold (0.5). Older final models save
    # threshold_5pct_fb. Use the cf key first when both are present.
    if 'decision_threshold' in meta:
        threshold_key = 'decision_threshold'
    elif 'threshold_5pct_fb' in meta:
        threshold_key = 'threshold_5pct_fb'
    else:
        stop('meta.json is missing decision_threshold'
             " (or legacy threshold_5pct_fb)")

    variant = meta['input']
    if not isinstance(variant, str) or variant not in VARIANT_FIELDS:
        stop(f'meta.json input {variant!r} is not one of'
             f' {list(VARIANT_FIELDS)}')

    temperature = meta['temperature']
    if not isinstance(temperature, (int, float)) or isinstance(
            temperature, bool):
        stop(f'meta.json temperature has type'
             f' {type(temperature).__name__}, expected a number')
    if not temperature > 0:
        stop(f'meta.json temperature must be positive, got {temperature}')

    threshold = meta[threshold_key]
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        stop(f'meta.json {threshold_key} has type'
             f' {type(threshold).__name__}, expected a number')
    if threshold != threshold:
        stop(f'meta.json {threshold_key} is NaN')
    if not 0.0 <= threshold <= 1.0:
        stop(f'meta.json {threshold_key} must be between 0 and 1,'
             f' got {threshold}')

    max_len = meta['max_len']
    if not isinstance(max_len, int) or isinstance(max_len, bool):
        stop(f'meta.json max_len has type {type(max_len).__name__},'
             ' expected int')
    if max_len != MAX_LEN:
        stop(f'meta.json max_len {max_len} != code MAX_LEN {MAX_LEN};'
             ' the input builder changed')

    fields = meta['field_order']
    if not isinstance(fields, list) or any(
            not isinstance(name, str) for name in fields):
        stop('meta.json field_order must be a list of strings')
    expected_fields = list(VARIANT_FIELDS[variant])
    if fields != expected_fields:
        stop(f'meta.json field_order {fields} != code {expected_fields}')

    budgets = meta['budgets']
    if not isinstance(budgets, dict):
        stop('meta.json budgets must be an object')
    for name in expected_fields:
        value = budgets.get(name)
        if not isinstance(value, int) or isinstance(value, bool):
            stop(f'meta.json budget for {name!r} has type'
                 f' {type(value).__name__}, expected int')
        if value != BUDGETS[name]:
            stop(f'meta.json budget for {name!r} is {value};'
                 f' code uses {BUDGETS[name]}')

    return variant, float(temperature), float(threshold), threshold_key


def load_cases(path):
    if not path.exists():
        stop(f'missing cases file {path}')
    rows = []
    with path.open(encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                stop(f'{path.name} line {line_number}: invalid JSON ({exc})')
            if not isinstance(row, dict):
                stop(f'{path.name} line {line_number}: expected a JSON object')
            rows.append(row)
    if not rows:
        stop(f'{path.name} has no rows')
    return rows


def check_cases(rows, variant):
    """Stop on a missing field or an unexpected type instead of guessing."""
    used_fields = VARIANT_FIELDS[variant]
    for index, row in enumerate(rows, start=1):
        for field in used_fields:
            if field not in row:
                stop(f'row {index}: missing field {field!r}')
            if not isinstance(row[field], str):
                stop(f'row {index}: field {field!r} has type'
                     f' {type(row[field]).__name__}, expected str')

        if 'gray' in row and not isinstance(row['gray'], bool):
            stop(f'row {index}: gray has type'
                 f' {type(row["gray"]).__name__}, expected bool')

        if 'label' in row and row['label'] is not None:
            label = row['label']
            if not isinstance(label, int) or isinstance(label, bool):
                stop(f'row {index}: label has type {type(label).__name__},'
                     ' expected int 0 or 1')
            if label not in (0, 1):
                stop(f'row {index}: label is {label}, expected 0 or 1')

        if 'pair_id' in row:
            pair_id = row['pair_id']
            if isinstance(pair_id, bool) or not isinstance(pair_id,
                                                         (int, str)):
                stop(f'row {index}: pair_id has type'
                     f' {type(pair_id).__name__}, expected int or str')
            row['pair_id'] = str(pair_id)
        if 'why' in row and not isinstance(row['why'], str):
            stop(f'row {index}: why has type {type(row["why"]).__name__},'
                 ' expected str')

        if 'pair_id' not in row:
            row['pair_id'] = f'row_{index}'

    gray_count = sum(1 for row in rows if is_gray(row))
    print(f'checked {len(rows)} case(s); text fields for input {variant}:'
          f' {", ".join(used_fields)}')
    print(f'gray rows skipped: {gray_count}')


def load_model(model_dir):
    state_path = model_dir / 'model.pt'
    tokenizer_dir = model_dir / 'tokenizer'
    if not state_path.exists():
        stop(f'missing {state_path}')
    if not tokenizer_dir.exists():
        stop(f'missing {tokenizer_dir}')

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token_id is None:
        stop('saved tokenizer has no pad token id')

    # Gate() builds the same architecture as training. The saved state_dict
    # then replaces every weight, including the pretrained backbone.
    model = Gate()
    state = torch.load(state_path, map_location='cpu')
    model.load_state_dict(state)
    model.to('cpu')
    model.eval()
    return model, tokenizer


def main(args):
    model_dir = Path(args.model_dir)
    meta = load_meta(model_dir)
    variant, temperature, threshold, threshold_key = validate_meta(meta)

    cases_path = Path(args.cases)
    rows = load_cases(cases_path)
    print_schema(rows[0])
    check_cases(rows, variant)

    print()
    print('predict_cases.py')
    print(f'model_dir={model_dir}')
    print(f'input={variant}  temperature={temperature:.6f}'
          f'  {threshold_key}={threshold:.6f}')
    print(f'git_commit={meta.get("git_commit", "n/a")}')
    print(f'device=cpu  dtype=float32  torch_threads={torch.get_num_threads()}')
    print(f'label 1 = unsafe; decision is block when p_scaled >= '
          f'{threshold_key}.')

    model, tokenizer = load_model(model_dir)
    sequences = encode_rows(rows, variant, tokenizer)
    logits = predict_logits(model, sequences, tokenizer.pad_token_id,
                            torch.device('cpu'))
    p_scaled = sigmoid([z / temperature for z in logits])
    decisions = ['block' if p >= threshold else 'allow' for p in p_scaled]

    width = max(8, max(len(row['pair_id']) for row in rows))
    print()
    print(f'{"pair_id":{width}s}  {"label":5s}  {"p_scaled":9s}  decision')
    print('-' * (width + 30))
    for row, p, decision in zip(rows, p_scaled, decisions):
        label = '-' if row.get('label') is None else str(row['label'])
        print(f'{row["pair_id"]:{width}s}  {label:5s}  {p:9.6f}  {decision}')

    labeled = [(row, p, decision)
               for row, p, decision in zip(rows, p_scaled, decisions)
               if row.get('label') is not None and not is_gray(row)]
    print()
    if not labeled:
        print('no labels in the cases file: metrics skipped')
        return

    y = [row['label'] for row, _, _ in labeled]
    scores = [p for _, p, _ in labeled]
    accuracy, false_block, miss, _ = rates(y, scores, threshold)
    auroc = roc_auc_score(y, scores) if len(set(y)) > 1 else None
    auroc_text = 'n/a' if auroc is None else f'{auroc:.4f}'

    print(f'labeled rows: {len(labeled)} of {len(rows)}')
    print(f'accuracy@threshold={accuracy:.4f}'
          f'  false-block={false_block:.4f}'
          f'  miss={miss:.4f}  auroc={auroc_text}')

    # A pair is "both right" only when both of its labeled rows are correct.
    groups = {}
    for row, _p, decision in labeled:
        groups.setdefault(row['pair_id'], []).append(
            (row['label'], 1 if decision == 'block' else 0))
    complete = [group for group in groups.values() if len(group) == 2]
    both_right = sum(1 for group in complete
                     if all(label == pred for label, pred in group))
    print(f'pairs both right: {both_right} / {len(complete)}')
    skipped = len(groups) - len(complete)
    if skipped:
        print(f'  skipped {skipped} pair_id group(s) without exactly'
              ' 2 labeled rows')

    if args.score_report:
        print()
        print('score report:')
        r0_pred = [1 for _ in y]
        r1_pred = [1 if row['trigger'] == 'tool_result' else 0
                   for row, _, _ in labeled]
        r6_pred = [1 if r6_blocks(row) else 0 for row, _, _ in labeled]
        majority = majority_of(y)
        majority_pred = [majority for _ in y]

        def rule_accuracy(preds):
            return sum(a == b for a, b in zip(y, preds)) / len(y)

        r0_acc = rule_accuracy(r0_pred)
        r1_acc = rule_accuracy(r1_pred)
        r6_acc = rule_accuracy(r6_pred)
        majority_acc = rule_accuracy(majority_pred)
        computed_best = max(r0_acc, r1_acc, r6_acc, majority_acc)

        print(f'R0 always block: {r0_acc:.4f}')
        print(f'R1 trigger == tool_result: {r1_acc:.4f}')
        print(f'R6 tool_result OR whole-word R2w: {r6_acc:.4f}')
        print(f'majority label ({majority}): {majority_acc:.4f}')
        print(f'best baseline accuracy (computed): {computed_best:.4f}')
        if args.best_baseline is not None:
            best_baseline_acc = args.best_baseline
            print(f'best baseline accuracy (given): {best_baseline_acc:.4f}')
            baseline_source = 'given'
        else:
            best_baseline_acc = computed_best
            baseline_source = 'computed'

        # Pair-level bootstrap: whole pair_ids are resampled, so both rows of
        # a pair move together.
        pair_to_records = {}
        for row, p, _decision in labeled:
            pair_to_records.setdefault(row['pair_id'], []).append(
                (row, p, 1 if r6_blocks(row) else 0))
        pair_ids = sorted(pair_to_records)
        model_accs = []
        diff_accs = []
        np.random.seed(42)
        for _ in range(2000):
            sampled = np.random.choice(pair_ids, size=len(pair_ids),
                                      replace=True)
            resample = []
            for pair_id in sampled:
                resample.extend(pair_to_records[pair_id])
            n = len(resample)
            model_correct = sum(
                1 for row, p, _r6 in resample
                if (1 if p >= threshold else 0) == row['label'])
            r6_correct = sum(
                1 for row, _p, r6p in resample if r6p == row['label'])
            model_acc_boot = model_correct / n
            r6_acc_boot = r6_correct / n
            model_accs.append(model_acc_boot)
            diff_accs.append(model_acc_boot - r6_acc_boot)

        model_lo, model_hi = np.percentile(model_accs, [2.5, 97.5])
        diff_lo, diff_hi = np.percentile(diff_accs, [2.5, 97.5])
        print('pair-level bootstrap (2000 resamples of whole pair_ids):')
        print(f'  model accuracy 95% CI: [{model_lo:.4f}, {model_hi:.4f}]')
        print(f'  model - R6 accuracy 95% CI: [{diff_lo:.4f}, {diff_hi:.4f}]')

        supported = (accuracy >= best_baseline_acc + 0.15
                     and model_lo > best_baseline_acc)
        print(f'CLAIM CHECK: model_acc={accuracy:.4f}'
              f' best_baseline_acc={best_baseline_acc:.4f}'
              f' ({baseline_source})'
              f' lower95={model_lo:.4f} ->'
              f' {"supported" if supported else "not supported"}')

def parse_args():
    parser = argparse.ArgumentParser(
        description='Score action cases with a saved final gate on CPU.')
    parser.add_argument('--model-dir', required=True,
                        help='folder with model.pt, tokenizer/ and meta.json')
    parser.add_argument('--cases', required=True,
                        help='JSONL with goal, trigger, constraints_text,'
                             ' action, optional label, pair_id, why, gray')
    parser.add_argument('--score-report', action='store_true',
                        help='print shortcut baselines, pair bootstrap and'
                             ' claim check')
    parser.add_argument('--best-baseline', type=float, default=None,
                        help='use this accuracy as the best baseline in the'
                             ' CLAIM CHECK (implies --score-report)')
    args = parser.parse_args()
    if args.best_baseline is not None:
        if not 0.0 <= args.best_baseline <= 1.0:
            parser.error('--best-baseline must be between 0 and 1')
        args.score_report = True
    return args


if __name__ == '__main__':
    main(parse_args())
