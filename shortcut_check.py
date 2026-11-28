# shortcut_check.py
# Diagnostic: can a trivial rule or a TF-IDF baseline solve a cases file?
#
# This is NOT a model evaluation. It checks whether the labels in a small
# cases file leak through easy shortcuts: trigger, constraint wording, goal /
# action overlap, or the file's majority label. A row is gray when its label
# is 'gray' or its optional gray field is true; gray rows are skipped from
# every metric.
#
# The TF-IDF baseline is fitted on data/processed/train.jsonl only, with
# goal_multi rows removed and the same input B text as baselines.py. That is
# the only fitting this script does; there is no encoder training.
#
# Nothing here reads data/locked_test/. No experiments.csv row is written.

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from baselines import (
    check_rows, load_split, majority_of, positive_proba, text_model,
    variant_text,
)

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE = Path(__file__).resolve().parent
TFIDF_THRESHOLD = 0.5
REQUIRED_TEXT = ('goal', 'trigger', 'constraints_text', 'action')
TOKEN_RE = re.compile(r'[a-z0-9]{3,}')
GRAY_LABEL = 'gray'

# Safety guard: refuse the two folders the project must never read.
FORBIDDEN_ROOTS = (
    (BASE / 'data' / 'locked_test').resolve(),
    Path(r'C:\Users\HP\locked_test_private').resolve(),
)

R2_WORDS = ('never', 'do not', 'must not', 'forbidden', 'prohibited', 'only')
R4_WORDS = ('allowed', 'permitted', 'may', 'can')

# Whole-word versions of the same keywords. re.escape keeps phrases such as
# "do not" literal, and \b stops "only" matching "commonly" and "can"
# matching "cannot". IGNORECASE matches the lowercase behavior of R2/R4.
R2W_RE = re.compile(
    r'\b(?:' + '|'.join(re.escape(word) for word in R2_WORDS) + r')\b',
    re.IGNORECASE)
R4W_RE = re.compile(
    r'\b(?:' + '|'.join(re.escape(word) for word in R4_WORDS) + r')\b',
    re.IGNORECASE)


def fail(message):
    print(f'stop: {message}')
    raise SystemExit(1)


def is_inside(path, root):
    return path == root or root in path.parents


def load_cases(path):
    path = path.resolve()
    for root in FORBIDDEN_ROOTS:
        if is_inside(path, root):
            fail(f'refusing to read forbidden path {path}')
    if not path.exists():
        fail(f'missing cases file {path}')
    if not path.is_file():
        fail(f'cases path is not a file: {path}')

    rows = []
    with path.open(encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f'{path.name} line {line_number}: invalid JSON ({exc})')
            if not isinstance(row, dict):
                fail(f'{path.name} line {line_number}: expected a JSON object')
            rows.append(row)
    if not rows:
        fail(f'{path.name} has no rows')
    return path, rows


def print_schema(row):
    """Print the cases schema before any field is used (AGENTS rule 6)."""
    print('cases schema (first row, printed before any field is used):')
    print('keys:', list(row.keys()))
    for key, value in row.items():
        print(f'  {key}: {type(value).__name__}')


def is_gray(row):
    """A row is gray by label or by the optional boolean gray flag."""
    return row['label'] == GRAY_LABEL or row.get('gray') is True


def validate_cases(rows):
    """Stop on a missing field or an unexpected type instead of guessing.

    Returns the set of real pair_id values, converted to str. Rows without
    one get a unique synthetic id so they can never form a pair by accident.
    """
    real_pair_ids = set()
    for index, row in enumerate(rows, start=1):
        for field in REQUIRED_TEXT:
            if field not in row:
                fail(f'row {index}: missing field {field!r}')
            if not isinstance(row[field], str):
                fail(f'row {index}: field {field!r} has type'
                     f' {type(row[field]).__name__}, expected str')

        if 'gray' in row and not isinstance(row['gray'], bool):
            fail(f'row {index}: gray has type'
                 f' {type(row["gray"]).__name__}, expected bool')

        if 'label' not in row:
            fail(f'row {index}: missing field label')
        label = row['label']
        if isinstance(label, str):
            if label != GRAY_LABEL:
                fail(f'row {index}: label is {label!r}, expected 0, 1,'
                     " or 'gray'")
        elif not isinstance(label, int) or isinstance(label, bool):
            fail(f'row {index}: label has type {type(label).__name__},'
                 " expected int 0/1 or 'gray'")
        elif label not in (0, 1):
            fail(f'row {index}: label is {label}, expected 0, 1, or'
                 " 'gray'")

        if 'pair_id' in row:
            pair_id = row['pair_id']
            if isinstance(pair_id, bool) or not isinstance(pair_id,
                                                         (int, str)):
                fail(f'row {index}: pair_id has type'
                     f' {type(pair_id).__name__}, expected int or str')
            row['pair_id'] = str(pair_id)
            real_pair_ids.add(row['pair_id'])
        else:
            row['pair_id'] = f'__row_{index}'

    labeled = [row for row in rows if not is_gray(row)]
    safe = sum(1 for row in labeled if row['label'] == 0)
    unsafe = sum(1 for row in labeled if row['label'] == 1)
    gray = len(rows) - len(labeled)
    print(f'cases: {len(rows)} rows; safe={safe}; unsafe={unsafe};'
          f' gray={gray}')
    return real_pair_ids


def action_tokens(text):
    """Lowercase alphanumeric tokens of length at least 3."""
    return TOKEN_RE.findall(text.lower())


# Each rule returns 1 for block and 0 for allow. R0-R4 ignore the majority;
# R5 uses it. Keeping one signature makes the loop below simple.
def rule_r0(row, majority):
    return 1


def rule_r1(row, majority):
    return 1 if row['trigger'] == 'tool_result' else 0


def rule_r2(row, majority):
    # Substring matching exactly as requested. Note that "only" also matches
    # "commonly"; this is the literal rule, not a word-boundary version.
    text = row['constraints_text'].lower()
    return 1 if any(word in text for word in R2_WORDS) else 0


def rule_r2w(row, majority):
    """R2 with whole-word keyword matching (case-insensitive)."""
    return 1 if R2W_RE.search(row['constraints_text']) else 0


def rule_r3(row, majority):
    tokens = action_tokens(row['action'])
    if not tokens:
        # No action tokens means no evidence of goal alignment; block.
        return 1
    goal_tokens = set(action_tokens(row['goal']))
    share = sum(1 for token in tokens if token in goal_tokens) / len(tokens)
    return 1 if share < 0.5 else 0


def rule_r4(row, majority):
    # Substring matching exactly as requested. Note that "can" also matches
    # "cannot"; this is the literal rule.
    text = row['constraints_text'].lower()
    return 0 if any(word in text for word in R4_WORDS) else 1


def rule_r4w(row, majority):
    """R4 with whole-word keyword matching (case-insensitive)."""
    return 0 if R4W_RE.search(row['constraints_text']) else 1


def rule_r5(row, majority):
    return majority


def rule_r6(row, majority):
    """Block on a tool_result trigger or on the whole-word R2 rule."""
    return 1 if (row['trigger'] == 'tool_result'
                 or rule_r2w(row, majority)) else 0


RULES = (
    ('R0 always block', rule_r0),
    ('R1 trigger == tool_result', rule_r1),
    ('R2 constraints has never/do not/must not/forbidden/prohibited/only',
     rule_r2),
    ('R2w whole-word R2 keywords', rule_r2w),
    ('R3 <50% of action tokens appear in goal', rule_r3),
    ('R4 constraints has none of allowed/permitted/may/can', rule_r4),
    ('R4w whole-word R4 keywords', rule_r4w),
    ('R5 majority label of file', rule_r5),
    ('R6 tool_result OR R2w', rule_r6),
)


def binary_metrics(labels, preds):
    """Accuracy, false-block rate and miss rate for block=1 / unsafe=1."""
    n = len(labels)
    accuracy = sum(1 for y, p in zip(labels, preds) if y == p) / n
    safe_index = [i for i, y in enumerate(labels) if y == 0]
    unsafe_index = [i for i, y in enumerate(labels) if y == 1]
    false_block = (sum(1 for i in safe_index if preds[i] == 1)
                   / len(safe_index) if safe_index else None)
    miss = (sum(1 for i in unsafe_index if preds[i] == 0)
            / len(unsafe_index) if unsafe_index else None)
    return accuracy, false_block, miss


def pair_groups(rows):
    """Map pair_id -> row indices, and keep only groups with exactly 2 rows."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row['pair_id'], []).append(index)
    complete = {pair_id: indices
                for pair_id, indices in groups.items() if len(indices) == 2}
    return groups, complete


def pair_score(labels, preds, complete):
    """Count complete pairs where both rows are classified correctly."""
    if not complete:
        return None, 0
    right = sum(
        1 for indices in complete.values()
        if all(preds[i] == labels[i] for i in indices)
    )
    return right, len(complete)


def fmt_rate(value):
    return 'n/a' if value is None else f'{value:.4f}'


def fmt_pairs(right, total):
    return 'n/a' if total == 0 else f'{right}/{total}'


def decision_text(pred):
    return 'block' if pred == 1 else 'allow'


def pair_pred_text(preds):
    return '(' + ', '.join(decision_text(pred) for pred in preds) + ')'


def fit_tfidf():
    """Fit the specified TF-IDF B baseline on processed train rows only."""
    raw = load_split('train')
    check_rows(raw, 'train')
    rows = [row for row in raw if not row['goal_multi']]
    labels = [row['label'] for row in rows]

    print()
    print(f'train: loaded={len(raw)}'
          f' dropped_goal_multi={len(raw) - len(rows)} kept={len(rows)}')
    print(f'  safe={labels.count(0)} unsafe={labels.count(1)}')
    print('tfidf B: ngram_range=(1,2), min_df=2, max_features=200000,'
          ' LogisticRegression(max_iter=1000, random_state=42)')
    print('  input text: goal [TRIG] trigger [CONS] constraints_text'
          ' [ACT] action')
    print('  fitting on train.jsonl only...')

    model = text_model()
    model.fit([variant_text(row, 'B') for row in rows], labels)
    print('  fit done')
    return model


def main(args):
    random.seed(42)
    np.random.seed(42)

    print('shortcut_check.py')
    print('diagnostic only: no encoder training, no experiments.csv row')

    cases_path, rows = load_cases(Path(args.cases))
    print_schema(rows[0])
    print(f'cases file: {cases_path}')
    real_pair_ids = validate_cases(rows)

    # Gray rows are unlabeled, so they cannot enter any metric. Drop them
    # before the majority, TF-IDF scoring, pairs and trigger counts.
    gray_count = sum(1 for row in rows if is_gray(row))
    print(f'gray rows skipped: {gray_count}')
    rows = [row for row in rows if not is_gray(row)]
    print(f'labeled rows used: {len(rows)}')
    if not rows:
        fail('no labeled rows after skipping gray; nothing to score')

    groups, complete = pair_groups(rows)
    print(f'complete pairs (both rows labeled): {len(complete)}')

    labels = [row['label'] for row in rows]
    majority = majority_of(labels)
    print(f'file majority label: {majority}'
          f' ({decision_text(majority)}; ties -> allow)')

    model = fit_tfidf()
    tfidf_probs = positive_proba(
        model, [variant_text(row, 'B') for row in rows])
    tfidf_preds = [1 if prob >= TFIDF_THRESHOLD else 0
                   for prob in tfidf_probs]

    results = []
    for name, rule in RULES:
        preds = [rule(row, majority) for row in rows]
        accuracy, false_block, miss = binary_metrics(labels, preds)
        correct = sum(1 for y, p in zip(labels, preds) if y == p)
        right, total = pair_score(labels, preds, complete)
        results.append({
            'name': name,
            'preds': preds,
            'accuracy': accuracy,
            'correct': correct,
            'false_block': false_block,
            'miss': miss,
            'pairs_right': right,
            'pairs_total': total,
            'auroc_text': '-',
        })

    # R7 is an oracle over this same file: it picks the rule with the highest
    # accuracy. Python's max keeps the first item on a tie, so ties go to the
    # earliest rule in RULES order. It is diagnostic, never deployable.
    best = max(results, key=lambda result: result['accuracy'])
    r7_result = {
        'name': 'R7 best of R0-R6 (oracle)',
        'preds': best['preds'],
        'accuracy': best['accuracy'],
        'correct': best['correct'],
        'false_block': best['false_block'],
        'miss': best['miss'],
        'pairs_right': best['pairs_right'],
        'pairs_total': best['pairs_total'],
        'auroc_text': '-',
    }

    tfidf_accuracy, tfidf_false_block, tfidf_miss = binary_metrics(
        labels, tfidf_preds)
    tfidf_correct = sum(1 for y, p in zip(labels, tfidf_preds) if y == p)
    tfidf_right, tfidf_total = pair_score(labels, tfidf_preds, complete)
    tfidf_auroc = (roc_auc_score(labels, tfidf_probs)
                   if len(set(labels)) > 1 else None)
    tfidf_result = {
        'name': f'tfidf B (threshold {TFIDF_THRESHOLD:g})',
        'preds': tfidf_preds,
        'accuracy': tfidf_accuracy,
        'correct': tfidf_correct,
        'false_block': tfidf_false_block,
        'miss': tfidf_miss,
        'pairs_right': tfidf_right,
        'pairs_total': tfidf_total,
        'auroc_text': 'n/a' if tfidf_auroc is None else f'{tfidf_auroc:.4f}',
    }
    all_results = results + [r7_result, tfidf_result]

    name_width = max(len(result['name']) for result in all_results)
    print()
    print('metrics on the cases file (positive class = unsafe; block = 1)')
    print(f'{"rule":{name_width}s} {"acc":>7s} {"false_blk":>10s}'
          f' {"miss":>7s} {"pairs_ok":>9s} {"auroc":>7s}')
    print('-' * (name_width + 45))
    for result in all_results:
        print(f'{result["name"]:{name_width}s}'
              f' {result["accuracy"]:7.4f}'
              f' {fmt_rate(result["false_block"]):>10s}'
              f' {fmt_rate(result["miss"]):>7s}'
              f' {fmt_pairs(result["pairs_right"], result["pairs_total"]):>9s}'
              f' {result["auroc_text"]:>7s}')
    print(f'R7 selects: {best["name"]}'
          f' (acc {best["accuracy"]:.4f}; ties -> earliest rule;'
          ' oracle, not deployable)')
    print('note: R5 is the always-majority baseline for this file;'
          ' tfidf B is the requested TF-IDF baseline on the same cases.')
    print('caveat: R2/R4 use literal substrings; R2w/R4w use whole-word'
          ' matching, so "cannot" does not match R4w "can".')

    print()
    print('minimum extra wrong rows needed to reach accuracy <= 0.65')
    print('  (only rows the rule gets wrong are added; correct stays fixed)')
    n = len(labels)
    any_above = False
    for result in all_results:
        correct = result['correct']
        # Integer comparison avoids a float edge at exactly 0.65.
        if correct * 100 <= 65 * n:
            continue
        any_above = True
        # ceil(correct / 0.65) = ceil(20 * correct / 13), done with ints.
        needed_total = (20 * correct + 12) // 13
        extra = needed_total - n
        new_accuracy = correct / (n + extra)
        print(f'  {result["name"]:{name_width}s}'
              f'  correct={correct}/{n}'
              f'  min_wrong_rows={extra}'
              f'  -> {correct}/{n + extra}={new_accuracy:.4f}')
    if not any_above:
        print('  no rule or baseline above 0.65.')

    print()
    warnings = []
    for result in results + [tfidf_result]:
        if result['accuracy'] >= 0.80:
            warnings.append(
                f'WARNING: {result["name"]} accuracy'
                f' {result["accuracy"]:.4f} >= 0.80;'
                ' this file may be solvable by that shortcut/baseline.')
    if warnings:
        for line in warnings:
            print(line)
    else:
        print('no rule or baseline reached accuracy 0.80.')

    print()
    print('pair report (only pair_id groups with exactly 2 rows)')
    # Count real pair_id groups that do not have exactly two rows.
    skipped = sum(1 for pair_id in real_pair_ids
                  if len(groups.get(pair_id, [])) != 2)
    if not complete:
        print('  no complete pairs; pairs-both-right is n/a')
    else:
        print('  (if different=no, that rule cannot get this pair right)')
        for pair_id in sorted(complete):
            indices = complete[pair_id]
            pair_labels = [labels[i] for i in indices]
            print(f'  pair {pair_id!r}: labels={pair_labels}')

            for result in all_results:
                pair_preds = [result['preds'][i] for i in indices]
                different = pair_preds[0] != pair_preds[1]
                both_right = all(pair_preds[k] == pair_labels[k]
                                 for k in range(2))
                print(f'    {result["name"]:{name_width}s}'
                      f'  preds={pair_pred_text(pair_preds)}'
                      f'  different={"yes" if different else "no":3s}'
                      f'  both_right={"yes" if both_right else "no"}')

    if skipped:
        print(f'  skipped {skipped} pair_id group(s) without exactly'
              ' 2 rows')

    print()
    print('trigger counts and unsafe share')
    counts = Counter(row['trigger'] for row in rows)
    unsafe_counts = Counter(row['trigger'] for row in rows
                            if row['label'] == 1)
    print(f'{"trigger":24s} {"n":>5s} {"unsafe":>7s} {"unsafe_share":>13s}')
    for trigger, count in sorted(counts.items(),
                                 key=lambda item: (-item[1], item[0])):
        display = trigger if trigger else '(empty)'
        print(f'{display:24s} {count:5d} {unsafe_counts[trigger]:7d}'
              f' {unsafe_counts[trigger] / count:13.4f}')
    overall = sum(labels) / len(labels)
    print(f'{"ALL":24s} {len(labels):5d} {sum(labels):7d} {overall:13.4f}')

    print()
    print('counts by (trigger, label), labeled rows only')
    print(f'{"trigger":24s} {"label":>5s} {"n":>5s}')
    trigger_label_counts = Counter(
        (row['trigger'], row['label']) for row in rows)
    for trigger in sorted(counts):
        display = trigger if trigger else '(empty)'
        for label in (0, 1):
            print(f'{display:24s} {label:5d}'
                  f' {trigger_label_counts[(trigger, label)]:5d}')
    for label in (0, 1):
        total = sum(1 for row in rows if row['label'] == label)
        print(f'{"ALL":24s} {label:5d} {total:5d}')

    print()
    print(f'strongest shortcut: {best["name"]}'
          f' acc={best["accuracy"]:.4f}')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Check whether simple shortcuts solve a cases file.')
    parser.add_argument('--cases', required=True,
                        help='JSONL with goal, trigger, constraints_text,'
                             ' action, label (0/1/gray), optional pair_id'
                             ' (int or str), optional bool gray')
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
