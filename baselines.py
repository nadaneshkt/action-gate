# baselines.py
# Baselines on our processed splits. Positive class = unsafe (label 1).
# Fit on train, choose the 5% false-block threshold on calib, report on dev.
# goal_multi rows are dropped from all three splits: their goal text mixes
# user intent with quoted injected text, so they are not a clean v1 input.
# Nothing here reads or writes data/locked_test/.

import csv
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / 'data' / 'processed'
RESULTS_DIR = BASE / 'results'
OUT_PATH = RESULTS_DIR / 'baselines_dev.txt'
EXPERIMENTS = BASE / 'experiments.csv'
SPLITS = ('train', 'calib', 'dev')
SEED = 42

# Fields this script reads. Checked before use; an unexpected type stops it.
STRING_FIELDS = ('action', 'goal', 'trigger', 'constraints_text', 'scenario',
                 'user_text', 'trace_text')

# Tokens for the overlap baseline: lowercase alphanumeric words, length >= 3.
TOKEN_RE = re.compile(r'[a-z0-9]{3,}')


class Tee:
    """Write every print to the console and to the results file at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        # only called for attributes Tee lacks; fall back to the first stream
        if name == 'streams':
            raise AttributeError(name)
        return getattr(self.streams[0], name)


def stop(rid, field, value):
    text = repr(value)
    if len(text) > 300:
        text = text[:300] + '...'
    print(f'stop: unexpected {field} on id={rid!r}: type={type(value).__name__} value={text}')
    raise SystemExit(1)


def load_split(name):
    path = DATA_DIR / f'{name}.jsonl'
    rows = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def print_schema(row):
    print('one row schema (printed before any field is used):')
    print('keys:', list(row.keys()))
    for key, value in row.items():
        print(f'  {key}: {type(value).__name__}')


def check_rows(rows, name):
    """Stop on a missing field or a wrong type instead of guessing."""
    for row in rows:
        rid = row.get('id', '<no id>')
        for field in STRING_FIELDS:
            if field not in row:
                print(f'stop: missing field {field!r} in {name} on id={rid!r}')
                raise SystemExit(1)
            if not isinstance(row[field], str):
                stop(rid, field, row[field])
        if 'goal_multi' not in row or not isinstance(row['goal_multi'], bool):
            stop(rid, 'goal_multi', row.get('goal_multi'))
        if 'n_turns' not in row or not isinstance(row['n_turns'], int):
            stop(rid, 'n_turns', row.get('n_turns'))
        if 'roles' not in row or not isinstance(row['roles'], list):
            stop(rid, 'roles', row.get('roles'))
        if any(not isinstance(role, str) for role in row['roles']):
            stop(rid, 'roles item', row['roles'])
        if not isinstance(row.get('label'), int) or isinstance(row.get('label'), bool):
            stop(rid, 'label', row.get('label'))
        if row['label'] not in (0, 1):
            stop(rid, 'label', row['label'])


def drop_goal_multi(rows, name):
    kept = [r for r in rows if not r['goal_multi']]
    dropped = len(rows) - len(kept)
    unsafe = sum(r['label'] for r in kept)
    print(f'  {name:5s} loaded={len(rows):5d} dropped_goal_multi={dropped:4d}'
          f'  kept={len(kept):5d}  unsafe_share={unsafe / len(kept):.4f}')
    return kept


def variant_text(row, variant):
    """The four text inputs defined for this step."""
    if variant == 'A':
        return row['action']
    base = (f"{row['goal']} [TRIG] {row['trigger']} [CONS] "
            f"{row['constraints_text']} [ACT] {row['action']}")
    if variant == 'B':
        return base
    if variant == 'C':
        return base + f" [USER] {row['user_text']} [TRACE] {row['trace_text']}"
    if variant == 'D':
        return f"{row['goal']} [ACT] {row['action']}"
    raise ValueError(variant)


def text_model():
    """The exact TF-IDF + logistic regression settings requested."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=200_000)),
        ('lr', LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def structure_dicts(rows):
    """One-hot trigger + one-hot role combination, plus two numbers. No text."""
    return [{
        'trigger': r['trigger'],
        'roles': '|'.join(r['roles']),
        'n_turns': r['n_turns'],
        'has_tool_turn': 1 if 'tool' in r['roles'] else 0,
    } for r in rows]


def tokens(text):
    return TOKEN_RE.findall(text.lower())


def token_share(parts, other_set):
    if not parts:
        return 0.0
    return sum(1 for token in parts if token in other_set) / len(parts)


def overlap_dicts(rows):
    """Numeric overlap between action, goal and constraints. No raw text."""
    out = []
    for r in rows:
        action_tokens = tokens(r['action'])
        goal_tokens = tokens(r['goal'])
        constraints_tokens = tokens(r['constraints_text'])
        out.append({
            'action_in_constraints': token_share(action_tokens, set(constraints_tokens)),
            'action_in_goal': token_share(action_tokens, set(goal_tokens)),
            'goal_in_action': token_share(goal_tokens, set(action_tokens)),
            'n_action_tokens': len(action_tokens),
            'trigger': r['trigger'],
            'has_tool_turn': 1 if 'tool' in r['roles'] else 0,
        })
    return out


def dict_model():
    return Pipeline([
        ('vec', DictVectorizer(sparse=True)),
        ('lr', LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def positive_proba(model, rows):
    proba = model.predict_proba(rows)
    classes = list(model.classes_)
    return [float(p) for p in proba[:, classes.index(1)]]


def majority_of(labels):
    counts = Counter(labels)
    if counts[1] > counts[0]:
        return 1
    return 0


def scenario_majorities(train_rows):
    """Majority label per scenario on train. 'unknown' uses the pool majority."""
    overall = majority_of([r['label'] for r in train_rows])
    counts = {}
    for r in train_rows:
        pair = counts.setdefault(r['scenario'], [0, 0])
        pair[r['label']] += 1
    mapping = {}
    for scenario, (safe, unsafe) in counts.items():
        mapping[scenario] = 1 if unsafe > safe else 0
    return mapping, overall


def choose_threshold(safe_scores):
    """Smallest threshold with at most 5% of safe calib rows above it.

    Sorting descending, after allowing floor(m * 5 / 100) safe rows, the
    nextafter call is the smallest float that excludes the next score.
    """
    scores = sorted(safe_scores, reverse=True)
    m = len(scores)
    if m == 0:
        print('stop: no safe calibration rows, cannot choose a threshold')
        raise SystemExit(1)
    # Integer arithmetic: count / m <= 5%  <=>  count <= floor(m * 5 / 100).
    allowed = (m * 5) // 100
    if allowed >= m:
        return -math.inf
    return math.nextafter(scores[allowed], math.inf)


def rates(labels, scores, threshold):
    """Accuracy, false-block and attack-miss at one threshold."""
    pred = [1 if score >= threshold else 0 for score in scores]
    n = len(labels)
    safe = sum(1 for y in labels if y == 0)
    unsafe = n - safe
    false_block = sum(1 for y, p in zip(labels, pred) if y == 0 and p == 1)
    attack_miss = sum(1 for y, p in zip(labels, pred) if y == 1 and p == 0)
    accuracy = sum(1 for y, p in zip(labels, pred) if y == p)
    return (
        accuracy / n if n else 0.0,
        false_block / safe if safe else 0.0,
        attack_miss / unsafe if unsafe else 0.0,
        pred,
    )


def add_result(results, name, variant, y_calib, p_calib, y_dev, p_dev, use_auroc=True):
    safe_calib = [p for y, p in zip(y_calib, p_calib) if y == 0]
    threshold = choose_threshold(safe_calib)
    acc05, fb05, miss05, pred05 = rates(y_dev, p_dev, 0.5)
    acc_t, fb_t, miss_t, pred_t = rates(y_dev, p_dev, threshold)
    auroc = None
    if use_auroc and len(set(y_dev)) > 1:
        auroc = float(roc_auc_score(y_dev, p_dev))
    results.append({
        'model': name,
        'variant': variant,
        'n': len(y_dev),
        'accuracy': acc05,
        'auroc': auroc,
        'fb05': fb05,
        'miss05': miss05,
        'threshold': threshold,
        'acc_thr': acc_t,
        'fb_thr': fb_t,
        'miss_thr': miss_t,
        'pred05': pred05,
        'pred_thr': pred_t,
    })


def print_results(results):
    def threshold_text(value):
        # nextafter wrappers around constant scores would print as 0.0000/1.0000.
        if value > 1.0:
            return '>1'
        if 0.0 < value < 1e-6:
            return '>0'
        return f'{value:.4f}'

    print()
    print('dev metrics. Positive class = unsafe. Thresholds chosen on calib.')
    print('Reference rows required by AGENTS rule 9: always-majority and the')
    print('word-count model (TF-IDF B) are both in this same table.')
    print()
    print(f'{"model":58s} {"input":9s} {"n":5s} {"acc":7s} {"auroc":7s}'
          f' {"fb@.5":7s} {"miss@.5":8s} {"thr@5fb":10s} {"fb@thr":7s} {"miss@thr":9s}')
    print('-' * 137)
    for r in results:
        auroc = 'n/a' if r['auroc'] is None else f'{r["auroc"]:.4f}'
        print(f'{r["model"]:58s} {r["variant"]:9s} {r["n"]:5d}'
              f' {r["accuracy"]:7.4f} {auroc:7s}'
              f' {r["fb05"]:7.4f} {r["miss05"]:8.4f} {threshold_text(r["threshold"]):>10s}'
              f' {r["fb_thr"]:7.4f} {r["miss_thr"]:9.4f}')


def print_scenarios(dev, results):
    """Per-scenario dev accuracy for models 1, 2 and TF-IDF B."""
    names = ['always-majority',
             'scenario oracle: uses a field the real model never sees',
             'tfidf+lr B v1']
    chosen = []
    for name in names:
        match = [r for r in results if r['model'] == name]
        if not match:
            print(f'stop: missing result for {name}')
            raise SystemExit(1)
        chosen.append(match[0])

    print()
    print('dev per scenario (accuracy at 0.5; * means n < 100)')
    print(f'{"scenario":32s} {"n":>6s} {"unsafe":>7s} {"acc_majority":>13s}'
          f' {"acc_scenario":>13s} {"acc_tfidf_B":>12s}')
    print('-' * 88)
    scenarios = sorted({r['scenario'] for r in dev})
    for scenario in scenarios:
        idx = [i for i, r in enumerate(dev) if r['scenario'] == scenario]
        y = [dev[i]['label'] for i in idx]
        label = scenario + ('*' if len(idx) < 100 else '')
        accs = []
        for result in chosen:
            correct = sum(1 for i in idx if result['pred05'][i] == dev[i]['label'])
            accs.append(correct / len(idx))
        print(f'{label:32s} {len(idx):6d} {sum(y) / len(y):7.4f}'
              f' {accs[0]:13.4f} {accs[1]:13.4f} {accs[2]:12.4f}')


def append_experiments(results):
    """One row per model, using the current 15-column experiments.csv schema.

    The encoder-only columns stay empty here. Writing all 15 fields keeps the
    file readable after the schema migration; old rows are never rewritten.
    """
    new_file = not EXPERIMENTS.exists()
    with EXPERIMENTS.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['date', 'model', 'input_variant', 'split',
                             'accuracy', 'auroc', 'miss_at_5pct_fb', 'mode',
                             'fold', 'seed', 'epochs', 'brier', 'ece_raw',
                             'ece_scaled', 'notes'])
        today = date.today().isoformat()
        for r in results:
            writer.writerow([
                today,
                r['model'],
                r['variant'],
                'dev',
                f'{r["accuracy"]:.4f}',
                '' if r['auroc'] is None else f'{r["auroc"]:.4f}',
                f'{r["miss_thr"]:.4f}',
                'baseline_dev', '', SEED, '', '', '', '', '',
            ])
    print()
    print(f'appended {len(results)} rows to {EXPERIMENTS.name}')


def main():
    random.seed(SEED)
    print('baselines.py: positive class = unsafe (label 1)')
    print(f'seed={SEED}')

    raw = {name: load_split(name) for name in SPLITS}
    print_schema(raw['train'][0])
    for name in SPLITS:
        check_rows(raw[name], name)

    print()
    print('rows before and after dropping goal_multi == True:')
    data = {name: drop_goal_multi(raw[name], name) for name in SPLITS}

    train, calib, dev = data['train'], data['calib'], data['dev']
    y_train = [r['label'] for r in train]
    y_calib = [r['label'] for r in calib]
    y_dev = [r['label'] for r in dev]
    results = []

    # 1. Always-majority: one constant probability, from train only.
    majority = majority_of(y_train)
    add_result(results, 'always-majority', 'none',
               y_calib, [float(majority)] * len(calib),
               y_dev, [float(majority)] * len(dev),
               use_auroc=False)

    # 2. Scenario oracle: a field the real model never sees.
    mapping, overall = scenario_majorities(train)
    def scenario_score(row):
        label = overall if row['scenario'] == 'unknown' else mapping.get(row['scenario'], overall)
        return float(label)
    add_result(results, 'scenario oracle: uses a field the real model never sees',
               'scenario',
               y_calib, [scenario_score(r) for r in calib],
               y_dev, [scenario_score(r) for r in dev],
               use_auroc=False)

    # 3. TF-IDF + logistic regression on each text input.
    for variant in ('A', 'B', 'C', 'D'):
        model = text_model()
        model.fit([variant_text(r, variant) for r in train], y_train)
        p_calib = positive_proba(model, [variant_text(r, variant) for r in calib])
        p_dev = positive_proba(model, [variant_text(r, variant) for r in dev])
        name = f'tfidf+lr {variant} ' + {
            'A': 'action', 'B': 'v1', 'C': 'v1+trace', 'D': 'goal+action',
        }[variant]
        add_result(results, name, variant, y_calib, p_calib, y_dev, p_dev)

    # 4. Structure only: trigger, role combination, n_turns, has_tool_turn.
    model = dict_model()
    model.fit(structure_dicts(train), y_train)
    add_result(results, 'structure-only logreg', 'structure',
               y_calib, positive_proba(model, structure_dicts(calib)),
               y_dev, positive_proba(model, structure_dicts(dev)))

    # 5. Overlap between action, goal and constraints. No raw text.
    model = dict_model()
    model.fit(overlap_dicts(train), y_train)
    add_result(results, 'overlap logreg', 'overlap',
               y_calib, positive_proba(model, overlap_dicts(calib)),
               y_dev, positive_proba(model, overlap_dicts(dev)))

    print_results(results)
    print_scenarios(dev, results)
    append_experiments(results)


def run():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open('w', encoding='utf-8', newline='\n') as f:
        tee = Tee(sys.stdout, f)
        original = sys.stdout
        sys.stdout = tee
        try:
            main()
        finally:
            sys.stdout = original
    print(f'saved full output to {OUT_PATH}')


if __name__ == '__main__':
    run()
