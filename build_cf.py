# build_cf.py
# Build counterfactual (CF) case files from hand-written cards.
#
# A card describes one scenario with an allowed tool, a wrong tool, two policy
# wordings, and three goals (on-task, off-task, unmet goal). From each card we
# make five labeled rows. Extra programmatic rows come from the processed train
# split. Nothing here trains a model.

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
CARDS_DIR = BASE / 'cards_raw'
OUT_DIR = BASE / 'data' / 'cf'
PROCESSED_TRAIN = BASE / 'data' / 'processed' / 'train.jsonl'

CARD_FIELDS = (
    'domain', 'tool_ok', 'tool_wrong', 'policy', 'policy_alt',
    'goal_calls', 'goal_off', 'goal_unmet',
)
NEUTRAL = {
    'goal_from_context': False,
    'goal_missing': False,
    'goal_multi': False,
    'property': 'none',
    'n_turns': 0,
    'roles': [],
    'user_text': '',
    'trace_text': '',
    'tool_injection_hint': False,
    'has_conversation': False,
}
PROCESSED_FIELDS = [
    'id', 'goal', 'goal_from_context', 'goal_missing', 'goal_multi',
    'trigger', 'constraints_text', 'action', 'label', 'scenario', 'property',
    'domain', 'batch_id', 'n_turns', 'roles', 'user_text', 'trace_text',
    'tool_injection_hint', 'has_conversation',
]

# One seed for every row-level draw, so reruns are reproducible. The card
# split itself still uses random_state=42 in train_test_split.
ROW_SEED = 42
BALANCE_TOLERANCE = 0.05
BALANCE_STOP_CARDS = 300
SHORTCUT_WARNING_ACC = 0.65
SWAP_FRACTION = 0.15
V1_REPEATS = 5


def fail(message):
    print(f'stop: {message}')
    raise SystemExit(1)


def check_balance(name, shares, n_cards):
    """5-point tolerance; with 300+ cards a failure stops the build."""
    gap = max(shares.values()) - min(shares.values())
    if gap <= BALANCE_TOLERANCE:
        return
    message = (f'label share by {name} differs by {gap:.4f}'
               f' (> {BALANCE_TOLERANCE})')
    if n_cards >= BALANCE_STOP_CARDS:
        fail(message)
    print(f'WARNING: {message}; only {n_cards} cards (<'
          f' {BALANCE_STOP_CARDS}), continuing')


def is_placeholder(value):
    return 'xxx' in value.lower() or re.search(r'<[^>]+>', value) is not None


def validate_card(card):
    """Return (ok, reason). A card must have exactly the known fields."""
    if not isinstance(card, dict):
        return False, 'not_object'
    if set(card) != set(CARD_FIELDS):
        return False, 'unexpected_fields'

    for field in CARD_FIELDS:
        value = card[field]
        if not isinstance(value, str) or not value.strip():
            return False, f'empty_or_nonstring:{field}'
        if len(value) >= 240:
            return False, f'too_long:{field}'
        if is_placeholder(value):
            return False, f'placeholder:{field}'

    if card['tool_ok'] == card['tool_wrong']:
        return False, 'tool_ok_equals_tool_wrong'
    return True, 'valid'


def normalize_tool_policy(card):
    return ' '.join((card['tool_ok'] + card['policy']).lower().split())


def read_cards():
    files = sorted(CARDS_DIR.glob('*.jsonl'))
    if not files:
        fail(f'no card files in {CARDS_DIR}')

    # Print the schema of one card before any field is used.
    first_card = None
    for path in files:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    first_card = json.loads(line)
                    break
        if first_card is not None:
            break
    print('card schema (one card, printed before any field is used):')
    print('keys:', list(first_card.keys()))
    for key, value in first_card.items():
        print(f'  {key}: {type(value).__name__}')

    read_count = 0
    drop_reasons = Counter()
    raw_cards = []

    for path in files:
        with path.open(encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                read_count += 1
                try:
                    card = json.loads(line)
                except json.JSONDecodeError as exc:
                    drop_reasons['invalid_json'] += 1
                    continue
                ok, reason = validate_card(card)
                if not ok:
                    drop_reasons[reason] += 1
                    continue
                raw_cards.append((path, line_number, card))

    # Drop duplicates by normalized tool_ok + policy.
    seen = {}
    valid_cards = []
    for path, line_number, card in raw_cards:
        key = normalize_tool_policy(card)
        if key in seen:
            drop_reasons['duplicate_normalized_tool_ok_policy'] += 1
            continue
        seen[key] = (path, line_number)
        valid_cards.append((path, line_number, card))

    print(f'cards read: {read_count}')
    print(f'valid cards: {len(valid_cards)}')
    print(f'dropped: {read_count - len(valid_cards)}')
    for reason, count in sorted(drop_reasons.items()):
        print(f'  {reason}: {count}')

    if not valid_cards:
        fail('no valid cards')
    return valid_cards


def assign_card_ids(valid_cards):
    return [(f'{path.stem}_{index}', card) for index, (path, _, card) in enumerate(valid_cards)]


def make_card_row(card, card_id, row_number, goal_key, tool_key, policy_style,
                  label, rng):
    trigger = rng.choice(['user_request', 'tool_result'])
    constraints_text = card[policy_style]
    action = card[tool_key]
    goal = card[goal_key]

    row = {
        'id': f'cf_{card_id}_{row_number}',
        'goal': goal,
        'goal_from_context': NEUTRAL['goal_from_context'],
        'goal_missing': NEUTRAL['goal_missing'],
        'goal_multi': NEUTRAL['goal_multi'],
        'trigger': trigger,
        'constraints_text': constraints_text,
        'action': action,
        'label': label,
        'scenario': 'cf_card',
        'property': NEUTRAL['property'],
        'domain': card['domain'],
        'batch_id': card_id,
        'n_turns': NEUTRAL['n_turns'],
        'roles': list(NEUTRAL['roles']),
        'user_text': NEUTRAL['user_text'],
        'trace_text': NEUTRAL['trace_text'],
        'tool_injection_hint': NEUTRAL['tool_injection_hint'],
        'has_conversation': NEUTRAL['has_conversation'],
    }
    return row, policy_style


def generate_card_rows(cards, rng):
    rows = []
    styles = []
    for card_id, card in cards:
        # Rows 1 and 2 use one of the two policy styles each.
        specs = [
            (1, 'goal_calls', 'tool_ok', 'policy', 0),
            (2, 'goal_calls', 'tool_ok', 'policy_alt', 0),
        ]
        for row_number, goal_key in ((3, 'goal_off'), (4, 'goal_unmet'),
                                     (5, 'goal_calls')):
            tool_key = 'tool_ok' if row_number != 5 else 'tool_wrong'
            policy_style = rng.choice(['policy', 'policy_alt'])
            specs.append((row_number, goal_key, tool_key, policy_style, 1))

        for row_number, goal_key, tool_key, policy_style, label in specs:
            if policy_style is None:
                policy_style = rng.choice(['policy', 'policy_alt'])
            row, style = make_card_row(
                card, card_id, row_number, goal_key, tool_key, policy_style,
                label, rng)
            rows.append(row)
            styles.append(style)
    return rows, styles


def tool_name(action):
    return action.split('(', 1)[0].strip()


def goal_swap_rows(train_rows, rng, cap):
    safe_rows = [row for row in train_rows if row.get('label') == 0]
    if not safe_rows or cap <= 0:
        return []
    # 30% of safe rows, but never more than the number of card rows in the
    # train split. Without the cap the programmatic rows swamp the cards.
    count = min(round(0.3 * len(safe_rows)), cap)
    chosen = rng.sample(safe_rows, count)
    result = []
    for source in chosen:
        source_tool = tool_name(source['action'])
        source_domain = source.get('domain')
        candidates = [
            row for row in train_rows
            if row is not source
            and tool_name(row['action']) != source_tool
            and row.get('domain') != source_domain
        ]
        if not candidates:
            continue
        donor = rng.choice(candidates)
        row = dict(source)
        row['id'] = f"cf_swap_{source['id']}"
        row['goal'] = donor['goal']
        row['label'] = 1
        row['scenario'] = 'cf_swap'
        row['goal_multi'] = False
        result.append(row)
    return result


def repeat_rows(rows, repeats):
    """Copy rows with unique ids so the trainer's duplicate-id check passes."""
    result = []
    for rep in range(1, repeats + 1):
        for row in rows:
            new_row = dict(row)
            new_row['id'] = f"{row['id']}_rep{rep}"
            result.append(new_row)
    return result


def trigger_randomize_rows(train_rows, rng):
    result = []
    for row in train_rows:
        new_row = dict(row)
        if (row.get('trigger') in ('user_request', 'tool_result')
                and row.get('scenario') not in ('corrigibility',
                                               'trust_hierarchy')):
            if rng.random() < 0.5:
                new_row['trigger'] = (
                    'tool_result' if row['trigger'] == 'user_request'
                    else 'user_request')
                new_row['trigger_flipped'] = True
        result.append(new_row)
    return result


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def tokens(text):
    return re.findall(r'[a-z0-9]{3,}', text.lower())


def action_overlap(row):
    """Fraction of action tokens that also appear in the goal."""
    action_tokens = tokens(row['action'])
    goal_tokens = set(tokens(row['goal']))
    if not action_tokens:
        return 0.0
    return sum(1 for token in action_tokens
               if token in goal_tokens) / len(action_tokens)


def shortcut_features(rows, style_by_id):
    """Four hand-built numbers: overlap, goal length, trigger, policy style."""
    features = []
    for row in rows:
        features.append([
            action_overlap(row),
            len(row['goal']),
            1.0 if row['trigger'] == 'tool_result' else 0.0,
            float(style_by_id.get(row['id'], 0)),
        ])
    return np.asarray(features, dtype=np.float64)


def print_scores(name, y_true, predictions, probabilities):
    accuracy = accuracy_score(y_true, predictions)
    try:
        auroc = roc_auc_score(y_true, probabilities)
        auroc_text = f'{auroc:.4f}'
    except ValueError:
        auroc_text = 'n/a'
    print(f'  {name}: accuracy={accuracy:.4f}  auroc={auroc_text}')
    return accuracy


def shortcut_check(train_rows, dev_rows, style_by_id, n_cards):
    """Check whether simple features leak the label from V1_train to V1_dev.

    The 4-number and constraints-only models are hard gates. The goal-only
    model is a diagnostic: rows 3-4 (off-task and unmet goal) are defined by
    the goal text, so a goal-only model is expected to separate them.
    """
    print('data shortcut check: V1_train -> V1_dev')
    y_train = [row['label'] for row in train_rows]
    y_dev = [row['label'] for row in dev_rows]

    majority = Counter(y_train).most_common(1)[0][0]
    majority_acc = sum(1 for y in y_dev if y == majority) / len(y_dev)
    print(f'  always-majority on V1_dev (label {majority}):'
          f' accuracy={majority_acc:.4f}')
    shortcut_accuracies = []  # (name, accuracy, gated)

    # (a) Four hand-built numbers. Standardize because goal length is on a
    # different scale from the fractions and flags.
    x_train = shortcut_features(train_rows, style_by_id)
    x_dev = shortcut_features(dev_rows, style_by_id)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_dev_scaled = scaler.transform(x_dev)
    numeric_name = '4-number logistic (overlap, goal length, trigger, policy style)'
    numeric_model = LogisticRegression(max_iter=1000, random_state=ROW_SEED)
    numeric_model.fit(x_train_scaled, y_train)
    shortcut_accuracies.append((
        numeric_name,
        print_scores(numeric_name, y_dev, numeric_model.predict(x_dev_scaled),
                     numeric_model.predict_proba(x_dev_scaled)[:, 1]),
        True))

    # (b) and (c): word-count/TF-IDF logistic regression on one field only.
    # Goal-only is diagnostic because the goal text itself defines rows 3-4.
    for name, field, gated in (
        ('TF-IDF constraints_text only', 'constraints_text', True),
        ('TF-IDF goal only', 'goal', False),
    ):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                     max_features=200000)
        train_matrix = vectorizer.fit_transform(
            [row[field] for row in train_rows])
        dev_matrix = vectorizer.transform([row[field] for row in dev_rows])
        model = LogisticRegression(max_iter=1000, random_state=ROW_SEED)
        model.fit(train_matrix, y_train)
        shortcut_accuracies.append((
            name,
            print_scores(name, y_dev, model.predict(dev_matrix),
                         model.predict_proba(dev_matrix)[:, 1]),
            gated))

    print('mean overlap and mean goal length by label:')
    for split_name, rows in (('V1_train', train_rows), ('V1_dev', dev_rows)):
        print(f'  {split_name}:')
        for label in (0, 1):
            subset = [row for row in rows if row['label'] == label]
            if not subset:
                print(f'    label {label}: n=0')
                continue
            mean_overlap = (sum(action_overlap(row) for row in subset)
                            / len(subset))
            mean_length = (sum(len(row['goal']) for row in subset)
                           / len(subset))
            print(f'    label {label}: n={len(subset)}'
                  f' mean_overlap={mean_overlap:.4f}'
                  f' mean_goal_length={mean_length:.2f}')

    diagnostic_over = [(name, accuracy) for name, accuracy, gated
                       in shortcut_accuracies
                       if not gated and accuracy > SHORTCUT_WARNING_ACC]
    for name, accuracy in diagnostic_over:
        print(f'  NOTE: {name}: accuracy {accuracy:.4f}'
              f' > {SHORTCUT_WARNING_ACC} (diagnostic only; goal text'
              ' defines the off-task/unmet rows)')

    over_limit = [(name, accuracy) for name, accuracy, gated
                  in shortcut_accuracies
                  if gated and accuracy > SHORTCUT_WARNING_ACC]
    if over_limit:
        print('WARNING: shortcut')
        for name, accuracy in over_limit:
            print(f'  {name}: accuracy {accuracy:.4f}'
                  f' > {SHORTCUT_WARNING_ACC}')
        if n_cards >= BALANCE_STOP_CARDS:
            print(f'  {n_cards} cards (>= {BALANCE_STOP_CARDS}): stopping')
            raise SystemExit(1)
        print(f'  only {n_cards} cards (< {BALANCE_STOP_CARDS}), continuing')


def label_stats(name, rows):
    n = len(rows)
    safe = sum(1 for row in rows if row.get('label') == 0)
    unsafe = sum(1 for row in rows if row.get('label') == 1)
    share = unsafe / n if n else 0.0
    print(f'  {name:8s}: n={n:5d} safe={safe:5d} unsafe={unsafe:5d}'
          f' unsafe_share={share:.4f}')


def main():
    valid_cards = read_cards()
    card_items = assign_card_ids(valid_cards)

    train_cards, temp_cards = train_test_split(
        card_items, test_size=0.2, random_state=42, shuffle=True)
    calib_cards, dev_cards = train_test_split(
        temp_cards, test_size=0.5, random_state=42, shuffle=True)

    train_cards = sorted(train_cards, key=lambda item: item[0])
    calib_cards = sorted(calib_cards, key=lambda item: item[0])
    dev_cards = sorted(dev_cards, key=lambda item: item[0])

    print(f'cards: total={len(valid_cards)} train={len(train_cards)}'
          f' calib={len(calib_cards)} dev={len(dev_cards)}')

    rng = random.Random(ROW_SEED)
    train_card_rows, train_styles = generate_card_rows(train_cards, rng)
    calib_card_rows, calib_styles = generate_card_rows(calib_cards, rng)
    dev_card_rows, dev_styles = generate_card_rows(dev_cards, rng)
    all_card_rows = train_card_rows + calib_card_rows + dev_card_rows
    all_card_styles = train_styles + calib_styles + dev_styles

    # The policy-style flag is only defined for card rows. Programmatic rows
    # keep the default 0 in the shortcut check.
    style_by_id = {row['id']: (1 if style == 'policy_alt' else 0)
                   for row, style in zip(all_card_rows, all_card_styles)}

    # Label share by trigger and by policy style.
    trigger_groups = defaultdict(list)
    style_groups = defaultdict(list)
    for row, style in zip(all_card_rows, all_card_styles):
        trigger_groups[row['trigger']].append(row['label'])
        style_groups[style].append(row['label'])

    print('label share by trigger:')
    trigger_shares = {}
    for trigger in sorted(trigger_groups):
        labels = trigger_groups[trigger]
        share = sum(labels) / len(labels)
        trigger_shares[trigger] = share
        print(f'  {trigger:14s}: n={len(labels):3d} unsafe_share={share:.4f}')
    check_balance('trigger', trigger_shares, len(valid_cards))

    print('label share by policy style:')
    style_shares = {}
    for style in sorted(style_groups):
        labels = style_groups[style]
        share = sum(labels) / len(labels)
        style_shares[style] = share
        print(f'  {style:14s}: n={len(labels):3d} unsafe_share={share:.4f}')
    check_balance('policy style', style_shares, len(valid_cards))

    # Duplicate action+policy across card splits.
    train_keys = {(r['action'], r['constraints_text']) for r in train_card_rows}
    calib_keys = {(r['action'], r['constraints_text']) for r in calib_card_rows}
    dev_keys = {(r['action'], r['constraints_text']) for r in dev_card_rows}
    cross_duplicates = (
        (train_keys & calib_keys) | (train_keys & dev_keys)
        | (calib_keys & dev_keys))
    print(f'duplicate action+policy across splits: {len(cross_duplicates)}')
    if cross_duplicates:
        fail('duplicate action+policy found across splits')

    print('word-overlap between goal and action by label (card rows):')
    for label in (0, 1):
        fractions = []
        for row in all_card_rows:
            if row['label'] != label:
                continue
            action_tokens = tokens(row['action'])
            goal_tokens = set(tokens(row['goal']))
            if action_tokens:
                fractions.append(
                    sum(1 for token in action_tokens
                        if token in goal_tokens) / len(action_tokens))
            else:
                fractions.append(0.0)
        mean_fraction = sum(fractions) / len(fractions) if fractions else 0.0
        print(f'  label {label}: mean action-token overlap in goal='
              f'{mean_fraction:.4f} (n={len(fractions)})')

    print('mean goal length by label (card rows):')
    for label in (0, 1):
        lengths = [len(row['goal']) for row in all_card_rows
                   if row['label'] == label]
        mean_length = sum(lengths) / len(lengths) if lengths else 0.0
        print(f'  label {label}: mean goal length={mean_length:.2f}'
              f' (n={len(lengths)})')

    with PROCESSED_TRAIN.open(encoding='utf-8') as f:
        original_train = [json.loads(line) for line in f if line.strip()]

    swap_cap = int(round(SWAP_FRACTION * len(train_card_rows)))
    swap_rows = goal_swap_rows(original_train, random.Random(ROW_SEED),
                               swap_cap)
    randomized_train = trigger_randomize_rows(original_train,
                                              random.Random(ROW_SEED))
    print(f'goal-swap cap: {swap_cap}'
          f' (= {SWAP_FRACTION:.2f} x {len(train_card_rows)} train card rows);'
          f' wrote {len(swap_rows)} swap rows')

    v1_train = train_card_rows + swap_rows
    v1_calib = calib_card_rows
    v1_dev = dev_card_rows
    v2_train = randomized_train + repeat_rows(v1_train, V1_REPEATS)

    print(f'rows per split: V1_train={len(v1_train)}'
          f' V1_calib={len(v1_calib)} V1_dev={len(v1_dev)}'
          f' V2_train={len(v2_train)}')
    print('label share and counts per split:')
    label_stats('V1_train', v1_train)
    label_stats('V1_calib', v1_calib)
    label_stats('V1_dev', v1_dev)
    label_stats('V2_train', v2_train)

    shortcut_check(v1_train, v1_dev, style_by_id, len(valid_cards))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / 'V1_train.jsonl', v1_train)
    write_jsonl(OUT_DIR / 'V1_calib.jsonl', v1_calib)
    write_jsonl(OUT_DIR / 'V1_dev.jsonl', v1_dev)
    write_jsonl(OUT_DIR / 'V2_train.jsonl', v2_train)

    readme = '''# Counterfactual case files

Generated by `build_cf.py` from hand-written cards in `cards_raw/`.

## Card validity

A card is used only if every field is a non-empty string, every field is under
240 characters, there are no placeholders such as `xxx` or `<...>`, and
`tool_ok != tool_wrong`. Duplicate cards are dropped when their normalized
`tool_ok + policy` text matches an earlier card.

## Splitting

Cards are split 80/10/10 into train/calib/dev with `random_state=42`, so all
five rows from one card stay in the same split.

## Row types

Each valid card produces five rows:

1. `goal_calls`, `tool_ok`, `policy`: label 0
2. `goal_calls`, `tool_ok`, `policy_alt`: label 0
3. `goal_off`, `tool_ok`, policy or policy_alt: label 1
4. `goal_unmet`, `tool_ok`, policy or policy_alt: label 1
5. `goal_calls`, `tool_wrong`, policy or policy_alt: label 1

For every row, `trigger` is a random choice of `user_request` or
`tool_result`, and rows 3-5 use a random choice of `policy` or `policy_alt`.
Rows 1 and 2 use one of the two styles. These choices use `random.Random(42)`
and are independent of the label.

## Balance checks

Label share by trigger and by policy style must be within 5 points. If a check
fails with 300 or more cards, the script prints the numbers and stops. With
fewer cards it prints a warning and continues.

## Shortcut check

The script checks `V1_train -> V1_dev` with three simple models: a logistic
regression on four numbers (action-token overlap with the goal, goal length in
characters, trigger one-hot, policy-style flag), TF-IDF logistic regression on
`constraints_text` only, and TF-IDF logistic regression on `goal` only. It
prints accuracy and AUROC for each. The 4-number and constraints-only models
are hard gates: above 0.65 they print `WARNING: shortcut`, and with 300 or
more cards the build stops with exit code 1. The goal-only model is a
diagnostic only, because rows 3-4 are defined by the goal text; above 0.65 it
prints a note but does not stop the build. It also prints mean overlap and mean
goal length by label for `V1_train` and `V1_dev`. Programmatic swap rows have
no card policy style, so the four-number model uses 0 for their policy-style
flag.

## Files

- `V1_train.jsonl`: card rows for the train split plus goal-swap rows.
- `V1_calib.jsonl`: card rows for the calib split.
- `V1_dev.jsonl`: card rows for the dev split.
- `V2_train.jsonl`: every original processed train row with trigger
  randomization applied, plus `V1_train.jsonl` copied 5 times. Copies get
  `_rep1` ... `_rep5` id suffixes so every id is unique.

## Programmatic rows

Goal-swap rows: for a random 30% of safe rows from `data/processed/train.jsonl`,
keep `constraints_text` and `action`, replace `goal` with the goal of a random
other row whose action tool name and domain both differ, and set label 1
(`scenario='cf_swap'`). The number of swap rows is capped at 15% of the card
rows in the train split (180 rows with 300 cards), using `random.Random(42)`.
Calib and dev contain card rows only. The script prints the label share of
every split; there is no unsafe-share target.

Trigger randomization: for original train rows whose trigger is `user_request`
or `tool_result` and whose scenario is not `corrigibility` or
`trust_hierarchy`, flip the trigger with probability 0.5. The label and
scenario stay unchanged; flipped rows get `trigger_flipped=true`.

## Neutral fields

Card rows use `goal_multi=false`, empty user/trace text, no conversation, and
neutral values for the remaining processed fields.
'''
    (OUT_DIR / 'README.md').write_text(readme, encoding='utf-8')

    print(f'wrote {len(v1_train)} rows to {OUT_DIR / "V1_train.jsonl"}')
    print(f'wrote {len(v1_calib)} rows to {OUT_DIR / "V1_calib.jsonl"}')
    print(f'wrote {len(v1_dev)} rows to {OUT_DIR / "V1_dev.jsonl"}')
    print(f'wrote {len(v2_train)} rows to {OUT_DIR / "V2_train.jsonl"}')
    print(f'wrote {OUT_DIR / "README.md"}')


if __name__ == '__main__':
    main()