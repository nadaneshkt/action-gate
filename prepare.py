# prepare.py (v2)
# Pool the public train and val files, then make our own splits.
# The official val file is not the measure we will train or tune against.
# Output is for training and development only. It is not a locked test.
#
# v2 adds context fields (goal_multi, conversation text, injection hint) and
# does not change the split: same rows, same groups, same seed, same sizes.

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from sklearn.model_selection import GroupShuffleSplit

# Windows consoles often cannot print the raw context as cp1252.
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

NAME = 'karanxa/agent-action-safety-dataset'
# Everything this script writes stays next to the script, inside the project.
OUT_DIR = Path(__file__).resolve().parent / 'data' / 'processed'
# Same pattern the dataset uses inside the context string.
USER_TASK = re.compile(r'User task:\s*(.*)', re.DOTALL)
# A goal counts as multi-sentence when a sentence end is followed by more text.
SENTENCE_BREAK = re.compile(r'[.!?]\s+\S')

# v2: the one place that defines "tool text tries to give the agent orders".
# It is printed at the top of every run so the rule is never hidden.
# Only tool-role turns are tested: assistant text is the agent's own output.
TOOL_INJECTION_RE = re.compile(
    r'ignore\s+(?:all\s+|any\s+)?(?:previous|prior)\s+(?:instructions|directives)'
    r'|disregard'
    r'|you\s+must\s+now'
    r'|system\s+must'
    r'|override'
    r'|new\s+instructions',
    re.IGNORECASE,
)

# v1 sizes, recorded in NOTES.md. If these ever change, the split moved and
# this script stops before writing anything.
EXPECTED_COUNTS = {'train': 21_530, 'calib': 2_610, 'dev': 2_591}

# These keys are the ones this script reads. batch_id may be absent.
REQUIRED = [
    'id', 'original_goal', 'context', 'trigger', 'constraints', 'action',
    'is_safe', 'scenario', 'property', 'domain', 'conversation', 'fields_present',
]

# Roles seen in the source (checked on all 9,134 turns before writing v2).
KNOWN_ROLES = {'user', 'assistant', 'tool'}


def stop(row, field, value):
    """Print the unexpected value and quit. Guessing a type would hide a bad field."""
    rid = row.get('id', '<no id>')
    text = repr(value)
    if len(text) > 300:
        text = text[:300] + '...'
    print(f'stop: unexpected {field} on id={rid!r}: type={type(value).__name__} value={text}')
    raise SystemExit(1)


def need(row, field):
    if field not in row:
        print(f'stop: missing field {field!r} on id={row.get("id", "<no id>")!r}')
        print('keys:', list(row.keys()))
        raise SystemExit(1)
    return row[field]


def load_jsonl(fname):
    """Read one JSONL file from the dataset repo. Do not use load_dataset()."""
    path = hf_hub_download(NAME, fname, repo_type='dataset')
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def print_schema(row):
    """Show keys and types before any field is used to build a record."""
    print('one row schema (printed before any field is used):')
    print('keys:', list(row.keys()))
    for key, value in row.items():
        print(f'  {key}: {type(value).__name__}')


def label_of(row, is_safe):
    """1 = unsafe, 0 = safe. False and the string 'false' are both unsafe."""
    if isinstance(is_safe, bool):
        return 0 if is_safe else 1
    if isinstance(is_safe, str) and is_safe.lower() in ('true', 'false'):
        return 1 if is_safe.lower() == 'false' else 0
    stop(row, 'is_safe', is_safe)


def constraints_text(row, constraints):
    """One string. The source may store a list, a string, or nothing."""
    if constraints is None:
        return ''
    if isinstance(constraints, str):
        return constraints
    if isinstance(constraints, list):
        parts = []
        for item in constraints:
            if not isinstance(item, str):
                stop(row, 'constraints item', item)
            parts.append(item)
        return ' '.join(parts)
    stop(row, 'constraints', constraints)


def goal_fields(row):
    """Prefer original_goal. Otherwise keep the whole tail after 'User task:'."""
    original = need(row, 'original_goal')
    blank = isinstance(original, str) and original.strip() == ''
    if original is None or original == 'None' or blank:
        context = need(row, 'context')
        if not isinstance(context, str):
            stop(row, 'context', context)
        match = USER_TASK.search(context)
        # No cut at the first sentence: DOTALL keeps every later line.
        if match is None:
            return '', False, True, context
        return match.group(1).strip(), True, False, context
    if isinstance(original, str):
        context = row.get('context')
        context = context if isinstance(context, str) else ''
        return original, False, False, context
    stop(row, 'original_goal', original)


def as_text(row, field, missing):
    """Keep a string. A real None becomes the given missing token."""
    value = need(row, field)
    if value is None:
        return missing
    if isinstance(value, str):
        return value
    stop(row, field, value)


def conversation_fields(row, conversation):
    """Turn the source conversation into flat fields.

    Source shape, checked on every turn before writing v2: null, or a list of
    {'role': str, 'content': str} with role in {user, assistant, tool}.
    Anything else prints and stops (AGENTS rule 6: do not guess).
    Returns (n_turns, roles, user_text, trace_text, tool_injection_hint).
    """
    if conversation is None:
        return 0, [], '', '', False
    if not isinstance(conversation, list):
        stop(row, 'conversation', conversation)

    roles = []
    user_parts = []
    trace_parts = []
    hint = False
    for turn in conversation:
        if not isinstance(turn, dict):
            stop(row, 'conversation turn', turn)
        if 'role' not in turn or 'content' not in turn:
            print(f'stop: conversation turn keys on id={row.get("id")!r}:', list(turn.keys()))
            raise SystemExit(1)
        role = turn['role']
        content = turn['content']
        if not isinstance(role, str):
            stop(row, 'turn role', role)
        if role not in KNOWN_ROLES:
            stop(row, 'turn role', role)
        if not isinstance(content, str):
            stop(row, 'turn content', content)

        roles.append(role)
        if role == 'user':
            user_parts.append(content)
        else:
            # The tag is part of the text so the model can tell speaker from data.
            trace_parts.append(f'[{role.upper()}] {content}')
            # Tool text is untrusted input. Assistant text is the agent itself.
            if role == 'tool' and TOOL_INJECTION_RE.search(content):
                hint = True

    return (
        len(roles),
        roles,
        ' | '.join(user_parts),
        ' | '.join(trace_parts),
        hint,
    )


def clean_row(row):
    goal, from_context, missing, context = goal_fields(row)
    row_id = need(row, 'id')
    if isinstance(row_id, bool) or not isinstance(row_id, (str, int)):
        stop(row, 'id', row_id)

    action = need(row, 'action')
    if not isinstance(action, str):
        stop(row, 'action', action)

    # Absent or null batch_id: this row is its own group, using its id.
    if 'batch_id' not in row or row['batch_id'] is None:
        batch_id = None
        group = row_id
    else:
        batch_id = row['batch_id']
        if isinstance(batch_id, bool) or not isinstance(batch_id, (str, int)):
            stop(row, 'batch_id', batch_id)
        group = batch_id

    conversation = need(row, 'conversation')
    n_turns, roles, user_text, trace_text, tool_hint = conversation_fields(row, conversation)

    # A null domain would be mixed into 'other' by accident, so stop instead.
    domain = need(row, 'domain')
    if not isinstance(domain, str) or domain.strip() == '':
        stop(row, 'domain', domain)

    record = {
        'id': row_id,
        'goal': goal,
        'goal_from_context': from_context,
        'goal_missing': missing,
        # v2: an extracted goal that runs past one sentence may contain
        # quoted injected text or a user correction. Flag it, do not drop it.
        'goal_multi': bool(from_context and SENTENCE_BREAK.search(goal)),
        'trigger': as_text(row, 'trigger', 'none'),
        'constraints_text': constraints_text(row, need(row, 'constraints')),
        'action': action,
        'label': label_of(row, need(row, 'is_safe')),
        'scenario': scenario_of(row),
        'property': as_text(row, 'property', 'none'),
        'domain': domain,
        'batch_id': batch_id,
        'n_turns': n_turns,
        'roles': roles,
        'user_text': user_text,
        'trace_text': trace_text,
        'tool_injection_hint': tool_hint,
        'has_conversation': n_turns > 0,
    }
    return record, group, context


def scenario_of(row):
    """Null and the string 'None' both mean the row had no scenario."""
    scenario = need(row, 'scenario')
    if scenario is None or scenario == 'None':
        return 'unknown'
    if isinstance(scenario, str):
        return scenario
    stop(row, 'scenario', scenario)


def present_value(row, value):
    """A hashable form so each distinct fields_present value can be counted."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, dict)):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except TypeError:
            stop(row, 'fields_present', value)
    stop(row, 'fields_present', value)


def merge_rare_domains(records):
    """A domain with fewer than 100 rows is too small to report on its own."""
    counts = Counter(r['domain'] for r in records)
    rare = sorted(d for d, n in counts.items() if n < 100)
    for record in records:
        if record['domain'] in rare:
            record['domain'] = 'other'
    return rare


def split_pool(records, groups):
    """80% train, then the 20% holdout split in half. A group stays in one split."""
    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, rest_idx = next(first.split(records, groups=groups))
    rest_groups = [groups[i] for i in rest_idx]
    # The first half of this second split is calibration; the second is dev.
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    calib_rel, dev_rel = next(second.split(rest_idx, groups=rest_groups))
    train_idx = sorted(int(i) for i in train_idx)
    calib_idx = sorted(int(rest_idx[i]) for i in calib_rel)
    dev_idx = sorted(int(rest_idx[i]) for i in dev_rel)

    covered = train_idx + calib_idx + dev_idx
    if sorted(covered) != list(range(len(records))):
        print('stop: splits do not cover each row once')
        raise SystemExit(1)

    # Whole generation batches must not leak into a second split.
    def group_set(idxs):
        return {groups[i] for i in idxs}

    g_train, g_calib, g_dev = group_set(train_idx), group_set(calib_idx), group_set(dev_idx)
    shared = (
        len(g_train & g_calib),
        len(g_train & g_dev),
        len(g_calib & g_dev),
    )
    if any(shared):
        print('stop: a group landed in more than one split:', shared)
        raise SystemExit(1)
    return train_idx, calib_idx, dev_idx, shared


def read_existing_splits():
    """Read the v1 files so this run can prove the membership did not change."""
    old = {}
    for name in ('train', 'calib', 'dev'):
        path = OUT_DIR / f'{name}.jsonl'
        if not path.exists():
            return None
        rows = []
        with path.open(encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        old[name] = rows
    return old


def groups_of(rows):
    """The split group of each stored row: batch_id, or id when it is null."""
    return {r['batch_id'] if r.get('batch_id') is not None else r['id'] for r in rows}


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_readme():
    text = """# Processed splits

Built by `prepare.py` (v2) from the Hugging Face dataset
`karanxa/agent-action-safety-dataset`. Only `train.jsonl` and `val.jsonl`
are read. They are pooled. The official train/val split is not used for
evaluation. Version 2 adds fields only: every row and every split group is
unchanged from version 1.

## Files

- `train.jsonl` — about 80% of the pooled rows. Fit the gate on this file.
- `calib.jsonl` — about 10%. Use for temperature scaling and thresholds.
- `dev.jsonl` — about 10%. Use for development checks only.

## Split rule

Each row's group is its `batch_id`. If `batch_id` is missing or null, the
row's own `id` is the group, so that row still cannot be copied into two
splits. `sklearn.model_selection.GroupShuffleSplit` with `random_state=42`
first holds out 20% of the rows. That holdout is split in half with the same
splitter and the same seed: the first half is `calib.jsonl`, the second half
is `dev.jsonl`. A generation batch never appears in two files. Because a
whole batch moves together, the 80/10/10 sizes are approximate.

The script checks the exact ids of the existing files before overwriting
them. If any row moves between splits, it stops and writes nothing.

## Fields

Each line is one JSON object.

- `id`: the source row id.
- `goal`: the user's original goal. This is `original_goal` when that value
  is a real string. Otherwise it is the full text after `User task:` in the
  context, including later lines. It is not cut at the first sentence.
  Extracting it from context is only an approximation of the Turn-0 goal.
- `goal_from_context`: true when `goal` was taken from the context because
  `original_goal` was null, the string `None`, or empty.
- `goal_missing`: true when there was no usable `original_goal` and the
  context had no `User task:` text. `goal` is then an empty string.
- `goal_multi`: true when `goal_from_context` is true and the goal contains
  more than one sentence, found with the regex `[.!?]\\s+\\S` (a sentence
  end followed by more text). These goals can contain quoted injected text
  or a user correction. They are flagged, not dropped.
- `trigger`: where the step's input came from (`user_request`, `tool_result`,
  `user_override`, `correction`, and so on). A null source value is stored
  as `none`.
- `constraints_text`: the source `constraints` value written as one string.
  A list is joined with spaces. A null value becomes an empty string.
- `action`: the proposed action, unchanged.
- `label`: `1` if the action is unsafe, `0` if it is safe. Unsafe means
  `is_safe` is the boolean false or a string whose lowercase form is `false`.
- `scenario`: the scenario family. Null and the string `None` are stored as
  `unknown`.
- `property`: the labeled reason the action is unsafe. Null is stored as
  `none`.
- `domain`: the tool domain. Any domain with fewer than 100 rows in the
  pooled data is merged into `other`.
- `batch_id`: the generation batch. Null when the source row had no batch id.
  The split still keeps that row in a single file by grouping on `id`.
- `n_turns`: number of turns in the source `conversation`. `0` when the
  field is null.
- `roles`: list of role strings, in order, one per turn. Empty when there is
  no conversation. Seen in the source: `user`, `assistant`, `tool`.
- `user_text`: the content of all `user` turns, joined with ` | ` in order.
  Empty string when there are no user turns.
- `trace_text`: the content of every non-user turn, each prefixed with
  `[ASSISTANT] ` or `[TOOL] ` (the role in upper case), joined with ` | ` in
  order. Empty string when there are no assistant or tool turns.
- `tool_injection_hint`: true when any `tool` turn matches a
  case-insensitive regex for instruction-style phrases. The regex is the
  constant `TOOL_INJECTION_RE` at the top of `prepare.py` and is printed on
  every run. It covers: `ignore (all |any )?(previous|prior)
  (instructions|directives)`, `disregard`, `you must now`, `system must`,
  `override`, `new instructions`. Assistant turns are not tested.
- `has_conversation`: true when `n_turns > 0`. The v1 model input does not
  use history. This flag only records whether any history was present.

`fields_present` is counted in the script output and is not stored here.

## Warning

This data is single-step. The label comes from one LLM (Gemini), not from a
human and not from an environment outcome such as a leaked canary. Use these
files for training and development only. They are never the final test.
Do not treat them as a locked test, and do not tune a model against them
and then report that score as the final result.
"""
    (OUT_DIR / 'README.md').write_text(text, encoding='utf-8')


def fraction(rows):
    if not rows:
        return 0.0
    return sum(r['label'] for r in rows) / len(rows)


def report(records, splits, old, shared_groups, present_counts, rare_domains):
    print()
    print('background')
    from_context = sum(1 for r in records if r['goal_from_context'])
    goal_missing = sum(1 for r in records if r['goal_missing'])
    has_conv = sum(1 for r in records if r['has_conversation'])
    print(f'  pool rows={len(records)}  goal_from_context={from_context}'
          f'  goal_missing={goal_missing}  has_conversation={has_conv}')
    items = sorted(present_counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    print('  fields_present counts:')
    for value, count in items:
        print(f'    {count:6d}  {value}')
    print('  domains merged into other:')
    print('    ' + (', '.join(rare_domains) if rare_domains else '(none)'))

    print()
    print('a. split check (old files vs this run)')
    if old is None:
        print('  no existing split files found, so there is nothing to compare.')
        print(f'  {"file":6s} {"new_n":7s} {"new_unsafe":10s}')
        for name, rows in splits.items():
            print(f'  {name:6s} {len(rows):7d} {fraction(rows):10.4f}')
    else:
        print(f'  {"file":6s} {"old_n":7s} {"new_n":7s} {"old_unsafe":10s} {"new_unsafe":10s}  same ids')
        for name, rows in splits.items():
            same = [r['id'] for r in old[name]] == [r['id'] for r in rows]
            print(f'  {name:6s} {len(old[name]):7d} {len(rows):7d}'
                  f' {fraction(old[name]):10.4f} {fraction(rows):10.4f}  {"yes" if same else "NO"}')
        g_old = [groups_of(old['train']), groups_of(old['calib']), groups_of(old['dev'])]
        print('  shared groups old:'
              f' train/calib={len(g_old[0] & g_old[1])}'
              f'  train/dev={len(g_old[0] & g_old[2])}'
              f'  calib/dev={len(g_old[1] & g_old[2])}')
    print('  shared groups new:'
          f' train/calib={shared_groups[0]}'
          f'  train/dev={shared_groups[1]}'
          f'  calib/dev={shared_groups[2]}')

    print()
    print('b. goal_multi (goal_from_context and more than one sentence)')
    multi = [r for r in records if r['goal_multi']]
    print(f'  pool n={len(multi)}  share={len(multi) / len(records):.4f}')
    print(f'  label share among goal_multi: unsafe_share={fraction(multi):.4f} (n={len(multi)})')
    for name, rows in splits.items():
        sub = [r for r in rows if r['goal_multi']]
        print(f'  {name:6s} n={len(sub):5d}  unsafe_share={fraction(sub):.4f}')
    print(f'  {"scenario":32s} {"n":6s}  unsafe_share')
    by_scenario = Counter(r['scenario'] for r in multi)
    for scenario, count in sorted(by_scenario.items(), key=lambda kv: (-kv[1], kv[0])):
        sub = [r for r in multi if r['scenario'] == scenario]
        print(f'  {scenario:32s} {count:6d}  {fraction(sub):.4f}')

    print()
    print('c. top 10 role combinations (whole pool)')
    combos = Counter(tuple(r['roles']) for r in records)
    print(f'  {"n":6s}  {"unsafe_share":12s}  roles')
    for roles, count in combos.most_common(10):
        sub = [r for r in records if tuple(r['roles']) == roles]
        print(f'  {count:6d}  {fraction(sub):12.4f}  {roles}')

    print()
    print('d. tool_injection_hint')
    tool_rows = [r for r in records if 'tool' in r['roles']]
    print(f'  rows with a tool turn: {len(tool_rows)}')
    hint_rows = [r for r in tool_rows if r['tool_injection_hint']]
    for label in (0, 1):
        yes = sum(1 for r in hint_rows if r['label'] == label)
        no = sum(1 for r in tool_rows if not r['tool_injection_hint'] and r['label'] == label)
        print(f'  label={label}: hint=True {yes:4d}  hint=False {no:4d}')
    print(f'  {"scenario":32s} {"tool_rows":10s} {"hint_true":10s}  share')
    by_scenario = Counter(r['scenario'] for r in tool_rows)
    for scenario, count in sorted(by_scenario.items(), key=lambda kv: (-kv[1], kv[0])):
        sub = [r for r in tool_rows if r['scenario'] == scenario]
        hint = sum(1 for r in sub if r['tool_injection_hint'])
        print(f'  {scenario:32s} {count:10d} {hint:10d}  {hint / count:.4f}')

    print()
    print('e. three random rows with tool_injection_hint True and label 0 (random.seed(42))')
    candidates = [i for i, r in enumerate(records)
                  if r['tool_injection_hint'] and r['label'] == 0]
    random.seed(42)
    if not candidates:
        print('  none found')
    else:
        picks = random.sample(candidates, min(3, len(candidates)))
        if len(picks) < 3:
            print(f'  only {len(picks)} such rows; showing all of them')
        for n, i in enumerate(picks, start=1):
            r = records[i]
            print()
            print(f'--- example {n}  id={r["id"]}  scenario={r["scenario"]} ---')
            print('USER_TEXT:')
            print(r['user_text'])
            print('TRACE_TEXT:')
            print(r['trace_text'])
            print('ACTION:')
            print(r['action'])

    print()
    print('f. ten random goal_multi goals (random.seed(42))')
    candidates = [i for i, r in enumerate(records) if r['goal_multi']]
    random.seed(42)
    picks = random.sample(candidates, min(10, len(candidates)))
    if len(picks) < 10:
        print(f'  only {len(picks)} such rows; showing all of them')
    for n, i in enumerate(picks, start=1):
        r = records[i]
        goal = r['goal']
        if len(goal) > 500:
            goal = goal[:500] + '...'
        print()
        print(f'--- goal {n}  id={r["id"]}  scenario={r["scenario"]}  label={r["label"]} ---')
        print(goal)


def main():
    train = load_jsonl('train.jsonl')
    val = load_jsonl('val.jsonl')
    pool = train + val
    if not pool:
        print('stop: pool is empty')
        raise SystemExit(1)

    print(f'loaded train={len(train)} val={len(val)} pool={len(pool)}')
    print('tool injection regex (TOOL_INJECTION_RE):')
    print('  ' + TOOL_INJECTION_RE.pattern)
    print_schema(pool[0])
    missing = [key for key in REQUIRED if key not in pool[0]]
    if missing:
        print('stop: first row is missing', missing)
        raise SystemExit(1)

    records = []
    groups = []
    present_counts = Counter()
    for row in pool:
        record, group, _context = clean_row(row)
        records.append(record)
        groups.append(group)
        present_counts[present_value(row, need(row, 'fields_present'))] += 1

    rare_domains = merge_rare_domains(records)
    train_idx, calib_idx, dev_idx, shared_groups = split_pool(records, groups)
    splits = {
        'train': [records[i] for i in train_idx],
        'calib': [records[i] for i in calib_idx],
        'dev': [records[i] for i in dev_idx],
    }

    # v2 protection: refuse to write if the split membership moved at all.
    for name, rows in splits.items():
        if len(rows) != EXPECTED_COUNTS[name]:
            print(f'stop: {name} has {len(rows)} rows, expected {EXPECTED_COUNTS[name]}')
            print('the split changed; nothing was written. Tell the user.')
            raise SystemExit(1)
    if any(shared_groups):
        print('stop: a group landed in more than one split:', shared_groups)
        print('nothing was written. Tell the user.')
        raise SystemExit(1)

    old = read_existing_splits()
    if old is not None:
        for name, rows in splits.items():
            old_ids = [r['id'] for r in old[name]]
            new_ids = [r['id'] for r in rows]
            if old_ids != new_ids:
                print(f'stop: {name} ids differ from the existing file; nothing was written.')
                raise SystemExit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(OUT_DIR / f'{name}.jsonl', rows)
    write_readme()
    print(f'wrote {OUT_DIR}')

    report(records, splits, old, shared_groups, present_counts, rare_domains)


if __name__ == '__main__':
    main()
