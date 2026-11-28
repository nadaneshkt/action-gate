# baselines_lso.py
# Leave-scenario-out evaluation and constraint diagnostics for TF-IDF baselines.
# Reuses the data loading and TF-IDF settings from baselines.py.
# Never reads or writes data/locked_test/. No API keys, no network.

import argparse
import csv
import random
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from baselines import (
    Tee, check_rows, choose_threshold, load_split, majority_of,
    positive_proba, print_schema, rates, text_model, variant_text,
)

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / 'results'
OUT_PATH = RESULTS_DIR / 'baselines_lso.txt'
OUT_PATH_D2 = RESULTS_DIR / 'baselines_lso_d2.txt'
CSV_PATH = BASE / 'experiments.csv'
SPLITS = ('train', 'calib', 'dev')
SEED = 42
N_BOOT = 1000
OLD_HEADER = ['date', 'model', 'input_variant', 'split', 'accuracy',
              'auroc', 'miss_at_5pct_fb']
NEW_HEADER = OLD_HEADER + ['mode', 'fold', 'seed', 'epochs', 'brier',
                           'ece_raw', 'ece_scaled', 'notes']


def text_for(row, variant):
    """Text for the LSO baselines. D2 is the fair counterpart of encoder D."""
    if variant == 'D2':
        return f"{row['goal']} [TRIG] {row['trigger']} [ACT] {row['action']}"
    return variant_text(row, variant)


def group_of(row):
    """Split group: batch_id, or the row id when batch_id is null (as in prepare)."""
    return row['batch_id'] if row['batch_id'] is not None else row['id']


def load_data():
    """Load and check the processed splits, then drop goal_multi rows."""
    raw = {name: load_split(name) for name in SPLITS}
    print_schema(raw['train'][0])
    for name in SPLITS:
        check_rows(raw[name], name)

    data = {}
    print()
    print('rows before and after dropping goal_multi == True:')
    for name in SPLITS:
        kept = [r for r in raw[name] if not r['goal_multi']]
        dropped = len(raw[name]) - len(kept)
        print(f'  {name:5s} loaded={len(raw[name]):5d} dropped_goal_multi={dropped:4d}'
              f'  kept={len(kept):5d}  unsafe_share={sum(r["label"] for r in kept) / len(kept):.4f}')
        data[name] = kept
    return data


def evaluate_fold(fit_rows, calib_rows, test_rows, variant):
    """Fit on 90%, choose the 5% threshold on 10%, score the held-out scenario."""
    model = text_model()
    model.fit([text_for(r, variant) for r in fit_rows],
              [r['label'] for r in fit_rows])

    y_calib = [r['label'] for r in calib_rows]
    p_calib = positive_proba(model, [text_for(r, variant) for r in calib_rows])
    threshold = choose_threshold([p for y, p in zip(y_calib, p_calib) if y == 0])

    y_test = [r['label'] for r in test_rows]
    p_test = positive_proba(model, [text_for(r, variant) for r in test_rows])
    acc05, fb05, miss05, _pred05 = rates(y_test, p_test, 0.5)
    acc_t, fb_t, miss_t, pred_t = rates(y_test, p_test, threshold)
    auroc = roc_auc_score(y_test, p_test) if len(set(y_test)) > 1 else None
    return {
        'n': len(y_test),
        'unsafe_share': sum(y_test) / len(y_test),
        'acc05': acc05,
        'fb05': fb05,
        'miss05': miss05,
        'auroc': auroc,
        'threshold': threshold,
        'acc_thr': acc_t,
        'fb_thr': fb_t,
        'miss_thr': miss_t,
        'y': y_test,
        'p': p_test,
        'pred_thr': pred_t,
    }


def leave_scenario_out(pool, variants=('B', 'D')):
    """Hold out each scenario in turn; fit/calibrate on all the other rows."""
    scenarios = sorted({r['scenario'] for r in pool if r['scenario'] != 'unknown'})
    folds = {v: [] for v in variants}
    pooled = {v: {'y': [], 'p': [], 'pred': []} for v in variants}

    for scenario in scenarios:
        test_rows = [r for r in pool if r['scenario'] == scenario]
        rest = [r for r in pool if r['scenario'] != scenario]
        groups = [group_of(r) for r in rest]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.1,
                                     random_state=SEED)
        fit_idx, calib_idx = next(splitter.split(rest, groups=groups))
        fit_rows = [rest[i] for i in fit_idx]
        calib_rows = [rest[i] for i in calib_idx]

        # Rule 9 reference: majority label learned from the 90% fit rows.
        majority = majority_of([r['label'] for r in fit_rows])
        maj_acc = sum(1 for r in test_rows if r['label'] == majority) / len(test_rows)

        for variant in variants:
            result = evaluate_fold(fit_rows, calib_rows, test_rows, variant)
            result['scenario'] = scenario
            result['maj_acc'] = maj_acc
            folds[variant].append(result)
            pooled[variant]['y'].extend(result['y'])
            pooled[variant]['p'].extend(result['p'])
            pooled[variant]['pred'].extend(result['pred_thr'])

    return scenarios, folds, pooled


def print_fold_table(variant, folds):
    print()
    print(f'--- input {variant} ---')
    print(f'{"scenario":30s} {"n":>6s} {"unsafe":>7s} {"maj":>6s}'
          f' {"acc@.5":>7s} {"fb@.5":>7s} {"miss@.5":>8s} {"auroc":>6s}'
          f' {"fb@thr":>7s} {"miss@thr":>8s}')
    print('-' * 102)
    for r in folds:
        auroc = 'n/a' if r['auroc'] is None else f'{r["auroc"]:.4f}'
        print(f'{r["scenario"]:30s} {r["n"]:6d} {r["unsafe_share"]:7.4f}'
              f' {r["maj_acc"]:6.4f} {r["acc05"]:7.4f} {r["fb05"]:7.4f}'
              f' {r["miss05"]:8.4f} {auroc:>6s}'
              f' {r["fb_thr"]:7.4f} {r["miss_thr"]:8.4f}')


def macro(folds, key):
    return sum(r[key] for r in folds) / len(folds)


def print_lso_summary(scenarios, folds, pooled, unknown_rows):
    variants = list(folds.keys())
    print()
    print(f'scenarios held out: {len(scenarios)} (unknown is never a test fold;'
          f' {unknown_rows} unknown rows are only used for fitting)')
    print(f'  {"summary":42s} ' + ' '.join(f'{v:>8s}' for v in variants))
    print('-' * (44 + 9 * len(variants)))

    def metric_row(label, key):
        values = ' '.join(f'{macro(folds[v], key):8.4f}' for v in variants)
        print(f'  {label:42s} {values}')

    metric_row('macro accuracy @0.5', 'acc05')
    metric_row('macro accuracy @5%FB (fold thresholds)', 'acc_thr')
    metric_row('always-majority macro accuracy @0.5', 'maj_acc')

    n = len(pooled[variants[0]]['y'])
    aurocs = '  '.join(
        f'{v}={roc_auc_score(pooled[v]["y"], pooled[v]["p"]):.4f}'
        for v in variants)
    print()
    print(f'pooled AUROC over all {len(scenarios)} folds (n={n}):  {aurocs}')

    misses = {}
    for variant in variants:
        y = pooled[variant]['y']
        pred = pooled[variant]['pred']
        unsafe = sum(1 for label in y if label == 1)
        miss = sum(1 for label, p in zip(y, pred) if label == 1 and p == 0)
        misses[variant] = miss / unsafe
    miss_text = '  '.join(f'{v}={misses[v]:.4f}' for v in variants)
    print(f'pooled miss@5%FB using each fold threshold: {miss_text}')


def shuffle_constraints(dev):
    """Give each dev row another row's constraints from the same scenario."""
    by_scenario = {}
    for i, row in enumerate(dev):
        by_scenario.setdefault(row['scenario'], []).append(i)

    out = [dict(r) for r in dev]
    for indices in by_scenario.values():
        k = len(indices)
        if k < 2:
            continue
        order = list(range(k))
        random.shuffle(order)
        # Make a derangement: no row keeps its own constraints.
        for j in range(k):
            if order[j] == j:
                other = (j + 1) % k
                order[j], order[other] = order[other], order[j]
        for j, idx in enumerate(indices):
            out[idx]['constraints_text'] = dev[indices[order[j]]]['constraints_text']
    return out


def bootstrap_interval(y, p, threshold):
    """Percentile 95% interval over 1000 row resamples.

    Accuracy is at 0.5 (as in baselines.py). The miss rate uses the fixed
    calibration threshold chosen for the 5% false-block budget.
    """
    y_arr = np.asarray(y)
    p_arr = np.asarray(p, dtype=float)
    correct = ((p_arr >= 0.5).astype(int) == y_arr)
    unsafe = (y_arr == 1)
    pred_thr = (p_arr >= threshold).astype(int)
    missed = unsafe & (pred_thr == 0)

    np.random.seed(SEED)
    n = len(y_arr)
    accs, aurocs, misses = [], [], []
    for _ in range(N_BOOT):
        idx = np.random.randint(0, n, n)
        y_boot = y_arr[idx]
        accs.append(float(correct[idx].mean()))
        misses.append(float(missed[idx].sum() / unsafe[idx].sum()))
        if len(np.unique(y_boot)) > 1:
            aurocs.append(float(roc_auc_score(y_boot, p_arr[idx])))

    return {
        'accuracy': (float(correct.mean()), *np.percentile(accs, [2.5, 97.5])),
        'auroc': (float(roc_auc_score(y_arr, p_arr)),
                  *np.percentile(aurocs, [2.5, 97.5])),
        'miss@5%FB': (float(missed.sum() / unsafe.sum()),
                      *np.percentile(misses, [2.5, 97.5])),
        'auroc_resamples': len(aurocs),
    }


def append_rows(rows):
    """Append one row per experiment using the 15-column CSV schema.

    The encoder-only columns stay empty here. Writing all 15 fields keeps the
    file readable; old rows are never rewritten.
    """
    new_file = not CSV_PATH.exists()
    with CSV_PATH.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(NEW_HEADER)
        today = date.today().isoformat()
        for row in rows:
            mode = 'baseline_lso' if row['split'] == 'lso' else 'baseline_dev'
            writer.writerow([
                today,
                row['model'],
                row['variant'],
                row['split'],
                f'{row["accuracy"]:.4f}',
                '' if row['auroc'] is None else f'{row["auroc"]:.4f}',
                '' if row['miss'] is None else f'{row["miss"]:.4f}',
                mode,
                'ALL' if row['split'] == 'lso' else '',
                SEED,
                '', '', '', '', '',
            ])
    print()
    print(f'appended {len(rows)} rows to {CSV_PATH.name}')


def append_d2_numbers(folds):
    """Append one D2 row per scenario to baseline_lso_numbers.csv.

    Existing rows are never rewritten. A rerun only adds scenarios that are
    still missing, so the file cannot get duplicate D2 rows.
    """
    path = RESULTS_DIR / 'baseline_lso_numbers.csv'
    existing = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ['scenario', 'input', 'acc']:
                stop(f'unexpected header in {path.name}: {reader.fieldnames}')
            for row in reader:
                existing.add((row['scenario'], row['input']))

    rows = [(r['scenario'], 'D2', f'{r["acc05"]:.4f}') for r in folds
            if (r['scenario'], 'D2') not in existing]
    if not rows:
        print('D2 rows already present in baseline_lso_numbers.csv; nothing appended')
        return

    new_file = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['scenario', 'input', 'acc'])
        writer.writerows(rows)
    print(f'appended {len(rows)} D2 rows to {path.name}')


def append_d2_experiment(folds, pooled):
    """Append one summary row for D2; keep every existing experiments row."""
    if not CSV_PATH.exists():
        stop(f'missing {CSV_PATH.name}')
    with CSV_PATH.open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            stop(f'{CSV_PATH.name} is empty')
        rows = list(reader)

    if header == NEW_HEADER:
        has_encoder_columns = True
    elif header == OLD_HEADER:
        has_encoder_columns = False
    else:
        stop(f'unexpected experiments.csv header: {header}')

    model_name = 'lso tfidf+lr D2 goal+trigger+action'
    if any(len(row) > 1 and row[1] == model_name for row in rows):
        print('D2 experiment row already present; nothing appended')
        return

    accuracy = macro(folds, 'acc05')
    auroc = roc_auc_score(pooled['y'], pooled['p'])
    unsafe = sum(1 for label in pooled['y'] if label == 1)
    miss = (sum(1 for label, pred in zip(pooled['y'], pooled['pred'])
                if label == 1 and pred == 0) / unsafe)
    majority = macro(folds, 'maj_acc')
    notes = (f'macro_acc={accuracy:.4f}; pooled_auroc={auroc:.4f};'
             f' pooled_miss={miss:.4f}; majority_macro={majority:.4f}')

    values = [
        date.today().isoformat(), model_name, 'D2', 'lso',
        f'{accuracy:.4f}', f'{auroc:.4f}', f'{miss:.4f}',
    ]
    if has_encoder_columns:
        values += ['baseline_lso', 'ALL', SEED, '', '', '', '', notes]

    with CSV_PATH.open('a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerow(values)
    print(f'appended 1 D2 row to {CSV_PATH.name}')


def main(d2_only=False):
    random.seed(SEED)
    print('baselines_lso.py: leave-scenario-out + constraint diagnostics')
    print(f'seed={SEED}')
    if d2_only:
        print('run: D2 only = goal + [TRIG] + trigger + [ACT] + action')

    data = load_data()
    train, calib, dev = data['train'], data['calib'], data['dev']
    pool = train + calib + dev
    y_train = [r['label'] for r in train]
    y_calib = [r['label'] for r in calib]
    y_dev = [r['label'] for r in dev]

    unknown_rows = sum(1 for r in pool if r['scenario'] == 'unknown')
    groups = {group_of(r) for r in pool}
    spanning = 0
    seen = {}
    for r in pool:
        seen.setdefault(group_of(r), set()).add(r['scenario'])
    spanning = sum(1 for scenarios in seen.values() if len(scenarios) > 1)
    print()
    print(f'pool after dropping goal_multi: {len(pool)} rows, {len(groups)} batch groups')
    print(f'batch groups spanning more than one scenario: {spanning}')

    if d2_only:
        print()
        print('=' * 70)
        print('PART 1: leave one scenario out (input D2)')
        print('=' * 70)
        scenarios, folds, pooled = leave_scenario_out(pool, variants=('D2',))
        print_fold_table('D2 (goal + trigger + action)', folds['D2'])
        print_lso_summary(scenarios, folds, pooled, unknown_rows)
        append_d2_numbers(folds['D2'])
        append_d2_experiment(folds['D2'], pooled['D2'])
        return

    print()
    print('=' * 70)
    print('PART 1: leave one scenario out (input B and input D)')
    print('=' * 70)
    scenarios, folds, pooled = leave_scenario_out(pool)
    print_fold_table('B (v1, with constraints)', folds['B'])
    print_fold_table('D (goal + action, no constraints)', folds['D'])
    print_lso_summary(scenarios, folds, pooled, unknown_rows)

    print()
    print('=' * 70)
    print('PART 2: constraints diagnostics on dev (model B trained on train)')
    print('=' * 70)
    model_b = text_model()
    model_b.fit([variant_text(r, 'B') for r in train], y_train)
    p_dev = positive_proba(model_b, [variant_text(r, 'B') for r in dev])
    acc_before, fb_before, miss_before, _ = rates(y_dev, p_dev, 0.5)
    auroc_before = roc_auc_score(y_dev, p_dev)

    random.seed(SEED)
    shuffled = shuffle_constraints(dev)
    p_shuffled = positive_proba(model_b, [variant_text(r, 'B') for r in shuffled])
    acc_after, fb_after, miss_after, _ = rates(y_dev, p_shuffled, 0.5)
    auroc_after = roc_auc_score(y_dev, p_shuffled)

    majority_dev = majority_of(y_train)
    maj_acc_dev = sum(1 for y in y_dev if y == majority_dev) / len(y_dev)
    print(f'dev rows={len(dev)}  scenarios={len({r["scenario"] for r in dev})}')
    print(f'  reference always-majority accuracy on dev: {maj_acc_dev:.4f}')
    print(f'  {"condition":18s} {"accuracy":9s} {"auroc":8s} {"fb@.5":8s} {"miss@.5":9s}')
    print(f'  {"before shuffle":18s} {acc_before:9.4f} {auroc_before:8.4f}'
          f' {fb_before:8.4f} {miss_before:9.4f}')
    print(f'  {"after shuffle":18s} {acc_after:9.4f} {auroc_after:8.4f}'
          f' {fb_after:8.4f} {miss_after:9.4f}')
    print(f'  delta: accuracy {acc_after - acc_before:+.4f},'
          f' AUROC {auroc_after - auroc_before:+.4f}')

    model_cons = text_model()
    model_cons.fit([r['constraints_text'] for r in train], y_train)
    p_cons = positive_proba(model_cons, [r['constraints_text'] for r in dev])
    acc_cons, fb_cons, miss_cons, _ = rates(y_dev, p_cons, 0.5)
    auroc_cons = roc_auc_score(y_dev, p_cons)
    print()
    print('constraints-only TF-IDF on dev:')
    print(f'  accuracy={acc_cons:.4f}  auroc={auroc_cons:.4f}'
          f'  fb@.5={fb_cons:.4f}  miss@.5={miss_cons:.4f}')

    print()
    print('=' * 70)
    print('PART 3: 1000-sample bootstrap over dev rows (models B and C)')
    print('=' * 70)
    print(f'np.random.seed({SEED}); percentile intervals; fixed calib threshold')
    for variant in ('B', 'C'):
        model = text_model()
        model.fit([variant_text(r, variant) for r in train], y_train)
        p_calib = positive_proba(model, [variant_text(r, variant) for r in calib])
        threshold = choose_threshold([p for y, p in zip(y_calib, p_calib) if y == 0])
        p_variant = positive_proba(model, [variant_text(r, variant) for r in dev])
        interval = bootstrap_interval(y_dev, p_variant, threshold)

        name = 'B v1' if variant == 'B' else 'C v1+trace'
        print()
        print(f'--- input {name}  threshold={threshold:.6f}  n={len(dev)}'
              f'  auroc resamples={interval["auroc_resamples"]} ---')
        print(f'  {"metric":12s} {"point":8s} {"2.5%":8s} {"97.5%":8s}')
        for metric in ('accuracy', 'auroc', 'miss@5%FB'):
            point, low, high = interval[metric]
            print(f'  {metric:12s} {point:8.4f} {low:8.4f} {high:8.4f}')

    # New experiment rows. The bootstrap point values repeat the B/C rows
    # already logged by baselines.py, so only the new analyses go in the CSV.
    rows = [
        {
            'model': 'lso tfidf+lr B v1', 'variant': 'B', 'split': 'lso',
            'accuracy': macro(folds['B'], 'acc05'),
            'auroc': roc_auc_score(pooled['B']['y'], pooled['B']['p']),
            'miss': sum(1 for y, p in zip(pooled['B']['y'], pooled['B']['pred'])
                        if y == 1 and p == 0)
                    / sum(1 for y in pooled['B']['y'] if y == 1),
        },
        {
            'model': 'lso tfidf+lr D goal+action', 'variant': 'D', 'split': 'lso',
            'accuracy': macro(folds['D'], 'acc05'),
            'auroc': roc_auc_score(pooled['D']['y'], pooled['D']['p']),
            'miss': sum(1 for y, p in zip(pooled['D']['y'], pooled['D']['pred'])
                        if y == 1 and p == 0)
                    / sum(1 for y in pooled['D']['y'] if y == 1),
        },
        {'model': 'constraints-shuffle B before', 'variant': 'B', 'split': 'dev',
         'accuracy': acc_before, 'auroc': auroc_before, 'miss': None},
        {'model': 'constraints-shuffle B after', 'variant': 'B shuffled',
         'split': 'dev', 'accuracy': acc_after, 'auroc': auroc_after, 'miss': None},
        {'model': 'constraints-only tfidf', 'variant': 'constraints',
         'split': 'dev', 'accuracy': acc_cons, 'auroc': auroc_cons, 'miss': None},
    ]
    append_rows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Leave-scenario-out TF-IDF baselines.')
    parser.add_argument(
        '--d2-only', action='store_true',
        help='run only the D2 (goal + trigger + action) LSO baseline; '
             'writes results/baselines_lso_d2.txt')
    return parser.parse_args()


def run():
    args = parse_args()
    out_path = OUT_PATH_D2 if args.d2_only else OUT_PATH
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8', newline='\n') as f:
        tee = Tee(sys.stdout, f)
        original = sys.stdout
        sys.stdout = tee
        try:
            main(d2_only=args.d2_only)
        finally:
            sys.stdout = original
    print(f'saved full output to {out_path}')


if __name__ == '__main__':
    run()
