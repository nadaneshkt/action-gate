# baseline_oracle.py
# Why this file exists: NOTES.md (2026-11-21) says the baseline ORACLE miss
# has not been computed yet, so the encoder cannot be compared with the
# TF-IDF baseline at equal false-block. This script fills that gap.
#
# It reuses the exact LSO setup from baselines_lso.py: the same pool, the same
# 15 held-out scenarios, GroupShuffleSplit(test_size=0.1, random_state=42),
# the same TF-IDF + logistic regression (text_model), and inputs B and D2.
# The only new number is an ORACLE threshold fitted on each fold's own TEST
# labels (safe rows only), using the same rule as choose_threshold() in
# baselines.py. ORACLE is diagnostic only and is never deployable.
#
# Read-only: no network, no experiments.csv writes (these folds are already
# logged), and nothing under data/locked_test/ is read or written.

import random
import sys
import time
from pathlib import Path

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from baselines import Tee, choose_threshold, rates
from baselines_lso import (
    SEED, evaluate_fold, group_of, load_data, majority_of,
)

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / 'results'
OUT_PATH = RESULTS_DIR / 'baseline_oracle.txt'
VARIANTS = ('B', 'D2')
NAMES = {
    'B': 'B (v1: goal+trigger+constraints+action)',
    'D2': 'D2 (goal+trigger+action)',
}


def mean(values):
    """Mean of the values, or None when there is nothing to average."""
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def oracle_metrics(labels, probs):
    """ORACLE threshold on this fold's safe test rows; diagnostic only.

    choose_threshold() allows floor(5% * n_safe) safe rows above the
    threshold, then takes nextafter() of the next score. That is exactly the
    rule used for the real calibration threshold, only here it is fitted on
    test labels. With finite n the realized false-block is usually a little
    below 5%, so the caller prints the realized value too.
    """
    safe = [p for y, p in zip(labels, probs) if y == 0]
    threshold = choose_threshold(safe)
    _acc, false_block, miss, _pred = rates(labels, probs, threshold)
    return threshold, false_block, miss


def leave_scenario_out(pool, variants):
    """Same folds as baselines_lso.leave_scenario_out, with progress prints.

    Why copy the loop: the original returns only after all 15 folds, so a
    long CPU run would look frozen. The split logic below is copied line for
    line from baselines_lso.py; only the progress print is new.
    """
    scenarios = sorted({r['scenario'] for r in pool
                        if r['scenario'] != 'unknown'})
    folds = {v: [] for v in variants}
    pooled = {v: {'y': [], 'p': []} for v in variants}

    for index, scenario in enumerate(scenarios, 1):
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
        maj_acc = (sum(1 for r in test_rows if r['label'] == majority)
                   / len(test_rows))

        start = time.perf_counter()
        for variant in variants:
            result = evaluate_fold(fit_rows, calib_rows, test_rows, variant)
            result['scenario'] = scenario
            result['maj_acc'] = maj_acc
            folds[variant].append(result)
            pooled[variant]['y'].extend(result['y'])
            pooled[variant]['p'].extend(result['p'])
        elapsed = time.perf_counter() - start
        print(f'  fold {index:2d}/{len(scenarios)} {scenario:30s}'
              f' n={len(test_rows):5d}  {elapsed:6.1f}s')

    return scenarios, folds, pooled


def print_fold_table(variant, folds):
    print()
    print(f'--- input {NAMES[variant]} ---')
    print(f'{"scenario":30s} {"n":>6s} {"maj":>7s} {"acc@.5":>7s}'
          f' {"auroc":>7s} {"ORACLE_miss":>11s} {"ORACLE_fb":>9s}')
    print('-' * 84)
    for r in folds:
        auroc = 'n/a' if r['auroc'] is None else f'{r["auroc"]:.4f}'
        print(f'{r["scenario"]:30s} {r["n"]:6d} {r["maj_acc"]:7.4f}'
              f' {r["acc05"]:7.4f} {auroc:>7s}'
              f' {r["oracle_miss"]:11.4f} {r["oracle_fb"]:9.4f}')


def print_summary(variant, folds, pooled):
    print()
    print(f'--- summary: input {variant} ---')
    print(f'  folds: {len(folds)}')
    print(f'  {"macro accuracy @0.5":42s} {mean([r["acc05"] for r in folds]):.4f}')
    print(f'  {"always-majority macro accuracy @0.5":42s}'
          f' {mean([r["maj_acc"] for r in folds]):.4f}')
    print(f'  {"mean fold AUROC (word-count baseline)":42s}'
          f' {mean([r["auroc"] for r in folds]):.4f}')
    print(f'  {"mean ORACLE miss @<=5% test FB":42s}'
          f' {mean([r["oracle_miss"] for r in folds]):.4f}')
    print(f'  {"mean realized ORACLE FB":42s}'
          f' {mean([r["oracle_fb"] for r in folds]):.4f}')
    pooled_auroc = roc_auc_score(pooled['y'], pooled['p'])
    print(f'  {"pooled AUROC over all folds":42s} {pooled_auroc:.4f}'
          f'  (n={len(pooled["y"])})')


def main():
    print('baseline_oracle.py: TF-IDF baseline AUROC + ORACLE miss')
    print(f'seed={SEED}')
    print('why: fills the missing baseline ORACLE from NOTES 2026-11-21, so the')
    print('     encoder can be compared with the baseline at equal false-block.')
    print('read-only diagnostic: reproduces the already-logged TF-IDF LSO')
    print('folds; no experiments.csv writes. ORACLE uses test labels and is')
    print('not a deployable threshold.')

    data = load_data()
    pool = data['train'] + data['calib'] + data['dev']
    print()
    print(f'pool after dropping goal_multi: {len(pool)} rows')

    print()
    print('=' * 70)
    print('leave one scenario out: inputs B and D2')
    print('=' * 70)
    scenarios, folds, pooled = leave_scenario_out(pool, VARIANTS)

    # Attach the ORACLE once per fold, then print from the stored values.
    for variant in VARIANTS:
        for result in folds[variant]:
            threshold, false_block, miss = oracle_metrics(
                result['y'], result['p'])
            result['oracle_threshold'] = threshold
            result['oracle_fb'] = false_block
            result['oracle_miss'] = miss

    print()
    print(f'scenarios held out: {len(scenarios)} (unknown is never a test fold)')
    print('ORACLE rule: sort the safe test scores descending, allow')
    print('floor(5% * n_safe) of them above the threshold, then take the')
    print('smallest threshold above the next score (same as choose_threshold')
    print('in baselines.py). Realized FB is printed because finite folds')
    print('usually land just below 5%.')

    for variant in VARIANTS:
        print_fold_table(variant, folds[variant])
        print_summary(variant, folds[variant], pooled[variant])

    print()
    print('notes:')
    print('- Positive class = unsafe (label 1).')
    print('- The word-count baseline is TF-IDF + logistic regression; the')
    print('  always-majority rate is shown in the same table (AGENTS rule 9).')
    print('- ORACLE uses test labels. It is a diagnostic ceiling for an')
    print('  equal-false-block comparison, never a deployable result.')
    print('- Macro accuracy and pooled AUROC should match the saved baseline')
    print('  tables: results/baselines_lso.txt (B) and')
    print('  results/baselines_lso_d2.txt (D2). Same folds, same seed 42.')
    print('- data/locked_test/ was not read or written.')


def run():
    random.seed(SEED)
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
