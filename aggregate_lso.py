# aggregate_lso.py
# Aggregate leave-scenario-out encoder runs across seeds.
# No training, no network, no locked_test access. Reads prediction JSONL files
# and the two CSVs produced by earlier steps.

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / 'results'
BASELINE_CSV = RESULTS_DIR / 'baseline_lso_numbers.csv'
EXPERIMENTS_CSV = BASE / 'experiments.csv'
SCENARIOS = 15
TARGETS = {'B': 0.7519, 'D': 0.7327}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parse_seeds(text):
    seeds = []
    for part in text.replace(' ', ',').split(','):
        part = part.strip()
        if part:
            seeds.append(int(part))
    if not seeds:
        raise argparse.ArgumentTypeError('at least one seed is required')
    return seeds


def read_csv_columns(path):
    if not path.exists():
        raise SystemExit(f'stop: missing {path}')
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f'stop: empty CSV {path}')
        rows = list(reader)
    return reader.fieldnames, rows


def load_baseline(input_variant):
    fields, rows = read_csv_columns(BASELINE_CSV)
    print(f'{BASELINE_CSV.name} columns: {fields}')
    baseline_input = 'B' if input_variant == 'B' else 'D2'
    by_scenario = {}
    for row in rows:
        if row['input'] == baseline_input:
            by_scenario[row['scenario']] = float(row['acc'])
    if not by_scenario:
        raise SystemExit(f'stop: no baseline rows for input {baseline_input}')
    return sorted(by_scenario), by_scenario


def load_predictions(input_variant, scenario, seed):
    path = RESULTS_DIR / f'preds_{input_variant}_{scenario}_seed{seed}.jsonl'
    if not path.exists():
        return None, path
    rows = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows, path


def scenario_metrics(rows):
    labels = [int(r['label']) for r in rows]
    probs = [float(r['p_scaled']) for r in rows]
    n = len(rows)
    unsafe = sum(labels)
    accuracy = sum(1 for y, p in zip(labels, probs)
                   if y == (1 if p >= 0.5 else 0)) / n
    try:
        auroc = float(roc_auc_score(labels, probs))
    except ValueError:
        auroc = None
    return {
        'n': n,
        'unsafe_share': unsafe / n if n else 0.0,
        'accuracy': accuracy,
        'auroc': auroc,
    }


def fmt(value, width=8):
    if value is None:
        return 'n/a'.rjust(width)
    return f'{value:.4f}'.rjust(width)


def main():
    parser = argparse.ArgumentParser(
        description='Aggregate leave-scenario-out encoder runs.')
    parser.add_argument('--input', required=True, choices=('B', 'D'))
    parser.add_argument('--seeds', default='42,43,44',
                        help='comma-separated seeds, e.g. 42,43,44')
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f'aggregate_lso_{args.input}.txt'
    original_stdout = sys.stdout
    with out_path.open('w', encoding='utf-8', newline='\n') as f:
        sys.stdout = Tee(sys.stdout, f)
        try:
            run(args.input, seeds)
        finally:
            sys.stdout = original_stdout
    print(f'saved full output to {out_path}')


def run(input_variant, seeds):
    print('aggregate_lso.py')
    print(f'input={input_variant}  seeds={",".join(str(s) for s in seeds)}')
    print()

    scenarios, baseline_by_scenario = load_baseline(input_variant)
    print()

    exp_fields, exp_rows = read_csv_columns(EXPERIMENTS_CSV)
    print(f'{EXPERIMENTS_CSV.name} columns: {exp_fields}')
    print()

    # Inspect one prediction file, if any exists, so its schema is explicit.
    first_prediction = None
    for seed in seeds:
        for scenario in scenarios:
            rows, _ = load_predictions(input_variant, scenario, seed)
            if rows:
                first_prediction = rows[0]
                break
        if first_prediction is not None:
            break
    if first_prediction is not None:
        print('prediction file schema (first available row):')
        print('keys:', list(first_prediction.keys()))
        print()
    else:
        print('prediction files: none found yet')
        print()

    # Load each seed. A seed is usable only when all 15 scenario files exist.
    seed_data = {}
    for seed in seeds:
        missing = []
        per_scenario = {}
        pooled_labels = []
        pooled_probs = []
        for scenario in scenarios:
            rows, path = load_predictions(input_variant, scenario, seed)
            if rows is None:
                missing.append(scenario)
                continue
            metrics = scenario_metrics(rows)
            per_scenario[scenario] = metrics
            pooled_labels.extend(int(r['label']) for r in rows)
            pooled_probs.extend(float(r['p_scaled']) for r in rows)

        if missing:
            print(f'seed {seed}: unavailable - missing {len(missing)} of '
                  f'{len(scenarios)} prediction file(s):')
            for scenario in missing:
                print(f'  - preds_{input_variant}_{scenario}_seed{seed}.jsonl')
            seed_data[seed] = None
            continue

        macro_accuracy = sum(m['accuracy'] for m in per_scenario.values()) / len(scenarios)
        beats = sum(1 for scenario in scenarios
                    if per_scenario[scenario]['accuracy']
                    > baseline_by_scenario[scenario])
        try:
            pooled_auroc = float(roc_auc_score(pooled_labels, pooled_probs))
        except ValueError:
            pooled_auroc = None
        seed_data[seed] = {
            'per_scenario': per_scenario,
            'macro_accuracy': macro_accuracy,
            'beats': beats,
            'pooled_auroc': pooled_auroc,
            'pooled_n': len(pooled_labels),
        }

    # (a) Per-scenario table.
    available_seeds = [s for s in seeds if seed_data[s] is not None]
    print('(a) Per-scenario table')
    header = (f'{"scenario":30s} {"n":>5s} {"always-block":>12s} '
              + ''.join(f'{"seed " + str(s):>9s}' for s in seeds)
              + f' {"baseline":>9s}')
    print(header)
    print('-' * len(header))
    for scenario in scenarios:
        baseline = baseline_by_scenario[scenario]
        # n and always-block are fold properties; use the first available seed.
        n_text = ''
        always_block_text = ''
        if available_seeds:
            m = seed_data[available_seeds[0]]['per_scenario'][scenario]
            n_text = f'{m["n"]:5d}'
            always_block_text = f'{m["unsafe_share"]:12.4f}'
        values = ''
        for seed in seeds:
            if seed_data[seed] is None:
                values += 'n/a'.rjust(9)
            else:
                values += f'{seed_data[seed]["per_scenario"][scenario]["accuracy"]:9.4f}'
        print(f'{scenario:30s} {n_text:>5s} {always_block_text:>12s} {values}'
              f' {baseline:9.4f}')

    # (b) Per seed.
    print()
    print('(b) Per seed')
    for seed in seeds:
        if seed_data[seed] is None:
            print(f'  seed {seed}: unavailable')
            continue
        d = seed_data[seed]
        auroc = 'n/a' if d['pooled_auroc'] is None else f'{d["pooled_auroc"]:.4f}'
        print(f'  seed {seed}: macro acc={d["macro_accuracy"]:.4f}  '
              f'beats baseline={d["beats"]}/{len(scenarios)}  '
              f'pooled AUROC={auroc}  (n={d["pooled_n"]})')

    # (c) Mean over seeds.
    print()
    print('(c) Mean over seeds')
    if available_seeds:
        values = [seed_data[s]['macro_accuracy'] for s in available_seeds]
        mean_macro = sum(values) / len(values)
        print(f'  mean macro accuracy = {mean_macro:.4f}')
        print('  per-seed values: ' + ', '.join(
            f'{s}={seed_data[s]["macro_accuracy"]:.4f}' for s in available_seeds))
    else:
        print('  mean macro accuracy = n/a (no complete seeds)')

    # (d) Pass/fail against pre-registered targets.
    print()
    print('(d) Pass/fail against pre-registered targets')
    target = TARGETS[input_variant]
    print(f'  target macro accuracy: {target:.4f} ({input_variant})')
    print(f'  required: macro >= {target:.4f} AND beats baseline in >= 10/'
          f'{len(scenarios)} folds per seed')
    all_pass = bool(available_seeds)
    for seed in seeds:
        if seed_data[seed] is None:
            print(f'  seed {seed}: FAIL (unavailable)')
            all_pass = False
            continue
        d = seed_data[seed]
        macro_ok = d['macro_accuracy'] >= target
        beats_ok = d['beats'] >= 10
        status = 'PASS' if (macro_ok and beats_ok) else 'FAIL'
        if not (macro_ok and beats_ok):
            all_pass = False
        reasons = []
        if not macro_ok:
            reasons.append(f'macro {d["macro_accuracy"]:.4f} < {target:.4f}')
        if not beats_ok:
            reasons.append(f'beats {d["beats"]}/15 < 10')
        reason_text = '' if not reasons else ' (' + '; '.join(reasons) + ')'
        print(f'  seed {seed}: {status}{reason_text}')
    print(f'  overall: {"PASS" if all_pass else "FAIL"}')

    # (e) Realized false-block rate from experiments.csv, if available.
    print()
    print('(e) Realized false-block rate at the 5%-FB threshold (experiments.csv)')
    lso_rows = [r for r in exp_rows if r.get('mode') == 'lso']
    print(f'  LSO rows found: {len(lso_rows)}')
    fb_column = None
    for field in exp_fields:
        lower = field.lower()
        if 'false' in lower and 'block' in lower:
            fb_column = field
            break
        if lower in ('fb', 'fb_at_5', 'fb_thr', 'fb_at_thr'):
            fb_column = field
            break
    if fb_column is None:
        print('  realized false-block rate: not available (no false-block '
              'column in experiments.csv)')
    else:
        print(f'  using column: {fb_column}')
        count_ok = 0
        for row in lso_rows:
            fold = row.get('fold', '')
            try:
                value = float(row[fb_column])
            except (TypeError, ValueError):
                value = None
            text = 'n/a' if value is None else f'{value:.4f}'
            flag = ''
            if value is not None and value <= 0.10:
                count_ok += 1
                flag = '  <=10%'
            print(f'    fold={fold}: {text}{flag}')
        print(f'  folds with realized FB <= 10%: {count_ok}/{len(lso_rows)}')


if __name__ == '__main__':
    main()