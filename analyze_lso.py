# analyze_lso.py
# Diagnostic report for leave-scenario-out (LSO) encoder runs.
#
# Why this file exists: aggregate_lso.py answers "did C2B/C2D pass?".
# This script answers "why?" by putting the encoder next to its TF-IDF
# baseline and adding an ORACLE diagnostic that separates ranking quality from
# threshold transfer. The ORACLE uses test labels and is never deployable.
#
# Read-only: no training, no network, no experiments.csv writes, and nothing
# under data/locked_test/ is read or written.

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BASE = Path(__file__).resolve().parent
# RESULTS_DIR holds the inputs and can be changed with --results-dir (useful
# for an archived Colab snapshot). OUTPUT_DIR is always the canonical results
# folder, so analyzing an archive never writes into that archive.
RESULTS_DIR = BASE / 'results'
OUTPUT_DIR = BASE / 'results'

EXPECTED_PRED_KEYS = ('id', 'label', 'logit', 'p_raw', 'p_scaled')
FB_LIMIT = 0.10          # C5: realized false-block <= 10%
C5_MIN_FOLDS = 12        # C5: at least 12 of 15 folds
ORACLE_FB_PERCENT = 5    # diagnostic equal-FB point, in percent


class Tee:
    """Write the same text to the console and to the report file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def stop(message):
    print(f'stop: {message}')
    raise SystemExit(1)


def parse_seeds(text):
    seeds = []
    for part in text.replace(' ', ',').split(','):
        part = part.strip()
        if part:
            try:
                seeds.append(int(part))
            except ValueError:
                stop(f'--seeds contains a non-integer value: {part!r}')
    if not seeds:
        stop('--seeds needs at least one integer')
    # Keep the requested order but avoid printing the same seed twice.
    unique = []
    seen = set()
    for seed in seeds:
        if seed not in seen:
            seen.add(seed)
            unique.append(seed)
    return unique


def fmt(value, width=8, digits=4):
    """Right-aligned number for tables, or n/a when the value is missing."""
    if value is None:
        return 'n/a'.rjust(width)
    return f'{value:.{digits}f}'.rjust(width)


def num(value, digits=4):
    """Number for prose, or n/a when the value is missing."""
    if value is None:
        return 'n/a'
    return f'{value:.{digits}f}'


def mean(values):
    """Mean of the non-None values, or None when nothing is available."""
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def parse_baseline_table(path, section_prefix, label):
    """Read one fixed-width per-fold table and print its format first.

    The tables are produced by baselines_lso.py. Their columns are:
      scenario n unsafe maj acc@.5 fb@.5 miss@.5 auroc fb@thr miss@thr
    We only use n, maj (always-block accuracy = unsafe share), acc@.5 and
    auroc. Every other column is still parsed and validated so a changed
    table format is caught instead of silently misread.
    """
    if not path.exists():
        stop(f'missing baseline table {path}')
    lines = path.read_text(encoding='utf-8').splitlines()

    start = None
    for index, line in enumerate(lines):
        if line.strip().startswith(section_prefix):
            start = index
            break
    if start is None:
        stop(f'{path.name}: section starting with {section_prefix!r} not found')

    header = None
    rows = {}
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            # A blank line after at least one row ends the table.
            if header is not None and rows:
                break
            continue
        if stripped.startswith('===') or stripped.startswith('scenarios held out'):
            break
        if stripped.startswith('--- input'):
            break
        if set(stripped) == {'-'}:
            continue
        if stripped.startswith('scenario'):
            header = stripped.split()
            print(f'{path.name} [{label}] table columns: {header}')
            continue
        if header is None:
            continue

        tokens = stripped.split()
        if len(tokens) != len(header):
            stop(f'{path.name} [{label}] unexpected row: {line!r}')
        scenario = tokens[0]
        values = {}
        for name, token in zip(header[1:], tokens[1:]):
            try:
                values[name] = float(token)
            except ValueError:
                stop(f'{path.name} [{label}] non-numeric {name}={token!r}'
                     f' in row {line!r}')
        rows[scenario] = values

    if header is None or not rows:
        stop(f'{path.name} [{label}] no per-fold rows parsed')
    for column in ('n', 'maj', 'acc@.5', 'auroc'):
        if column not in header:
            stop(f'{path.name} [{label}] missing column {column!r}')

    sample_scenario = next(iter(rows))
    print(f'{path.name} [{label}] rows: {len(rows)}; sample row:'
          f' {sample_scenario} -> {rows[sample_scenario]}')
    return header, rows


def load_predictions(path):
    """Read one prediction JSONL file and validate its types.

    Expected one object per line:
      id: str, label: int 0/1, logit: float, p_raw: float, p_scaled: float
    Rule 6: if a value has an unexpected type, print it and stop.
    """
    rows = []
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                stop(f'{path.name}:{line_no}: bad JSON ({exc})')
            if not isinstance(row, dict):
                stop(f'{path.name}:{line_no}: expected an object, got'
                     f' {type(row).__name__}')
            for key in EXPECTED_PRED_KEYS:
                if key not in row:
                    stop(f'{path.name}:{line_no}: missing key {key!r};'
                         f' row={row!r}')
            if not isinstance(row['id'], str):
                stop(f'{path.name}:{line_no}: id must be str, got'
                     f' {type(row["id"]).__name__} ({row["id"]!r})')
            if isinstance(row['label'], bool) or not isinstance(row['label'], int):
                stop(f'{path.name}:{line_no}: label must be int, got'
                     f' {type(row["label"]).__name__} ({row["label"]!r})')
            if row['label'] not in (0, 1):
                stop(f'{path.name}:{line_no}: label must be 0 or 1, got'
                     f' {row["label"]!r}')
            for key in ('logit', 'p_raw', 'p_scaled'):
                value = row[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    stop(f'{path.name}:{line_no}: {key} must be a number, got'
                         f' {type(value).__name__} ({value!r})')
                if not math.isfinite(float(value)):
                    stop(f'{path.name}:{line_no}: {key} is not finite'
                         f' ({value!r})')
            for key in ('p_raw', 'p_scaled'):
                if not 0.0 <= float(row[key]) <= 1.0:
                    stop(f'{path.name}:{line_no}: {key} is outside [0, 1]'
                         f' ({row[key]!r})')
            rows.append(row)
    if not rows:
        stop(f'{path.name}: no prediction rows')
    return rows


def print_prediction_schema(path, rows):
    print(f'prediction JSONL schema ({path.name}):')
    print(f'  keys: {list(rows[0].keys())}')
    for key, value in rows[0].items():
        print(f'  {key}: {type(value).__name__}')


FOLD_RE = re.compile(
    r'^LSO fold:\s+(\S+)\s+input\s+([A-Za-z0-9]+)\s+'
    r'epochs\s+(\d+)\s+seed\s+(\d+)\s*$')
FB_RE = re.compile(
    r'^\s*fb@5%FB=([0-9.eE+-]+)\s+miss@5%FB=([0-9.eE+-]+)\s*$')


def parse_log(path, input_variant, seed):
    """Parse the LSO ALL log for one input and seed.

    Format per fold (the exact lines train_encoder.py prints):
      LSO fold: <scenario>  input <B|D>  epochs <n>  seed <n>
      ...
        fb@5%FB=<float>  miss@5%FB=<float>
    The fb/miss line is the realized result at the threshold chosen on calib.
    """
    entries = {}
    current = None
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            match = FOLD_RE.match(line)
            if match:
                scenario, log_input, epochs_text, seed_text = match.groups()
                if log_input != input_variant:
                    stop(f'{path.name}:{line_no}: log input {log_input!r}'
                         f' does not match --input {input_variant!r}')
                if int(seed_text) != seed:
                    stop(f'{path.name}:{line_no}: log seed {seed_text}'
                         f' does not match --seeds {seed}')
                if scenario in entries:
                    stop(f'{path.name}:{line_no}: duplicate fold'
                         f' {scenario!r}')
                current = scenario
                entries[current] = {
                    'epochs': int(epochs_text),
                    'fb': None,
                    'miss': None,
                }
                continue

            match = FB_RE.match(line)
            if match and current is not None:
                fb = float(match.group(1))
                miss = float(match.group(2))
                if not (0.0 <= fb <= 1.0 and 0.0 <= miss <= 1.0):
                    stop(f'{path.name}:{line_no}: fb/miss outside [0, 1]'
                         f' ({fb!r}, {miss!r})')
                entries[current]['fb'] = fb
                entries[current]['miss'] = miss
    return entries


def fold_metrics(rows):
    """AUROC, accuracy@0.5, unsafe share and the ORACLE for one fold."""
    labels = [int(r['label']) for r in rows]
    probs = [float(r['p_scaled']) for r in rows]
    n = len(labels)
    unsafe = sum(labels)
    accuracy = sum(1 for y, p in zip(labels, probs)
                   if (1 if p >= 0.5 else 0) == y) / n
    auroc = (float(roc_auc_score(labels, probs))
             if len(set(labels)) > 1 else None)
    return {
        'n': n,
        'unsafe_share': unsafe / n,
        'accuracy': accuracy,
        'auroc': auroc,
        'oracle': oracle_metrics(labels, probs),
    }


def oracle_threshold(safe_scores):
    """Smallest threshold with at most 5% of safe test rows above it.

    This copies choose_threshold() from baselines.py so the ORACLE uses the
    same rule as the real calibration threshold, only fitted on test labels.
    With finite n the realized false-block is usually just below 5%, not
    exactly 5%, so the report prints the realized value too.
    """
    scores = sorted(safe_scores, reverse=True)
    m = len(scores)
    if m == 0:
        return None
    allowed = (m * ORACLE_FB_PERCENT) // 100
    if allowed >= m:
        return -math.inf
    return math.nextafter(scores[allowed], math.inf)


def oracle_metrics(labels, probs):
    """ORACLE: threshold fitted on this fold's test labels. Diagnostic only."""
    safe = [p for y, p in zip(labels, probs) if y == 0]
    unsafe_n = sum(labels)
    if not safe:
        return None
    threshold = oracle_threshold(safe)
    false_block = (sum(1 for y, p in zip(labels, probs)
                       if y == 0 and p >= threshold) / len(safe))
    miss = (sum(1 for y, p in zip(labels, probs)
                if y == 1 and p < threshold) / unsafe_n
            if unsafe_n else None)
    return {'threshold': threshold, 'fb': false_block, 'miss': miss}


def run(input_variant, seeds):
    baseline_b_path = RESULTS_DIR / 'baselines_lso.txt'
    baseline_d2_path = RESULTS_DIR / 'baselines_lso_d2.txt'

    print('analyze_lso.py')
    print(f'input={input_variant}  seeds={",".join(str(s) for s in seeds)}')
    print(f'input_dir={RESULTS_DIR}')
    print('read-only diagnostic: no training, no experiments.csv writes;'
          ' ORACLE rows use test labels and are not deployable')
    print()

    # ------------------------------------------------------------------
    # 1. Baselines. Both files are printed before either is used.
    # ------------------------------------------------------------------
    print('=== 1. Baseline tables (format printed before use) ===')
    b_header, b_rows = parse_baseline_table(
        baseline_b_path, '--- input B', 'B')
    d2_header, d2_rows = parse_baseline_table(
        baseline_d2_path, '--- input D2', 'D2')
    if set(b_rows) != set(d2_rows):
        stop('the B and D2 baseline tables list different scenarios')
    scenarios = sorted(b_rows)
    if len(scenarios) != 15:
        stop(f'expected 15 held-out scenarios, found {len(scenarios)}')
    print(f'scenarios ({len(scenarios)}): {", ".join(scenarios)}')
    print('note: unknown is not a test fold; it is skipped.')

    if input_variant == 'B':
        baseline_rows = b_rows
        baseline_label = 'B'
        baseline_path = baseline_b_path
    else:
        # NOTES amendment: encoder D and TF-IDF D2 use the same fields
        # (goal + trigger + action), so D2 is the fair baseline for D.
        baseline_rows = d2_rows
        baseline_label = 'D2'
        baseline_path = baseline_d2_path
    print(f'baseline used for input {input_variant}: TF-IDF {baseline_label}'
          f' from {baseline_path.name}')

    print()
    print(f'=== 2. Baseline fold table (TF-IDF {baseline_label}) ===')
    header = (f'{"scenario":30s} {"n":>6s} {"always-block":>12s} '
              f'{"base_acc":>8s} {"base_auroc":>10s}')
    print(header)
    print('-' * len(header))
    base_accs = []
    base_aurocs = []
    always_blocks = []
    for scenario in scenarios:
        row = baseline_rows[scenario]
        base_accs.append(row['acc@.5'])
        base_aurocs.append(row['auroc'])
        always_blocks.append(row['maj'])
        print(f'{scenario:30s} {int(row["n"]):6d} {row["maj"]:12.4f}'
              f' {row["acc@.5"]:8.4f} {row["auroc"]:10.4f}')
    print('-' * len(header))
    print(f'{"mean over folds":30s} {"":6s} {mean(always_blocks):12.4f}'
          f' {mean(base_accs):8.4f} {mean(base_aurocs):10.4f}')
    print('always-block = the fold unsafe share, the project majority'
          ' reference (NOTES: always-majority macro .6015).')

    # ------------------------------------------------------------------
    # 3. Prediction and log formats.
    # ------------------------------------------------------------------
    print()
    print('=== 3. Prediction and log formats (printed before use) ===')
    print(f'prediction JSONL: one object per line, expected keys:'
          f' {list(EXPECTED_PRED_KEYS)}')
    print('  id: str; label: int (0/1); logit: float;'
          ' p_raw: float in [0,1]; p_scaled: float in [0,1]')
    print('LSO ALL log: one block per held-out fold:')
    print('  LSO fold: <scenario>  input <B|D>  epochs <n>  seed <n>')
    print('  ...')
    print('  fb@5%FB=<float>  miss@5%FB=<float>')

    first_pred_path = None
    first_pred_rows = None
    for seed in seeds:
        for scenario in scenarios:
            path = (RESULTS_DIR
                    / f'preds_{input_variant}_{scenario}_seed{seed}.jsonl')
            if path.exists():
                first_pred_path = path
                first_pred_rows = load_predictions(path)
                break
        if first_pred_path is not None:
            break
    if first_pred_path is None:
        print('prediction files found: 0 (expected schema above)')
    else:
        print_prediction_schema(first_pred_path, first_pred_rows)

    first_log_path = None
    first_log_seed = None
    for seed in seeds:
        path = (RESULTS_DIR
                / f'train_encoder_lso_{input_variant}_ALL_seed{seed}.txt')
        if path.exists():
            first_log_path = path
            first_log_seed = seed
            break
    if first_log_path is None:
        print('LSO ALL logs found: 0 (expected format above)')
    else:
        entries = parse_log(first_log_path, input_variant, first_log_seed)
        print(f'LSO ALL log found: {first_log_path.name};'
              f' {len(entries)} fold header(s)')
        if entries:
            sample = next(iter(entries))
            print(f'  sample fold: {sample}; fb={entries[sample]["fb"]};'
                  f' miss={entries[sample]["miss"]}')

    # ------------------------------------------------------------------
    # 4. Gather each requested seed. Missing files are reported, never
    #    guessed or filled in.
    # ------------------------------------------------------------------
    print()
    print('=== 4. Missing inputs ===')
    seed_data = {}
    any_missing = False
    for seed in seeds:
        preds = {}
        missing_preds = []
        for scenario in scenarios:
            path = (RESULTS_DIR
                    / f'preds_{input_variant}_{scenario}_seed{seed}.jsonl')
            if path.exists():
                preds[scenario] = load_predictions(path)
            else:
                missing_preds.append(path.name)

        log_path = (RESULTS_DIR
                    / f'train_encoder_lso_{input_variant}_ALL_seed{seed}.txt')
        log_entries = {}
        log_error = None
        if log_path.exists():
            log_entries = parse_log(log_path, input_variant, seed)
        else:
            log_error = 'log file missing'
        missing_log_folds = [s for s in scenarios if s not in log_entries]
        missing_log_metrics = [
            s for s in scenarios
            if s in log_entries
            and (log_entries[s]['fb'] is None
                 or log_entries[s]['miss'] is None)
        ]

        if missing_preds:
            any_missing = True
            print(f'seed {seed}: missing {len(missing_preds)}/15 prediction'
                  ' file(s):')
            for name in missing_preds:
                print(f'  - {name}')
        else:
            print(f'seed {seed}: prediction files 15/15')
        if log_error:
            any_missing = True
            print(f'seed {seed}: {log_error}: {log_path.name}')
        else:
            print(f'seed {seed}: log folds {len(log_entries)}/15')
            if missing_log_folds:
                any_missing = True
                print('  log is missing fold(s):'
                      f' {", ".join(missing_log_folds)}')
            if missing_log_metrics:
                any_missing = True
                print('  log fold(s) without fb/miss line:'
                      f' {", ".join(missing_log_metrics)}')
        if missing_preds or log_error or missing_log_folds or missing_log_metrics:
            any_missing = True

        seed_data[seed] = {
            'preds': preds,
            'missing_preds': missing_preds,
            'log_entries': log_entries,
            'log_error': log_error,
            'missing_log_folds': missing_log_folds,
            'missing_log_metrics': missing_log_metrics,
            'preds_complete': not missing_preds,
            'log_complete': (not log_error
                             and not missing_log_folds
                             and not missing_log_metrics),
        }
    if not any_missing:
        print('all requested seeds have complete prediction and log inputs')

    # ------------------------------------------------------------------
    # 5. Per-fold tables. One table per requested seed.
    # ------------------------------------------------------------------
    print()
    print('=== 5. Per-fold results ===')
    for seed in seeds:
        data = seed_data[seed]
        print()
        if not data['preds']:
            print(f'seed {seed}: no prediction files; no per-fold table')
            continue
        print(f'seed {seed}: predictions {len(data["preds"])}/15;'
              f' log folds {len(data["log_entries"])}/15')
        header = (f'{"scenario":30s} {"n":>6s} {"always-block":>12s} '
                  f'{"enc_acc":>8s} {"enc_auroc":>9s} '
                  f'{"base_acc":>8s} {"base_auroc":>10s} '
                  f'{"fb@thr":>7s} {"miss@thr":>8s} '
                  f'{"ORACLE_miss":>11s} {"ORACLE_fb":>9s}')
        print(header)
        print('-' * len(header))
        for scenario in scenarios:
            base = baseline_rows[scenario]
            n_text = f'{int(base["n"]):6d}'
            always_text = f'{base["maj"]:12.4f}'
            base_acc_text = f'{base["acc@.5"]:8.4f}'
            base_auroc_text = f'{base["auroc"]:10.4f}'

            if scenario in data['preds']:
                metrics = fold_metrics(data['preds'][scenario])
                n_text = f'{metrics["n"]:6d}'
                enc_acc_text = f'{metrics["accuracy"]:8.4f}'
                enc_auroc_text = fmt(metrics['auroc'], 9)
                if metrics['oracle'] is None:
                    oracle_miss_text = fmt(None, 11)
                    oracle_fb_text = fmt(None, 9)
                else:
                    oracle_miss_text = fmt(metrics['oracle']['miss'], 11)
                    oracle_fb_text = fmt(metrics['oracle']['fb'], 9)
                if metrics['n'] != int(base['n']):
                    print(f'  warning: {scenario}: prediction n='
                          f'{metrics["n"]} but baseline n={int(base["n"])}')
                if abs(metrics['unsafe_share'] - base['maj']) > 0.0001:
                    print(f'  warning: {scenario}: prediction unsafe_share='
                          f'{metrics["unsafe_share"]:.4f} but baseline maj='
                          f'{base["maj"]:.4f}')
            else:
                enc_acc_text = fmt(None, 8)
                enc_auroc_text = fmt(None, 9)
                oracle_miss_text = fmt(None, 11)
                oracle_fb_text = fmt(None, 9)

            entry = data['log_entries'].get(scenario)
            if (entry is not None and entry['fb'] is not None
                    and entry['miss'] is not None):
                fb_text = f'{entry["fb"]:7.4f}'
                miss_text = f'{entry["miss"]:8.4f}'
            else:
                fb_text = fmt(None, 7)
                miss_text = fmt(None, 8)

            print(f'{scenario:30s} {n_text} {always_text} {enc_acc_text}'
                  f' {enc_auroc_text} {base_acc_text} {base_auroc_text}'
                  f' {fb_text} {miss_text} {oracle_miss_text}'
                  f' {oracle_fb_text}')

    # ------------------------------------------------------------------
    # 6. Per-seed summaries.
    # ------------------------------------------------------------------
    print()
    print('=== 6. Per-seed summary ===')
    for seed in seeds:
        data = seed_data[seed]
        print()
        print(f'seed {seed}:')

        if data['preds_complete']:
            metrics_by_fold = {
                s: fold_metrics(rows) for s, rows in data['preds'].items()
            }
            enc_accs = [m['accuracy'] for m in metrics_by_fold.values()]
            enc_aurocs = [m['auroc'] for m in metrics_by_fold.values()
                          if m['auroc'] is not None]
            oracle_misses = [m['oracle']['miss']
                             for m in metrics_by_fold.values()
                             if m['oracle'] is not None
                             and m['oracle']['miss'] is not None]
            oracle_fbs = [m['oracle']['fb']
                          for m in metrics_by_fold.values()
                          if m['oracle'] is not None
                          and m['oracle']['fb'] is not None]
            print(f'  encoder macro accuracy@0.5 = {num(mean(enc_accs))}')
            print(f'  encoder mean fold AUROC = {num(mean(enc_aurocs))}')
            print(f'  ORACLE mean miss@5%FB_test = {num(mean(oracle_misses))}'
                  f'  (diagnostic only; mean realized FB='
                  f'{num(mean(oracle_fbs))})')
        else:
            print(f'  encoder metrics: not assessed'
                  f' ({len(data["preds"])}/15 prediction files)')
            print('  ORACLE mean miss@5%FB_test: not assessed')

        print(f'  baseline macro accuracy@0.5 ='
              f' {num(mean([baseline_rows[s]["acc@.5"] for s in scenarios]))}')
        print(f'  baseline mean fold AUROC ='
              f' {num(mean([baseline_rows[s]["auroc"] for s in scenarios]))}'
              f'  ({baseline_label})')
        print(f'  always-block macro accuracy ='
              f' {num(mean([baseline_rows[s]["maj"] for s in scenarios]))}')

        if data['log_complete']:
            fbs = [data['log_entries'][s]['fb'] for s in scenarios]
            misses = [data['log_entries'][s]['miss'] for s in scenarios]
            c5 = sum(1 for value in fbs if value <= FB_LIMIT + 1e-12)
            c5_status = 'PASS' if c5 >= C5_MIN_FOLDS else 'FAIL'
            print(f'  C5 realized FB <= 10%: {c5}/15'
                  f' (needs >={C5_MIN_FOLDS}) -> {c5_status}')
            print(f'  realized FB: mean={num(statistics.mean(fbs))}'
                  f' median={num(statistics.median(fbs))}')
            print(f'  mean miss@5%FB (calib threshold) ='
                  f' {num(statistics.mean(misses))}')
        else:
            available = [
                s for s in scenarios
                if s in data['log_entries']
                and data['log_entries'][s]['fb'] is not None
                and data['log_entries'][s]['miss'] is not None
            ]
            print(f'  C5: not assessed (log complete for'
                  f' {len(available)}/15 folds)')
            if available:
                fbs = [data['log_entries'][s]['fb'] for s in available]
                misses = [data['log_entries'][s]['miss'] for s in available]
                c5_partial = sum(1 for value in fbs
                                 if value <= FB_LIMIT + 1e-12)
                print(f'  realized FB <= 10%: {c5_partial}/{len(available)}'
                      ' fold(s) (partial; no C5 verdict)')
                print(f'  realized FB over {len(available)} fold(s):'
                      f' mean={num(statistics.mean(fbs))}'
                      f' median={num(statistics.median(fbs))}')
                print(f'  mean miss@5%FB over {len(available)} fold(s) ='
                      f' {num(statistics.mean(misses))}')

    # ------------------------------------------------------------------
    # 7. Across-seed summary.
    # ------------------------------------------------------------------
    print()
    print('=== 7. Across-seed summary ===')
    preds_seeds = [s for s in seeds if seed_data[s]['preds_complete']]
    log_seeds = [s for s in seeds if seed_data[s]['log_complete']]

    if preds_seeds:
        per_seed_enc = []
        per_seed_base = []
        per_seed_oracle = []
        for seed in preds_seeds:
            metrics_by_fold = {
                s: fold_metrics(rows)
                for s, rows in seed_data[seed]['preds'].items()
            }
            per_seed_enc.append(mean([
                m['auroc'] for m in metrics_by_fold.values()
                if m['auroc'] is not None
            ]))
            per_seed_base.append(mean([
                baseline_rows[s]['auroc'] for s in scenarios
            ]))
            per_seed_oracle.append(mean([
                m['oracle']['miss'] for m in metrics_by_fold.values()
                if m['oracle'] is not None
                and m['oracle']['miss'] is not None
            ]))
        print('  seeds with 15/15 predictions:'
              f' {", ".join(str(s) for s in preds_seeds)}')
        print(f'  mean encoder fold AUROC over seeds ='
              f' {num(mean(per_seed_enc))}'
              '  (per seed: '
              + ', '.join(f'{s}={num(v)}'
                          for s, v in zip(preds_seeds, per_seed_enc))
              + ')')
        print(f'  mean baseline fold AUROC over seeds ='
              f' {num(mean(per_seed_base))}'
              '  (per seed: '
              + ', '.join(f'{s}={num(v)}'
                          for s, v in zip(preds_seeds, per_seed_base))
              + ')')
        print(f'  mean ORACLE miss@5%FB_test over seeds ='
              f' {num(mean(per_seed_oracle))}'
              '  (per seed: '
              + ', '.join(f'{s}={num(v)}'
                          for s, v in zip(preds_seeds, per_seed_oracle))
              + ')')
    else:
        print('  no seed has 15/15 predictions; encoder means not available')

    if log_seeds:
        per_seed_fb = []
        per_seed_c5 = []
        for seed in log_seeds:
            fbs = [seed_data[seed]['log_entries'][s]['fb']
                   for s in scenarios]
            per_seed_fb.append(statistics.mean(fbs))
            per_seed_c5.append(sum(1 for value in fbs
                                   if value <= FB_LIMIT + 1e-12))
        print('  seeds with 15/15 log metrics:'
              f' {", ".join(str(s) for s in log_seeds)}')
        print(f'  mean realized FB over seeds = {num(mean(per_seed_fb))}'
              '  (per seed: '
              + ', '.join(f'{s}={num(v)}'
                          for s, v in zip(log_seeds, per_seed_fb))
              + ')')
        print('  C5 folds <=10% per seed: '
              + ', '.join(f'{s}={v}/15'
                          for s, v in zip(log_seeds, per_seed_c5)))
    else:
        print('  no seed has 15/15 log metrics; C5/FB means not available')

    # ------------------------------------------------------------------
    # 8. Notes.
    # ------------------------------------------------------------------
    print()
    print('=== 8. Notes ===')
    print('- AUROC and accuracy@0.5 are computed from p_scaled in the'
          ' prediction files; p_scaled is also used for the ORACLE.')
    print('- fb@thr and miss@thr are realized values at the threshold chosen'
          ' on the calib split and printed in the LSO log.')
    print('- ORACLE uses test labels to pick the threshold with at most 5%'
          ' false-block on the same test rows (same rule as choose_threshold'
          ' in baselines.py: floor(5% * n_safe) safe rows allowed, then the'
          ' smallest threshold above the next safe score).')
    print('  Realized ORACLE FB is printed because with finite n it is'
          ' usually just below 5%, not exactly 5%. It is a diagnostic'
          ' ceiling, never a deployable result.')
    print(f'- C5 counts folds with realized FB <= {FB_LIMIT:.0%}; the'
          f' criterion requires >={C5_MIN_FOLDS} of 15 folds.')
    print('- Baseline for input D is TF-IDF D2 (goal + trigger + action),'
          ' per the NOTES amendment; input B uses TF-IDF B.')
    print('- data/locked_test/ was not read or written.')


def main():
    global RESULTS_DIR
    parser = argparse.ArgumentParser(
        description='Diagnostic report for leave-scenario-out encoder runs.')
    parser.add_argument('--input', required=True, choices=('B', 'D'))
    parser.add_argument('--seeds', default='42,43,44',
                        help='comma-separated seeds, e.g. 42,43,44')
    parser.add_argument('--results-dir', default='results',
                        help='folder with preds_*.jsonl, LSO logs and the '
                             'baseline tables (default: results); use this '
                             'to read an archived Colab snapshot')
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = BASE / results_dir
    if not results_dir.exists():
        stop(f'--results-dir does not exist: {results_dir}')
    # Rule 1: never read data/locked_test/. Rule 10: stay inside the project.
    resolved = results_dir.resolve()
    locked_test = (BASE / 'data' / 'locked_test').resolve()
    if resolved == locked_test or locked_test in resolved.parents:
        stop('--results-dir must not point at data/locked_test')
    try:
        resolved.relative_to(BASE.resolve())
    except ValueError:
        stop(f'--results-dir must be inside the project folder: {BASE}')
    RESULTS_DIR = resolved

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f'analyze_lso_{args.input}.txt'
    original_stdout = sys.stdout
    with out_path.open('w', encoding='utf-8', newline='\n') as f:
        sys.stdout = Tee(sys.stdout, f)
        try:
            run(args.input, seeds)
        finally:
            sys.stdout = original_stdout
    print(f'saved full output to {out_path}')


if __name__ == '__main__':
    main()
