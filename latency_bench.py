# latency_bench.py
# Why this file exists: C4 says p95 CPU latency must be < 50 ms at the real
# input length. This script measures that on 1,000 real dev rows, for inputs
# B and D and for 1, 2 and 4 torch threads.
#
# It imports the model head (Gate), the sequence builder (encode_rows) and the
# padding helper (pad_batch) from train_encoder.py, so the benchmark uses the
# exact same input pipeline as training/evaluation. Nothing is re-implemented.
#
# No training: the backbone is pretrained and the linear head is untrained.
# Weight values do not change latency, so an untrained head is fine here.
# fp32, CPU, model.eval(), torch.no_grad(). No network, no API keys, no
# experiments.csv rewrites (only appends), and nothing under data/locked_test/.

import csv
import platform
import random
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from baselines import Tee, check_rows, load_split, print_schema
from train_encoder import (
    BUDGETS, Gate, MAX_LEN, MODEL_NAME, NEW_HEADER, VARIANT_FIELDS,
    encode_rows, pad_batch, set_seed, stop,
)

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / 'results'
EXPERIMENTS = BASE / 'experiments.csv'
OUT_PATH = RESULTS_DIR / 'latency_bench.txt'

SEED = 42
N_ROWS = 1000
WARMUP_ROWS = 50
THREADS = (1, 2, 4)
VARIANTS = ('B', 'D')
C4_LIMIT_MS = 50.0
THROUGHPUT_BATCH = 16


def load_workload():
    """Load dev, print its schema, drop goal_multi, and sample 1,000 rows."""
    rows = load_split('dev')
    print_schema(rows[0])
    check_rows(rows, 'dev')

    kept = [r for r in rows if not r['goal_multi']]
    print()
    print(f'dev rows: {len(rows)}; after dropping goal_multi: {len(kept)}')
    if len(kept) < N_ROWS:
        stop(f'need {N_ROWS} rows, only {len(kept)} available')

    random.seed(SEED)
    sample = random.sample(kept, N_ROWS)
    print(f'sampled {len(sample)} rows with random.seed({SEED})')
    return sample


def load_model():
    """Tokenizer + Gate from train_encoder.py, fp32 on CPU, eval mode."""
    print()
    print('loading tokenizer and model...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        stop('tokenizer has no pad token id')
    model = Gate()
    model.eval()
    model.float()
    model.to(torch.device('cpu'))
    return tokenizer, tokenizer.pad_token_id, model


def memory_line():
    """Print peak memory only if psutil is already installed; never install it."""
    try:
        import psutil
    except ImportError:
        print('memory: not measured')
        return

    info = psutil.Process().memory_info()
    # Windows exposes peak working set, not peak RSS. Label it honestly.
    peak = getattr(info, 'peak_wset', None)
    if peak is not None:
        print(f'memory: peak working set {peak / 1024 ** 2:.1f} MiB'
              ' (psutil peak_wset; Windows has no peak RSS field)')
    else:
        print(f'memory: current RSS {info.rss / 1024 ** 2:.1f} MiB'
              ' (psutil; peak RSS not available on this platform)')


def stats(values):
    """p50, p95, p99 and max of a list of millisecond values."""
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        'p50': float(p50),
        'p95': float(p95),
        'p99': float(p99),
        'max': float(max(values)),
    }


def time_setting(workload, variant, threads, tokenizer, pad_id, model, device):
    """Warm up 50 rows, then time 1,000 rows at batch size 1.

    a) input   = encode_rows + pad_batch (tokenization + sequence building)
    b) forward = model forward only
    c) total   = the whole row, measured independently with perf_counter
    """
    torch.set_num_threads(threads)
    actual_threads = torch.get_num_threads()

    with torch.no_grad():
        # Warm-up rows are the first 50 of the same 1,000-row workload.
        for row in workload[:WARMUP_ROWS]:
            sequences = encode_rows([row], variant, tokenizer)
            input_ids, attention_mask = pad_batch(sequences, pad_id, device)
            _ = model(input_ids, attention_mask)

        input_ms = []
        forward_ms = []
        total_ms = []
        lengths = []
        for row in workload:
            started = time.perf_counter()
            sequences = encode_rows([row], variant, tokenizer)
            input_ids, attention_mask = pad_batch(sequences, pad_id, device)
            input_ready = time.perf_counter()
            _ = model(input_ids, attention_mask)
            finished = time.perf_counter()

            input_ms.append((input_ready - started) * 1000.0)
            forward_ms.append((finished - input_ready) * 1000.0)
            total_ms.append((finished - started) * 1000.0)
            lengths.append(len(sequences[0]))

    # The 10% longest rows by sequence length. Ties are broken by row order,
    # so the selection is deterministic.
    order = sorted(range(len(workload)), key=lambda i: (-lengths[i], i))
    long_count = max(1, len(workload) // 10)
    long_indices = order[:long_count]
    p95_long = float(np.percentile(
        [total_ms[i] for i in long_indices], 95))

    return {
        'variant': variant,
        'threads': threads,
        'actual_threads': actual_threads,
        'mean_len': float(np.mean(lengths)),
        'min_len': int(min(lengths)),
        'max_len': int(max(lengths)),
        'input': stats(input_ms),
        'forward': stats(forward_ms),
        'total': stats(total_ms),
        'p95_long': p95_long,
        'long_count': long_count,
        'long_min_len': int(min(lengths[i] for i in long_indices)),
    }


def print_setting(result):
    print()
    print(f'--- input {result["variant"]}, threads {result["threads"]}'
          f' (torch reports {result["actual_threads"]}) ---')
    print(f'  rows={N_ROWS}  mean_seq_tokens={result["mean_len"]:.1f}'
          f'  min={result["min_len"]}  max={result["max_len"]}')
    print(f'  {"metric":10s} {"p50":>8s} {"p95":>8s} {"p99":>8s} {"max":>8s}'
          '   (milliseconds)')
    for label, key in (('input', 'input'),
                       ('forward', 'forward'),
                       ('total', 'total')):
        values = result[key]
        print(f'  {label:10s} {values["p50"]:8.2f} {values["p95"]:8.2f}'
              f' {values["p99"]:8.2f} {values["max"]:8.2f}')
    print(f'  p95 total for the 10% longest rows'
          f' (n={result["long_count"]}, min_len={result["long_min_len"]}):'
          f' {result["p95_long"]:.2f} ms')


def time_throughput(workload, tokenizer, pad_id, model, device):
    """Batch-size 16 throughput for input B at 4 threads, end to end."""
    torch.set_num_threads(4)
    actual_threads = torch.get_num_threads()

    with torch.no_grad():
        # Warm up 50 rows in batches of 16 before the timed pass.
        for start in range(0, WARMUP_ROWS, THROUGHPUT_BATCH):
            batch = workload[start:start + THROUGHPUT_BATCH]
            sequences = encode_rows(batch, 'B', tokenizer)
            input_ids, attention_mask = pad_batch(sequences, pad_id, device)
            _ = model(input_ids, attention_mask)

        started = time.perf_counter()
        for start in range(0, len(workload), THROUGHPUT_BATCH):
            batch = workload[start:start + THROUGHPUT_BATCH]
            sequences = encode_rows(batch, 'B', tokenizer)
            input_ids, attention_mask = pad_batch(sequences, pad_id, device)
            _ = model(input_ids, attention_mask)
        elapsed = time.perf_counter() - started

    rows_per_second = len(workload) / elapsed
    print()
    print(f'batch-size {THROUGHPUT_BATCH} throughput (input B, threads'
          f' {actual_threads}): {rows_per_second:.2f} rows/s'
          f'  ({len(workload)} rows in {elapsed:.2f}s;'
          ' tokenization + forward)')
    return rows_per_second


def print_c4(results):
    """C4: p95 total latency < 50 ms. Print every setting and a headline."""
    print()
    print(f'C4 check: p95 total latency < {C4_LIMIT_MS:.0f} ms')
    print('  NOTE: the deterministic pre-filter from PRD section 6 is NOT')
    print('  included yet. These numbers are tokenization + model only.')
    for result in results:
        status = ('PASS' if result['total']['p95'] < C4_LIMIT_MS
                  else 'FAIL')
        print(f'  input {result["variant"]}, threads {result["threads"]}:'
              f' {status}  (p95={result["total"]["p95"]:.2f} ms)')

    headline = next(r for r in results
                    if r['variant'] == 'B' and r['threads'] == 4)
    status = 'PASS' if headline['total']['p95'] < C4_LIMIT_MS else 'FAIL'
    print()
    print(f'C4 headline (input B, 4 threads): {status}'
          f' at p95={headline["total"]["p95"]:.2f} ms'
          f' (limit {C4_LIMIT_MS:.0f} ms).')


def append_experiments(results, rows_per_second):
    """Append one latency row per input/thread setting; never rewrite old rows."""
    if not EXPERIMENTS.exists():
        stop(f'missing {EXPERIMENTS}')
    with EXPERIMENTS.open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            stop('experiments.csv is empty')
    if header != NEW_HEADER:
        stop(f'unexpected experiments.csv header: {header}')

    with EXPERIMENTS.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for result in results:
            notes = (
                f'threads={result["threads"]};'
                f' p50_ms={result["total"]["p50"]:.3f};'
                f' p95_ms={result["total"]["p95"]:.3f};'
                f' p99_ms={result["total"]["p99"]:.3f};'
                f' max_ms={result["total"]["max"]:.3f};'
                f' mean_tokens={result["mean_len"]:.1f};'
                f' p95_long10_ms={result["p95_long"]:.3f};'
                f' batch=1'
            )
            if result['variant'] == 'B' and result['threads'] == 4:
                notes += f'; batch16_rows_per_sec={rows_per_second:.2f}'
            writer.writerow([
                date.today().isoformat(),
                'minilm-l6 gate (untrained head)',
                result['variant'],
                'dev',
                '', '', '',
                'latency',
                '',
                SEED,
                '',
                '', '', '',
                notes,
            ])
    print()
    print(f'appended {len(results)} latency rows to {EXPERIMENTS.name}')


def main():
    set_seed(SEED)
    print('latency_bench.py: CPU latency for the MiniLM gate')
    print(f'model={MODEL_NAME}')
    print('head=Gate imported from train_encoder.py (untrained linear head;')
    print('     weight values do not change latency, so this is fine)')
    print('dtype=float32  device=cpu  model.eval()  torch.no_grad()')
    print(f'CPU: {platform.processor()}')
    print(f'torch threads: {torch.get_num_threads()}')
    print(f'torch version: {torch.__version__}')
    print(f'Python version: {platform.python_version()}')
    memory_line()
    print()
    print('input variants (same sequence builder as train_encoder.py):')
    for name in VARIANTS:
        print(f'  {name}: {", ".join(VARIANT_FIELDS[name])}')
    print(f'  max_len={MAX_LEN}  budgets={BUDGETS}')
    print()
    print(f'workload: {N_ROWS} dev rows, goal_multi == False,'
          f' random.seed({SEED})')
    print(f'warm-up: first {WARMUP_ROWS} rows of the workload per setting,')
    print(f'         then all {N_ROWS} rows timed at batch size 1')
    print('timing: input = encode_rows + pad_batch')
    print('        (tokenization + sequence/batch building);')
    print('        forward = model forward only;')
    print('        total = the whole row, measured with time.perf_counter')
    print('NOTE: the deterministic pre-filter from PRD section 6 is NOT')
    print('      included yet. These numbers are tokenization + model only.')
    print('this is a latency-only run; no accuracy/AUROC is reported, so the')
    print('rule 9 quality references are not part of this measurement.')
    print('data/locked_test/: not read (the directory does not exist)')

    workload = load_workload()
    tokenizer, pad_id, model = load_model()
    device = torch.device('cpu')

    settings = [(variant, threads) for variant in VARIANTS
                for threads in THREADS]
    results = []
    for index, (variant, threads) in enumerate(settings, 1):
        print()
        print(f'[{index}/{len(settings)}] input {variant}, threads {threads}')
        result = time_setting(workload, variant, threads, tokenizer, pad_id,
                              model, device)
        results.append(result)
        print_setting(result)

    rows_per_second = time_throughput(workload, tokenizer, pad_id, model,
                                      device)
    print_c4(results)
    append_experiments(results, rows_per_second)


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
