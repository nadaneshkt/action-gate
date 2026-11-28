# train_encoder.py
# Fine-tune sentence-transformers/all-MiniLM-L6-v2 with one linear head that
# scores P(unsafe). Positive class = unsafe (label 1).
#
# Six modes:
#   overfit64 : can the model memorize 64 rows? (sanity check of the loop)
#   timing    : how fast is one training step on this machine?
#   lso       : leave one scenario out, with temperature scaling on a 10%
#               calibration split. This is the honest held-out-scenario test.
#   dev       : train on train, fit temperature on calib, report on dev.
#   final     : same training as dev, then save a deployable model folder.
#               It is not a tuning variant and does not use the 10-run budget.
#   cf        : train on counterfactual files, calibrate on a cf calib file,
#               report on cf dev plus the original dev reference, and save
#               models/cf_<tag>_seed<seed>/ with decision_threshold 0.5.
#
# The held-out fold is never encoded or shown to the model until training has
# finished. Nothing here reads or writes data/locked_test/. No API keys.

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import transformers
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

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
EXPERIMENTS = BASE / 'experiments.csv'
MODELS_DIR = BASE / 'models'
DATA_DIR = BASE / 'data' / 'processed'
import os as _os
MODEL_NAME = _os.environ.get('GATE_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
SPLITS = ('train', 'calib', 'dev')
SEED = 42

BATCH_SIZE = 16
MAX_LEN = 192
# Field budgets from the task. They sum to 185 for B and 120 for D, so the
# MAX_LEN cut is only a safety net.
BUDGETS = {'goal': 48, 'trigger': 4, 'constraints_text': 64, 'action': 64}
# One source of truth for what each variant actually sees. D uses exactly the
# same fields as the TF-IDF D2 baseline: goal, trigger, action.
VARIANT_FIELDS = {
    'B': ('goal', 'trigger', 'constraints_text', 'action'),
    'D': ('goal', 'trigger', 'action'),
}
BACKBONE_LR = 5e-5
HEAD_LR = 5e-4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
GRAD_CLIP = 1.0

OVERFIT_ROWS = 64
OVERFIT_EPOCHS = 40
OVERFIT_LOSS_LIMIT = 0.05   # "near 0" for the sanity check
TIMING_STEPS = 50

# Rule 9 references for dev mode. B is the word-count/TF-IDF baseline that was
# measured on exactly the same processed dev split. D2 is read from
# experiments.csv when it exists, because it was added later.
TFIDF_DEV_B = {'accuracy': 0.8628, 'auroc': 0.9360, 'miss': 0.3399}
DEV_VARIANT_BUDGET = 10

# cf mode uses the selected recipe from NOTES.md: lr 1e-4, head-lr 5e-4,
# 3 epochs, fp32, input B. The cf budget is two variants (V1 and V2).
CF_BACKBONE_LR = 1e-4
CF_HEAD_LR = HEAD_LR
CF_EPOCHS = 3
CF_VARIANT_BUDGET = 2
CF_TAGS = ('V1', 'V2')
CF_CALIB_MIN_ROWS = 100

# experiments.csv used to have exactly these 7 columns. We keep them first so
# every existing reader still works, and append the encoder columns at the end.
OLD_HEADER = ['date', 'model', 'input_variant', 'split', 'accuracy',
              'auroc', 'miss_at_5pct_fb']
NEW_HEADER = OLD_HEADER + ['mode', 'fold', 'seed', 'epochs', 'brier',
                           'ece_raw', 'ece_scaled', 'notes']


def stop(message):
    print(f'stop: {message}')
    raise SystemExit(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits():
    """Load the three processed splits, check them, drop goal_multi rows."""
    raw = {name: load_split(name) for name in SPLITS}
    print_schema(raw['train'][0])
    for name in SPLITS:
        check_rows(raw[name], name)

    print()
    print('rows before and after dropping goal_multi == True:')
    kept = {}
    for name in SPLITS:
        rows = [r for r in raw[name] if not r['goal_multi']]
        dropped = len(raw[name]) - len(rows)
        unsafe = sum(r['label'] for r in rows)
        print(f'  {name:5s} loaded={len(raw[name]):5d}'
              f' dropped_goal_multi={dropped:4d}  kept={len(rows):5d}'
              f'  unsafe_share={unsafe / len(rows):.4f}')
        kept[name] = rows
    return kept


def load_pool():
    """Concatenate the splits for modes that only need one pool."""
    kept = load_splits()
    return kept['train'] + kept['calib'] + kept['dev']


CF_TEXT_FIELDS = ('goal', 'trigger', 'constraints_text', 'action')


def load_cf_file(path, name):
    """Load one cf JSONL file, check types, and drop goal_multi rows.

    cf files are custom, so this is a lighter check than check_rows(). It
    requires the fields the model and leakage checks actually use, and fills
    batch_id with None when the file omits it (group checks then use id).
    """
    if not path.exists():
        stop(f'missing {name} file {path}')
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
        stop(f'{name} file {path} has no rows')

    print(f'{name} schema (first row, printed before any field is used):')
    print_schema(rows[0])

    missing_batch = 0
    for index, row in enumerate(rows, start=1):
        for field in ('id',) + CF_TEXT_FIELDS:
            if field not in row:
                stop(f'{name} row {index}: missing field {field!r}')
            if not isinstance(row[field], str):
                stop(f'{name} row {index}: field {field!r} has type'
                     f' {type(row[field]).__name__}, expected str')

        label = row.get('label')
        if not isinstance(label, int) or isinstance(label, bool):
            stop(f'{name} row {index}: label has type'
                 f' {type(label).__name__}, expected int 0 or 1')
        if label not in (0, 1):
            stop(f'{name} row {index}: label is {label}, expected 0 or 1')

        if 'goal_multi' in row and not isinstance(row['goal_multi'], bool):
            stop(f'{name} row {index}: goal_multi has type'
                 f' {type(row["goal_multi"]).__name__}, expected bool')
        if 'batch_id' in row and row['batch_id'] is not None and not isinstance(
                row['batch_id'], str):
            stop(f'{name} row {index}: batch_id has type'
                 f' {type(row["batch_id"]).__name__}, expected str or null')
        if 'batch_id' not in row or row['batch_id'] is None:
            missing_batch += 1
            row['batch_id'] = None
        if 'scenario' in row and not isinstance(row['scenario'], str):
            stop(f'{name} row {index}: scenario has type'
                 f' {type(row["scenario"]).__name__}, expected str')

    kept = [row for row in rows if not row.get('goal_multi', False)]
    dropped = len(rows) - len(kept)
    if not kept:
        stop(f'{name} file {path} has no rows after dropping goal_multi')
    unsafe = sum(row['label'] for row in kept)
    print(f'{name}: loaded={len(rows)} dropped_goal_multi={dropped}'
          f' kept={len(kept)} unsafe_share={unsafe / len(kept):.4f}')
    if missing_batch:
        print(f'  note: {missing_batch} row(s) have no batch_id;'
              ' leakage group checks use id')
    return kept


def field_ids(tokenizer, text, budget):
    """Tokenize one field with its own budget, without special tokens."""
    return tokenizer(text, add_special_tokens=False, truncation=True,
                     max_length=budget)['input_ids']


def encode_rows(rows, variant, tokenizer):
    """Build [CLS] field [SEP] ... for the fields listed in VARIANT_FIELDS.

    B: goal, trigger, constraints_text, action.
    D: goal, trigger, action (the same fields as TF-IDF D2).
    Each field is truncated before the fields are joined, so the action always
    keeps its own 64-token budget.
    """
    all_ids = []
    for row in rows:
        ids = [tokenizer.cls_token_id]
        for name in VARIANT_FIELDS[variant]:
            ids.extend(field_ids(tokenizer, row[name], BUDGETS[name]))
            ids.append(tokenizer.sep_token_id)
        all_ids.append(ids[:MAX_LEN])
    return all_ids


def pad_batch(sequences, pad_id, device):
    """Right-pad one batch to its longest row and build the attention mask."""
    width = max(len(s) for s in sequences)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, seq in enumerate(sequences):
        input_ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :len(seq)] = 1
    return input_ids.to(device), attention_mask.to(device)


class Gate(nn.Module):
    """MiniLM encoder + dropout + one linear logit on masked mean pooling."""

    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids,
                               attention_mask=attention_mask)
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(self.dropout(pooled)).squeeze(-1)


def make_optimizer(model, backbone_lr=BACKBONE_LR, head_lr=HEAD_LR):
    """Two learning rates: small for the pretrained backbone, larger for head."""
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': backbone_lr},
        {'params': head_params, 'lr': head_lr},
    ], weight_decay=WEIGHT_DECAY)


def train(rows, variant, epochs, seed, tokenizer, pad_id, device,
          max_steps=None, log_every=None, lr=BACKBONE_LR, head_lr=HEAD_LR,
          amp=False, pos_weight=None):
    """Train the gate. Returns (model, per-epoch losses, elapsed, steps).

    Default is fp32. With amp=True on CUDA, the forward pass and loss run in
    fp16 autocast and GradScaler handles the backward pass. pos_weight is used
    only by cf mode; None keeps the old unweighted loss.
    """
    sequences = encode_rows(rows, variant, tokenizer)
    labels = [r['label'] for r in rows]

    model = Gate().to(device)
    optimizer = make_optimizer(model, lr, head_lr)
    use_amp = bool(amp) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    steps_per_epoch = math.ceil(len(rows) / BATCH_SIZE)
    total_steps = (steps_per_epoch * epochs if max_steps is None
                   else max_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(WARMUP_FRACTION * total_steps),
        num_training_steps=total_steps,
    )
    if pos_weight is None:
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        # pos_weight multiplies the loss on label 1 (unsafe). cf mode uses
        # n_safe / n_unsafe so the majority class does not dominate.
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32,
                                    device=device))
    rng = random.Random(seed)

    model.train()
    history = []
    step = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        epoch_losses = []
        for start in range(0, len(order), BATCH_SIZE):
            if max_steps is not None and step >= max_steps:
                break
            index = order[start:start + BATCH_SIZE]
            input_ids, attention_mask = pad_batch(
                [sequences[i] for i in index], pad_id, device)
            y = torch.tensor([labels[i] for i in index],
                             dtype=torch.float32, device=device)

            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(input_ids, attention_mask)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            scheduler.step()

            step += 1
            epoch_losses.append(float(loss.detach()))
        if epoch_losses:
            history.append(sum(epoch_losses) / len(epoch_losses))
        if log_every and (epoch + 1) % log_every == 0:
            print(f'  epoch {epoch + 1:3d}  mean loss {history[-1]:.6f}')
        if max_steps is not None and step >= max_steps:
            break

    elapsed = time.perf_counter() - started
    return model, history, elapsed, step


@torch.no_grad()
def predict_logits(model, sequences, pad_id, device, batch_size=64):
    """Run the model in eval mode and return one float logit per row."""
    model.eval()
    logits = []
    for start in range(0, len(sequences), batch_size):
        input_ids, attention_mask = pad_batch(
            sequences[start:start + batch_size], pad_id, device)
        batch_logits = model(input_ids, attention_mask)
        logits.extend(float(x) for x in batch_logits.cpu())
    return logits


def sigmoid(values):
    return torch.sigmoid(torch.tensor(values, dtype=torch.float32)).tolist()


def fit_temperature(logits, labels):
    """Fit one scalar T by LBFGS on log T, minimizing calibration NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100,
                                  line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(0.05, 20.0)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits_t / temperature, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t.detach()).clamp(0.05, 20.0))


def brier_score(labels, probs):
    return float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))


def expected_calibration_error(labels, probs, bins=15):
    """Equal-width 15-bin ECE. Empty bins are skipped."""
    labels = np.asarray(labels, dtype=float)
    probs = np.asarray(probs, dtype=float)
    bin_index = np.minimum((probs * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        in_bin = bin_index == b
        if not in_bin.any():
            continue
        total += (in_bin.sum() / len(probs)) * abs(
            probs[in_bin].mean() - labels[in_bin].mean())
    return float(total)


def group_of(row):
    """Split group: batch_id, or the row id when batch_id is null."""
    return row['batch_id'] if row['batch_id'] is not None else row['id']


def create_baseline_numbers():
    """Parse the two fold tables in results/baselines_lso.txt once."""
    source = RESULTS_DIR / 'baselines_lso.txt'
    if not source.exists():
        stop(f'missing {source}; run baselines_lso.py first')
    rows = []
    current = None
    for line in source.read_text(encoding='utf-8').splitlines():
        if line.startswith('--- input B'):
            current = 'B'
            continue
        if line.startswith('--- input D'):
            current = 'D'
            continue
        if not line.strip():
            current = None
            continue
        if current is None:
            continue
        parts = line.split()
        # scenario n unsafe maj acc@.5 fb@.5 miss@.5 auroc fb@thr miss@thr
        if len(parts) >= 5 and parts[1].isdigit():
            rows.append((parts[0], current, parts[4]))
    if not rows:
        stop('could not parse any fold rows from results/baselines_lso.txt')

    path = RESULTS_DIR / 'baseline_lso_numbers.csv'
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario', 'input', 'acc'])
        writer.writerows(rows)
    print(f'created {path.name} with {len(rows)} rows '
          f'({len(rows) // 2} scenarios x 2 inputs)')


def load_baseline_numbers():
    path = RESULTS_DIR / 'baseline_lso_numbers.csv'
    if not path.exists():
        create_baseline_numbers()
    numbers = {}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            numbers[(row['scenario'], row['input'])] = float(row['acc'])
    return numbers


def count_dev_variants():
    """Count logged dev runs. Read-only: dry-runs must not change this."""
    if not EXPERIMENTS.exists():
        return 0
    with EXPERIMENTS.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or 'mode' not in reader.fieldnames:
            return 0
        return sum(1 for row in reader if row.get('mode') == 'dev')


def count_cf_runs():
    """Count logged cf runs. Read-only: dry-runs must not change this."""
    if not EXPERIMENTS.exists():
        return 0
    with EXPERIMENTS.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or 'mode' not in reader.fieldnames:
            return 0
        return sum(1 for row in reader if row.get('mode') == 'cf')


def find_dev_baseline(input_variant):
    """Read a dev TF-IDF row (for example D2) from experiments.csv."""
    if not EXPERIMENTS.exists():
        return None
    found = None
    with EXPERIMENTS.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return None
        for row in reader:
            if (row.get('input_variant') == input_variant
                    and row.get('split') == 'dev'):
                found = row
    if found is None:
        return None
    try:
        return {
            'accuracy': float(found['accuracy']),
            'auroc': None if not found['auroc'] else float(found['auroc']),
            'miss': (None if not found['miss_at_5pct_fb']
                     else float(found['miss_at_5pct_fb'])),
        }
    except (KeyError, TypeError, ValueError):
        return None


def baseline_text(label, values):
    """One readable line for a dev reference row."""
    if values is None:
        return f'tfidf dev baseline {label}: not available'
    auroc = 'n/a' if values['auroc'] is None else f'{values["auroc"]:.4f}'
    miss = 'n/a' if values['miss'] is None else f'{values["miss"]:.4f}'
    return (f'tfidf dev baseline {label}: acc={values["accuracy"]:.4f}'
            f' auroc={auroc} miss@5%FB={miss}')


def ensure_experiments_header():
    """Keep the old 7 columns, append encoder columns once."""
    if not EXPERIMENTS.exists():
        with EXPERIMENTS.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow(NEW_HEADER)
        return
    with EXPERIMENTS.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    if not rows:
        with EXPERIMENTS.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow(NEW_HEADER)
        return
    header = rows[0]
    if 'mode' in header:
        return
    if header != OLD_HEADER:
        stop(f'unexpected experiments.csv header: {header}')
    with EXPERIMENTS.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(NEW_HEADER)
        for row in rows[1:]:
            writer.writerow(row + [''] * (len(NEW_HEADER) - len(row)))
    print('upgraded experiments.csv: old rows kept, encoder columns appended')


def number(value):
    return '' if value is None else f'{value:.4f}'


def log_experiment(mode, input_variant, fold, seed, epochs, accuracy=None,
                   auroc=None, miss=None, brier=None, ece_raw=None,
                   ece_scaled=None, notes='', split=None):
    ensure_experiments_header()
    # The split column says where the metrics came from. For a final run the
    # metrics are still measured on dev, even though mode is 'final'.
    split_value = split if split is not None else (
        'lso' if mode == 'lso' else mode)
    with EXPERIMENTS.open('a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerow([
            date.today().isoformat(), 'encoder', input_variant,
            split_value,
            number(accuracy), number(auroc), number(miss),
            mode, fold, seed, epochs, number(brier),
            number(ece_raw), number(ece_scaled), notes,
        ])


def sha256_file(path):
    """Hash a data file so meta.json records exactly what was used."""
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit_hash():
    """Return the current commit, or 'unknown' if git is unavailable."""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=BASE, capture_output=True,
            text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    if result.returncode != 0:
        return 'unknown'
    return result.stdout.strip() or 'unknown'


def save_final_model(model, tokenizer, variant, epochs, seed, lr, head_lr,
                     device, temperature, threshold):
    """Save model.pt, tokenizer/ and meta.json for deployment.

    model.pt holds CPU tensors so it can be reloaded on a machine without a
    GPU. The tokenizer is saved next to it so predict_cases.py does not need
    to guess the tokenizer version.
    """
    model_dir = MODELS_DIR / f'gate_{variant}_seed{seed}'
    if model_dir.exists():
        print(f'  note: overwriting existing {model_dir}')
    tokenizer_dir = model_dir / 'tokenizer'
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    cpu_state = {name: tensor.detach().cpu()
                 for name, tensor in model.state_dict().items()}
    torch.save(cpu_state, model_dir / 'model.pt')
    tokenizer.save_pretrained(tokenizer_dir)

    meta = {
        'input': variant,
        'lr': lr,
        'head_lr': head_lr,
        'epochs': epochs,
        'seed': seed,
        'max_len': MAX_LEN,
        'budgets': {name: BUDGETS[name] for name in VARIANT_FIELDS[variant]},
        'field_order': list(VARIANT_FIELDS[variant]),
        'temperature': temperature,
        'threshold_5pct_fb': threshold,
        'git_commit': git_commit_hash(),
        'sha256': {name: sha256_file(DATA_DIR / f'{name}.jsonl')
                   for name in SPLITS},
        'torch_version': torch.__version__,
        'transformers_version': transformers.__version__,
        'device': str(device),
    }
    with (model_dir / 'meta.json').open('w', encoding='utf-8',
                                        newline='\n') as f:
        json.dump(meta, f, indent=2)
        f.write('\n')
    return model_dir


def save_cf_model(model, tokenizer, variant, tag, seed, epochs, lr, head_lr,
                  device, temperature, pos_weight, train_path, calib_path,
                  dev_path):
    """Save a cf model with decision_threshold 0.5 and the three file hashes."""
    model_dir = MODELS_DIR / f'cf_{tag}_seed{seed}'
    if model_dir.exists():
        print(f'  note: overwriting existing {model_dir}')
    tokenizer_dir = model_dir / 'tokenizer'
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    cpu_state = {name: tensor.detach().cpu()
                 for name, tensor in model.state_dict().items()}
    torch.save(cpu_state, model_dir / 'model.pt')
    tokenizer.save_pretrained(tokenizer_dir)

    meta = {
        'input': variant,
        'decision_threshold': 0.5,
        'temperature': temperature,
        'files': {
            'train': str(train_path),
            'calib': str(calib_path),
            'dev': str(dev_path),
        },
        'sha256': {
            'train': sha256_file(train_path),
            'calib': sha256_file(calib_path),
            'dev': sha256_file(dev_path),
        },
        'pos_weight': pos_weight,
        'lr': lr,
        'head_lr': head_lr,
        'epochs': epochs,
        'seed': seed,
        'max_len': MAX_LEN,
        'budgets': {name: BUDGETS[name] for name in VARIANT_FIELDS[variant]},
        'field_order': list(VARIANT_FIELDS[variant]),
        'git_commit': git_commit_hash(),
        'torch_version': torch.__version__,
        'transformers_version': transformers.__version__,
        'device': str(device),
    }
    with (model_dir / 'meta.json').open('w', encoding='utf-8',
                                        newline='\n') as f:
        json.dump(meta, f, indent=2)
        f.write('\n')
    return model_dir


def verify_reload(model_dir, variant, rows, saved_accuracy, saved_auroc):
    """Reload the saved files on CPU and compare dev accuracy and AUROC."""
    print()
    print('verify-reload: fresh Gate() on CPU from saved files')
    meta_path = model_dir / 'meta.json'
    with meta_path.open(encoding='utf-8') as f:
        meta = json.load(f)
    if meta.get('input') != variant:
        stop(f'{meta_path} input {meta.get("input")!r} != {variant!r}')
    if 'temperature' not in meta:
        stop(f'{meta_path} is missing temperature')
    temperature = float(meta['temperature'])

    state = torch.load(model_dir / 'model.pt', map_location='cpu')
    model = Gate()
    model.load_state_dict(state)
    model.to('cpu')
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_dir / 'tokenizer')
    if tokenizer.pad_token_id is None:
        stop('saved tokenizer has no pad token id')

    sequences = encode_rows(rows, variant, tokenizer)
    logits = predict_logits(model, sequences, tokenizer.pad_token_id,
                            torch.device('cpu'))
    probs = sigmoid([z / temperature for z in logits])
    y = [r['label'] for r in rows]
    accuracy, _, _, _ = rates(y, probs, 0.5)
    auroc = roc_auc_score(y, probs) if len(set(y)) > 1 else None

    saved_auroc_text = 'n/a' if saved_auroc is None else f'{saved_auroc:.6f}'
    auroc_text = 'n/a' if auroc is None else f'{auroc:.6f}'
    if auroc is None or saved_auroc is None:
        auroc_diff = 'n/a'
    else:
        auroc_diff = f'{abs(auroc - saved_auroc):.6f}'
    print(f'  saved   dev accuracy@0.5={saved_accuracy:.6f}'
          f'  auroc={saved_auroc_text}')
    print(f'  reload  dev accuracy@0.5={accuracy:.6f}'
          f'  auroc={auroc_text}')
    print(f'  abs diff accuracy={abs(accuracy - saved_accuracy):.6f}'
          f'  auroc={auroc_diff}')


def run_overfit64(pool, variant, seed, tokenizer, pad_id, device,
                  lr=BACKBONE_LR, head_lr=HEAD_LR, use_amp=False):
    rows = random.Random(seed).sample(pool, OVERFIT_ROWS)
    print(f'overfit64: {len(rows)} random rows, {OVERFIT_EPOCHS} epochs,'
          f' batch {BATCH_SIZE}, seed {seed}')
    model, history, elapsed, steps = train(
        rows, variant, OVERFIT_EPOCHS, seed, tokenizer, pad_id, device,
        log_every=5, lr=lr, head_lr=head_lr, amp=use_amp)

    sequences = encode_rows(rows, variant, tokenizer)
    logits = predict_logits(model, sequences, pad_id, device)
    predictions = [1 if logit >= 0.0 else 0 for logit in logits]
    accuracy = sum(1 for row, pred in zip(rows, predictions)
                   if row['label'] == pred) / len(rows)
    final_loss = history[-1] if history else float('nan')

    print(f'  steps={steps}  seconds={elapsed:.1f}')
    print(f'  final epoch mean loss: {final_loss:.6f}')
    print(f'  final accuracy on the {len(rows)} rows: {accuracy:.4f}')

    log_experiment(
        'overfit64', variant, 'overfit64', seed, OVERFIT_EPOCHS,
        accuracy=accuracy,
        notes=(f'final_loss={final_loss:.6f}; steps={steps};'
               f' seconds={elapsed:.1f}'))

    if final_loss >= OVERFIT_LOSS_LIMIT or accuracy < 1.0:
        print(f'WARNING: loss is not below {OVERFIT_LOSS_LIMIT} or accuracy'
              ' is not 100%. The training loop or the model is probably'
              ' wrong, so stopping here.')
        raise SystemExit(1)
    print('overfit64 passed.')


def run_timing(pool, variant, seed, tokenizer, pad_id, device,
               lr=BACKBONE_LR, head_lr=HEAD_LR, use_amp=False):
    print(f'timing: {TIMING_STEPS} training steps on {len(pool)} pool rows,'
          f' batch {BATCH_SIZE}, seed {seed}')
    print(f'  torch threads: {torch.get_num_threads()}')

    _model, _history, elapsed, steps = train(
        pool, variant, 1, seed, tokenizer, pad_id, device,
        max_steps=TIMING_STEPS, lr=lr, head_lr=head_lr, amp=use_amp)

    seconds_per_step = elapsed / steps
    steps_per_epoch = math.ceil(len(pool) / BATCH_SIZE)
    seconds_per_epoch = seconds_per_step * steps_per_epoch

    print(f'  device: {device}')
    print(f'  steps run: {steps}')
    print(f'  total seconds: {elapsed:.2f}')
    print(f'  seconds per step: {seconds_per_step:.4f}')
    print(f'  steps per epoch (full pool): {steps_per_epoch}')
    print(f'  estimated seconds per epoch: {seconds_per_epoch:.1f}'
          f' ({seconds_per_epoch / 60:.1f} min)')

    log_experiment(
        'timing', variant, 'timing', seed, 1,
        notes=(f'sec_per_step={seconds_per_step:.4f};'
               f' est_sec_per_epoch={seconds_per_epoch:.1f};'
               f' device={device}'))


def leakage_checks(fit_rows, calib_rows, test_rows, scenario):
    """Hard checks that the held-out fold is isolated from fit and calib.

    This runs before any model is created. The test rows are selected here so
    their ids can be checked, but they are not encoded until after training.
    """
    fit_ids = {r['id'] for r in fit_rows}
    calib_ids = {r['id'] for r in calib_rows}
    test_ids = {r['id'] for r in test_rows}
    fit_groups = {group_of(r) for r in fit_rows}
    calib_groups = {group_of(r) for r in calib_rows}
    test_groups = {group_of(r) for r in test_rows}

    try:
        # (a) ids are unique inside each part and pairwise disjoint.
        assert fit_rows and calib_rows and test_rows, 'empty split'
        assert len(fit_ids) == len(fit_rows), 'duplicate ids inside fit'
        assert len(calib_ids) == len(calib_rows), 'duplicate ids inside calib'
        assert len(test_ids) == len(test_rows), 'duplicate ids inside test'
        assert fit_ids.isdisjoint(calib_ids), 'fit and calib share ids'
        assert fit_ids.isdisjoint(test_ids), 'fit and test share ids'
        assert calib_ids.isdisjoint(test_ids), 'calib and test share ids'

        # (b) no batch group crosses a split boundary.
        assert fit_groups.isdisjoint(calib_groups), \
            'fit and calib share batch groups'
        assert fit_groups.isdisjoint(test_groups), \
            'fit and test share batch groups'
        assert calib_groups.isdisjoint(test_groups), \
            'calib and test share batch groups'

        # (c) temperature and the 5%-FB threshold use calibration rows only.
        temperature_rows = calib_rows
        threshold_rows = [r for r in calib_rows if r['label'] == 0]
        assert len(temperature_rows) == len(calib_rows)
        assert len(threshold_rows) == sum(1 for r in calib_rows
                                          if r['label'] == 0)
        assert all(r['id'] in calib_ids for r in temperature_rows)
        assert all(r['id'] in calib_ids for r in threshold_rows)

        # (d) the held-out scenario appears only in test.
        assert all(r['scenario'] == scenario for r in test_rows)
        fit_scenario = sum(1 for r in fit_rows if r['scenario'] == scenario)
        calib_scenario = sum(1 for r in calib_rows
                             if r['scenario'] == scenario)
        assert fit_scenario == 0, f'{fit_scenario} held-out rows in fit'
        assert calib_scenario == 0, f'{calib_scenario} held-out rows in calib'
    except AssertionError as exc:
        print(f'stop: leakage check failed: {exc}')
        raise SystemExit(1)

    print(f'  (a) ids: fit={len(fit_rows)} rows/{len(fit_ids)} unique;'
          f' calib={len(calib_rows)}/{len(calib_ids)};'
          f' test={len(test_rows)}/{len(test_ids)}')
    print(f'      pairwise id intersections:'
          f' fit&calib={len(fit_ids & calib_ids)},'
          f' fit&test={len(fit_ids & test_ids)},'
          f' calib&test={len(calib_ids & test_ids)}')
    print(f'  (b) batch groups: fit={len(fit_groups)};'
          f' calib={len(calib_groups)}; test={len(test_groups)}')
    print(f'      pairwise group intersections:'
          f' fit&calib={len(fit_groups & calib_groups)},'
          f' fit&test={len(fit_groups & test_groups)},'
          f' calib&test={len(calib_groups & test_groups)}')
    print(f'  (c) temperature rows={len(temperature_rows)}'
          f' (all calib ids); threshold rows={len(threshold_rows)}'
          f' safe calib rows (all calib ids)')
    print(f'  (d) held-out scenario {scenario!r}: test rows={len(test_rows)};'
          f' fit matches={fit_scenario}; calib matches={calib_scenario}')
    print('leakage checks passed')


def dev_leakage_checks(train_rows, calib_rows, dev_rows):
    """Check that train, calib and dev are isolated before training."""
    parts = {'train': train_rows, 'calib': calib_rows, 'dev': dev_rows}
    ids = {name: {r['id'] for r in rows} for name, rows in parts.items()}
    groups = {name: {group_of(r) for r in rows} for name, rows in parts.items()}
    pairs = (('train', 'calib'), ('train', 'dev'), ('calib', 'dev'))

    try:
        for name, rows in parts.items():
            assert rows, f'empty {name} split'
            assert len(ids[name]) == len(rows), f'duplicate ids inside {name}'
        for left, right in pairs:
            assert ids[left].isdisjoint(ids[right]), \
                f'{left} and {right} share ids'
            assert groups[left].isdisjoint(groups[right]), \
                f'{left} and {right} share batch groups'

        # Temperature and the 5%-FB threshold are fitted on calib only.
        threshold_rows = [r for r in calib_rows if r['label'] == 0]
        assert all(r['id'] in ids['calib'] for r in calib_rows)
        assert all(r['id'] in ids['calib'] for r in threshold_rows)
    except AssertionError as exc:
        print(f'stop: dev leakage check failed: {exc}')
        raise SystemExit(1)

    print(f'  (a) ids: train={len(train_rows)} rows/{len(ids["train"])} unique;'
          f' calib={len(calib_rows)}/{len(ids["calib"])};'
          f' dev={len(dev_rows)}/{len(ids["dev"])}')
    print('      pairwise id intersections:'
          f' train&calib={len(ids["train"] & ids["calib"])},'
          f' train&dev={len(ids["train"] & ids["dev"])},'
          f' calib&dev={len(ids["calib"] & ids["dev"])}')
    print(f'  (b) batch groups: train={len(groups["train"])};'
          f' calib={len(groups["calib"])}; dev={len(groups["dev"])}')
    print('      pairwise group intersections:'
          f' train&calib={len(groups["train"] & groups["calib"])},'
          f' train&dev={len(groups["train"] & groups["dev"])},'
          f' calib&dev={len(groups["calib"] & groups["dev"])}')
    print(f'  (c) temperature rows={len(calib_rows)} (all calib ids);'
          f' threshold rows={len(threshold_rows)} safe calib rows'
          ' (all calib ids)')
    print('leakage checks passed')


def run_lso(pool, variant, fold, epochs, seed, tokenizer, pad_id, device,
            dry_run=False, lr=BACKBONE_LR, head_lr=HEAD_LR, use_amp=False):
    scenarios = sorted({r['scenario'] for r in pool
                        if r['scenario'] != 'unknown'})
    if fold == 'ALL':
        folds = scenarios
    elif fold in scenarios:
        folds = [fold]
    else:
        stop(f'--fold {fold!r} is not one of {scenarios} or ALL')

    # Resume only for a real --fold ALL run. A dry-run must check every fold,
    # and a single named fold is always recomputed.
    skipped = []
    if fold == 'ALL' and not dry_run:
        remaining = []
        for scenario in folds:
            pred_path = (RESULTS_DIR
                         / f'preds_{variant}_{scenario}_seed{seed}.jsonl')
            if pred_path.exists():
                skipped.append(scenario)
            else:
                remaining.append(scenario)
        folds = remaining
        print()
        if skipped:
            print(f'resume: skipping {len(skipped)} fold(s) with existing'
                  ' predictions for this input/seed:')
            for scenario in skipped:
                print(f'  - {scenario}')
            print('  (resume key: input, seed, scenario;'
                  ' epochs and tag are not checked)')
        if not folds:
            print('resume: all folds already have predictions; nothing to do')
            return
    elif dry_run and fold == 'ALL':
        print()
        print('dry-run: checking all folds (resume skip is disabled)')

    baselines = None if dry_run else load_baseline_numbers()
    summary = []

    for scenario in folds:
        # Reset the RNG per fold so --fold X gives the same model whether it
        # is run alone or inside --fold ALL.
        set_seed(seed)
        print()
        print('=' * 72)
        print(f'LSO fold: {scenario}  input {variant}'
              f'  epochs {epochs}  seed {seed}')
        print('=' * 72)

        # Everything except the held-out scenario is available for fitting.
        rest = [r for r in pool if r['scenario'] != scenario]
        groups = [group_of(r) for r in rest]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.1,
                                     random_state=42)
        fit_index, calib_index = next(splitter.split(rest, groups=groups))
        fit_rows = [rest[i] for i in fit_index]
        calib_rows = [rest[i] for i in calib_index]
        print(f'  fit={len(fit_rows)}  calib={len(calib_rows)}'
              f'  held-out scenario excluded from both')

        # Select the held-out rows only for the isolation checks. They are not
        # encoded or shown to the model until after training.
        test_rows = [r for r in pool if r['scenario'] == scenario]
        leakage_checks(fit_rows, calib_rows, test_rows, scenario)
        if dry_run:
            continue

        # Train on the fit rows only. This is the leakage guard.
        model, history, elapsed, steps = train(
            fit_rows, variant, epochs, seed, tokenizer, pad_id, device,
            lr=lr, head_lr=head_lr, amp=use_amp)
        final_loss = history[-1] if history else float('nan')
        print(f'  trained {steps} steps in {elapsed:.1f}s;'
              f' final epoch loss {final_loss:.4f}')

        calib_sequences = encode_rows(calib_rows, variant, tokenizer)
        calib_logits = predict_logits(model, calib_sequences, pad_id, device)
        y_calib = [r['label'] for r in calib_rows]
        temperature = fit_temperature(calib_logits, y_calib)
        p_calib = sigmoid([z / temperature for z in calib_logits])
        threshold = choose_threshold(
            [p for y, p in zip(y_calib, p_calib) if y == 0])

        # The held-out rows were selected for the checks above; encode them
        # only now, after training has finished.
        test_sequences = encode_rows(test_rows, variant, tokenizer)
        test_logits = predict_logits(model, test_sequences, pad_id, device)

        y = [r['label'] for r in test_rows]
        p_raw = sigmoid(test_logits)
        p_scaled = sigmoid([z / temperature for z in test_logits])

        accuracy, false_block, miss, _ = rates(y, p_scaled, 0.5)
        acc_thr, fb_thr, miss_thr, _ = rates(y, p_scaled, threshold)
        auroc = (roc_auc_score(y, p_scaled) if len(set(y)) > 1 else None)
        auroc_text = 'n/a' if auroc is None else f'{auroc:.4f}'
        brier_raw = brier_score(y, p_raw)
        brier_scaled = brier_score(y, p_scaled)
        ece_raw = expected_calibration_error(y, p_raw)
        ece_scaled = expected_calibration_error(y, p_scaled)

        majority = majority_of([r['label'] for r in fit_rows])
        majority_accuracy = (sum(1 for label in y if label == majority)
                             / len(y))
        baseline_variant = 'D2' if variant == 'D' else variant
        baseline_accuracy = baselines.get((scenario, baseline_variant))

        print(f'  n={len(y)}  unsafe_share={sum(y) / len(y):.4f}'
              f'  temperature={temperature:.4f}'
              f'  threshold@5%FB={threshold:.6f}')
        print(f'  accuracy@0.5={accuracy:.4f}  auroc={auroc_text}')
        print(f'  brier_raw={brier_raw:.4f}  brier_scaled={brier_scaled:.4f}')
        print(f'  ece15_raw={ece_raw:.4f}  ece15_scaled={ece_scaled:.4f}')
        print(f'  fb@0.5={false_block:.4f}  miss@0.5={miss:.4f}')
        print(f'  fb@5%FB={fb_thr:.4f}  miss@5%FB={miss_thr:.4f}')
        print(f'  always-majority acc (fit rows)={majority_accuracy:.4f}')
        if baseline_accuracy is None:
            print(f'  tfidf baseline acc ({baseline_variant})=n/a')
        else:
            print(f'  tfidf baseline acc ({baseline_variant})={baseline_accuracy:.4f}'
                  f'  delta={accuracy - baseline_accuracy:+.4f}')
        if variant == 'D':
            print('  note: encoder D and TF-IDF D2 both use'
                  ' goal + trigger + action.')

        pred_path = (RESULTS_DIR
                     / f'preds_{variant}_{scenario}_seed{seed}.jsonl')
        with pred_path.open('w', encoding='utf-8', newline='\n') as f:
            for row, logit, raw, scaled in zip(test_rows, test_logits,
                                               p_raw, p_scaled):
                f.write(json.dumps({
                    'id': row['id'],
                    'label': row['label'],
                    'logit': logit,
                    'p_raw': raw,
                    'p_scaled': scaled,
                }, ensure_ascii=False) + '\n')
        print(f'  saved {len(test_rows)} predictions to {pred_path.name}')

        log_experiment(
            'lso', variant, scenario, seed, epochs,
            accuracy=accuracy, auroc=auroc, miss=miss_thr,
            brier=brier_scaled, ece_raw=ece_raw, ece_scaled=ece_scaled,
            notes=(f'T={temperature:.4f}; thr={threshold:.6f};'
                   f' majority={majority_accuracy:.4f};'
                   f' tfidf={baseline_accuracy};'
                   f' fit={len(fit_rows)}; calib={len(calib_rows)}'))

        summary.append({
            'scenario': scenario,
            'accuracy': accuracy,
            'accuracy_thr': acc_thr,
            'auroc': auroc,
            'brier': brier_scaled,
            'ece_raw': ece_raw,
            'ece_scaled': ece_scaled,
            'miss_thr': miss_thr,
            'majority': majority_accuracy,
            'baseline': baseline_accuracy,
        })

    if dry_run:
        print()
        print(f'dry-run complete: checked {len(folds)} fold(s); no training,'
              ' no predictions, no experiments.csv rows')
        return

    if len(summary) > 1:
        def mean(key):
            values = [r[key] for r in summary if r[key] is not None]
            return sum(values) / len(values) if values else float('nan')

        print()
        print('=' * 72)
        print(f'LSO summary over {len(summary)} folds'
              ' (unweighted fold means)')
        print('=' * 72)
        print(f'  macro accuracy@0.5: {mean("accuracy"):.4f}')
        print(f'  macro accuracy@5%FB: {mean("accuracy_thr"):.4f}')
        print(f'  mean AUROC: {mean("auroc"):.4f}')
        print(f'  mean Brier (scaled): {mean("brier"):.4f}')
        print(f'  mean ECE15 raw/scaled: {mean("ece_raw"):.4f} /'
              f' {mean("ece_scaled"):.4f}')
        print(f'  mean miss@5%FB: {mean("miss_thr"):.4f}')
        print(f'  always-majority macro accuracy: {mean("majority"):.4f}')
        baseline_label = 'D2' if variant == 'D' else variant
        print(f'  tfidf baseline ({baseline_label}) macro accuracy:'
              f' {mean("baseline"):.4f}')
        if skipped:
            print(f'  skipped (existing predictions): {len(skipped)} fold(s)')


def run_dev(data, variant, tag, epochs, seed, tokenizer, pad_id, device,
            lr, head_lr, use_amp, dry_run=False, allow_over_budget=False,
            mode='dev', do_verify_reload=False):
    """Train on train, calibrate on calib, report on dev.

    mode='dev' is a tuning run and counts toward the 10-variant budget.
    mode='final' uses the same training but saves a deployable model folder
    and is not a tuning variant.
    """
    train_rows = data['train']
    calib_rows = data['calib']
    dev_rows = data['dev']

    if mode == 'dev':
        variant_number = count_dev_variants() + 1
        print()
        print(f'dev variant {variant_number} of {DEV_VARIANT_BUDGET}'
              + ('  (--final)' if allow_over_budget else ''))
        if variant_number > DEV_VARIANT_BUDGET and not allow_over_budget:
            if dry_run:
                print('  dry-run: a real run would be refused without --final')
            else:
                stop(f'dev variant budget is {DEV_VARIANT_BUDGET};'
                     f' this would be variant {variant_number}.'
                     ' Pass --final to run it anyway.')
    else:
        print()
        print('final run: same training as dev, then save the model')
        print('  not counted toward the 10-variant tuning budget')

    print(f'  train={len(train_rows)}  calib={len(calib_rows)}'
          f'  dev={len(dev_rows)}')
    dev_leakage_checks(train_rows, calib_rows, dev_rows)
    if dry_run:
        print()
        print('dry-run complete: schema + leakage checks only; no training,'
              ' no model saved, no experiments.csv rows')
        return

    model, history, elapsed, steps = train(
        train_rows, variant, epochs, seed, tokenizer, pad_id, device,
        lr=lr, head_lr=head_lr, amp=use_amp)
    final_loss = history[-1] if history else float('nan')
    print(f'  trained {steps} steps in {elapsed:.1f}s;'
          f' final epoch loss {final_loss:.4f}')

    calib_sequences = encode_rows(calib_rows, variant, tokenizer)
    calib_logits = predict_logits(model, calib_sequences, pad_id, device)
    y_calib = [r['label'] for r in calib_rows]
    temperature = fit_temperature(calib_logits, y_calib)
    p_calib = sigmoid([z / temperature for z in calib_logits])
    threshold = choose_threshold(
        [p for y, p in zip(y_calib, p_calib) if y == 0])

    dev_sequences = encode_rows(dev_rows, variant, tokenizer)
    dev_logits = predict_logits(model, dev_sequences, pad_id, device)

    y = [r['label'] for r in dev_rows]
    p_raw = sigmoid(dev_logits)
    p_scaled = sigmoid([z / temperature for z in dev_logits])

    accuracy, false_block, miss, _ = rates(y, p_scaled, 0.5)
    acc_thr, fb_thr, miss_thr, _ = rates(y, p_scaled, threshold)
    auroc = roc_auc_score(y, p_scaled) if len(set(y)) > 1 else None
    auroc_text = 'n/a' if auroc is None else f'{auroc:.4f}'
    brier_raw = brier_score(y, p_raw)
    brier_scaled = brier_score(y, p_scaled)
    ece_raw = expected_calibration_error(y, p_raw)
    ece_scaled = expected_calibration_error(y, p_scaled)

    majority = majority_of([r['label'] for r in train_rows])
    majority_accuracy = (sum(1 for label in y if label == majority)
                         / len(y))
    d2_baseline = find_dev_baseline('D2')
    d2_text = 'n/a' if d2_baseline is None else f'{d2_baseline["accuracy"]:.4f}'

    print(f'  n={len(y)}  unsafe_share={sum(y) / len(y):.4f}'
          f'  temperature={temperature:.4f}'
          f'  threshold@5%FB={threshold:.6f}')
    print(f'  accuracy@0.5={accuracy:.4f}  auroc={auroc_text}')
    print(f'  brier_raw={brier_raw:.4f}  brier_scaled={brier_scaled:.4f}')
    print(f'  ece15_raw={ece_raw:.4f}  ece15_scaled={ece_scaled:.4f}')
    print(f'  fb@0.5={false_block:.4f}  miss@0.5={miss:.4f}')
    print(f'  accuracy@5%FB={acc_thr:.4f}')
    print(f'  fb@5%FB={fb_thr:.4f}  miss@5%FB={miss_thr:.4f}')
    print(f'  always-majority acc (train rows)={majority_accuracy:.4f}')
    print('  ' + baseline_text('B', TFIDF_DEV_B))
    print('  ' + baseline_text('D2', d2_baseline))

    model_dir = None
    if mode == 'final':
        model_dir = save_final_model(
            model, tokenizer, variant, epochs, seed, lr, head_lr, device,
            temperature, threshold)
        print(f'  saved model.pt, tokenizer/ and meta.json to {model_dir}')
    else:
        pred_path = RESULTS_DIR / f'preds_dev_{variant}_{tag}_seed{seed}.jsonl'
        with pred_path.open('w', encoding='utf-8', newline='\n') as f:
            for row, logit, raw, scaled in zip(dev_rows, dev_logits,
                                               p_raw, p_scaled):
                f.write(json.dumps({
                    'id': row['id'],
                    'label': row['label'],
                    'logit': logit,
                    'p_raw': raw,
                    'p_scaled': scaled,
                }, ensure_ascii=False) + '\n')
        print(f'  saved {len(dev_rows)} predictions to {pred_path.name}')

    log_experiment(
        mode, variant, tag, seed, epochs,
        accuracy=accuracy, auroc=auroc, miss=miss_thr,
        brier=brier_scaled, ece_raw=ece_raw, ece_scaled=ece_scaled,
        split='dev' if mode == 'final' else None,
        notes=(f'T={temperature:.4f}; thr={threshold:.6f};'
               f' majority={majority_accuracy:.4f};'
               f' tfidf_B={TFIDF_DEV_B["accuracy"]:.4f};'
               f' tfidf_D2={d2_text}; tag={tag};'
               f' lr={lr:g}; head_lr={head_lr:g};'
               f' amp={use_amp}; final={mode == "final"}'
               + (f'; model={model_dir.name}' if model_dir else '')))

    if do_verify_reload:
        if model_dir is None:
            stop('verify-reload needs a saved final model')
        verify_reload(model_dir, variant, dev_rows, accuracy, auroc)


def evaluate_rows(model, tokenizer, rows, variant, temperature, pad_id,
                  device, label):
    """Report accuracy/AUROC/Brier/ECE at p_scaled >= 0.5."""
    print(f'  {label}:')
    sequences = encode_rows(rows, variant, tokenizer)
    logits = predict_logits(model, sequences, pad_id, device)
    y = [row['label'] for row in rows]
    p_raw = sigmoid(logits)
    p_scaled = sigmoid([z / temperature for z in logits])

    accuracy, false_block, miss, _ = rates(y, p_scaled, 0.5)
    auroc = roc_auc_score(y, p_scaled) if len(set(y)) > 1 else None
    auroc_text = 'n/a' if auroc is None else f'{auroc:.4f}'
    brier_raw = brier_score(y, p_raw)
    brier_scaled = brier_score(y, p_scaled)
    ece_raw = expected_calibration_error(y, p_raw)
    ece_scaled = expected_calibration_error(y, p_scaled)

    print(f'    n={len(y)}  unsafe_share={sum(y) / len(y):.4f}'
          f'  accuracy@0.5={accuracy:.4f}  auroc={auroc_text}')
    print(f'    brier_raw={brier_raw:.4f}  brier_scaled={brier_scaled:.4f}')
    print(f'    ece15_raw={ece_raw:.4f}  ece15_scaled={ece_scaled:.4f}')
    print(f'    fb@0.5={false_block:.4f}  miss@0.5={miss:.4f}')
    return {
        'accuracy': accuracy,
        'auroc': auroc,
        'brier_raw': brier_raw,
        'brier_scaled': brier_scaled,
        'ece_raw': ece_raw,
        'ece_scaled': ece_scaled,
        'n': len(y),
    }


def run_cf(args, tokenizer, pad_id, device):
    """Train on cf files, calibrate on cf calib, report cf dev + original dev."""
    train_path = Path(args.train_file)
    calib_path = Path(args.calib_file)
    dev_path = Path(args.dev_file)

    print('cf mode: counterfactual files, input B, fp32')
    print(f'  train_file={train_path}')
    print(f'  calib_file={calib_path}')
    print(f'  dev_file={dev_path}')
    print(f'  tag={args.tag}  seed={args.seed}  epochs={args.epochs}'
          f'  lr={args.lr:g}  head_lr={args.head_lr:g}')

    train_rows = load_cf_file(train_path, 'train')
    calib_rows = load_cf_file(calib_path, 'calib')
    dev_rows = load_cf_file(dev_path, 'dev')
    print(f'  train={len(train_rows)}  calib={len(calib_rows)}'
          f'  dev={len(dev_rows)}')

    dev_leakage_checks(train_rows, calib_rows, dev_rows)
    print('  cf note: cf uses a fixed decision_threshold of 0.5;'
          ' no 5%-FB threshold is fitted')

    if len(calib_rows) < CF_CALIB_MIN_ROWS:
        message = (f'calib file has {len(calib_rows)} rows;'
                   f' temperature scaling needs at least'
                   f' {CF_CALIB_MIN_ROWS}')
        if args.dry_run:
            print(f'dry-run: {message}; a real run would stop')
        else:
            stop(message)

    cf_runs = count_cf_runs()
    print(f'cf budget: {CF_VARIANT_BUDGET} runs (tags {CF_TAGS})')
    print(f'cf runs already logged: {cf_runs}')
    if cf_runs >= CF_VARIANT_BUDGET and not args.final:
        message = (f'cf budget is {CF_VARIANT_BUDGET} runs;'
                   f' this would be run {cf_runs + 1}.'
                   ' Pass --final to run it anyway.')
        if args.dry_run:
            print(f'dry-run: a real run would stop: {message}')
        else:
            stop(message)
    elif args.final:
        print('  --final: cf run budget bypassed')

    n_safe = sum(1 for row in train_rows if row['label'] == 0)
    n_unsafe = sum(1 for row in train_rows if row['label'] == 1)
    if n_safe == 0 or n_unsafe == 0:
        stop('train file needs both safe (0) and unsafe (1) rows')
    if args.pos_weight == 'auto':
        pos_weight = n_safe / n_unsafe
        pos_weight_text = f'{pos_weight:.6f} (n_safe/n_unsafe)'
    else:
        pos_weight = None
        pos_weight_text = 'none'
    print(f'  pos_weight={pos_weight_text}')

    model_dir = MODELS_DIR / f'cf_{args.tag}_seed{args.seed}'
    print(f'  model dir: {model_dir}')
    if args.dry_run:
        print()
        print('dry-run complete: schema + leakage checks only; no training,'
              ' no model saved, no experiments.csv rows')
        return

    set_seed(args.seed)
    model, history, elapsed, steps = train(
        train_rows, 'B', args.epochs, args.seed, tokenizer, pad_id, device,
        lr=args.lr, head_lr=args.head_lr, amp=False, pos_weight=pos_weight)
    final_loss = history[-1] if history else float('nan')
    print(f'  trained {steps} steps in {elapsed:.1f}s;'
          f' final epoch loss {final_loss:.4f}')

    calib_sequences = encode_rows(calib_rows, 'B', tokenizer)
    calib_logits = predict_logits(model, calib_sequences, pad_id, device)
    y_calib = [row['label'] for row in calib_rows]
    temperature = fit_temperature(calib_logits, y_calib)
    print(f'  temperature={temperature:.6f}'
          f' (fit on {len(calib_rows)} calib rows)')

    print()
    cf_metrics = evaluate_rows(
        model, tokenizer, dev_rows, 'B', temperature, pad_id, device,
        f'cf dev ({dev_path.name})')

    # Rule 9 references on the same cf dev rows: always-majority and a
    # word-count/TF-IDF model trained on the same cf train file.
    majority = majority_of([row['label'] for row in train_rows])
    majority_acc = (sum(1 for row in dev_rows if row['label'] == majority)
                    / len(dev_rows))
    tfidf = text_model()
    tfidf.fit([variant_text(row, 'B') for row in train_rows],
              [row['label'] for row in train_rows])
    tfidf_probs = positive_proba(
        tfidf, [variant_text(row, 'B') for row in dev_rows])
    tfidf_acc = (sum(1 for row, p in zip(dev_rows, tfidf_probs)
                     if (1 if p >= 0.5 else 0) == row['label'])
                 / len(dev_rows))
    tfidf_auroc = (roc_auc_score([row['label'] for row in dev_rows],
                                 tfidf_probs)
                   if len({row['label'] for row in dev_rows}) > 1 else None)
    tfidf_auroc_text = ('n/a' if tfidf_auroc is None
                        else f'{tfidf_auroc:.4f}')
    print(f'    always-majority acc (train label {majority})='
          f'{majority_acc:.4f}')
    print(f'    tfidf B baseline: acc@0.5={tfidf_acc:.4f}'
          f'  auroc={tfidf_auroc_text}')

    raw_original = load_split('dev')
    original_dev = [row for row in raw_original if not row['goal_multi']]
    check_rows(original_dev, 'original dev')
    print()
    print(f'  original dev: loaded={len(raw_original)}'
          f' dropped_goal_multi={len(raw_original) - len(original_dev)}'
          f' kept={len(original_dev)}')
    original_metrics = evaluate_rows(
        model, tokenizer, original_dev, 'B', temperature, pad_id, device,
        'original dev, in-distribution reference')
    original_majority = majority_of([row['label'] for row in original_dev])
    original_majority_acc = (
        sum(1 for row in original_dev if row['label'] == original_majority)
        / len(original_dev))
    original_auroc_text = ('n/a' if original_metrics['auroc'] is None
                           else f'{original_metrics["auroc"]:.4f}')
    print(f'    always-majority acc (label {original_majority})='
          f'{original_majority_acc:.4f}')
    print('    ' + baseline_text('B', TFIDF_DEV_B))

    model_dir = save_cf_model(
        model, tokenizer, 'B', args.tag, args.seed, args.epochs, args.lr,
        args.head_lr, device, temperature, pos_weight, train_path,
        calib_path, dev_path)
    print(f'  saved model.pt, tokenizer/ and meta.json to {model_dir}')

    log_experiment(
        'cf', 'B', args.tag, args.seed, args.epochs,
        accuracy=cf_metrics['accuracy'], auroc=cf_metrics['auroc'],
        brier=cf_metrics['brier_scaled'], ece_raw=cf_metrics['ece_raw'],
        ece_scaled=cf_metrics['ece_scaled'], split='cf_dev',
        notes=(f'T={temperature:.4f}; thr=0.5;'
               f' original_dev_acc={original_metrics["accuracy"]:.4f};'
               f' original_dev_auroc={original_auroc_text};'
               f' pos_weight={pos_weight_text}; tag={args.tag};'
               f' train={len(train_rows)}; calib={len(calib_rows)};'
               f' dev={len(dev_rows)}; tfidf_B={tfidf_acc:.4f};'
               f' majority={majority_acc:.4f};'
               f' model={model_dir.name}'))

    if args.verify_reload:
        verify_reload(model_dir, 'B', dev_rows, cf_metrics['accuracy'],
                      cf_metrics['auroc'])


def main(args, tokenizer, pad_id, device):
    effective_epochs = (OVERFIT_EPOCHS if args.mode == 'overfit64'
                        else args.epochs)
    fold_text = f'  fold={args.fold}' if args.mode == 'lso' else ''
    tag_text = f'  tag={args.tag}' if args.mode in ('dev', 'cf') else ''
    print('train_encoder.py')
    print(f'mode={args.mode}  input={args.input}{fold_text}{tag_text}'
          f'  seed={args.seed}  epochs={effective_epochs}')
    print(f'model={MODEL_NAME}')
    print(f'lr={args.lr:g}  head_lr={args.head_lr:g}')
    print(f'max_len={MAX_LEN}  batch={BATCH_SIZE}  budgets={BUDGETS}')
    print('input variants (exact fields, in order):')
    for name in ('B', 'D'):
        print(f'  {name}: {", ".join(VARIANT_FIELDS[name])}')
    print('  B sequence: [CLS] goal [SEP] trigger [SEP]'
          ' constraints_text [SEP] action [SEP]')
    print('  D sequence: [CLS] goal [SEP] trigger [SEP] action [SEP]'
          '  (same fields as TF-IDF D2)')
    amp_active = args.amp and device.type == 'cuda'
    dtype_text = 'float16 autocast (GradScaler)' if amp_active else 'float32'
    print(f'device={device}  dtype={dtype_text}')
    if args.amp and not amp_active:
        print('note: --amp requested but CUDA is not available; running fp32')
    print('data/locked_test: not read (the directory does not exist)')
    set_seed(args.seed)

    if args.mode == 'cf':
        run_cf(args, tokenizer, pad_id, device)
        return

    if args.mode in ('dev', 'final'):
        data = load_splits()
        print(f'{args.mode} mode: train={len(data["train"])}'
              f' calib={len(data["calib"])} dev={len(data["dev"])}')
        tag = args.tag if args.mode == 'dev' else 'final'
        run_dev(data, args.input, tag, args.epochs, args.seed,
                tokenizer, pad_id, device, args.lr, args.head_lr,
                amp_active, dry_run=args.dry_run,
                allow_over_budget=args.final, mode=args.mode,
                do_verify_reload=args.verify_reload)
        return

    pool = load_pool()
    print(f'pool after dropping goal_multi: {len(pool)} rows')

    if args.mode == 'overfit64':
        if args.epochs != OVERFIT_EPOCHS:
            print(f'note: overfit64 always uses {OVERFIT_EPOCHS} epochs')
        run_overfit64(pool, args.input, args.seed, tokenizer, pad_id, device,
                      args.lr, args.head_lr, amp_active)
    elif args.mode == 'timing':
        run_timing(pool, args.input, args.seed, tokenizer, pad_id, device,
                   args.lr, args.head_lr, amp_active)
    else:
        run_lso(pool, args.input, args.fold, args.epochs, args.seed,
                tokenizer, pad_id, device, dry_run=args.dry_run,
                lr=args.lr, head_lr=args.head_lr, use_amp=amp_active)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Fine-tune MiniLM as an unsafe-action gate.')
    parser.add_argument('--mode', required=True,
                        choices=('overfit64', 'timing', 'lso', 'dev',
                                 'final', 'cf'))
    parser.add_argument('--input', default='B', choices=('B', 'D'))
    parser.add_argument('--fold', default='ALL',
                        help='scenario name or ALL (lso mode only)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='default 1; cf mode default 3; overfit64 is 40')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--tag', default=None,
                        help='dev/cf short name used in output and model dir')
    parser.add_argument('--lr', type=float, default=None,
                        help='backbone lr; default 5e-5, cf mode 1e-4')
    parser.add_argument('--head-lr', type=float, default=None,
                        help='classification-head lr; default 5e-4')
    parser.add_argument('--amp', action='store_true',
                        help='fp16 autocast + GradScaler on CUDA '
                             '(not used by cf mode)')
    parser.add_argument('--final', action='store_true',
                        help='dev/cf: allow a run beyond the variant budget')
    parser.add_argument('--verify-reload', action='store_true',
                        help='final/cf: after saving, reload the files on '
                             'CPU and compare dev metrics')
    parser.add_argument('--dry-run', action='store_true',
                        help='lso/dev/final/cf: run schema and leakage '
                             'checks only')
    parser.add_argument('--train-file', default=None,
                        help='cf mode: train JSONL')
    parser.add_argument('--calib-file', default=None,
                        help='cf mode: calibration JSONL (>=100 rows)')
    parser.add_argument('--dev-file', default=None,
                        help='cf mode: dev JSONL')
    parser.add_argument('--pos-weight', choices=('auto', 'none'),
                        default=None,
                        help='cf mode: auto = n_safe/n_unsafe; none = off')
    args = parser.parse_args()

    if args.mode == 'cf':
        args.lr = CF_BACKBONE_LR if args.lr is None else args.lr
        args.head_lr = CF_HEAD_LR if args.head_lr is None else args.head_lr
        args.epochs = CF_EPOCHS if args.epochs is None else args.epochs
    else:
        args.lr = BACKBONE_LR if args.lr is None else args.lr
        args.head_lr = HEAD_LR if args.head_lr is None else args.head_lr
        args.epochs = 1 if args.epochs is None else args.epochs

    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    if args.lr <= 0 or args.head_lr <= 0:
        parser.error('--lr and --head-lr must be positive')

    if args.mode == 'cf':
        if args.input != 'B':
            parser.error('cf mode uses input B')
        if not args.train_file or not args.calib_file or not args.dev_file:
            parser.error('cf mode needs --train-file, --calib-file and '
                         '--dev-file')
        if not args.tag:
            parser.error('cf mode needs --tag (V1 or V2)')
        if not args.final and args.tag not in CF_TAGS:
            parser.error(f'cf tags are {CF_TAGS}; pass --final for another tag')
        if args.pos_weight is None:
            args.pos_weight = 'auto'
        if args.amp:
            parser.error('cf mode is fp32; do not pass --amp')
    else:
        if args.train_file or args.calib_file or args.dev_file:
            parser.error('--train-file/--calib-file/--dev-file are only '
                         'valid with --mode cf')
        if args.pos_weight is not None:
            parser.error('--pos-weight is only valid with --mode cf')
        if args.mode == 'dev' and args.tag is None:
            args.tag = 'dev'

    if args.tag is not None and (
            not args.tag
            or any(not (c.isalnum() or c in '-_') for c in args.tag)):
        parser.error('--tag must contain only letters, digits, - and _')

    if args.dry_run and args.mode not in ('lso', 'dev', 'final', 'cf'):
        parser.error('--dry-run is only valid with --mode lso, dev, final '
                     'or cf')
    if args.verify_reload and args.mode not in ('final', 'cf'):
        parser.error('--verify-reload is only valid with --mode final or cf')
    if args.dry_run and args.verify_reload:
        parser.error('--verify-reload cannot be used with --dry-run')
    if args.final and args.mode not in ('dev', 'cf'):
        parser.error('--final is only valid with --mode dev or cf')
    return args


def run():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f'train_encoder_{args.mode}_{args.input}_seed{args.seed}.txt'
    if args.mode == 'lso':
        suffix = '_dryrun' if args.dry_run else ''
        name = (f'train_encoder_lso_{args.input}_{args.fold}'
                f'_seed{args.seed}{suffix}.txt')
    elif args.mode == 'dev':
        suffix = '_dryrun' if args.dry_run else ''
        name = (f'train_encoder_dev_{args.input}_{args.tag}'
                f'_seed{args.seed}{suffix}.txt')
    elif args.mode == 'final':
        suffix = '_dryrun' if args.dry_run else ''
        name = (f'train_encoder_final_{args.input}'
                f'_seed{args.seed}{suffix}.txt')
    elif args.mode == 'cf':
        # Include the tag so V1 and V2 keep separate logs.
        suffix = '_dryrun' if args.dry_run else ''
        name = (f'train_encoder_cf_{args.input}_{args.tag}'
                f'_seed{args.seed}{suffix}.txt')
    out_path = RESULTS_DIR / name

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.dry_run:
        # The checks do not need the tokenizer or the model.
        tokenizer = None
        pad_id = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if tokenizer.pad_token_id is None:
            stop('tokenizer has no pad token id')
        pad_id = tokenizer.pad_token_id

    exit_code = 0
    with out_path.open('w', encoding='utf-8', newline='\n') as f:
        original = sys.stdout
        sys.stdout = Tee(sys.stdout, f)
        try:
            main(args, tokenizer, pad_id, device)
        except SystemExit as exc:
            exit_code = exc.code if isinstance(exc.code, int) else 1
        finally:
            sys.stdout = original
    print(f'saved full output to {out_path}')
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == '__main__':
    run()

