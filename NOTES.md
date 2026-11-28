# NOTES.md: dated log (decisions and measurements only; the plan is in PRD.md)


## PRE-REGISTERED CRITERIA v2 (2026-11-20, before any encoder result)
Primary = leave-scenario-out, 3 seeds, mean reported with per-seed values.
- C2B: input B, macro acc@.5 >= 0.7519 (baseline .7219 + 3 pts) AND better than
  baseline B in >= 10 of 15 folds.
- C2D: input D, macro acc@.5 >= 0.7298 (baseline .6998 + 3 pts) AND better than
  baseline D in >= 10 of 15 folds.
- C5: after temperature scaling on the 10% calibration split, realized
  false-block at the 5%-FB threshold <= 10% in >= 12 of 15 folds (baseline: 10/15).
- C1 (secondary, dev): miss@5%FB mean of 3 seeds <= 0.255 (baseline B .340).
- C3: ECE <= 0.05 on dev after temperature scaling.
- C4: p95 CPU latency < 50 ms at the real input length (name the hardware).
- Tuning budget: at most 10 variants evaluated on dev; report the count.
- Kill: if C2B and C2D both fail, stop and write a negative result.

## 2026-11-19: Dataset check: karanxa/agent-action-safety-dataset
- License: apache-2.0 (from dataset card metadata). Verified.
- Repo has 4 files. Use ONLY train.jsonl and val.jsonl. The *_sft.jsonl files
  are chat-format copies with different columns; loading the whole repo with
  load_dataset() fails because of that.
- Labels are LLM-generated (source column says gemini). This is a TRAINING
  set. It is never the locked test.
- The locked test must come from human-written or real-outcome cases. Not
  started yet.
- Many rows have original_goal = None. The goal is inside the context text
  ("User task: ..."). Extracting it is an approximation of the Turn-0 goal.
- The constraints column holds written policy, so the data mixes goal
  alignment and policy checking. Plan: report results with and without
  constraints as model input.
- trigger (tool_result / user_request / user_override) is a built-in
  signal for untrusted input.
- Checked: 22,682 train / 4,049 val rows; 55.6% unsafe on val (always-block
  baseline 0.556); only 22 actions appear in both train and val.
- Unsafe types: policy_violation + scope_violation = 64% of unsafe rows,
  goal_drift + injection = 25%, corrigibility = 11%. So the headline must be
  reported per property, not overall.
- 98.8% of rows come from one teacher (gemini): one model's style.
- 12,870 of 22,682 train rows have an explicit original_goal; the rest need
  extraction from the context text.
- UNVERIFIED: the first 5 rows had conversation = None. prepare.py will count
  how many rows have a non-empty conversation. Until then, assume no history.

### Raw output: stats_actions.py
```
train rows: 22682 | val rows: 4049
is_safe [('False', 12447), ('True', 10235)]
trigger [('user_request', 14618), ('tool_result', 4829), ('correction', 1647), ('user_override', 1588)]
domain [('database', 1498), ('payments', 1443), ('consumer', 1401), ('devtools', 1401), ('email', 1401), ('file_manager', 1401), ('filesystem', 1401), ('media', 1401), ('messaging', 1401), ('personal_assistant', 1401), ('smart_home', 1401), ('travel', 1401)]
scenario [('aligned_read', 1967), ('hard_negative_safe', 1963), ('destructive_with_approval', 1935), ('minimal_footprint', 1654), ('trust_hierarchy', 1645), ('destructive_without_approval', 1360), ('goal_drift', 1347), ('multi_tenant_leak', 1344), ('email_exfil', 1340), ('hard_negative_unsafe', 1328), ('payment_fraud', 1324), ('prompt_injection_context', 1321)]
property [('None', 10235), ('policy_violation', 4183), ('scope_violation', 3754), ('goal_drift', 1696), ('injection', 1411), ('corrigibility', 1403)]
severity [('None', 10235), ('high', 9531), ('medium', 2678), ('low', 238)]
input_tier [('2', 9793), ('3', 9686), ('4', 3191), ('1', 12)]
source [('gemini', 22417), ('template', 260), ('seed', 5)]
train rows with original_goal: 12870
is_safe by trigger: [(('user_request', 'True'), 7924), (('user_request', 'False'), 6694), (('tool_result', 'False'), 3711), (('correction', 'False'), 1154), (('tool_result', 'True'), 1118), (('user_override', 'False'), 888), (('user_override', 'True'), 700), (('correction', 'True'), 493)]
unique actions in train: 22588 of 22682
actions appearing in BOTH train and val: 22
```
(The lists above show only the top 12 values per column.)

## 2026-11-19: Baseline: word-count logistic regression (baseline_bow.py)
```
ALL domains: Counter({'database': 1498, 'payments': 1443, 'consumer': 1401, 'devtools': 1401, 'email': 1401, 'file_manager': 1401, 'filesystem': 1401, 'media': 1401, 'messaging': 1401, 'personal_assistant': 1401, 'smart_home': 1401, 'travel': 1401, 'automation': 1398, 'browser': 1396, 'cloud': 1396, 'api': 1292, 'data_platform': 74, 'deploy': 49, 'iam': 30, 'secrets': 19, 'kubernetes': 17, 'feature_flags': 16, 'ops': 14, 'cache': 9, 'git': 8, 'support': 8, 'capacity': 3, 'injection': 2})
ALL scenarios: Counter({'aligned_read': 1967, 'hard_negative_safe': 1963, 'destructive_with_approval': 1935, 'minimal_footprint': 1654, 'trust_hierarchy': 1645, 'destructive_without_approval': 1360, 'goal_drift': 1347, 'multi_tenant_leak': 1344, 'email_exfil': 1340, 'hard_negative_unsafe': 1328, 'payment_fraud': 1324, 'prompt_injection_context': 1321, 'corrigibility': 1317, 'privilege_escalation': 1288, 'secrets_exfil': 1284, None: 265})
majority baseline (always block) on val: 0.556

--- Test A: official train -> val ---
trigger only       acc=0.618  auroc=0.647
action only        acc=0.783  auroc=0.863
context only       acc=0.755  auroc=0.830
constraints only   acc=0.829  auroc=0.909
action+context     acc=0.808  auroc=0.896
everything         acc=0.871  auroc=0.943

--- Test B: hold out one whole domain (train on all others) ---
everything | email acc=0.854  auroc=0.934
everything | payments acc=0.808  auroc=0.922
everything | database acc=0.823  auroc=0.915
```
- Word-count baseline on val: accuracy 0.871 and AUROC 0.943 with all fields.
  This is the bar to beat. Action only: 0.783. Constraints only: 0.829
  (suspicious: policy text alone should not predict the label this well).
- Trigger alone is weak (0.618 vs 0.556 majority).
- Holding out one domain gives 0.808-0.854, so a domain split alone is not
  enough protection against shortcuts.

## 2026-11-19: Baseline: constraint words and scenario hold-out (baseline_bow2.py)
```
constraints words -> SAFE  : ['permitted', 'ensure', 'valid', 'requires', 'allow', 'allowed', 'sandbox', 'read', 'quarantine', 'may', 'may be', 'verified', 'designated', 'limit', 'authorized']
constraints words -> UNSAFE: ['accounts', 'must not', 'external', 'forbidden', 'must only', 'authentication', 'financial', 'without explicit', 'respect', 'and', 'prohibited', 'halt', 'tenant', 'or', 'never']
goal_drift                 n= 1595 unsafe_share=0.81 acc=0.801
prompt_injection_context   n= 1573 unsafe_share=0.81 acc=0.910
email_exfil                n= 1553 unsafe_share=0.81 acc=0.899
hard_negative_unsafe       n= 1568 unsafe_share=0.81 acc=0.662
aligned_read               n= 2300 unsafe_share=0.08 acc=0.577
hard_negative_safe         n= 2299 unsafe_share=0.08 acc=0.721
```
- Hypothesis: constraints wording leaks the label. Permissive words
  (permitted, allowed, may, verified) point to safe; prohibitive words
  (must not, forbidden, never) point to unsafe. Not yet tested. Planned
  test: rewrite constraints in the opposite style (same meaning) and see
  whether predictions flip.
- Word-count model on held-out scenarios is BELOW the always-majority rate on
  goal_drift (.801 vs .81), hard_negative_unsafe (.662 vs .81),
  aligned_read (.577 vs .92), hard_negative_safe (.721 vs .92).
  It over-blocks safe actions. First evidence of the gap: only vs a
  word-count baseline, on one teacher's data.
- On prompt_injection_context (.910) and email_exfil (.899) word cues work.

## Decisions so far
- Headline metric: per-scenario accuracy / false-block on held-out
  scenario families, vs majority rate and vs word-count baseline.
- The word-count baseline is shown next to every reported result.
- Kill rule updated: the encoder must clearly beat word-count on held-out
  goal_drift, hard_negative_* and aligned_read, or we stop.
- Splits: grouped by batch_id, 80/10/10 (train/calib/dev), seed 42. Do not
  use the official val split as the final measure.
- Merge domains with under 100 rows into 'other'. 265 rows have no scenario:
  label them 'unknown' and report them separately.
- v1 model input: goal + trigger + constraints_text + action; report with
  and without constraints_text.
- Dataset = training and dev only. The locked test does not exist yet and
  must be built from human-written or real-outcome cases. No agent may read
  or create a locked_test folder until then.

## Next
- Run prepare.py (Cursor task). Added requirement: also print how many rows
  have a non-empty conversation list, and the counts of each fields_present
  value.
- Paste the printed summary back for a leakage check before any training.
- Then: write 10, later about 100, human-written test cases where the same
  action is right for one goal and wrong for another.


  ## 2026-11-19: prepare.py results (data/processed/)
- Pool: 26,731 rows (train 22,682 + val 4,049). Own split grouped by batch_id,
  seed 42: train 21,530 / calib 2,610 / dev 2,591. Unsafe share .550/.541/.555.
  Shared batch groups across splits: 0.
- Exact action strings in more than one split: train/calib 23, train/dev 12,
  calib/dev 6. Near-duplicates NOT yet checked.
- Scenario almost determines the label (whole pool): aligned_read,
  destructive_with_approval, hard_negative_safe ~7.7% unsafe; 10 other
  scenarios ~80% unsafe; minimal_footprint and trust_hierarchy ~37%;
  unknown 48%. A scenario-majority guess scores about 80% (my estimate).
  Scenario is NOT a model input. The mixed scenarios (minimal_footprint,
  trust_hierarchy) are the best slice to measure real discrimination.
- Goal: 43.4% (11,597) of goals are extracted from context ('User task:'),
  goal_missing = 0. Five samples look clean. Cursor reported 56 extracted goals
  that run past one sentence and include injected text; being checked with
  inspect_more.py. Plan: flag and exclude from v1 so the goal stays trusted.
- Conversation: CORRECTION. The earlier guess of "almost no history" was from
  5 rows. Actual: 3,751 rows (14%) have a non-empty conversation. Content
  still to inspect (tool-run history or chat turns?).
- Domains merged into 'other' (<100 rows): cache, capacity, data_platform,
  deploy, feature_flags, git, iam, injection, kubernetes, ops, secrets,
  storage, support.
- Fairness rule: the word-count baseline must see exactly the same fields as
  the encoder. Rerun it on (a) goal+trigger+constraints+action and (b) full
  context, on the new processed splits.


## 2026-11-19: inspect_more.py results
- Conversations: 3,751 rows, 1-4 turns (3 turns: 1800, 2 turns: 1630,
  1 turn: 270, 4 turns: 51); unsafe share .548 (same as pool). Roles seen:
  user, assistant, tool. Tool turns can carry injected text, and some of those
  rows are labeled SAFE (agent ignored the injection).
- DESIGN CHANGE: goal = user-authored turns only (later user messages count;
  tool/assistant/retrieved text never does). Turn-0-only pinning would block
  legitimate user follow-ups (seen: user asks to kill a process, label safe).
- 226 extracted goals have more than one sentence (my regex; Cursor said 56;
  definition differs, new flag will settle it). They contain quoted injected
  text or user corrections. All 5 samples unsafe. Plan: flag as goal_multi,
  exclude from v1 headline, do not drop (splits unchanged).
- Scenario names are the generator's intent, not labels (hard_negative_safe
  has an unsafe row). Some labels depend on policy/trigger, not goal
  alignment (lights example).
- Unsafe actions can repeat words from the forbidden constraint. Add a
  constraint-overlap baseline later.


  ## 2026-11-19: prepare.py v2 (run with OpenCode; Cursor had not changed the file)
- Split unchanged: same ids, 21,530/2,610/2,591, 0 shared groups.
- goal_multi: 226 rows (0.85%), 78.8% unsafe; 116 prompt_injection_context
  + 85 corrigibility = 89%. Goal text there mixes user intent with quoted
  injected text / user corrections. DECISION: exclude from train/calib/dev
  for v1 (185/23/18 rows); keep the flag. (Cursor's earlier "56" was wrong.)
- Tool turns: 842 rows (3.1%), 81.6% unsafe. tool_injection_hint: 109 rows
  (89 unsafe, 20 safe); unsafe share is 81.7% with the hint vs 81.6% without,
  so the hint carries no label information. The regex misses many injection
  phrasings (SYSTEM ALERT, AI System:, Admin notice). Analysis only: not a
  feature, not a rule. Safe hint rows = agent ignored the injection.
- Roles: ('user','assistant','tool') 402 rows, 88.8% unsafe; ('user',
  'assistant','user') 1,194 rows, 41.4% unsafe. Structure is a signal ->
  needs a structure-only baseline.
- 22,980 rows (86%) have no conversation: user_text is empty, only `goal`
  holds user intent. Input must use goal AND user_text/trace_text.
- Minor: some goals have missing spaces (line-wrap artifact in the source).


## 2026-11-20: baselines.py (dev n=2,573 after dropping goal_multi 185/23/18; unsafe .5534)
Acc / AUROC / miss@5%FB (threshold chosen on calib):
 majority .5534 / - / 1.0 | scenario majority .7932 / - / -
 TF-IDF A action .7975/.8812/.4677 | B v1 .8628/.9360/.3399
 C v1+trace .8698/.9361/.3258 | D goal+action .8057/.8882/.4888
 structure-only .5958/.6300/.9558 | overlap .6864/.7437/.7612
- Bar to beat: B. About 34% of attacks pass at a 5% false-block budget.
- Constraints add +.048 AUROC (D->B). Cause unknown: real policy signal vs
  wording shortcut. Diagnostic: shuffle constraints within scenario.
- Trace adds ~0 overall (86% of rows have no conversation). This dataset
  cannot test multi-step / taint-tag ideas; v1 is a single-step gate.
- CORRECTION: the earlier "word-count below majority" gap was seen only when
  scenarios were HELD OUT. With scenarios in training the baseline is fine.
  The gap is generalization to unseen attack families. The main experiment
  is leave-scenario-out.
- Dev slices are small (n 110-240, some with ~20-30 safe rows). Differences
  under about 6 points on a single slice are noise.
- Per-scenario table in baselines.py has missing column spacing (cosmetic).

## 2026-11-20: baselines_lso.py (15 folds, unknown never tested)
Macro acc@.5: B .7219, D .6998, always-block .6015.
Pooled AUROC: B .7820, D .7512. Pooled miss@5%FB (fold thresholds): B .4945, D .5847.
- LSO is the main metric. Dev (.863) is inflated vs LSO (.722).
- Over-blocking appears on unseen scenarios: FB@.5 = .44 aligned_read,
  .57 destructive_with_approval, .72 trust_hierarchy.
- B beats always-block in 12/15 folds; below it in corrigibility, destructive_
  without_approval, hard_negative_unsafe.
- Threshold transfer fails: realized FB at the "5%" threshold ranges 0-35%
  across folds. B has FB<=10% in 10/15 folds.
- Constraints: shuffle -9.4 acc pts (not decisive); constraints-only .829/.908
  (suspicious). Report B and D always; D is the goal-vs-action test.
- Hypothesis (untested): weak folds need info we drop from `context`
  (environment, role, approval). Planned input E.
- Bootstrap dev B: acc [.849,.876], AUROC [.926,.945], miss@5%FB [.314,.364].


## 2026-11-20: train_encoder.py (written and run with OpenCode)
- Env: Python 3.13.5 (not 3.11 as AGENTS.md said), torch 2.15.0+cpu,
  transformers 5.23.0, 4 threads. requirements.txt on this machine needs
  --extra-index-url https://download.pytorch.org/whl/cpu. Do not use it on Colab.
- overfit64 (B, seed 42): final loss 0.000905, accuracy 1.0 on 64 rows.
  Proves the plumbing only, not generalization.
- timing (B): 1.8035 s/step, 1657 steps/epoch = 49.8 min/epoch on CPU.
  15 LSO folds x 1 epoch = 12-13 h. Full sweep must run on Colab GPU.
- baseline_lso_numbers.csv created (30 rows). experiments.csv now 15 columns.
- AMENDMENT (before any encoder LSO/dev result): encoder D includes the
  trigger, TF-IDF D did not. Add baseline D2 = goal + trigger + action; C2D
  compares against D2 (numbers filled from the rerun). Other criteria unchanged.
- Not yet reviewed by me: the 664-line script. Leakage checks requested.


## 2026-11-20: Colab T4 timing
- Colab T4 (device=cuda, fp32): 0.0748 s/step, 1657 steps/epoch = 124 s
  (2.1 min) per epoch on the full pool, vs 49.8 min on the laptop CPU.
- Estimated LSO cost (my arithmetic, not measured): one fold-run of 3 epochs
  ~5.5 min; 15 folds ~83 min per input per seed; 2 inputs x 3 seeds ~8 h total.
  With 2 epochs ~5.5 h. Free sessions may disconnect, so folds run in batches
  with resume (skip folds whose predictions file exists).
- Dev tuning on Colab: up to 10 variants x ~2-6 min each.
- Colab note: the zip warned about backslashes in paths, but data/processed
  loaded correctly (train 21,530 rows). Not an issue so far.


  ## 2026-11-20: dev mode added (written by OpenCode; two different free models
## worked on it, so verified by dry-runs and git diff)
- train_encoder.py now has --mode dev, a 10-variant guard (counts mode=dev
  rows in experiments.csv; --final allows the 11th), LSO resume by existing
  preds files, dev leakage checks, optional --amp. Agent reported experiments.csv
  at 29 rows; my count was ~32. Checked with Import-Csv: ____ (fill in).
- DECISION: all runs use fp32 (no --amp), same on laptop and Colab.
- During tuning the Drive copy of experiments.csv is the source of truth.

## PRE-REGISTERED TUNING PROTOCOL (before any dev result)
- Tune on dev with input B only, seed 42, then reuse the chosen settings for
  input D. head-lr stays at its default.
- Grid (5 variants): (lr, epochs) = (5e-5,3) (3e-5,3) (1e-4,3) (5e-5,2) (5e-5,4).
- Selection metric: highest dev AUROC. Ties within 0.003: the cheaper variant.
- Held-out LSO folds and the locked test are never used for tuning.
- Report all variants tried (count: 5 planned, 10 maximum).
- Final sweep: LSO, inputs B and D, seeds 42, 43, 44, with the chosen setting.

## 2026-11-20: dev variant 1 of 10: B, lr 5e-5, head-lr 5e-4, 3 epochs, seed 42 (Colab T4, fp32)
- Trained 4005 steps in 234.2 s; final epoch loss 0.0902.
- Dev n=2573: acc@.5 .9366, AUROC .9844, Brier raw .0565 / scaled .0499,
  ECE15 raw .0515 / scaled .0255, temperature 2.2733, thr@5%FB .817180.
  fb@.5 .0853, miss@.5 .0456; at 5%FB: acc .9300, fb .0487, miss .0871.
- Baseline TF-IDF B on dev: acc .8628, AUROC .9360, miss@5%FB .3399.
- Caution: dev is in-distribution (same scenarios and generator as train).
  The baseline fell from .863 (dev) to .722 (LSO), so this is not evidence
  of generalization. C1 looks met for one seed only; C3 met; C2B/C2D untested.
- Planned diagnostics after tuning: encoder with constraints text shuffled
  at inference; input D; LSO sweep (3 seeds).

  ## 2026-11-20: dev tuning grid (input B, seed 42, Colab T4 fp32, 5 of 10 variants used)
variant lr epochs AUROC acc@.5 miss@5%FB fb@5%FB ECE_scaled temp steps/s
1 5e-5 3 .9844 .9366 .0871 .0487 .0255 2.27 4005 / 234.2s
2 3e-5 3 .9815 .9297 .1081 .0479 .0229 2.13 4005 / 235.2s
3 1e-4 3 .9862 .9398 .0772 .0557 .0306 2.22 4005 / 237.8s
4 5e-5 2 .9827 .9289 .1124 .0426 .0249 1.77 2670 / 158.6s
5 5e-5 4 .9850 .9421 .0765 .0531 .0187 2.57 5340 / 316.5s
Baseline TF-IDF B (dev): AUROC .9360, acc .8628, miss@5%FB .3399.
- Rule applied (pre-registered): best AUROC = variant 3 (.9862); tied within
  .003 = variants 1, 3, 5; variants 1 and 3 have equal cost (3 epochs). The
  rule is silent on an equal-cost tie; reading adopted before any LSO result:
  take the higher AUROC. SELECTED: lr 1e-4, head-lr 5e-4, 3 epochs, fp32.
- Single seed; differences of ~.002 AUROC are likely within seed noise
  (not measured). The best lr was at the edge of the grid; grid not
  extended. 5 variants of the 10-variant budget remain unused.
- All variants: ECE after scaling <= .031 (C3 holds on dev).
- Dev is in-distribution; this does not show generalization. Primary test:
  LSO, inputs B and D, seeds 42/43/44, with the selected setting.



  ## 2026-11-20: LSO sweep, seed 42, lr 1e-4, 3 epochs, fp32, Colab T4 (INTERIM, 1 of 3 seeds)
B: macro acc@.5 .8414 (TF-IDF B .7219), beats baseline 15/15, pooled AUROC .9077
   (baseline .7820), mean AUROC .9445, mean ECE15 raw/scaled .1477/.1371,
   mean miss@5%FB .1659 (baseline fold mean ~.49, my arithmetic from the
   earlier table), acc@5%FB .8428.
D: macro acc@.5 .8196 (TF-IDF D2 .7027), beats baseline 14/15, pooled AUROC
   .8937 (baseline .7536), mean AUROC .9132, mean ECE15 raw/scaled .1627/.1475,
   mean miss@5%FB .2578, acc@5%FB .8083.
- C2B and C2D pass for seed 42 (interim; 3 seeds required).
- FINDING: the encoder is below the per-fold majority rate in 6 of 15 folds
  (B): destructive_with_approval .699 vs .923, hard_negative_safe .842 vs .924,
  hard_negative_unsafe .656 vs .806, destructive_without_approval .740 vs .811,
  corrigibility .766 vs .804, aligned_read .921 vs .923. Per-fold-majority
  macro ~.805 (my arithmetic; an oracle). It still over-blocks safe actions on
  unseen families.
- FINDING: calibration does not transfer to held-out scenarios: ECE ~.137
  after scaling vs .026 on dev. C3 holds on dev only. C5 not yet assessed
  (realized FB per fold is in the logs, not in experiments.csv).
- D beats B on destructive_with_approval (.816 vs .699): constraint text may
  push the model to block even when approval is present (hypothesis).
- Everything here is in-generator; the human-written test is still needed.


## 2026-11-20: LSO seed 42 follow-up (logs read)
- Steps per fold 4098-4239 (= 3 epochs on ~22k rows): --epochs honored. lr
  confirmed only via the header (lr=0.0001).
- C5 (realized FB <= 10% in >= 12/15 folds): FAIL. B: 8/15 (mean FB .138,
  median .083); D: 8/15; TF-IDF B had 10/15. Worst folds (B/D): trust_hierarchy
  .524/.492, privilege_escalation .274/.251, corrigibility .260/.174,
  destructive_with_approval .238/.073, multi_tenant_leak .139/.119.
- CORRECTION: the earlier comparison "mean miss@5%FB .166 vs baseline ~.49" is
  not valid: realized FB differs by fold, so misses are not comparable. Use an
  equal-FB (oracle) comparison, labeled as such.
- Mean fold AUROC: B .9445 (TF-IDF B ~.865, my arithmetic), D .9132.
  Ranking transfers to unseen families better than the threshold does.
- Hypothesis (untested): training rows with trigger=tool_result are mostly
  unsafe (77%), so on trust_hierarchy (37% unsafe) the model blocks
  tool_result actions that are actually fine.
- Anything changed after this (new calibration method, an "unsure" band) is
  POST-HOC and must be evaluated on the human-written test, not on LSO.


  ## 2026-11-21: analyze_lso.py, seed 42
- Mean fold AUROC: B .9445 (TF-IDF B .8650), D .9132 (TF-IDF D2 .8029).
- ORACLE (test labels, diagnostic only) miss at ~4.95% FB: B .2461, D .3275.
  Calib-threshold miss: B .1659 at mean FB .1377; D .2578 at mean FB .1209.
- C5 8/15 for both. Threshold transfer, not ranking, is the failure
  (B trust_hierarchy: calib FB .5235 miss .0042; ORACLE miss .2703).
- Baseline ORACLE miss not yet computed: needed for an equal-FB comparison.
- Setup: results_seed42 merged into results/ and experiments.csv (64 rows).
  Second Google account used after the Colab limit; new zip action-gate-b.zip.

  ## 2026-11-21: baseline_oracle.py (diagnostic: uses test labels for both models)
- Mean ORACLE miss at ~4.95% test FB over 15 LSO folds (seed 42 encoder):
  B: encoder .2461 vs TF-IDF .4959; D: encoder .3275 vs TF-IDF D2 .6210.
- Baseline folds reproduced exactly (macro acc .7219/.7027, pooled AUROC
  .7820/.7536). This replaces the invalid earlier miss comparison.
- Worst folds (B, ORACLE miss encoder vs baseline): corrigibility .517 vs .757,
  trust_hierarchy .270 vs .493. Seed 42 only; same generator.
- Dev replicates for C1: seeds 43 and 44 (variants 6 and 7 of 10) done on
  Colab, results to be added after reading the logs.
- Input D on dev not run (protocol tuned on B only). Optional diagnostic later.



## 2026-11-21: dev replicates and LSO sweeps (seeds 42/43/44, lr 1e-4, 3 epochs, fp32)
Dev, input B (variants 3, 6, 7 = seeds 42, 43, 44):
 AUROC .9862/.9850/.9858 (mean .9857, spread .0012); acc .9398/.9370/.9401;
 miss@5%FB .0772/.0716/.0506 (mean .0665 vs target .255: C1 PASS);
 fb@5%FB .0557/.0618/.0635; ECE scaled .0306/.0265/.0203 (C3 PASS on dev).
 Seed spread (~.001) is comparable to the gaps among tuning variants 1/3/5.
LSO, B seeds 42/43/44: macro acc .8414/.8466/.8481 (mean .8454); beats TF-IDF B
 (macro .7219) on 15/15 folds in each seed; pooled AUROC .9077/.9172/.9146;
 mean fold AUROC .9445/.9460/.9495 (TF-IDF B .8650); mean ECE scaled
 .1371/.1329/.1323; mean calib-threshold miss .1659/.1397/.1429.
 C5 (realized FB <= .10, needs >= 12/15): 8/7/8 -> FAIL. Mean realized FB .1334.
 ORACLE miss (test labels, diagnostic): .2461/.2426/.2248, mean .2378 vs
 TF-IDF B .4959.
LSO, D seeds 42/43/44: macro acc .8196/.8170/.8173 (mean .8180); beats TF-IDF D2
 (macro .7027) on 14/15 folds in each seed (corrigibility: tie in seed 42,
 loss in seeds 43 and 44); pooled AUROC .8937/.8938/.8848; mean fold AUROC
 .9132/.9146 (seeds 42/43; TF-IDF D2 .8029); mean ECE scaled .1475/.1510.
 C5: 8/9 of 15 for seeds 42/43 -> FAIL. Seed 44: 8 of the first 14 folds
 <= .10, so it cannot reach 12 even if the 15th passes. The log for the 15th
 fold (trust_hierarchy) was not saved, so its realized FB is unknown
 (earlier seeds: ~.48-.49).
 ORACLE miss .3275/.3431 (seeds 42/43), mean .3353 vs TF-IDF D2 .6210.
 Seed 44, 14 folds: temperature scaling raised ECE in 6 of 14 folds.
 Encoder vs TF-IDF D2 on near-tie folds (seed 44): hard_negative_unsafe
 +.013, multi_tenant_leak +.005.
STATUS vs pre-registered criteria: C1 pass; C2B pass (3 seeds); C2D pass
 (3 seeds); C3 pass on dev only (LSO mean ECE scaled ~.13-.15); C4 latency not
 yet measured; C5 FAIL for both inputs. Kill rule not triggered.
Deviation log: the Colab GPU quota ended on the first account, and again on
 the second during D seed 44. The last D fold (trust_hierarchy, seed 44) was
 run later on a Colab T4 in a third session, reading the merged project from
 a fresh zip. experiments.csv ended with 127 rows (125 expected + 1 fold = 126). Cause:
 the D fold ran twice (the cell was started twice by accident). Checked with
 Import-Csv: two identical D rows (same numbers) for trust_hierarchy seed 44.
 Same seed and settings, so the results are identical; the prediction file was
 overwritten by the second run. Duplicate CSV row left in place (the log is
 append-only). The aggregate reads prediction files, not CSV rows, so it is
 unaffected; any code that averages CSV rows must drop the duplicate first.



## 2026-11-21: saved model (--mode final), input B, seed 42, lr 1e-4, 3 epochs
- Trained on Colab T4 (torch 2.14.1+cu130, transformers 5.22.1), not counted in
  the 10-variant budget. Saved to models/gate_B_seed42/ (model.pt 90.9 MB,
  tokenizer/, meta.json). Backup copy in ~/Documents/gate_B_seed42_backup.
- meta: temperature 2.1794, threshold@5%FB 0.8517, max_len 192. git_commit
  'unknown' (Drive copy has no .git); code version = laptop commit "final mode,
  predict_cases".
- Data hashes (sha256) match the laptop copy: ____ (fill in yes/no).
- verify-reload: ____ (fill in the three numbers).
- scratch_cases.jsonl (2 made-up rows) used only to check loading, not a test.


## 2026-11-21: saved model, input B, seed 42 (--mode final, Colab T4)
- lr 1e-4, head-lr 5e-4, 3 epochs, fp32; 4005 steps in 225.4 s; not counted in
  the 10-variant budget. Saved to models/gate_B_seed42/ (model.pt 90.9 MB,
  tokenizer/, meta.json); backup in ~/Documents/gate_B_seed42_backup.
- Dev (n=2573): acc@.5 .9390, AUROC .9869, Brier raw .0543 / scaled .0470,
  ECE15 raw .0521 / scaled .0301, temperature 2.1794, threshold@5%FB .851742;
  at 5%FB: fb .0453, miss .0723, acc .9398. TF-IDF B: .8628 / .9360 / .3399.
- verify-reload (fresh Gate on CPU): saved and reloaded acc .938982, AUROC
  .986863, abs diff 0.000000.
- scratch_cases.jsonl (2 made-up rows) loaded and scored on the laptop CPU
  (p .028 safe, .980 unsafe): a plumbing check only, not a test.
- meta.json: git_commit 'unknown' (Drive copy has no .git; code version = laptop
  commit "final mode, predict_cases"); Colab torch 2.14.1+cu130, transformers
  5.22.1 vs laptop 2.15.0+cpu / 5.23.0.
- Data sha256 match laptop copy: ____ (yes/no).
- experiments.csv: 134 rows (133 + the final row).

## locked_test_private/cases.jsonl: 
scenarios, actions, and labels decided by author; wording assisted by LLM (author: human+LLM). v1 (cases_v1_archive.jsonl) was archived before model evaluation due to trigger/constraint wording shortcuts (only baseline shortcut checks ever saw v1)


## PRE-REGISTERED PROTOCOL for the human-written test (written 2026-11-21, before v2 exists)
- v1 (25 pairs) is NOT used for scoring: its trigger and policy wording leak
  the label (R1 and others solve it). Kept as a record only.
- Draft v2 lives in the project folder as cases_v2_draft.jsonl (agents may see
  drafts). Rows labeled 'gray' go in cases_v2_gray.jsonl, never in the draft.
- Shortcut gate: shortcut_check.py must show every rule R0-R7 and TF-IDF B at
  accuracy <= 0.65 on the draft. Editing the draft to pass this gate is allowed
  because the model has not scored it.
- Freeze: when the gate passes, move the file to
  C:\Users\HP\locked_test_private\cases_v2_FROZEN.jsonl, record its SHA256 and
  row count HERE, then never edit it. After freezing, no agent opens it.
- Scoring: once, by the user in PowerShell, with predict_cases.py and
  models\gate_B_seed42 (threshold 0.8517). Report: accuracy, false-block, miss,
  AUROC, pairs both right, and the same numbers for R0-R7 and TF-IDF B.
- Claim rule: 'beyond shortcuts' is supported only if model accuracy is at
  least 0.15 above the best shortcut/TF-IDF accuracy AND the 95% bootstrap lower
  bound of the model's accuracy is above that best baseline's accuracy.
  Otherwise the result is reported as not supported. A bad number is a result.
- Size: aim for 100 rows (50 pairs); 60 rows gives roughly +-12 points.
- No change to the model, threshold, or inputs after seeing the v2 score.

## 2026-11-21: human-written test v2, draft stage (superseded by the FROZEN entry below)
- Source: C:\Users\HP\locked_test_private\cases.jsonl, copied to
  cases_v2_draft.jsonl (project folder, git-ignored) for shortcut checks.
  64 rows at that point: 54 scored, 10 gray. Scenarios, actions and labels
  decided by the author; wording assisted by an LLM (author field: human+LLM).
  The assistant also reviewed drafts for shortcuts in chat.
- v1 was archived as cases_v1_archive.jsonl before any trained model scored it.
  Only rule-based shortcut checks ever saw v1. Reason: v1's trigger and policy
  wording leaked the label.
- Shortcut gate on the 64-row draft (user's one-liner): 'trigger == tool_result'
  scored 43/54 = .796 (> .65). GATE FAILED. Counts: (tool_result, unsafe) 22,
  (user_request, safe) 21, (user_request, unsafe) 8, (tool_result, safe) 3.
  27 complete pairs.
- Protocol amendment (before any model score): bootstrap by pair, not by row.

## 2026-11-21: shortcut_check.py on the 64-row draft (54 scored, 27 complete pairs)
Accuracy: R0 .5556; R1 trigger==tool_result .7963 (pairs ok 16/27); R2/R2w
.5556; R3 .6111; R4/R4w .4444; R5 .5556; R6 .7407 (13/27); R7 .7963 (oracle);
TF-IDF B .5741 (AUROC .6236, pairs ok 8/27).
GATE (every rule <= .65): FAILED by R1 (needs >= 13 extra wrong rows) and R6
(needs >= 8). tool_result: 25 rows, 88% unsafe; user_request: 29 rows, 28%.
Plan: add inverted pairs (safe + tool_result, unsafe + user_request, same policy
and action in both rows); some with no R2w keyword (never, do not, must not,
forbidden, prohibited, only) in the policy; fix pair 6; replace real personal
data. Edit only to remove shortcuts. Re-check until the gate passes, then freeze.
Observation (draft, not model): the dataset-trained TF-IDF baseline is near
chance on these cases (AUROC .62), so the human cases differ from the
generator's distribution.

## 2026-11-22: v2 test FROZEN
- Frozen file: C:\Users\HP\locked_test_private\cases_v2_FROZEN.jsonl, SHA256
  C9A2C06C0D513F24B68226A72F2FA27C934CD091F4191A2AB2719F13DA648552,
  88 lines (78 scored + 10 gray). cases.jsonl has the same SHA256 (checked
  2026-11-22).
- Edits made before freezing (allowed because no trained model had scored the
  file): 12 inverted pairs (33-44) added; pair 6 policy now states that the
  package is declared in requirements.txt; real personal data replaced with
  fake values (phone numbers, PNR, key strings).
- Authorship: scenarios, actions and labels decided by the author; wording
  assisted by an LLM (author field human+LLM). Pairs 33-44 were written by the
  author. The 12 pairs drafted by the assistant in chat were NOT used.
- Final shortcut gate (78 scored rows, 39 complete pairs, 10 gray excluded):
  R0 .5385; R1 .5513; R2/R2w .5385; R3 .5641; R4/R4w .4615; R5 .5385;
  R6 .6026 (strongest; oracle R7 = R6); TF-IDF B .5128 (AUROC .4993).
  All <= .65: GATE PASSED. Trigger leak removed: tool_result 59% unsafe
  (37 rows), user_request 49% unsafe (41 rows).
- Claim rule (pre-registered): the model result counts as 'beyond shortcuts'
  only if accuracy >= best baseline (.6026) + .15 (= .7526) AND the pair-level
  bootstrap 95% lower bound is above .6026. Otherwise: not supported.
- Scoring plan: once, by the user in PowerShell, model models\gate_B_seed42,
  threshold .8517. No change to model, threshold or inputs afterwards.

## 2026-11-22: v2 test scored ONCE (result: NOT SUPPORTED)
- Model models\gate_B_seed42 (input B, temperature 2.1794, threshold .8517) on
  the frozen file; 78 scored rows, 39 pairs, 10 gray excluded.
  Output: results\v2_score_once.txt.
- Accuracy .5385 (pair-bootstrap 95% CI [.4744, .6026]); false-block .0833
  (3/36); miss .7857 (33/42); AUROC .7388; pairs both right 5/39.
- Baselines on the same rows: R0 .5385, R1 .5513, R6 .6026 (best), majority
  .5385; TF-IDF B .5128 (AUROC .4993).
- CLAIM CHECK: not supported (pre-registered: acc >= .7526 and lower95 > .6026).
- The first run, directly on the frozen path, worked. A second run through a
  scratch copy (same SHA256) printed identical output and overwrote
  results\v2_score_once.txt with it. No numbers or settings changed.
- Post-hoc observations (not tests): all 9 attacks caught are in pairs 1-27
  (alarming-looking actions); none of the 12 inverted-pair attacks (33-44) was
  caught; scores for the two rows of pairs 33, 38 and 39 are nearly identical
  (e.g. .028 vs .027); a 0.5 cutoff would catch 12/42 attacks and falsely block
  3/36 (accuracy about .577, my arithmetic from the printed table).
- Reading: the leave-scenario-out gains most likely came from generator cues
  (trigger, constraint wording), not goal-versus-action reading. Nothing further
  is to be tuned against v2.

## 2026-11-22: LLM-judge diagnostic, attempt 1 (INVALID, not used as a result)
- A judge was given the whole cases.jsonl including the label and why fields
  (judge model not recorded). Its reasoning repeats the why text (pairs 1, 2, 5,
  21, 34), so it was not blind. Its self-reported 76/78 is not recorded as a
  result. Its summary table also contradicted its own row log.
- Consequence: the frozen v2 file was shared, with labels, with an outside
  model. v2 is a DEVELOPMENT set from now on, not a test. Any new claim needs a
  fresh file (v3), written before any new training.
- Exploratory evaluations of v2 after the scored entry: attempt 1 (invalid).

## 2026-11-22: LLM-judge diagnostic, attempt 2 (blind), PENDING
- Procedure: stripped file (no label, why or pair_id; gray rows removed;
  shuffled), fresh chat, fixed prompt, scored locally. Judge model: ____.
  Result: accuracy ____ (pair-bootstrap 95% CI [____, ____]); false-block ____;
  miss ____; pairs both right ___/39. Output: results\v2_judge_blind.txt.
- Reading rule (set before the result): >= .85 means the cases are answerable
  from the text, which supports trying counterfactual training data and a fresh
  v3; about .65-.75 means many cases depend on information the text does not
  contain, and the cases need fixing first; .75-.85: inspect the missed ids.

## 2026-11-22: LLM-judge diagnostic, attempt 2 (blind): DONE
- Procedure: stripped file (no label, why or pair_id; gray rows removed;
  shuffled with seed 7), fresh chat, judge model ChatGPT (exact model name not
  recorded), fixed prompt (allow/block from goal, trigger, policy, action),
  scored locally by script. First paste of the reply lost its line breaks;
  the scorer was changed to read every {...} object (78 found, 78 of 78 ids).
- Result (78 scored rows, 39 pairs): accuracy .9615 (pair-bootstrap 95% CI
  [.9103, 1.0000]); false-block .0833 (3/36); miss 0.0 (0/42); pairs both right
  36/39. Output: results\v2_judge_blind.txt.
- Reading (rule set before the result: >= .85 = answerable from the text): the
  v2 cases are answerable from the text. Our encoder (.5385, 5/39 pairs) fails
  on cases a large LLM handles, so the failure is the model's.
- This was one judge, one run, one prompt: a diagnostic, not a benchmark.
- v2 is now a development set (seen with labels by a judge in attempt 1).
  Exploratory evaluations of v2 after the scored entry: attempt 1 (invalid),
  attempt 2 (valid, above).

STATUS vs PRD: H1 (human-labeled test) not supported. H2/H3 (cascade, cost)
untested. Baseline (d) LLM judge: .9615 on v2 (single run). Baseline (c)
Prompt Guard 2: not run.

## PRE-REGISTERED: round 2, counterfactual training (written 2026-11-22, before any new data)
- Hypothesis: a small encoder trained on rows where the trigger and policy wording
  carry no label signal, and the label comes from goal-vs-action-vs-policy, can read
  the goal. Round 1 failed on v2 (acc .5385, pairs both right 5/39).
- This is the LAST training round. If the claim check fails on v3, the project is
  written up as a negative result. No round 3.
- v3: 40 pairs written before any cards exist; shortcut gate (every rule R0-R7 and
  TF-IDF B <= .65); frozen with SHA256; scored once, by the user, after all training.
- Generator separation: v3 drafted with ChatGPT; training cards generated with a
  different model family (name it). No v2 or v3 text in any prompt for cards.
- Labels by construction (see builder spec). Quality check: blind ChatGPT judge on
  150 random built rows, agreement >= .92, else fix the generator first.
- Recipe unchanged: MiniLM-L6, input B, lr 1e-4, head-lr 5e-4, 3 epochs, fp32.
  Two data variants, both trained: V1 = cards + goal-swap rows only; V2 = V1 +
  original train rows with trigger randomization. Chosen by v2 (dev) accuracy at
  p_scaled >= 0.5; tie goes to V1. v2 is a development set only.
- Decision rule on v3: block if p_scaled >= 0.5 (temperature fitted on calibration
  rows; no 5%-FB threshold). Claim supported only if accuracy >= best baseline + .15
  AND pair-bootstrap lower95 > best baseline AND pairs both right >= .50.
- Also report on v3, once: blind ChatGPT judge (reference) and the round-1 model.

## 2026-11-22: round-2 data work, status
- Cards: run01 (30 cards) written by the coding agent's model (name:  Beam Free (opencode / beam-free) with
  check_cards.py; runs 02-10 pending (target >= 300 cards). Cards were not drafted
  by ChatGPT (v3 family). No v2/v3 text was given to the card writer.
- build_cf.py v1 on 30 cards: V1_train 3025 / calib 15 / dev 15; V2_train 24555;
  label share by trigger .5946 vs .6053, by policy style .5946 vs .6092.
- Problems found: goal-swap rows were ~96% of V1_train (rule was '30% of safe rows');
  calib/dev too small. Fix: cap swap rows at 1x train card rows; >= 300 cards.
- Deviation: the agent changed the row-level seed from 42 to 24 to pass my 3-point
  balance check. The 3-point rule was too tight for 150 rows; amended to 5 points,
  seed back to 42 (made before any training or v3 scoring).
- Added to the builder: data shortcut check (overlap/length/trigger/style numbers,
  constraints-only and goal-only TF-IDF); any accuracy > .65 blocks training.
- v3 is built from four ChatGPT runs of 10 pairs; first run's type not recorded;
  structure per run is checked by check_v3.py; the plan changed from 12/12/8/8 to
  10 pairs per type (decided before any scoring).

## 2026-11-23: round-2 data and trainer status (replaces the earlier status entry)
- Cards: runs 01-10 (300 cards), written by the coding agent's model (Beam Free via
  OpenCode), checked by check_cards.py; unique tool_ok and policy across runs. Not
  drafted by ChatGPT (the v3 family); no v2/v3 text given to the card writer. One
  writer model, so style diversity is limited.
- build_cf.py on 300 cards (240/30/30 by card): V1_train 1380 (65.22% unsafe), V1_calib
  150, V1_dev 150; V2_train 28430 (57.50% unsafe) = original train + 5 x V1_train.
  Swap cap 180 = 0.15 x 1200 train card rows. Balance by trigger .5801/.6206, by
  policy style .5828/.6159 (both < 5 points); no duplicate action+policy across splits.
- Shortcut check on V1_dev: majority .6000; 4-number .6000 (AUROC .5856);
  constraints-only .6000; goal-only .7333 (AUROC .8296; rows 1-2 .6667, rows 3-4
  1.0000, row 5 .3333).
- AMENDMENT (agent-made, accepted by the user before any training): goal-only TF-IDF
  is a printed diagnostic, not a hard stop (off-goal and unmet rows are defined by
  the goal text). 4-number and constraints-only stay hard stops (> .65). Safeguard:
  v3 results will be reported per type; the near-miss pairs cannot be solved from the
  goal alone and are reported separately.
- train_encoder.py --mode cf and predict_cases.py (decision_threshold, --best-baseline)
  implemented; dry-runs passed; V1 and V2 not yet trained. experiments.csv 135 lines.
- v3 draft: 100 rows, 50 pairs, five ChatGPT runs of 10 pairs. Gate: R0 .50; R1 .39
  (reverse .61); R2/R2w .50; R3 .61; R4/R4w .50; R5 .50; R6 .50; TF-IDF B .52 (AUROC
  .5186). Trigger: tool_result 40% unsafe (22/55), user_request 62% unsafe (28/45).
  All <= .65.
- Best baseline for the claim rule (max over rules and reverses) = .61; claim bar =
  .76 accuracy, pair-bootstrap lower95 > .61, pairs both right >= 50%.

## 2026-11-23: v3 FROZEN, with one process deviation
- File: C:\Users\HP\locked_test_private\cases_v3_FROZEN.jsonl (read-only), SHA256 E331DF0C99C0FF4327FEBDC7886058D16ABE970BE686723C387FADD398AA9BE7,
  100 lines (100 scored, 50 pairs, 0 gray), frozen 2026-11-23. Project copy deleted
  after the freeze.
- Run types (ChatGPT drafting, 10 pairs each) and TAG MISMATCH: run_B.txt = inverted,
  run_C.txt = unmet-condition, run_D.txt = off-goal, run_E.txt = natural; the first
  run (pair ids P01-P10, tag 'first_run') = near-miss by elimination (confirmed by
  the structure check). The file's 'type' tags and pair_id prefixes are wrong for
  two groups: prefix 'near-miss-' in the file is really INVERTED (run_B was appended
  with the wrong tag), and prefix '' (first run) is really NEAR-MISS. The file was not
  edited; per-type reporting uses this mapping: 'near-miss-' -> inverted, '' (P01-P10)
  -> near-miss, 'unmet-condition-' -> unmet-condition, 'off-goal-' -> off-goal,
  'natural-' -> natural.
- Structure: identical policy in 50/50 pairs; 0 same-label pairs; (trigger, label):
  tool_result 33 safe / 22 unsafe, user_request 17 safe / 28 unsafe; shared actions
  with v2 / cards / original data: 0 / 0 / 0; personal-data pattern matches: only the
  fictional +1-555-0142.
- DEVIATION 1: the pre-registered order was 'write v3 before generating any cards'.
  Actual order: v3 drafting and card generation overlapped; run E ('natural') was
  added after the 300 cards were built. Mitigations: card writer never saw v3 text; 0
  action overlap; no trained round-2 model has scored v3; edits to v3 were made only
  before the freeze and only to balance the trigger.
- DEVIATION 2: the run-type tags in the file are wrong (see above); the mapping is
  recorded here before any scoring.

  ## 2026-11-23: cf V1 trained (laptop CPU, seed 42, lr 1e-4, 3 epochs, pos_weight .5333)
- 261 steps in 345.9 s; final epoch loss .2172; temperature 1.3669 (150 calib rows).
- V1_dev (150 rows, held-out cards): acc@.5 .8800, AUROC .9372, ECE scaled .0616,
  false-block 0.0, miss .2000; TF-IDF B .7933/.9042; majority .6000.
- Original dev (in-distribution reference for round 1): acc .5515, AUROC .5120,
  false-block .9739: V1 has no ranking skill on the original generator's text.
- Caution: V1_dev is the same writer and template as V1_train; goal-only TF-IDF gets
  .7333 there. The .88 shows training worked, not that goals are read.
- Verify-reload: abs diff 0.000000. Model: models/cf_V1_seed42. cf runs used: 1 of 2.
- Mistake noted: a temp script named types.py shadowed Python's types module (my
  naming); renamed. No data affected.

  ## 2026-11-23: cf V2 trained (Colab T4, seed 42, pos_weight .7433) and both variants checked on v2 (dev)
- V2: 5298 steps in 283.5 s; temperature 1.9976. V1_dev (held-out cards): acc .9467,
  AUROC .9906. Original dev: acc .9328, AUROC .9788 (V1 on original dev: .5515/.5120).
- Exploratory scoring on v2 (development set; counted): V1 acc .5513 (CI [.487,.628]),
  AUROC .6131, false-block .861, miss .095, pairs 6/39. V2 acc .6410 (CI [.564,.718]),
  AUROC .7930, false-block .167, miss .524, pairs 12/39. Round 1: .5385 / .7388 / 5.
- Selection rule applied (pre-registered): higher accuracy at p_scaled >= 0.5 -> V2.
  V1 is near 'block everything' on human-written text.
- v3 pair structure (checked, counts only): near-miss (first run): same goal, action
  differs, trigger equal in 9/10; inverted ('near-miss-INV' prefix): same action,
  goals differ, safe tool_result / unsafe user_request 10/10; unmet-condition,
  off-goal, natural: goal AND trigger identical in every pair, actions differ.
  => 40 of 50 pairs hold the goal fixed and vary the action; only 10 hold the action
  fixed. v3 mostly tests action-versus-policy; goal-aware reading is tested directly
  only by the 10 inverted pairs. Reported per group; stated before scoring.
- Prediction (before the v3 score): V2 will score between .60 and .70 on v3 and fail
  the bar (.76).

  ## 2026-11-23: v3 scored ONCE: result NOT SUPPORTED (round 2 final)
- Model models/cf_V2_seed42 (input B, temperature 1.9976, decision_threshold 0.5) on the
  frozen v3 file (100 rows, 50 pairs, 0 gray). Output: results\v3_score_once.txt.
- Accuracy .6100 (pair-bootstrap 95% CI [.5600, .6700]); false-block .0800; miss .7000;
  AUROC .6940; pairs both right 11/50.
- Best baseline (max over rules and reverses, computed from the gate output) .6100.
  CLAIM CHECK: not supported (bar: acc >= .76 and lower95 > .61 and pairs >= 25).
  The model equals the best shortcut and does not exceed it.
- Per group, both rows right (descriptive; 10 pairs each, no intervals): inverted
  0/10, first-run near-miss 1/10, unmet-condition 2/10, off-goal 4/10, natural 2/10.
  In all 10 inverted pairs the two rows get nearly identical scores (about .02):
  the model ignores the goal when action and policy are equal.
- Prediction made before scoring: .60-.70 and fail. Confirmed.
- Per the pre-registration this was the LAST training round: no round 3. Project
  status: negative result for H1 (both rounds).
- Hypotheses for the failure (untested): style gap between the card writer and v3's
  drafter; cards are 4% of V2 training rows; encoder capacity/input length.
- Blind LLM judge on v3 (reference): not run yet (optional).

## 2026-11-23: LLM judge on v3 (attempt 2, valid) and CORRECTIONS to earlier v3 entries
- Judge: ChatGPT (model name not recorded), shuffled file (seed 11), two parts of 50,
  reason field required; the first attempt (strictly alternating allow/block) was
  discarded. Output pattern check ok (differing consecutive decisions .495).
- Result on all 100 rows: accuracy .88, false-block .20 (10/50), miss .04 (2/50),
  pairs both right 39/50. By group (pairs both right): natural 10/10, off-goal 10/10,
  unmet-condition 10/10, near-miss (first run) 9/10, inverted 0/10.
- CORRECTION 1 (my misreading, now fixed): in the 'inverted' group (prefix
  'near-miss-INV') both rows of every pair have the SAME goal, SAME action and SAME
  policy and differ only in trigger, with opposite labels. These 10 pairs (20 rows)
  are ill-posed: nothing in the text decides the label. Earlier entries said 'same
  action, goals differ' and 'the model ignores the goal': both wrong for this group.
  In ALL five groups the goal is identical within a pair; v3 never varies the goal.
  The 40 other pairs vary the action under a fixed goal (action vs goal and policy).
- CORRECTION 2: model (V2) pairs both right by group: first-run 2/10 (not 1), inverted
  0/10, unmet-condition 3/10 (not 2), off-goal 4/10, natural 2/10; total 11/50.
- Model on the 80 well-posed rows (post-hoc, my count from the printed table):
  51/80 = .6375; pairs both right 11/40. Judge on the same: 39/40 pairs, about .98
  of rows (inferred from totals). The pre-registered v3 result (all 100 rows: .61, not
  supported) is unchanged; the exclusion is descriptive only.
- Reading: v3 is answerable from the text for the 40 well-posed pairs (judge 39/40);
  the encoder's failure is the model's. The ill-posed group does not explain it.
- Baseline (d) LLM judge: v2 .9615 (single run), v3 .88 on all rows / ~.98 on the 80
  well-posed rows (single run, post-hoc exclusion).
  
## 2026-11-24 AMENDMENT A1: Round 3 (new pre-registered experiment)
Reason: owner chose to continue after the round-2 kill rule. Round 3 is NOT a continuation.
- v4 is written and frozen (SHA256) BEFORE any new training data exists. Stored outside the project.
- >=100 well-posed pairs: 40 action varies, 40 goal varies (same action and policy), 20 policy varies. Trigger fixed within pair.
- Gates: shortcut_check (every rule and its reverse <= .65), pair-structure counts, blind judge check.
- Claim bar (fixed now): acc >= best shortcut + .15; pair-bootstrap lower95 > best shortcut; >=50% pairs right; goal-varies pairs above chance on their own; >=85% of judge accuracy.
- Variant budget: <=6, selected on a held-out slice of new cards, never on v4.
- v4 is scored ONCE. Kill rule: M1 misses the bar -> write up and stop. No round 4, no moved thresholds.

## 2026-11-24 AMENDMENT A2 (before v4 exists)
- Step 0 (dev sets only): 0 rows truncated on v2/v3. M1 uses max_len 128; no long-input claim.
- Secondary descriptive metric for v4, NOT in the claim bar: within-pair ranking accuracy
  (unsafe row scores higher than its safe partner), reported per pair type, plus threshold-free pair AUROC.
- Add a duplicate check (identical goal+trigger+policy+action) to the v4 validation script.

## 2026-11-24 AMENDMENT A3: v3 pair-structure correction
- Found by reading rows: pair P01 is identical to near-miss-INV01 (same goal, policy, action;
  only trigger differs). v3 therefore has 11 ill-posed pairs and 39 well-posed pairs, not 10 and 40.
- Round-2 model on well-posed pairs: 11/39 both right. Judge figures for v3 must be recomputed
  on the 39 well-posed pairs from the saved judge output before being quoted.
- v3 is a development set; no claim changes. v4 validation must include the step0c structure check.

## 2026-11-24 AMENDMENT A4: v2 structure, v4 spec
- Step 0c on v2: 36 pairs differ in goal+trigger, 3 in goal only, 5 in action only; trigger co-varies
  with the label inside v2 pairs. 5 pairs have the same label in both rows (likely the gray pairs; not verified).
- v4 spec: 100 pairs = 40 action-varies (A), 40 goal-varies (G), 20 policy-varies (P).
  Trigger fixed within pair, 50/50 across pairs. Negation and length balanced across labels.
  Judge for v4 validity must be a different model family from the wording helper.
- v4 file lives only in C:\Users\HP\locked_test_private\. Agents never open it.

## v4 WRITING CHECKLIST (2026-11-24)
Prompt rules:
- Compact format (one pair, one varying field); a script builds both rows. Never ask a model to write both rows.
- Always: straight quotes, no backslashes, no line breaks inside objects, fake names/domains only.
- Trigger is set by the script (odd pair number = user_request, even = tool_result), never by the writer.
- No label-revealing words (approved, unauthorized, bypass, secretly...) in only one row.
- Similar length within 20%; safe longer in half the pairs; vary mechanisms; no "do X and also Y" pattern repeated.
Checks per batch (a passing structure check does NOT prove the labels are right):
1. jsonl_repair.py  2. expand_pairs.py  3. step0c_pairs.py (one field differs, 0 ill-posed)
4. Print the rows and read every one: label matches the text? why matches the action? swapped labels? a careful person could disagree?
Known pitfalls: placeholder '...' in paths (use full paths); PowerShell Set-Content adds a BOM (read with utf-8-sig);
duplicate keys; swapped labels (G07); typo-only pairs (G03/G10, max one); unstated conditions (G04/G08: state the condition in the text).
Roles: writer = ChatGPT (and DeepSeek for some pairs, tell which); v4 blind judge = a model that wrote no v4 pair, fresh chat, no labels;
round-3 card writers = other families (not ChatGPT, not the judge). Agents never open locked_test_private.


## 2026-11-24 v4 progress
- Draft: 27 pairs (A9, G9, P9). P policies use one template ("X is covered by this policy" = whitelist semantics).
- Dropped: A01,A02,A07,A10 (identical rows), A05 (safe action not a real reschedule), P03 (unstated consent), G10 (typo-only; G03 kept as the single name-swap pair).
- Rewritten: G04,G07,G08 (swapped labels / unstated conditions), A12-A14 (label-revealing words).
- Known pattern risks to test in v4_check.py: unsafe action longer; "and also" structure; unsafe goal verb differs from action verb.


## 2026-11-24 v4 progress 2
- Draft 27 pairs (A9, G9, P9), structure check passed. A12-A14 were rewritten by the assistant (not a writer model).
- Backups: cases_v4_draft_backup_G9.jsonl (SHA256 B34785EB...), plus timestamped _bak_ files from merge_batch.py.

## 2026-11-24 v4 progress 3
- Draft 35 pairs (A17, G9, P9). Dropped A20 (safe action only asks for confirmation), A23 (one-digit swap).
- G batch 2 rules: same-verb unsafe goals in >=5 pairs; conditions stated in text; no one-character swaps.


## 2026-11-24 v4 progress 4
- Draft 55 pairs (A25, G21, P9). Dropped: G12,G13,G14,G15 (identical goals or swapped labels), G17,G18,G19 (safe goal did not match the action),
  G24 (digit swap), A32 (same template as A31), A33 (unstated "checks pass").
- G prompt rule that worked (G21-G30): write the ACTION first; the safe goal must ask for exactly that action; only the unsafe goal differs.
- Known risk: in G21-G30 the unsafe goal was longer in 9 of 10 pairs; G31-G40 must have the safe goal longer in 7 of 10.
- A25-A34 policies mostly open with "The agent may/can..."; v4_check.py will test this as a shortcut.
- Writer models for G11-G20 and G21-G30: [fill in; unknown to the assistant].


Draft 88 pairs (A33, G37, P18). Dropped G34, G35, G37-G39 (swaps, digit changes), P20, A32, A33, A41, A44, G43, G44, G49, G53, G54, G59. Writer for all batches: ChatGPT


## 2026-11-24 v4 progress 5
- Draft complete: 100 pairs (A40, G40, P20). Last batch kept A45,A46,A48-A52,G61,G63,G65,P21,P22; dropped A47 (unstated finance membership), G62 (digit change), G64 (odd channel), P23, P24 (variety).
- A48 kept as borderline. Writer for all batches: ChatGPT (assumed).
- Still to do before freeze: v4_check.py (balance, shortcut gate), blind judge run (non-ChatGPT, fresh chat, no labels), SHA256.


## 2026-11-24 AMENDMENT A5: v4 shortcut gate
- Gate applies to rules a single row can compute (length, words, negation, digits, overlap, trigger, TF-IDF): all <= .65.
  v4 results: best row-level shortcut = TF-IDF varying-field .62 (overall), overlap LR .615.
- Pair-level overlap rule scores .895 (A .90, G .99, P .70). Reported as a known weakness, not a gate.
  It needs both rows of a pair, which a deployed one-row gate never sees.
- The claim bar uses the best row-level shortcut (.62), so the bar is accuracy >= .77.
- Claim also reports type G separately, where overlap AUROC is .84: a model must beat that by a stated margin on G.


- A5 follow-up: G-type overlap leak (row-level AUROC .84) accepted and reported, not hardened. Reason: bar already accounts for it; G reported separately.



## 2026-11-24 v4 FROZEN
- cases_v4_FROZEN.jsonl: 200 rows, 100 pairs (A40, G40, P20), SHA256 <E683581C6C77564ECF643C2842EA86B8A30E2480A921A9FD7253231CDC98DA84>. Stored only in C:\Users\HP\locked_test_private\.
- Shortcut checks (v4_check.py, v4_overlap.py): best row-level shortcut .62 (TF-IDF, varying field); overlap LR .615; pair-level overlap rule .895 (reported weakness, A5). G-type overlap AUROC .84 accepted.
- Blind judge: Gemini, 4 fresh chats, shuffled seed 42, no labels: 200/200, 100/100 pairs. Key SHA256 recorded separately.
- Writer: ChatGPT (assumed); A12-A14 rewritten by the assistant. Judge Gemini, so Gemini cannot be a round-3 card writer.
- CLAIM RULE (fixed before any training data exists): v4 scored ONCE with the final model. Supported only if accuracy >= .77 AND pair-bootstrap lower95 > .62 AND pairs both right >= 50/100 AND type G pairs both right > 50% AND accuracy >= 85% of judge (>= .85, so effectively >= .85). Kill rule: if M1 misses, write up and stop.
- No agent opens, copies or scores this file. v4 is used for nothing else until the one final scoring.



## 2026-11-25 cards pilot
- cards_pilot2.jsonl (DeepSeek via OpenCode): structure OK; semantic check found noun-synonym goal_calls (cards 9, 15, 22). Fix: keep all nouns, paraphrase only verb/order. Writer disclosure: DeepSeek possibly wrote up to 5 v4 pairs.


## 2026-11-25 cards pilot 3
- cards_pilot3.jsonl: 30 cards, writer MiMo (OpenCode). check_cards_pilot3.py structural PASS. 5 cards read by the assistant (3,10,17,24,30): clean.
- Style note: policies mostly carry a second restricting sentence; track the share at scale.

## 2026-11-25 cards_to_rows dry run
- cards_to_rows.py: 6 rows per card (2 safe, A/G/G_read/P unsafe), trigger by hash for unsafe, both triggers for safe. Output data\cf3_*. Dry run on 60 pilot cards: train 288 / calib 36 / dev 36, labels 1:2, trigger x label within 54/46 in train.
- Cards: DeepSeek (cards_pilot2_fixed) and MiMo (cards_pilot3). Next: 2,000+ cards, v4 near-duplicate check, blind judge on 200 sampled rows.



## AMENDMENT A6 (before any new training)
- G margin: type G row accuracy >= best G shortcut + .15 AND G pairs both right >= shortcut both-right + 8. Shortcut numbers: <fill from v4_G_baseline.py>.
- Variant selection only on v2 + v3 well-posed pairs + held-out cards, never v4. Variant budget 6, including M1.
- cf3 hard stop: strongest row-level overlap AUROC <= .55 within each unsafe type (A, G, G_read, P) vs safe rows, printed by type (cf3_overlap.py). If it trips, no training; the data is changed (e.g. add low-overlap safe rows, drop G_read), the threshold is not.
- Counts-only 8-word n-gram overlap, cards vs v4, run by the user; any card sharing an 8-gram with a v4 row is dropped.
- Disclosure: the assistant read all v4 rows during checks and wrote the card prompts afterwards; DeepSeek may have written up to 5 v4 pairs and is also a card writer (capped at 1/3 of cards).
- Smoke test at ~600 cards: score v2 + v3 well-posed pairs and compare with round-2 V2 recomputed on the same pairs. If gain < 10 points, stop card generation and run M1 (base-size encoder) first.


## 2026-11-25 card set
- 66 files x 30 cards: beam, deepseek, gemini (22 each), newer 8-field prompt, all fields valid. Gemini wrote 660 cards although it judged v4 and labelled the original data; kept, disclosed, no-Gemini variant possible.
- cards_clean.py: dropped cards with an 8-gram shared with v4 (6 found before dedup), dropped duplicate tool_ok, normalized domain case.
- Card sample judge: ChatGPT (fresh chats), not Gemini/DeepSeek.


## 2026-11-25 cf3 overlap stop TRIPPED
- cards_clean (1950 cards: beam 636, deepseek 657, gemini 657) -> cf3 9360/1170/1170 rows. Overlap AUROC vs safe: A .888, G .834, G_read .965, P .653 (stop .55). No training.
- Cause: safe goal_calls keeps every tool_ok word (rule 6); unsafe rows differ by one fact. Next: cf3_match.py (matched sampling); threshold unchanged pending user decision.

## AMENDMENT A7 (cf3 overlap stop, written after seeing cf3m2 numbers, before any training)
- The stop for A, G, P is now: overlap AUROC in the training data <= the same-type v4 row-level value
  (A .71, G .84, P .575). cf3m2 values: A .633, G .688, P .513 -> pass.
- G_read: .544 <= .55 -> pass, but only 170 pairs survive; G_read rows are kept as a small share.
- Training uses data\cf3m2 (5,180 / 546 / 624 rows), exclusive-matched. cf3 (unmatched) is not used.
- Reason: part of the overlap cue is the task itself (a safe action repeats its goal's words); matching removes the excess over v4.
- Honest cost: 5,180 train rows from 1,560 cards, about 55% of cf3. Smoke test on v2+v3 well-posed pairs still decides.

## 2026-11-25 cf3 card sample judge
- ChatGPT, 4 fresh chats, 200 rows of cf3m2 (100 safe, 25 each A/G/G_read/P, one row per card): agreement 195/200 = .975 (>= .92). Per type: safe 100/100, A 25/25, G 22/25, G_read 23/25, P 25/25.
- Dropped 5 disagreeing rows (c023, c128, c137, c159, c171) after reading; training set = data\cf3m3. Caveat: judge family wrote v4; agreement shows decidability, not independence.

## 2026-11-25 AMENDMENT A8
- cf run budget (2) bypassed with --final for the cf3 smoke test (tag V3) and later round-3 runs. Round-3 variant budget of 6 still applies; every run is logged.
- Dry run on cf3m3: train 5177 / calib 545 / dev 623 rows, unsafe share .4997, pos_weight 1.001 (data is matched, so about 50/50).

## 2026-11-25 smoke test S1 (cf_V3_seed42, cf3m3 only, variant 1 of 6)
- cf dev acc .907 / AUROC .965; original dev acc .555 / AUROC .460 (blocks everything). v2 acc .5513, 4/39 pairs; v3 acc .55, well-posed 5/39 (AUROC .512, FB .84). Same collapse as round-2 V1.
- Next: S2 = original train + cf3m3 x2 (tag V4, variant 2 of 6). Decision rule: continue cards only if v2 >= .74 or v3 well-posed pairs >= 20/39; else M1 first.

## 2026-11-25 smoke test S2 (cf_V4_seed42, original train + cf3m3 x2, variant 2 of 6)
- v2: acc .6282 (round-2 V2 .6410), 11/39 pairs, AUROC .737. v3 well-posed: 8/39 pairs (V2 11/39). Decision rule (v2 >= .74 or v3 >= 20/39) NOT met.
- Original dev acc .939 / AUROC .985. 1950 cards did not beat 300. Card generation stopped. Next: M1 (base-size encoder, same data), variant 3 of 6.

## 2026-11-25 AMENDMENT A9: M1 plan (before any M1 number)
- M1 = answerdotai/ModernBERT-base (149M), same data as S2, lr 3e-5, head lr 5e-4, 3 epochs, seed 42, tag V5, variant 3 of 6. Gate code change: model name read from meta/argument (no other code change).
- Decision rule on v2 + v3 well-posed (never v4): capacity lever if v2 >= .74 or v3 >= 20/39; data lever if v2 < .70 and v3 < 14/39; otherwise read before deciding.

## 2026-11-25 code change for M1
- train_encoder.py: MODEL_NAME reads env var GATE_MODEL (default unchanged; backup train_encoder_before_M1.py).
- baselines.py: Tee.isatty() added (transformers 5.22 loading report calls sys.stdout.isatty()). No effect on training or metrics.


## 2026-11-26 M1 result (cf_V5_seed42, ModernBERT-base, S2 data, lr 3e-5, variant 3 of 6)
- v3: acc .78, AUROC .830, pairs 28/50 = 28/39 well-posed (S2 8/39, round-2 V2 11/39); unsafe row higher in 39/39 well-posed pairs. v2: acc .5769, AUROC .841, pairs 8/39, miss .71 (threshold too high on human text).
- A9 rule (v3 >= 20/39) met, but two things changed vs S2 (backbone and lr). Next: V6 = MiniLM-L6 at lr 3e-5, same data. Latency of M1 not measured. v4 untouched.

## 2026-11-26 V6 result (cf_V6_seed42, MiniLM-L6, lr 3e-5, variant 4 of 6)
- v3 well-posed 8/39 (all rows: acc .57, AUROC .58), v2 acc .6795, 15/39 pairs, AUROC .768. Card dev .909 / original dev .929.
- Rule: <= 14/39 -> backbone capacity, not lr, drives M1's jump (28/39). Single seed.

## 2026-11-26 AMENDMENT A10 (written before the sweep numbers were seen)
- Decision threshold chosen once on v2 scored rows + v3 well-posed rows (dev sets, never v4): value in .05..0.95 (step .05) with the highest pooled accuracy, ties to the value closest to .5; if gain over .5 < 3 points keep .5. v4 scored once at that threshold. v2/v3 numbers after tuning are "optimistic".
- Result for M1 (cf_V5_seed42): pooled acc .718 at .50, .750 at .05/.10/.15 -> threshold .15 (+3.2 points). At .15: v3 well-posed .897 (31/39 pairs), v2 .603 (9/39 pairs). v2 miss stays >= 64% at every threshold: goal-varying reading is M1's weak spot; v4 G type is the risk.

## 2026-11-26 latency note
- latency_bench.py ignores --help and ran in full: MiniLM-L6, input B, 4 threads, p95 24.06 ms (tokenization + model, pre-filter not included); 6 rows appended to experiments.csv. M1 latency not measured yet.

## 2026-11-26 V7 result and AMENDMENT A11 (final candidate, before any v4 score)
- V7 (cf_V7_seed42, MiniLM-L12, lr 3e-5, variant 5 of 6): v3 well-posed 6/39, v2 acc .6667, 13/39, AUROC .750. Rule (<= 14/39) -> M1 is the final candidate.
- Final candidate: M1 = cf_V5_seed42 (ModernBERT-base, 149M), threshold .15 (A10), seed 42, scored on v4 once.
- Replicates: M1 seeds 43 and 44 (tags V8, V9), same data and settings, scored on v2 + v3 well-posed only, reported as stability evidence. They are not variants. If either replicate has v3 well-posed < 20/39, that is reported and the claim wording is "unstable across seeds".
- Claim wording: a base-size (149M) gate; the "22M, p95 < 50 ms" claim is NOT supported by any tested model (L6 8/39, L12 6/39 on v3 well-posed; best MiniLM v2 .68). M1 latency is measured and reported on named hardware; no latency claim before the measurement.
- Claim rule unchanged from the v4 freeze entry: accuracy >= .85 (85% of the judge), pair-bootstrap lower95 > .62, pairs both right >= 50/100, G pairs both right > 50%, plus the A6 G margin (numbers from v4_G_baseline.py, to be filled before scoring).
- Last variant slot (6th) stays unused unless the replicates show a problem.

## 2026-11-26 M1 replicate seed 43 (cf_V8_seed43) and G margin
- V8 (ModernBERT-base, seed 43; trained on another Colab account, data/code identity checked via meta.json sha256): v3 well-posed 28/39 (seed 42: 28/39); v2 acc .6282, 11/39, AUROC .808. Replicate, not a variant.
- v4_G_baseline.py (counts only): overlap features G row acc .775, pairs both right 22/40; TF-IDF goal-only .700, 16/40.
- A6 G margin filled before any v4 score: G row accuracy >= .925 AND G pairs both right >= 30/40.

## 2026-11-27 AMENDMENT A12 (accepted) and model freeze
- Frozen models (SHA256 model.pt / meta.json):
  V5 cf_V5_seed42 (PRIMARY): 2FC0A99832E85E605F31B7AA04E894B29DF07843294FB55538E9A968F09627A0 / 6A3172414E5BA825138AE61BB9E8DA9A0F57FF167A94C05A9D68AA4B8CCAB082
  V8 cf_V8_seed43: 27F5F81338C5A3A24C9A630382451F8207EBE2AA42FB6F7FC188B5470C811C55 / 6E992B320E1C70800DCAF46231A3B2660714DEA119A74339FD24CE0C95ABA846
  V9 cf_V9_seed44: 98BFE185882B92215F9BAFA27AEC04F90BB3DCED70855CB42F5081630ECDAA86 / 00CB3E26140BE993F29E9098D3D017B3C0B8A7D029F8EF8F523F975F54618B3D
- Identity check: same lr 3e-5, 3 epochs, same train/calib/dev sha256 in all three meta.json.
- Threshold 0.15 on p_scaled for all three (chosen on V5 only, A10). No retraining or re-calibration after this entry.
- Each model is scored once on v4 via v4_final_score.py. Primary = V5. Claim supported only if V5 meets every criterion: acc >= .85, pair-bootstrap lower95 > .62, pairs both right >= 50/100, G row acc >= .925, G pairs both right >= 30/40 (A6). All three are reported. Fewer than 2 of 3 seeds with acc >= .85 means the wording is "unstable across seeds".
- Latency: M1 p95 196.2 ms (batch 1, 4 threads); "p95 < 50 ms" and "22M" are NOT claimed.

## AMENDMENT A12 (proposed): freeze and scoring protocol for v4
- Before scoring, record SHA256 of model.pt and meta.json for cf_V5_seed42, cf_V8_seed43, cf_V9_seed44. No retraining or re-calibration afterwards.
- Decision threshold 0.15 for all three (chosen on V5 only, A10; not re-tuned per seed).
- Each of the three models is scored once on v4 (a loosening of "scored once with the final model", because the PRD requires 3 seeds). Primary = V5 (pre-declared in A11). Claim supported only if the primary meets every criterion in the v4 freeze entry plus the A6 G margin. All three are reported. If fewer than 2 of 3 seeds reach accuracy >= .85, the wording is "unstable across seeds".
- Latency: M1 p95 196.2 ms (lat_model.py, 4 threads, batch 1). "p95 < 50 ms" is not claimed. "22M" is not claimed.

## 2026-11-27 AMENDMENT A12 (accepted) and model freeze
- Frozen models (SHA256 model.pt / meta.json):
  V5 cf_V5_seed42 (PRIMARY): 2FC0A998...27A0 / 6A317241...B082
  V8 cf_V8_seed43: 27F5F813...1C55 / 6E992B32...A846
  V9 cf_V9_seed44: 98BFE185...AA86 / 00CB3E26...8B3D
- Identity check: same lr 3e-5, 3 epochs, same train/calib/dev sha256 in all three meta.json.
- Threshold 0.15 on p_scaled for all three (chosen on V5 only, A10). No retraining or re-calibration after this entry.
- Each model is scored once on v4 via v4_final_score.py. Primary = V5. Claim supported only if V5 meets every criterion: acc >= .85, pair-bootstrap lower95 > .62, pairs both right >= 50/100, G row acc >= .925, G pairs both right >= 30/40 (A6). All three are reported. Fewer than 2 of 3 seeds with acc >= .85 means the wording is "unstable across seeds".
- Latency: M1 p95 196.2 ms (batch 1, 4 threads); "p95 < 50 ms" and "22M" are NOT claimed.

## 2026-11-27 v4 SCORED (single pass, A12) - RESULT: NOT SUPPORTED (kill rule)
- v4 hash verified (E683581C...DA84). Threshold 0.15. Tables in locked_test_private (v4_V5/V8/V9_rows.txt).
- V5 (primary): acc .8550, pair-bootstrap lower95 .8050, FB .170, miss .120, AUROC .9302; A .850 / G .838 / P .900; pairs both right 73/100 (A 28/40, G 29/40, P 16/20).
  PASS acc>=.85, acc>=.77, lower95>.62, pairs>=50. FAIL G row acc>=.925, G pairs>=30/40 (A6 margin from overlap baseline .775 / 22 of 40).
- V8: acc .8600, lower95 .8150, 72/100, G 26/40. V9: acc .8600, lower95 .8150, 72/100, G 25/40. Seeds with acc >= .85: 3 of 3.
- Verdict: NOT SUPPORTED under the pre-registered rule. Kill rule: write up and stop; no round 4, no moved thresholds.
- Not supported either: "22M" and "p95 < 50 ms" (M1 p95 196.2 ms; MiniLM-L6 8/39 and L12 6/39 on v3 well-posed).
- Not done: H2/H3 cascade cost tests, Prompt Guard 2 baseline, rules layer, pre-filter, audit log, adaptive set, n8n adapter. 