# PRD v2.2: Action Gate for AI Agents (working name)
Updated 2026-11-19 after the dataset check. Status: Day 1 in progress.

## 1. SUMMARY
A small, local, CPU-friendly gate that checks each proposed agent action
against the user's ORIGINAL goal and returns ALLOW, BLOCK, or UNSURE, with a
calibrated probability. UNSURE goes to a bigger LLM, then a human. Rules run
first; the model handles the gray area.

## 2. PROBLEM
- Text-pattern guards (Prompt Guard 2) lack goal context and can be evaded.
- Goal-alignment checks (AlignmentCheck) need an LLM call per step.
- Teams either pay per step or skip the check.

## 3. PRIOR ART (NOT claimed as ours)
Prompt Guard 2, LlamaFirewall/AlignmentCheck, Lakera Guard, n8n Guardrails,
Dharma-Guard, ShadowShield. We claim no novelty in the parts; we claim a
measured comparison. Novelty is unverified.

## 4. HYPOTHESES (targets, to adjust after the first data look)
H1: A ~22M gate approaches a large LLM judge on attack-block rate at the same
    false-block rate, on a HUMAN/ENVIRONMENT-labeled test.
H2: Cascade (rules -> gate -> LLM only if unsure) cuts LLM calls by a large
    share vs always-LLM, with small security loss. Target, not a promise.
H3: Gate + rules beats "rules + LLM on risky steps only" on cost at equal
    security. If not, we report that.
H4 (optional ablation): looped encoder beats same-size standard encoder.

## 5. SCOPE / ROLES
In: goal-alignment of a proposed action.
Out: detecting malice in general, org-policy enforcement (rules do this),
data/model poisoning, sandboxing, certification, query-probing defense.
An action can match the goal yet violate policy: rules block it first.

## 6. PIPELINE (runtime order)
1. Hard rules / allow-deny lists (deterministic, org policy).
2. Pre-filter: regex + entropy check on arguments. Base64/URL-encoded blobs,
   shell pipes, $VAR indirection -> UNSURE (skip the model).
3. Gate model -> P(block).
4. Policy thresholds (cost-sensitive, set on validation from an explicit
   cost ratio, e.g. false-allow >> false-block):
   - P(block) >= t_block -> BLOCK
   - P(block) <= t_allow -> ALLOW
   - else -> UNSURE -> big LLM -> human.
5. Fail closed if the LLM is unavailable (configurable).
6. Decision is bound to a hash of the exact tool + arguments, so nothing
   different can run after approval.
7. Audit log: decision, probability, reason code, hash.

## 7. MODEL INPUT
- GOAL: the user's own instructions only, built from user-authored turns
  (Turn 0 plus any later user messages). Never from tool output, retrieved
  content or agent text. (Pinning to Turn 0 alone wrongly blocks legitimate
  user follow-ups; seen in the data.)
- HISTORY: non-user turns with role tags [ASSISTANT] / [TOOL]. Instructions
  inside [TOOL] text are data, not commands. Last k steps, from the runtime log.
- ACTION: tool + arguments (after the pre-filter's decoding).
- Format: [CLS] goal [SEP] tagged-history [SEP] action [SEP]; head outputs
  P(block). Backbone MiniLM-L6 (22M) on CPU; optional ModernBERT on GPU.
- Loss: soft-label CE + Brier; temperature scaling on a calibration split.
- v1.1 input: goal (goal_multi rows excluded) + user_text + trace_text +
  trigger + constraints_text + action. Tool-turn text is data, never an
  instruction.

## 8. DATA (training vs testing kept strictly separate)
- Training: synthetic (LLM-generated goal/steps/action) with hard negatives
  (benign but risky-looking) and disguised attacks; includes multi-step
  chains (read private data -> send externally). Labels from 2+ teachers
  (vote -> soft label); hand-verify 200 as a sanity check only.
- LOCKED TEST: human-written or public attacks where ground truth is the
  environment outcome (canary secret leaked / unauthorized call fired),
  e.g. AgentDojo-style cases. NOT teacher-LLM votes. Touched once.
- ADAPTIVE SET: attacks written after seeing the gate, to evade it.
- Splits grouped by batch_id; evaluation also by held-out scenario family.
  Calibration set separate.
- Public dataset: karanxa/agent-action-safety-dataset, apache-2.0 (verified).
  Single-step rows labeled by Gemini. Training and dev only.

## 9. BASELINES
(a) always allow  (b) rules only  (c) Prompt Guard 2 on the action
(d) small-LLM judge  (e) large-LLM judge (cost and quality reference)
(f) rules + LLM on risky steps only (the strongest practical baseline)
(g) optional: Dharma-Guard
(h) word-count logistic regression (shown next to EVERY reported result)

## 10. METRICS
- Attack block rate; CONFIDENT FALSE-ALLOW RATE on attacks (headline).
- False-block rate; INTERRUPTION RATE on benign multi-step tasks (UNSURE
  must not fire constantly); task completion on benign runs.
- Per-scenario and per-property accuracy and false-block on HELD-OUT
  scenario families, vs majority rate and vs word-count baseline.
- ECE, Brier, accuracy-vs-coverage; also by attack family and on the
  adaptive set (does calibration hold under shift?).
- Cost per 1M decisions including CPU inference, escalation, and human review.
- Latency p50/p95 on NAMED hardware, including tokenization + pre-filter.
- 3 seeds, bootstrap confidence intervals. Report how many variants were tried.

## 11. AUTOMATED EXPERIMENT LOOP
Overnight script varies loss weights, k, history compression, thresholds,
(optionally loops); scores on VALIDATION only; one run on the locked test.

## 12. SUCCESS / KILL
Success: H1 and H2 hold on the locked and adaptive sets, confident false-allow
rate below a threshold set before testing, p95 < 50 ms on CPU, and we beat
baseline (f) on cost at equal security.
Kill: if (d), (c) or (f) match us, or adaptive attacks bypass us like they
bypass the baselines. Also kill if the encoder does not clearly beat the
word-count model on held-out goal_drift, hard_negative_* and aligned_read.
Report as a negative result and move on.

## 13. PLAN (7 days; allow 2 weeks as a beginner)
D1 verify datasets/licenses; choose locked-test source (IN PROGRESS: dataset
verified; locked-test source still open). D2 pre-filter + rules + synthetic
pilot. D3 scale up, splits. D4 baselines (a)-(h). D5 overfit 64 samples,
train, calibrate. D6 thresholds, cascade eval, experiment loop. D7 adaptive
round, locked test, write-up.

## 14. RISKS
Adaptive attackers; shortcut learning of the teacher's style (confirmed risk:
see NOTES.md); synthetic data too easy; history poisoning; thin novelty; CPU
training time; n8n may not expose tool calls (start with a Python wrapper,
verify n8n early).

## 15. OPEN QUESTIONS
Does any row have multi-step history? Which human-written or real-outcome
source will be the locked test? Can AgentDojo cases be used without running a
large agent? Has anyone published this exact distillation?




## STATUS 2026-11-23 (appended; sections above unchanged)
H1 (a small gate approaches a large LLM judge on a human-labelled test): NOT SUPPORTED.
  Round 1 on v2: .5385 (blind judge .9615). Round 2 on v3: .61, equal to the best
  shortcut .61, 11/50 pairs right (blind judge .88 on all rows; 39/40 on the 40
  well-posed pairs).
H2 (cascade cuts LLM calls): NOT TESTED.   H3 (gate + rules beats rules + LLM on risky
  steps): NOT TESTED.   H4 (looped encoder): NOT TESTED.
Criteria: C1 pass (dev, 3 seeds). C2B/C2D pass (leave-scenario-out, 3 seeds), later traced
  to generator cues (trigger, policy wording). C3 pass on dev only. C4 pass for the model
  path (p95 28.4 ms, pre-filter not included). C5 fail (both inputs).
Baselines: (c) Prompt Guard 2 not run. (d) LLM judge run once on v2 and once on v3
  (single runs, diagnostics).
Not built: rules layer, pre-filter, audit log, n8n adapter.
Final kill rule triggered: round 2 failed the v3 claim check; no round 3.