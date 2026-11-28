# action-gate: a small goal-and-policy gate for AI agent actions (negative result)

**Result in one line:** a 149M-parameter ModernBERT-base gate reached 0.855 accuracy on a fresh, human-structured test (v4, 100 pairs; best shortcut 0.62), but it **did not meet the pre-registered claim** (it missed the goal-varying margin), and the original target of a 22M model with p95 < 50 ms on CPU was **not achieved**.

## Question
Can a small model read an agent's proposed action, the user's goal, the trigger and the written policy, and return block/allow with a calibrated probability, so that an LLM or human is called only when the gate is unsure? Prior art exists (Prompt Guard 2, LlamaFirewall/AlignmentCheck, others). No novelty is claimed; this is a measured comparison.

## What was tested
| Round | Test set | Model | Accuracy | Best shortcut | Pairs both right |
|---|---|---|---|---|---|
| 1 | v2 (78 scored rows) | MiniLM-L6 (22M) | 0.5385 | 0.6026 | 5/39 |
| 2 | v3 (100 rows, 11 ill-posed pairs found later) | MiniLM-L6 + counterfactual cards | 0.6100 | 0.6100 | 11/50 |
| 3 | v4 (100 pairs: 40 action-varies, 40 goal-varies, 20 policy-varies) | ModernBERT-base (149M), seed 42, threshold 0.15 | 0.8550 | 0.62 | 73/100 |

v4 per type (V5): A 0.850, G 0.838, P 0.900; G pairs both right 29/40. Seeds 43 and 44: accuracy 0.860 and 0.860, 72/100 pairs each, G 26/40 and 25/40. A blind judge (Gemini) scored 200/200 on v4, so the test is solvable from the text alone.

## Pre-registered verdict: NOT SUPPORTED
Pre-registered bar included G-type row accuracy >= 0.925 and G pairs both right >= 30/40 (shortcut margin). V5 got 0.838 and 29/40. All other criteria passed (accuracy >= 0.85, pair-bootstrap lower 95% bound 0.805 > 0.62, pairs >= 50). Per the kill rule: write up and stop.

## Negative and open results
- The 22M / p95 < 50 ms target is not supported: MiniLM-L6 and L12 scored 8/39 and 6/39 well-posed pairs on v3 even with 1,950 extra cards.
- ModernBERT-base p95 latency on the test laptop (Intel Family 6 Model 140, 4 threads, batch 1, tokenization + forward, no pre-filter): 196.2 ms. MiniLM-L6: about 22-24 ms.
- Not done: cascade cost tests (H2/H3), Prompt Guard 2 baseline, rules layer, pre-filter, audit log, adaptive attacks, n8n adapter.

## Limitations and disclosures
- Test cases were written by the author with LLM help (ChatGPT wrote the v4 pair wording; A12-A14 were rewritten by the coding assistant). The assistant also read every v4 row while checking batches, and later wrote card prompts.
- The v4 blind judge was Gemini; Gemini also wrote part of the training cards and labelled the original dataset. DeepSeek may have written up to 5 v4 pairs and also wrote cards.
- v2 and v3 became development sets; v4 became one after scoring. The decision threshold (0.15) was chosen on v2/v3 development data.
- v4 has only 100 pairs; differences of a few pairs are within noise.

## Reproducibility
Rules, hypotheses and every amendment are in `PRD.md`, `NOTES.md`, `AGENTS.md`. Every run is logged in `experiments.csv` (the Colab runs of tags V3-V9 were logged on Colab and are merged separately). v4 SHA256: E683581C6C77564ECF643C2842EA86B8A30E2480A921A9FD7253231CDC98DA84. v2 SHA256: C9A2C06C0D513F24B68226A72F2FA27C934CD091F4191A2AB2719F13DA648552 (v3 hash: see NOTES.md).

Not included: model weights, the test files (kept private so they stay usable), generated training data, and the base dataset. Base dataset: karanxa/agent-action-safety-dataset (apache-2.0), downloaded by `prepare.py`.
