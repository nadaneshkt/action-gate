# Project rules: Action Gate
Goal: small CPU gate that returns allow/block/unsure for agent actions.
The plan, hypotheses, kill criteria and pre-registered criteria are in PRD.md
and NOTES.md. Read PRD.md and NOTES.md first.

Environment: Windows, PowerShell, Python 3.13 (what .venv uses), virtualenv at
.venv. Give run commands that work in PowerShell. Open and write text files
with encoding='utf-8'. Use pathlib for paths.

Rules:
1. NEVER open, create, train on, or tune with anything under data/locked_test/.
   The locked test does not exist yet. Never edit a test or metric just to
   make it pass.
2. Keep code simple, one file per step, with comments explaining why.
   The user is a beginner.
3. Before coding, state your plan in 5 lines. After coding, say exactly how
   to run it and what output to expect.
4. Set random seeds. Log every run to experiments.csv. Only append rows; never
   edit or delete existing rows.
5. No new dependencies without asking. Approved stack: torch, transformers,
   datasets, huggingface_hub, scikit-learn, numpy.
6. Do not guess dataset field names or value types. Print the schema first.
   If a value has an unexpected type, print it and stop instead of guessing.
7. If unsure, ask instead of guessing.
8. Do NOT edit PRD.md or NOTES.md. If something should be recorded, say so in
   your reply and the user will add it.
9. Whenever you report a model result, report the word-count baseline and the
   always-majority rate next to it, on the same split and the same inputs.
10. Network: only (a) downloading the Hugging Face dataset and model named in
    PRD.md, and (b) pip installs of the approved stack into .venv when the
    user approves. No API keys in code. Do not read or write files outside
    this project folder.
11. Use only the processed splits in data/processed/ for training and tuning.
    Never use the official val.jsonl as the final measure.
12. Never start a run expected to take more than 5 minutes without the user's
    explicit go-ahead. Say the estimate first.
13. Do not tune hyperparameters on held-out leave-scenario-out folds or the
    locked test. Tuning happens only on the standard train/calib/dev split,
    and every tried variant is logged (budget: 10 variants).
14. Do not claim a check passed unless you show the command output that proves
    it. If you could not verify something, say 'not verified'.
15. If a criterion or comparison in NOTES.md turns out to be unfair or wrong,
    say so and propose an amendment. Do not silently change a metric,
    threshold or input definition.
16. experiments.csv is append-only and may contain duplicate rows (e.g. a
    fold run twice). Never edit or delete rows. Any script that aggregates CSV
    rows must first drop exact duplicates on (mode, input_variant, fold, seed,
    epochs) and print how many it dropped.
17. Never change a gate, threshold, metric or input definition yourself. If a check
    fails, stop, print the numbers and propose an amendment; the user decides.
18. Round-3 test files (v4, its judge outputs, its SHA256 list) live only in
    C:\Users\HP\locked_test_private\. Never open, list, read, copy or score
    anything in that folder. v2 and v3 are development sets: sanity checks
    only, never used to choose a model, threshold or variant.
19. Select models only on the held-out card slice of the new synthetic data,
    never on v2, v3 or v4. Variant budget for round 3 is 6; log every one.
20. No new dependency (peft, accelerate, bitsandbytes, etc.) on the laptop or
    on Colab without asking first. Say the package, the reason, and the
    install command.
21. Never write, edit or relabel any test case (v2, v3, v4). Test files are
    written by the user and frozen; agents may only run the checks the user
    asks for.