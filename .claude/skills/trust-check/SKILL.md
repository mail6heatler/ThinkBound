---
name: trust-check
description: Validity checks to run before any ThinkBound experimental result (risk, tokens, accuracy, latency) is logged in the journal, PROGRESS.md or the paper. Use whenever a run finishes or a number is about to be reported.
---

# Trust check

Go through every check. Report each as pass / fail / not applicable, with the evidence (file, count, command).
A result with any failed check is logged as a `problem`, never as a `finding`, and never goes in the paper.

## Checks

1. **Run recorded**: a row exists in `notes/experiment-log.md` with run id, config path, model + revision, n questions, seed, vLLM version, git commit.
2. **No leakage**: no question (normalised text) appears in two of train / calibration / test; MATH-500 is test-only. Check from `splits.json`, don't assume.
3. **Grid order from train only**: the (τ, λ) ordering used by fixed-sequence testing was computed on the train split, not calibration or test.
4. **Probe from train only**: probe weights were fit on the train split.
5. **Splits**: realised risk is reported over ≥ 20 random calib/test splits (state the fraction of splits with risk ≤ ε, target ≥ 1 − δ).
6. **Loss definition**: loss = full-budget right and policy not right; abstain counts as not right. Wrong-but-accepted reported separately.
7. **Full cost**: token counts include read-out branches and probe/verifier cost.
8. **Grader checked**: answer parsing was hand-checked on ≥ 50 random checkpoints for this model/dataset (checklist item d3).
9. **Sample size sane**: n is large enough that ε is achievable at δ (with δ = 0.1, n = 500 allows ~1 loss at ε = 1%).
10. **Fixed hyperparameters**: ε, δ, the grid and the splits were not changed after seeing test results.
11. **Serving numbers only**: GPU model, vLLM version and settings, request rates and duration are recorded.

## Output

A short table of the checks, then one line: "Trusted — log as finding" or "Not trusted — log as problem: <reason>".
