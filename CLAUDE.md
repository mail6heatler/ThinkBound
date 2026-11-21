# ThinkBound — rules for Claude

Research project: *ThinkBound: Certified Reasoning Compute at Serving Time via Risk-Controlled KV-Cache Continuation*.
Pick how many reasoning tokens each request gets, keep accuracy loss vs the full-budget run ≤ ε with probability ≥ 1 − δ,
and measure the savings inside a real vLLM server.

## Start of every session

1. `PROGRESS.md` is injected by the SessionStart hook. That's the "where were we".
2. If it may be stale, read the lab journal's `meta/now` doc and recent `entries` (ArtifactData) and sync PROGRESS.md.

## Pages Claude maintains (the user never edits them; Claude does, every time)

| Page | URL | Data |
| --- | --- | --- |
| Lab journal | https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo | `meta/now` {stage, focus, next[], blockers[], updated}; `entries` {date, type, stage, title, body, nums, createdAt} |
| Publication checklist | https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H | `items` {sec, ord, text, why, tier core/stretch, done, doneAt, note} |
| Start options | https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou | static |
| Explainer (incl. the problem statement, 🎯 Problem tab) | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n | static; source `Risk-Controlled-Reasoning-Interactive.html`; keep its Paper and Problem tabs in sync with the novelty position and the free-compute plan |

The old Claude Doc problem statement (https://claude.ai/artifact/EDHWFKFNrTLbjmEcTfgcKf) is superseded by the explainer's Problem tab; don't maintain it.

Novelty position (21 Nov 2026): certified stopping + KV continuation are prior work (Learning to Stop, arXiv 2606.30852 v3).
ThinkBound claims the certified start cap + abstention and the serving-level check of the guarantee. Re-scan arXiv before writing.

- After any step, finding, decision or problem, run the `log-progress` skill (journal + now + checklist + PROGRESS.md together).
- Before logging any experimental result, run the `trust-check` skill.
- Page sources are in `pages/`. Republish with `url` set to the URL above, never as a new artifact.
- Journal stages (index): 0 Setup, 1 Reading, 2 Pilot, 3 Full collection, 4 Probe + calibration, 5 Baselines, 6 Serving benchmark, 7 Shift test, 8 Writing, 9 Submission, 10 Release.

## Working rules

- The ~2-month plan is an estimate, not a deadline. Talk in stages and dependencies, not calendar weeks.
- Every number that reaches the journal or paper names its run id (row in `notes/experiment-log.md`) and config.
- Never change ε, δ, the grid or the splits after looking at test results. If a change is needed, log it as a decision and rerun.
- Never delete experiment-log rows; mark failed runs as failed with the reason.

## Commands

```bash
python -m unittest discover -s tests          # stdlib-only tests, run anywhere
python -m thinkbound.data      --config configs/default.yaml   # CPU: questions.jsonl + splits.json
python -m thinkbound.collect   --config configs/default.yaml   # GPU + vLLM: trajectories.jsonl (expensive, run once)
python -m thinkbound.probe     --config configs/default.yaml   # GPU + HF: probe_probs.json
python -m thinkbound.evaluate  --config configs/default.yaml   # CPU: report.json + table
```

Outputs go to `out_dir` from the config (`runs/dev` by default; `runs/` is git-ignored).

## Environment

- **Free compute only.** No paid GPUs, ever. Laptop = CPU stages + writing; Kaggle free T4s (fp16, ~30 GPU-h/week) = pilot, collection, probe, load test; Colab free = backup.
- Models: R1-Distill-Qwen-1.5B (main, ~4K q) and Qwen3-4B thinking (second, ~2K q). Collection must resume across Kaggle sessions.
- Windows 11 laptop: RTX 3060 Laptop **6 GB VRAM**, **7.4 GB RAM**: debugging only.
- System Python is 3.14: fine for the CPU parts. GPU code runs in Kaggle notebooks (their own Python).
- vLLM does not run natively on Windows; WSL2 Ubuntu (not installed) is optional for laptop-GPU debugging.

## Method invariants (never break)

- Train split only: probe training and the **ordering** of the (τ, λ) grid. Calibration split only: the fixed-sequence tests.
- Train / calibration / test never share a question (dedupe by normalised text; MATH-500 stays test-only).
- Calibration matches deployment: one long trajectory per question, forced-answer read-out branches at each cap, main run continues.
- Loss = excess error: full-budget run was right and the policy was not (abstain counts as not right). Report wrong-but-accepted separately.
- Token cost includes read-out branches and probe/verifier cost.
- Realised risk is reported over 20+ random calib/test splits, never one.
- `calibrate.py` stays stdlib-only (exact binomial, no SciPy).

## Notation (same meaning in code, pages and paper)

- **τ**: start at the cheapest cap whose predicted success ≥ τ. **λ**: accept an answer when its score ≥ λ.
- **ε**: allowed excess error vs the full-budget run. **δ**: failure probability of the guarantee over the calibration draw.
- **Budgets / caps**: 1K, 2K, 4K, 8K, 16K reasoning tokens; the last is the full-budget reference.
- **n**: calibration questions. With δ = 0.1, n = 500 tolerates ~1 loss at ε = 1%; use n ≥ 2,000 or ε of 2–5%.

## Don'ts

- Don't commit `runs/`, datasets, trajectories, tokens or `.env`.
- Don't use the README's old dates as deadlines.
