# ThinkBound — rules for Claude

Research project: *ThinkBound: Certified Per-Request Reasoning Budgets, from Prefill to Production Serving*.
Pick how many reasoning tokens each request gets, keep accuracy loss vs the full-budget run ≤ ε with probability ≥ 1 − δ,
and measure the savings inside a real vLLM server.

## Start of every session

1. `PROGRESS.md` is injected by the SessionStart hook. That's the "where were we".
2. If it may be stale, read the lab journal's `meta/now` doc and recent `entries` (ArtifactData) and sync PROGRESS.md.

## Ask before acting (the user's rule, 21 Nov 2026)

Never install anything, write or edit code or files, update or publish pages, or commit without the user's explicit go.
Describe the step, wait for approval, then do exactly that step. Approval for one step does not cover the next.
Read-only checks (listing files, reading code, `git status`) are fine without asking.

## Pages Claude maintains (Claude makes every change, after the user approves it)

| Page | URL | Data |
| --- | --- | --- |
| Lab journal | https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo | `meta/now` {stage, focus, next[], blockers[], updated}; `entries` {date, type, stage, title, body, nums, createdAt} |
| Publication checklist | https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H | `items` {sec, ord, text, why, tier core/stretch, done, doneAt, note} |
| Start options | https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou | static |
| Explainer: the one main file (Paper, Problem, Why now + references, Timeline, Toolkit, method walkthroughs) | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n | static; source `ThinkBound.html` (publish with `url` set to this link); keep Paper, Problem, Timeline and Toolkit in sync with the novelty position, the plan and the free-compute setup |

The old Claude Doc problem statement (https://claude.ai/artifact/EDHWFKFNrTLbjmEcTfgcKf) is superseded by the explainer's Problem tab; don't maintain it.

Novelty position (21 Nov 2026): certified stopping + KV continuation are prior work (Learning to Stop, arXiv 2606.30852 v3).
ThinkBound claims the certified start cap + abstention and the serving-level check of the guarantee. Re-scan arXiv before writing.

- After any step, finding, decision or problem, propose a log entry; once approved, run the `log-progress` skill (journal + now + checklist + PROGRESS.md together).
- Before logging any experimental result, run the `trust-check` skill.
- Only the explainer has a local source (`ThinkBound.html`). To change the journal, checklist or start options, read them with the Artifact tool by URL and republish with `url` set, never as a new artifact.
- Journal stages (index): 0 Setup, 1 Reading, 2 Pilot, 3 Full collection, 4 Probe + calibration, 5 Baselines, 6 Serving benchmark, 7 Shift test, 8 Writing, 9 Submission, 10 Release.

## Working rules

- The ~2-month plan is an estimate, not a deadline. Talk in stages and dependencies, not calendar weeks.
- Every number that reaches the journal or paper names its run id (row in `notes/experiment-log.md`) and config.
- The timeline (about 10 weeks from 23 Nov 2026, phases P0–P8 plus reading, gates G1–G7) lives in the explainer's Timeline tab; update subphase statuses there as work completes (with approval).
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
- System Python is 3.15.2 (was 3.14 until late Nov 2026): fine for the CPU parts. The project `.venv` was rebuilt on it on 29 Nov 2026 (`pip install -e .`, datasets 5.2.0); run CPU commands with `.venv\Scripts\python.exe`. GPU code runs in Kaggle notebooks (their own Python).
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
