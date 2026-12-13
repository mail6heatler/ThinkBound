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
| Blackbox: the one main explainer (Paper, Problem, Why now + references, Reading, Timeline, Toolkit, All pages, method walkthroughs) | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n | static; source `ThinkBound.html` (publish with `url` set to this link); keep Paper, Problem, Reading, Timeline and Toolkit in sync with the novelty position, the plan and the free-compute setup |
| Task board (replaces the journal and the checklist) | https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS | `tasks` {code, title, phase, col todo/doing/done, order, doneWhen, doneAt, nextStep, notes, steps[{sid, t, done}]} |
| Reading guide (phase R: gap grid, five claims, per-paper notes, proof sketch, arXiv scans) | https://claude.ai/artifact/LwPBD9rteV6ZmPxdXQUeeF | static, no local source |
| Website (dark landing page) | https://claude.ai/artifact/73hH1heRRN2JVDHJ9ykmfD | static, no local source |
| Artifacts index (pinned launcher for the four pages above) | https://claude.ai/artifact/68d3Nx2zwYSJchXV5pJB6h | static, no local source |

Gone, confirmed 29 Nov and again 13 Dec 2026 — don't look for them or recreate them: the lab journal (`9XUoPmAX…`), the publication checklist (`775tnmLv…`) and the start options (`5vNuuZ7b…`). Progress now lives on the **task board** and in `PROGRESS.md`. The old Claude Doc problem statement (https://claude.ai/artifact/EDHWFKFNrTLbjmEcTfgcKf) is superseded by the explainer's Problem tab; don't maintain it.

Novelty position (13 Dec 2026, as the explainer's Paper tab states it): one promise — lose at most ε more answers than the full run —
covers where to start, when to stop and when to abstain per question, and is re-checked inside a real server. Certified stopping and KV
continuation are prior work (Learning to Stop, arXiv 2606.30852 v3) and are built on, never claimed. Knowing When to Quit (arXiv 2604.18419,
read 7 Dec) has no finite-sample certificate. The claim is gated on reading Tail-CRC (2611.31065) and Nice Fold / Hero Call (2605.11625),
and on the key test: joint (τ, λ) under the best certified stop-only policy at the same ε. Re-scan arXiv before writing.

- After any step, finding, decision or problem, propose a log entry; once approved, run the `log-progress` skill (task board card + `PROGRESS.md` + `notes/experiment-log.md` + the explainer's Timeline together).
- Before logging any experimental result, run the `trust-check` skill.
- Only the explainer has a local source (`ThinkBound.html`, plus `video.html`, `fixed.html`, `inside.html`, `live.html`). The task board, reading guide, website and index live only on claude.ai: read them with the Artifact tools by slug and republish with `url` set, never as a new artifact. Task state is in the board's `tasks` collection — read it with `db_list`/`db_query`, write it with `db_write`.
- Board phases: P0 Setup, R Reading & related work (right after P0), P1 Pilot, P2 Collection, P3 Probe + calibration, P4 Baselines, P5 Serving benchmark, P6 Shift test, P7 Writing, P8 Submission + release.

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
