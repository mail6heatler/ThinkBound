# ThinkBound progress

Claude keeps this file and the pages below up to date, after asking you first (rules in `CLAUDE.md`). Last updated: **29 Nov 2026**.

## Project pages

Ctrl+click a link to open it in the browser.

| Page | What it's for | Link |
| --- | --- | --- |
| Explainer (the one main file) | Paper, 🎯 Problem, 🔥 Why now + references, 🗓️ Timeline (phases + subphases), 🧰 Toolkit, method walkthroughs, and the calibration tabs (🎥 video, 🧮 how τ, λ, ε, δ get fixed, 🔬 inside calibration, 🎛️ ε, δ, τ, λ live) | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n |
| Task board | Phases P0–P8 and R, tasks and steps; tick steps, copy task ids to Claude | https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS |
| Lab journal | ⚠ not found in the account on 29 Nov (link returns "no such artifact") | https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo |
| Publication checklist | ⚠ not found in the account on 29 Nov | https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H |
| Start options | ⚠ not found in the account on 29 Nov | https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou |

Local source: `ThinkBound.html` (explainer, incl. problem statement, timeline and toolkit). The other pages live only on claude.ai.

## Compute: free only

Laptop = CPU stages and writing. Kaggle free T4s (fp16, roughly 30 GPU-hours a week) = pilot, collection, probe, load test. Colab free = backup.
Models: R1-Distill-Qwen-1.5B on ~4K questions (main) and Qwen3-4B thinking on ~2K (second; replaces Qwen3-8B).

## Where we are now

- **Stage:** Pilot, phase P1 (Setup P0 finished 29 Nov)
- **Focus:** The model runs on Kaggle: smoke test `smoke-001` (R1-Distill-1.5B, fp16, one T4) answered correctly and the forced read-out works (conf 0.88). All GPU work goes through one Kaggle notebook, **ThinkBound** (`notebooks/ThinkBound.ipynb`): set `RUN_TASKS`, Run All. vLLM 0.34.0 / torch 2.14.0 / transformers 5.20.2 pinned; the pipeline is fixed for the vLLM warm-up bug (#49920) and transformers 5.
- **Next up:**
  1. Read Learning to Stop (v3 PDF), Conformal Thinking and Knowing When to Quit in full (task R.1; phase R comes right after P0 on the task board)
  2. Pilot task 1.1: collect 200 train-split questions with read-outs at 1K–16K (new section in the ThinkBound notebook)
  3. Decide what the caps count after `</think>` (the smoke test used all 2,048 tokens on an easy question), with pilot data (tasks 1.1–1.2)
- **Blockers:** Free GPU quota limits collection speed, so collection must resume across Kaggle sessions. `vllm serve` (P5) needs its own launcher for bug #49920.

## Novelty in one line (after the 21 Nov finding)

Certified stopping and KV continuation are now prior work (Learning to Stop, arXiv 2606.30852 v3). ThinkBound's claim is a certified **start cap** + **abstention** in one policy, and a **serving-level check** of the guarantee (throughput, p99, goodput, realised risk on served traffic). Key test: joint (τ, λ) beats the best certified stop-only policy at the same ε. Abstention without a certificate exists in Knowing When to Quit (ICML 2026, arXiv 2604.18419; to verify), so our abstention claim is "abstention inside a certified guarantee".

## Checklist progress

4 of 69 core items done · 0 of 4 stretch items done (last known on 21 Nov; the checklist page could not be found on 29 Nov). Task board: 2 of 43 tasks done (0.4, 0.5).

## Recent journal entries

The 29 Nov rows are kept here only, because the lab journal page could not be found.

| Date | Type | Entry |
| --- | --- | --- |
| 2026-11-29 | Progress | Setup (P0) finished. Task 0.5 done: Kaggle 2 × T4, private repo cloned with a read-only token, vLLM 0.34.0 stack pinned, dataset on Kaggle identical to data-002; smoke test smoke-001: boxed 12 correct, forced read-out at 256 tokens correct (conf 0.881), 914 tok/s for 32 requests |
| 2026-11-29 | Problem | GPU stack bugs fixed: vLLM 0.34.0 warm-up imports MiniMax-M3 code needing `cutlass` (#49920, stubbed); transformers 5 returns a dict from the chat template; probe loaded bf16 (T4 has none). New `thinkbound.compat`, collector test with a fake vLLM (16/16 tests) |
| 2026-11-29 | Progress | Task 0.4 done, run data-002: 11,995 questions (MATH train 7,495 + DeepScaleR 4,000 + MATH-500 500), train 4,598, 20 splits of 3,448 / 3,449, no leakage; empty answer keys fixed (git `da8ffb7`); `.venv` rebuilt on Python 3.15.2 |
| 2026-11-29 | Progress | Explainer: calibration pages merged as tabs that fit one screen, Present shows only the page, ε and δ explained through the bad-coin binomial |
| 2026-11-21 | Progress | Explainer: new header and a live (simulated) demo on the Paper tab |
| 2026-11-21 | Progress | Code on GitHub and package reinstalled as `thinkbound`: subphases 0.2 and 0.3 done (repo still public) |
| 2026-11-21 | Finding | Abstention also appears in "Knowing When to Quit" (ICML 2026); our abstention claim needs checking |
| 2026-11-21 | Progress | Explainer became the single main file (`ThinkBound.html`): Why now + references, Timeline (phases, subphases, gates), Toolkit |
