# ThinkBound progress

Claude keeps this file and the pages below up to date, after asking you first (rules in `CLAUDE.md`). Last updated: **14 Dec 2026**.

## Project pages

Ctrl+click a link to open it in the browser. The pinned **ThinkBound artifacts** index links all four.

| Page | What it's for | Link |
| --- | --- | --- |
| Blackbox (the main explainer) | Paper, 🎯 Problem, 🔥 Why now, 📚 Reading (phase R), 🗓️ Timeline, 🧰 Toolkit, All pages, method walkthroughs and the calibration tabs (🎥 video, 🧮 how τ, λ, ε, δ get fixed, 🔬 inside calibration, 🎛️ ε, δ, τ, λ live) | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n |
| Task board | Phases P0–P8 and R, 43 tasks and their steps; tick steps, copy task ids to Claude | https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS |
| Reading guide | Phase R: the gap grid, the five claims with a toy quiz, our novelty, notes on each paper, the proof sketch, monthly arXiv scans | https://claude.ai/artifact/LwPBD9rteV6ZmPxdXQUeeF |
| Website | The dark, scrolling landing page | https://claude.ai/artifact/73hH1heRRN2JVDHJ9ykmfD |
| Artifacts index (pinned) | A launcher card for each of the four pages above | https://claude.ai/artifact/68d3Nx2zwYSJchXV5pJB6h |

**Gone, do not hunt for them again:** the lab journal (`9XUoPmAX…`), publication checklist (`775tnmLv…`) and start options (`5vNuuZ7b…`) returned "not found" on 29 Nov and again on 13 Dec. The **task board** replaces the journal and the checklist. The explainer's All pages tab still links the dead three; the `log-progress` skill was rewritten against the board on 14 Dec.

Local source: `ThinkBound.html` (explainer), plus `video.html`, `fixed.html`, `inside.html`, `live.html`. The task board, reading guide, website and index live only on claude.ai.

## Compute: free only

Laptop = CPU stages and writing. Kaggle free T4s (fp16, roughly 30 GPU-hours a week) = pilot, collection, probe, load test. Colab free = backup.
Models: R1-Distill-Qwen-1.5B on ~4K questions (main) and Qwen3-4B thinking on ~2K (second; replaces Qwen3-8B).

## Where we are now

- **Stage:** Pilot, phase P1. Setup (P0) finished 29 Nov; reading (phase R) runs alongside and is nearly done.
- **Focus:** Reading, not compute. On 7 Dec R.2 (Learn-then-Test + Conformal Risk Control, with the proof sketch) and R.3 (Dynasor, UAB, KV eviction, surveys) finished, and R.1's three core papers were read; the gap table and novelty paragraph are still drafts. No GPU run since `smoke-001`. All GPU work goes through one Kaggle notebook, **ThinkBound** (`notebooks/ThinkBound.ipynb`): set `RUN_TASKS`, Run All. vLLM 0.34.0 / torch 2.14.0 / transformers 5.20.2 pinned; `thinkbound.compat` fixes the vLLM warm-up bug (#49920) and the transformers 5 chat template for `collect` and `probe`.
- **Next up:**
  1. Pilot task 1.1: collect 200 train-split questions with read-outs at 1K–16K (new section in the ThinkBound notebook)
  2. Task 1.2: hand-check 50 read-outs against the grader, and decide what the caps count after `</think>` (the smoke test used all 2,048 tokens on an easy question)
  3. Finish R.1.4: read Tail-CRC (arXiv 2611.31065) and Nice Fold / Hero Call (arXiv 2605.11625), then finalise the gap table and the one-paragraph novelty
- **Blockers:** Free GPU quota limits collection speed, so collection must resume across Kaggle sessions. `vllm serve` (P5) needs its own launcher for bug #49920. The two December-scan papers could not be fetched on 7 Dec.

## Novelty in one line (as the explainer states it, 13 Dec)

ThinkBound is the first method where **one statistical promise** ("lose at most ε more answers than the full run") covers **where to start, when to stop and when to say "I don't know"** for each question, and where that promise is **checked inside a real serving system** (throughput, p50/p99, goodput, realised risk on served traffic).

**Built on, not claimed:** the guarantee against the full run via Learn-then-Test, certified early stopping, and KV continuation (Learning to Stop, arXiv 2606.30852 v3). Never claim certified stopping or KV continuation as ours.

**Before the claim can stand:** (1) the two December finds — Tail-CRC (arXiv 2611.31065) and Nice Fold / Hero Call (arXiv 2605.11625) — must not already do the start cap or the counted abstention under a promise; (2) the key test must pass: joint (τ, λ) uses fewer tokens than the best certified stop-only policy at the same ε. Knowing When to Quit (ICML 2026, arXiv 2604.18419) was read on 7 Dec and carries **no finite-sample certificate**, so abstention inside a certificate stays ours to claim.

## Checklist progress

Task board: **4 of 43 tasks done** (0.4, 0.5, R.2, R.3); R.1 and R.5 in progress; everything P1–P8 still to do. R.4 (title and novelty paragraph) is marked done in the explainer's Timeline but has no board card.
The old publication checklist page is gone; its last known count was 4 of 69 core items and 0 of 4 stretch items on 21 Nov.

## Recent entries

Kept here, because the lab journal page is gone.

| Date | Type | Entry |
| --- | --- | --- |
| 2026-12-13 | Progress | Pages reorganised: the explainer is now **Blackbox**, a Phase R reading guide page and a website page were added, and a pinned artifacts index links all four. Its novelty claim was rewritten as one promise covering start, stop and abstain, gated on the two December papers |
| 2026-12-07 | Progress | Phase R reading: R.1's three core papers, R.2 (LTT, CRC, proof sketch) and R.3 (one paragraph each) done; written up in the explainer's 📚 Reading tab and the reading guide; explainer gained Reading and All pages tabs |
| 2026-12-07 | Finding | December arXiv scan found two close papers — Tail-CRC (2611.31065) and Nice Fold / Hero Call (2605.11625) — neither readable yet (fetch failed), so the gap table stays a draft |
| 2026-11-29 | Progress | Setup (P0) finished. Task 0.5 done: Kaggle 2 × T4, private repo cloned with a read-only token, vLLM 0.34.0 stack pinned, dataset on Kaggle identical to data-002; smoke test smoke-001: boxed 12 correct, forced read-out at 256 tokens correct (conf 0.881), 914 tok/s for 32 requests |
| 2026-11-29 | Problem | GPU stack bugs fixed: vLLM 0.34.0 warm-up imports MiniMax-M3 code needing `cutlass` (#49920, stubbed); transformers 5 returns a dict from the chat template; probe loaded bf16 (T4 has none). New `thinkbound.compat`, collector test with a fake vLLM (16/16 tests) |
| 2026-11-29 | Progress | Task 0.4 done, run data-002: 11,995 questions (MATH train 7,495 + DeepScaleR 4,000 + MATH-500 500), train 4,598, 20 splits of 3,448 / 3,449, no leakage; empty answer keys fixed (git `da8ffb7`); `.venv` rebuilt on Python 3.15.2 |
| 2026-11-29 | Progress | Explainer: calibration pages merged as tabs that fit one screen, Present shows only the page, ε and δ explained through the bad-coin binomial |
| 2026-11-21 | Finding | Abstention also appears in "Knowing When to Quit" (ICML 2026); our abstention claim needs checking |
