# ThinkBound progress

Claude keeps this file and the pages below up to date, after asking you first (rules in `CLAUDE.md`). Last updated: **21 Nov 2026**.

## Project pages

Ctrl+click a link to open it in the browser. All four are pinned in the claude.ai sidebar.

| Page | What it's for | Link |
| --- | --- | --- |
| Lab journal | What happened on which day, findings, decisions, current focus | https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo |
| Publication checklist | Everything needed to publish, as tick boxes | https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H |
| Start options | Machine audit and 4 free ways to run the GPU work | https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou |
| Explainer (the one main file) | Paper, 🎯 Problem, 🔥 Why now + references, 🗓️ Timeline (phases + subphases), 🧰 Toolkit, method walkthroughs | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n |

Local source: `ThinkBound.html` (explainer, incl. problem statement, timeline and toolkit). The other pages live only on claude.ai.

## Compute: free only

Laptop = CPU stages and writing. Kaggle free T4s (fp16, roughly 30 GPU-hours a week) = pilot, collection, probe, load test. Colab free = backup.
Models: R1-Distill-Qwen-1.5B on ~4K questions (main) and Qwen3-4B thinking on ~2K (second; replaces Qwen3-8B).

## Where we are now

- **Stage:** Setup, phase P0 of the timeline (Explainer → 🗓️ Timeline)
- **Focus:** Code on GitHub (https://github.com/mail6heatler/ThinkBound, commit `33740d8`) and package reinstalled as `thinkbound` (12/12 tests pass); next the dataset and Kaggle.
- **Next up:**
  1. Build the dataset on the laptop CPU (`thinkbound.data`) and log the counts
  2. You: verify the Kaggle account by phone so GPUs unlock
  3. You: switch the GitHub repo to private (it is public right now)
  4. Read Learning to Stop (v3 PDF), Conformal Thinking and Knowing When to Quit in full
- **Blockers:** Free GPU quota limits collection speed, so collection must resume across Kaggle sessions.

## Novelty in one line (after the 21 Nov finding)

Certified stopping and KV continuation are now prior work (Learning to Stop, arXiv 2606.30852 v3). ThinkBound's claim is a certified **start cap** + **abstention** in one policy, and a **serving-level check** of the guarantee (throughput, p99, goodput, realised risk on served traffic). Key test: joint (τ, λ) beats the best certified stop-only policy at the same ε. Abstention without a certificate exists in Knowing When to Quit (ICML 2026, arXiv 2604.18419; to verify), so our abstention claim is "abstention inside a certified guarantee".

## Checklist progress

4 of 69 core items done · 0 of 4 stretch items done.

## Recent journal entries

| Date | Type | Entry |
| --- | --- | --- |
| 2026-11-21 | Progress | Explainer: new header and a live (simulated) demo on the Paper tab |
| 2026-11-21 | Progress | Code on GitHub and package reinstalled as `thinkbound`: subphases 0.2 and 0.3 done (repo still public) |
| 2026-11-21 | Finding | Abstention also appears in "Knowing When to Quit" (ICML 2026); our abstention claim needs checking |
| 2026-11-21 | Progress | Explainer became the single main file (`ThinkBound.html`): Why now + references, Timeline (phases, subphases, gates), Toolkit |
| 2026-11-21 | Progress | Setup started: option A confirmed, git repo, `.venv` with 12/12 tests passing |
| 2026-11-21 | Progress | Problem statement merged into the explainer (🎯 Problem tab); start options rewritten for free compute |
| 2026-11-21 | Decision | Free compute only: laptop + Kaggle (Colab backup); Qwen3-4B replaces Qwen3-8B |
