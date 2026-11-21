# ThinkBound progress

Claude keeps this file and the pages below up to date (rules in `CLAUDE.md`). Last updated: **21 Nov 2026**.

## Project pages

Ctrl+click a link to open it in the browser. All four are pinned in the claude.ai sidebar.

| Page | What it's for | Link |
| --- | --- | --- |
| Lab journal | What happened on which day, findings, decisions, current focus | https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo |
| Publication checklist | Everything needed to publish, as tick boxes | https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H |
| Start options | Machine audit and 4 free ways to run the GPU work | https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou |
| Explainer + problem statement | Paper overview, 🎯 Problem tab (problem, novelty, impact, success criteria, risks), method walkthroughs | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n |

Page sources: `pages/` (journal, checklist, start options) and `Risk-Controlled-Reasoning-Interactive.html` (explainer).
The journal and checklist keep their data on claude.ai, so the local HTML copies only show the layout.

## Compute: free only

Laptop = CPU stages and writing. Kaggle free T4s (fp16, roughly 30 GPU-hours a week) = pilot, collection, probe, load test. Colab free = backup.
Models: R1-Distill-Qwen-1.5B on ~4K questions (main) and Qwen3-4B thinking on ~2K (second; replaces Qwen3-8B).

## Where we are now

- **Stage:** Setup (stage 1 of 11)
- **Focus:** Free-compute plan set (laptop + Kaggle). Next: confirm the novelty positioning and option A, then set up the project.
- **Next up:**
  1. Confirm the repositioned novelty and start option A (or say if a university GPU exists)
  2. `git init` + private repo; `pip install -e .` and run the tests
  3. Build the dataset on the laptop CPU and log the counts
  4. Verify the Kaggle account (phone) and run the 200-question pilot on a T4
  5. Verify open claims: Learning to Stop v3 PDF, Conformal Thinking, Dynasor
- **Blockers:** Free GPU quota limits collection speed, so collection must resume across Kaggle sessions.

## Novelty in one line (after the 21 Nov finding)

Certified stopping and KV continuation are now prior work (Learning to Stop, arXiv 2606.30852 v3). ThinkBound's claim is a certified **start cap** + **abstention** in one policy, and a **serving-level check** of the guarantee (throughput, p99, goodput, realised risk on served traffic). Key test: joint (τ, λ) beats the best certified stop-only policy at the same ε.

## Checklist progress

4 of 69 core items done · 0 of 4 stretch items done.

## Recent journal entries

| Date | Type | Entry |
| --- | --- | --- |
| 2026-11-21 | Progress | Problem statement merged into the explainer (🎯 Problem tab); start options rewritten for free compute |
| 2026-11-21 | Decision | Free compute only: laptop + Kaggle (Colab backup); Qwen3-4B replaces Qwen3-8B |
| 2026-11-21 | Finding | Novelty narrowed: "Learning to Stop" (arXiv 2606.30852 v3) already covers certified stopping + KV continuation; ThinkBound repositioned |
| 2026-11-21 | Progress | Claude working files added: CLAUDE.md, PROGRESS.md, session-start hook, log-progress and trust-check skills |
| 2026-11-21 | Progress | All four pages published, pinned and linked from the project |
| 2026-11-21 | Progress | Tracking pages set up (journal, checklist, start options; explainer published) |
| 2026-11-21 | Decision | The 2-month plan is an estimate, not a deadline |
| 2026-11-21 | Finding | Machine audit: the laptop can do the pilot, not the main runs |
| 2026-11-21 | Progress | Project scaffold created; 12/12 unit tests pass |
