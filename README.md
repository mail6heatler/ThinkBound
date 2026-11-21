# ThinkBound

**Paper title:** *ThinkBound: Certified Per-Request Reasoning Budgets, from Prefill to Production Serving*

Risk-controlled reasoning for LLMs: decide how many reasoning tokens each request gets, keep the
accuracy loss versus the full-budget model within ε (with probability ≥ 1 − δ), and measure the
savings inside a real serving system (vLLM), not only in token counts.

The problem statement, novelty, references, full A-to-Z timeline (phases and subphases) and toolkit live in one page: the explainer (`ThinkBound.html`, link below).

## Project pages

Current status, links and recent progress: [PROGRESS.md](PROGRESS.md). Claude keeps these up to date; its working rules are in [CLAUDE.md](CLAUDE.md).

- Lab journal: https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo
- Publication checklist: https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H
- Start options: https://claude.ai/artifact/5vNuuZ7bDFp722WPYKKvou
- Explainer: https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n (source: `ThinkBound.html`)

## Plan

The timeline (about 10 weeks with overlaps from Mon 23 Nov 2026, an estimate rather than a deadline) is the 🗓️ Timeline tab of the explainer,
with every phase, subphase, gate and "done when". Real progress is tracked in the lab journal and the publication checklist.
The paper is meant to stay useful through about 2029.

**Compute:** free only: laptop (CPU work, writing) + Kaggle free T4s (pilot, collection, probe, load test); Colab free as backup. No paid GPUs.
**In scope:** two models (R1-Distill-1.5B, Qwen3-4B), one pool of math data, confidence and prefill-probe signals, serving benchmark, one shift test.
**Stretch, only if ahead:** small external verifier, Dynasor baseline, AIME stress test.
**Future work (not in these 2 months):** agents (compute per multi-step task), online recalibration under drift.

Fallback if ICML is too tight: an ICLR 2027 or COLM 2027 workshop, or TMLR (rolling), then an extended journal version.

## Layout

```
ThinkBound/                 project folder
  ThinkBound.html   interactive explainer of the method
  configs/default.yaml      models, budgets, datasets, ε/δ, policy grid
  src/thinkbound/
    data.py                 load + dedupe datasets, grade answers, make splits
    collect.py              ONE long trajectory per question with forced-answer checkpoints (vLLM)
    probe.py                prefill hidden-state features (HF) + per-budget success probe (PyTorch)
    policy.py               simulate a (τ, λ) policy on cached trajectories: loss, cost, restart vs continue
    calibrate.py            fixed-sequence Learn-then-Test with exact binomial p-values (no SciPy)
    evaluate.py             many random calib/test splits, baselines, realised risk, report
    serve_bench.py          month-6 skeleton: Poisson load test against a vLLM server
  tests/                    unit tests (stdlib only, run anywhere)
  paper/main.tex, refs.bib  paper skeleton; swap in the venue's style file
  PROGRESS.md               current status, next steps, page links (Claude keeps it in sync)
  CLAUDE.md                 rules Claude follows in this project
  .claude/                  settings (permissions, session-start hook) and skills (log-progress, trust-check)
  notes/                    experiment log and reading notes
```

## Pipeline

```
1. data      python -m thinkbound.data      --config configs/default.yaml      # questions.jsonl + splits.json
2. collect   python -m thinkbound.collect   --config configs/default.yaml      # trajectories.jsonl (GPU, vLLM)
3. probe     python -m thinkbound.probe     --config configs/default.yaml      # probe_probs.json   (GPU, HF)
4. evaluate  python -m thinkbound.evaluate  --config configs/default.yaml      # report.json + printed table
```

Steps 1 and 4 need no GPU. Step 2 is the expensive one; it is done once and cached, and every
calibration experiment afterwards reuses it.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/WSL: source .venv/bin/activate
pip install -e .            # core (data, policy, calibrate, evaluate, tests)
pip install -e ".[gpu]"     # adds vllm, torch, transformers for collect/probe (Linux or WSL2 + CUDA)
python -m unittest discover -s tests
```

vLLM does not run natively on Windows. Steps 2–3 run in a free Kaggle notebook (T4, fp16); WSL2 on the laptop GPU is optional for debugging.

## Key design decisions

- **Calibration matches deployment.** Each question gets one long trajectory. At every cap
  (1K, 2K, 4K, 8K, 16K) a short forced-answer branch reads out an answer; the main trajectory then
  continues. This is exactly what the online controller does with KV-cache continuation.
- **Valid selection over many policies.** Candidate (τ, λ) pairs are ordered on the *train* split,
  then tested in that order on the calibration split (fixed-sequence testing). Every certified
  policy is valid simultaneously, so deploying the cheapest certified one keeps the guarantee.
- **Loss = excess error:** the full-budget run was right and the policy was not (abstain counts as
  not right). Wrong-but-accepted rate is reported separately.
- **Sample size:** with δ = 0.1 and n = 500, ε = 1% tolerates at most one observed loss. Use
  n ≥ 2,000 or ε of 2–5%.
