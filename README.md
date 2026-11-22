<div align="center">

<img src="docs/landing/hero-desktop.png" alt="ThinkBound landing page" width="100%">

# ThinkBound

**Certified per-request reasoning budgets, from prefill to production serving**

*Think as long as it takes. Not a token more.*

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Stage](https://img.shields.io/badge/stage-0%20%C2%B7%20setup-F5A524)
![Compute](https://img.shields.io/badge/compute-free%20only%20(laptop%20%2B%20Kaggle%20T4)-20BEFF?logo=kaggle&logoColor=white)
![Serving](https://img.shields.io/badge/serving-vLLM-5CC8E0)
![Calibration](https://img.shields.io/badge/calibration-stdlib%20only-2EA043)
![Target](https://img.shields.io/badge/target-ICML%202027-8B5CF6)

[**Explainer**](https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n) ·
[The idea](#-the-idea) ·
[How a request runs](#-how-a-request-runs) ·
[Pipeline](#%EF%B8%8F-pipeline) ·
[Quick start](#-quick-start) ·
[Roadmap](#%EF%B8%8F-roadmap)

</div>

---

## 💡 The idea

Reasoning models spend most of their inference cost thinking, and most questions need far less than the full budget.
ThinkBound decides, **per request**, where to start on a ladder of token caps, when an answer is good enough,
when to keep thinking from the KV cache, and when to abstain. It is calibrated so that the accuracy lost against
the full-budget run stays within **ε** with probability at least **1 − δ**, and the savings are measured inside a
real serving system (vLLM), not only in token counts.

<p align="center">
  <img src="docs/assets/policy-ladder.svg" alt="Animated illustration: three requests on the 1K to 16K cap ladder" width="100%">
</p>

### The guarantee

$$
\Pr\big(R(\pi) \le \varepsilon\big) \ge 1 - \delta,
\qquad
R(\pi) = \Pr\big[\text{full budget right},\ \text{policy not right}\big]
$$

| Symbol | Meaning |
| :---: | --- |
| **τ** | start at the cheapest cap whose predicted success ≥ τ |
| **λ** | accept an answer when its score ≥ λ |
| **ε** | allowed excess error vs the full-budget run |
| **δ** | chance the guarantee fails because of an unlucky calibration draw |
| **caps** | 1K → 2K → 4K → 8K → 16K reasoning tokens; 16K is the full-budget reference |

> [!NOTE]
> Abstaining counts as *not right*, so it sits inside ε. Token cost includes the read-out branches and the probe.
> Wrong-but-accepted answers are reported separately, and realised risk is reported over 20+ random calibration/test splits, never one.

---

## 🔁 How a request runs

<p align="center">
  <img src="docs/assets/request-flow.svg" alt="How a request runs: probe, start cap, think, read out, accept, continue from the KV cache, or abstain" width="100%">
</p>

**Offline, once:** on the calibration split, fixed-sequence Learn-then-Test keeps every (τ, λ) pair whose excess
error is certified ≤ ε, and the cheapest certified pair is deployed.

### What is new

| | Guarantee vs full budget | Start budget per request | Continues from KV cache | Abstains | Tested under serving load |
| --- | :---: | :---: | :---: | :---: | :---: |
| Learning to Stop (arXiv, Nov 2026) | ✅ | ❌ | ✅ | ❌ | time per token only |
| Conformal Thinking (ICML 2026) | ✅ | ❌ | – | stops "unsolvable" | ❌ |
| Knowing When to Quit (ICML 2026) | – | – | – | learned threshold | – |
| Dynasor / Certaindex (NeurIPS 2025) | ❌ | adapts while reasoning | – | ends unpromising queries | ✅ |
| **ThinkBound (ours)** | ✅ | ✅ | ✅ | ✅ | ✅ risk re-measured |

<sub>– = not checked yet. Certified stopping and KV continuation are prior work (Learning to Stop); ThinkBound's claim is the certified start cap + abstention in one policy, and a serving-level check of the guarantee. <b>Key test:</b> joint (τ, λ) must use fewer tokens than the best certified stop-only policy at the same ε.</sub>

---

## ⚙️ Pipeline

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="Pipeline: data, collect, probe, evaluate, serve_bench and the files passed between them" width="100%">
</p>

| Step | Command | Runs on | Output (in `out_dir`, default `runs/dev`) |
| :---: | --- | :---: | --- |
| 1 | `python -m thinkbound.data --config configs/default.yaml` | CPU | `questions.jsonl`, `splits.json` |
| 2 | `python -m thinkbound.collect --config configs/default.yaml` | GPU + vLLM | `trajectories.jsonl` (expensive, run once, resumes) |
| 3 | `python -m thinkbound.probe --config configs/default.yaml` | GPU + HF | `probe_probs.json` |
| 4 | `python -m thinkbound.evaluate --config configs/default.yaml` | CPU | `report.json` + printed table |
| 5 | `python -m thinkbound.serve_bench --policy "tau=…,lam=…"` | GPU + vLLM | throughput, p50/p99, goodput *(skeleton, untested)* |

Step 2 is the expensive one: it is done once and cached, and every calibration experiment afterwards reuses it.

### Data and splits

<p align="center">
  <img src="docs/assets/data-splits.svg" alt="Data and splits: pool, train, 20 random calibration/test splits, MATH-500 test-only" width="100%">
</p>

Train, calibration and test never share a question. ε, δ, the grid and the splits are never changed after looking at test results.

---

## 🚀 Quick start

```bash
git clone https://github.com/mail6heatler/ThinkBound.git && cd ThinkBound
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/WSL: source .venv/bin/activate
pip install -e .            # core: data, policy, calibrate, evaluate, tests
pip install -e ".[gpu]"     # adds vllm, torch, transformers for collect/probe (Linux or WSL2 + CUDA)
python -m unittest discover -s tests
```

> [!TIP]
> vLLM does not run natively on Windows. Steps 2, 3 and 5 run in a free Kaggle notebook (T4, fp16); WSL2 on the laptop GPU is optional for debugging.
> **Free compute only**, no paid GPUs.

<details>
<summary><b>📁 Repository layout</b></summary>

```
ThinkBound/
├── ThinkBound.html          interactive explainer of the method
├── configs/default.yaml     models, budgets, datasets, ε/δ, policy grid
├── src/thinkbound/
│   ├── data.py              load + dedupe datasets, grade answers, make splits
│   ├── collect.py           ONE long trajectory per question with forced-answer checkpoints (vLLM)
│   ├── probe.py             prefill hidden-state features (HF) + per-cap success probe (PyTorch)
│   ├── policy.py            simulate a (τ, λ) policy on cached trajectories: loss, cost, restart vs continue
│   ├── calibrate.py         fixed-sequence Learn-then-Test, exact binomial p-values (no SciPy)
│   ├── evaluate.py          many random calib/test splits, baselines, realised risk, report
│   └── serve_bench.py       Poisson load test against a vLLM server (skeleton)
├── tests/                   unit tests (stdlib only, run anywhere)
├── paper/                   main.tex + refs.bib (swap in the venue's style file)
├── notes/                   experiment log and reading notes
├── docs/                    README figures and landing-page screenshots
├── PROGRESS.md              current status and next steps
├── CLAUDE.md                rules Claude follows in this project
└── .claude/                 settings, session-start hook, skills (log-progress, trust-check)
```

</details>

<details>
<summary><b>🧭 Key design decisions</b></summary>

- **Calibration matches deployment.** Each question gets one long trajectory. At every cap (1K, 2K, 4K, 8K, 16K)
  a short forced-answer branch reads out an answer; the main trajectory then continues. This is exactly what the
  online controller does with KV-cache continuation.
- **Valid selection over many policies.** Candidate (τ, λ) pairs are ordered on the *train* split, then tested in
  that order on the calibration split (fixed-sequence testing). Every certified policy is valid simultaneously,
  so deploying the cheapest certified one keeps the guarantee.
- **Loss = excess error:** the full-budget run was right and the policy was not (abstain counts as not right).
  Wrong-but-accepted rate is reported separately.
- **Sample size:** with δ = 0.1 and n = 500, ε = 1% tolerates at most one observed loss. Use n ≥ 2,000 or ε of 2–5%.

</details>

---

## 🗺️ Roadmap

<p align="center">
  <img src="docs/assets/roadmap.svg" alt="Roadmap: stages 0 to 10, currently at stage 0 (Setup)" width="100%">
</p>

About 10 weeks from Mon 23 Nov 2026, an estimate rather than a deadline. The full timeline (phases, subphases,
gates and "done when") is in the explainer's 🗓️ Timeline tab; live progress is in [PROGRESS.md](PROGRESS.md).

| | |
| --- | --- |
| **In scope** | two models (R1-Distill-Qwen-1.5B, Qwen3-4B thinking), one pool of math data, confidence and prefill-probe signals, serving benchmark, one shift test (GPQA) |
| **Stretch, only if ahead** | small external verifier, Dynasor baseline, AIME stress test |
| **Future work** | agents (compute per multi-step task), online recalibration under drift |
| **Venue** | ICML 2027; fallback an ICLR 2027 or COLM 2027 workshop, or TMLR (rolling), then an extended journal version |

The paper is meant to stay useful through about 2029.

---

## 📚 Cite

```bibtex
@misc{thinkbound,
  title  = {ThinkBound: Certified Per-Request Reasoning Budgets, from Prefill to Production Serving},
  author = {[AUTHORS]},
  year   = {[YEAR]},
  note   = {Preprint in preparation}
}
```

<div align="center">
<sub>Built on free compute · calibration in pure Python · measured where the cost is paid</sub>
</div>
