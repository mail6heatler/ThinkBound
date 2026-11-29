# Experiment log

One entry per run. Never delete entries; mark failed runs as failed and say why.

| Date | Run id | Config | Model | n questions | What changed | Result (risk / tokens / acc) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | dev-001 | configs/default.yaml | R1-Distill-1.5B | 200 (pilot) | first collect | | check answer parsing on 20 samples by hand |
| 2026-11-29 | data-001 | configs/default.yaml (split seed 0) | none (CPU data step) | 11,997 | first dataset build, git 95e1c22 | superseded: 2 MATH-train questions (5341, 5343) had an empty answer key (empty `\boxed{}` in the source) | rebuilt as data-002; nothing used these splits |
| 2026-11-29 | data-002 | configs/default.yaml (split seed 0) | none (CPU data step) | 11,995 = MATH train 7,495 + DeepScaleR 4,000 + MATH-500 500 | empty answer keys skipped (git da8ffb7) | pool 11,495 → train 4,598 (40.0%); 20 splits of calib 3,448 / test 3,449; MATH-500 test-only (500) | laptop CPU, Python 3.15.2, datasets 5.2.0, numpy 2.5.5, pyarrow 26.0.1; 38 s; dropped: MATH train 1 duplicate + 4 no/empty answer, DeepScaleR 236 duplicates of MATH train (read 4,236 rows); 0 text overlap between piles in all 20 splits; MATH-500 ∩ pool = 0; rebuild reproducible: questions.jsonl sha1 9504eacb8336, splits.json sha1 bdf6409a2286 (Windows CRLF); content hashes with LF line endings dc1e83f6120e / 122924f1ffe2, matched exactly by a rebuild on Kaggle (Python 3.13.16, datasets 4.8.5, git 06e9cea) |
| 2026-11-29 | smoke-001 | configs/default.yaml + Kaggle notebook ThinkBound, section 0.5.4 | R1-Distill-Qwen-1.5B, fp16, 1 × T4 | 1 question ("15% of 80", gold 12) | first GPU run: vllm 0.34.0, torch 2.14.0 (CUDA 13.0), transformers 5.20.2, triton 3.8.0, math-verify 0.9.0; seed 0, T 0.6, top-p 0.95, max_model_len 18000, prefix caching; engine in-process; attention TRITON_ATTN | full run boxed 12, correct, `</think>` seen, but used all 2,048 tokens (keeps explaining after `</think>`); forced read-out at 256 tokens: 12, correct, conf 0.881; 54 tok/s (1 request), 914 tok/s (32 × 512) | not a result for the paper, a setup check. Needed 3 fixes: kernel import path, vLLM bug #49920 stub, transformers 5 chat-template dict (git d367afb). Speeds are hints only (task 1.4). Open question for pilot 1.1/1.2: what the caps count after `</think>` |

## Checklist before trusting a result

- [ ] Answer parser checked by hand on at least 50 random checkpoints
- [ ] No question appears in two of train / calib / test (dedupe by normalised text)
- [ ] Policy grid order fixed on train only, never on calib or test
- [ ] Realised risk reported over 20+ random splits, not one
- [ ] Token cost includes read-out branches and verifier/probe cost
- [ ] Seeds, model revision and vLLM version written in the run folder
