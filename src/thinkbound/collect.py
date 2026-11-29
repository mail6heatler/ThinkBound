"""Collect ONE continued reasoning trajectory per question, with an answer read-out at every cap.

At each cap the main trajectory is paused, a COPY gets a forced-answer string appended and a
short greedy branch reads out the answer (with token log-probs for a confidence score). The main
trajectory then continues from where it was. With prefix caching on, vLLM reuses the KV cache
for both the branch and the continuation, which is exactly the online procedure.

Run on Linux/WSL2 with a CUDA GPU:
    python -m thinkbound.collect --config configs/default.yaml [--limit 200]
Resumable: questions already in trajectories.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import yaml

from thinkbound.compat import chat_prompt_ids, patch_vllm_warmup
from thinkbound.data import is_correct, last_boxed, read_forced_answer

RESTATE = "\n\nThe final answer is \\boxed{"   # used when the model already finished on its own


def _answer_span_conf(tok, token_ids, logprobs) -> tuple[str | None, float, int]:
    """Decode the branch up to the closing brace; return (answer, exp(mean logprob), n_tokens)."""
    lps: list[float] = []
    for m, (tid, lp) in enumerate(zip(token_ids, logprobs or []), start=1):
        lps.append(lp[tid].logprob if lp and tid in lp else 0.0)
        ans = read_forced_answer(tok.decode(token_ids[:m]))
        if ans is not None:
            return ans, math.exp(sum(lps) / len(lps)), m
    return None, 0.0, len(token_ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (pilot)")
    ap.add_argument("--save-text", action="store_true", help="also save trajectory text (for trajectory probes)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    # engine in this process, so the warm-up workaround below applies to it (vLLM 0.34.0 bug #49920)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    patch_vllm_warmup()
    from vllm import LLM, SamplingParams

    def tokens(ids: list[int]) -> dict:
        return {"prompt_token_ids": ids}

    out = Path(cfg["out_dir"])
    qs = [json.loads(l) for l in open(out / "questions.jsonl", encoding="utf-8")]
    if args.limit:
        qs = qs[: args.limit]
    traj_path = out / "trajectories.jsonl"
    done = {json.loads(l)["qid"] for l in open(traj_path, encoding="utf-8")} if traj_path.exists() else set()
    qs = [q for q in qs if q["qid"] not in done]
    print(f"{len(qs)} questions to collect ({len(done)} already done)")

    llm = LLM(model=cfg["model"], dtype=cfg.get("dtype", "float16"), max_model_len=cfg["max_model_len"],
              enable_prefix_caching=True, seed=cfg["sampling"]["seed"])
    tok = llm.get_tokenizer()
    force_ids = tok.encode(cfg["force_answer"], add_special_tokens=False)
    restate_ids = tok.encode(RESTATE, add_special_tokens=False)
    eos = tok.eos_token_id
    s = cfg["sampling"]
    branch_sp = SamplingParams(max_tokens=cfg["answer_max_tokens"], temperature=0.0, logprobs=1)

    bs = cfg.get("batch_size", 256)
    for b0 in range(0, len(qs), bs):
        batch = qs[b0:b0 + bs]
        n = len(batch)
        prompts = [chat_prompt_ids(tok, q["problem"] + cfg["prompt_suffix"]) for q in batch]
        gen: list[list[int]] = [[] for _ in range(n)]
        finished = [False] * n
        cps: list[list[dict]] = [[] for _ in range(n)]
        prev = 0
        for cap in cfg["budgets"]:
            active = [i for i in range(n) if not finished[i]]
            if active:
                sp = SamplingParams(max_tokens=cap - prev, temperature=s["temperature"], top_p=s["top_p"])
                outs = llm.generate([tokens(prompts[i] + gen[i]) for i in active], sp, use_tqdm=False)
                for i, o in zip(active, outs):
                    c = o.outputs[0]
                    ids = list(c.token_ids)
                    if c.finish_reason == "stop":
                        finished[i] = True
                        if ids and ids[-1] == eos:
                            ids = ids[:-1]
                    gen[i].extend(ids)
            prev = cap
            # read-out branches (forced for unfinished, restate for finished)
            branch_inputs = [tokens(prompts[i] + gen[i] + (restate_ids if finished[i] else force_ids))
                             for i in range(n)]
            bouts = llm.generate(branch_inputs, branch_sp, use_tqdm=False)
            for i, o in enumerate(bouts):
                c = o.outputs[0]
                ans, conf, m = _answer_span_conf(tok, list(c.token_ids), c.logprobs)
                if finished[i]:  # prefer the answer the model wrote itself
                    own = last_boxed(tok.decode(gen[i]))
                    ans = own if own is not None else ans
                cps[i].append({"cap": cap, "tokens_used": len(gen[i]), "finished": finished[i],
                               "answer": ans, "correct": int(is_correct(ans, batch[i]["answer"])),
                               "conf": round(conf, 5), "answer_tokens": m})
        with open(traj_path, "a", encoding="utf-8") as f:
            for i, q in enumerate(batch):
                f.write(json.dumps({"qid": q["qid"], "source": q["source"], "n_prompt_tokens": len(prompts[i]),
                                    "full_correct": cps[i][-1]["correct"], "checkpoints": cps[i]}) + "\n")
        if args.save_text:
            with open(out / "trajectory_text.jsonl", "a", encoding="utf-8") as f:
                for i, q in enumerate(batch):
                    f.write(json.dumps({"qid": q["qid"], "text": tok.decode(gen[i])}, ensure_ascii=False) + "\n")
        acc = sum(c[-1]["correct"] for c in cps) / n
        print(f"batch {b0 // bs}: {n} done, full-budget accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
