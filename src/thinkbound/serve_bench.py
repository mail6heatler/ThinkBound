"""Serving benchmark skeleton (month 6): the online controller under Poisson load.

Start a vLLM OpenAI-compatible server with prefix caching, e.g. (Linux/WSL2):
    vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --enable-prefix-caching --max-model-len 18000
Then:
    pip install -e ".[serve]"
    python -m thinkbound.serve_bench --policy "tau=0.0,lam=0.85" --rate 2 --n 300 --slo 60

Each request runs the certified policy online: reason to the current cap, read out an answer on a
forced branch (prefix-cached), accept / continue / abstain. Reports throughput, p50/p99 latency
and goodput (share of requests finishing within the latency target, in seconds).

STATUS: untested skeleton. Text-based continuation can re-tokenise slightly differently from the
token-id path in collect.py; switch to token-id prompts (vLLM accepts lists of ints) before final runs.
On vLLM 0.34.0 the `vllm serve` process itself hits bug #49920 (MiniMax-M3 warm-up import needs `cutlass`):
start the server through a small launcher that calls thinkbound.compat.patch_vllm_warmup() first, or use a
vLLM release with the fix (task P5).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

FORCE = "\n\nTime is up, I will give my final answer now.\n</think>\n\nThe final answer is \\boxed{"
BUDGETS = [1024, 2048, 4096, 8192, 16384]


async def one_request(client, model: str, prompt: str, lam: float, start: int = 0) -> dict:
    from thinkbound.data import read_forced_answer

    t0, text, prev, finished = time.perf_counter(), "", 0, False
    for k in range(start, len(BUDGETS)):
        cap = BUDGETS[k]
        if not finished:
            r = await client.completions.create(model=model, prompt=prompt + text, max_tokens=cap - prev,
                                                temperature=0.6, top_p=0.95)
            text += r.choices[0].text
            finished = r.choices[0].finish_reason == "stop"
        prev = cap
        b = await client.completions.create(model=model, prompt=prompt + text + FORCE, max_tokens=40,
                                            temperature=0.0, logprobs=1)
        lps = b.choices[0].logprobs.token_logprobs or [0.0]
        conf = math.exp(sum(lps) / len(lps))
        ans = read_forced_answer(b.choices[0].text)
        if conf >= lam:
            return {"latency": time.perf_counter() - t0, "cap": cap, "answer": ans, "abstain": False}
    return {"latency": time.perf_counter() - t0, "cap": BUDGETS[-1], "answer": None, "abstain": True}


async def run(args) -> None:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    tok = AutoTokenizer.from_pretrained(args.model)
    lam = float(dict(kv.split("=") for kv in args.policy.split(","))["lam"])
    qs = [json.loads(l) for l in open(Path(args.out_dir) / "questions.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["role"] == "test_only"][: args.n] or qs[: args.n]
    rng = random.Random(0)
    tasks, t_start = [], time.perf_counter()
    for q in qs:
        prompt = tok.apply_chat_template([{"role": "user", "content": q["problem"] + args.suffix}],
                                         add_generation_prompt=True, tokenize=False)
        tasks.append(asyncio.create_task(one_request(client, args.model, prompt, lam)))
        await asyncio.sleep(rng.expovariate(args.rate))   # Poisson arrivals
    res = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    lat = sorted(r["latency"] for r in res)
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    print(f"requests {len(res)}  throughput {len(res) / wall:.2f} req/s  p50 {pct(0.5):.1f}s  p99 {pct(0.99):.1f}s  "
          f"goodput@{args.slo}s {sum(l <= args.slo for l in lat) / len(lat):.3f}  "
          f"abstain {sum(r['abstain'] for r in res) / len(res):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--policy", default="tau=0.0,lam=0.85")
    ap.add_argument("--rate", type=float, default=2.0, help="requests per second")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--slo", type=float, default=60.0, help="latency target in seconds")
    ap.add_argument("--out-dir", default="runs/dev")
    ap.add_argument("--suffix", default="\nPlease reason step by step, and put your final answer within \\boxed{}.")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
