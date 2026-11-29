"""Task 0.5.4: smoke test. R1-Distill-Qwen-1.5B in fp16 on one T4, with the collector's settings.

Checks: the model loads, answers one question with a boxed answer the grader accepts, the forced-answer
read-out works at a 256-token cap, a rough batched speed, and which dtype / attention backend vLLM picks.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"              # one T4, as in the collector
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"    # keep the engine in this process so its log lines can be captured

import logging  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402


class Grab(logging.Handler):
    KEYS = ("backend", "dtype", "float16", "bfloat16", "kv cache", "concurrency", "cuda graph", "error")

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, r):
        m = r.getMessage()
        if r.levelno >= logging.WARNING or any(k in m.lower() for k in self.KEYS):
            self.lines.append(f"{r.levelname}: {m[:220]}")


from vllm import LLM, SamplingParams  # noqa: E402

# keep vLLM's long startup log out of the notebook; the important lines and all warnings go to `grab`
grab = Grab()
vlog = logging.getLogger("vllm")
for h in list(vlog.handlers):
    vlog.removeHandler(h)
vlog.addHandler(grab)
vlog.setLevel(logging.INFO)

from thinkbound.data import is_correct, last_boxed, read_forced_answer  # noqa: E402

cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
s = cfg["sampling"]
t0 = time.time()
llm = LLM(model=cfg["model"], dtype="float16", max_model_len=cfg["max_model_len"],
          enable_prefix_caching=True, seed=s["seed"])
load_s = time.time() - t0
tok = llm.get_tokenizer()

# one question, full reasoning
Q, GOLD = "What is 15% of 80?", "12"
prompt_ids = tok.apply_chat_template([{"role": "user", "content": Q + cfg["prompt_suffix"]}],
                                     add_generation_prompt=True, tokenize=True)
t = time.time()
full = llm.generate([{"prompt_token_ids": prompt_ids}],
                    SamplingParams(max_tokens=2048, temperature=s["temperature"], top_p=s["top_p"]), use_tqdm=False)[0].outputs[0]
full_s = time.time() - t
full_text = tok.decode(full.token_ids)
full_ans = last_boxed(full_text)

# read-out branch: stop the reasoning at 256 tokens, append the force-answer string, greedy answer
part = llm.generate([{"prompt_token_ids": prompt_ids}],
                    SamplingParams(max_tokens=256, temperature=s["temperature"], top_p=s["top_p"]), use_tqdm=False)[0].outputs[0]
force_ids = tok.encode(cfg["force_answer"], add_special_tokens=False)
br = llm.generate([{"prompt_token_ids": prompt_ids + list(part.token_ids) + force_ids}],
                  SamplingParams(max_tokens=cfg["answer_max_tokens"], temperature=0.0, logprobs=1), use_tqdm=False)[0].outputs[0]
ro_ans = read_forced_answer(tok.decode(br.token_ids))
lp = [lg[tid].logprob for tid, lg in zip(br.token_ids, br.logprobs or []) if lg and tid in lg]

# rough batched speed (a hint only; task 1.4 measures it properly)
t = time.time()
outs = llm.generate([{"prompt_token_ids": prompt_ids}] * 32,
                    SamplingParams(max_tokens=512, temperature=s["temperature"], top_p=s["top_p"]), use_tqdm=False)
batch_s = time.time() - t
batch_tok = sum(len(o.outputs[0].token_ids) for o in outs)

dtype = getattr(getattr(getattr(llm, "llm_engine", None), "model_config", None), "dtype", "?")
print("\n== smoke test 0.5.4 ==")
print("git", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
      "| model dtype", dtype, f"| load {load_s:.0f} s")
print(f"GPU memory reserved: {torch.cuda.memory_reserved(0) / 2**30:.1f} GiB of 14.6")
print(f"full run: {len(full.token_ids)} tokens in {full_s:.1f} s ({len(full.token_ids) / full_s:.0f} tok/s, 1 request), finish={full.finish_reason}")
print(f"  saw </think>: {'</think>' in full_text} | boxed answer: {full_ans!r} | correct: {is_correct(full_ans, GOLD)}")
print(f"read-out at 256 tokens: answer {ro_ans!r} | correct: {is_correct(ro_ans, GOLD)} | branch tokens {len(br.token_ids)}")
print(f"  read-out confidence (mean token prob): {math.exp(sum(lp) / len(lp)):.3f}" if lp else "  no logprobs returned")
print(f"batch of 32 x 512: {batch_tok} tokens in {batch_s:.1f} s = {batch_tok / batch_s:.0f} tok/s")
print("-- vLLM log lines (backend, dtype, KV cache) --")
for line in grab.lines[:20]:
    print(" ", line)
print("-- reasoning start / end --")
print(full_text[:300].replace("\n", " "))
print("...", full_text[-200:].replace("\n", " "))
