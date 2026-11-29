"""Generate notebooks/ThinkBound.ipynb: the one Kaggle notebook for the project."""
import json

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


# ------------------------------------------------------------------ intro
md(r"""
# ThinkBound · the Kaggle notebook

**ThinkBound: Certified Per-Request Reasoning Budgets, from Prefill to Production Serving**

Reasoning models "think" in tokens before they answer, and thinking costs GPU time. ThinkBound gives every
request only as much thinking as it needs, with a guarantee:

- a small **probe** reads the question before any thinking and picks where to start on the cap ladder
  **1K → 2K → 4K → 8K → 16K** tokens (threshold **τ**);
- at each cap a short **forced-answer read-out** gives an answer and a confidence; the answer is accepted if the
  confidence is at least **λ**, otherwise the model keeps thinking from its KV cache (no restart) or abstains;
- **τ and λ are calibrated once, offline**, so that the accuracy lost against the full 16K run stays within
  **ε** with probability at least **1 − δ** (exact binomial, fixed-sequence testing);
- finally the savings and the guarantee are measured **inside a real vLLM server**.

This notebook is where **all the GPU work** happens, on free Kaggle T4s: setup checks, the pilot, trajectory
collection, the probe and the serving benchmark. Every task from the
[task board](https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS) gets its own numbered section below, in order,
so the notebook doubles as a record of what ran.

| | |
| --- | --- |
| Code | private repo `mail6heatler/ThinkBound` (pulled fresh every session) |
| Explainer | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n |
| Task board | https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS |
| Run log | `notes/experiment-log.md` in the repo: every result has a run id |
| Main model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, fp16 (second model later: Qwen3-4B thinking) |
""")

md(r"""
## How to use this notebook

**Once (already done):** right panel → **Accelerator: GPU T4 x2**, **Internet: On**;
**Add-ons → Secrets → `GITHUB_TOKEN`** ticked (a read-only GitHub token for the ThinkBound repo only).

**Every session**

1. In cell **S.1** set `RUN_TASKS` to the task(s) you want to run, for example `{'0.5.4'}`.
2. Click **Run All**. The setup cells pull the latest code and install the pinned versions; every task cell
   whose number is not in `RUN_TASKS` prints *skipped* and does nothing, so finished tasks never rerun by accident.
3. Copy the output of the task's cell to Claude.
4. Click **Stop session** (the ⏻ next to "Draft Session"): an idle session still uses the ~30 free GPU hours a week.

**Rules that keep the results valid**

- Free compute only. T4 = fp16 (no bf16). Versions are pinned in `pyproject.toml` `[gpu]`; change them only with a logged decision.
- Train / calibration / test never share a question; MATH-500 is test-only. The splits come from run `data-002`.
- Never change ε, δ, the (τ, λ) grid or the splits after looking at test results.
- Every number that leaves this notebook gets a run id in `notes/experiment-log.md`.

## Contents

| # | Task | Status |
| --- | --- | --- |
| S | Setup (run every session) | ✓ |
| 0.4 | Build the dataset (laptop CPU, run `data-002`) | ✓ 29 Nov · not run here |
| 0.5.1 | Verify the Kaggle account by phone | ✓ 29 Nov |
| 0.5.2 | GPU check | ✓ 29 Nov |
| 0.5.3 | Code into Kaggle + vLLM | ✓ 29 Nov |
| 0.5.4 | Smoke test: R1-Distill-1.5B in fp16 | ✓ 29 Nov |
| 1.1–1.5 | Pilot: 200 questions, parser check, fp16 check, throughput, resume | ⏳ next |
""")

# ------------------------------------------------------------------ setup
md(r"""
---
# S · Setup (run every session)

### S.1 · Choose what runs

`RUN_TASKS` is the only line you normally change. The `%%task` marker at the top of each task cell checks it.
""")

code(r"""
RUN_TASKS = {'0.5.4'}          # task numbers to run this session, e.g. {'0.5.2', '0.5.4'}

REPO = 'github.com/mail6heatler/ThinkBound.git'
DEST = '/kaggle/working/ThinkBound'

from IPython.core.magic import register_cell_magic

@register_cell_magic
def task(line, cell):
    # runs a task cell only if its number is in RUN_TASKS
    tid = line.strip()
    if tid in RUN_TASKS:
        print(f'== task {tid} ==')
        get_ipython().run_cell(cell)
    else:
        print(f'task {tid}: skipped (not in RUN_TASKS)')

print('will run:', sorted(RUN_TASKS))
""")

md(r"""
### S.2 · Get the latest code

Clones the private repo the first time and pulls it afterwards. The token comes from Kaggle Secrets, is never
printed, and is removed from the clone's git config.
""")

code(r"""
import os, subprocess
from kaggle_secrets import UserSecretsClient

tok = UserSecretsClient().get_secret('GITHUB_TOKEN')
if os.path.isdir(DEST):
    subprocess.run(['git', '-C', DEST, 'pull', '--ff-only', f'https://x-access-token:{tok}@{REPO}', 'main'], check=True, capture_output=True)
else:
    subprocess.run(['git', 'clone', '--quiet', f'https://x-access-token:{tok}@{REPO}', DEST], check=True, capture_output=True)
subprocess.run(['git', '-C', DEST, 'remote', 'set-url', 'origin', f'https://{REPO}'], check=True)
del tok
os.chdir(DEST)
print(subprocess.run(['git', 'log', '--oneline', '-1'], capture_output=True, text=True).stdout)
""")

md(r"""
### S.3 · Install ThinkBound and the pinned GPU stack

`pip install -e .[gpu]` installs the versions pinned in `pyproject.toml`: vLLM 0.34.0, torch 2.14.0,
transformers 5.20.2, math-verify 0.9.0. The first time in a session takes about 5–10 minutes.
""")

code(r"""
import sys, importlib
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', DEST + '[gpu]'], capture_output=True, text=True)
print('install ok' if r.returncode == 0 else r.stdout[-1500:] + r.stderr[-1500:])
if DEST + '/src' not in sys.path:
    sys.path.insert(0, DEST + '/src')   # a running kernel does not see an editable install made after it started
importlib.invalidate_caches()
import thinkbound
print('thinkbound from', os.path.dirname(thinkbound.__file__))
""")

# ------------------------------------------------------------------ P0
md(r"""
---
# Phase P0 · Setup

Goal: a versioned project, a working laptop environment, the dataset, and a free GPU ready.

## Task 0.4 · Build the dataset (laptop CPU) ✓

Not a Kaggle task; recorded here so the numbering stays complete. Run **`data-002`** (29 Nov):
11,995 questions = MATH train 7,495 + DeepScaleR 4,000 + MATH-500 500. Train 4,598 (40% of the pool);
20 splits of calibration 3,448 / test 3,449; MATH-500 test-only; no question in two piles.
Task 0.5.3 rebuilds it here and checks it is byte-for-byte the same content.

## Task 0.5 · Kaggle: phone verified, GPU notebook, code uploaded

Done when: a T4 is visible in a notebook, the code and vLLM are installed, and the model answers a question.

### 0.5.1 · Verify the Kaggle account by phone ✓

Done by you on 29 Nov. Phone verification is what unlocks GPUs and internet access in Kaggle notebooks.
No code.
""")

md(r"""
### 0.5.2 · GPU check ✓

Are the GPUs there, and does fp16 work?

**Result, 29 Nov:** 2 × Tesla T4, 14.6 GiB each, compute capability 7.5 (fp16 yes, bf16 no); fp16 matmul ok;
driver 580.178.04, CUDA 13.0; disk 19.5 GiB free in `/kaggle/working`; RAM 31 GiB; internet on.
""")

code(r"""
%%task 0.5.2
import shutil, urllib.request
import torch

print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version', '--format=csv'],
                     capture_output=True, text=True).stdout)
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | compute capability {p.major}.{p.minor}')
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device='cuda', dtype=torch.float16)
    print('fp16 matmul ok:', bool(torch.isfinite(x @ x).all()))
print('disk free in /kaggle/working:', round(shutil.disk_usage('/kaggle/working').free / 2**30, 1), 'GiB')
try:
    urllib.request.urlopen('https://huggingface.co', timeout=10)
    print('internet: on')
except Exception as e:
    print('internet: OFF (turn it on in Settings)', type(e).__name__)
""")

md(r"""
### 0.5.3 · Code into Kaggle + vLLM ✓

Is the dataset here the same as on the laptop (run `data-002`)? Which versions are installed? Do the tests pass?

**Result, 29 Nov:** dataset content identical to `data-002` (the raw hashes differ only because Windows writes
CRLF line endings and Linux LF). vLLM 0.34.0, torch 2.14.0 (CUDA 13.0), transformers 5.20.2, triton 3.8.0,
math-verify 0.9.0, Python 3.13.16; 13/13 tests pass. On the T4, vLLM uses its Triton attention backend
(FlashAttention needs newer GPUs), so prefill is slower; task 1.4 measures the real speed.
""")

code(r"""
%%task 0.5.3
import hashlib, importlib.metadata as md

DATA_002 = {'questions.jsonl': 'dc1e83f6120e', 'splits.json': '122924f1ffe2'}   # content hashes, LF line endings
subprocess.run([sys.executable, '-m', 'thinkbound.data', '--config', 'configs/default.yaml'], check=True,
               capture_output=True, env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1'))
for f, want in DATA_002.items():
    got = hashlib.sha1(open(f'runs/dev/{f}', 'rb').read().replace(b'\r\n', b'\n')).hexdigest()[:12]
    print(f, got, 'MATCHES data-002' if got == want else f'DIFFERENT (data-002 has {want})')

print('git', subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(),
      '| python', sys.version.split()[0])
for m in ['vllm', 'torch', 'transformers', 'triton', 'math-verify', 'datasets', 'thinkbound']:
    try:
        v = md.version(m)
    except md.PackageNotFoundError:
        v = 'MISSING'
    print(f'  {m:13s} {v}')
t = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], capture_output=True, text=True)
print('tests:', t.stderr.strip().splitlines()[-1])
""")

md(r"""
### 0.5.4 · Smoke test: R1-Distill-Qwen-1.5B in fp16 ✓

Loads the model on **one** T4 with the collector's settings (fp16, 18,000-token context, prefix caching) and checks:

1. one full answer to *"What is 15% of 80?"*: the model thinks, closes `</think>`, writes `\boxed{12}`, and the grader accepts it;
2. the **forced-answer read-out**: stop thinking at 256 tokens, append *"Time is up…"*, read off an answer and its confidence (the core ThinkBound mechanism);
3. a rough batched speed (32 requests × 512 tokens; task 1.4 measures it properly);
4. which dtype and attention backend vLLM actually picked (its long startup log is hidden; the important lines and all warnings are kept).

**Result, 29 Nov:** fp16; prompt 31 tokens ending `<｜Assistant｜><think>`; full run gave `oxed{12}`, graded
correct, `</think>` seen, but it used all 2,048 tokens (after `</think>` the model keeps explaining: check in pilot
1.1/1.2 what the caps should count); **forced read-out at 256 tokens: `12`, correct, confidence 0.881**; speed
54 tok/s for one request, 914 tok/s for 32 requests × 512 tokens; attention backend TRITON_ATTN; the Triton
"JIT compilation" warnings are one-time and harmless. Bugs fixed on the way: kernel import path, vLLM 0.34.0 bug
#49920 (stubbed), transformers 5 returning a dict from the chat template.

After this cell the model stays loaded in GPU memory; restart the session (or Stop) before a GPU task that loads another model.
""")

code(r"""
%%task 0.5.4
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'    # engine in this process, so its log lines can be captured
import logging, math, time, yaml, torch

class Grab(logging.Handler):
    KEYS = ('backend', 'dtype', 'float16', 'bfloat16', 'kv cache', 'concurrency', 'cuda graph', 'error')
    def __init__(self):
        super().__init__(); self.lines = []
    def emit(self, r):
        m = r.getMessage()
        if r.levelno >= logging.WARNING or any(k in m.lower() for k in self.KEYS):
            self.lines.append(f'{r.levelname}: {m[:220]}')

import importlib, sys, types
try:      # vLLM 0.34.0 bug #49920: its warm-up imports MiniMax-M3 code that needs `cutlass`, even for other models
    importlib.import_module('vllm.model_executor.warmup.minimax_m3_msa_warmup')
except Exception:
    _stub = types.ModuleType('vllm.model_executor.warmup.minimax_m3_msa_warmup')
    _stub.minimax_m3_msa_warmup = lambda *a, **k: None
    sys.modules[_stub.__name__] = _stub
    print('vLLM warm-up workaround (bug #49920) applied')

from vllm import LLM, SamplingParams
from thinkbound.data import is_correct, last_boxed, read_forced_answer

grab, vlog = Grab(), logging.getLogger('vllm')
for h in list(vlog.handlers):
    vlog.removeHandler(h)                             # hide vLLM's long startup log
vlog.addHandler(grab); vlog.setLevel(logging.INFO)

cfg = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))
s = cfg['sampling']
t0 = time.time()
if 'llm' not in globals():                            # rerunning the cell reuses the loaded model (a second copy would not fit)
    llm = LLM(model=cfg['model'], dtype='float16', max_model_len=cfg['max_model_len'],
              enable_prefix_caching=True, seed=s['seed'], tensor_parallel_size=1)
load_s = time.time() - t0
tok = llm.get_tokenizer()

def chat_ids(text):
    # token ids of one user turn + the assistant prefix; transformers 5 returns a dict here, older versions a list
    out = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, tokenize=True)
    if hasattr(out, 'keys'):
        out = out['input_ids']
    return [int(i) for i in out]

# 1. one question, full reasoning
Q, GOLD = 'What is 15% of 80?', '12'
prompt_ids = chat_ids(Q + cfg['prompt_suffix'])
t = time.time()
full = llm.generate([{'prompt_token_ids': prompt_ids}],
                    SamplingParams(max_tokens=2048, temperature=s['temperature'], top_p=s['top_p']), use_tqdm=False)[0].outputs[0]
full_s = time.time() - t
full_text = tok.decode(full.token_ids)
full_ans = last_boxed(full_text)

# 2. read-out branch: stop at 256 tokens, append the force-answer string, greedy answer
part = llm.generate([{'prompt_token_ids': prompt_ids}],
                    SamplingParams(max_tokens=256, temperature=s['temperature'], top_p=s['top_p']), use_tqdm=False)[0].outputs[0]
force_ids = tok.encode(cfg['force_answer'], add_special_tokens=False)
br = llm.generate([{'prompt_token_ids': prompt_ids + list(part.token_ids) + force_ids}],
                  SamplingParams(max_tokens=cfg['answer_max_tokens'], temperature=0.0, logprobs=1), use_tqdm=False)[0].outputs[0]
ro_ans = read_forced_answer(tok.decode(br.token_ids))
lp = [lg[tid].logprob for tid, lg in zip(br.token_ids, br.logprobs or []) if lg and tid in lg]

# 3. rough batched speed
t = time.time()
outs = llm.generate([{'prompt_token_ids': prompt_ids}] * 32,
                    SamplingParams(max_tokens=512, temperature=s['temperature'], top_p=s['top_p']), use_tqdm=False)
batch_s = time.time() - t
batch_tok = sum(len(o.outputs[0].token_ids) for o in outs)

# 4. result block: copy from here
dtype = getattr(getattr(getattr(llm, 'llm_engine', None), 'model_config', None), 'dtype', '?')
print('== smoke test 0.5.4 ==')
print('git', subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(),
      '| model dtype', dtype, f'| load {load_s:.0f} s')
print(f'GPU memory reserved: {torch.cuda.memory_reserved(0) / 2**30:.1f} GiB of 14.6')
print(f'full run: {len(full.token_ids)} tokens in {full_s:.1f} s ({len(full.token_ids) / full_s:.0f} tok/s, 1 request), finish={full.finish_reason}')
print(f"  saw </think>: {'</think>' in full_text} | boxed answer: {full_ans!r} | correct: {is_correct(full_ans, GOLD)}")
print(f'read-out at 256 tokens: answer {ro_ans!r} | correct: {is_correct(ro_ans, GOLD)} | branch tokens {len(br.token_ids)}')
print(f'  read-out confidence (mean token prob): {math.exp(sum(lp) / len(lp)):.3f}' if lp else '  no logprobs returned')
print(f'batch of 32 x 512: {batch_tok} tokens in {batch_s:.1f} s = {batch_tok / batch_s:.0f} tok/s')
print('-- vLLM log lines (backend, dtype, KV cache, warnings) --')
for line in grab.lines[:20]:
    print(' ', line)
print(f'prompt: {len(prompt_ids)} tokens, ends with {tok.decode(prompt_ids[-4:])!r}')
print('-- reasoning start / end --')
print(full_text[:300].replace(chr(10), ' '))
print('...', full_text[-200:].replace(chr(10), ' '))
""")

# ------------------------------------------------------------------ next
md(r"""
---
# Phase P1 · Pilot ⏳ next

Goal: prove the collector works before spending real GPU hours. Gate **G1**: parser checked, fp16 stable,
throughput measured, resume works. Each task gets its own numbered section here when it starts:

| # | Task |
| --- | --- |
| 1.1 | Collect 200 train-split questions with R1-Distill-1.5B, read-outs at 1K–16K |
| 1.2 | Hand-check 50 random read-outs against the grader |
| 1.3 | Check fp16 stability on the T4 |
| 1.4 | Measure throughput; plan GPU hours and pool sizes |
| 1.5 | Stop a session mid-run and resume |
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = r"c:\Users\Delta-PC\Desktop\Tod\ThinkBound\notebooks\ThinkBound.ipynb"
json.dump(nb, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
open(out, "a", newline="\n").write("\n")

# check: every code cell compiles once IPython lines (%%task, !) are removed
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        src = "".join(l for l in c["source"] if not l.lstrip().startswith(("%", "!")))
        compile(src, f"cell{i}", "exec")
print(len(cells), "cells,", sum(c["cell_type"] == "code" for c in cells), "code; all code cells compile")
