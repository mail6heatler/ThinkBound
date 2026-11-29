"""Run notebooks/ThinkBound.ipynb cells locally (Windows, no GPU).

Real: the cells' own code, the %%task logic, thinkbound (data build, grader, tests), yaml, the config.
Fake (cannot exist here): IPython shell, Kaggle secrets/git clone/pip, vLLM, torch.cuda.
The fake tokenizer behaves like transformers 5 (apply_chat_template(tokenize=True) returns a dict) and the
fake vLLM validates token ids like the real one, so the bug seen on Kaggle reproduces here.
Usage: python run_notebook_locally.py <notebook.ipynb> <RUN_TASKS comma list>
"""
import json, os, subprocess, sys, types, traceback
from types import SimpleNamespace

NB, RUN = sys.argv[1], set(sys.argv[2].split(','))
REPO = r'c:\Users\Delta-PC\Desktop\Tod\ThinkBound'
cells = json.load(open(NB, encoding='utf-8'))['cells']
code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
ns = {'__name__': '__main__'}

# ---- fake IPython: cell magics + run_cell that raises on error
magics = {}
ipy = types.ModuleType('IPython'); ipy_core = types.ModuleType('IPython.core'); ipy_magic = types.ModuleType('IPython.core.magic')
def register_cell_magic(f):
    magics[f.__name__] = f; return f
ipy_magic.register_cell_magic = register_cell_magic
sys.modules.update({'IPython': ipy, 'IPython.core': ipy_core, 'IPython.core.magic': ipy_magic})
class Shell:
    def run_cell(self, src):
        exec(compile(src, '<task cell>', 'exec'), ns)
ns['get_ipython'] = lambda: Shell()

def run_cell(src):
    if src.startswith('%%'):
        first, body = src.split('\n', 1)
        name, line = first[2:].split(' ', 1)
        magics[name](line, body)
    else:
        exec(compile(src, '<cell>', 'exec'), ns)

# ---- fake vLLM / torch
FULL = "Okay, 10% of 80 is 8 and 5% is 4, so 15% is 12.\n</think>\n\nThe answer is $\\boxed{12}$."
class Tok:
    def encode(self, text, add_special_tokens=True): return [ord(c) for c in text]
    def decode(self, ids): return ''.join(chr(i) for i in ids)
    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True, return_dict=True, **kw):
        text = '<|begin|><|User|>' + msgs[0]['content'] + '<|Assistant|><think>\n'
        if not tokenize: return text
        ids = self.encode(text)
        return {'input_ids': ids, 'attention_mask': [1] * len(ids)} if return_dict else ids   # transformers 5 default
class SamplingParams:
    def __init__(self, **kw): self.__dict__.update(kw)
class LLM:
    loads = 0
    def __init__(self, **kw):
        LLM.loads += 1; self.kw = kw
        self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(dtype='torch.float16'))
        logging = __import__('logging'); logging.getLogger('vllm').info('Using TRITON_ATTN backend (fake)')
    def get_tokenizer(self): return Tok()
    def generate(self, prompts, sp, use_tqdm=True):
        res = []
        for p in prompts:
            ids = p['prompt_token_ids']
            if min(ids) < 0: raise ValueError('out of vocabulary')          # the real check; str vs int -> TypeError
            if sp.temperature == 0.0:
                out = [ord(c) for c in '12} so']
                lps = [{t: SimpleNamespace(logprob=-0.05)} for t in out]
                res.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=out, finish_reason='length', logprobs=lps)]))
            else:
                out = [ord(c) for c in FULL][: sp.max_tokens]
                res.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=out, logprobs=None,
                                                                      finish_reason='stop' if len(out) == len(FULL) else 'length')]))
        return res
vllm = types.ModuleType('vllm'); vllm.LLM, vllm.SamplingParams = LLM, SamplingParams
torch = types.ModuleType('torch'); torch.cuda = SimpleNamespace(memory_reserved=lambda i: 9.6 * 2**30)
sys.modules.update({'vllm': vllm, 'torch': torch})

# ---- fake Kaggle pieces used by S.2 / S.3
real_run = subprocess.run
def fake_run(cmd, *a, **kw):
    if 'pip' in cmd or 'clone' in cmd or 'pull' in cmd or 'set-url' in cmd:
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    return real_run(cmd, *a, **kw)
ks = types.ModuleType('kaggle_secrets')
ks.UserSecretsClient = lambda: SimpleNamespace(get_secret=lambda name: 'FAKE-TOKEN')
sys.modules['kaggle_secrets'] = ks

# ---- run: S.1, S.2, S.3, then every task cell
assert "RUN_TASKS = {'0.5.4'}" in code[0], 'RUN_TASKS line not found'
s1 = code[0].replace("RUN_TASKS = {'0.5.4'}", f'RUN_TASKS = {sorted(RUN)!r}'.replace('[', '{').replace(']', '}'))
ok = True
for i, src in enumerate([s1] + code[1:]):
    label = src.splitlines()[0][:60]
    if i in (1, 2):                       # S.2, S.3: point DEST at the local repo, fake only git/pip
        ns['DEST'] = REPO.replace('\\', '/')
        subprocess.run = fake_run
    try:
        run_cell(src)
    except Exception:
        ok = False
        print(f'\n!! FAILED in cell {i}: {label}'); traceback.print_exc(limit=3)
        break
    finally:
        subprocess.run = real_run
print('\nRESULT:', 'all cells ran' if ok else 'FAILED', '| model loads:', LLM.loads)
