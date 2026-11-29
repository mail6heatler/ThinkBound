"""Compatibility helpers for the GPU stack pinned in pyproject [gpu] (vLLM 0.34.0, transformers 5.20.2).

Stdlib only, so the tests run anywhere.
"""
from __future__ import annotations

import importlib
import sys
import types


def chat_prompt_ids(tok, user_text: str) -> list[int]:
    """Token ids of one user turn plus the assistant prefix, from the model's chat template.

    transformers 5 returns a dict (input_ids + attention_mask) from apply_chat_template(tokenize=True);
    older versions return a list. vLLM needs a plain list of ints.
    """
    out = tok.apply_chat_template([{"role": "user", "content": user_text}],
                                  add_generation_prompt=True, tokenize=True)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):   # batched form, one conversation
        out = out[0]
    return [int(i) for i in out]


_MINIMAX_WARMUP = "vllm.model_executor.warmup.minimax_m3_msa_warmup"


def patch_vllm_warmup() -> bool:
    """Work around vLLM 0.34.0 bug #49920 (https://github.com/vllm-project/vllm/issues/49920).

    vLLM's kernel warm-up imports MiniMax-M3 code on every CUDA start, whatever model is loaded, and that code
    needs the optional `cutlass` package. If the import fails, replace the module with a no-op stand-in.
    Call before creating the LLM, in the same process as the engine (VLLM_ENABLE_V1_MULTIPROCESSING=0).
    Returns True when the stand-in was installed; does nothing once vLLM fixes the bug.
    """
    if _MINIMAX_WARMUP in sys.modules:
        return False
    try:
        importlib.import_module(_MINIMAX_WARMUP)
        return False
    except Exception:  # ImportError for cutlass, or a Triton error while importing it
        stub = types.ModuleType(_MINIMAX_WARMUP)
        stub.minimax_m3_msa_warmup = lambda *args, **kwargs: None
        sys.modules[_MINIMAX_WARMUP] = stub
        return True
