"""Prefill probe: predict success at each cap from the prompt's hidden state, before generating.

1. Extract the hidden state at the last prompt token (one forward pass, Hugging Face).
2. Train a small MLP on the TRAIN split only: K sigmoid outputs, target = correct at cap k.
3. Write probe_probs.json = {qid: [p_1, ..., p_K]} for every question.

    python -m thinkbound.probe --config configs/default.yaml
Prior work suggests question-only signals are weak on math; report the per-cap AUC honestly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def extract_features(cfg: dict, questions: list[dict], out: Path) -> dict[str, np.ndarray]:
    path = out / "prefill_features.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from thinkbound.compat import chat_prompt_ids

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    dtype = getattr(torch, cfg.get("dtype", "float16"))    # same precision as collection; the T4 has no bf16
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, device_map="auto").eval()
    feats: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for q in questions:
            ids = torch.tensor([chat_prompt_ids(tok, q["problem"] + cfg["prompt_suffix"])], device=model.device)
            h = model(ids, output_hidden_states=True).hidden_states[cfg["probe"]["layer"]][0, -1]
            feats[q["qid"]] = h.float().cpu().numpy()
    np.savez(path, **feats)
    return feats


def train_probe(X: np.ndarray, Y: np.ndarray, pcfg: dict, seed: int = 0):
    import torch
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], pcfg["hidden"]), torch.nn.GELU(),
                              torch.nn.Dropout(0.1), torch.nn.Linear(pcfg["hidden"], Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=pcfg["lr"], weight_decay=1e-2)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    for _ in range(pcfg["epochs"]):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 128):
            idx = perm[i:i + 128]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    def predict(Z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((Z - mu) / sd, dtype=torch.float32))).numpy()
    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(cfg["out_dir"])
    trajs = {json.loads(l)["qid"]: json.loads(l) for l in open(out / "trajectories.jsonl", encoding="utf-8")}
    qs = [json.loads(l) for l in open(out / "questions.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["qid"] in trajs]
    splits = json.load(open(out / "splits.json"))
    feats = extract_features(cfg, qs, out)

    train = [q for q in splits["train"] if q in trajs]
    rng = np.random.default_rng(0)
    rng.shuffle(train)
    n_val = max(1, len(train) // 10)
    fit, val = train[n_val:], train[:n_val]
    Y = lambda ids: np.array([[c["correct"] for c in trajs[i]["checkpoints"]] for i in ids])
    X = lambda ids: np.stack([feats[i] for i in ids])

    predict = train_probe(X(fit), Y(fit), cfg["probe"])
    pv, yv = predict(X(val)), Y(val)
    for k, cap in enumerate(cfg["budgets"]):
        print(f"cap {cap:>6}: val AUC {auc(pv[:, k], yv[:, k]):.3f}  base rate {yv[:, k].mean():.3f}")

    predict = train_probe(X(train), Y(train), cfg["probe"])  # refit on all train
    allp = predict(X([q["qid"] for q in qs]))
    json.dump({q["qid"]: [round(float(p), 5) for p in allp[j]] for j, q in enumerate(qs)},
              open(out / "probe_probs.json", "w"))
    print(f"wrote probe_probs.json for {len(qs)} questions")


if __name__ == "__main__":
    main()
