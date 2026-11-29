"""Load and deduplicate datasets, grade answers, and build splits.

Outputs (in out_dir):
    questions.jsonl  one {"qid", "source", "role", "problem", "answer"} per line
    splits.json      {"train": [...], "test_only": [...], "splits": [{"calib": [...], "test": [...]}, ...]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


# ---------------------------------------------------------------- answers

def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} in text, with balanced braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(text):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
        j += 1
    return None  # unbalanced (truncated)


def read_forced_answer(branch_text: str) -> str | None:
    """The forced branch starts right after '\\boxed{', so re-attach it before parsing."""
    return last_boxed("\\boxed{" + branch_text)


_STRIP = [r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\ ", r"\$", r"\\text\{\s*\}", r"\^\{?\\circ\}?", r"\\%", r"%"]


def normalize(ans: str) -> str:
    s = ans.strip()
    for pat in _STRIP:
        s = re.sub(pat, "", s)
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace(" ", "").rstrip(".")
    return s


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:  # robust symbolic check when available (pip install math-verify)
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except Exception:
        pass
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except ValueError:
        return False


# ---------------------------------------------------------------- loading

def _key(problem: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", problem.strip().lower()).encode()).hexdigest()


def gold_answer(row: dict, spec: dict) -> str | None:
    """The answer key of one dataset row, or None when it has none (missing, or an empty \\boxed{})."""
    gold = row[spec["answer"]] if "answer" in spec else last_boxed(row[spec["solution"]])
    if gold is None or not str(gold).strip():
        return None
    return str(gold)


def load_questions(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    seen: set[str] = set()
    out: list[dict] = []
    # test_only sets first, so a duplicate in the pool is dropped from the pool (no leakage)
    specs = sorted(cfg["datasets"], key=lambda d: d.get("role") != "test_only")
    for spec in specs:
        ds = load_dataset(spec["hf"], spec.get("config"), split=spec["split"])
        n = 0
        for i, row in enumerate(ds):
            problem = row[spec["question"]]
            gold = gold_answer(row, spec)
            if gold is None:
                continue
            k = _key(problem)
            if k in seen:
                continue
            seen.add(k)
            out.append({"qid": f"{spec['name']}-{i}", "source": spec["name"],
                        "role": spec.get("role", "pool"), "problem": problem, "answer": str(gold)})
            n += 1
            if spec.get("limit") and n >= spec["limit"]:
                break
    return out


def make_splits(questions: list[dict], split_cfg: dict) -> dict:
    rng = random.Random(split_cfg["seed"])
    pool = [q["qid"] for q in questions if q["role"] == "pool"]
    test_only = [q["qid"] for q in questions if q["role"] == "test_only"]
    rng.shuffle(pool)
    n_train = int(len(pool) * split_cfg["train_frac"])
    train, rest = pool[:n_train], pool[n_train:]
    splits = []
    for s in range(split_cfg["n_splits"]):
        r = rest[:]
        random.Random(split_cfg["seed"] + 1000 + s).shuffle(r)
        n_cal = int(len(r) * split_cfg["calib_frac"])
        splits.append({"calib": r[:n_cal], "test": r[n_cal:]})
    return {"train": train, "test_only": test_only, "splits": splits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    qs = load_questions(cfg)
    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    sp = make_splits(qs, cfg["split"])
    json.dump(sp, open(out / "splits.json", "w"), indent=1)
    by_src: dict[str, int] = {}
    for q in qs:
        by_src[q["source"]] = by_src.get(q["source"], 0) + 1
    print(f"{len(qs)} questions {by_src}; train={len(sp['train'])}, "
          f"calib={len(sp['splits'][0]['calib'])}, test={len(sp['splits'][0]['test'])}, "
          f"test_only={len(sp['test_only'])}")


if __name__ == "__main__":
    main()
