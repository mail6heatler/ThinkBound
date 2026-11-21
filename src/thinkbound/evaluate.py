"""Calibrate on many random calib/test splits and report realised risk and cost.

    python -m thinkbound.evaluate --config configs/default.yaml
Needs: trajectories.jsonl, splits.json, and (optional) probe_probs.json in out_dir.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from thinkbound.calibrate import fixed_sequence_ltt
from thinkbound.policy import Policy, run_fixed_budget, run_policy, summarize


def evaluate(trajs: dict, probs: dict | None, splits: dict, cfg: dict) -> dict:
    eps, delta = cfg["calibration"]["eps"], cfg["calibration"]["delta"]
    taus = cfg["grid"]["tau"] if probs else [0.0]
    cands = [Policy(t, l) for t in taus for l in cfg["grid"]["lam"]]
    P = (lambda q: probs.get(q)) if probs else (lambda q: None)
    sim = lambda c, ids: [run_policy(c, trajs[q], P(q)) for q in ids]
    K = len(cfg["budgets"])

    # order fixed on TRAIN only: lowest risk first, then most expensive first (most conservative)
    train = [q for q in splits["train"] if q in trajs]
    tr = [summarize(sim(c, train)) for c in cands]
    order = sorted(range(len(cands)), key=lambda i: (tr[i]["risk"], -tr[i]["avg_tokens"]))

    rows = []
    for sp in splits["splits"]:
        cal = [q for q in sp["calib"] if q in trajs]
        test = [q for q in sp["test"] if q in trajs]
        cal_out = [sim(c, cal) for c in cands]
        res = fixed_sequence_ltt(order, [[o.loss for o in outs] for outs in cal_out],
                                 [summarize(outs)["avg_tokens"] for outs in cal_out], eps, delta)
        if res.chosen is None:   # nothing certified: fall back to the full budget
            ours = summarize([run_fixed_budget(trajs[q], K - 1) for q in test])
            chosen = "full-budget fallback"
        else:
            ours = summarize(sim(cands[res.chosen], test))
            chosen = cands[res.chosen].name()
        # naive: cheapest candidate whose EMPIRICAL calib risk <= eps (no finite-sample correction)
        cal_sum = [summarize(o) for o in cal_out]
        ok = [i for i in range(len(cands)) if cal_sum[i]["risk"] <= eps]
        naive = summarize(sim(cands[min(ok, key=lambda i: cal_sum[i]["avg_tokens"])], test)) if ok else None
        fixed = {cfg["budgets"][k]: summarize([run_fixed_budget(trajs[q], k) for q in test]) for k in range(K)}
        rows.append({"chosen": chosen, "n_certified": len(res.certified), "ours": ours, "naive": naive, "fixed": fixed})

    def agg(get):
        vals = [get(r) for r in rows if get(r) is not None]
        return {"mean": st.mean(vals), "sd": st.pstdev(vals)} if vals else None

    full = cfg["budgets"][-1]
    report = {
        "eps": eps, "delta": delta, "n_splits": len(rows),
        "ours_risk": agg(lambda r: r["ours"]["risk"]),
        "ours_violation_rate": sum(r["ours"]["risk"] > eps for r in rows) / len(rows),
        "ours_tokens": agg(lambda r: r["ours"]["avg_tokens"]),
        "ours_tokens_if_restart": agg(lambda r: r["ours"]["avg_tokens_restart"]),
        "ours_accuracy": agg(lambda r: r["ours"]["accuracy"]),
        "ours_abstain": agg(lambda r: r["ours"]["abstain_rate"]),
        "ours_wrong_accepted": agg(lambda r: r["ours"]["wrong_accepted_rate"]),
        "naive_risk": agg(lambda r: r["naive"]["risk"] if r["naive"] else None),
        "naive_violation_rate": sum(bool(r["naive"]) and r["naive"]["risk"] > eps for r in rows) / len(rows),
        "naive_tokens": agg(lambda r: r["naive"]["avg_tokens"] if r["naive"] else None),
        "full_budget_accuracy": agg(lambda r: r["fixed"][full]["accuracy"]),
        "full_budget_tokens": agg(lambda r: r["fixed"][full]["avg_tokens"]),
        "fixed": {b: {"risk": agg(lambda r, b=b: r["fixed"][b]["risk"]),
                      "tokens": agg(lambda r, b=b: r["fixed"][b]["avg_tokens"])} for b in cfg["budgets"]},
        "chosen_per_split": [r["chosen"] for r in rows],
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(cfg["out_dir"])
    trajs = {}
    for line in open(out / "trajectories.jsonl", encoding="utf-8"):
        r = json.loads(line)
        trajs[r["qid"]] = r
    probs = json.load(open(out / "probe_probs.json")) if (out / "probe_probs.json").exists() else None
    if probs is None:
        print("no probe_probs.json: tau is ignored (always start at the first cap)")
    rep = evaluate(trajs, probs, json.load(open(out / "splits.json")), cfg)
    json.dump(rep, open(out / "report.json", "w"), indent=1)

    f = lambda d: "n/a" if d is None else f"{d['mean']:.4f} ± {d['sd']:.4f}"
    print(f"eps={rep['eps']} delta={rep['delta']} splits={rep['n_splits']}")
    print(f"ours   risk {f(rep['ours_risk'])}  violations {rep['ours_violation_rate']:.2f}  tokens {f(rep['ours_tokens'])}")
    print(f"       restart-instead-of-continue tokens {f(rep['ours_tokens_if_restart'])}")
    print(f"       accuracy {f(rep['ours_accuracy'])}  abstain {f(rep['ours_abstain'])}  wrong-accepted {f(rep['ours_wrong_accepted'])}")
    print(f"naive  risk {f(rep['naive_risk'])}  violations {rep['naive_violation_rate']:.2f}  tokens {f(rep['naive_tokens'])}")
    print(f"full   accuracy {f(rep['full_budget_accuracy'])}  tokens {f(rep['full_budget_tokens'])}")
    for b, d in rep["fixed"].items():
        print(f"fixed {b:>6}: risk {f(d['risk'])}  tokens {f(d['tokens'])}")


if __name__ == "__main__":
    main()
