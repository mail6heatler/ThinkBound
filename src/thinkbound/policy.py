"""Simulate a compute policy on cached checkpointed trajectories.

A trajectory record (one per question, written by collect.py) looks like:
    {"qid": "...", "source": "...", "full_correct": 1,
     "checkpoints": [{"cap": 1024, "tokens_used": 1024, "finished": false,
                      "answer": "12", "correct": 0, "conf": 0.41, "answer_tokens": 6}, ...]}

The last checkpoint is the full-budget reference. Because calibration data come from ONE
continued trajectory with read-out branches, simulating the policy on it is exactly what the
online controller would have done with KV-cache continuation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

# Tokens charged per check besides the answer itself (prefill of the forced string is cached,
# but we charge it anyway to stay conservative).
FORCE_OVERHEAD_TOKENS = 20


@dataclass(frozen=True)
class Policy:
    tau: float            # start at the cheapest cap with predicted success >= tau
    lam: float            # accept an answer when its score >= lam
    signal: str = "conf"  # which checkpoint field is the accept score

    def name(self) -> str:
        return f"tau={self.tau:.2f},lam={self.lam:.2f},{self.signal}"


@dataclass
class Outcome:
    accepted: bool
    correct: bool
    loss: int             # 1 if the full-budget run was right and the policy was not
    wrong_accepted: int   # 1 if an incorrect answer was returned
    cost: float           # tokens with continuation (ours)
    cost_restart: float   # tokens if every escalation restarted from scratch (ablation, same trajectory)
    stop_cap: int


def start_index(probs: Sequence[float] | None, tau: float, n_caps: int) -> int:
    if probs is None or tau <= 0.0:
        return 0
    for k, p in enumerate(probs):
        if p >= tau:
            return k
    return n_caps - 1


def run_policy(policy: Policy, rec: Mapping, probs: Sequence[float] | None = None) -> Outcome:
    cps = rec["checkpoints"]
    K = len(cps)
    s = start_index(probs, policy.tau, K)
    restart_cost = 0.0
    checks_cost = 0.0
    for k in range(s, K):
        cp = cps[k]
        restart_cost += cp["tokens_used"]
        checks_cost += cp.get("answer_tokens", 0) + FORCE_OVERHEAD_TOKENS
        if cp[policy.signal] >= policy.lam:
            correct = bool(cp["correct"])
            loss = int(bool(rec["full_correct"]) and not correct)
            return Outcome(True, correct, loss, int(not correct),
                           cp["tokens_used"] + checks_cost, restart_cost + checks_cost, cp["cap"])
    # nothing passed the check at any cap: abstain
    loss = int(bool(rec["full_correct"]))
    return Outcome(False, False, loss, 0,
                   cps[-1]["tokens_used"] + checks_cost, restart_cost + checks_cost, cps[-1]["cap"])


def run_fixed_budget(rec: Mapping, cap_index: int) -> Outcome:
    """Baseline: always stop at one cap and return whatever answer is there."""
    cp = rec["checkpoints"][cap_index]
    correct = bool(cp["correct"])
    loss = int(bool(rec["full_correct"]) and not correct)
    cost = cp["tokens_used"] + cp.get("answer_tokens", 0) + FORCE_OVERHEAD_TOKENS
    return Outcome(True, correct, loss, int(not correct), cost, cost, cp["cap"])


def summarize(outcomes: Sequence[Outcome]) -> dict:
    n = max(len(outcomes), 1)
    return {
        "n": len(outcomes),
        "risk": sum(o.loss for o in outcomes) / n,
        "accuracy": sum(o.correct for o in outcomes) / n,
        "abstain_rate": sum(not o.accepted for o in outcomes) / n,
        "wrong_accepted_rate": sum(o.wrong_accepted for o in outcomes) / n,
        "avg_tokens": sum(o.cost for o in outcomes) / n,
        "avg_tokens_restart": sum(o.cost_restart for o in outcomes) / n,
    }
