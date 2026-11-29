"""Stdlib-only tests: python -m unittest discover -s tests  (from the project root)."""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thinkbound.calibrate import binom_cdf, binom_pvalue, fixed_sequence_ltt, max_certifiable_losses  # noqa: E402
from thinkbound.data import gold_answer, is_correct, last_boxed, make_splits, read_forced_answer  # noqa: E402
from thinkbound.evaluate import evaluate  # noqa: E402
from thinkbound.policy import Policy, run_fixed_budget, run_policy  # noqa: E402


class TestCalibrate(unittest.TestCase):
    def test_binom_cdf_exact(self):
        n, p = 10, 0.3
        exact = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(4))
        self.assertAlmostEqual(binom_cdf(3, n, p), exact, places=12)
        self.assertEqual(binom_cdf(10, 10, 0.3), 1.0)

    def test_planning_numbers_in_the_plan(self):
        # delta=0.1, n=500: eps=1% tolerates at most one loss; two losses fail
        self.assertEqual(max_certifiable_losses(500, 0.01, 0.1), 1)
        self.assertGreater(binom_pvalue(2, 500, 0.01), 0.1)

    def test_fixed_sequence_stops_at_first_failure(self):
        losses = [[0] * 1000, [0] * 990 + [1] * 10, [1] * 100 + [0] * 900, [0] * 1000]
        costs = [100, 50, 10, 1]
        res = fixed_sequence_ltt([0, 1, 2, 3], losses, costs, eps=0.02, delta=0.1)
        self.assertEqual(res.certified, [0, 1])   # candidate 3 is never tested
        self.assertEqual(res.chosen, 1)           # cheapest certified

    def test_guarantee_holds_in_simulation(self):
        # a policy with true risk 3% must be certified at eps=2% in at most ~delta of draws
        rng = random.Random(0)
        bad = sum(
            fixed_sequence_ltt([0], [[int(rng.random() < 0.03) for _ in range(800)]], [1], 0.02, 0.1).chosen == 0
            for _ in range(400)
        )
        self.assertLessEqual(bad / 400, 0.1 + 0.04)


def rec(correct_by_cap, conf_by_cap, finished_at=None, caps=(1024, 2048, 4096)):
    cps = []
    for k, cap in enumerate(caps):
        used = cap if finished_at is None or k < finished_at else caps[finished_at - 1] - 100
        cps.append({"cap": cap, "tokens_used": used, "finished": finished_at is not None and k >= finished_at,
                    "answer": "x", "correct": correct_by_cap[k], "conf": conf_by_cap[k], "answer_tokens": 5})
    return {"qid": "q", "full_correct": correct_by_cap[-1], "checkpoints": cps}


class TestPolicy(unittest.TestCase):
    def test_escalates_then_accepts(self):
        r = rec([0, 1, 1], [0.2, 0.95, 0.99])
        o = run_policy(Policy(0.0, 0.9), r)
        self.assertTrue(o.accepted and o.correct)
        self.assertEqual(o.stop_cap, 2048)
        self.assertEqual(o.loss, 0)
        self.assertLess(o.cost, o.cost_restart)     # continuation is cheaper than restarting

    def test_abstain_counts_as_loss_when_full_was_right(self):
        o = run_policy(Policy(0.0, 0.999), rec([1, 1, 1], [0.5, 0.6, 0.7]))
        self.assertFalse(o.accepted)
        self.assertEqual(o.loss, 1)

    def test_probe_start(self):
        o = run_policy(Policy(0.8, 0.0), rec([0, 0, 1], [0.9, 0.9, 0.9]), probs=[0.1, 0.5, 0.85])
        self.assertEqual(o.stop_cap, 4096)

    def test_fixed_budget(self):
        o = run_fixed_budget(rec([0, 1, 1], [0, 0, 0]), 0)
        self.assertEqual(o.loss, 1)


class TestData(unittest.TestCase):
    def test_boxed(self):
        self.assertEqual(last_boxed(r"so \boxed{\frac{1}{2}} done"), r"\frac{1}{2}")
        self.assertEqual(read_forced_answer(r"42} and more"), "42")
        self.assertIsNone(read_forced_answer("42 and no brace"))

    def test_gold_answer_skips_missing_and_empty(self):
        sol = {"question": "problem", "solution": "solution"}
        self.assertEqual(gold_answer({"solution": r"so $\boxed{7}$."}, sol), "7")
        self.assertIsNone(gold_answer({"solution": r"there are $\boxed{}$ primes"}, sol))   # MATH train 5341, 5343
        self.assertIsNone(gold_answer({"solution": "no box at all"}, sol))
        ans = {"question": "problem", "answer": "answer"}
        self.assertEqual(gold_answer({"answer": 12}, ans), "12")
        self.assertIsNone(gold_answer({"answer": "  "}, ans))

    def test_grading_fallback(self):
        self.assertTrue(is_correct(r"\dfrac{1}{2}", r"\frac{1}{2}"))
        self.assertTrue(is_correct("1,000", "1000"))
        self.assertFalse(is_correct("3", "4"))

    def test_splits_are_disjoint(self):
        qs = [{"qid": f"p{i}", "role": "pool"} for i in range(100)] + [{"qid": "t0", "role": "test_only"}]
        sp = make_splits(qs, {"seed": 0, "train_frac": 0.4, "calib_frac": 0.5, "n_splits": 3})
        for s in sp["splits"]:
            self.assertFalse(set(s["calib"]) & set(s["test"]))
            self.assertFalse(set(s["calib"]) & set(sp["train"]))
        self.assertEqual(sp["test_only"], ["t0"])


class TestEvaluateEndToEnd(unittest.TestCase):
    def test_synthetic(self):
        rng = random.Random(1)
        trajs = {}
        for i in range(3000):
            d = rng.random()  # difficulty
            corr = [int(rng.random() > d + 0.3), int(rng.random() > d + 0.1), int(rng.random() > d)]
            corr = [max(corr[:k + 1]) for k in range(3)]  # once right, stays right
            conf = [min(1, max(0, c * 0.7 + rng.random() * 0.3)) for c in corr]
            r = rec(corr, conf)
            r["qid"] = f"q{i}"
            trajs[r["qid"]] = r
        ids = list(trajs)
        splits = {"train": ids[:1000], "test_only": [], "splits": [
            {"calib": ids[1000:2000], "test": ids[2000:]}, {"calib": ids[2000:], "test": ids[1000:2000]}]}
        cfg = {"budgets": [1024, 2048, 4096], "calibration": {"eps": 0.03, "delta": 0.1},
               "grid": {"tau": [0.0], "lam": [0.0, 0.5, 0.7, 0.8, 0.9]}}
        rep = evaluate(trajs, None, splits, cfg)
        self.assertEqual(rep["n_splits"], 2)
        self.assertLess(rep["ours_tokens"]["mean"], rep["full_budget_tokens"]["mean"])


if __name__ == "__main__":
    unittest.main()
