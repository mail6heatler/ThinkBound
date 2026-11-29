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


# ---------------------------------------------------------------- GPU-stack compatibility (fakes, no GPU)

class _CharTok:
    """Character-level stand-in for the HF tokenizer; apply_chat_template behaves like transformers 5 (dict)."""
    eos_token_id = 3

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != self.eos_token_id)

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True, return_dict=True, **kw):
        ids = self.encode("<U>" + msgs[0]["content"] + "<A><think>\n")
        return ({"input_ids": ids, "attention_mask": [1] * len(ids)} if return_dict else ids) if tokenize else ""


class TestCompat(unittest.TestCase):
    def test_chat_prompt_ids_handles_dict_and_list(self):
        from thinkbound.compat import chat_prompt_ids
        tok = _CharTok()
        ids = chat_prompt_ids(tok, "2+2?")
        self.assertTrue(all(isinstance(i, int) for i in ids))
        self.assertEqual(tok.decode(ids), "<U>2+2?<A><think>\n")

        class ListTok(_CharTok):        # older transformers: a plain list
            def apply_chat_template(self, msgs, **kw):
                return self.encode("x")
        self.assertEqual(chat_prompt_ids(ListTok(), "q"), [ord("x")])

    def test_patch_vllm_warmup_installs_stub_once(self):
        import importlib.util
        from thinkbound import compat
        name = compat._MINIMAX_WARMUP
        saved = sys.modules.pop(name, None)
        try:
            first = compat.patch_vllm_warmup()
            if importlib.util.find_spec("vllm") is None:   # vLLM not installed: the import fails, the stand-in goes in
                self.assertTrue(first)
                self.assertIsNone(sys.modules[name].minimax_m3_msa_warmup(object()))
            self.assertFalse(compat.patch_vllm_warmup())   # second call does nothing
        finally:
            sys.modules.pop(name, None)
            if saved is not None:
                sys.modules[name] = saved


class TestCollectWithFakeVLLM(unittest.TestCase):
    """Runs collect.main end to end with a fake vLLM: token-id prompts, caps, read-outs, finished runs, resume."""

    def test_collect_loop(self):
        try:
            import yaml  # noqa: F401  (collect needs it; installed with the package)
        except ImportError:
            self.skipTest("pyyaml not installed")
        import json
        import tempfile
        import types
        from types import SimpleNamespace

        tok = _CharTok()
        long_text = "let me think step by step " * 10        # never finishes on its own
        short_text = "easy: 7.\n</think>\nThe answer is \\boxed{7}."

        class SamplingParams:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        class LLM:
            def __init__(self, **kw):
                self.kw = kw

            def get_tokenizer(self):
                return tok

            def generate(self, prompts, sp, use_tqdm=True):
                res = []
                for p in prompts:
                    ids = p["prompt_token_ids"]
                    assert all(isinstance(i, int) for i in ids), "prompt must be a list of ints"
                    text = tok.decode(ids)
                    if sp.temperature == 0.0:          # read-out branch
                        out = tok.encode("7} done")
                        res.append(SimpleNamespace(outputs=[SimpleNamespace(
                            token_ids=out, finish_reason="length",
                            logprobs=[{t: SimpleNamespace(logprob=-0.1)} for t in out])]))
                        continue
                    body = short_text if "EASY" in text else long_text
                    done = len(text.split("<think>\n", 1)[1])
                    rest = tok.encode(body)[done:done + sp.max_tokens]
                    stop = "EASY" in text and done + len(rest) >= len(body)
                    out = rest + ([tok.eos_token_id] if stop else [])
                    res.append(SimpleNamespace(outputs=[SimpleNamespace(
                        token_ids=out, finish_reason="stop" if stop else "length", logprobs=None)]))
                return res

        fake = types.ModuleType("vllm")
        fake.LLM, fake.SamplingParams = LLM, SamplingParams
        from thinkbound.compat import _MINIMAX_WARMUP
        saved = {k: sys.modules.get(k) for k in ("vllm", _MINIMAX_WARMUP)}
        sys.modules["vllm"] = fake
        try:
            from thinkbound import collect
            with tempfile.TemporaryDirectory() as d:
                qs = [{"qid": "q-easy", "source": "t", "role": "pool", "problem": "EASY one", "answer": "7"},
                      {"qid": "q-hard", "source": "t", "role": "pool", "problem": "hard one", "answer": "7"}]
                with open(Path(d) / "questions.jsonl", "w", encoding="utf-8") as f:
                    f.write("\n".join(json.dumps(q) for q in qs) + "\n")
                cfg = {"model": "fake", "max_model_len": 512, "dtype": "float16", "budgets": [16, 32, 64],
                       "sampling": {"temperature": 0.6, "top_p": 0.95, "seed": 0}, "prompt_suffix": " S",
                       "force_answer": "\n</think>\nThe final answer is \\boxed{", "answer_max_tokens": 8,
                       "batch_size": 8, "out_dir": d}
                cfg_path = Path(d) / "cfg.yaml"
                cfg_path.write_text(json.dumps(cfg), encoding="utf-8")       # JSON is valid YAML
                argv = sys.argv
                sys.argv = ["collect", "--config", str(cfg_path)]
                try:
                    collect.main()
                    rows = {json.loads(l)["qid"]: json.loads(l) for l in open(Path(d) / "trajectories.jsonl", encoding="utf-8")}
                    collect.main()       # resume: nothing left to do, no duplicate rows
                finally:
                    sys.argv = argv
                n_lines = sum(1 for _ in open(Path(d) / "trajectories.jsonl", encoding="utf-8"))
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        self.assertEqual(n_lines, 2)
        easy, hard = rows["q-easy"], rows["q-hard"]
        self.assertEqual([c["cap"] for c in hard["checkpoints"]], [16, 32, 64])
        self.assertEqual([c["tokens_used"] for c in hard["checkpoints"]], [16, 32, 64])
        self.assertFalse(any(c["finished"] for c in hard["checkpoints"]))
        self.assertTrue(all(c["answer"] == "7" and c["correct"] == 1 for c in hard["checkpoints"]))   # forced read-out
        self.assertTrue(easy["checkpoints"][-1]["finished"])
        self.assertEqual(easy["checkpoints"][-1]["answer"], "7")                                   # its own boxed answer
        self.assertEqual(easy["full_correct"], 1)


if __name__ == "__main__":
    unittest.main()
