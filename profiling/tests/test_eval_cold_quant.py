import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_cold_quant as ev  # noqa: E402


class ColdQuantTests(unittest.TestCase):
    def test_hot_sets_use_calibration_only_and_break_ties_by_expert_id(self):
        idx = np.array([[[5], [5], [4], [2], [8], [8], [8], [8], [8]]])
        trace = ev.RoutingTrace(ev.MODEL, "qwen2_moe", 10, 1, [0], idx, np.array([0, 4, 9]),
                                ["calib", "gsm8k"], meta={"revision": "pinned"})
        n, masks = ev.hot_sets(trace, "pinned")
        self.assertEqual(n, 4)
        self.assertEqual(np.flatnonzero(masks[20][0]).tolist(), [2, 5])
        self.assertEqual(np.flatnonzero(masks[30][0]).tolist(), [2, 4, 5])
        with self.assertRaisesRegex(ValueError, "pinned revision"):
            ev.hot_sets(trace, "different")

    def test_hot_and_cold_weights_use_different_bits(self):
        class Expert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                w = torch.linspace(-1, 1, 64).reshape(1, 64)
                for name in ("gate_proj", "up_proj", "down_proj"):
                    setattr(self, name, SimpleNamespace(weight=w.clone()))
        hot, cold = Expert(), Expert()
        shared = Expert()
        original = shared.gate_proj.weight.clone()
        mlp = SimpleNamespace(experts=[hot, cold], shared_expert=shared)
        model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]))

        ev.quantize_experts(model, [0], [[True, False]], 3)

        for name in ("gate_proj", "up_proj", "down_proj"):
            self.assertEqual(getattr(hot, name).weight.unique().numel(), 16)
            self.assertEqual(getattr(cold, name).weight.unique().numel(), 8)
            self.assertTrue(torch.equal(getattr(shared, name).weight, original))

    def test_gsm8k_exact_match_uses_final_marked_numeric_answer(self):
        self.assertTrue(ev.exact_match("#### 5\n\n#### -1,250.00", "reasoning\n#### -1250"))
        self.assertFalse(ev.exact_match("There are 12.", "#### 12"))
        self.assertFalse(ev.exact_match("#### 123", "#### 12"))

    def test_humaneval_runs_in_restricted_container_with_completion_on_stdin(self):
        with patch.object(ev.subprocess, "run", return_value=SimpleNamespace(returncode=42)) as run:
            self.assertTrue(ev.humaneval_pass("def f():\n", "    return 1\ndef another():\n", "tests", "f"))
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["docker", "run"])
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")
        self.assertIn("--read-only", cmd)
        self.assertEqual(cmd[cmd.index("--cap-drop") + 1], "ALL")
        self.assertEqual(cmd[cmd.index("--user") + 1], "65534:65534")
        self.assertNotIn("--volume", cmd)
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), ["def f():\n    return 1", "tests", "f"])

    def test_humaneval_cleans_up_on_timeout_and_fails_closed_on_docker_error(self):
        with patch.object(ev.subprocess, "run", side_effect=[subprocess.TimeoutExpired(["docker"], 10), None]) as run:
            self.assertFalse(ev.humaneval_pass("", "", "", "f"))
            first, second = [c.args[0] for c in run.call_args_list]
            self.assertEqual(second, ["docker", "rm", "--force", first[first.index("--name") + 1]])
        with patch.object(ev.subprocess, "run", return_value=SimpleNamespace(returncode=125)):
            with self.assertRaisesRegex(RuntimeError, "sandbox failed"):
                ev.humaneval_pass("", "", "", "f")

    def test_projection_weights_benchmarks_by_their_full_sizes(self):
        pilot = {"bf16": {"setup_s": 1, "tasks": {"gsm8k": {"wall_s": 40, "problems": 2},
                                                "humaneval": {"wall_s": 30, "problems": 2}}}}
        self.assertEqual(ev.estimate(pilot, {"gsm8k": 100, "humaneval": 20}, repeats=5), (5, 11500))
