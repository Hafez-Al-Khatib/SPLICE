import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper" / "scripts"))
from io_budget_model import select_profiles  # noqa: E402


class ProfileSelectionTests(unittest.TestCase):
    def test_full_profiles_outrank_newer_smokes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for day, (name, args, label) in enumerate([
                ("target", {}, "older_full"),
                ("target", {"max_batches": None}, "newer_full"),
                ("target", {"max_batches": 1}, "bounded"),
                ("target", {"calib_tokens": 2048}, "short_calibration"),
                ("target", {"eval_tokens": 1024}, "short_evaluation"),
                ("smoke_only", {"max_batches": 1}, "older_smoke"),
                ("smoke_only", {"eval_tokens": 1024}, "newer_smoke"),
            ], start=1):
                (directory / f"{label}.json").write_text(json.dumps({
                    "created_utc": f"2026-12-{day:02d}T00:00:00Z",
                    "model": {"name": name},
                    "args": args,
                    "results": {"expert_bytes_4k_aligned": {"int2_iq2xxs": 4096}},
                }), encoding="utf-8")

            selected = select_profiles(str(directory / "*.json"))
            self.assertEqual(selected["target"][1].name, "newer_full.json")
            self.assertEqual(selected["smoke_only"][1].name, "newer_smoke.json")
