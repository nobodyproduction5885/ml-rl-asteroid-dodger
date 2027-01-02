"""Regression coverage for the optional CPU comparison."""

import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("CPU comparison needs PyTorch")

from scripts import compare_dqn as bench  # noqa: E402
from scripts import dodge_lab as lab  # noqa: E402


class ComparisonTests(unittest.TestCase):
    def test_storm_regressions(self):
        for seed, tick in [(25027, 99), (25039, 287)]:
            with self.subTest(seed=seed):
                old = lab.play("Storm", seed, bench.PREVIOUS)
                self.assertTrue(old["collision"])
                self.assertEqual(old["ticks"], tick)
                self.assertFalse(lab.play("Storm", seed, bench.CHALLENGER)["collision"])

    def test_invalid_budget(self):
        for args in [(1, 0, 3), (1, 5, 201), (-1, 5, 10)]:
            with self.assertRaises(ValueError):
                bench.compare(lab.ROOT, *args)

    def test_end_to_end(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            run = bench.compare(Path(folder), 570, 1, 2)
            data = json.loads((run / "results.json").read_text())
            self.assertEqual(data["holdout"], [573])
            self.assertEqual(len(data["cases"]), 3)
            self.assertEqual(data["scores"]["dqn"]["episodes"], 3)
            for case in data["cases"]:
                info = data["training"][case["level"]]
                self.assertNotIn(info["seed"], data["holdout"])
                self.assertGreater(info["updates"], 0)
                checkpoint = (run / info["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(checkpoint).hexdigest(), info["sha256"])
                results = case["results"]
                for baseline, neural in zip(
                    results["baseline"]["frames"], results["dqn"]["frames"]
                ):
                    self.assertEqual(baseline[1:], neural[1:])
            self.assertTrue((run / "review.html").is_file())


if __name__ == "__main__":
    unittest.main()
