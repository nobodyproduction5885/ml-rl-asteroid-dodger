"""Exercise the accelerated trainer, observation boundary and rescue diagnostics."""

import sys
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("Escape lab needs PyTorch")

from scripts import escape_lab as e  # noqa: E402


class EscapeTests(unittest.TestCase):
    def test_strict_cuda_does_not_fall_back(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA required"):
                e.hardware.select_device("cuda")
            self.assertEqual(e.hardware.select_device("auto").type, "cpu")
            with self.assertRaises(ValueError):
                e.hardware.select_device("gpu")

    def test_no_update_is_not_training(self):
        model = e.network()
        with self.assertRaisesRegex(ValueError, "No parameter"):
            e.hardware.TrainingMeter(model, torch.device("cpu")).finish(model)

    def test_training_and_checkpoint_portability(self):
        for name in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            device = e.hardware.select_device(name)
            model, info = e.train([([0.4] * 24, [0.5, -0.1])] * 12, 54, device)
            self.assertTrue(info["weights_changed"])
            self.assertEqual(info["device"], str(device))
            self.assertEqual(next(model.parameters()).device.type, "cpu")
            self.assertFalse(model.training)
            if name == "cuda":
                self.assertGreater(info["peak_allocated_bytes"], 0)
            gru = e.memory.Memory().to(device)
            meter = e.hardware.TrainingMeter(gru, device)
            rows = [(torch.ones(n, 14), torch.zeros(n, 79)) for n in [12, 51]]
            e.memory.train(gru, rows, torch.optim.Adam(gru.parameters()))
            self.assertTrue(meter.finish(gru)["weights_changed"])

    def test_resume_checks_payload(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            e.cache(run, "trial", lambda: 12)
            self.assertEqual(e.cache(run, "trial", lambda: 42), 12)
            path = run / "trial.json"
            path.write_text(path.read_text().replace('"12"', '"99"'))
            with self.assertRaisesRegex(ValueError, "digest"):
                e.cache(run, "trial", lambda: 33)

    def test_hindsight_distinguishes_late_and_impossible(self):
        self.assertEqual(e.escape.hindsight([1, 1, 1], [0, 2], 2), 1)
        self.assertEqual(e.escape.hindsight([0, 0, 0], [0, 3], 2), 2)
        self.assertIsNone(e.escape.hindsight([0, 0, 0], [0, 7], 2))
        with self.assertRaises(ValueError):
            e.escape.hindsight([0, 0], [0], 2)

    def test_all_first_actions_match_exhaustive_forward_search(self):
        rng = Random(55)
        for _ in range(100):
            targets = e.deep.targets(rng.randrange(79))
            masks = [rng.getrandbits(79) for _ in range(26)]
            scores = e.escape.exits(targets, masks, e.deep.ALL)
            for first, score in zip(targets, scores):
                possible = {first}
                ticks = 0
                for mask in masks:
                    possible = {x for x in possible if not mask & (1 << x)}
                    if not possible:
                        break
                    ticks += 1
                    possible = {y for x in possible for y in e.deep.targets(x)}
                self.assertEqual(score.ticks, ticks)
            best = e.escape.emergency(scores, 0)
            self.assertEqual(scores[best].ticks, max(s.ticks for s in scores))

    def test_guard_favors_longest_escape_even_if_all_routes_end(self):
        masks = [e.deep.ALL ^ (1 << 40), 0, e.deep.ALL] + [0] * 23
        obs = (masks, e.np.zeros(79), e.np.zeros(79))
        self.assertEqual(e.rescue(39, obs), 2)
        for gains in ((5, 0), (0, 5), (-1, -1)):
            choose = e.selector(lambda x: torch.tensor(gains), e.a.PROFILES[0])
            self.assertEqual(choose(39, obs), 2)

    def test_replay_requires_identical_prefix_and_checks_real_crash(self):
        models = [e.memory.Memory().eval() for _ in range(2)]
        case = e.a.fly(710101, models, {"baseline": "safe"}, 128, record=True)
        result = case["results"]["baseline"]
        profile = e.a.PROFILES[0]
        self.assertEqual(
            e.replay(case, models, profile)["forks"][-1]["depth"], result["ticks"]
        )
        result["positions"][1] += 5
        with self.assertRaisesRegex(ValueError, "trajectory"):
            e.replay(case, models, profile)
        crash = e.a.fly(101, models, {"wait": lambda x, y: 0}, 1920, record=True)
        self.assertTrue(crash["results"]["wait"]["collision"])
        self.assertGreater(e.diagnose(crash)["wait"]["warning"], 0)
        crash["results"]["wait"]["collision"] = False
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            e.diagnose(crash)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
