"""Regression tests for deterministic wave layouts and teacher isolation."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("The curriculum requires PyTorch")

from scripts import storm_curriculum as sc  # noqa: E402


class CurriculumTests(unittest.TestCase):
    def test_all_modes_get_same_layouts(self):
        staged = sc.schedule("staged", 23)
        self.assertEqual(len(set(staged)), 96)
        self.assertEqual(staged, sc.schedule("guided", 23))
        self.assertEqual(
            [staged[i][0] for i in (0, 16, 32, 48)],
            ["Warmup", "Storm", "Gates", "Slalom"],
        )
        shuffled = sc.schedule("shuffled", 23)
        self.assertNotEqual(staged, shuffled)
        self.assertCountEqual(staged, shuffled)
        self.assertTrue(all(seed > 2**31 + 61 for _, seed in staged))
        self.assertEqual(shuffled, sc.schedule("shuffled", 23))

    def test_one_traversable_gap_per_wave(self):
        for pattern, gap in (("Gates", 110), ("Slalom", 80)):
            for seed in range(30):
                last = 220
                for row in sc.rows(pattern, seed):
                    self.assertEqual((len(row), row[0], row[-1]), (12, 12, 428))
                    self.assertEqual(
                        [b - a for a, b in zip(row, row[1:]) if b - a >= 50], [gap]
                    )
                    center = (row[5] + row[6]) // 2
                    self.assertLessEqual(abs(last - center), 70)
                    if pattern == "Slalom" and last != 220:
                        self.assertLess((last - 220) * (center - 220), 0)
                    last = center

    def test_wave_reset_and_matched_trajectories(self):
        for pattern in ("Gates", "Slalom"):
            env = sc.arena(pattern, 27)
            first = sc.lab.rollout(env, 27, sc.dqn.PLANNER, True)
            self.assertFalse(first["collision"])
            self.assertEqual(len(first["frames"]), 321)
            env.reset()
            replay = sc.lab.rollout(env, 27, sc.dqn.PLANNER, True)
            self.assertEqual(first, replay)
            other = sc.lab.rollout(sc.arena(pattern, 27), 27, None, True)
            for left, right in zip(first["frames"], other["frames"]):
                self.assertEqual(left[1:], right[1:])

    def test_storm_remains_compatible(self):
        self.assertEqual(
            sc.lab.play("Storm", 17, None, True),
            sc.lab.rollout(sc.arena("Storm", 17), 17, None, True),
        )

    def test_guidance_ends_before_last_stage(self):
        self.assertEqual(sc.advice("guided", 1), 0.75)
        self.assertGreater(sc.advice("guided", 64), 0)
        self.assertEqual(sc.advice("guided", 65), 0)
        for mode in ("staged", "shuffled"):
            self.assertEqual(sc.advice(mode, 1), 0)

    def test_neural_evaluation_cannot_call_planner(self):
        with torch.random.fork_rng(devices=[]):
            model = sc.dqn.SensorPolicy(sc.dqn.DQN(sc.WIDTH, 3))
        with patch.object(
            sc.lab.Policy, "act", side_effect=AssertionError("teacher leak")
        ):
            self.assertEqual(sc.evaluate(model, [51])["episodes"], 3)


if __name__ == "__main__":
    unittest.main()
