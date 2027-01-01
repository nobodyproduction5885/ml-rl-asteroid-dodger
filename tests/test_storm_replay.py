"""Headless checks for targeted replay, retention and champion selection."""

import copy
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("Failure replay requires PyTorch")

from scripts import storm_replay as r  # noqa: E402


class Idle:
    def act(self, env):
        return 0


def flight(hit=False, reward=320):
    return dict(collision=hit, reward=reward, ticks=320, moves=0)


def scores():
    return dict(
        Storm=[flight(True, 50), flight()],
        Gates=[flight(), flight(True)],
        Slalom=[flight(), flight(True)],
    )


class ReplayTests(unittest.TestCase):
    def test_tiers_are_bounded_and_stable_between_thresholds(self):
        for wins, expected in [(0, 1), (3, 1), (4, 2), (8, 2), (9, 3)]:
            self.assertEqual(r.adjust(2, wins, 12), expected)
        self.assertEqual(r.adjust(4, 12, 12), 4)
        self.assertEqual(r.adjust(1, 0, 12), 1)
        self.assertEqual(r.adjust(2, 0, 0), 2)

    def test_ambush_is_fixed_before_play_and_repeatable(self):
        for tier in range(1, 5):
            a, b = (r.arena("Ambush", 57, tier) for _ in range(2))
            self.assertEqual(a.asteroid_speed, 8 + tier)
            self.assertEqual(a.num_asteroids, r.sc.COUNT)
            self.assertEqual(
                r.lab.rollout(a, 57, Idle(), True), r.lab.rollout(b, 57, Idle(), True)
            )
        with self.assertRaises(ValueError):
            r.arena("Ambush", 57, 5)

    def test_collision_replay_relabels_only_the_final_window(self):
        history, hit = r.trace("Ambush", 57, Idle())
        self.assertTrue(hit)
        self.assertGreater(len(history), r.WINDOW)
        labels = r.corrections("Ambush", 57, 3, history)
        self.assertGreater(len(labels), 0)
        self.assertLessEqual(len(labels), r.WINDOW)
        self.assertTrue(any(action != 0 for _, action in labels))
        start = len(history) - r.WINDOW
        self.assertTrue(
            all(any(state is x for x, _ in history[start:]) for state, _ in labels)
        )
        with self.assertRaisesRegex(ValueError, "Expected a collision"):
            r.corrections("Ambush", 57, 3, history[:-1])
        history[-1][0][:] = -1
        with self.assertRaisesRegex(ValueError, "diverged"):
            r.corrections("Ambush", 57, 3, history)

    def test_mining_skips_unsolved_and_prefers_earliest_correctable_hit(self):
        def trace(pattern, seed, pilot, tier):
            if pattern == "Storm":
                return [], True
            if pilot is r.TEACHER:
                return [], seed % 3 == 0
            return [None] * (1, 5, 3)[seed % 3], True

        with (
            patch.object(r, "trace", trace),
            patch.object(r, "corrections", return_value=[1]),
        ):
            failures = []
            logs = r.mine(Idle(), 0, 3, failures, [])
        self.assertEqual([x["seed"] for x in logs], list(range(2, 36, 3)))
        self.assertEqual(len(failures), 12)

    def test_rehearsal_requires_success_on_both_patterns(self):
        with patch.object(r, "trace", side_effect=lambda p, *_: ([1], p == "Slalom")):
            with self.assertRaisesRegex(ValueError, "Slalom"):
                r.rehearse(Idle(), 1)

    def test_more_storm_clears_cannot_hide_lost_skills_or_lower_reward(self):
        old = scores()
        self.assertFalse(r.qualifies(old, old))
        better = copy.deepcopy(old)
        better["Storm"][0] = flight()
        self.assertTrue(r.qualifies(old, better))
        for pattern in ("Gates", "Slalom"):
            changed = copy.deepcopy(better)
            changed[pattern].reverse()
            self.assertFalse(r.qualifies(old, changed))
        better["Storm"][0]["reward"] = 40
        self.assertFalse(r.qualifies(old, better))
        better["Slalom"].pop()
        with self.assertRaises(ValueError):
            r.qualifies(old, better)

    def test_training_preserves_incumbent_and_flies_without_teacher(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            pilot = r.dqn.SensorPolicy(r.dqn.DQN(r.sc.WIDTH, 3))
        original = copy.deepcopy(pilot.model.state_dict())
        env = r.arena("Storm", 10)
        sample = [(r.dqn.sensors(env), 0)]
        trained = r.fit(pilot, sample, sample, sample, 10)
        self.assertTrue(
            all(
                torch.equal(v, original[k]) for k, v in pilot.model.state_dict().items()
            )
        )
        self.assertTrue(
            any(
                not torch.equal(v, original[k])
                for k, v in trained.model.state_dict().items()
            )
        )
        with patch.object(r.lab.Policy, "act", side_effect=AssertionError):
            self.assertIn(trained.act(env), env.VALID_ACTIONS)

    def test_manifest_controls_next_run_and_verifies_checkpoint_bytes(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)
            model = source / "round-1.pth"
            model.write_bytes(b"original")
            data = dict(schema=1, winner=r.snapshot(model), next_seed=121001)
            manifest = source / "champion.json"
            manifest.write_text(json.dumps(data))
            path, digest, start = r.load_source(source)
            self.assertEqual((path, start), (model.resolve(), 121001))
            model.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                r.dqn.restore(path, r.sc.WIDTH, digest)
            data["winner"]["file"] = "../outside.pth"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checkpoint name"):
                r.load_source(source)


if __name__ == "__main__":
    unittest.main()
