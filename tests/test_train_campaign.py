"""Offline checks for reward comparisons and validation-only selection."""

import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("The training campaign requires PyTorch")

from scripts import train_campaign as c  # noqa: E402
from src.asteroid_game.env import Asteroid  # noqa: E402


class CampaignTests(unittest.TestCase):
    def test_disjoint_seeds_and_budget(self):
        a, b, d = c.split_seeds(0, 50)
        self.assertEqual(len(set(a + b + d)), 61)
        for seed, size in [(-1, 4), (1, 0), (1, 51)]:
            with self.assertRaises(ValueError):
                c.split_seeds(seed, size)

    def test_sensor_edges_arrival_and_walls(self):
        env = c.AsteroidDodgerEnv(seed=1, num_asteroids=4)
        env.asteroids = [Asteroid(env.player_x, env.player_y - env.asteroid_radius)]
        state = c.sensors(env)
        self.assertEqual(len(state), env.observation_size())
        self.assertEqual(list(state[3:6]), [1, 0, 0])
        env.asteroids[0].y -= env.asteroid_speed
        self.assertEqual(c.sensors(env)[3], 15 / 16)
        env.asteroids[0].y = -1
        env.player_x = 0
        self.assertEqual(list(c.sensors(env)), [1] * 4 + [0] * 5)

    def test_training_penalty_only(self):
        state = c.np.array([1, 0, 0])
        self.assertAlmostEqual(c.learning_reward(1, state, 1, "scaled"), 0.01)
        self.assertAlmostEqual(c.learning_reward(1, state, 1, "shaped"), -0.092)
        self.assertEqual(c.learning_reward(-100, state, 0, "shaped"), -1)
        with self.assertRaises(ValueError):
            c.learning_reward(1, state, 0, "other")

    def test_test_scores_do_not_select_checkpoint(self):
        record = dict(seed=1, episode=32, validation=dict(clears=3, reward=32, moves=8))
        later = dict(record, episode=72, test=dict(clears=24))
        self.assertEqual(min([later, record], key=c.rank), record)
        later["validation"] = dict(clears=4, reward=9, moves=12)
        self.assertEqual(min([record, later], key=c.rank), later)

    def test_checkpoint_round_trip_and_tamper_rejection(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = c.train(root, "Drift", "shaped", 31, [61], (2, 4))
            self.assertEqual(len(run["checkpoints"]), 2)
            best = run["best"]
            path = root / best["file"]
            model = c.restore(path, 9, best["sha256"])
            stats = c.lab.summary([c.lab.play("Drift", 61, model)])
            self.assertEqual(stats, best["validation"])
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "digest"):
                c.restore(path, 9, best["sha256"])
            bad = c.DQN(9, 3)
            with torch.no_grad():
                bad.fc1.weight.fill_(float("nan"))
            torch.save(bad.state_dict(), path)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                c.restore(path, 9, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
