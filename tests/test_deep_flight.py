"""Forecast geometry, teacher isolation, independent training and retention."""

import copy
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
    raise unittest.SkipTest("Deep flight requires PyTorch")

from scripts import deep_flight as deep  # noqa: E402


class ForecastTests(unittest.TestCase):
    def test_every_lane_matches_the_game_collision_rule(self):
        for pattern in deep.PATTERNS:
            env = deep.arena(pattern, 55)
            for i, rock in enumerate(env.asteroids):
                rock.y = i * 27
            masks = deep.forecast(env)
            self.assertEqual(len(masks), 26)
            for mask in masks:
                for rock in env.asteroids:
                    rock.descend(env.asteroid_speed)
                for lane in range(deep.LAST + 1):
                    env.player_x = lane * deep.STEP
                    self.assertEqual(
                        bool(mask & (1 << lane)),
                        any(env._collides_with_player(rock) for rock in env.asteroids),
                    )

    def test_prediction_extends_past_old_horizon_and_excludes_hidden_rocks(self):
        env = deep.arena("Storm", 10)
        for rock in env.asteroids:
            rock.y = -1
        self.assertFalse(any(deep.forecast(env)))
        rock.y = 3
        self.assertFalse(any(deep.forecast(env)[:16]))
        self.assertTrue(any(deep.forecast(env)[16:]))
        env.timestep = env.max_timesteps - 1
        self.assertEqual(deep.forecast(env), [0])

    def test_teacher_checks_future_escape_and_can_decline_impossible_states(self):
        # Only the right move can reach lane 12 two ticks from now.
        self.assertEqual(deep.teacher(10, [0, deep.ALL ^ (1 << 12)]), 2)
        self.assertIsNone(deep.teacher(10, [deep.ALL]))
        self.assertEqual(deep.targets(0), (0, 0, 1))
        self.assertEqual(deep.targets(78), (78, 77, 78))

    def test_barrage_is_repeatable_across_respawns_and_reset(self):
        env = deep.arena("Barrage", 73)
        initial = [(a.x, a.y) for a in env.asteroids]
        self.assertEqual(abs(initial[0][1] - initial[-1][1]), 14)
        for row in env.waves:
            self.assertEqual(
                [b - a for a, b in zip(row, row[1:]) if b - a >= 50], [row[6] - row[5]]
            )
            self.assertIn(row[6] - row[5], (56, 60, 64))
        for _ in range(3):
            for _ in range(28):
                env.step(0)
            self.assertEqual(abs(env.asteroids[0].y - env.asteroids[-1].y), 14)
        env.reset()
        self.assertEqual(initial, [(a.x, a.y) for a in env.asteroids])
        self.assertEqual(env.waves, deep.arena("Barrage", 73).waves)

    def test_mirroring_swaps_left_and_right(self):
        env = deep.arena("Ambush", 99)
        for i, rock in enumerate(env.asteroids):
            rock.y = i * 20
        original = deep.features(24, deep.forecast(env))
        for rock in env.asteroids:
            rock.x = env.width - rock.x
        mirrored = deep.features(deep.LAST - 24, deep.forecast(env))
        for k in range(0, 18, 3):
            stop = k + 3
            self.assertEqual(
                [original[k], original[k + 2], original[k + 1]], mirrored[k:stop]
            )


class PilotTests(unittest.TestCase):
    def test_seeds_are_independent_and_reproducible(self):
        rng = torch.get_rng_state()
        a, b, c = [deep.network(i) for i in (11, 12, 11)]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(torch.equal(a[0].weight, b[0].weight))
        self.assertTrue(torch.equal(a[0].weight, c[0].weight))

    def test_inference_matches_saved_network_without_teacher_or_planner(self):
        model = deep.network(7)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.pth"
            torch.save(model.state_dict(), path)
            cp = dict(**deep.replay.snapshot(path), kind="deadline")
            pilot = deep.restore(path, cp)
            env = deep.arena("Barrage", 7)
            with (
                patch.object(deep, "teacher", side_effect=AssertionError),
                patch.object(deep.lab.Policy, "act", side_effect=AssertionError),
            ):
                for _ in range(64):
                    state = deep.features(env.player_x // 5, deep.forecast(env))
                    expected = int(model(torch.tensor(state)).argmax())
                    self.assertEqual(pilot.act(env), expected)
                    if env.step(expected)[2]:
                        break
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "digest"):
                deep.restore(path, cp)

    def test_validation_disallows_regression_on_either_attack(self):
        clear = dict(collision=False, reward=320, ticks=320, moves=0)
        hit = dict(collision=True, reward=-10, ticks=91, moves=0)
        improved = {p: [clear] for p in deep.PATTERNS}
        old = dict(improved, Storm=[hit])
        self.assertTrue(deep.qualifies(old, improved))
        for pattern in ("Ambush", "Barrage", "Gates", "Slalom"):
            changed = copy.deepcopy(improved)
            changed[pattern] = [hit]
            self.assertFalse(deep.qualifies(old, changed))

    def test_test_results_cannot_change_rank(self):
        scores = {p: dict(clears=10, reward=100) for p in deep.PATTERNS}
        a = dict(eligible=True, validation=scores)
        b = dict(a, test={"Storm": dict(clears=1)})
        self.assertEqual(deep.rank(a), deep.rank(b))
        self.assertGreater(deep.rank(a), deep.rank(dict(b, eligible=False)))


if __name__ == "__main__":
    unittest.main()
