"""Run offline with python -I -B -S tests/test_dodge_lab.py or with pytest."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import dodge_lab as lab  # noqa: E402
from src.asteroid_game.env import Asteroid  # noqa: E402


class DodgeLabTests(unittest.TestCase):
    def test_grid_bounds(self):
        for value in (0, -1, True, 4.5, 61):
            with self.assertRaises(ValueError):
                lab.Policy(value, 0)
        with self.assertRaises(ValueError):
            lab.Policy(1, -1)
        with tempfile.TemporaryDirectory() as folder:
            grid = Path(folder) / "grid.json"
            for axis in ([5, 5], list(range(1, 34))):
                grid.write_text(
                    json.dumps(
                        {
                            "sweep_id": "test",
                            "grid": {"lookahead": axis, "margin": [0, 5]},
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    lab.candidates(grid)

    def test_reaction_window_and_direction(self):
        env = lab.AsteroidDodgerEnv(seed=5)
        env.asteroids = [Asteroid(env.player_x + 10, env.player_y - 30)]
        self.assertEqual(lab.Policy(2, 0).act(env), 0)
        self.assertEqual(lab.Policy(5, 0).act(env), 2)
        env.asteroids[0].x += 30
        self.assertEqual(lab.Policy(5, 0).act(env), 1)
        env.asteroids[0].y = -1
        self.assertEqual(lab.Policy(5, 0).act(env), 0)

    def test_can_plan_around_two_nearby_rocks(self):
        env = lab.AsteroidDodgerEnv(seed=8)
        x = env.player_x
        env.asteroids = [
            Asteroid(x + 42, env.player_y - 50),
            Asteroid(x - 3, env.player_y - 52),
        ]
        # Moving left for the first rock drives into the second. There is
        # enough time to clear both to the right with a longer lookahead.
        self.assertEqual(lab.Policy(14, 0, timed_escape=False).act(env), 2)
        self.assertEqual(lab.Policy(14, 0).act(env), 2)

    def test_time_separated_threats_require_a_turn(self):
        env = lab.AsteroidDodgerEnv(
            num_asteroids=2, seed=2, asteroid_speed=20, max_timesteps=4
        )
        x, y = env.player_x, env.player_y
        # Move left for ticks 1 and 2, then return as the second rock arrives.
        env.asteroids = [Asteroid(x + 46, y - 30), Asteroid(x, y - 70)]
        policy = lab.Policy(4, 0)
        self.assertIsNone(policy.straight_lane(env, env.asteroids))
        for expected in (x - 5, x - 5, x, x):
            _, _, _, info = env.step(policy.act(env))
            self.assertFalse(info["collision"])
            self.assertEqual(env.player_x, expected)

    def test_previous_collisions(self):
        cases = [
            ("Rush", 8032, 58),
            ("Storm", 8036, 196),
            ("Storm", 8040, 46),
            ("Storm", 8041, 42),
            ("Storm", 8044, 134),
        ]
        for level, seed, tick in cases:
            with self.subTest(level=level, seed=seed):
                previous = lab.play(level, seed, lab.BASELINE)
                self.assertTrue(previous["collision"])
                self.assertEqual(previous["ticks"], tick)
                updated = lab.play(level, seed, lab.Policy(20, 5))
                self.assertFalse(updated["collision"])
                self.assertEqual(updated["ticks"], lab.ARENA["max_timesteps"])

    def test_escape_obeys_walls_and_uses_last_surviving_route(self):
        env = lab.AsteroidDodgerEnv(seed=17, asteroid_speed=20)
        env.player_x = 0
        # Only moving right survives tick one. Every position is hit at tick two.
        rocks = [Asteroid(3, env.player_y - 30), Asteroid(20, env.player_y - 50)]
        self.assertEqual(lab.Policy(3, 0).escape(env, rocks), 2)

    def test_reproducible_controls(self):
        for policy in (None, lab.BASELINE):
            a = lab.play("Rush", 12, policy, True)
            b = lab.play("Rush", 12, policy, True)
            self.assertEqual(a, b)
            self.assertEqual(len(a["frames"]), a["ticks"] + 1)
            self.assertEqual(a["reward"], a["ticks"] - 101 * a["collision"])
            if not a["collision"]:
                self.assertEqual(a["ticks"], lab.ARENA["max_timesteps"])

    def test_selection_prioritizes_clears_then_reward_then_effort(self):
        results = [(320, True, 1), (320, False, 12), (320, False, 6)]
        policies = [lab.Policy(i, 0) for i in range(1, 4)]

        def fixture(level, seed, policy):
            ticks, collision, moves = results[policy.lookahead - 1]
            return dict(
                ticks=ticks,
                collision=collision,
                moves=moves,
                reward=ticks - 101 * collision,
            )

        with patch.object(lab, "play", fixture):
            ranking = lab.select(policies, range(1))
        self.assertEqual([row["policy"]["lookahead"] for row in ranking], [3, 2, 1])

    def test_paired_trials_and_holdout(self):
        with patch.object(lab, "candidates", return_value=[lab.BASELINE]):
            with patch.object(lab, "play", wraps=lab.play) as spy:
                data = lab.experiment(lab.GRID, 91, 2)
        self.assertEqual(data["tuning"], [91, 92])
        self.assertEqual(data["holdout"], [93, 94])
        self.assertEqual(
            [call.args[1] for call in spy.call_args_list[:6]], [91, 92] * 3
        )
        self.assertEqual(len(data["cases"]), 6)
        for case in data["cases"]:
            self.assertIn(case["seed"], data["holdout"])
            self.assertEqual(case["results"]["baseline"], case["results"]["selected"])
        self.assertEqual(data["scores"]["baseline"], data["scores"]["selected"])

    def test_identical_asteroid_schedule(self):
        first = lab.play("Storm", 55, None, True)
        other = lab.play("Storm", 55, lab.Policy(9, 5), True)
        for a, b in zip(first["frames"], other["frames"]):
            self.assertEqual(a[1:], b[1:])

    def test_reports_are_local_unique_and_escaped(self):
        data = {"value": "</script><script>unsafe()"}
        with self.assertRaises(ValueError):
            lab.write_report(data, lab.ROOT)
        with tempfile.TemporaryDirectory() as folder:
            one = lab.write_report(data, Path(folder))
            two = lab.write_report(data, Path(folder))
            self.assertNotEqual(one, two)
            self.assertEqual(json.loads((one / "results.json").read_text()), data)
            page = (one / "review.html").read_text(encoding="utf-8")
            self.assertNotIn(data["value"], page)
            self.assertNotIn("__RESULTS__", page)

    def test_budget(self):
        for seed, size in ((-1, 2), (0, 0), (1, 51)):
            with self.assertRaises(ValueError):
                lab.experiment(lab.GRID, seed, size)


if __name__ == "__main__":
    unittest.main()
