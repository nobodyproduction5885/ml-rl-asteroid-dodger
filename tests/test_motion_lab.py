"""Regression checks for matched trajectories and the sensor boundary."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("Motion lab requires PyTorch")

from scripts import motion_lab as m  # noqa: E402


class MotionTests(unittest.TestCase):
    def test_per_rock_velocity_and_paired_respawns(self):
        a, b = (m.MotionArena(p, 85) for p in ("Variable", "Crosswind"))
        self.assertGreater(len({r.vy for r in a.asteroids}), 1)
        for _ in range(90):
            for left, right in zip(a.asteroids, b.asteroids):
                self.assertEqual((left.y, left.vy), (right.y, right.vy))
                self.assertEqual(left.vx, 0)
                self.assertIn(abs(right.vx), range(1, 5))
                self.assertIn(right.vy, range(7, 16))
                self.assertLessEqual(12, right.x)
                self.assertLessEqual(right.x, 428)
            a.step(1)
            b.step(2)

    def test_wall_bounces_preserve_remainder_and_velocity(self):
        for start, vx, end in [(13, -4, 15), (426, 4, 426), (428, 2, 426)]:
            rock = m.Rock(start, 10, True, vx, 9)
            rock.descend(1)
            self.assertEqual((rock.x, rock.y, rock.vx), (end, 19, -vx))

    def test_all_lanes_match_simulated_visible_collisions(self):
        env = m.MotionArena("Crosswind", 33)
        for i, rock in enumerate(env.asteroids):
            rock.x = 13 if i % 2 else 427
            rock.vx = -4 if i % 2 else 3
            rock.y = i * 24
        env._update_state_buffer()
        for mask in m.forecast(env.contacts):
            for rock in env.asteroids:
                rock.descend(env.asteroid_speed)
            for lane in range(m.deep.LAST + 1):
                env.player_x = lane * m.deep.STEP
                hit = any(env._collides_with_player(r) for r in env.asteroids)
                self.assertEqual(bool(mask & (1 << lane)), hit)

    def test_hidden_rocks_cannot_change_either_observation(self):
        env = m.MotionArena("Fog", 42)
        for r in env.asteroids:
            r.y = -10
        r.x, r.y = 90, 150
        env._update_state_buffer()
        before = env.get_state()
        self.assertEqual(env.contacts, ())
        r.x, r.y, r.vx, r.vy = 199, 179, -4, 15
        env._update_state_buffer()
        self.assertEqual(env.contacts, ())
        self.assertTrue((env.get_state() == before).all())
        self.assertFalse(any(m.forecast(env.contacts)))
        r.x = 200
        env._update_state_buffer()
        self.assertEqual(env.contacts, ((200, 179, -4, 15),))
        r.x, r.y = 199, 180
        env._update_state_buffer()
        self.assertEqual(env.contacts, ((199, 180, -4, 15),))
        self.assertTrue(any(m.forecast(env.contacts)))

    def test_fog_changes_sensors_but_never_world_physics(self):
        a, b = (m.MotionArena(p, 98) for p in ("Crosswind", "Fog"))
        self.assertIsNone(a.fog_left())
        hidden = False
        for t in range(90):
            self.assertEqual(a.asteroids, b.asteroids)
            self.assertTrue(set(b.contacts) <= set(a.contacts))
            hidden |= len(b.contacts) < len(a.contacts)
            self.assertTrue(0 <= b.fog_left() <= 240)
            a.step(t % 3)
            b.step(0)
        self.assertTrue(hidden)

    def test_deterministic_control_and_unassisted_scoring(self):
        self.assertEqual(m.straight(39, [0] * 26), 0)
        self.assertEqual(m.straight(39, [1 << 39] * 26), 1)
        self.assertEqual(m.straight(39, [3 << 38] * 26), 2)
        pilot = m.neural(m.deep.Pilot(m.deep.network(9)))
        with patch.object(m.deep, "teacher", side_effect=AssertionError):
            track = []
            for control in (m.straight, pilot):
                result = m.flight("Crosswind", 5, control, track=track)
                self.assertEqual(len(result["positions"]), result["ticks"] + 1)
                self.assertGreaterEqual(len(track), result["ticks"] + 1)

    def test_endurance_continues_identical_fog_layout(self):
        self.assertEqual(m.LIMITS["Endurance"], 960)
        a, b = [], []
        short = m.flight("Fog", 87, m.straight, track=a)
        long = m.flight("Endurance", 87, m.straight, track=b)
        self.assertEqual(a, b[: len(a)])
        self.assertEqual(short["positions"], long["positions"][: len(a)])
        self.assertEqual(short["ticks"], min(320, long["ticks"]))
        if short["collision"]:
            self.assertEqual(short, long)

    def test_long_survival_timeout_and_frame_count(self):
        with patch.object(m.MotionArena, "_collides_with_player", return_value=False):
            track = []
            result = m.flight("Endurance", 81, m.straight, track=track)
        self.assertEqual(result["ticks"], 960)
        self.assertEqual(result["reward"], 960)
        self.assertFalse(result["collision"])
        self.assertEqual(len(track), 961)

    def test_rank_only_uses_validation(self):
        scores = {p: dict(clears=4, ticks=123) for p in m.LIMITS}
        self.assertEqual(
            m.rank(dict(validation=scores)), m.rank(dict(validation=scores, test={}))
        )


if __name__ == "__main__":
    unittest.main()
