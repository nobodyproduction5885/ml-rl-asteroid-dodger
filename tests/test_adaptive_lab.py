"""Verify paired replay, adaptive risk limits and survival milestones."""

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
    raise unittest.SkipTest("Adaptive flights need PyTorch")

from scripts import adaptive_lab as a  # noqa: E402


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.risk = a.np.linspace(0, 1, a.memory.LANES)
        self.delta = a.np.zeros_like(self.risk)
        self.masks = [0] * 26
        self.profile = a.Profile(0.2, 0.052)

    def test_disagreement_and_blocked_exits_reduce_influence(self):
        normal = a.weight(self.profile, 39, self.masks, self.risk, self.delta)
        self.assertGreater(normal, 0)
        self.assertLess(
            a.weight(self.profile, 39, self.masks, self.risk, self.delta + 0.5), normal
        )
        self.masks[5] = a.deep.ALL ^ (1 << 39)
        self.assertAlmostEqual(
            a.weight(self.profile, 39, self.masks, self.risk, self.delta), normal / 13
        )
        self.masks[5] = a.deep.ALL
        self.assertEqual(
            a.weight(self.profile, 39, self.masks, self.risk, self.delta), 0
        )

    def test_no_signal_matches_safe_routes(self):
        observation = (self.masks, self.delta + 0.4, self.delta)
        for lane in (0, 14, 39, 78):
            self.assertEqual(
                a.action(self.profile, lane, observation),
                a.action("safe", lane, observation),
            )

    def test_weighted_cost_is_bounded_even_at_walls(self):
        for profile in a.PROFILES:
            for lane in range(a.memory.LANES):
                w = a.weight(profile, lane, self.masks, self.risk, self.delta)
                lo = max(0, lane - 12)
                hi = min(79, lane + 13)
                self.assertLessEqual(w * a.np.ptp(self.risk[lo:hi]), profile.cap + 1e-9)

    def test_learned_risk_cannot_override_only_surviving_move(self):
        self.masks[0] = a.deep.ALL ^ (1 << 40)
        for p in a.PROFILES:
            move, _ = a.action(p, 39, (self.masks, self.risk, self.delta))
            self.assertEqual(move, 2)

    def test_exact_milestone_impact_is_a_loss(self):
        self.assertFalse(a.cleared(dict(ticks=960, collision=True), 960))
        self.assertTrue(a.cleared(dict(ticks=961, collision=True), 960))
        self.assertTrue(a.cleared(dict(ticks=960, collision=False), 960))
        self.assertFalse(a.cleared(dict(ticks=959, collision=True), 960))

    def test_paired_wins_and_losses_do_not_cancel_in_report(self):
        def row(before, after):
            return dict(
                results=dict(
                    baseline=dict(ticks=before, collision=True),
                    selected=dict(ticks=after, collision=True),
                )
            )

        stats = a.compare([row(901, 962), row(964, 960)], "selected", 960)
        self.assertEqual((stats["saved"], stats["lost"], stats["clears"]), (1, 1, 1))
        self.assertEqual(stats["ticks"], 960)

    def test_replay_rebuilds_prefix_and_rejects_altered_history(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            models = [a.memory.Memory().eval() for _ in range(2)]
        with patch.object(
            a.motion.MotionArena, "_collides_with_player", return_value=False
        ):
            policies = {"baseline": "safe", "selected": self.profile}
            case = a.fly(81, models, policies, 72, record=True)
            original = case["results"]["baseline"]
            self.assertEqual(len(original["positions"]), 73)
            retry = a.fly(81, models, policies, 72, original=original)
            self.assertEqual(retry["start"], 24)
            original["positions"][12] += 5
            with self.assertRaisesRegex(ValueError, "prefix mismatch"):
                a.fly(81, models, policies, 72, original=original)

    def test_recorded_spawns_reconstruct_actual_scene(self):
        with torch.random.fork_rng(devices=[]):
            models = [a.memory.Memory().eval() for _ in range(2)]
        with patch.object(
            a.motion.MotionArena, "_collides_with_player", return_value=False
        ):
            case = a.fly(25, models, {"baseline": "safe"}, 125, record=True)
            env = a.motion.MotionArena("Endurance", 25)
            self.assertGreater(len(case["events"]), 12)
            latest = {}
            for tick in range(126):
                for event in case["events"]:
                    if event[0] == tick:
                        latest[event[1]] = event
                for i, r in enumerate(env.asteroids):
                    start, _, x, y, vx, vy = latest[i]
                    self.assertEqual(
                        (
                            a.motion.reflected(x + (tick - start) * vx),
                            y + (tick - start) * vy,
                        ),
                        (r.x, r.y),
                    )
                env.step(0)


if __name__ == "__main__":
    unittest.main()
