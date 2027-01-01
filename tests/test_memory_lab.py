"""Check tracking, causal labels, neural state isolation and safe routing."""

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
    raise unittest.SkipTest("Memory flights require PyTorch")

from scripts import memory_lab as m  # noqa: E402


class TrackingTests(unittest.TestCase):
    def test_route_leaves_room_for_a_late_contact(self):
        masks = [0] * 26
        masks[15] = 1 << 40
        self.assertEqual(m.route(39, masks), 1)
        masks[15] = 1 << 38
        self.assertEqual(m.route(39, masks), 2)
        # Forecast beyond the clearance window still constrains feasibility.
        masks[15] = 0
        masks[24] = 1 << 40
        self.assertEqual(m.route(39, masks), 0)

    def test_first_move_admits_full_path_by_independent_forward_search(self):
        rng = Random(42)
        for start in (0, 39, 78):
            for _ in range(24):
                # Carve a guaranteed path including a possible shift on
                # tick 13. Enumerate legal paths separately by first move.
                x = start
                masks = []
                for _ in range(26):
                    x = rng.choice(m.deep.targets(x))
                    masks.append(rng.getrandbits(79) & ~(1 << x))
                possible = {start}
                action = m.route(start, masks, [rng.random() for _ in range(79)])
                for step, mask in enumerate(masks):
                    actions = [action] if step == 0 else [0, 1, 2]
                    possible = {
                        max(0, min(78, lane + (0, -1, 1)[a]))
                        for a in actions
                        for lane in possible
                    }
                    possible = {lane for lane in possible if not mask & (1 << lane)}
                    self.assertTrue(possible)

    def test_reappearance_after_rebound_is_not_a_new_contact(self):
        tracker = m.Tracker()
        contact = (426, 147, 4, 11)
        self.assertEqual(tracker.update([contact], 0), ({contact}, set()))
        self.assertEqual(tracker.update([], 240), (set(), {(426, 158, -4, 11)}))
        self.assertEqual(tracker.update([], 240), (set(), {(422, 169, -4, 11)}))
        self.assertEqual(tracker.update([(418, 180, -4, 11)], 240), (set(), set()))
        self.assertEqual(tracker.tracks, {(418, 180, -4, 11)})

    def test_unseen_rocks_cannot_create_tracks(self):
        tracker = m.Tracker()
        for _ in range(20):
            self.assertEqual(tracker.update([], 100), (set(), set()))
        contact = (160, 181, 2, 10)
        self.assertEqual(tracker.update([contact], 100), ({contact}, set()))
        tracker.update([], 100)
        self.assertFalse(tracker.tracks)

    def test_against_visible_sensor_stream(self):
        env = m.motion.MotionArena("Fog", 65)
        tracker = m.Tracker()
        count = 0
        for _ in range(120):
            _, hidden = tracker.update(env.contacts, env.fog_left())
            truth = {(r.x, r.y, r.vx, r.vy) for r in env.asteroids}
            self.assertTrue(hidden <= truth)
            self.assertFalse(hidden.intersection(env.contacts))
            count += len(hidden)
            env.step(0)
        self.assertGreater(count, 0)

    def test_labels_only_precede_first_sighting_and_censor_tail(self):
        log = [([0.0] * 14, set()) for _ in range(60)]
        # At t=20 a previously unknown rock becomes visible. Its first
        # collision is at t=28, so only t=12..19 can anticipate it.
        log[20][1].add((220, 180, 0, 10))
        x, y = m.sequence(log)
        self.assertEqual(len(x), 60 - m.LAST)
        self.assertFalse(y[:12].any())
        self.assertTrue(y[12:20, 39].all())
        self.assertFalse(y[20:].any())
        self.assertFalse(x.any())

    def test_anticipated_risk_only_guides_feasible_routes(self):
        masks = [0] * 26
        risk = [1.0] * m.LANES
        risk[51] = 0
        self.assertEqual(m.route(39, masks), 0)
        self.assertEqual(m.route(39, masks, risk), 2)
        masks[0] = m.deep.ALL ^ (1 << 38)
        self.assertEqual(m.route(39, masks, risk), 1)
        masks[0] = m.deep.ALL
        self.assertEqual(m.route(39, masks, risk), m.motion.straight(39, masks))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(991)
            self.model = m.Memory().eval()

    def test_streaming_reproduces_causal_batch_predictions(self):
        x = torch.tensor([m.inputs(i * 3, [], [], []) for i in range(30)]).unsqueeze(0)
        full, _ = self.model(x)
        a, state = self.model(x[:, :12])
        b, _ = self.model(x[:, 12:], state)
        torch.testing.assert_close(full, torch.cat([a, b], dim=1))
        reset, _ = self.model(x[:, 12:])
        self.assertFalse(torch.allclose(reset, b))

    def test_neural_state_does_not_cross_flights(self):
        for reset in (False, True):
            controller = m.Controller(self.model, reset=reset)
            with patch.object(self.model, "forward", wraps=self.model.forward) as run:
                for _ in range(2):
                    choose = controller.begin_flight()
                    choose(39, (), 0)
                    choose(39, (), 3)
                self.assertEqual(
                    [c.args[1] is None for c in run.call_args_list],
                    [True, reset, True, reset],
                )

    def test_training_changes_weights_and_verifies_checkpoint(self):
        before = self.model.gru.weight_hh_l0.detach().clone()
        rows = [(torch.ones(n, 14), torch.zeros(n, m.LANES)) for n in (12, 59)]
        m.train(self.model, rows, torch.optim.Adam(self.model.parameters()))
        self.assertFalse(torch.equal(before, self.model.gru.weight_hh_l0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.pth"
            torch.save(self.model.state_dict(), path)
            cp = m.deep.replay.snapshot(path)
            model = m.restore(path, cp)
            self.assertFalse(model.training)
            scores = m.calibration(model, rows)
            self.assertEqual(scores["lane_ticks"], 71 * m.LANES)
            self.assertTrue(0 < scores["brier"] < 1)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                m.restore(path, cp)

    def test_known_motion_without_fog_is_independent_of_neural_weights(self):
        with patch.object(self.model, "forward", side_effect=AssertionError):
            actual = m.motion.flight("Crosswind", 80, m.Controller(self.model))
        control = m.motion.flight("Crosswind", 80, m.Controller())
        self.assertEqual(actual, control)


if __name__ == "__main__":
    unittest.main()
