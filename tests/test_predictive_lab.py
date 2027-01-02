"""Regression checks for predictive escape, attacks and paired qualification."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Predictive escape needs PyTorch")

from scripts import predictive_lab as lab

q, e, b = lab.q, lab.e, lab.blackout
attacks = lab.attacks


class PredictiveTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(72)

    def test_sustained_mask_needs_continuous_history(self):
        x = torch.zeros((2, 66, 14))
        x[1, 32, 0] = 1
        mask = b.sustained(x)
        self.assertFalse(mask[:, :31].any())
        self.assertTrue(mask[0, 31:, 0].all())
        self.assertFalse(mask[1, 32:64, 0].any())
        self.assertTrue(mask[1, 64, 0])
        self.assertFalse(mask[:, :, 35].any())  # center at the open right boundary

    def test_mirror_and_causal_recurrent_state(self):
        x = torch.rand(3, 48, 14)
        torch.testing.assert_close(b.mirror(b.mirror(x)), x)
        net = b.Forecast().eval()
        whole, _ = net(x)
        early, state = net(x[:, :21])
        later, _ = net(x[[0, 2], 21:], state[:, [0, 2]].contiguous())
        torch.testing.assert_close(whole[:, :21], early)
        torch.testing.assert_close(whole[[0, 2], 21:], later)

    def test_fixed_length_training_and_delayed_labels(self):
        x, y = b.observations(33, 64)
        self.assertEqual(x.shape, (64, 14))
        self.assertEqual(y.shape, (64, 79))
        self.assertTrue(((y == 0) | (y == 1)).all())
        net, report = b.train(50, torch.device("cpu"), count=2, epochs=2)
        self.assertTrue(report["compute"]["weights_changed"])
        self.assertFalse(net.training)

    def test_only_longest_escape_survives_high_forecast_cost(self):
        all_lanes = e.deep.ALL
        masks = [all_lanes ^ (1 << 40), all_lanes] + [0] * 24
        risk = q.np.zeros(79, dtype="float32")
        risk[40] = 1
        for strategy in lab.STRATEGIES:
            self.assertEqual(b.choose(39, masks, risk, b.parse(strategy)), 2)
        with self.assertRaises(ValueError):
            b.parse("27,0,1,1,1,1")

    def test_changing_risk_can_change_escape(self):
        x = q.np.ones(79, dtype="float32")
        x[:39] = 0
        settings = b.parse(lab.STRATEGIES[0])
        self.assertEqual(b.choose(39, [0] * 26, x, settings), 1)
        self.assertEqual(b.choose(39, [0] * 26, x[::-1], settings), 2)

    def test_generators_reproduce_and_respect_motion_limits(self):
        for name in attacks.FAMILIES:
            first = attacks.Attack(42, name, [1.0] * 5)
            second = attacks.Attack(42, name, [1.0] * 5)
            for count in [0, 75, 288]:
                for stream in (first, second):
                    stream.consume(count)
                self.assertEqual(first.supply(), second.supply())
                for x, y, vx, vy in q.DRAW.iter_unpack(first.supply()):
                    self.assertTrue(12 <= x <= 428 and -320 <= y <= -12)
                    self.assertTrue(1 <= abs(vx) <= 4 and 7 <= vy <= 15)
        with self.assertRaises(ValueError):
            attacks.Attack(42, "veil", [float("nan")] * 5)

    def test_attack_search_learns_from_incumbent_only(self):
        def train(reference_ticks, direction):
            def simulate(seeds, factory):
                rows = []
                for seed in seeds:
                    speed = factory(seed).params[2]
                    rows.append(
                        [
                            {"ticks": reference_ticks, "warning": 5, "collision": True},
                            {
                                "ticks": 500 + direction * int(300 * speed),
                                "warning": 10,
                                "collision": True,
                            },
                        ]
                    )
                return rows

            return attacks.train("pincer", 1729, simulate)

        slow = train(20, 1)
        self.assertEqual(slow, train(960, 1))
        self.assertLess(slow["params"][2], train(960, -1)["params"][2])

    def test_selection_and_missing_pairs(self):
        ranking = {
            "incumbent": {"late": 4},
            "a": {"late": 5, "mean": 120},
            "b": {"late": 3, "mean": 110},
            "c": {"late": 2, "mean": 100},
        }
        self.assertEqual(lab.select(["a", "b", "c"], ranking), "b")
        for rows in ([], [{"seed": 1}] * lab.SIZE):
            with self.assertRaises(ValueError):
                lab.score(rows, 1)

    def test_compare_to_incumbent_and_reject_collision_on_last_tick(self):
        rows = [
            {
                "seed": s,
                "results": [
                    {"ticks": 200, "warning": 8, "collision": True},
                    {"ticks": 12000, "warning": 8, "collision": True},
                    {"ticks": lab.LIMIT, "warning": 10, "collision": True},
                ],
            }
            for s in range(5)
        ]
        with patch.object(lab, "SIZE", 5):
            result = lab.score(rows, 0)
            self.assertEqual(result["mean_delta"], 3360)
            self.assertEqual(result["predictive"]["clears"][-1], 0)
            self.assertTrue(result["promoted"])
            rows[0]["results"][1].update(ticks=lab.LIMIT, collision=False, warning=0)
            self.assertFalse(lab.score(rows, 0)["promoted"])

    def test_witness_rejects_invalid_flights(self):
        for path in (b"", bytes(lab.LIMIT), bytes([39]) * lab.LIMIT):
            with self.assertRaises(ValueError):
                lab.verify_clear(8, path)

    def test_verified_export_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            base = run / "original"
            base.mkdir()
            risk = []
            for i in (1, 2):
                path = base / f"risk-{i}.pth"
                torch.save(e.memory.Memory().state_dict(), path)
                risk.append(e.deep.replay.snapshot(path))
            (base / "champion.json").write_text(json.dumps({"risk": risk}))
            path = run / "forecast.pth"
            torch.save(b.Forecast().state_dict(), path)
            frozen = {
                "training": e.deep.replay.snapshot(path),
                "strategy": lab.STRATEGIES[0],
            }
            (run / "qualification.json").write_text("{}")
            lab.export(run, base, frozen)
            dest = run / "endurance-champion"
            _, controller = lab.registry.load(dest)
            self.assertIsInstance(controller, b.Controller)
            (dest / "forecast.pth").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                lab.registry.load(dest)

    @unittest.skipUnless(shutil.which("rustc"), "Native evaluator needs Rust")
    def test_native_matches_python_across_blocks_and_preserves_controls(self):
        models = [e.memory.Memory().eval() for _ in range(2)]
        profile = e.a.Profile(0.5, 0.052)
        player = e.network().eval()
        net = b.Forecast().eval()
        seeds = [53, 62, 75, 818]
        with TemporaryDirectory() as temp:
            engine = q.compile_engine(Path(temp))
            args = engine, seeds, models, profile, [player], 1536
            _, control = q.batch(*args)
            out, paths = q.batch(*args, forecasts=net, strategies=lab.STRATEGIES[:2])
            for s in seeds:
                self.assertEqual(control[s], paths[s][:2])
                policies = {
                    str(i): b.Controller(net, p)
                    for i, p in enumerate(lab.STRATEGIES[:2])
                }
                case = e.a.fly(s, models, policies, 1536, record=True)
                diag = e.diagnose(case)
                for k, name in enumerate(policies, 2):
                    expected = case["results"][name]["positions"]
                    self.assertEqual(paths[s][k], bytes(j // 5 for j in expected[1:]))
                    self.assertEqual(
                        out[s][k]["warning"], diag.get(name, {}).get("warning", 0)
                    )
