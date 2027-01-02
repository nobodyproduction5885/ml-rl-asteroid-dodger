"""Independent check of incumbent control, relay decisions and local export."""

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
    raise unittest.SkipTest("Relay experiments need PyTorch")

from scripts import relay_lab as relay

h, e, q = relay.h, relay.e, relay.q
em = h.emergence


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(723)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = [e.memory.Memory().eval() for _ in range(2)]
        self.player = e.network().eval()
        self.profile = e.a.Profile(0.5, 0.052)
        self.old = em.blackout.Forecast().eval()
        self.new = em.blackout.Forecast().eval()
        self.prior = "16,20,10,10,45,2000@700"

    def test_search_targets_the_incumbent_hybrid(self):
        def train(family, first, simulate):
            self.assertEqual(family, "veil")
            return simulate([first], q.Stream)

        inputs = self.models, self.player, self.profile, self.old, self.prior, []
        with (
            patch.object(relay.attacks, "train", side_effect=train),
            patch.object(
                q, "batch", return_value=({93: ["safe", "selector", "hybrid"]}, {})
            ) as batch,
        ):
            self.assertEqual(
                relay.fit_attack(None, inputs, "veil", 93), [["safe", "hybrid"]]
            )
        self.assertIs(batch.call_args.kwargs["forecasts"], self.old)
        self.assertEqual(batch.call_args.kwargs["strategies"], [self.prior])

    def test_require_gated_pilots_and_valid_prior(self):
        args = (None, [19], [], self.profile, [self.player], 512)
        for pilots, prior in [
            ([], self.prior),
            (["16,20,10,10,45,2000"], self.prior),
            ([self.prior], "16,20,10,10,45,2000@0"),
        ]:
            with self.assertRaises(ValueError):
                q.batch(
                    *args,
                    forecasts=self.new,
                    strategies=pilots,
                    incumbent=(self.old, prior),
                )

    def test_inactive_forecasts_update_and_reset(self):
        policy = em.Relay(
            self.models,
            e.selector(self.player, self.profile),
            self.old,
            self.prior,
            self.new,
            relay.PROFILES[0],
        )
        states = [[], []]

        def capture(i):
            return lambda module, args, out: states[i].append(args[1] is None)

        for i, net in enumerate(policy.nets):
            self.addCleanup(net.register_forward_hook(capture(i)).remove)
        # Force alternate hands, including selector fallback on the second tick.
        with patch.object(
            em, "use_incumbent", side_effect=[False, True, True, False] * 2
        ):
            for _ in range(2):
                move = policy.begin_flight()
                for left in (0, 3, 6):
                    self.assertIn(move(39, (), left), (0, 1, 2))
        self.assertEqual(states, [[True, False, False] * 2] * 2)

    @unittest.skipUnless(shutil.which("rustc"), "Rust needed for native parity")
    def test_batched_handoffs_match_python_and_isolated_champion(self):
        seeds = [19, 53, 118, 209, 385, 741]
        engine = q.compile_engine(self.root)
        args = engine, seeds, self.models, self.profile, [self.player], 1536
        isolated, original_paths = q.batch(
            *args, forecasts=self.old, strategies=[self.prior]
        )
        base = relay.PROFILES[0].split("@")[0]
        plans = [base + "@10000", base + "@650", base + "@1"]
        results, paths = q.batch(
            *args,
            forecasts=self.new,
            strategies=plans,
            incumbent=(self.old, self.prior),
        )
        policy = em.Relay(
            self.models,
            e.selector(self.player, self.profile),
            self.old,
            self.prior,
            self.new,
            plans[1],
        )
        for seed in seeds:
            self.assertEqual(paths[seed][0], original_paths[seed][0])
            self.assertEqual(paths[seed][1], original_paths[seed][2])
            self.assertEqual(paths[seed][2], paths[seed][1])
            self.assertEqual(results[seed][1]["warning"], isolated[seed][2]["warning"])
            self.assertEqual(results[seed][2]["incumbent_steps"], len(paths[seed][1]))
            self.assertEqual(results[seed][4]["incumbent_steps"], 0)
            env = em.motion.MotionArena("Endurance", seed)
            env.max_timesteps = 1536
            choose = policy.begin_flight()
            route = bytearray()
            while True:
                move = choose(env.player_x // 5, env.contacts, env.fog_left())
                done = env.step(move)[2]
                route.append(env.player_x // 5)
                if done:
                    break
            self.assertEqual(route, paths[seed][3])
        self.assertTrue(
            any(0 < results[s][3]["incumbent_steps"] < len(paths[s][3]) for s in seeds)
        )

    def setup_bundle(self):
        def save(model, file):
            torch.save(model.state_dict(), file)
            return e.deep.replay.snapshot(file)

        folder = self.root / "endurance-champion"
        folder.mkdir()
        old = {"mean": 100, "late": 2, "clears": [2] * 6}
        challenger = {"mean": 110, "late": 1, "clears": [2] * 6}
        gates = q.promotion_gates(old, challenger, [1, 20])
        forecast = save(self.old, folder / "emergence.pth")
        previous = {
            "comparison": {
                "incumbent": old,
                "hybrid": challenger,
                "gates": gates,
                "promoted": True,
                "first": 1300001,
                "n": 25000,
                "interval": [1, 20],
            },
            "validation": {"strategy": self.prior},
            "training": {"checkpoint": forecast},
            "reproduced": {"qualification": 25000, "validation": 1536},
            "history": {"821010": []},
        }
        report = self.root / "qualification.json"
        report.write_text(json.dumps(previous))
        manifest = {
            "schema": 3,
            "reference": "safe",
            "profile": vars(self.profile),
            "strategy": self.prior,
            "risk": [
                save(m, folder / f"risk-{i+1}.pth") for i, m in enumerate(self.models)
            ],
            "selector": save(self.player, folder / "selector.pth"),
            "forecast": forecast,
            "qualification_sha256": q.digest(report),
            "decision": {"champion": "hybrid", "gates": gates},
        }
        (folder / "champion.json").write_text(json.dumps(manifest))
        return folder, previous

    def test_seed_overlap_and_changed_history_rejected(self):
        folder, _ = self.setup_bundle()
        for seed in [1200001, relay.START - 1, 2**31]:
            with self.assertRaisesRegex(ValueError, "seed"):
                relay.load_incumbent(folder, seed, "cpu")
        inputs = relay.load_incumbent(folder, relay.START, "cpu")
        self.assertEqual(inputs[-1], [821010])
        original = self.root / "qualification.json"
        original.write_bytes(original.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "champion"):
            relay.load_incumbent(folder, relay.START, "cpu")

    def test_horizon_export_requires_the_larger_panel(self):
        old, report = self.setup_bundle()
        run = self.root / "horizon"
        run.mkdir()
        plan = relay.HORIZON_PROFILES[0]
        report["settings"] = {
            "campaign": "horizon",
            "champion": q.digest(old / "champion.json"),
        }
        report["validation"]["strategy"] = plan
        torch.save(self.new.state_dict(), run / "emergence.pth")
        report["training"]["checkpoint"] = e.deep.replay.snapshot(run / "emergence.pth")

        def register():
            (run / "qualification.json").write_text(json.dumps(report))
            h.register(run, old, report["training"], plan)

        with self.assertRaisesRegex(ValueError, "Unqualified"):
            register()
        report["comparison"]["n"] = report["reproduced"]["qualification"] = 50000
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            register()
        report["reproduced"]["validation"] = 4096
        register()
        bundle = run / "endurance-champion"
        _, pilot = relay.registry.load(bundle)
        self.assertIsInstance(pilot, em.Horizon)
        self.assertEqual(q.flat(pilot.nets[0]), q.flat(self.old))
        self.assertEqual(q.flat(pilot.nets[1]), q.flat(self.new))
        (bundle / "incumbent.pth").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            relay.registry.load(bundle)

    def test_export_keeps_the_incumbent_forecast_and_rejects_changes(self):
        old, report = self.setup_bundle()
        before = q.digest(old / "champion.json")
        run = self.root / "fresh"
        run.mkdir()
        plan = relay.PROFILES[0]
        report["settings"] = {"campaign": "relay", "champion": before}
        report["validation"]["strategy"] = plan
        torch.save(self.new.state_dict(), run / "emergence.pth")
        report["training"]["checkpoint"] = e.deep.replay.snapshot(run / "emergence.pth")
        (run / "qualification.json").write_text(json.dumps(report))
        h.register(run, old, report["training"], plan)
        bundle = run / "endurance-champion"
        _, player = relay.registry.load(bundle)
        self.assertIsInstance(player, em.Relay)
        self.assertEqual(q.flat(player.nets[0]), q.flat(self.new))
        self.assertEqual(q.flat(player.nets[1]), q.flat(self.old))
        self.assertEqual(q.digest(old / "champion.json"), before)
        for name in ("incumbent", "emergence", "selector", "risk-1", "risk-2"):
            f = bundle / (name + ".pth")
            data = f.read_bytes()
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                relay.registry.load(bundle)
            f.write_bytes(data)
