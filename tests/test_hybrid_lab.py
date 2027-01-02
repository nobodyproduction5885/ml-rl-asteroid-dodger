"""Protect the late-warning labels, hybrid handoffs and independent decision."""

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
    raise unittest.SkipTest("Hybrid training requires PyTorch")

from scripts import hybrid_lab as lab

m, q, e = lab.emergence, lab.q, lab.e


def flight(ticks, warning, steps=None):
    row = {"ticks": ticks, "warning": warning, "collision": bool(warning)}
    if steps is not None:
        row["incumbent_steps"] = steps
    return row


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(852)
        self.params = [0.7, 0.2, 0.6, 0.4, 0.8]

    def test_warning_eight_only_before_the_first_sighting(self):
        labels = [0] * 40
        with patch.object(
            m.motion, "forecast", return_value=[0] * 7 + [1, 2] + [0] * 17
        ):
            m.label(labels, 22, [(100, 170, 3, 11)])
        # First seen on 22, crosses on 30. Earliest eligible decision is 10.
        self.assertEqual(labels, [0] * 10 + [1] * 12 + [0] * 18)
        m.label(labels, 39, [])
        self.assertFalse(any(v & 2 for v in labels))

    def test_followup_frames_do_not_change_prior_inputs_or_labels(self):
        for attack in (None, self.params):
            short = m.sequence(29, attack, 64)
            long = m.sequence(29, attack, 128)
            for a, b in zip(short, long):
                q.np.testing.assert_array_equal(a, b[:64])
            self.assertEqual(short[1].shape, (64, 79))
            self.assertTrue(((short[1] == 0) | (short[1] == 1)).all())

    def test_veil_uses_same_draws_for_every_respawn(self):
        stream = m.Attack(972, "veil", self.params)
        env = m.VeilArena(972, self.params)
        expected = []
        for _ in range(12):
            expected.append(q.DRAW.unpack_from(stream.supply()))
            stream.consume(1)
        for _ in range(1200):
            self.assertEqual(expected, [(r.x, r.y, r.vx, r.vy) for r in env.asteroids])
            for i, (x, y, vx, vy) in enumerate(expected):
                if y + vy > 332:
                    expected[i] = q.DRAW.unpack_from(stream.supply())
                    stream.consume(1)
                else:
                    expected[i] = m.memory.project((x, y, vx, vy))
            env.step(0)

    def test_transfer_preserves_source_and_repeats(self):
        source = m.blackout.Forecast().eval()
        before = q.flat(source)

        def fit():
            return m.fit(
                source, 791, self.params, torch.device("cpu"), count=3, epochs=2
            )

        one, record = fit()
        self.assertEqual(record["veil"], 1)
        self.assertEqual(record["ordinary"], 2)
        self.assertEqual(record["frames"], 1536)
        self.assertEqual(before, q.flat(source))
        self.assertNotEqual(before, q.flat(one))
        self.assertEqual(q.flat(one), q.flat(fit()[0]))

    def test_handoff_only_uses_local_risk_spread(self):
        risk = q.np.zeros(79, dtype="float32")
        risk[0] = 0.5
        self.assertTrue(m.use_incumbent(39, risk, 15, 1250))
        self.assertFalse(m.use_incumbent(15, risk, 15, 1250))
        risk[54] = 0.125
        self.assertFalse(m.use_incumbent(39, risk, 15, 1250))
        self.assertTrue(m.use_incumbent(39, risk, 15, 1251))
        self.assertTrue(m.use_incumbent(78, risk, 15, 1250))

    def test_invalid_threshold_and_ambiguous_incumbent(self):
        base = lab.PROFILES[0].split("@")[0]
        for tag in ["", "@0", "@-1", "@10001", "@inf", "@1@2"]:
            with self.assertRaises(ValueError):
                m.policy_parts(base + tag)
        with self.assertRaisesRegex(ValueError, "one incumbent"):
            q.batch(
                None,
                [1],
                [],
                None,
                [1, 2],
                512,
                forecasts=True,
                strategies=lab.PROFILES,
            )

    def test_selection_balances_veil_and_ordinary_before_scoring(self):
        a, b, c = lab.PROFILES[:3]

        def score(t, n):
            return {"mean": t, "late": n}

        clean = {
            "incumbent": score(100, 12),
            a: score(200, 13),
            b: score(125, 10),
            c: score(130, 10),
        }
        veil = {
            "incumbent": score(60, 20),
            a: score(200, 5),
            b: score(70, 19),
            c: score(66, 19),
        }
        with patch.object(lab, "PROFILES", (a, b, c)):
            self.assertEqual(lab.select(clean, veil), b)
            veil[b]["late"] = 21
            self.assertEqual(lab.select(clean, veil), c)
            veil[c]["late"] = 22
            self.assertEqual(lab.select(clean, veil), b)

    def test_reject_truncated_or_inconsistent_results(self):
        results = [flight(123, 7), flight(124, 8), flight(140, 9, 45)]
        rows = [{"seed": 25, "paths": ["a", "b", "c"], "results": results}]
        lab.validate_outcomes(rows, [25], 3, 512)
        for bad in [
            flight(50, 0, 23),
            flight(513, 5, 30),
            flight(92, 93, 40),
            flight(99, 8, 100),
        ]:
            results[2] = bad
            with self.assertRaises(ValueError):
                lab.validate_outcomes(rows, [25], 3, 512)
        with self.assertRaises(ValueError):
            lab.assess(rows, 25)

    def test_old_horizon_can_be_cleared_without_surviving_the_new_one(self):
        rows = [[flight(15000, 7), flight(15360, 8), flight(30720, 9, 47)]]
        self.assertEqual(lab.summary(rows, 1)["clears"][-2:], [0, 0])
        self.assertEqual(lab.summary(rows, 2)["clears"][-2:], [1, 0])
        rows[0][2] = flight(30720, 0, 47)
        self.assertEqual(lab.summary(rows, 2)["clears"][-2:], [1, 1])

    def test_gate_rejects_extra_short_warning_even_after_a_large_gain(self):
        rows = [
            {"seed": s, "results": [flight(90, 8), flight(100, 10), flight(200, 9, 50)]}
            for s in range(8)
        ]
        with patch.object(lab, "SIZE", 8):
            self.assertTrue(lab.assess(rows, 0)["promoted"])
            rows[0]["results"][2] = flight(200, 8, 50)
            result = lab.assess(rows, 0)
            self.assertFalse(result["promoted"])
            self.assertEqual(result["late_only_hybrid"], 1)
            self.assertEqual(result["late_only_incumbent"], 0)
            self.assertEqual(result["hybrid"]["incumbent_steps"], 400)

    def test_registration_rejects_an_unqualified_candidate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qualification.json").write_text(
                json.dumps({"comparison": {"promoted": False}})
            )
            with self.assertRaisesRegex(ValueError, "Unqualified"):
                lab.register(root, root, {}, lab.PROFILES[0])
            self.assertFalse((root / "endurance-champion").exists())

    def test_bundle_verifies_both_pilots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            risk = []
            for i in [1, 2]:
                r = root / f"risk-{i}.pth"
                torch.save(e.memory.Memory().state_dict(), r)
                risk.append(e.deep.replay.snapshot(r))
            paths = [root / "selector.pth", root / "emergence.pth"]
            torch.save(e.network().state_dict(), paths[0])
            torch.save(m.blackout.Forecast().state_dict(), paths[1])
            data = {
                "schema": 3,
                "risk": risk,
                "reference": "safe",
                "profile": {"gain": 0.5, "cap": 0.052},
                "strategy": lab.PROFILES[0],
                "selector": e.deep.replay.snapshot(paths[0]),
                "forecast": e.deep.replay.snapshot(paths[1]),
            }
            (root / "champion.json").write_text(json.dumps(data))
            _, pilot = lab.previous.registry.load(root)
            self.assertIsInstance(pilot, m.Hybrid)
            for path in paths:
                saved = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "digest"):
                    lab.previous.registry.load(root)
                path.write_bytes(saved)

    @unittest.skipUnless(shutil.which("rustc"), "Rust is needed for simulator parity")
    def test_hybrid_native_paths_and_handoff_counts(self):
        models = [e.memory.Memory().eval() for _ in range(2)]
        profile = e.a.Profile(0.5, 0.052)
        player = e.network().eval()
        forecast = m.blackout.Forecast().eval()
        seeds = [19, 53, 118, 209]
        with TemporaryDirectory() as temp:
            engine = q.compile_engine(Path(temp))
            args = (engine, seeds, models, profile, [player], 1024)
            _, baseline = q.batch(*args)
            plans = [
                lab.PROFILES[0].split("@")[0] + "@10000",
                lab.PROFILES[0].split("@")[0] + "@1",
                lab.PROFILES[0],
            ]
            # Choose a threshold that produces both handoff directions for
            # this fixed, untrained fixture.
            plans[2] = plans[2].split("@")[0] + "@700"
            result, paths = q.batch(*args, forecasts=forecast, strategies=plans)
            for seed in seeds:
                self.assertEqual(paths[seed][:2], baseline[seed])
                self.assertEqual(paths[seed][1], paths[seed][2])
                self.assertEqual(
                    result[seed][2]["incumbent_steps"], len(paths[seed][2])
                )
                self.assertEqual(result[seed][3]["incumbent_steps"], 0)
                pilot = m.Hybrid(
                    models, e.selector(player, profile), forecast, plans[2]
                )
                env = m.motion.MotionArena("Endurance", seed)
                env.max_timesteps = 1024
                action = pilot.begin_flight()
                observed = bytearray()
                with patch.object(
                    m, "use_incumbent", wraps=m.use_incumbent
                ) as instrument:
                    while True:
                        _, _, done, _ = env.step(
                            action(env.player_x // 5, env.contacts, env.fog_left())
                        )
                        observed.append(env.player_x // 5)
                        if done:
                            break
                    total = sum(
                        bool(m.use_incumbent(*call.args))
                        for call in list(instrument.call_args_list)
                    )
                self.assertEqual(observed, paths[seed][4])
                self.assertEqual(total, result[seed][4]["incumbent_steps"])
