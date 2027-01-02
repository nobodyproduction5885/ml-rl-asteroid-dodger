"""Protect seeded parity, causal training, and the independent promotion gate."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Qualification needs PyTorch")

from scripts import endurance_champion as registry  # noqa: E402

q, e = registry.q, registry.e


class QualificationTests(unittest.TestCase):
    def test_draws_match_original_across_refills(self):
        rng = q.Random(19)
        stream = q.Stream(19)
        rock = e.motion.Rock(0, 0, True)
        for size in [135, 0, 204, 288]:
            buf = stream.supply()
            for i in range(size):
                rock.respawn(rng, 440, 320, 12)
                self.assertEqual(
                    q.DRAW.unpack_from(buf, i * 6), (rock.x, rock.y, rock.vx, rock.vy)
                )
            stream.consume(size)

    def test_final_cohort_only_and_every_gate(self):
        def score(size):
            return dict(
                n=size,
                planner=dict(mean=100, clears=[7, 6, 2, 1, 0], late=30),
                selector=dict(mean=110, clears=[8, 6, 4, 1, 0], late=29),
                interval=[1, 19],
            )

        scores = [score(n) for n in q.SIZES]
        with self.assertRaises(ValueError):
            q.decide(scores[:2])
        scores[0]["interval"] = [-10, 0]
        self.assertEqual(q.decide(scores)["champion"], "selector")
        for key, value in [("mean", 105), ("clears", [9, 7, 1, 1, 0]), ("late", 31)]:
            scores[-1] = score(2000)
            scores[-1]["selector"][key] = value
            self.assertEqual(q.decide(scores)["champion"], "safe")
        scores[-1] = score(2000)
        scores[-1]["interval"] = [0, 23]
        self.assertEqual(q.decide(scores)["champion"], "safe")

    def test_bootstrap_keeps_layout_pairing_and_boundary_hits(self):
        rows = [
            [
                dict(ticks=t, collision=True, warning=8),
                dict(ticks=t + 10, collision=True, warning=9),
            ]
            for t in (960, 1920, 3840)
        ]
        result = q.compare(rows, 50)
        self.assertEqual(result["interval"], [10, 10])
        self.assertEqual(result["planner"]["clears"], [2, 1, 0, 0, 0])
        self.assertEqual(result["selector"]["clears"], [3, 2, 1, 0, 0])
        self.assertEqual(result["planner"]["late"], 3)
        self.assertEqual(result["selector"]["late"], 0)

    def test_independent_batched_initializations(self):
        rows = q.np.random.default_rng(4).normal(size=(48, 26)).astype("float32")
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        pilots, metrics = q.fit(rows, 132, torch.device("cpu"))
        self.assertEqual(len({q.flat(m) for m in pilots}), 5)
        self.assertTrue(all(x["weights_changed"] for x in metrics))
        for i, m in enumerate(pilots):
            original, _ = e.train(
                [(x[:24].tolist(), x[24:].tolist()) for x in rows],
                132 + i,
                torch.device("cpu"),
            )
            for a, b in zip(original.parameters(), m.parameters()):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

    def test_registry_verifies_all_weights_and_supports_retention(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            record = dict(
                schema=1,
                reference="safe",
                risk=[],
                selector=None,
                profile=dict(gain=0.5, cap=0.052),
            )
            for i in (1, 2):
                path = run / f"risk-{i}.pth"
                torch.save(e.memory.Memory().state_dict(), path)
                record["risk"].append(e.deep.replay.snapshot(path))
            manifest = run / "champion.json"
            manifest.write_text(json.dumps(record))
            models, policy = registry.load(run)
            self.assertEqual(policy, "safe")
            self.assertEqual(len(models), 2)
            path = run / "selector.pth"
            torch.save(e.network().state_dict(), path)
            record["selector"] = e.deep.replay.snapshot(path)
            manifest.write_text(json.dumps(record))
            self.assertTrue(callable(registry.load(run)[1]))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                registry.load(run)
            (run / "risk-1.pth").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                registry.load(run)

    @unittest.skipUnless(shutil.which("rustc"), "Native qualifier needs Rust")
    def test_native_block_paths_and_warnings_match_python(self):
        torch.manual_seed(77)
        models = [e.memory.Memory().eval() for _ in range(2)]
        profile = e.a.Profile(0.5, 0.052)
        player = e.network().eval()
        pilots = dict(baseline="safe", selector=e.selector(player, profile))
        seeds = [710101, 710102, 710103, 710104, 710105, 710106]
        with TemporaryDirectory() as tmp:
            engine = q.compile_engine(Path(tmp))
            out, paths = q.batch(engine, seeds, models, profile, [player], 1536)
            crashes = 0
            for seed in seeds:
                case = e.a.fly(seed, models, pilots, 1536, record=True)
                diag = e.diagnose(case)
                for i, key in enumerate(pilots):
                    positions = case["results"][key]["positions"]
                    self.assertEqual(
                        paths[seed][i], bytes(x // 5 for x in positions[1:])
                    )
                    self.assertEqual(
                        out[seed][i]["warning"], diag.get(key, {}).get("warning", 0)
                    )
                    crashes += int(out[seed][i]["collision"])
            self.assertGreater(crashes, 0)
            sample, _ = q.batch(engine, seeds, models, profile, [], 1024)
            self.assertTrue(any(len(rows) for _, rows in sample.values()))
            for w, rows in sample.values():
                self.assertEqual(rows.shape[1], 26)
                self.assertTrue((abs(rows[:, 24:]) <= 1).all())


if __name__ == "__main__":
    unittest.main()
