"""Run the hybrid review checks without torch, game dependencies or weights."""

import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reviews import endurance as review


def write(root, name, obj):
    payload = json.dumps(obj)
    path = root / (name + ".json")
    path.write_text(
        json.dumps({"payload": payload, "sha256": sha256(payload.encode()).hexdigest()})
    )
    return path


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        size = patch.object(review, "SIZE", 1)
        size.start()
        self.addCleanup(size.stop)
        settings = {"batch": 64, "count": 1, "start": 9, "champion": "prior"}
        write(root, "settings", settings)
        strategy = "16,20,10,10,45,2000@1600"
        write(root, "frozen", dict(settings=settings, training={}, strategy=strategy))
        record = {"ticks": 960, "warning": 4, "collision": True}
        self.case = {
            "seed": 100009,
            "results": [record, record, dict(record, incumbent_steps=20)],
            "paths": [""] * 3,
        }
        write(root, "batch-100009", [self.case])
        path = write(root, "long-flights", [])
        score = {
            "n": 1,
            "first": 100009,
            "wins": 0,
            "losses": 0,
            "ties": 1,
            "mean_delta": 0,
            "interval": [0, 0],
            "promoted": False,
            "gates": {
                "supported": False,
                "lift": False,
                "milestones": True,
                "short_warning": True,
            },
        }
        for key in review.PILOTS:
            score[key] = {"clears": [0] * 6, "mean": 960, "late": 1, "crashes": 1}
        score["hybrid"].update(incumbent_steps=20, total_steps=960)
        attack = {"count": 1, "pilots": {p: {"mean": 960} for p in review.PILOTS}}
        self.data = {
            "settings": settings,
            "comparison": score,
            "validation": {"strategy": strategy},
            "training": {"checkpoint": {}},
            "reproduced": {"qualification": 1, "validation": 1536},
            "stages": review.STAGES,
            "stress": {"veil": attack, "pincer": attack},
            "verified_long_flights": 0,
            "long_flights_sha256": sha256(path.read_bytes()).hexdigest(),
        }
        self.save()

    def save(self):
        (self.root / "qualification.json").write_text(json.dumps(self.data))

    def test_final_tick_collision_and_idempotent_render(self):
        curves = review.load(self.root)["curves"]
        self.assertEqual(curves["hybrid"][15:17], [1, 0])
        path = review.render(self.root)
        self.assertEqual(path, review.render(self.root))
        self.assertNotIn("__CAMPAIGN__", path.read_text(encoding="utf-8"))
        path.write_text("already changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            review.render(self.root)

    def forecast_fixture(self, campaign, start):
        settings = self.data["settings"]
        settings.update(campaign=campaign, start=start)
        self.case["seed"] = self.data["comparison"]["first"] = start + 100000
        write(self.root, f"batch-{start+100000}", [self.case])
        write(self.root, "settings", settings)
        write(self.root, "training", self.data["training"])
        attacks = {"veil": {"id": 1}, "pincer": {"id": 2}}
        self.data["generators"] = attacks
        self.data["validation"].update(ordinary={}, veil={})
        write(
            self.root,
            "frozen",
            dict(
                settings=settings,
                training={},
                attacks=attacks,
                **self.data["validation"],
            ),
        )
        for name, seed in (("veil", start + 4000), ("pincer", start + 6000)):
            write(self.root, name, attacks[name])
            write(self.root, f"batch-{seed}", [dict(self.case, seed=seed)])
            self.data["stress"][name] = {
                "first": seed,
                "count": 1,
                "pilots": {
                    k: {"late": 1, "crashes": 1, "mean": 960} for k in review.PILOTS
                },
            }
        self.save()

    @patch.object(review, "STRESS_SIZE", 1)
    @patch.object(review, "HORIZON_SIZE", 1)
    def test_horizon_counts_targets_and_warnings(self):
        self.data["reproduced"]["validation"] = 4096
        self.data["comparison"].update(late_only_incumbent=0, late_only_hybrid=0)
        plan = "H16,45,12,11,90,21@2200/H16,56,12,11,90,21"
        self.data["validation"].update(
            strategy=plan, targeted={"incumbent": [13] * 5, plan: [55] * 5}
        )
        self.data["history"] = {
            str(s): [{}, {"ticks": 13}, {"ticks": 55}] for s in review.PERSISTENT
        }
        self.forecast_fixture("horizon", 1800001)
        path = review.render(self.root)
        self.assertEqual(path.name, "Horizon-Endurance.html")
        html = path.read_text(encoding="utf-8")
        self.assertIn("42 ticks ahead", html)
        self.assertIn("Five historical failures", html)
        self.assertNotIn("__HORIZON__", html)
        self.assertNotIn("local risk spread", html)
        self.data["comparison"]["late_only_incumbent"] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "warning counts"):
            review.load(self.root)
        self.data["comparison"]["late_only_incumbent"] = 0
        self.data["history"]["821010"][2]["ticks"] = 9999
        self.save()
        with self.assertRaisesRegex(ValueError, "historical"):
            review.load(self.root)

    @patch.object(review, "STRESS_SIZE", 1)
    def test_relay_review_uses_correct_baseline_and_audits_attacks(self):
        self.forecast_fixture("relay", 9)
        path = review.render(self.root)
        self.assertEqual(path.name, "Relay-Endurance.html")
        html = path.read_text(encoding="utf-8")
        self.assertIn("Hybrid retained", html)
        self.assertIn("Relay promoted", html)
        self.assertNotIn("Selector", html)
        self.data["stress"]["veil"]["pilots"]["hybrid"]["late"] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "Attack totals"):
            review.load(self.root)
        write(self.root, "pincer", {})
        with self.assertRaisesRegex(ValueError, "training or validation"):
            review.load(self.root)

    def test_warning_windows_account_for_every_tick_once(self):
        rows = [
            {
                "results": [
                    {},
                    {"ticks": 960, "warning": 8},
                    {"ticks": 961, "warning": 9},
                ]
            },
            {
                "results": [
                    {},
                    {"ticks": 30720, "warning": 0},
                    {"ticks": 30720, "warning": 1},
                ]
            },
        ]
        counts = {}
        self.assertEqual(list(review.warning_windows(rows, counts)), rows)
        self.assertEqual(counts["incumbent"][0], [1, 1920])
        self.assertEqual(counts["hybrid"][1], [0, 961])
        self.assertEqual(counts["hybrid"][-1], [1, 15360])
        for name, ticks in (("incumbent", 960), ("hybrid", 961)):
            self.assertEqual(sum(c for c, t in counts[name]), 1)
            self.assertEqual(sum(t for c, t in counts[name]), 30720 + ticks)

    def test_record_edits_and_layout_substitution_are_detected(self):
        path = self.root / "batch-100009.json"
        path.write_text(path.read_text().replace("ticks", "steps"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            review.load(self.root)
        write(self.root, "batch-100009", [{"seed": 10}])
        with self.assertRaisesRegex(ValueError, "seed"):
            review.load(self.root)

    def test_reject_changed_long_flights(self):
        write(self.root, "long-flights", [{}])
        with self.assertRaisesRegex(ValueError, "long-flight"):
            review.load(self.root)

    def test_reconstruct_physics_without_neural_weights(self):
        f = {"seed": 7, "path": [39] * 12, "ticks": 12, "collision": False}
        events = review.scene(f)
        self.assertEqual(events, review.scene(f))
        self.assertEqual(len(events), 12)
        with self.assertRaisesRegex(ValueError, "collision"):
            review.scene({**f, "collision": True})
        with self.assertRaisesRegex(ValueError, "lane"):
            review.scene({**f, "path": [0] * 12})

    def test_gates_and_milestones_are_recounted(self):
        score = self.data["comparison"]
        score["hybrid"]["clears"][0] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "totals"):
            review.load(self.root)
        score["hybrid"]["clears"][0] = 0
        score["gates"]["lift"] = True
        self.save()
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            review.load(self.root)

    def test_incomplete_replay_and_changed_delegation(self):
        self.data["reproduced"]["qualification"] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            review.load(self.root)
        self.data["reproduced"]["qualification"] = 1
        self.save()
        self.case["results"][2]["incumbent_steps"] = 99
        write(self.root, "batch-100009", [self.case])
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            review.load(self.root)

    def test_full_export_required_for_promotion(self):
        score = self.data["comparison"]
        score.update(promoted=True, wins=1, ties=0, mean_delta=100, interval=[100, 100])
        score["hybrid"].update(mean=1060, total_steps=1060, clears=[1] + [0] * 5)
        score["gates"].update(supported=True, lift=True)
        self.case["results"][2]["ticks"] = 1060
        write(self.root, "batch-100009", [self.case])
        digest = {"sha256": sha256(b"fixture").hexdigest()}
        self.data["training"]["checkpoint"] = digest
        write(
            self.root,
            "frozen",
            dict(
                settings=self.data["settings"],
                training=digest,
                **self.data["validation"],
            ),
        )
        self.save()
        with self.assertRaises(FileNotFoundError):
            review.load(self.root)
        bundle = self.root / "endurance-champion"
        bundle.mkdir()
        manifest = {
            "schema": 3,
            "previous": "prior",
            "strategy": self.data["validation"]["strategy"],
            "qualification_sha256": sha256(
                (self.root / "qualification.json").read_bytes()
            ).hexdigest(),
            "decision": {"champion": "hybrid", "gates": score["gates"]},
            "risk": [digest, digest],
            "forecast": digest,
            "selector": digest,
        }
        (bundle / "champion.json").write_text(json.dumps(manifest))
        for name in ("risk-1", "risk-2", "selector", "emergence"):
            (bundle / (name + ".pth")).write_bytes(b"fixture")
        self.assertTrue(review.load(self.root)["comparison"]["promoted"])
        (bundle / "selector.pth").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "selector"):
            review.load(self.root)
        (bundle / "selector.pth").write_bytes(b"fixture")
        self.data["settings"]["campaign"] = "relay"
        manifest.update(schema=4, incumbent=digest, incumbent_strategy="prior")
        (bundle / "champion.json").write_text(json.dumps(manifest))
        (bundle / "incumbent.pth").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "incumbent"):
            review.check_bundle(self.root, self.data, manifest["qualification_sha256"])


if __name__ == "__main__":
    unittest.main()
