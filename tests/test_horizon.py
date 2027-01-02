"""Check conditional fog steering and full-horizon reachability."""

import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Horizon experiments require PyTorch")
from scripts import relay_lab as lab

em, q, h = lab.h.emergence, lab.q, lab.h


class HorizonTests(unittest.TestCase):
    def test_alert_requires_nearby_fog_and_elevated_current_risk(self):
        prior = q.np.full(79, 0.25, dtype=q.np.float32)
        self.assertTrue(em.fog_alert(39, 0, prior, 2500))
        self.assertFalse(em.fog_alert(39, 0, prior, 2501))
        self.assertFalse(em.fog_alert(41, 0, prior, 2500))
        self.assertTrue(em.fog_alert(37, 240, prior, 2500))
        self.assertFalse(em.fog_alert(36, 240, prior, 2500))
        prior[39] = 0
        self.assertFalse(em.fog_alert(39, 0, prior, 1))

    def test_last_slow_crossing_and_reflection(self):
        rock = (20, 0, -3, 7)
        masks = em.motion.forecast([rock], horizon=42)
        self.assertEqual(em.motion.forecast([rock]), masks[:26])
        self.assertFalse(any(masks[:36]))
        self.assertTrue(masks[-1] & (1 << 21))
        self.assertEqual(em.motion.forecast([], horizon=42), [0] * 42)

    def test_horizon_profiles_require_two_forecasts_and_valid_threshold(self):
        p = lab.HORIZON_PROFILES[0]
        for bad in (
            p.split("/")[0],
            p + "/",
            p.split("@")[0] + "@0/" + p.split("/")[1],
            p[1:],
        ):
            with self.assertRaises(ValueError):
                em.horizon_parts(bad)
        with self.assertRaisesRegex(ValueError, "both forecasts"):
            q.batch(None, [1], [], None, [None], 512, forecasts=True, strategies=[p])

    def test_reject_reused_seeds_or_partial_campaign(self):
        for start in (1600001, 1799999, 2**31 - 149999):
            with self.assertRaisesRegex(ValueError, "fresh"):
                lab.run_campaign(None, None, start, horizon=True)
        with self.assertRaisesRegex(ValueError, "independent"):
            h.assess([dict(seed=i) for i in range(25000)], 0, horizon=True)

    def test_prioritize_tail_without_regressing_short_warnings(self):
        def row(mean, late=5, survivors=2):
            return dict(mean=mean, late=late, clears=[5, 4, 3, survivors, 0, 0])

        table = dict(
            incumbent=row(100), a=row(130, 6), b=row(140, 4, 1), c=row(120, 4, 3)
        )
        self.assertEqual(lab.select_horizon(table, table, ("a", "b", "c")), "c")

    @unittest.skipUnless(shutil.which("rustc"), "Requires Rust")
    def test_python_and_batched_paths_and_forecast_counts(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(15)
        with TemporaryDirectory() as temp:
            engine = q.compile_engine(Path(temp))
            models = [lab.e.memory.Memory().eval() for _ in range(2)]
            old, new = [em.blackout.Forecast().eval() for _ in range(2)]
            selector = lab.e.network().eval()
            profile = lab.e.a.Profile(0.5, 0.052)
            plan = lab.HORIZON_PROFILES[0]
            seeds = [14, 93, 518, 1027]
            args = engine, seeds, models, profile, [selector], 1024
            baseline = "16,20,10,10,45,2000@1600"
            rows, paths = q.batch(
                *args, forecasts=new, strategies=[plan], incumbent=(old, baseline)
            )
            _, original = q.batch(*args, forecasts=old, strategies=[baseline])
            pilot = em.Horizon(old, new, plan)
            for s in seeds:
                self.assertEqual(original[s][2], paths[s][1])
                env = em.motion.MotionArena("Endurance", s)
                env.max_timesteps = 1024
                choose = pilot.begin_flight()
                ordinary = 0
                route = bytearray()
                while True:
                    lane = env.player_x // 5
                    left = env.fog_left()
                    ordinary += int(not left - 30 <= lane * 5 + 25 < left + 230)
                    done = env.step(choose(lane, env.contacts, left))[2]
                    route.append(env.player_x // 5)
                    if done:
                        break
                self.assertEqual(paths[s][2], route)
                self.assertEqual(rows[s][2]["incumbent_steps"], ordinary)
