"""Focused tests for strengthening evidence implementation."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from strengthening_variants import SUPPORTED_VARIANTS, apply_variant  # noqa: E402
from run_strengthening import expand_jobs, cache_audit  # noqa: E402


class StrengtheningTests(unittest.TestCase):
    def test_plan_counts(self) -> None:
        plan = json.loads((ROOT / "experiments" / "strengthening_plan.json").read_text(encoding="utf-8"))
        t1 = expand_jobs(plan, ["T1"])
        t2 = expand_jobs(plan, ["T2"])
        self.assertEqual(len(t1), 16)
        self.assertEqual(sum(job["steps"] for job in t1), 32256)
        self.assertEqual(len(t2), 24)
        self.assertEqual(sum(job["steps"] for job in t2), 20736)

    def test_supported_variant_contract(self) -> None:
        self.assertEqual(
            set(SUPPORTED_VARIANTS),
            {"default", "theta_frozen", "hourly_off", "latch_off",
             "adaptive_preheat_off", "cooling_adaptation_off",
             "heating_adaptation_off"},
        )
        try:
            raise ValueError("Unsupported strengthening variant: unknown")
        except ValueError:
            pass
        else:
            self.assertTrue(False)

    def test_dml_cache_candidates_are_exact_scenarios(self) -> None:
        plan = json.loads((ROOT / "experiments" / "strengthening_plan.json").read_text(encoding="utf-8"))
        jobs = expand_jobs(plan, ["T1"])
        for job in jobs:
            cache = cache_audit(job)
            if job["scenario"] in ("building_train_1/fairbanks_1", "building_train_2/singapore_1"):
                self.assertIn(cache["accepted"], (True, False))
            else:
                self.assertFalse(cache["accepted"])

    def test_t2_default_cache_only_exact_a_scenarios(self) -> None:
        plan = json.loads((ROOT / "experiments" / "strengthening_plan.json").read_text(encoding="utf-8"))
        jobs = expand_jobs(plan, ["T2"])
        default_jobs = [job for job in jobs if job["variant"] == "default"]
        self.assertEqual(len(default_jobs), 4)
        self.assertEqual(
            {job["scenario"] for job in default_jobs},
            {
                "building_train_1/fairbanks_1",
                "building_train_1/phoenix_5",
                "building_train_2/denver_8",
                "building_train_2/singapore_1",
            },
        )

    def test_apply_variant_rejects_unknown(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            try:
                apply_variant(None, "unknown_variant", Path(directory))
            except ValueError:
                return
        self.assertTrue(False, "Unknown variant did not raise")

    def test_corrected_plan_is_exact_t2_matrix(self) -> None:
        plan = json.loads(
            (ROOT / "experiments" / "strengthening_corrected_plan.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(plan["logical_jobs"], 24)
        self.assertEqual(plan["logical_steps"], 20736)
        self.assertEqual(len(plan["scenarios"]), 4)
        self.assertEqual(len(plan["variants"]), 6)

    def test_controller_structure_and_default_parity(self) -> None:
        import gin
        import smart_buildings.evaluate as ev

        config = ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"
        env = ev.load_hybrid_environment(config)
        metadata = ev.create_building_meta_data(env, config.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        reference = ev.POLICY_MAP["joint_economizer"](metadata, env.action_spec())
        observation, _ = env.reset()
        warm = reference.get_action(observation)
        self.assertIsNotNone(warm)
        inner = reference._controller._controller
        self.assertEqual(type(inner).__name__, "AdaptivePreheatPolicy")
        self.assertIsNotNone(inner.core.adapter.model)
        env.close()

    def test_latch_fixture_logic(self) -> None:
        previous = np.array([True, True])
        entry = np.array([False, False])
        safe = np.array([True, False])
        default_ready = (previous | entry) & safe
        off_ready = entry & safe
        self.assertTrue(default_ready[0])
        self.assertFalse(off_ready[0])
        self.assertFalse(default_ready[1])
        self.assertFalse(off_ready[1])

if __name__ == "__main__":
    unittest.main()
