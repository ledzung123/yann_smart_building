"""Physical gain guards, fallback equivalence and actual optimizer behavior."""

import unittest
from unittest import mock
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.screen_adaptive_mpc import loss_metrics, check_frozen_prototype, check_validation

from smart_buildings.baselines.adaptive_mpc_policy import (
    AdaptiveMPCPolicy, GuardedThermalModel, V5_PARAMETERS,
)
from smart_buildings.baselines.adaptive_thermal_model_test import fixture
from smart_buildings.baselines.transfer_policy_v5 import TransferPolicyV5Tuned


def policy_fixture():
    meta, obs, _ = fixture()
    meta["n_discrete_action"] = 2
    meta["n_continuous_action"] = 7
    meta["observation_field_names"] += [
        "VAV_1_zone_air_heating_temperature_setpoint_sensor",
        "VAV_1_zone_air_cooling_temperature_setpoint_sensor"]
    return meta, np.r_[obs, 293., 297.]


class AdaptiveMPCPolicyTest(unittest.TestCase):
    def test_confirmation_requires_passed_validation_and_accepts_frozen_reference(self):
        plan = {"validation": {"confirmation_scenarios": ["building_train_4/fairbanks_4"], "steps": 2016}}
        development = {"status": "complete", "primary_2016_gate_passed": True,
                       "building2_720_gate_passed": True, "prototype_unchanged": True}
        ablation = {"status": "complete", "decision": "discard_variant_keep_reference_and_proceed_to_validation"}
        for passed in (False, True):
            validation = {"status": "complete", "gate_passed": passed, "prototype_unchanged": True,
                          "source_hashes_match": True, "decision": "proceed_to_frozen_building4_confirmation"}
            with self.subTest(passed=passed), mock.patch.object(Path, "read_text", side_effect=[
                    json.dumps(x) for x in (development, ablation, validation)]), mock.patch(
                    "experiments.screen_adaptive_mpc.digest", return_value="frozen"):
                if passed:
                    self.assertEqual(len(check_validation("confirmation", "building_train_4/fairbanks_4",
                        2016, "reference", False, Path("cache"), plan)), 3)
                else:
                    with self.assertRaisesRegex(ValueError, "building 7"):
                        check_validation("confirmation", "building_train_4/fairbanks_4", 2016,
                                         "reference", False, Path("cache"), plan)

    def test_validation_blocks_wrong_horizon_variant_and_unplanned_case(self):
        plan = {"validation": {"first_gate": ["building_train_7/fairbanks_7"], "steps": 2016}}
        for case, steps, variant in [("building_train_7/fairbanks_7", 720, "reference"),
                                     ("building_train_7/fairbanks_7", 2016, "uncertainty"),
                                     ("building_train_4/fairbanks_4", 2016, "reference")]:
            with self.subTest(case=case, steps=steps, variant=variant), self.assertRaises(ValueError):
                check_validation("validation", case, steps, variant, False, Path("cache"), plan)

    def test_validation_requires_completed_development(self):
        plan = {"validation": {"first_gate": ["building_train_7/fairbanks_7"], "steps": 2016}}
        with mock.patch.object(Path, "read_text", return_value="{}"), self.assertRaisesRegex(
                ValueError, "development/ablation"):
            check_validation("validation", "building_train_7/fairbanks_7", 2016,
                             "reference", False, Path("cache"), plan)

    def test_long_run_requires_passed_screen(self):
        with mock.patch.object(Path, "read_text", return_value=json.dumps({"status": "complete", "gate_passed": False})):
            with self.assertRaises(ValueError):
                check_frozen_prototype(Path("screen/comparison.json"))

    def test_long_run_rejects_changed_controller(self):
        record = json.dumps({"status": "complete", "gate_passed": True})
        protocol = json.dumps({"source_hashes": {
            "smart_buildings/baselines/adaptive_thermal_model.py": "original"}})
        with mock.patch.object(Path, "read_text", side_effect=[record, protocol]), mock.patch(
                "experiments.screen_adaptive_mpc.digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Frozen controller/fallback changed"):
                check_frozen_prototype(Path("screen/comparison.json"))

    def test_report_comfort_loss_uses_negative_regret(self):
        c = pd.DataFrame({"normalized_productivity_regret": [-.2, -.4],
                          "normalized_energy_cost": [.1, .3],
                          "normalized_carbon_emission": [.2, .4]})
        result = loss_metrics([-.18, -.38], c)
        self.assertAlmostEqual(result["comfort"], .3)
        self.assertAlmostEqual(result["mean_loss"], .28)

    def test_cold_start_is_exact_frozen_v5(self):
        meta, obs = policy_fixture()
        policy = AdaptiveMPCPolicy(meta, None)
        expected = TransferPolicyV5Tuned(meta, None, V5_PARAMETERS).get_action(obs)
        actual = policy.get_action(obs)
        for field in actual:
            np.testing.assert_array_equal(actual[field], expected[field])
        self.assertEqual(policy.model.count, 1)
        self.assertEqual(policy.stats["optimized_ahu_decisions"], 0)

    def test_physical_projection_blocks_negative_heat_effect(self):
        meta, obs, action = fixture()
        model = GuardedThermalModel(meta)
        model.observe(obs)
        model.theta[:, 4:6] = -10
        without_heat = {k: v.copy() for k, v in action.items()}
        without_heat["continuous_action"][-1] = -1
        cold, _ = model.preview(without_heat)
        hot, _ = model.preview(action)
        self.assertTrue((model.theta[:, 4] > 0).all())
        self.assertTrue((model.theta[:, 5] >= 0).all())
        self.assertTrue((hot >= cold).all())

    def test_low_excitation_or_large_residual_refuses_optimization(self):
        meta, _ = policy_fixture()
        model = GuardedThermalModel(meta)
        model.updates = 100
        model.residual[:] = .1
        self.assertFalse(model.reliable([0], False))
        model.excitation[:, 0] = 1
        self.assertTrue(model.reliable([0], False))
        self.assertFalse(model.reliable([0], True))
        model.excitation[:, 1] = 1
        self.assertTrue(model.reliable([0], True))
        model.residual[:] = 1
        self.assertFalse(model.reliable([0], False))

    def test_ready_optimizer_cools_hot_zone_and_commits_once(self):
        meta, obs = policy_fixture()
        obs[0] = 300
        policy = AdaptiveMPCPolicy(meta, None)
        policy.model.updates = 100
        policy.model.residual[:] = .1
        policy.model.excitation[:] = 1
        action = policy.get_action(obs)
        self.assertEqual(policy.stats["optimized_ahu_decisions"], 1)
        self.assertEqual(action["discrete_action"][0], 1)
        self.assertTrue(np.isfinite(action["continuous_action"]).all())
        self.assertTrue((np.abs(action["continuous_action"]) <= 1).all())
        self.assertLess(policy.last_diagnostics["max_predicted_temperature_k"], 300)
        self.assertEqual(policy.model.count, 1)


if __name__ == "__main__":
    unittest.main()
