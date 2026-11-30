"""Check physical control decisions and metadata mapping without a simulation."""

import unittest

import numpy as np

from smart_buildings.baselines.transfer_policy import TransferPolicy, TransferPolicyV1
from smart_buildings.baselines.transfer_policy_v3 import TransferPolicyV3
from smart_buildings.baselines.transfer_policy_v5 import (
    TransferPolicyV5, TransferPolicyV5NoMargin, TransferPolicyV5EcoRecovery, TransferPolicyV5RecoveryOnly,
    TransferPolicyV5CoolingFlow,
    TransferPolicyV5HeatPriority,
    TransferPolicyV5Tuned,
)
from smart_buildings.baselines.transfer_policy_v4 import (
    TransferPolicyV4, TransferPolicyV4StabilityOnly, TransferPolicyV4PressureOnly,
)


class TransferPolicyTest(unittest.TestCase):
    def test_tuned_defaults_preserve_v4_for_thermal_and_mixed_demands(self):
        for first, second in ((295, 296), (290, 295), (300, 295), (292, 299)):
            obs = np.array([(first - 295) / 5, 294, 297, (second - 295) / 5, 294, 297])
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(
                    TransferPolicyV5Tuned(self.metadata, None).get_action(obs)[field],
                    TransferPolicyV4PressureOnly(self.metadata, None).get_action(obs)[field])

    def test_tuned_parameters_change_physical_outputs_without_mutating_v4(self):
        parameters = {"HEATING_AIRFLOW_SCALE": .65, "FULL_DEMAND_K": 1.25,
                      "COOLING_SUPPLY_K": 291.}
        policy = TransferPolicyV5Tuned(self.metadata, None, parameters)
        obs = np.array([-.4, 294, 297, .8, 294, 297])  # 293 K heating, 299 K cooling.
        result = policy.get_action(obs)["continuous_action"]
        self.assertAlmostEqual(float(result[8]), 2 * .65 / 1.25 - 1, places=6)
        self.assertAlmostEqual(float(result[5]), 2 / 1.25 - 1, places=6)
        self.assertAlmostEqual(float(result[4]), -.4, places=6)
        self.assertEqual(TransferPolicyV4PressureOnly.FULL_DEMAND_K, 2.)
        self.assertEqual(TransferPolicyV4PressureOnly.HEATING_AIRFLOW_SCALE, .5)
        self.assertEqual(TransferPolicyV4PressureOnly.COOLING_SUPPLY_K, 290.)
        parameters["FULL_DEMAND_K"] = 9
        self.assertEqual(policy.FULL_DEMAND_K, 1.25)

    def test_tuned_rejects_invalid_or_misspelled_parameters(self):
        for params in ({"typo": 1}, {"FULL_DEMAND_K": 0}, {"FULL_DEMAND_K": float("nan")},
                       {"FULL_DEMAND_K": True}, {"HEATING_AIRFLOW_SCALE": 1.1},
                       {"COOLING_SUPPLY_K": 310}):
            with self.subTest(parameters=params), self.assertRaises(ValueError):
                TransferPolicyV5Tuned(self.metadata, None, params)

    def setUp(self):
        # Deliberately scrambled action indices catch accidental fixed offsets.
        ranges = {
            "ahu_1_supply_air_temperature_setpoint": (285, 305),
            "ahu_1_supply_air_static_pressure_setpoint": (0, 2000),
            "ahu_1_recirculation_percentage_command": (0, 1),
            "supply_water_temperature_setpoint": (310, 350),
            "differential_pressure_setpoint": (0, 20),
            "supply_air_damper_percentage_command": (0, 1),
            "reheat_valve_percentage_command": (0, 1),
        }
        measurements = (
            "zone_air_temperature_sensor",
            "zone_air_heating_temperature_setpoint_sensor",
            "zone_air_cooling_temperature_setpoint_sensor",
        )
        self.metadata = {
            "n_discrete_action": 2, "n_continuous_action": 9,
            "temp_indices": [4], "pressure_indices": [0, 3],
            "recirculation_indices": [2], "water_indices": [1],
            "ahu_zone_assignments": {"ahu_1": ["room_7", "room_2"]},
            "zone_action_indices": {
                "VAV_7": {"supply_air_damper_percentage_command": 8,
                          "reheat_valve_percentage_command": 5},
                "VAV_2": {"supply_air_damper_percentage_command": 6,
                          "reheat_valve_percentage_command": 7},
            },
            "observation_field_names": [
                f"VAV_{zone}_{measurement}" for zone in (7, 2)
                for measurement in measurements
            ],
            "observation_normalization_metadata": {
                "zone_air_temperature_sensor": {"sample_mean": 295., "sample_std": 5.},
            },
            "action_normalization_metadata": {
                name: {"min_native_value": lo, "max_native_value": hi,
                       "min_normalized_value": -1., "max_normalized_value": 1.}
                for name, (lo, hi) in ranges.items()
            },
        }

    def action(self, first, second):
        policy = TransferPolicy(self.metadata, None)
        obs = np.array([(first - 295) / 5, 294, 297,
                        (second - 295) / 5, 294, 297])
        action = policy.get_action(obs)
        self.assertEqual(action["continuous_action"].shape, (9,))
        self.assertEqual(action["continuous_action"].dtype, np.float32)
        self.assertEqual(action["discrete_action"].dtype, np.int32)
        self.assertTrue(np.all(np.isfinite(action["continuous_action"])))
        self.assertTrue(np.all(np.abs(action["continuous_action"]) <= 1))
        return action["continuous_action"], action["discrete_action"]

    def test_comfortable_zones_idle_and_close_reheat(self):
        continuous, discrete = self.action(295, 296)
        np.testing.assert_array_equal(discrete, [0, 0])
        np.testing.assert_array_equal(continuous[[5, 7, 8, 6]], [-1, -1, -1, -1])

    def test_hot_zone_cools_without_running_water_pump(self):
        continuous, discrete = self.action(300, 295)
        np.testing.assert_array_equal(discrete, [1, 0])
        self.assertEqual(continuous[4], -0.5)  # Fixed 290 K supply target.
        self.assertEqual(continuous[8], 1)   # Hot zone's damper.
        self.assertEqual(continuous[5], -1)  # No reheat.

    def test_cold_zone_runs_reheat_and_hot_water(self):
        continuous, discrete = self.action(291, 295)
        np.testing.assert_array_equal(discrete, [1, 1])
        self.assertEqual(continuous[5], 1)
        self.assertEqual(continuous[1], 1)
        self.assertEqual(continuous[4], 1)  # Avoid mechanical cooling.

    def test_mixed_demand_cools_hot_zone_and_reheats_cold_zone(self):
        continuous, discrete = self.action(291, 300)
        np.testing.assert_array_equal(discrete, [1, 1])
        self.assertEqual(continuous[4], -0.5)
        self.assertEqual(continuous[5], 1)
        self.assertEqual(continuous[7], -1)

    def test_small_heating_demand_is_proportional(self):
        continuous, _ = self.action(293.5, 295)
        self.assertAlmostEqual(float(continuous[5]), -0.5)
        self.assertAlmostEqual(float(continuous[8]), -0.5)
        self.assertAlmostEqual(float(continuous[0]), -0.5)

    def test_small_cooling_demand_still_requests_cool_air(self):
        continuous, discrete = self.action(297.5, 295)
        np.testing.assert_array_equal(discrete, [1, 0])
        self.assertAlmostEqual(float(continuous[4]), -0.5)  # Fixed 290 K.
        self.assertAlmostEqual(float(continuous[8]), -0.5)   # Damper 25%.

    def test_cooling_target_is_constant_at_different_demands(self):
        low, _ = self.action(297.1, 295)
        high, _ = self.action(301, 295)
        self.assertEqual(low[4], high[4])
        self.assertLess(low[8], high[8])  # Zone airflow still follows demand.

    def test_v1_and_v2_only_differ_in_supply_temperature(self):
        old = TransferPolicyV1(self.metadata, None)
        new = TransferPolicy(self.metadata, None)
        for first, second in ((295, 296), (291, 295), (297.5, 295), (291, 300)):
            with self.subTest(temperatures=(first, second)):
                obs = np.array([(first - 295) / 5, 294, 297,
                                (second - 295) / 5, 294, 297])
                v1, v2 = old.get_action(obs), new.get_action(obs)
                np.testing.assert_array_equal(v1["discrete_action"], v2["discrete_action"])
                mask = np.arange(9) != 4
                np.testing.assert_array_equal(v1["continuous_action"][mask],
                                              v2["continuous_action"][mask])
                if first <= 297 and second <= 297:
                    np.testing.assert_array_equal(v1["continuous_action"], v2["continuous_action"])

    def test_v3_changes_only_cold_zone_damper(self):
        old = TransferPolicy(self.metadata, None)
        new = TransferPolicyV3(self.metadata, None)
        for first, second in ((291, 295), (293.5, 300), (295, 291), (291, 291)):
            with self.subTest(temperatures=(first, second)):
                obs = np.array([(first - 295) / 5, 294, 297,
                                (second - 295) / 5, 294, 297])
                v2, v3 = old.get_action(obs), new.get_action(obs)
                expected = v2["continuous_action"].copy()
                for temp, index in ((first, 8), (second, 6)):
                    if temp < 294:
                        expected[index] = 2 * (0.5 * min((294 - temp) / 2, 1)) - 1
                np.testing.assert_array_equal(v3["continuous_action"], expected)
                np.testing.assert_array_equal(v3["discrete_action"], v2["discrete_action"])
                self.assertEqual(v3["continuous_action"].dtype, np.float32)
                self.assertTrue(np.all(np.abs(v3["continuous_action"]) <= 1))

    def test_v3_preserves_cooling_and_idle_actions(self):
        old = TransferPolicy(self.metadata, None)
        new = TransferPolicyV3(self.metadata, None)
        for first, second in ((295, 296), (300, 295), (297.5, 301), (294, 297)):
            obs = np.array([(first - 295) / 5, 294, 297,
                            (second - 295) / 5, 294, 297])
            v2, v3 = old.get_action(obs), new.get_action(obs)
            for key in v2:
                np.testing.assert_array_equal(v3[key], v2[key])

    def v4_observation(self, first=295, second=295):
        return np.array([(first - 295) / 5, 294, 297,
                         (second - 295) / 5, 294, 297])

    def test_v4_hysteresis_does_not_toggle_in_intermediate_band(self):
        policy = TransferPolicyV4(self.metadata, None)
        for _ in range(5):
            self.assertEqual(policy.get_action(self.v4_observation(297.2))["discrete_action"][0], 0)
        for temperature in (297.4, 297.2, 297.2, 297.2):
            self.assertEqual(policy.get_action(self.v4_observation(temperature))["discrete_action"][0], 1)
        self.assertEqual(policy.get_action(self.v4_observation())["discrete_action"][0], 0)

    def test_v4_dwell_and_urgent_recovery(self):
        policy = TransferPolicyV4(self.metadata, None)
        temperatures = (297.4, 295, 295, 295, 297.4, 297.4, 297.4)
        actual = [int(policy.get_action(self.v4_observation(t))["discrete_action"][0]) for t in temperatures]
        self.assertEqual(actual, [1, 1, 1, 0, 0, 0, 1])
        fresh = TransferPolicyV4(self.metadata, None)
        for t in (297.4, 295, 295, 295):
            fresh.get_action(self.v4_observation(t))
        self.assertEqual(fresh.get_action(self.v4_observation(300))["discrete_action"][0], 1)

    def test_v4_pressure_follows_physical_damper_and_preserves_other_commands(self):
        for first, second, pressure in ((291, 295, 1000), (300, 295, 2000),
                                        (293.5, 295, 250), (297.4, 295, 400)):
            obs = self.v4_observation(first, second)
            old = TransferPolicyV3(self.metadata, None).get_action(obs)
            new = TransferPolicyV4(self.metadata, None).get_action(obs)
            mask = np.arange(9) != 0  # Scrambled AHU pressure index.
            np.testing.assert_array_equal(old["continuous_action"][mask], new["continuous_action"][mask])
            self.assertAlmostEqual(float(new["continuous_action"][0]), pressure / 1000 - 1, places=5)
            self.assertEqual(new["discrete_action"][-1], old["discrete_action"][-1])
            self.assertTrue(np.all(np.isfinite(new["continuous_action"])))
            self.assertEqual(new["continuous_action"].dtype, np.float32)

    def test_v4_off_pressure_zero_and_running_floor(self):
        policy = TransferPolicyV4(self.metadata, None)
        self.assertEqual(policy.get_action(self.v4_observation())["continuous_action"][0], -1)
        policy.get_action(self.v4_observation(297.4))
        held = policy.get_action(self.v4_observation())
        self.assertEqual(held["discrete_action"][0], 1)
        self.assertAlmostEqual(float(held["continuous_action"][0]), -0.8, places=5)
        self.assertEqual(TransferPolicyV4(self.metadata, None).get_action(
            self.v4_observation(297.2))["discrete_action"][0], 0)

    def test_v4_ahu_state_is_independent(self):
        meta = dict(self.metadata)
        meta.update(n_discrete_action=3, n_continuous_action=12,
                    temp_indices=[4, 9], pressure_indices=[0, 10, 3], recirculation_indices=[2, 11],
                    ahu_zone_assignments={"ahu_1": ["room_7"], "ahu_2": ["room_2"]})
        meta["action_normalization_metadata"] = dict(self.metadata["action_normalization_metadata"])
        for suffix in ("supply_air_temperature_setpoint", "supply_air_static_pressure_setpoint",
                       "recirculation_percentage_command"):
            meta["action_normalization_metadata"][f"ahu_2_{suffix}"] = meta["action_normalization_metadata"][f"ahu_1_{suffix}"]
        policy = TransferPolicyV4(meta, None)
        np.testing.assert_array_equal(policy.get_action(self.v4_observation(300, 295))["discrete_action"], [1, 0, 0])
        np.testing.assert_array_equal(policy.get_action(self.v4_observation(295, 300))["discrete_action"], [1, 1, 0])

    def test_v4_stability_ablation_only_changes_ahu_run(self):
        policy = TransferPolicyV4StabilityOnly(self.metadata, None)
        full = TransferPolicyV4(self.metadata, None)
        base = TransferPolicyV3(self.metadata, None)
        for temp in (297.2, 297.4, 295, 295, 295, 297.4, 291, 300):
            obs = self.v4_observation(temp)
            actual, expected, original = policy.get_action(obs), full.get_action(obs), base.get_action(obs)
            np.testing.assert_array_equal(actual["continuous_action"], original["continuous_action"])
            np.testing.assert_array_equal(actual["discrete_action"][:-1], expected["discrete_action"][:-1])
            self.assertEqual(actual["discrete_action"][-1], original["discrete_action"][-1])

    def test_v4_pressure_ablation_preserves_v3_switching_and_other_requests(self):
        policy = TransferPolicyV4PressureOnly(self.metadata, None)
        base = TransferPolicyV3(self.metadata, None)
        for temp in (297.4, 295, 297.2, 295, 291, 300):
            obs = self.v4_observation(temp)
            actual, original = policy.get_action(obs), base.get_action(obs)
            np.testing.assert_array_equal(actual["discrete_action"], original["discrete_action"])
            mask = np.arange(9) != 0
            np.testing.assert_array_equal(actual["continuous_action"][mask], original["continuous_action"][mask])
            if temp in (291, 300):
                expected = TransferPolicyV4(self.metadata, None).get_action(obs)
                np.testing.assert_array_equal(actual["continuous_action"], expected["continuous_action"])
            self.assertTrue(np.all(np.abs(actual["continuous_action"]) <= 1))

    def test_v4_pressure_ablation_uses_metadata_normalization(self):
        meta = dict(self.metadata)
        meta["action_normalization_metadata"] = {
            key: dict(value, min_normalized_value=0., max_normalized_value=1.)
            for key, value in self.metadata["action_normalization_metadata"].items()
        }
        action = TransferPolicyV4PressureOnly(meta, None).get_action(self.v4_observation(291))
        self.assertAlmostEqual(float(action["continuous_action"][0]), 0.5)
        self.assertAlmostEqual(float(action["continuous_action"][8]), 0.5)

    def v5_case(self, first=295., second=295., now=1., soon=1., low=294., high=297.):
        meta = dict(self.metadata, comfort_temp_window=(294., 297.), eco_temp_window=(289., 298.))
        meta["observation_field_names"] = self.metadata["observation_field_names"] + [
            "comfort_mode_now", "comfort_mode_soon", "num_occupants"]
        obs = np.array([(first - 295) / 5, low, high, (second - 295) / 5, low, high,
                        now, soon, 0.], dtype=np.float32)
        return meta, obs

    def test_v5_prepares_comfort_from_eco_without_mutating_input(self):
        meta, obs = self.v5_case(first=292, low=289, high=298, now=0, soon=1)
        saved = obs.copy()
        actual = TransferPolicyV5(meta, None).get_action(obs)
        np.testing.assert_array_equal(obs, saved)
        np.testing.assert_array_equal(actual["discrete_action"], [1, 1])
        self.assertEqual(TransferPolicyV4PressureOnly(meta, None).get_action(obs)["discrete_action"][0], 0)

    def test_v5_starts_before_crossing_comfort_boundary(self):
        meta, obs = self.v5_case(first=294.25)
        self.assertEqual(TransferPolicyV4PressureOnly(meta, None).get_action(obs)["discrete_action"][0], 0)
        self.assertEqual(TransferPolicyV5(meta, None).get_action(obs)["discrete_action"][0], 1)

    def test_v5_eco_relaxes_small_error_but_retains_far_cold_recovery(self):
        meta, obs = self.v5_case(first=288.75, low=289, high=298, now=0, soon=0)
        self.assertEqual(TransferPolicyV5(meta, None).get_action(obs)["discrete_action"][0], 0)
        obs[0] = (286 - 295) / 5
        action = TransferPolicyV5(meta, None).get_action(obs)
        np.testing.assert_array_equal(action["discrete_action"], [1, 1])
        self.assertEqual(action["continuous_action"][5], 1)

    def test_v5_severe_cold_reduces_air_and_resets_final_pressure(self):
        meta, obs = self.v5_case(first=290)
        action = TransferPolicyV5(meta, None).get_action(obs)
        self.assertEqual(action["continuous_action"][8], -0.5)  # 25% damper.
        self.assertEqual(action["continuous_action"][0], -0.5)  # 500 Pa.
        self.assertEqual(action["continuous_action"][5], 1)     # Reheat remains full.

    def test_v5_mixed_demand_keeps_cooling_and_local_reheat_separate(self):
        meta, obs = self.v5_case(first=290, second=300)
        action = TransferPolicyV5(meta, None).get_action(obs)
        self.assertEqual(action["continuous_action"][8], -0.5)
        self.assertEqual(action["continuous_action"][6], 1)
        self.assertEqual(action["continuous_action"][7], -1)
        self.assertEqual(action["continuous_action"][0], 1)

    def test_v5_missing_schedule_or_invalid_flags_falls_back_exactly(self):
        meta, obs = self.v5_case(first=290)
        for key in ("comfort_temp_window", "eco_temp_window"):
            incomplete = {k: v for k, v in meta.items() if k != key}
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(TransferPolicyV5(incomplete, None).get_action(obs)[field],
                                              TransferPolicyV4PressureOnly(incomplete, None).get_action(obs)[field])
        obs[-3] = np.nan
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(TransferPolicyV5(meta, None).get_action(obs)[field],
                                          TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])

    def test_v5_respects_setpoint_normalization_and_ignores_raw_occupancy(self):
        meta, obs = self.v5_case(first=294.25)
        expected = TransferPolicyV5(meta, None).get_action(obs)
        meta["observation_normalization_metadata"] = dict(meta["observation_normalization_metadata"])
        for name, indices in (("zone_air_heating_temperature_setpoint_sensor", [1, 4]),
                              ("zone_air_cooling_temperature_setpoint_sensor", [2, 5])):
            meta["observation_normalization_metadata"][name] = {"sample_mean": 290., "sample_std": 2.}
            obs[indices] = (obs[indices] - 290.) / 2.
        obs[-1] = -0.99
        actual = TransferPolicyV5(meta, None).get_action(obs)
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(expected[field], actual[field])

    def test_v5_no_margin_isolates_only_occupied_margin(self):
        for now, soon, low, high in ((0, 1, 289, 298), (0, 0, 289, 298)):
            meta, obs = self.v5_case(first=290, now=now, soon=soon, low=low, high=high)
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(TransferPolicyV5(meta, None).get_action(obs)[field],
                                              TransferPolicyV5NoMargin(meta, None).get_action(obs)[field])
        for first, second in ((294.25, 295), (297.5, 295), (293, 295)):
            meta, obs = self.v5_case(first=first, second=second)
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field],
                                              TransferPolicyV5NoMargin(meta, None).get_action(obs)[field])
        meta, obs = self.v5_case(first=290)
        action = TransferPolicyV5NoMargin(meta, None).get_action(obs)
        self.assertEqual(action["continuous_action"][8], -0.5)
        self.assertEqual(action["continuous_action"][5], 1)

    def test_v5_eco_recovery_removes_preheat_without_widening_precomfort_band(self):
        meta, obs = self.v5_case(first=292, low=289, high=298, now=0, soon=1)
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(TransferPolicyV5EcoRecovery(meta, None).get_action(obs)[field],
                                          TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])
        self.assertEqual(TransferPolicyV5NoMargin(meta, None).get_action(obs)["discrete_action"][0], 1)

    def test_v5_recovery_only_matches_v4_except_severe_cold(self):
        for now, soon, low, high in ((1, 1, 294, 297), (0, 1, 289, 298), (0, 0, 289, 298)):
            for temp in (low - 1, 295, high + 2):
                meta, obs = self.v5_case(first=temp, now=now, soon=soon, low=low, high=high)
                for field in ("continuous_action", "discrete_action"):
                    np.testing.assert_array_equal(TransferPolicyV5RecoveryOnly(meta, None).get_action(obs)[field],
                                                  TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])
        meta, obs = self.v5_case(first=290)
        self.assertEqual(TransferPolicyV5RecoveryOnly(meta, None).get_action(obs)["continuous_action"][8], -0.5)

    def test_v5_cooling_flow_coordinates_temperature_damper_and_pressure(self):
        meta, obs = self.v5_case(first=300, second=295)
        meta["observation_field_names"] = meta["observation_field_names"] + ["ahs_ahu_1_outside_air_temperature_sensor"]
        obs = np.r_[obs, 310.]
        action = TransferPolicyV5CoolingFlow(meta, None).get_action(obs)
        expected_damper = (10. / 15.) ** (2. / 3.)
        self.assertAlmostEqual(float(action["continuous_action"][8]), 2 * expected_damper - 1, places=6)
        self.assertAlmostEqual(float(action["continuous_action"][0]), 2 * expected_damper - 1, places=6)
        self.assertEqual(action["continuous_action"][4], -1.)
        self.assertEqual(action["discrete_action"][-1], 0)

    def test_v5_cooling_flow_retains_v4_for_mixed_cold_or_missing_ambient(self):
        for temp, outside in ((290, 310), (295, 280)):
            meta, obs = self.v5_case(first=300, second=temp)
            meta["observation_field_names"] = meta["observation_field_names"] + ["ahs_ahu_1_outside_air_temperature_sensor"]
            obs = np.r_[obs, outside]
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(TransferPolicyV5CoolingFlow(meta, None).get_action(obs)[field],
                                              TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])
        meta, obs = self.v5_case(first=300)
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(TransferPolicyV5CoolingFlow(meta, None).get_action(obs)[field],
                                          TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])

    def test_v5_ahu_system_temperature_uses_exact_measurement_normalizer(self):
        meta, obs = self.v5_case(first=300)
        meta["observation_field_names"] = meta["observation_field_names"] + ["ahs_ahu_1_outside_air_temperature_sensor"]
        meta["observation_normalization_metadata"] = dict(meta["observation_normalization_metadata"])
        meta["observation_normalization_metadata"]["outside_air_temperature_sensor"] = {"sample_mean": 295., "sample_std": 10.}
        cold = np.r_[obs, 270.]
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(TransferPolicyV5CoolingFlow(meta, None).get_action(cold)[field],
                                          TransferPolicyV4PressureOnly(meta, None).get_action(cold)[field])
        warm = np.r_[obs, 310.]
        expected = TransferPolicyV5CoolingFlow(meta, None).get_action(warm)
        meta["observation_normalization_metadata"]["ahu_1_outside_air_temperature_sensor"] = {"sample_mean": 295., "sample_std": 10.}
        warm[-1] = 1.5
        for field in ("continuous_action", "discrete_action"):
            np.testing.assert_array_equal(TransferPolicyV5CoolingFlow(meta, None).get_action(warm)[field], expected[field])

    def test_v5_heat_priority_only_redistributes_valves_for_extreme_cold(self):
        meta, obs = self.v5_case(first=284, second=292)
        original = TransferPolicyV4PressureOnly(meta, None).get_action(obs)
        actual = TransferPolicyV5HeatPriority(meta, None).get_action(obs)
        np.testing.assert_array_equal(actual["discrete_action"], original["discrete_action"])
        mask = np.ones(9, dtype=bool); mask[[5, 7]] = False
        np.testing.assert_array_equal(actual["continuous_action"][mask], original["continuous_action"][mask])
        self.assertAlmostEqual(float(actual["continuous_action"][5]), 1.)
        self.assertAlmostEqual(float(actual["continuous_action"][7]), -0.6, places=6)

    def test_v5_heat_priority_retains_v4_with_mild_or_cooling_demands(self):
        for first, second in ((291, 295), (300, 295), (289, 297)):
            meta, obs = self.v5_case(first=first, second=second)
            for field in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(TransferPolicyV5HeatPriority(meta, None).get_action(obs)[field],
                                              TransferPolicyV4PressureOnly(meta, None).get_action(obs)[field])

    def test_v1_retains_previous_cooling_targets(self):
        policy = TransferPolicyV1(self.metadata, None)
        self.assertEqual(policy._supply_air_target(0.5), 292.5)
        self.assertEqual(policy._supply_air_target(3.0), 285.0)
        self.assertEqual(policy._supply_air_target(0.0), 305.0)


if __name__ == "__main__":
    unittest.main()
