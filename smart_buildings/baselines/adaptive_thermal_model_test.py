"""Tests for public-interface estimation, delayed labels and candidate previews."""

import copy
import unittest

import numpy as np

from smart_buildings.baselines.adaptive_thermal_model import AdaptiveThermalModel


def fixture():
    measurements = {"VAV_1_zone_air_temperature_sensor": 294,
                    "VAV_1_supply_air_flowrate_setpoint": 2,
                    "ahu_1_outside_air_temperature_sensor": 280,
                    "water_supply_water_temperature_sensor": 330}
    ranges = {"ahu_1_supply_air_temperature_setpoint": (285, 305),
              "ahu_1_supply_air_static_pressure_setpoint": (0, 2000),
              "ahu_1_recirculation_percentage_command": (0, .7),
              "supply_water_temperature_setpoint": (300, 350),
              "differential_pressure_setpoint": (0, 20),
              "supply_air_damper_percentage_command": (0, 1),
              "reheat_valve_percentage_command": (0, 1)}
    metadata = {"observation_field_names": list(measurements),
                "observation_normalization_metadata": {},
                "action_normalization_metadata": {k: {"min_native_value": lo, "max_native_value": hi,
                                                        "min_normalized_value": -1, "max_normalized_value": 1}
                                                  for k, (lo, hi) in ranges.items()},
                "ahu_zone_assignments": {"ahu_1": ["room_1"]},
                "zone_action_indices": {"VAV_1": {"supply_air_damper_percentage_command": 5,
                                                    "reheat_valve_percentage_command": 6}},
                "temp_indices": [0], "pressure_indices": [1, 4], "recirculation_indices": [2],
                "water_indices": [3]}
    return metadata, np.array(list(measurements.values()), float), {
        "continuous_action": np.array([0, 1, 1, 0, 1, 0, 0], float),
        "discrete_action": np.ones(2, int)}


class AdaptiveThermalModelTest(unittest.TestCase):
    def test_delayed_label_timeline(self):
        meta, obs, action = fixture()
        model = AdaptiveThermalModel(meta)
        model.theta[:] = 0
        model.theta[:, 0] = .5
        model.cov[:] = 0  # Freeze known transition for the timing test.
        np.testing.assert_allclose(model.observe(obs), [294])
        model.commit(action)
        np.testing.assert_allclose(model.observe(obs), [294.5])
        model.commit(action)
        obs[0] = 294.5
        np.testing.assert_allclose(model.observe(obs), [295])

    def test_preview_does_not_advance_learning_or_history(self):
        meta, obs, action = fixture()
        model = AdaptiveThermalModel(meta)
        model.observe(obs)
        before = copy.deepcopy(model.__dict__)
        p1, _ = model.preview(action)
        p2, _ = model.preview(action)
        np.testing.assert_array_equal(p1, p2)
        for field in ("theta", "cov", "current", "slow"):
            np.testing.assert_array_equal(getattr(model, field), before[field])
        self.assertEqual(model.count, 0)
        model.commit(action)
        with self.assertRaises(RuntimeError):
            model.commit(action)

    def test_normalization_and_airflow(self):
        meta, obs, action = fixture()
        meta["observation_normalization_metadata"]["zone_air_temperature_sensor"] = {
            "sample_mean": 290, "sample_std": 10}
        obs[0] = .4
        model = AdaptiveThermalModel(meta)
        np.testing.assert_allclose(model.observe(obs), [294])
        _, detail = model.preview(action)
        np.testing.assert_allclose(detail["flow_m3_s"], [1])
        action["discrete_action"][0] = 0
        _, detail = model.preview(action)
        np.testing.assert_allclose(detail["flow_m3_s"], [1e-5])
        np.testing.assert_array_equal(detail["reheat_proxy_kw"], [0])

    def test_ahu_wrapper_prefix_is_resolved_from_metadata(self):
        meta, obs, action = fixture()
        meta["observation_field_names"] = ["ahs_" + name if name.startswith("ahu_") else name
                                           for name in meta["observation_field_names"]]
        meta["observation_normalization_metadata"]["outside_air_temperature_sensor"] = {
            "sample_mean": 295, "sample_std": 10}
        model = AdaptiveThermalModel(meta)
        model.observe(obs)
        predicted, _ = model.preview(action)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertEqual(model._read(obs, "ahu_1", "outside_air_temperature_sensor"), 280)

    def test_instances_are_independent_and_bad_sensor_rejected(self):
        meta, obs, action = fixture()
        a, b = AdaptiveThermalModel(meta), AdaptiveThermalModel(meta)
        a.observe(obs)
        a.commit(action)
        self.assertEqual(b.count, 0)
        self.assertIsNone(b.last_record)
        obs[0] = np.nan
        with self.assertRaises(ValueError):
            b.observe(obs)

    def test_future_observation_cannot_change_earlier_predictions(self):
        meta, obs, action = fixture()
        def run(change):
            model = AdaptiveThermalModel(meta)
            result = []
            for i in range(10):
                sample = obs.copy()
                sample[0] += i * .1 + (change if i == 7 else 0)
                current = model.observe(sample)
                future, _ = model.preview(action)
                result.append([current[0], future[0]])
                model.commit(action)
            return np.array(result)
        original, changed = run(0), run(2)
        np.testing.assert_array_equal(original[:7], changed[:7])
        self.assertFalse(np.array_equal(original[7:], changed[7:]))


if __name__ == "__main__":
    unittest.main()
