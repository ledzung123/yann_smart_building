"""Analytic and clock-alignment tests; no claim of full-controller performance."""

import copy
import unittest

import numpy as np

from smart_buildings.baselines.adaptive_thermal_model_test import fixture
from smart_buildings.baselines.paper_v1r_control import (
    AIR_CAPACITY, WATER_FACTOR, PaperV1RControlCore, PaperV1RInterface,
    PaperV1RLagAdapter, PaperV1RPlant, heat_interval,
)
from smart_buildings.baselines.paper_v1r_model import PaperV1RThermalModel


def interface_fixture():
    meta, obs, _ = fixture()
    meta.update(n_continuous_action=7, n_discrete_action=2, comfort_temp_window=(294., 297.))
    return meta, obs


def simple_model():
    model = PaperV1RThermalModel(["VAV_1"], None, [290], 280)
    model.theta[:] = 0
    model.theta[:, 1] = .1
    model.cov[:] = 0
    return model


class PaperV1RControlTest(unittest.TestCase):
    def test_zone_normalizer_and_raw_wrapped_ahu_are_distinct(self):
        meta, obs = interface_fixture()
        meta["observation_normalization_metadata"] = {
            "zone_air_temperature_sensor": {"sample_mean": 290., "sample_std": 5.},
            "outside_air_temperature_sensor": {"sample_mean": 290., "sample_std": 10.}}
        obs[0] = 1
        index = meta["observation_field_names"].index("ahu_1_outside_air_temperature_sensor")
        meta["observation_field_names"][index] = "ahs_ahu_1_outside_air_temperature_sensor"
        state = PaperV1RInterface(meta).snapshot(obs)
        np.testing.assert_array_equal(state["temperature"], [295])
        np.testing.assert_array_equal(state["outside"], [280])
        np.testing.assert_array_equal(state["full_capacity"], [2 * AIR_CAPACITY])

    def test_lag_pairs_label_with_command_k_minus_two(self):
        model = simple_model()
        adapter = PaperV1RLagAdapter(model)
        np.testing.assert_allclose(adapter.observe([290], False)[0], [290])
        adapter.commit([1000], [300], 280, False)
        np.testing.assert_allclose(adapter.observe([290], False)[0], [291])
        self.assertEqual(model.accepted_updates[0], 0)
        np.testing.assert_allclose(adapter.pending[0][:, 1], [10])
        adapter.commit([1000], [280], 280, False)
        np.testing.assert_allclose(adapter.observe([291], False)[0], [289.9])
        self.assertEqual(adapter.last_fit_command_step, 0)
        self.assertEqual(model.accepted_updates[0], 1)
        np.testing.assert_allclose(adapter.pending[0][:, 1], [-11])

    def test_commit_guard_and_isolated_episode_state(self):
        adapter = PaperV1RLagAdapter(simple_model())
        with self.assertRaises(RuntimeError):
            adapter.commit([1], [300], 280, False)
        adapter.observe([290], False)
        with self.assertRaises(RuntimeError):
            adapter.observe([291], False)
        adapter.commit([1], [300], 280, False)
        fresh = PaperV1RLagAdapter(simple_model())
        self.assertIsNone(fresh.last_command)
        self.assertEqual(fresh.decisions, 0)

    def test_planning_slab_one_step_ahead_of_observed_slab(self):
        adapter = PaperV1RLagAdapter(simple_model())
        adapter.observe([290], False)
        adapter.commit([1000], [300], 280, False)
        _, mass = adapter.observe([290], False)
        np.testing.assert_allclose(adapter.model.mass, [290])
        np.testing.assert_allclose(mass, [290 + 1 / 24])

    def test_h2_heat_interval_matches_scalar_solution_and_capacity(self):
        model = simple_model()
        before = copy.deepcopy(model.__dict__)
        lo, hi = heat_interval(model, [293], [293], 280, 294, 297, [50], [50], True)
        np.testing.assert_allclose(lo, [(294.283 - 293) / .2])
        np.testing.assert_allclose(hi, [(296.740 - 293) / .2])
        lo, hi = heat_interval(model, [290], [290], 280, 294, 297, [2], [3], True)
        np.testing.assert_allclose([lo[0], hi[0]], [2, 2])
        np.testing.assert_array_equal(model.mass, before["mass"])
        np.testing.assert_array_equal(model.theta, before["theta"])

    def test_bias_added_h_times_and_schedule_not_replaced_by_occupancy(self):
        model = simple_model()
        model.theta[:, 4] = 1
        model.disturbance[:] = .2
        lo, _ = heat_interval(model, [293], [293], 280, 294, 297, [50], [50], True, scheduled=False)
        np.testing.assert_allclose(lo, [(294.283 - 293.4) / .2])
        scheduled_lo, _ = heat_interval(model, [293], [293], 280, 294, 297, [50], [50], True, scheduled=True)
        np.testing.assert_allclose(scheduled_lo, lo - 10)

    def test_unoccupied_interval_floats_without_forcing_comfort(self):
        model = simple_model()
        lo, hi = heat_interval(model, [270], [270], 250, 294, 297, [1], [1], False)
        self.assertTrue(np.isneginf(lo).all() and np.isposinf(hi).all())
        plan = PaperV1RPlant([[0]]).map_intervals([270], [2000], [250], 340, lo, hi)
        self.assertFalse(plan["running"].any())
        self.assertEqual(plan["pump"], 0)

    def test_heating_inverse_reproduces_heat_and_valve_physics(self):
        plant = PaperV1RPlant([[0]])
        plan = plant.map_intervals([290], [2 * AIR_CAPACITY], [280], 330, [4], [np.inf])
        self.assertEqual(plan["sat"][0], 305)
        self.assertEqual(plan["pressure"][0], 200)
        self.assertAlmostEqual(plan["capacity"][0], 4000 / (308.15 - 290))
        self.assertAlmostEqual(plan["heat_kw"][0], 4)
        cw = plan["valve"][0] * WATER_FACTOR * np.sqrt(plan["pump"])
        actual_td = min(308.15, 287 + min(1, cw / plan["capacity"][0]) * (330 - 287))
        self.assertAlmostEqual(actual_td, plan["discharge"][0])

    def test_cooling_selection_economizer_and_pump_off(self):
        plan = PaperV1RPlant([[0]]).map_intervals([300], [2400], [280], 330, [-np.inf], [-4])
        self.assertEqual(len(plan["candidate_costs"][0]), 5)
        self.assertAlmostEqual(plan["heat_kw"][0], -4)
        self.assertLess(plan["recirc"][0], .7)
        self.assertEqual(plan["pump"], 0)
        np.testing.assert_array_equal(plan["valve"], [0])

    def test_eq9_cost_includes_exhaust_chiller_and_unmet_cooling_penalty(self):
        group = PaperV1RPlant._group(np.array([300.]), np.array([2400.]), 305., 330.,
                                     np.array([-30.]), np.array([-20.]), 293., .7)
        # Full flow can remove only 16.8 kW. The remaining 3.2 kW must carry
        # Eq.9's penalty; omitting it could choose an apparently cheap bad SAT.
        volume = 2400 / (1.2 * 1006)
        expected = 2 * (volume * 2000 * 1.3 / .9 + 2400 * 8.5 / 3.5) + 3.2e6
        self.assertAlmostEqual(group["cost"], expected, places=6)
        np.testing.assert_allclose(group["heat_kw"], [-16.8])

    def test_air_pressure_inverse_and_passive_zone_damper_floor(self):
        plan = PaperV1RPlant([[0, 1]]).map_intervals([300, 299], [2000, 1000], [305], 330,
                                                   [-np.inf, -np.inf], [-20, np.inf])
        self.assertGreaterEqual(plan["pressure"][0], 200)
        self.assertLessEqual(plan["pressure"][0], 2000)
        np.testing.assert_allclose(plan["damper"][1], .1)
        np.testing.assert_allclose(plan["capacity"], np.array([2000, 1000]) * plan["damper"] * np.sqrt(plan["pressure"][0] / 2000))

    def test_shared_pump_uses_largest_water_demand(self):
        plan = PaperV1RPlant([[0], [1]]).map_intervals([290, 290], [2400, 2400], [280, 280],
                                                      330, [1, 6], [np.inf, np.inf])
        expected = np.clip((1.05 * plan["water_capacity"].max() / WATER_FACTOR) ** 2, 1, 20)
        self.assertAlmostEqual(plan["pump"], expected)
        np.testing.assert_allclose(plan["valve"] * WATER_FACTOR * np.sqrt(plan["pump"]), plan["water_capacity"])

    def test_heating_capacity_and_water_floor_formula(self):
        plant = PaperV1RPlant([[0]])
        heating, cooling = plant.capacities(np.array([290.]), np.array([2400.]), [280], 300)
        c = min(2400, WATER_FACTOR * np.sqrt(20) * (310 - 287) / (308.15 - 287))
        td = min(308.15, 287 + min(1, WATER_FACTOR * np.sqrt(20) / c) * (310 - 287))
        np.testing.assert_allclose(heating, [c * (td - 290) / 1000])
        np.testing.assert_allclose(cooling, [2400 * (290 - 285) / 1000])

    def test_action_indices_pump_and_hot_water_target(self):
        meta, obs = interface_fixture()
        # Shuffle plant positions: an implementation assuming grouped layout fails.
        meta["temp_indices"], meta["pressure_indices"] = [1], [0, 4]
        interface = PaperV1RInterface(meta)
        plan = PaperV1RPlant([[0]]).map_intervals([290], [2400], [280], 330, [4], [np.inf])
        action = interface.encode(plan)
        self.assertEqual(action["continuous_action"].dtype, np.float32)
        self.assertEqual(action["discrete_action"].dtype, np.int32)
        self.assertEqual(action["continuous_action"][1], 1)  # SAT 305
        self.assertAlmostEqual(action["continuous_action"][0], -.8)  # pressure 200 Pa
        self.assertEqual(action["continuous_action"][3], 1)  # water 350 K, not pump
        self.assertGreater(action["discrete_action"][-1], 0)
        self.assertTrue(np.isfinite(action["continuous_action"]).all())

    def test_core_no_fallback_no_get_action_and_fresh_state(self):
        meta, obs = interface_fixture()
        core = PaperV1RControlCore(meta)
        self.assertFalse(hasattr(core, "get_action"))
        for _ in range(3):
            action, diagnostics = core.step(obs, scheduled=True, occupied=True, disturbance_active=True)
            self.assertTrue((np.abs(action["continuous_action"]) <= 1).all())
            self.assertTrue(np.isfinite(diagnostics["current"]).all())
        self.assertEqual(core.adapter.last_fit_command_step, 0)
        self.assertIsNone(PaperV1RControlCore(meta).adapter)


if __name__ == "__main__":
    unittest.main()
