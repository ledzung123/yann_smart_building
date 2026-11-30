"""Calendar, preconditioning and final-command learning regression tests."""
import unittest
import json
from pathlib import Path
from unittest import mock
import numpy as np

from smart_buildings.baselines.paper_v1r_control_test import interface_fixture
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy, PaperV1RSchedule
from experiments.screen_adaptive_mpc import check_validation


def fixture(day=0, hour=10, occupants=10, temperature=295., outside=290., normalization=0.):
    meta, obs = interface_fixture()
    meta.update(morning_start_hour=9, evening_start_hour=19)
    meta["occupancy_normalization_constant"] = normalization
    meta["observation_field_names"] += ["hod_cos_000", "hod_sin_000", "dow_cos_000", "dow_sin_000", "num_occupants"]
    obs = np.r_[obs, np.cos(hour * np.pi / 12), np.sin(hour * np.pi / 12),
                np.cos(day * 2 * np.pi / 7), np.sin(day * 2 * np.pi / 7),
                (occupants - normalization) / (normalization + 1)]
    obs[0], obs[2] = temperature, outside
    return meta, obs.astype(np.float32)


class PaperV1RPolicyTest(unittest.TestCase):
    def test_optimal_start_matches_scalar_lead_response(self):
        # Frozen model x_next=x+0.1Q: only n-2 steps contribute to
        # unit response. 6 steps is too late, 8 leaves enough capacity.
        from smart_buildings.baselines.paper_v1r_control import PaperV1RLagAdapter
        from smart_buildings.baselines.paper_v1r_model import PaperV1RThermalModel
        for temp, expected_heat, expected_cool in ((290., True, False), (301., False, True)):
            meta, _ = fixture()
            policy = PaperV1RPolicy(meta)
            model = PaperV1RThermalModel(["VAV_1"], None, [temp], 290.)
            model.theta[:] = 0
            model.theta[:, 1] = .1
            policy.core.adapter = PaperV1RLagAdapter(model)
            context = {"current": np.array([temp]), "planning_mass": np.array([temp]),
                       "state": {"outside": np.array([290.])},
                       "heating_capacity_kw": np.array([10.]), "cooling_capacity_kw": np.array([10.])}
            heat, cool = policy.optimal_start(context, {"occupied": False, "until_start": 6})
            self.assertEqual((bool(heat[0]), bool(cool[0])), (expected_heat, expected_cool))
            policy.decisions = 3
            heat, cool = policy.optimal_start(context, {"occupied": False, "until_start": 8})
            self.assertFalse(heat[0] or cool[0])

    def test_flush_rejects_insufficient_margin_cold_zone_late_window_and_presence(self):
        for hour, occupants, temp, outside in ((8, 0, 295.5, 293.), (8, 0, 294.5, 289.),
                                               (5, 0, 295.5, 289.), (8, 1, 295.5, 289.)):
            meta, obs = fixture(0, hour, occupants, temp, outside)
            policy = PaperV1RPolicy(meta)
            policy.schedule.day = 0
            policy.schedule.cooling_yesterday = True
            policy.optimal_start = lambda context, clock: (np.array([False]), np.array([False]))
            policy.get_action(obs)
            self.assertEqual(policy.stats["flush_ahu_steps"], 0)

    def test_raw_occupancy_default_and_explicit_normalization(self):
        for normalization in (0., 125.):
            for count in (0., 1., 12.):
                meta, obs = fixture(6, 6, count, normalization=normalization)
                if normalization == 0:
                    del meta["occupancy_normalization_constant"]
                clock = PaperV1RSchedule(meta).read(obs)
                self.assertEqual(clock["occupied"], count > 0)
                self.assertAlmostEqual(clock["observed_occupants"], count, places=4)

    def test_clock_and_empty_float32_occupancy(self):
        meta, obs = fixture(6, 6, 0)
        clock = PaperV1RSchedule(meta).read(obs)
        self.assertEqual((clock["day"], clock["hour"], clock["until_start"]), (6, 6, 324))
        self.assertFalse(clock["occupied"])

    def test_holiday_resets_daily_and_arrival_overrides(self):
        meta, obs = fixture(0, 10, 0)
        schedule = PaperV1RSchedule(meta)
        self.assertFalse(schedule.read(obs)["occupied"])
        self.assertTrue(schedule.holiday)
        self.assertTrue(schedule.read(fixture(0, 11, 1)[1])["occupied"])
        self.assertTrue(schedule.read(fixture(1, 9, 0)[1])["occupied"])
        self.assertFalse(schedule.holiday)

    def test_early_departure_and_weekend_presence(self):
        meta, obs = fixture(0, 13, 0)
        self.assertFalse(PaperV1RSchedule(meta).read(obs)["occupied"])
        meta, obs = fixture(5, 13, 2)
        self.assertTrue(PaperV1RSchedule(meta).read(obs)["occupied"])

    def test_trim_overrides_presence_and_commits_zero_flow(self):
        for hour in (19 - 1 / 12, 19):
            meta, obs = fixture(0, hour, 10, 290.)
            policy = PaperV1RPolicy(meta)
            action = policy.get_action(obs)
            np.testing.assert_array_equal(action["discrete_action"], [0, 0])
            np.testing.assert_array_equal(policy.core.adapter.last_command["capacity"], [0])
            self.assertEqual(policy.stats["evening_trim_steps"], 1)
        self.assertFalse(PaperV1RSchedule(meta).read(fixture(0, 19 + 1 / 12, 10)[1])["trim"])

    def test_calendar_yesterday_is_not_last_occupied_day(self):
        meta, obs = fixture(4, 18, 1)
        schedule = PaperV1RSchedule(meta)
        schedule.read(obs)
        schedule.cooling_steps = 12
        schedule.read(fixture(5, 0, 0)[1])
        self.assertTrue(schedule.cooling_yesterday)
        schedule.read(fixture(6, 0, 0)[1])
        self.assertFalse(schedule.cooling_yesterday)

    def test_flush_commits_actual_mixed_air_and_closed_valve(self):
        meta, obs = fixture(0, 8, 0, 295.5, 289.)
        policy = PaperV1RPolicy(meta)
        policy.schedule.day = 0
        policy.schedule.cooling_yesterday = True
        # Isolate flush gate from optimal-start demand.
        policy.optimal_start = lambda context, clock: (np.array([False]), np.array([False]))
        action = policy.get_action(obs)
        self.assertEqual(policy.stats["flush_ahu_steps"], 1)
        self.assertEqual(action["continuous_action"][6], -1)
        command = policy.core.adapter.last_command
        np.testing.assert_allclose(command["discharge"], [289.])
        self.assertGreater(command["capacity"][0], 0)

    def test_flush_integrates_with_real_optimal_start_and_lag_update(self):
        meta, obs = fixture(0, 8, 0, 295.5, 289.)
        policy = PaperV1RPolicy(meta)
        policy.schedule.day = 0
        policy.schedule.cooling_yesterday = True
        # No planner monkeypatch: forecast should leave the AHU off, allowing
        # flush to replace its command record. Feed the next two observations
        # to ensure that record becomes the actual delayed RLS feature.
        policy.get_action(obs)
        self.assertEqual(policy.stats["flush_ahu_steps"], 1)
        c = policy.core.adapter.last_command["capacity"].copy()
        policy.get_action(obs)
        np.testing.assert_allclose(policy.core.adapter.pending[0][:, 1], c * (289 - 295.5) / 1000)
        policy.get_action(obs)
        self.assertEqual(policy.core.adapter.last_fit_command_step, 0)
        self.assertEqual(policy.core.adapter.model.accepted_updates[0], 1)

    def test_optimal_start_full_heat_and_near_start_regular_control(self):
        meta, obs = fixture(0, 8, 0, 280., 260.)
        policy = PaperV1RPolicy(meta)
        policy.get_action(obs)
        self.assertEqual(policy.last_diagnostics["preheat_zones"], 1)
        self.assertEqual(policy.stats["optimal_start_steps"], 1)
        self.assertTrue(policy.core.adapter.last_command["capacity"][0] > 0)
        meta, obs = fixture(0, 9 - 1 / 12, 0, 290., 280.)
        policy = PaperV1RPolicy(meta)
        policy.get_action(obs)
        self.assertEqual(policy.last_diagnostics["preheat_zones"], 0)
        self.assertTrue(policy.core.adapter.last_command["capacity"][0] > 0)


class PaperV1RValidationGateTest(unittest.TestCase):
    plan = {"validation": {"first_gate": ["building_train_7/fairbanks_7"], "steps": 2016,
                           "confirmation_scenarios": ["building_train_4/fairbanks_4"]}}

    def check_gate(self, **kwargs):
        args = dict(stage="validation", scenario="building_train_7/fairbanks_7", steps=2016,
                    variant="paper_v1r", baseline_only=False, baseline_dir=Path("cache"), plan=self.plan)
        args.update(kwargs)
        return check_validation(**args)

    def test_rejects_wrong_case_horizon_missing_cache_and_early_confirmation(self):
        for kwargs in ({"scenario": "building_train_4/fairbanks_4"}, {"steps": 720},
                       {"baseline_dir": None}, {"baseline_only": True}, {"stage": "confirmation"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.check_gate(**kwargs)

    def test_rejects_incomplete_development(self):
        with mock.patch.object(Path, "read_text", return_value="{}"), self.assertRaisesRegex(
                ValueError, "development gates"):
            self.check_gate()

    def test_rejects_changed_candidate(self):
        report = {"status": "complete", "gate_passed": True, "source_hashes_match": True,
                  "candidate_unchanged_since_step5": True}
        protocol = {"source_hashes": {"smart_buildings/baselines/paper_v1r_model.py": "before"}}
        with mock.patch.object(Path, "read_text", side_effect=[json.dumps(report), json.dumps(report),
                json.dumps(protocol)]), mock.patch("experiments.screen_adaptive_mpc.digest", return_value="after"), \
                self.assertRaisesRegex(ValueError, "frozen candidate changed"):
            self.check_gate()

    def test_accepts_only_completed_gates_and_same_candidate(self):
        report = {"status": "complete", "gate_passed": True, "source_hashes_match": True,
                  "candidate_unchanged_since_step5": True}
        protocol = {"source_hashes": {f"smart_buildings/baselines/paper_v1r_{name}.py": "frozen"
                                      for name in ("model", "control", "policy")}}
        with mock.patch.object(Path, "read_text", side_effect=[json.dumps(report)] * 2 +
                [json.dumps(protocol)] * 4), mock.patch("experiments.screen_adaptive_mpc.digest", return_value="frozen"):
            self.assertEqual(len(self.check_gate()), 6)

    def test_confirmation_blocks_failed_or_unreviewed_validation(self):
        dev = {"status": "complete", "gate_passed": True, "source_hashes_match": True,
               "candidate_unchanged_since_step5": True}
        for validation in ({**dev, "gate_passed": False}, {**dev, "decision": "diagnose"}):
            with mock.patch.object(Path, "read_text", side_effect=[json.dumps(dev), json.dumps(dev),
                    json.dumps(validation)]), mock.patch("experiments.screen_adaptive_mpc.digest", return_value="frozen"), \
                    self.assertRaises(ValueError):
                self.check_gate(stage="confirmation", scenario="building_train_4/fairbanks_4")

    def test_confirmation_requires_same_candidate_across_all_six_cases(self):
        report = {"status": "complete", "gate_passed": True, "source_hashes_match": True,
                  "candidate_unchanged_since_step5": True, "decision": "proceed_to_frozen_building4_confirmation"}
        protocol = {"source_hashes": {f"smart_buildings/baselines/paper_v1r_{name}.py": "frozen"
                                      for name in ("model", "control", "policy")}}
        with mock.patch.object(Path, "read_text", side_effect=[json.dumps(report)] * 3 +
                [json.dumps(protocol)] * 6), mock.patch("experiments.screen_adaptive_mpc.digest", return_value="frozen"):
            self.assertEqual(len(self.check_gate(stage="confirmation", scenario="building_train_4/fairbanks_4")), 9)


if __name__ == "__main__":
    unittest.main()
