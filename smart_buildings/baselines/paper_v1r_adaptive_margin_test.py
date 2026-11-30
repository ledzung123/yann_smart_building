"""Causal calibration, final-command forecasting and frozen fallback checks."""
import unittest
import numpy as np

from smart_buildings.baselines.paper_v1r_adaptive_margin import (
    CoolingMargin, PaperV1RAdaptiveMarginPolicy, PARAMETERS)
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.baselines.paper_v1r_policy_test import fixture
from experiments.screen_adaptive_mpc import check_validation


class AdaptiveMarginTest(unittest.TestCase):
    def test_minimum_samples_sign_rate_floor_and_recovery(self):
        c = CoolingMargin(2)
        for _ in range(59):
            c.observe(np.array([.1, -.4]), np.array([True, True]))
        np.testing.assert_array_equal(c.update(np.array([295., 295.]), 299.), [.260, .260])
        c.observe(np.array([.1, -.4]), np.array([True, True]))
        np.testing.assert_allclose(c.update(np.array([295., 295.]), 299.), [.258, .260])
        for _ in range(100):
            c.update(np.array([295., 295.]), 299.)
        np.testing.assert_allclose(c.margin, [.16, .260])
        np.testing.assert_allclose(c.update(np.array([300., 295.]), 299.), [.260, .260])
        self.assertEqual(c.hold[0], PARAMETERS['recovery_steps'] - 1)

    def test_startup_matches_frozen_policy_and_uses_delayed_labels(self):
        meta, obs = fixture(temperature=299., outside=303.)
        base, candidate = PaperV1RPolicy(meta), PaperV1RAdaptiveMarginPolicy(meta)
        for k in range(8):
            a, b = base.get_action(obs), candidate.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            self.assertTrue(all(item[0] > k for item in candidate.core.pending))
            self.assertEqual(len(candidate.core.pending), min(k + 1, 3))
            if k < 3:
                self.assertEqual(candidate.core.labels, 0)
        self.assertGreater(candidate.core.labels, 0)

    def test_forecast_is_copied_and_final_trim_not_used_as_cooling_label(self):
        meta, obs = fixture(hour=19 - 1/12, temperature=299., outside=303.)
        policy = PaperV1RAdaptiveMarginPolicy(meta)
        policy.get_action(obs)
        target, prediction, eligible = policy.core.pending[0]
        self.assertEqual(target, 3)
        self.assertFalse(eligible.any())
        saved = prediction.copy()
        policy.core.adapter.model.theta[:] = 0
        np.testing.assert_array_equal(prediction, saved)
        np.testing.assert_array_equal(policy.core.adapter.last_command['capacity'], 0)

    def test_heating_bound_preserved_when_cooling_margin_changes(self):
        meta, obs = fixture(temperature=296.5, outside=303.)
        base, candidate = PaperV1RPolicy(meta), PaperV1RAdaptiveMarginPolicy(meta)
        for _ in range(60):
            candidate.core.calibrator.observe(np.array([.1]), np.array([True]))
        kwargs = dict(scheduled=True, occupied=True, disturbance_active=True)
        a, b = base.core.prepare(obs, **kwargs), candidate.core.prepare(obs, **kwargs)
        np.testing.assert_array_equal(a['lo_kw'], b['lo_kw'])
        self.assertTrue(np.all(b['hi_kw'] >= a['hi_kw']))
        self.assertLess(candidate.core.last_margin[0], .260)

    def test_validation_and_long_runs_blocked_until_review(self):
        for stage, steps in [('validation', 720), ('development', 2016)]:
            with self.assertRaises(ValueError):
                check_validation(stage, 'building_train_1/phoenix_5', steps,
                    'paper_v1r_adaptive_margin', False, None, {})


if __name__ == '__main__':
    unittest.main()
