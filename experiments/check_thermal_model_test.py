"""Check identification and chronological evaluation without a simulator."""

import unittest

import numpy as np

from experiments.check_thermal_model import fit_predict
from experiments.audit_paper_forecast import target_index,score_arrivals,error_stats


class ThermalModelCheckTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(720, 6))
        self.x[:, 0] = 1
        self.coefficients = np.array([0.01, 0.03, 0.02, 0.04, 0.1, 0.3])
        self.y = self.x @ self.coefficients

    def test_identifies_synthetic_heat_response(self):
        frozen, online, theta, _ = fit_predict(self.x, self.y, 432)
        np.testing.assert_allclose(theta, self.coefficients, atol=0.002)
        self.assertLess(np.abs(frozen - self.y[432:]).mean(), 0.002)
        self.assertLess(np.abs(online - self.y[432:]).mean(), 0.002)
        self.assertGreater(theta[4], 0)

    def test_test_label_cannot_change_its_prediction_or_past(self):
        frozen, online, _, _ = fit_predict(self.x, self.y, 432)
        altered = self.y.copy()
        altered[500] += 10
        changed_frozen, changed_online, _, _ = fit_predict(self.x, altered, 432)
        np.testing.assert_array_equal(frozen, changed_frozen)
        np.testing.assert_array_equal(online[:69], changed_online[:69])
        self.assertFalse(np.array_equal(online[69:], changed_online[69:]))

    def test_first_weather_placeholder_is_not_trained(self):
        reference = fit_predict(self.x, self.y, 432)
        changed_x, changed_y = self.x.copy(), self.y.copy()
        changed_x[0] = 1e9
        changed_y[0] = -1e9
        result = fit_predict(changed_x, changed_y, 432)
        for before, after in zip(reference, result):
            np.testing.assert_array_equal(before, after)


class ForecastAuditTest(unittest.TestCase):
    def test_delayed_sensor_targets_and_no_early_label(self):
        # Issue k=1: x_current=291; Q=2 held for H=2 predicts 295 at y[4].
        errors={'current':np.full((5,1),np.nan),'h2_full':np.full((5,1),np.nan)}
        pending={target_index(1,0):[('current',1,np.array([291.]))],
                 target_index(1,2):[('h2_full',1,np.array([295.]))]}
        score_arrivals(pending,1,np.array([290.]),errors)
        self.assertTrue(np.isnan(errors['current'][1,0]))
        score_arrivals(pending,2,np.array([291.]),errors)
        self.assertEqual(errors['current'][1,0],0)
        self.assertTrue(np.isnan(errors['h2_full'][1,0]))
        score_arrivals(pending,3,np.array([293.]),errors)
        score_arrivals(pending,4,np.array([295.]),errors)
        self.assertEqual(errors['h2_full'][1,0],0)

    def test_error_sides_are_heating_and_cooling_risks(self):
        stats=error_stats([.4,.5,-.1])
        self.assertGreater(stats['heating_risk_positive_q95_q99_k'][0],.4)
        self.assertLess(stats['cooling_risk_negative_q95_q99_k'][0],.11)
        self.assertEqual(stats['zone_steps'],3)

    def test_missing_tail_not_scored_and_missed_label_rejected(self):
        self.assertEqual(error_stats([np.nan])['zone_steps'],0)
        with self.assertRaisesRegex(ValueError,'Missed'):
            score_arrivals({1:[]},2,np.array([0]),{})


if __name__ == "__main__":
    unittest.main()
