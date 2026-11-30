"""Independent formula checks for the v1r numerical foundation, not score tests."""

import unittest
from unittest import mock

import numpy as np

from smart_buildings.baselines.paper_v1r_model import (
    PaperV1RThermalModel, floorplan_prior, GLOBAL_PRIOR, INITIAL_COVARIANCE,
)


class PaperV1RModelTest(unittest.TestCase):
    def make(self):
        return PaperV1RThermalModel(["VAV_1", "VAV_2"], None, [290, 294], 280)

    def test_feature_order_and_units(self):
        model = self.make()
        actual = model.features([291, 295], 280, [2, -3], True, [292, 293])
        np.testing.assert_array_equal(actual, [[-11, 2, 1, 2, 1, 1], [-15, -3, -2, -2, 1, 1]])

    def test_geometry_prior_by_room_number_and_manhattan_exposure(self):
        grid = np.ones((66, 145), int)
        grid[[0, -1], :] = 2
        grid[:, [0, -1]] = 2
        grid[2:42, 2:42] = 0
        grid[2:62, 60:140] = 0
        prior, info = floorplan_prior(["VAV_2", "VAV_1"], grid, 293)
        self.assertEqual(info["room_cells"], [4800, 1600])
        self.assertEqual(info["exterior_cells"], [80, 79])
        np.testing.assert_allclose(prior[:, 1], [.35 * 1000 / 4800, .35 * 1000 / 1600])
        np.testing.assert_allclose(prior[:, 0], [1.1 * 80 / 4800, .05])

    def test_small_room_and_unmatched_number_fallback(self):
        grid = np.ones((9, 9), int)
        grid[2:7, 2:7] = 0
        prior, info = floorplan_prior(["VAV_1"], grid, 278)
        np.testing.assert_array_equal(prior[0], GLOBAL_PRIOR)
        self.assertEqual(info["small_room_fallback"], [True])
        prior, info = floorplan_prior(["VAV_1", "VAV_2"], grid, 278)
        np.testing.assert_array_equal(prior, np.tile(GLOBAL_PRIOR, (2, 1)))
        self.assertEqual(info["reason"], "unmatched_room_number")

    def test_non_2d_and_missing_scipy_fallback(self):
        for grid in (None, np.zeros((2, 3, 4))):
            prior, info = floorplan_prior(["VAV_1"], grid, 278)
            np.testing.assert_array_equal(prior[0], GLOBAL_PRIOR)
            self.assertEqual(info["mode"], "global")
        with mock.patch.dict("sys.modules", {"scipy": None}):
            _, info = floorplan_prior(["VAV_1"], np.zeros((10, 10)), 278)
            self.assertEqual(info["reason"], "scipy_unavailable")

    def test_rls_matches_independent_one_zone_calculation(self):
        model = self.make()
        phi = model.features([290, 294], 280, [1, -1], False)
        old = model.theta.copy()
        x, p = phi[0], INITIAL_COVARIANCE.copy()
        error = .2
        delta = np.einsum("ij,ij->i", old, phi) + error
        gain = p @ x / (.9995 + x @ p @ x)
        expected = old[0] + gain * error
        expected[:4] = np.clip(expected[:4], [0, .002, 0, 0], [.05, .5, .8, .3])
        model.fit_transition(phi, delta, True)
        np.testing.assert_allclose(model.theta[0], expected)
        np.testing.assert_allclose(model.cov[0], (p - np.outer(gain, p @ x)) / .9995)
        self.assertAlmostEqual(model.disturbance[0], .2 / 7.28)

    def test_skip_nonfinite_and_three_kelvin_transition(self):
        model = self.make()
        before = model.theta.copy()
        phi = np.ones((2, 6))
        for delta in ([3, -3], [np.nan, np.inf]):
            self.assertFalse(model.fit_transition(phi, delta, True).any())
        np.testing.assert_array_equal(model.theta, before)
        np.testing.assert_array_equal(model.accepted_updates, [0, 0])

    def test_signed_disturbance_off_and_residual_clip(self):
        model = self.make()
        phi = np.zeros((2, 6))
        model.fit_transition(phi, [2, -2], True)
        np.testing.assert_allclose(model.disturbance, [.5 / 7.28, -.5 / 7.28])
        model.fit_transition(phi, [0, 0], False)
        np.testing.assert_array_equal(model.disturbance, [0, 0])

    def test_covariance_trace_projection_and_physical_bounds(self):
        model = self.make()
        model.cov[:] = np.eye(6)
        model.theta[:, :4] = [-1, -1, 2, 2]
        model.fit_transition(np.zeros((2, 6)), [0, 0], False)
        np.testing.assert_allclose(model.theta[:, :4], [[0, .002, .8, .3]] * 2)
        np.testing.assert_allclose(np.trace(model.cov, axis1=1, axis2=2), [1, 1])

    def test_rollout_updates_mass_without_mutating_model(self):
        model = self.make()
        model.theta[:] = 0
        model.theta[:, 5] = 1
        theta, cov, mass = model.theta.copy(), model.cov.copy(), model.mass.copy()
        temp, slab = model.rollout([290, 294], [290, 294], 280, 0, False, 2)
        np.testing.assert_allclose(temp, [292, 296])
        np.testing.assert_allclose(slab, mass + 1 / 24 + (2 - 1 / 24) / 24)
        np.testing.assert_array_equal(model.mass, mass)
        np.testing.assert_array_equal(model.theta, theta)
        np.testing.assert_array_equal(model.cov, cov)


if __name__ == "__main__":
    unittest.main()
