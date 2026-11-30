"""SAT refinement retains fallback, physical constraints and final-command fit."""
import unittest
import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RPlant, WATER_FACTOR
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.baselines.paper_v1r_policy_test import fixture
from smart_buildings.baselines.paper_v1r_sat_refined import (
    EXTRA_SATS, RefinedSATPlant, PaperV1RRefinedSATPolicy, violations)
from experiments.screen_adaptive_mpc import check_validation


class RefinedSATTest(unittest.TestCase):
    def test_extra_candidates_cover_half_kelvin_without_duplicates(self):
        self.assertEqual(len(EXTRA_SATS), 12)
        self.assertEqual(len(set(EXTRA_SATS)), 12)
        self.assertTrue(all(285 < x < 293 for x in EXTRA_SATS))

    def test_off_and_heating_actions_exactly_match_original(self):
        for lo, hi in (([-np.inf]*2, [np.inf]*2), ([2., 1.], [4., 3.])):
            args = ([295., 296.], [1200., 1500.], [280.], 350., lo, hi)
            original = PaperV1RPlant([[0, 1]]).map_intervals(*args)
            plant = RefinedSATPlant([[0, 1]])
            refined = plant.map_intervals(*args)
            for key in original:
                np.testing.assert_array_equal(original[key], refined[key])
            self.assertEqual(plant.extra_evaluations, 0)

    def test_random_groups_do_not_increase_surrogate_or_interval_violations(self):
        rng = np.random.default_rng(612)
        changed = 0
        for _ in range(100):
            n = 6
            temp = rng.uniform(295, 301, n)
            full = rng.uniform(500, 2500, n)
            outside = rng.uniform(278, 310, 2)
            lo = rng.uniform(-8, 2, n)
            hi = lo + rng.uniform(.2, 5, n)
            hi[0], lo[0] = -2., -4.
            groups = [[0, 1, 2], [3, 4, 5]]
            args = (temp, full, outside, 350., lo, hi)
            base = PaperV1RPlant(groups).map_intervals(*args)
            plant = RefinedSATPlant(groups)
            new = plant.map_intervals(*args)
            changed += plant.changed_groups
            for i, idx in enumerate(plant.members):
                if not base['running'][i]:
                    continue
                item = plant._group(temp[idx], full[idx], outside[i], 350., lo[idx], hi[idx], new['sat'][i], new['recirc'][i])
                self.assertLessEqual(item['cost'], min(base['candidate_costs'][i]) + 1e-7)
                self.assertTrue(285 <= new['sat'][i] <= 293 if np.any(hi[idx] < 0) else new['sat'][i] == 305)
            for before, after in zip(violations(base['heat_kw'], lo, hi), violations(new['heat_kw'], lo, hi)):
                self.assertTrue(np.all(after <= before + 1.01e-8))
            np.testing.assert_allclose(new['heat_kw'], new['capacity'] * (new['discharge'] - temp) / 1000)
            np.testing.assert_allclose(new['water_capacity'], new['valve'] * WATER_FACTOR * np.sqrt(new['pump']))
            self.assertTrue(np.all((new['damper'] >= 0) & (new['damper'] <= 1)))
        self.assertGreater(changed, 0)

    def test_policy_keeps_heat_interval_and_commits_final_command(self):
        meta, obs = fixture(temperature=296.8, outside=303.)
        base, candidate = PaperV1RPolicy(meta), PaperV1RRefinedSATPolicy(meta)
        a = base.core.prepare(obs, scheduled=True, occupied=True, disturbance_active=True)
        b = candidate.core.prepare(obs, scheduled=True, occupied=True, disturbance_active=True)
        for key in ('lo_kw', 'hi_kw', 'current', 'planning_mass'):
            np.testing.assert_array_equal(a[key], b[key])
        # Fresh instance: calendar overrides still commit the FINAL zero command.
        meta, obs = fixture(hour=19-1/12, temperature=299., outside=303.)
        policy = PaperV1RRefinedSATPolicy(meta)
        action = policy.get_action(obs)
        np.testing.assert_array_equal(action['discrete_action'], [0, 0])
        np.testing.assert_array_equal(policy.core.adapter.last_command['capacity'], [0])

    def test_no_validation_before_development_review(self):
        for stage, steps in [('validation',720), ('development',2016)]:
            with self.assertRaises(ValueError):
                check_validation(stage, 'building_train_1/phoenix_5', steps,
                                 'paper_v1r_sat_refined', False, None, {})


if __name__ == '__main__':
    unittest.main()
