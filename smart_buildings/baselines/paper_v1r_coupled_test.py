"""Physics and integration checks for the one-pass experimental extension."""
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

from smart_buildings.baselines.paper_v1r_model import PaperV1RThermalModel
from smart_buildings.baselines.paper_v1r_control import heat_interval
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.baselines.paper_v1r_policy_test import fixture
from smart_buildings.baselines.paper_v1r_coupled import corrected_interval, PaperV1RCoupledPolicy
from experiments.screen_adaptive_mpc import check_validation
from smart_buildings.baselines.paper_v1r_conditional import conditional_interval, PaperV1RConditionalPolicy


def context_fixture():
    model = PaperV1RThermalModel(['VAV_1', 'VAV_2'], None, [294., 295.], 280.)
    model.theta[:] = 0
    model.theta[:, 1] = [.1, .2]
    model.theta[:, 3] = [.1, .2]
    context = {'current': np.array([294., 295.]), 'planning_mass': np.array([294., 295.]),
               'state': {'outside': np.array([280.])}, 'scheduled': True,
               'heating_capacity_kw': np.full(2, 50.), 'cooling_capacity_kw': np.full(2, 50.)}
    return model, context


class CoupledPolicyTest(unittest.TestCase):
    def test_error_matches_full_rollout_with_unequal_heating_and_cooling(self):
        model, ctx = context_fixture()
        model.disturbance[:] = [.02, -.03]
        for q in (np.zeros(2), np.full(2, 5.), np.array([10., -8.])):
            lo, hi, error = corrected_interval(model, ctx, 294., 297., q)
            free, _ = model.rollout(ctx['current'], ctx['planning_mass'], 280., 0., True, 2)
            unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], 280., 1., True, 2)
            exact, _ = model.rollout(ctx['current'], ctx['planning_mass'], 280., q, True, 2)
            np.testing.assert_allclose(free+(unit-free)*q+error, exact, atol=1e-10)
            np.testing.assert_allclose(free+2*model.disturbance+error+(unit-free)*lo, 294.283)
            np.testing.assert_allclose(free+2*model.disturbance+error+(unit-free)*hi, 296.740)

    def test_no_coupling_is_original_interval(self):
        model, ctx = context_fixture()
        model.theta[:, 3] = 0
        expected = heat_interval(model, ctx['current'], ctx['planning_mass'], 280., 294., 297.,
                                 ctx['heating_capacity_kw'], ctx['cooling_capacity_kw'], True)
        lo, hi, error = corrected_interval(model, ctx, 294., 297., [20., -10.])
        np.testing.assert_array_equal(error, 0)
        np.testing.assert_array_equal(lo, expected[0])
        np.testing.assert_array_equal(hi, expected[1])

    def test_saturated_bounds_are_recomputed_and_stay_feasible(self):
        model, ctx = context_fixture()
        ctx['current'][:] = [280., 310.]
        ctx['heating_capacity_kw'][:] = 2.
        ctx['cooling_capacity_kw'][:] = 3.
        lo, hi, _ = corrected_interval(model, ctx, 294., 297., [2., -3.])
        self.assertTrue(np.all(lo >= -3) and np.all(hi <= 2) and np.all(lo <= hi))
        np.testing.assert_array_equal(lo, [2., -3.])

    def test_single_zone_schedule_overrides_and_commit_remain_original(self):
        for day, hour, people, temp, outside in ((0,10,10,292.,280.), (6,6,0,295.,290.),
                (0,8,0,295.5,289.), (0,19,10,292.,280.)):
            meta, obs = fixture(day,hour,people,temp,outside)
            original, coupled = PaperV1RPolicy(meta), PaperV1RCoupledPolicy(meta)
            for policy in (original, coupled):
                policy.schedule.day = day
                policy.schedule.cooling_yesterday = True
            for _ in range(3):
                expected, actual = original.get_action(obs), coupled.get_action(obs)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
                for key in ('capacity','discharge'):
                    np.testing.assert_array_equal(coupled.core.adapter.last_command[key],
                                                  original.core.adapter.last_command[key])
                np.testing.assert_array_equal(original.core.adapter.model.theta,coupled.core.adapter.model.theta)

    def test_extension_cannot_enter_validation_before_development_review(self):
        with self.assertRaisesRegex(ValueError, 'development'):
            check_validation('validation','building_train_7/phoenix_3',2016,
                             'paper_v1r_coupled',False,None,{})


class ConditionalPolicyTest(unittest.TestCase):
    def test_validation_requires_fixed_case_horizon_and_baseline(self):
        for stage,scenario,steps,baseline in (
                ('confirmation','building_train_7/fairbanks_7',2016,Path('.')),
                ('validation','building_train_4/fairbanks_4',2016,Path('.')),
                ('validation','building_train_7/fairbanks_7',720,Path('.')),
                ('validation','building_train_7/fairbanks_7',2016,Path('.'))):
            with self.assertRaises(ValueError):
                check_validation(stage,scenario,steps,'paper_v1r_conditional',False,baseline,{})

    def test_validation_pins_controller_and_blocks_hot_before_cold(self):
        from experiments.screen_adaptive_mpc import ROOT
        base=ROOT/'results/paper_v1r/step7_validation_building7'
        guards=check_validation('validation','building_train_7/fairbanks_7',2016,
                                'paper_v1r_conditional',False,base/'fairbanks_7',{})
        self.assertIn('smart_buildings/baselines/paper_v1r_conditional.py',guards)
        with mock.patch('experiments.screen_adaptive_mpc.digest',return_value='changed'):
            with self.assertRaisesRegex(ValueError,'candidate changed'):
                check_validation('validation','building_train_7/fairbanks_7',2016,
                                 'paper_v1r_conditional',False,base/'fairbanks_7',{})
        original_read=Path.read_text
        def read_without_cold_approval(path,*args,**kwargs):
            if path.name=='decision.json':
                return '{"gate_passed": false}'
            return original_read(path,*args,**kwargs)
        with mock.patch.object(Path,'read_text',autospec=True,side_effect=read_without_cold_approval):
            with self.assertRaisesRegex(ValueError,'cold case must improve'):
                check_validation('validation','building_train_7/phoenix_3',2016,
                                 'paper_v1r_conditional',False,base/'phoenix_3',{})

    def test_safe_prediction_leaves_original_bounds_exactly_unchanged(self):
        model, ctx = context_fixture()
        ctx.update(lo_kw=np.array([-5., -5.]), hi_kw=np.array([5., 5.]))
        lo, hi, risk = conditional_interval(model, ctx, 294., 297., [0., 0.])
        np.testing.assert_array_equal(lo, ctx['lo_kw'])
        np.testing.assert_array_equal(hi, ctx['hi_kw'])
        self.assertFalse(risk.any())

    def test_repairs_only_heating_risk_without_refilling_margin(self):
        model, ctx = context_fixture()
        ctx['current'][:] = [293., 295.]
        ctx.update(lo_kw=np.zeros(2), hi_kw=np.full(2, 50.))
        lo, hi, risk = conditional_interval(model, ctx, 294., 297., [0., 0.])
        padded_lo, _, _ = corrected_interval(model, ctx, 294., 297., [0., 0.])
        self.assertTrue(risk[0] and not risk[1])
        self.assertGreater(lo[0], 0.)
        self.assertLess(lo[0], padded_lo[0])
        self.assertEqual(lo[1], 0.)
        np.testing.assert_array_equal(hi, ctx['hi_kw'])

    def test_cooling_risk_and_saturation_remain_feasible(self):
        model, ctx = context_fixture()
        ctx['current'][:] = [310., 295.]
        ctx.update(lo_kw=np.full(2, -50.), hi_kw=np.zeros(2))
        ctx['cooling_capacity_kw'][:] = 2.
        ctx['lo_kw'][:] = -2.
        lo, hi, risk = conditional_interval(model, ctx, 294., 297., [0., 0.])
        self.assertTrue(risk[0])
        self.assertEqual(hi[0], -2.)
        self.assertTrue(np.all(lo <= hi) and np.all(lo >= -2.))

    def test_safe_occupied_and_calendar_overrides_match_reference(self):
        for day,hour,people,temp,outside in ((0,10,10,295.,295.),(6,6,0,295.,290.),
                (0,8,0,295.5,289.),(0,19,10,292.,280.)):
            meta,obs=fixture(day,hour,people,temp,outside)
            original,conditional=PaperV1RPolicy(meta),PaperV1RConditionalPolicy(meta)
            for policy in (original,conditional):
                policy.schedule.day=day
                policy.schedule.cooling_yesterday=True
            expected,actual=original.get_action(obs),conditional.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(expected[key],actual[key])
            for key in ('capacity','discharge'):
                np.testing.assert_array_equal(original.core.adapter.last_command[key],
                                              conditional.core.adapter.last_command[key])


if __name__ == '__main__':
    unittest.main()
