"""Checks for the retained controller registry and standalone runtime."""
import ast
import inspect
import unittest
from unittest import mock

from smart_buildings.baselines import transfer_policy as policy


class TransferPolicyTest(unittest.TestCase):
    def test_retained_methods_and_default(self):
        self.assertEqual(set(policy.METHODS), {
            'thermal_interval_tuned', 'dual_hysteresis', 'hourly_heatlearn',
            'joint_economizer', 'demand', 'arbitration', 'native_flow'})
        self.assertEqual(policy.TransferPolicy.METHOD, 'joint_economizer')

    def test_registry_exports_match(self):
        self.assertEqual(set(policy.METHOD_POLICIES), set(policy.METHODS))
        for method, cls in policy.METHOD_POLICIES.items():
            self.assertEqual(cls.METHOD, method)
            self.assertTrue(callable(policy._controller_class(method)))

    def test_metadata_copy_is_independent(self):
        info = policy.method_info('demand')
        info['source'] = 'changed'
        self.assertNotEqual(policy.method_info('demand')['source'], 'changed')

    def test_reject_unknown_method_and_invalid_water_ablation(self):
        with self.assertRaisesRegex(ValueError, 'Unknown method'):
            policy.TransferPolicy({}, method='missing')
        with self.assertRaisesRegex(ValueError, 'only the Demand'):
            policy.TransferPolicy({}, method='native_flow', water350=True)

    def test_registry_does_not_load_notebooks(self):
        with mock.patch('pathlib.Path.read_text', side_effect=AssertionError('file read')), \
             mock.patch('pathlib.Path.read_bytes', side_effect=AssertionError('file read')):
            for method in policy.METHODS:
                self.assertTrue(callable(policy._controller_class(method)))
        tree = ast.parse(inspect.getsource(policy))
        dynamic = [n.func.id for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {'exec', 'eval', 'compile'}]
        self.assertEqual(dynamic, [])


if __name__ == '__main__':
    unittest.main()
