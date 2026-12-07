"""Registry/isolation tests for the consolidated17-method module."""
import unittest
import ast
import inspect
from unittest import mock
from smart_buildings.baselines import transfer_policy as p


class ConsolidatedPolicyTest(unittest.TestCase):
    def test_method_counts(self):
        self.assertEqual(sum(x['kind']=='submitted' for x in p.METHODS.values()),15)
        self.assertEqual(sum(x['kind']=='failed' for x in p.METHODS.values()),2)

    def test_default_is_final(self):
        self.assertEqual(p.TransferPolicy.METHOD,'joint_economizer')

    def test_unknown_method(self):
        with self.assertRaisesRegex(ValueError,'Unknown method'):
            p.method_info('not_a_policy')

    def test_every_class_loads(self):
        for method in p.METHODS:
            self.assertTrue(callable(p._controller_class(method)))

    def test_namespace_isolation(self):
        base=p._controller_class('thermal_interval')
        tuned=p._controller_class('thermal_interval_tuned')
        self.assertIsNot(base,tuned)
        self.assertIn('_build_thermal_interval.',base.__qualname__)
        self.assertIn('_build_thermal_interval_tuned.',tuned.__qualname__)

    def test_registry_factory_names(self):
        self.assertEqual(set(p.METHOD_POLICIES),set(p.METHODS))
        for method,cls in p.METHOD_POLICIES.items():
            self.assertEqual(cls.METHOD,method)

    def test_info_does_not_expose_mutable_cells(self):
        info=p.method_info('thermal_interval')
        self.assertNotIn('cells',info)
        info['source']='changed'
        self.assertNotEqual(p.method_info('thermal_interval')['source'],'changed')

    def test_runtime_needs_no_notebook_reads(self):
        with mock.patch('pathlib.Path.read_text',side_effect=AssertionError('Runtime file read')), \
             mock.patch('pathlib.Path.read_bytes',side_effect=AssertionError('Runtime file read')):
            for method in p.METHODS:
                self.assertTrue(callable(p._controller_class(method)))

    def test_direct_python_no_dynamic_execution(self):
        tree=ast.parse(inspect.getsource(p))
        calls=[n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        self.assertFalse(set(calls)&{'exec','eval','compile','type'})
        self.assertFalse(hasattr(p,'_CODE'))
        self.assertIs(p.METHOD_POLICIES['joint_economizer'],p.JointEconomizerPolicy)


if __name__=='__main__':unittest.main()
