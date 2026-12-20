"""Numerical checks for full and range-restricted correlation outputs."""
import ast
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd


SOURCE = Path(__file__).resolve().parents[1] / 'src/classes/NF.py'


class CorrelationTests(unittest.TestCase):
    def setUp(self):
        self.saved = Mock()
        self.ns = dict(np=np, json=json, logger=logging.getLogger(__name__),
                       hep=SimpleNamespace(style=SimpleNamespace(CMS=None, use=lambda *a: None)),
                       _save_correlation_matrices=self.saved)
        nodes = [node for node in ast.parse(SOURCE.read_text()).body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in ('corr_matrix_nfsample_data', '_pearson_matrix', '_validate_event_weights')]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), self.ns)
        self.variables = ['met', 'pt_2', 'pt_1']
        self.data = pd.DataFrame([
            [1, 40, 40], [2, 300, 300], [3, 80, 90],
            [4, 301, 60], [5, 50, 39], [6, 70, 1000],
        ], columns=self.variables)
        self.sample = np.array([[10, 50, 60], [20, 70, 100], [30, 301, 40],
                                [40, 40, 300], [50, 50, 301]], dtype=float)
        self.ranges = {'pt_1': (40., 300.), 'pt_2': (40., 300.)}

    def calculate(self, directory, **kwargs):
        self.ns['corr_matrix_nfsample_data'](
            self.data, self.sample, self.variables, 'SR', 'srlike', Path(directory), **kwargs)

    def test_same_joint_cuts_keep_boundaries_and_original_full_range(self):
        original_data, original_sample = self.data.copy(), self.sample.copy()
        with TemporaryDirectory() as directory:
            self.calculate(directory, range_limits=self.ranges)
            full, restricted = [call.args for call in self.saved.call_args_list]
            np.testing.assert_array_equal(full[0], self.data.to_numpy())
            np.testing.assert_array_equal(full[1], self.sample)
            np.testing.assert_array_equal(restricted[0], self.data.iloc[:3].to_numpy())
            np.testing.assert_array_equal(restricted[1], self.sample[[0, 1, 3]])
            self.assertEqual(full[5], Path(directory) / 'matrices')
            self.assertEqual(restricted[5], Path(directory) / 'matrices/range_restricted')
            report = json.loads((full[5] / 'range_selection_srlike.json').read_text())
            self.assertEqual(report['data'], dict(total=6, retained=3, removed=3, removed_fraction=0.5))
            self.assertEqual(report['nf_sample'], dict(total=5, retained=3, removed=2, removed_fraction=0.4))
            self.assertEqual(report['ranges']['pt_1'], [40., 300.])
            pearson = self.ns['_pearson_matrix']
            np.testing.assert_allclose(pearson(restricted[0]), np.corrcoef(self.data.iloc[:3], rowvar=False))
            self.assertFalse(np.allclose(pearson(full[0]), pearson(restricted[0])))
        pd.testing.assert_frame_equal(self.data, original_data)
        np.testing.assert_array_equal(self.sample, original_sample)

    def test_full_range_only_call_remains_supported(self):
        with TemporaryDirectory() as directory:
            self.calculate(directory)
            self.saved.assert_called_once()
            self.assertFalse((Path(directory) / 'matrices/range_restricted').exists())

    def test_six_plot_paths_are_distinct_without_footer(self):
        renderer = next(node for node in ast.parse(SOURCE.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == '_save_correlation_matrices')
        self.ns.update(plt=Mock(), sns=Mock(), cfg={'tt': {}})
        exec(compile(ast.Module(body=[renderer], type_ignores=[]), str(SOURCE), 'exec'), self.ns)
        with TemporaryDirectory() as directory:
            self.calculate(directory, range_limits=self.ranges)
            root = Path(directory) / 'matrices'
            paths = [call.args[0] for call in self.ns['plt'].savefig.call_args_list]
            self.assertEqual(set(paths), {
                parent / f'{kind}_srlike.png'
                for parent in (root, root / 'range_restricted')
                for kind in ('corr_true', 'corr_flow', 'diff_matrix')
            })
            self.ns['plt'].figtext.assert_not_called()

    def test_invalid_ranges_and_unavailable_observables_fail_before_saving(self):
        for ranges in ({}, {'pt_tt': (40, 300)}, {'pt_1': (300, 40)}, {'pt_1': (0, np.inf)}):
            with self.subTest(ranges=ranges), TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.calculate(directory, range_limits=ranges)
                self.saved.assert_not_called()

    def test_no_surviving_events_reported_and_correlations_undefined(self):
        with TemporaryDirectory() as directory:
            self.calculate(directory, range_limits={'pt_1': (2000, 3000)})
            restricted = self.saved.call_args_list[1].args
            self.assertEqual(restricted[0].shape, (0, 3))
            self.assertEqual(restricted[1].shape, (0, 3))
            self.assertTrue(np.isnan(self.ns['_pearson_matrix'](restricted[0])).all())
            report = json.loads((Path(directory) / 'matrices/range_selection_srlike.json').read_text())
            self.assertEqual(report['data']['removed_fraction'], 1.0)
            self.assertEqual(report['nf_sample']['removed_fraction'], 1.0)

    def test_constant_observables_and_single_events_are_undefined(self):
        pearson = self.ns['_pearson_matrix']
        with np.errstate(all='raise'):
            self.assertTrue(np.isnan(pearson(np.ones((1, 3)))).all())
            matrix = pearson(np.array([[1., 1., 3.], [2., 1., 4.], [3., 1., 5.]]))
        self.assertTrue(np.isnan(matrix[1]).all())
        self.assertAlmostEqual(matrix[0, 2], 1.)

    def test_weighted_pearson_matches_repeated_events_and_weight_rescaling(self):
        values = self.data.to_numpy()
        weights = np.array([1, 4, 2, 0, 3, 1])
        expected = np.corrcoef(np.repeat(values, weights, axis=0), rowvar=False)
        pearson = self.ns['_pearson_matrix']
        np.testing.assert_allclose(pearson(values, weights), expected)
        np.testing.assert_allclose(pearson(values, weights * 0.001), expected)
        np.testing.assert_allclose(pearson(values, np.ones(len(values))), pearson(values))
        self.assertFalse(np.allclose(expected, pearson(values)))

    def test_weights_follow_range_selection_and_are_reported(self):
        weights = np.array([1., 4., 2., 0., 3., 1.])
        with TemporaryDirectory() as directory:
            self.calculate(directory, range_limits=self.ranges, data_weights=weights)
            full, restricted = self.saved.call_args_list
            np.testing.assert_array_equal(full.kwargs['data_weights'], weights)
            np.testing.assert_array_equal(restricted.kwargs['data_weights'], weights[:3])
            report = json.loads((Path(directory) / 'matrices/range_selection_srlike.json').read_text())
            self.assertEqual(report['data']['total_weight'], 11.)
            self.assertEqual(report['data']['retained_weight'], 7.)
            self.assertAlmostEqual(report['data']['removed_weight_fraction'], 4 / 11)

    def test_invalid_weights_fail_and_zero_weight_samples_are_undefined(self):
        pearson = self.ns['_pearson_matrix']
        values = np.array([[1., 2.], [2., 2.], [4., 2.]])
        for weights in ([1., -1., 1.], [1., np.nan, 1.], [1., np.inf, 1.], [1.], [[1., 1., 1.]]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                pearson(values, weights)
        for weights in ([0., 0., 0.], [0., 1., 0.]):
            self.assertTrue(np.isnan(pearson(values, weights)).all())
        self.assertTrue(np.isnan(pearson(values, [1., 2., 1.])[1]).all())

    def test_renderer_weights_only_reference_correlations(self):
        renderer = next(node for node in ast.parse(SOURCE.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == '_save_correlation_matrices')
        self.ns.update(plt=Mock(), sns=Mock(), cfg={'tt': {}})
        exec(compile(ast.Module(body=[renderer], type_ignores=[]), str(SOURCE), 'exec'), self.ns)
        weights = np.array([1, 4, 2, 0, 3, 1])
        with TemporaryDirectory() as directory:
            self.calculate(directory, data_weights=weights)
        matrices = [call.args[0] for call in self.ns['sns'].heatmap.call_args_list]
        expected = np.corrcoef(np.repeat(self.data.to_numpy(), weights, axis=0), rowvar=False)
        np.testing.assert_allclose(matrices[0], expected)
        np.testing.assert_allclose(matrices[1], np.corrcoef(self.sample, rowvar=False))
        np.testing.assert_allclose(matrices[2], np.abs(matrices[0] - matrices[1]))


if __name__ == '__main__':
    unittest.main()
