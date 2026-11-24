"""Run with: python -m unittest discover -s DNN_tt/tests -v."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy.stats import chi2


SRC = Path(__file__).resolve().parents[1] / 'src'
spec = importlib.util.spec_from_file_location('fraction_scan', SRC / 'chi_squard_comb_weight.py')
scan = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scan
spec.loader.exec_module(scan)


def frame(weights, first=None, second=None):
    return pd.DataFrame({'x': [0.5] * len(weights), 'weight': weights,
                         'ff1': first if first is not None else [1.] * len(weights),
                         'ff2': second if second is not None else [1.] * len(weights)})


def fixture():
    df = {proc: SimpleNamespace(SR=frame([]), AR_tau1=frame([]),
                               AR_tau2=frame([]), AR_comb=frame([]))
          for proc in ('data', *scan.BACKGROUNDS)}
    df['data'] = SimpleNamespace(SR=frame([1., 1., 1.]),
                                 AR_tau1=frame([1., 2.], [2., 3.]),
                                 AR_tau2=frame([1.], second=[4.]),
                                 AR_comb=frame([1., 2.], [2., 3.], [4., 5.]))
    df['ttbar'] = SimpleNamespace(SR=frame([0.5, -0.25]),
                                  AR_tau1=frame([0.5, -0.25], [2., 2.]),
                                  AR_tau2=frame([0.5], second=[2.]),
                                  AR_comb=frame([0.5, -0.25], [2., 2.], [3., 3.]))
    return df


class FractionScanTests(unittest.TestCase):
    def test_background_subtraction_and_squared_weight_variance(self):
        templates = scan.build_templates(fixture(), 'x', [0, 1], ('ff1', 'ff2'))
        mean, variance = templates.prediction(0.25)
        # T1 = (2 + 6) - (1 - .5); T2 = 4 - 1.
        np.testing.assert_allclose(mean, [.25 + .25 * 7.5 + .75 * 3])
        np.testing.assert_allclose(variance, [.5**2 + .25**2
                                   + .25**2 * (2**2 + 6**2 + 1**2 + .5**2)
                                   + .75**2 * (4**2 + 1**2)])

    def test_combined_ar_retains_same_event_covariance(self):
        df = fixture()
        templates = scan.build_templates(df, 'x', [0, 1], ('ff1', 'ff2'), ar_comb=True)
        for f in (0., .25, .5, 1.):
            expected, variance = .25, .5**2 + .25**2
            for proc in ('data', *scan.BACKGROUNDS):
                ar = df[proc].AR_comb
                weights = ar.weight * (f * ar.ff1 + (1 - f) * ar.ff2)
                expected += (1 if proc == 'data' else -1) * weights.sum()
                variance += (weights**2).sum()
            actual, actual_variance = templates.prediction(f)
            np.testing.assert_allclose(actual, [expected])
            np.testing.assert_allclose(actual_variance, [variance])

    def test_nominal_matches_existing_control_plot_helper(self):
        # Load the real histogram helper without importing plotting/GPU dependencies.
        source = SRC / 'classes' / 'Plotting.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'estimate_jet_fakes')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
        for combined in (False, True):
            df = fixture()
            templates = scan.build_templates(df, 'x', [0, 1], ('ff1', 'ff2'), combined)
            for view in df.values():
                for region in ('AR_tau1', 'AR_tau2', 'AR_comb'):
                    ar = getattr(view, region)
                    ar['nominal1'], ar['nominal2'] = .5 * ar.ff1, .5 * ar.ff2
            counts, variance = namespace['estimate_jet_fakes'](
                df, [0, 1], 'x', 'nominal1', 'nominal2', AR_comb=combined)
            prediction, pred_var = templates.prediction(.5)
            np.testing.assert_allclose(prediction, templates.background + counts)
            np.testing.assert_allclose(pred_var, templates.background_variance + variance)

    def test_known_minimum_and_fixed_point_degrees_of_freedom(self):
        zeros = np.zeros(3)
        templates = scan.Templates(np.array([5., 5., 0.]), np.array([1., 1., 0.]),
                                   zeros, zeros, np.array([8., 2., 0.]),
                                   np.array([4., 6., 0.]), zeros, zeros, zeros)
        result = scan.scan_fractions(templates, [0., .25, .5, 1.])
        self.assertEqual(result['fractions'][np.argmin(result['chi2'])], .25)
        self.assertEqual(result['ndof'], 2)
        np.testing.assert_allclose(result['chi2'], [2., 0., 2., 18.])
        np.testing.assert_allclose(result['pvalue'], chi2.sf(result['chi2'], 2))
        np.testing.assert_array_equal(result['valid'], [True, True, False])
        self.assertTrue(np.all(np.isnan(result['pulls'][:, 2])))

    def test_zero_variance_bins_are_consistent_across_scan(self):
        z = np.zeros(2)
        templates = scan.Templates(z, np.array([1., 0.]), z, z, z, z,
                                   np.array([0., 1.]), z, z)
        result = scan.scan_fractions(templates, [0., .5, 1.])
        np.testing.assert_array_equal(result['valid'], [True, False])
        self.assertEqual(result['ndof'], 1)

    def test_empty_histograms_and_invalid_inputs_fail(self):
        with self.assertRaisesRegex(ValueError, 'No bins'):
            scan.scan_fractions(scan.Templates(*[np.zeros(2) for _ in range(9)]), [.5])
        for value in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                scan.Templates(*[np.zeros(2) for _ in range(9)]).prediction(value)
        df = fixture()
        df['data'].AR_tau1.loc[0, 'ff1'] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            scan.build_templates(df, 'x', [0, 1], ('ff1', 'ff2'))
        with self.assertRaisesRegex(ValueError, 'Missing columns'):
            scan.build_templates(fixture(), 'x', [0, 1], ('missing', 'ff2'))

    def test_raw_column_names(self):
        self.assertEqual(scan.ff_columns('njets', True),
                         ('ff_dnn_tau1_njets_corr_raw', 'ff_dnn_tau2_njets_corr_raw'))
        self.assertEqual(scan.ff_columns('tau_decaymode')[0], 'ff_dnn_tau1_tau_dm_raw')
        self.assertEqual(scan.ff_columns('ungrouped')[1], 'ff_dnn_tau2_raw')

    def test_output_files_and_boundary_pvalue(self):
        templates = scan.build_templates(fixture(), 'x', [0, 1], ('ff1', 'ff2'))
        result = scan.scan_fractions(templates, [0., .5, 1.])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = scan.save_variable(output, 'x', 'x', np.array([0, 1]), templates, result)
            json.dumps(summary, allow_nan=False)
            self.assertIsNone(summary['minimum_pvalue_fitted_approx'])
            self.assertEqual(len(list(output.iterdir())), 4)
            saved = np.load(output / 'x_histograms.npz')
            np.testing.assert_allclose(saved['chi2'], result['chi2'])
            self.assertIn('pvalue_fixed_approx', (output / 'x_scan.csv').read_text())


if __name__ == '__main__':
    unittest.main()
