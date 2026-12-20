"""Numerical regression tests: python -m unittest discover -s DNN_tt/tests -v."""

import ast
from contextlib import redirect_stdout
from io import StringIO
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
sys.path.insert(0, str(SRC))
import chi_squared_tau_modes as modes


def fixture():
    rows = []
    for process, weight in [(0, 1.), (5, .3), (8, -.2)]:
        for tight1, tight2 in [(1, 1), (0, 1), (1, 0), (0, 0)]:
            rows.append(dict(process=process, weight=weight, x=.5 if tight1 else 1.5,
                             id_tau_vsJet_Tight_1=tight1, id_tau_vsJet_Tight_2=tight2,
                             id_tau_vsJet_VLoose_1=1, id_tau_vsJet_VLoose_2=1,
                             pt_1=60, pt_2=50, eta_1=.5, eta_2=-.5,
                             tau_decaymode_1=0, tau_decaymode_2=1,
                             q_1=1, q_2=-1, extramuon_veto=0, extraelec_veto=0))
    frame = pd.DataFrame(rows)
    for mode in modes.MODES:
        for i, (_, column) in enumerate(modes.mode_components(mode, 'njets')):
            frame[column] = .2 + .3 * i + .1 * modes.MODES.index(mode)
    return frame


def mask_config(mode):
    key = 'masks' if mode == 'split' else f'masks_{mode}'
    return modes.read_yaml(SRC.parent / 'configs' / f'{key}.yaml')


def legacy_estimators():
    source = SRC / 'classes' / 'Plotting.py'
    names = {'estimate_jet_fakes', 'estimate_jet_fakes_3split', 'estimate_jet_fakes_incl'}
    nodes = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {'np': np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


class TauModeTests(unittest.TestCase):
    def test_all_modes_match_existing_plot_histograms_and_variances(self):
        frame = fixture()
        legacy = legacy_estimators()
        for combined in (False, True):
            for mode in modes.MODES:
                with self.subTest(mode=mode, combined=combined):
                    config = mask_config(mode)
                    prepared = modes.prepare_mode(frame, config, mode, 'njets', combined)
                    hist = modes.build_histograms(frame, prepared, 'x', [0, 1, 2])
                    df = {}
                    for process in ('data', *modes.BACKGROUNDS):
                        pmask = modes.evaluate_mask(frame, config['processes'][process])
                        regions = {name: frame.loc[pmask & modes.region_mask(frame, config, name)]
                                   for name, _ in prepared.components}
                        df[process] = SimpleNamespace(**regions)
                    cols = [column for _, column in prepared.components]
                    function = ('estimate_jet_fakes' if mode == 'split' else
                                'estimate_jet_fakes_3split' if mode == '3split' else
                                'estimate_jet_fakes_incl')
                    kwargs = {'AR_comb': combined} if mode in ('split', '3split') else {}
                    expected, variance = legacy[function](df, [0, 1, 2], 'x', *cols, **kwargs)
                    np.testing.assert_allclose(hist['jet_fakes'], expected)
                    np.testing.assert_allclose(hist['jet_fakes_variance'], variance)
                    # SR background .3 - .2, with variance .3^2 + (-.2)^2.
                    np.testing.assert_allclose(hist['background'], [.1, 0])
                    np.testing.assert_allclose(hist['background_variance'], [.13, 0])

    def test_combined_ar_cross_terms_and_no_extra_fraction(self):
        frame = fixture()
        config = mask_config('3split')
        prepared = modes.prepare_mode(frame, config, '3split', 'njets', True)
        hist = modes.build_histograms(frame, prepared, 'x', [0, 2])
        ff_sum = .3 + .6 + .9
        np.testing.assert_allclose(hist['jet_fakes'], [3 * (1 - .3 + .2) * ff_sum])
        np.testing.assert_allclose(hist['jet_fakes_variance'], [3 * (1 + .3**2 + .2**2) * ff_sum**2])

    def test_inclusive_masks_select_the_expected_regions(self):
        frame = fixture().iloc[:4]
        expected = {'incl_and': [3], 'incl_or': [1, 2, 3], 'incl_andor': [1, 2]}
        for mode, indices in expected.items():
            prepared = modes.prepare_mode(frame, mask_config(mode), mode, 'njets')
            self.assertEqual(np.flatnonzero(prepared.ar).tolist(), indices)

    def test_chi2_uses_common_bins_and_fixed_model_ndof(self):
        ref = dict(data=np.array([4., 2., 0.]), data_variance=np.array([4., 2., 0.]),
                   background=np.zeros(3), background_variance=np.zeros(3))
        histograms = {
            'a': dict(ref, prediction=np.array([2., 2., 0.]), prediction_variance=np.array([0., 0., 1.])),
            'b': dict(ref, prediction=np.array([4., 0., 0.]), prediction_variance=np.zeros(3)),
        }
        result = modes.compare_histograms(histograms)
        np.testing.assert_array_equal(result['valid'], [True, True, False])
        self.assertEqual(result['ndof'], 2)
        np.testing.assert_allclose(result['chi2'], [1., 2.])
        np.testing.assert_allclose(result['pvalue'], chi2.sf([1., 2.], 2))
        self.assertTrue(np.all(np.isnan(result['pulls'][:, 2])))

    def test_inconsistent_sr_or_overlapping_regions_fail(self):
        frame = fixture()
        a = modes.prepare_mode(frame, mask_config('split'), 'split', 'njets')
        config = mask_config('incl_and')
        config['masks']['SR'] = ['id_tau_vsJet_Tight_1 > 0.5']
        b = modes.prepare_mode(frame, config, 'incl_and', 'njets')
        with self.assertRaisesRegex(ValueError, 'identical SR'):
            modes.require_common_sr([a, b])
        config['masks']['AR'] = ['id_tau_vsJet_Tight_1 > 0.5']
        with self.assertRaisesRegex(ValueError, 'overlaps SR'):
            modes.prepare_mode(frame, config, 'incl_and', 'njets')

    def test_missing_and_nonfinite_exports_fail(self):
        frame = fixture()
        config = mask_config('incl_and')
        col = 'ff_dnn_incl_and_njets'
        with self.assertRaisesRegex(ValueError, 'Missing column'):
            modes.prepare_mode(frame.drop(columns=col), config, 'incl_and', 'njets')
        frame.loc[3, col] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            modes.prepare_mode(frame, config, 'incl_and', 'njets')

    def test_unsupported_inclusive_grouping_fails(self):
        with self.assertRaisesRegex(ValueError, 'not implemented'):
            modes.mode_components('incl_or', 'tau_decaymode')

    def test_empty_histograms_fail(self):
        z = np.zeros(2)
        hist = dict(data=z, data_variance=z, background=z, background_variance=z,
                    prediction=z, prediction_variance=z)
        with self.assertRaisesRegex(ValueError, 'No common bins'):
            modes.compare_histograms({'a': hist, 'b': hist})

    def test_cli_pipeline_writes_all_five_modes(self):
        try:
            import pyarrow
        except ImportError:
            self.skipTest('PyArrow is needed for the Feather integration test')
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fixture().to_feather(directory / 'events.feather')
            cfg = modes.read_yaml(SRC.parent / 'configs' / 'config_path.yaml')
            cfg['cfg_plotting'] = str(directory / 'plotting.yaml')
            import yaml
            (directory / 'config.yaml').write_text(yaml.safe_dump(cfg))
            (directory / 'plotting.yaml').write_text(yaml.safe_dump({'bins_by_variable': {'x': [0, 2, 3]}}))
            with redirect_stdout(StringIO()):
                modes.main(['--config', str(directory / 'config.yaml'), '--data', str(directory / 'events.feather'),
                            '--variables', 'x', '--output-dir', str(directory / 'out')])
            summary = json.loads((directory / 'out' / 'summary.json').read_text())
            self.assertEqual({r['mode'] for r in summary['results']}, set(modes.MODES))
            self.assertEqual({r['ndof'] for r in summary['results']}, {2})
            for filename in ['x_histograms.npz', 'x_comparison.csv', 'x_bins.csv',
                             'x_closure.png', 'x_comparison.png']:
                self.assertTrue((directory / 'out' / 'njets' / filename).is_file())


if __name__ == '__main__':
    unittest.main()
