"""Regression and end-to-end checks for the four FF-method comparisons."""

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
import yaml

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import chi_squared_ff_methods as methods
import chi_squared_tau_modes as shared
from test_chi_squared_tau_modes import fixture as event_fixture, legacy_estimators, mask_config


def fixture():
    frame = event_fixture()
    for grouping in ('njets', 'tau_decaymode'):
        for case in methods.CASES:
            components, _ = methods.method_components(case, grouping)
            for i, (_, column) in enumerate(components):
                frame[column] = .2 * (1 + methods.CASES.index(case)) + .1 * i
                if case == 'nf_uncorrected':
                    frame[f'{column}_kept'] = True
                if case.startswith('dnn_'):
                    # A prior non-global export must not affect this comparison.
                    frame[column.removesuffix('_raw')] = 99.
    frame.loc[1, 'ff_nf_tau1_njets'] = 0.
    frame.loc[1, 'ff_nf_tau1_njets_kept'] = False
    return frame


class FFMethodTests(unittest.TestCase):
    def test_histograms_match_plotting_for_all_four_cases(self):
        frame = fixture()
        config = mask_config('split')
        estimator = legacy_estimators()['estimate_jet_fakes']
        for grouping in ('njets', 'tau_decaymode'):
            for case in methods.CASES:
                with self.subTest(case=case, grouping=grouping):
                    prepared = methods.prepare_method(frame, config, case, grouping)
                    actual = shared.build_histograms(frame, prepared, 'x', [0, 1, 2])
                    columns, scales = methods.method_components(case, grouping)
                    expected_frame = frame.copy()
                    for (_, col), scale in zip(columns, scales):
                        expected_frame[col] = expected_frame[col] * scale
                    df = {}
                    for process in ('data', *shared.BACKGROUNDS):
                        process_mask = shared.evaluate_mask(frame, config['processes'][process])
                        df[process] = SimpleNamespace(**{
                            region: expected_frame.loc[process_mask & shared.region_mask(frame, config, region)]
                            for region, _ in columns})
                    expected, variance = estimator(df, [0, 1, 2], 'x', *(col for _, col in columns))
                    np.testing.assert_allclose(actual['jet_fakes'], expected)
                    np.testing.assert_allclose(actual['jet_fakes_variance'], variance)
                    np.testing.assert_allclose(actual['prediction'], expected + [.1, 0.])

    def test_dnn_explicitly_uses_global_half_weights(self):
        frame = fixture()
        prepared = methods.prepare_method(frame, mask_config('split'), 'dnn_uncorrected')
        # AR data: tau1 raw .2, tau2 raw .3; the final FF columns contain 99.
        np.testing.assert_allclose(prepared.ar_weights[:2], [.1, .15])
        hist = shared.build_histograms(frame, prepared, 'x', [0, 2])
        np.testing.assert_allclose(hist['jet_fakes'], [(.1 + .15) * (1 - .3 + .2)])
        np.testing.assert_allclose(hist['jet_fakes_variance'], [(.1**2 + .15**2) * (1 + .3**2 + .2**2)])

    def test_classic_and_nf_do_not_get_an_extra_half(self):
        frame = fixture()
        for case, expected in [('classic_corrected', [.8, .9]), ('nf_uncorrected', [0., .7])]:
            prepared = methods.prepare_method(frame, mask_config('split'), case)
            np.testing.assert_allclose(prepared.ar_weights[:2], expected)
        counts = methods.validate_nf_export(frame, mask_config('split'))
        self.assertEqual(counts['AR_tau1']['rejected'], 1)

    def test_incomplete_or_inconsistent_nf_exports_fail(self):
        config = mask_config('split')
        col = 'ff_nf_tau1_njets'
        frame = fixture()
        with self.assertRaisesRegex(ValueError, 'Missing NF export'):
            methods.prepare_method(frame.drop(columns=f'{col}_kept'), config, 'nf_uncorrected')
        frame.loc[1, col] = .5
        with self.assertRaisesRegex(ValueError, 'rejected NF events'):
            methods.prepare_method(frame, config, 'nf_uncorrected')
        frame.loc[1, col] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            methods.prepare_method(frame, config, 'nf_uncorrected')

    def test_correction_columns_are_required(self):
        frame = fixture()
        frame = frame.drop(columns='ff_dnn_tau1_njets_corr_raw')
        with self.assertRaisesRegex(ValueError, 'ff_dnn_tau1_njets_corr_raw'):
            methods.prepare_method(frame, mask_config('split'), 'dnn_corrected')

    def test_cli_writes_four_case_results_and_configuration(self):
        try:
            import pyarrow
        except ImportError:
            self.skipTest('PyArrow is needed for the Feather integration test')
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = fixture()
            frame.to_feather(directory / 'events.feather')
            config = shared.read_yaml(SRC.parent / 'configs' / 'config_path.yaml')
            config['cfg_plotting'] = str(directory / 'plotting.yaml')
            (directory / 'config.yaml').write_text(yaml.safe_dump(config))
            (directory / 'plotting.yaml').write_text(yaml.safe_dump({'bins_by_variable': {'x': [0, 2, 3]}}))
            with redirect_stdout(StringIO()):
                methods.main(['--config', str(directory / 'config.yaml'), '--data', str(directory / 'events.feather'),
                              '--variables', 'x', '--output-dir', str(directory / 'out')])
            summary = json.loads((directory / 'out' / 'summary.json').read_text())
            self.assertEqual({r['mode'] for r in summary['results']}, set(methods.CASES))
            self.assertEqual(summary['dnn']['frac'], 'global')
            self.assertTrue(summary['dnn']['dnn_grouped'])
            self.assertEqual(summary['taus'], 'split')
            self.assertEqual(summary['components']['dnn_corrected'][0]['scale'], .5)
            self.assertEqual(summary['components']['classic_corrected'][0]['scale'], 1.)
            for filename in ['comparison.csv', 'x_comparison.csv', 'x_bins.csv', 'x_histograms.npz',
                             'x_comparison.png', 'x_closure.png',
                             'chi2_all_variables.png', 'chi2_all_variables.pdf']:
                self.assertTrue((directory / 'out' / filename).is_file())
            pd.testing.assert_frame_equal(pd.read_feather(directory / 'events.feather'), frame)


if __name__ == '__main__':
    unittest.main()
