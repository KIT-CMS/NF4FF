"""Checks for global versus classifier-based split fractions."""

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
import chi_squared_fractions as fractions
import chi_squared_tau_modes as shared
from test_chi_squared_tau_modes import fixture as event_fixture, legacy_estimators, mask_config


def fixture():
    frame = event_fixture()
    for grouping in ('njets', 'tau_decaymode'):
        for i, source in enumerate(fractions.fraction_sources(grouping)):
            frame[source['raw_column']] = [.4, .8][i]
            frame[source['fraction_column']] = [.2, .7][i]
            frame.loc[frame.process == 5, source['fraction_column']] = [.9, .1][i]
            # The last export's final columns must not influence either case.
            frame[source['raw_column'].removesuffix('_raw')] = 99.
    return frame


class FractionTests(unittest.TestCase):
    def test_event_fractions_signed_subtraction_and_sumw2(self):
        frame = fixture()
        before = frame.copy(deep=True)
        prepared = fractions.prepare_fraction(frame, mask_config('split'), 'DNN')
        hist = shared.build_histograms(frame, prepared, 'x', [0, 2])
        weights = np.array([.4 * .2, .8 * .7, -.3 * .4 * .9, -.3 * .8 * .1,
                            .2 * .4 * .2, .2 * .8 * .7])
        np.testing.assert_allclose(prepared.ar_weights, weights)
        np.testing.assert_allclose(hist['prediction'], [.1 + weights.sum()])
        np.testing.assert_allclose(hist['prediction_variance'], [.13 + (weights**2).sum()])
        pd.testing.assert_frame_equal(frame, before)

    def test_half_probabilities_reproduce_global(self):
        frame = fixture()
        for source in fractions.fraction_sources():
            frame[source['fraction_column']] = .5
        hist = {case: shared.build_histograms(
            frame, fractions.prepare_fraction(frame, mask_config('split'), case), 'x', [0, 1, 2])
            for case in fractions.CASES}
        for key in hist['global']:
            np.testing.assert_array_equal(hist['global'][key], hist['DNN'][key])
        result = shared.compare_histograms(hist)
        self.assertEqual(result['chi2'][0], result['chi2'][1])

    def test_matches_plotting_in_both_groupings(self):
        frame = fixture()
        config = mask_config('split')
        estimator = legacy_estimators()['estimate_jet_fakes']
        for grouping in ('njets', 'tau_decaymode'):
            for case in fractions.CASES:
                with self.subTest(grouping=grouping, case=case):
                    expected_frame = frame.copy()
                    columns = []
                    for s in fractions.fraction_sources(grouping):
                        column = s['raw_column'].removesuffix('_raw')
                        scale = .5 if case == 'global' else expected_frame[s['fraction_column']]
                        if case == 'DNN' and grouping == 'tau_decaymode':
                            scale = scale / 3.
                        expected_frame[column] = expected_frame[s['raw_column']] * scale
                        columns.append(column)
                    df = {}
                    for process in ('data', *shared.BACKGROUNDS):
                        pmask = shared.evaluate_mask(frame, config['processes'][process])
                        df[process] = SimpleNamespace(**{
                            region: expected_frame.loc[pmask & shared.region_mask(frame, config, region)]
                            for region in ('AR_tau1', 'AR_tau2')})
                    mean, variance = estimator(df, [0, 1, 2], 'x', *columns)
                    hist = shared.build_histograms(frame, fractions.prepare_fraction(
                        frame, config, case, grouping), 'x', [0, 1, 2])
                    np.testing.assert_allclose(hist['jet_fakes'], mean)
                    np.testing.assert_allclose(hist['jet_fakes_variance'], variance)

    def test_missing_and_invalid_export_fails(self):
        frame = fixture()
        config = mask_config('split')
        column = 'fraction_dnn_1_njets'
        with self.assertRaisesRegex(ValueError, 'frac=DNN'):
            fractions.prepare_fraction(frame.drop(columns=column), config, 'DNN')
        for value in (np.nan, np.inf, -.1, 1.1):
            frame.loc[1, column] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                fractions.prepare_fraction(frame, config, 'DNN')
        # Fractions are not required for the global prescription.
        fractions.prepare_fraction(frame.drop(columns=column), config, 'global')
        with self.assertRaisesRegex(ValueError, 'ff_dnn_tau1_njets_raw'):
            fractions.prepare_fraction(frame.drop(columns='ff_dnn_tau1_njets_raw'), config, 'global')

    def test_cli_writes_both_cases_without_changing_input(self):
        try:
            import pyarrow
        except ImportError:
            self.skipTest('PyArrow is needed for the Feather integration test')
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = fixture()
            data = directory / 'events.feather'
            frame.to_feather(data)
            before = data.read_bytes()
            config = shared.read_yaml(SRC.parent / 'configs' / 'config_path.yaml')
            config['cfg_plotting'] = str(directory / 'plotting.yaml')
            (directory / 'config.yaml').write_text(yaml.safe_dump(config))
            (directory / 'plotting.yaml').write_text(yaml.safe_dump({'bins_by_variable': {'x': [0, 2, 3]}}))
            with redirect_stdout(StringIO()):
                fractions.main(['--config', str(directory / 'config.yaml'), '--data', str(data),
                                '--variables', 'x', '--output-dir', str(directory / 'out')])
            summary = json.loads((directory / 'out' / 'summary.json').read_text())
            self.assertEqual(summary['fractions'], ['global', 'DNN'])
            self.assertEqual(summary['taus'], 'split')
            self.assertTrue(summary['dnn_grouped'])
            self.assertFalse(summary['corrected'])
            self.assertEqual(summary['components'][1]['fraction_column'], 'fraction_dnn_2_njets')
            self.assertEqual({row['mode'] for row in summary['results']}, set(fractions.CASES))
            self.assertEqual(len({row['data_yield'] for row in summary['results']}), 1)
            for filename in ['comparison.csv', 'x_comparison.csv', 'x_bins.csv', 'x_histograms.npz',
                             'x_comparison.png', 'x_closure.png',
                             'chi2_all_variables.png', 'chi2_all_variables.pdf']:
                self.assertTrue((directory / 'out' / filename).is_file())
            self.assertEqual(data.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
