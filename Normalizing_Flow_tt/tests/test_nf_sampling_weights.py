"""Check weighted jet mixtures without importing the GPU plotting entry point."""
import ast
import logging
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / 'src'


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.device = None

    def to(self, **kwargs):
        return self

    def unsqueeze(self, axis):
        return Tensor(np.expand_dims(self.values, axis))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def __getitem__(self, index):
        return Tensor(self.values[index])


class SamplingWeightsTests(unittest.TestCase):
    def setUp(self):
        torch = SimpleNamespace(
            device=object, float32=np.float32, no_grad=nullcontext, from_numpy=Tensor,
            cat=lambda tensors, dim: Tensor(np.concatenate([t.values for t in tensors], axis=dim)),
            randperm=lambda n, **kwargs: np.arange(n),
        )
        self.ns = dict(np=np, pd=pd, torch=torch, variables=['x'])
        for path, name in ((ROOT / 'classes/NF.py', '_validate_event_weights'),
                           (ROOT / 'plot_results_njets.py', '_sample_nf_features_for_region')):
            node = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), self.ns)
        self.sample = self.ns['_sample_nf_features_for_region']

    def test_conditional_sampling_uses_weighted_mixture(self):
        reference = pd.DataFrame({'njets': [0, 1, 2], 'weight_qcd': [0., 1., 3.]})
        model = SimpleNamespace(sample=lambda cond: cond)
        state = np.random.get_state()
        try:
            np.random.seed(42)
            sampled = self.sample(model, 30000, reference, 'conditional_nf', None)[:, 0]
        finally:
            np.random.set_state(state)
        self.assertFalse(np.any(sampled == 0))
        self.assertAlmostEqual(np.mean(sampled == 2), 0.75, delta=0.01)

    def test_grouped_sampling_excludes_zero_weight_groups(self):
        reference = pd.DataFrame({'njets': [0, 1, 4], 'weight_qcd': [0., 0., 5.]})
        models = [SimpleNamespace(sample=Mock(return_value=Tensor(np.full((20, 1), i))))
                  for i in range(3)]
        model = SimpleNamespace(models=models, device=None)
        sampled = self.sample(model, 20, reference, 'grouped_njets_split', None)
        np.testing.assert_array_equal(sampled, np.full((20, 1), 2))
        models[0].sample.assert_not_called()
        models[1].sample.assert_not_called()
        models[2].sample.assert_called_once_with(20)

    def test_single_flow_keeps_unit_weight_sampling(self):
        model = SimpleNamespace(sample=Mock(return_value=Tensor(np.ones((4, 1)))))
        sampled = self.sample(model, 4, pd.DataFrame(), 'single_nf', None)
        np.testing.assert_array_equal(sampled, np.ones((4, 1)))
        model.sample.assert_called_once_with(4)

    def test_invalid_or_zero_total_weights_cannot_define_a_mixture(self):
        for weights in ([0., 0.], [1., -1.], [1., np.nan]):
            reference = pd.DataFrame({'njets': [0, 1], 'weight_qcd': weights})
            for mode in ('conditional_nf', 'grouped_njets_split'):
                with self.subTest(weights=weights, mode=mode), self.assertRaises(ValueError):
                    self.sample(None, 10, reference, mode, None)

    def test_histogram_ratios_use_weights_and_sum_of_squared_weights(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure

        path = ROOT / 'plot_results_njets.py'
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'plot_nf_sampling_training_variables')
        data = pd.DataFrame({'x': [0.2, 0.3, 1.3, np.nan], 'weight_qcd': [1., 3., 2., 100.],
                             'process': [0] * 4, 'SS': [True] * 4})
        self.ns.update(
            plt=plt, logger=logging.getLogger(__name__),
            AR_like_tau1=lambda df: df, AR_like_tau2=lambda df: df, SR_like=lambda df: df,
            model_SR_like_tau1=None, model_AR_like_tau1=None, model_AR_like_tau2=None,
            sampling_plot_bins_by_variable={'x': np.array([0., 1., 2.])}, labels={'x': 'x'},
            CMS_CHANNEL_TITLE=Mock(), CMS_LUMI_TITLE=Mock(), CMS_LABEL=Mock(), CMS_NJETS_TITLE=Mock(),
            args=SimpleNamespace(model_mode='single_nf', correlation_range_variables=['x'],
                                 correlation_range_min=0., correlation_range_max=2.), device=None,
            _sample_nf_features_for_region=Mock(return_value=np.array([[0.2], [1.2]])),
            corr_matrix_nfsample_data=Mock(),
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), self.ns)
        with TemporaryDirectory() as directory, patch.object(Axes, 'errorbar', autospec=True) as errorbar, \
                patch.object(Figure, 'savefig'):
            self.ns['plot_root_dir'] = Path(directory)
            self.ns['plot_nf_sampling_training_variables']('inclusive', 'inclusive', data)
        self.assertEqual(errorbar.call_count, 3)
        for call in errorbar.call_args_list:
            np.testing.assert_allclose(call.args[2], [4 / 3, 2 / 3])
            np.testing.assert_allclose(call.kwargs['yerr'], [np.sqrt(10) / 3, 2 / 3])
        for call in self.ns['corr_matrix_nfsample_data'].call_args_list:
            np.testing.assert_array_equal(call.kwargs['data_weights'], data['weight_qcd'])


if __name__ == '__main__':
    unittest.main()
