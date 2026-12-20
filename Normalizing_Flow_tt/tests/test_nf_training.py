"""Training orchestration regressions, without CLI/data/GPU side effects.

Use mutable NumPy arrays to exercise checkpoint ownership and stub the costly
model optimization. Run with unittest; only NumPy, pandas and PyYAML are needed.
"""
import ast
from copy import deepcopy
import logging
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
import yaml


SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'NF_training_njets.py'
MODES = ('single_nf', 'conditional_nf', 'grouped_njets_split')


def load_functions(names, namespace):
    nodes = [node for node in ast.parse(SOURCE.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)


class NFTrainingTests(unittest.TestCase):
    def setUp(self):
        self.ns = {
            'deepcopy': deepcopy, 'logger': logging.getLogger(__name__),
            'ProcessTrainingSpec': SimpleNamespace, 'variables': ['pt_1', 'pt_2'],
            'TRAINING_MODEL_SINGLE': MODES[0],
            'TRAINING_MODEL_CONDITIONAL': MODES[1],
            'TRAINING_MODEL_GROUPED': MODES[2],
            'Path': Path, 'pd': pd, 'yaml': yaml,
        }
        load_functions({'snapshot_training_checkpoint', 'train_region',
                        'train_processes', 'save_training_artifacts',
                        'build_dataloaders'}, self.ns)
        getter = Mock()
        self.specs = [SimpleNamespace(name=f'tau{tau}', tau=tau,
                                     output_root=f'tau{tau}/all',
                                     data_getter=getter, weight_column='weight_qcd')
                      for tau in (1, 2)]
        self.sr_train = pd.DataFrame({'pt_1': [50., 60.], 'weight_qcd': [1., 2.]})
        self.sr_val = pd.DataFrame({'pt_1': [70.], 'weight_qcd': [3.]})

    def prepared_samples(self, data, spec, **kwargs):
        return ({'AR-like': (pd.DataFrame({'tau': [spec.tau]}), pd.DataFrame()),
                 'SR-like': (self.sr_train.copy(), self.sr_val.copy())},
                1.5 * spec.tau, self.sr_train)

    def run_processes(self, specs=None, mode='conditional_nf'):
        self.ns['train_processes'](
            self.specs if specs is None else specs, None, {}, 'cpu',
            training_model=mode, test_size=0.25, random_state=42,
        )

    def test_best_model_and_optimizer_are_independent_snapshots(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                weights = np.array([1., 2.])
                moment = np.array([3., 4.])
                model = SimpleNamespace(state_dict=lambda: {'weights': weights})
                optimizer = SimpleNamespace(state_dict=lambda: {'state': {'moment': moment}})
                snapshot = self.ns['snapshot_training_checkpoint'](
                    model, optimizer, epoch=2, val_nll=1.5, schema='test', training_model=mode,
                )
                weights[:] = 99
                moment[:] = 88
                key = 'router_state_dict' if mode == 'grouped_njets_split' else 'model_state_dict'
                np.testing.assert_array_equal(snapshot[key]['weights'], [1., 2.])
                np.testing.assert_array_equal(snapshot['optimizer_state_dict']['state']['moment'], [3., 4.])
                self.assertEqual(snapshot['epoch'], 2)
                self.assertEqual(snapshot['best_val_nll'], 1.5)

    def test_early_stopping_returns_best_epoch_not_last_epoch(self):
        weights = np.array([0.])
        optimizer_state = np.array([0.])

        def advance_model():
            weights[:] += 1
            optimizer_state[:] += 1

        model = SimpleNamespace(train=advance_model, parameters=lambda: [],
                                state_dict=lambda: {'weights': weights})
        optimizer = SimpleNamespace(state_dict=lambda: {'step': optimizer_state})
        scheduler = SimpleNamespace(step=lambda value: None, get_last_lr=lambda: [0.001])
        train_loader, val_loader = [], []
        self.ns.update(
            t=SimpleNamespace(
                optim=SimpleNamespace(AdamW=lambda *a, **k: optimizer,
                                      lr_scheduler=SimpleNamespace(ReduceLROnPlateau=lambda *a, **k: scheduler)),
                amp=SimpleNamespace(GradScaler=lambda *a, **k: None)),
            time=SimpleNamespace(time=lambda: 0.), PATIENCE=2,
            build_dataloaders=lambda *a: (SimpleNamespace(X=None), None, train_loader, val_loader),
            build_conditional_nf=lambda *a, **k: model,
            _compute_preprocessed_scaler_stats=lambda *a, **k: (None, None, 1.),
            _initialize_model_scaler=lambda *a: None,
            evaluate_loader=lambda model, loader, device: (
                [3., 1., 2., 4.][int(weights[0]) - 1] if loader is val_loader else 0.),
        )
        config = SimpleNamespace(n_epochs=10, lr=0.001, use_amp=False,
                                 scheduler_factor=0.1, scheduler_patience=10,
                                 scheduler_threshold=0.0001, scheduler_cooldown=0,
                                 scheduler_min_lr=1e-6, scheduler_eps=1e-8)
        checkpoint, history = self.ns['train_region'](
            self.specs[0], 'SR-like', self.sr_train, self.sr_val, config, 'cpu',
            training_model='conditional_nf',
        )
        self.assertEqual(len(history), 4)
        self.assertEqual(checkpoint['epoch'], 2)
        self.assertEqual(checkpoint['best_val_nll'], 1.)
        np.testing.assert_array_equal(weights, [4.])
        np.testing.assert_array_equal(checkpoint['model_state_dict']['weights'], [2.])
        np.testing.assert_array_equal(checkpoint['optimizer_state_dict']['step'], [2.])

    def test_shared_sr_saved_to_both_tau_paths_with_separate_normalization(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                key = 'router_state_dict' if mode == 'grouped_njets_split' else 'model_state_dict'
                self.ns['prepare_region_samples'] = self.prepared_samples
                trainer = Mock(side_effect=lambda spec, region, *a, **k: (
                    {key: {'weights': np.array([spec.tau])}, 'epoch': 2, 'best_val_nll': 1.},
                    [{'epoch': 1}, {'epoch': 2}],
                ))
                self.ns['train_region'] = trainer

                def save(checkpoint, path):
                    with open(path, 'wb') as handle:
                        pickle.dump(checkpoint, handle)

                self.ns['t'] = SimpleNamespace(save=save)
                for spec in self.specs:
                    spec.output_root = str(Path(directory) / spec.name / 'all')
                self.run_processes(mode=mode)
                calls = [(call.args[0].name, call.args[1]) for call in trainer.call_args_list]
                self.assertEqual(calls, [('tau1', 'AR-like'), ('tau1', 'SR-like'), ('tau2', 'AR-like')])
                for spec in self.specs:
                    for region in ('AR-like', 'SR-like'):
                        path = Path(spec.output_root) / region
                        self.assertTrue((path / 'config.yaml').is_file())
                        for location in (path, path / 'latest'):
                            with open(location / 'model_checkpoint.pth', 'rb') as handle:
                                checkpoint = pickle.load(handle)
                            expected = 1 if region == 'SR-like' else spec.tau
                            np.testing.assert_array_equal(checkpoint[key]['weights'], [expected])
                            self.assertEqual(checkpoint['ar_over_sr_weight_ratio'], 1.5 * spec.tau)
                            self.assertEqual(checkpoint['shared_sr_density'], region == 'SR-like')
                            self.assertEqual(len(pd.read_pickle(location / 'training_logs.pkl')), 2)

    def test_different_sr_events_or_weights_are_rejected_before_training(self):
        for column in ('pt_1', 'weight_qcd'):
            with self.subTest(column=column):
                def prepare(data, spec, **kwargs):
                    result = self.prepared_samples(data, spec, **kwargs)
                    if spec.tau == 2:
                        result[0]['SR-like'][0].loc[0, column] += 1
                    return result

                self.ns['prepare_region_samples'] = prepare
                self.ns['train_region'] = Mock()
                with self.assertRaisesRegex(ValueError, 'Cannot share SR-like density'):
                    self.run_processes()
                self.ns['train_region'].assert_not_called()

    def test_single_tau_still_trains_both_regions(self):
        self.ns['prepare_region_samples'] = self.prepared_samples
        self.ns['train_region'] = Mock(return_value=({}, []))
        self.ns['save_training_artifacts'] = Mock()
        self.run_processes(specs=[self.specs[1]])
        calls = self.ns['train_region'].call_args_list
        self.assertEqual([(c.args[0].name, c.args[1]) for c in calls],
                         [('tau2', 'AR-like'), ('tau2', 'SR-like')])

    def test_density_weights_are_normalized_without_tau_yield_factor(self):
        self.ns.update(t=SimpleNamespace(sum=np.sum),
                       TensorDataset=lambda x, w: (x, w),
                       DataLoader=lambda dataset, **kwargs: dataset)

        def getter(frame, variables):
            return SimpleNamespace(to_torch=lambda **kwargs: SimpleNamespace(
                X=frame[['pt_1']].to_numpy(), weights=frame.weight_qcd.to_numpy()))

        spec = SimpleNamespace(data_getter=getter)
        config = SimpleNamespace(bsize_train=2, bsize_val=2)
        for mode in MODES:
            with self.subTest(mode=mode):
                _, _, train, val = self.ns['build_dataloaders'](
                    self.sr_train, self.sr_val, spec, config, mode,
                )
                np.testing.assert_allclose(train[1], [1 / 3, 2 / 3])
                np.testing.assert_allclose(val[1], [1.])


if __name__ == '__main__':
    unittest.main()
