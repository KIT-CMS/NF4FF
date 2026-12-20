"""Compare tt DNN control-plot goodness of fit for five tau treatments.

Run from the repository root:
    python DNN_tt/src/chi_squared_tau_modes.py --variables m_vis pt_1 pt_2 met mass_1 mass_2

Defaults: split, 3split, incl_and, incl_or, incl_andor; njets grouping.
Uses the exported, clipped, fraction-weighted columns used by Plotting.py.
In particular, no extra 1/2 or 1/3 is applied to split/3split predictions.
All modes must be exported into --data before running. The exports must match
--ar-comb and the desired fraction prescription. The file does not record that
prescription, so it cannot be inferred here; retain the export configuration.

Each fixed prediction is tested against the SAME SR data on common bins.
This is an absolute-yield, event-statistics-only Gaussian chi-square diagnostic.
It is not a pairwise significance test between correlated predictions, nor a
joint test across observables. No fitting, DNN inference or input writes occur.
Dependencies: numpy, scipy, pandas, pyarrow, PyYAML, matplotlib (no torch needed).
"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
import yaml

from chi_squard_comb_weight import BACKGROUNDS, CONFIG_DIR, get_bins, histogram


MODES = ('split', '3split', 'incl_and', 'incl_or', 'incl_andor')


def mode_components(mode, grouping, ar_comb=False, split_corrected=False):
    """Return (region, exported FF column) pairs matching Plotting.py."""
    suffix = {'njets': '_njets', 'ungrouped': '', 'tau_decaymode': '_tau_dm'}[grouping]
    if mode == 'split':
        corr = '_corr' if split_corrected else ''
        return [(('AR_comb' if ar_comb else f'AR_tau{i}'), f'ff_dnn_tau{i}{suffix}{corr}')
                for i in (1, 2)]
    if mode == '3split':
        return [(('AR_comb' if ar_comb else f'AR_{i}'), f'ff_dnn_{i}{suffix}')
                for i in (1, 2, 3)]
    if mode in MODES[2:]:
        if grouping == 'tau_decaymode':
            raise ValueError('Inclusive tau_decaymode FFs are not implemented in the existing pipeline. '
                             'Use njets/ungrouped or --modes split 3split.')
        return [('AR', f'ff_dnn_{mode}{suffix}')]
    raise ValueError(f'Unknown mode: {mode}')


def read_yaml(path):
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def evaluate_mask(frame, expression):
    # Same expression normalization/evaluation as DataHandling.SelectionManager;
    # reading exported FFs does not require the training module's torch imports.
    expression = expression.replace('&gt;', '>').replace('&lt;', '<').replace('&&', '&')
    result = frame.eval(expression, engine='python')
    if result.dtype != bool or result.isna().any():
        raise ValueError(f'Mask did not produce finite booleans: {expression}')
    return result.to_numpy()


def region_mask(frame, config, name):
    result = np.ones(len(frame), dtype=bool)
    for mask_name in config['regions'][name]:
        conditions = config['masks'][mask_name]
        expression = ' & '.join(f'({condition})' for condition in conditions)
        result &= evaluate_mask(frame, expression)
    return result


def process_signs(frame, config):
    """+1 for data, -1 for each subtracted background, 0 for other processes."""
    signs = np.zeros(len(frame), dtype=np.int8)
    for process in ('data', *BACKGROUNDS):
        mask = evaluate_mask(frame, config['processes'][process])
        if np.any(mask & (signs != 0)):
            raise ValueError(f'Overlapping process selections involving {process}.')
        signs[mask] = 1 if process == 'data' else -1
    return signs


def finite_column(frame, column, selected):
    if column not in frame.columns:
        raise ValueError(f'Missing column {column!r}; export the corresponding mode with '
                         'ff_calculation.py into the input Feather file first.')
    values = np.asarray(frame.loc[selected, column], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{column} contains non-finite values in selected events. '
                         'Check that the FF export matches the requested mode and AR_comb setting.')
    return values


@dataclass
class PreparedMode:
    name: str
    signs: np.ndarray
    sr: np.ndarray
    ar: np.ndarray
    ar_weights: np.ndarray
    components: list


def prepare_mode(frame, config, mode, grouping, ar_comb=False, split_corrected=False):
    components = mode_components(mode, grouping, ar_comb, split_corrected)
    return prepare_components(frame, config, mode, components)


def prepare_components(frame, config, mode, components, scales=None):
    """Build event weights from region/column pairs and optional fixed factors.

    Exported final FFs use unit scales. Raw FFs can receive explicit combination
    factors, e.g. 0.5 for the global two-tau DNN prescription.
    """
    scales = np.ones(len(components)) if scales is None else np.asarray(scales, dtype=float)
    if scales.shape != (len(components),) or not np.all(np.isfinite(scales)):
        raise ValueError('Provide one finite scale per FF component.')
    signs = process_signs(frame, config)
    sr = region_mask(frame, config, 'SR') & (signs != 0)
    ar = np.zeros(len(frame), dtype=bool)
    transfer = np.zeros(len(frame), dtype=float)
    seen_regions = set()
    for (region, column), scale in zip(components, scales):
        selected = region_mask(frame, config, region) & (signs != 0)
        if np.any(selected & sr):
            raise ValueError(f'{mode}: {region} overlaps SR; independent SR/AR variances are invalid.')
        if region not in seen_regions and np.any(selected & ar):
            raise ValueError(f'{mode}: application regions overlap. Use the matching AR_comb export.')
        seen_regions.add(region)
        transfer[selected] += scale * finite_column(frame, column, selected)
        ar |= selected
    weights = finite_column(frame, 'weight', ar)
    ar_weights = signs[ar] * weights * transfer[ar]
    if not np.all(np.isfinite(ar_weights)):
        raise ValueError(f'{mode}: non-finite combined event weights.')
    # Repeated AR_comb contributions are summed BEFORE squaring in build_histograms.
    return PreparedMode(mode, signs, sr, ar, ar_weights, components)


def require_common_sr(prepared):
    reference = prepared[0]
    for mode in prepared[1:]:
        if not np.array_equal(reference.sr, mode.sr) or not np.array_equal(reference.signs, mode.signs):
            raise ValueError(f'{mode.name} and {reference.name} do not use identical SR/process selections.')


def build_histograms(frame, prepared, variable, bins):
    data_mask = prepared.sr & (prepared.signs == 1)
    bkg_mask = prepared.sr & (prepared.signs == -1)
    result = {}
    for name, mask in [('data', data_mask), ('background', bkg_mask)]:
        values = finite_column(frame, variable, mask)
        weights = finite_column(frame, 'weight', mask)
        result[name] = histogram(values, weights, bins)
        result[f'{name}_variance'] = histogram(values, weights**2, bins)
    ar_values = finite_column(frame, variable, prepared.ar)
    result['jet_fakes'] = histogram(ar_values, prepared.ar_weights, bins)
    # Both negative MC weights and the AR subtraction sign are squared here.
    result['jet_fakes_variance'] = histogram(ar_values, prepared.ar_weights**2, bins)
    result['prediction'] = result['background'] + result['jet_fakes']
    result['prediction_variance'] = result['background_variance'] + result['jet_fakes_variance']
    return result


def compare_histograms(histograms):
    """Fixed-model chi-square on one common bin mask, with no fitted parameters."""
    names = list(histograms)
    ref = histograms[names[0]]
    for name in names:
        for key in ('data', 'data_variance', 'background', 'background_variance'):
            if not np.array_equal(ref[key], histograms[name][key]):
                raise ValueError(f'{name}: inconsistent SR histogram {key}.')
    predictions = np.asarray([histograms[name]['prediction'] for name in names])
    prediction_variance = np.asarray([histograms[name]['prediction_variance'] for name in names])
    data_variance = ref['data_variance']
    variance = prediction_variance + data_variance
    if (not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(ref['data']))
            or not np.all(np.isfinite(variance)) or np.any(prediction_variance < 0)
            or np.any(data_variance < 0)):
        raise ValueError('Invalid histogram contents or variances.')
    residual = ref['data'] - predictions
    if np.any((variance == 0) & (residual != 0)):
        raise ValueError('Nonzero residual with zero variance.')
    valid = np.all(variance > 0, axis=0)
    ndof = int(valid.sum())
    if not ndof:
        raise ValueError('No common bins with positive variance.')
    pulls = np.full_like(predictions, np.nan)
    pulls[:, valid] = residual[:, valid] / np.sqrt(variance[:, valid])
    statistic = np.sum(pulls[:, valid]**2, axis=1)
    return dict(modes=np.asarray(names), data=ref['data'], data_variance=data_variance,
                prediction=predictions, prediction_variance=prediction_variance,
                residual_variance=variance, valid=valid, pulls=pulls,
                chi2=statistic, ndof=ndof, reduced_chi2=statistic / ndof,
                pvalue=chi2.sf(statistic, ndof))


def save_variable(directory, variable, bins, result, log_chi2=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    np.savez_compressed(directory / f'{variable}_histograms.npz', bins=bins, **result)
    valid = result['valid']
    rows = []
    for i, mode in enumerate(result['modes']):
        pulls = result['pulls'][i, valid]
        rows.append(dict(variable=variable, mode=str(mode), chi2=float(result['chi2'][i]),
                         ndof=result['ndof'], reduced_chi2=float(result['reduced_chi2'][i]),
                         pvalue_approx=float(result['pvalue'][i]),
                         data_yield=float(result['data'][valid].sum()),
                         prediction_yield=float(result['prediction'][i, valid].sum()),
                         mean_pull=float(pulls.mean()), std_pull=float(pulls.std()),
                         max_abs_pull=float(np.max(np.abs(pulls)))))
    write_csv(directory / f'{variable}_comparison.csv', rows)
    with (directory / f'{variable}_bins.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['mode', 'bin_low', 'bin_high', 'included', 'data', 'prediction',
                         'data_variance', 'prediction_variance', 'pull'])
        for i, mode in enumerate(result['modes']):
            for j in range(len(bins) - 1):
                writer.writerow([mode, bins[j], bins[j + 1], bool(valid[j]), result['data'][j],
                                 result['prediction'][i, j], result['data_variance'][j],
                                 result['prediction_variance'][i, j],
                                 result['pulls'][i, j] if valid[j] else ''])

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, layout='constrained',
                             gridspec_kw={'height_ratios': [3, 1]})
    centers = .5 * (bins[:-1] + bins[1:])
    axes[0].errorbar(centers, result['data'], yerr=np.sqrt(result['data_variance']),
                     fmt='k.', label='SR data', zorder=10)
    for i, mode in enumerate(result['modes']):
        mean = result['prediction'][i]
        error = np.sqrt(result['prediction_variance'][i])
        axes[0].stairs(mean, bins, color=f'C{i}', label=str(mode))
        axes[0].fill_between(bins, np.r_[mean - error, (mean - error)[-1]],
                            np.r_[mean + error, (mean + error)[-1]],
                            step='post', color=f'C{i}', alpha=.12)
        axes[1].plot(centers, result['pulls'][i], '.-', color=f'C{i}', linewidth=.8)
    axes[0].set(title=f'{variable}: event statistical uncertainties only', ylabel='Weighted events / bin')
    axes[0].legend(ncol=2)
    axes[1].axhline(0, color='gray', linewidth=1)
    axes[1].set(xlabel=variable, ylabel='Pull')
    fig.savefig(directory / f'{variable}_closure.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout='constrained')
    x = np.arange(len(result['modes']))
    bars = axes[0].bar(x, result['reduced_chi2'], color=[f'C{i}' for i in x])
    if log_chi2:
        if np.all(result['reduced_chi2'] > 0):
            axes[0].set_yscale('log')
        axes[0].bar_label(bars, labels=[f'{value:.3g}' for value in result['reduced_chi2']],
                          padding=3, fontsize=9)
        axes[0].margins(y=.15)
    axes[0].axhline(1, color='gray', linestyle=':')
    axes[0].set(title=f'{variable}: {result["ndof"]} common bins', ylabel=r'$\chi^2 / N_{bins}$')
    axes[1].semilogy(x, np.maximum(result['pvalue'], 1e-300), 'ko')
    if log_chi2:
        for i, value in enumerate(result['pvalue']):
            text = f'{value:.3g}' if value > 0 else '<1e-300'
            axes[1].annotate(text, (i, max(value, 1e-300)), xytext=(0, 7),
                             textcoords='offset points', ha='center', fontsize=9)
        # A larger log margin can underflow below float64 when p hits the floor.
        axes[1].margins(y=.05)
    axes[1].set(ylabel='Approx. fixed-model p-value')
    axes[1].set_xticks(x, result['modes'])
    fig.savefig(directory / f'{variable}_comparison.png', dpi=160)
    plt.close(fig)
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=CONFIG_DIR / 'config_path.yaml')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--embedding', choices=['embedding', 'no_embedding'], default='embedding')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--grouping', nargs='+', choices=['njets', 'ungrouped', 'tau_decaymode'], default=['njets'])
    parser.add_argument('--ar-comb', '--AR_comb', action='store_true',
                        help='Use AR_comb for split and 3split; requires matching exports')
    parser.add_argument('--split-corrected', action='store_true',
                        help='Use corrected columns for split only; incl/3split have no corrected plotting mode')
    parser.add_argument('--vars', choices=['small', 'large'], default='small')
    parser.add_argument('--variables', nargs='+')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    args.modes = list(dict.fromkeys(args.modes))
    args.grouping = list(dict.fromkeys(args.grouping))
    if len(args.modes) < 2:
        parser.error('Select at least two modes for comparison.')
    if 'tau_decaymode' in args.grouping and any(m.startswith('incl_') for m in args.modes):
        parser.error('Inclusive tau_decaymode FFs are unavailable; use --grouping njets or ungrouped.')
    return args


def main(argv=None):
    args = parse_args(argv)
    config = read_yaml(args.config)
    data_path = args.data or Path(config['datasets']) / args.embedding / 'combined_data_updated.feather'
    plotting = read_yaml(config['cfg_plotting'])
    variables = list(dict.fromkeys(args.variables or plotting[f'variables_set_{args.vars}']))
    bins = {var: get_bins(plotting, var) for var in variables}
    mask_paths = {mode: Path(config['masks' if mode == 'split' else f'masks_{mode}']) for mode in args.modes}
    masks = {mode: read_yaml(path) for mode, path in mask_paths.items()}
    output = args.output_dir or (Path(config['plots']) / 'chi2_tau_modes' / args.embedding
                                / ('AR_comb' if args.ar_comb else 'AR_split')
                                / ('split_corrected' if args.split_corrected else 'uncorrected'))
    print(f'Loading {data_path}', flush=True)
    frame = pd.read_feather(data_path)
    # Validate all selections and FF columns before writing comparison outputs.
    preparations = {}
    for grouping in args.grouping:
        prepared = []
        for mode in args.modes:
            try:
                prepared.append(prepare_mode(frame, masks[mode], mode, grouping,
                                             args.ar_comb, args.split_corrected))
            except (ValueError, KeyError) as exc:
                raise ValueError(f'{grouping}/{mode}: {exc}') from exc
        require_common_sr(prepared)
        preparations[grouping] = prepared

    rows, details = [], []
    for grouping, prepared in preparations.items():
        directory = output / grouping
        directory.mkdir(parents=True, exist_ok=True)
        for variable in variables:
            histograms = {mode.name: build_histograms(frame, mode, variable, bins[variable]) for mode in prepared}
            result = compare_histograms(histograms)
            current = save_variable(directory, variable, bins[variable], result)
            for row in current:
                row['grouping'] = grouping
                print(f'{grouping}/{variable}/{row["mode"]}: chi2/ndof={row["chi2"]:.3f}/{row["ndof"]}, '
                      f'p={row["pvalue_approx"]:.4g}', flush=True)
            rows.extend(current)
            details.append(dict(grouping=grouping, variable=variable,
                                excluded_bin_indices=np.flatnonzero(~result['valid']).tolist()))
    write_csv(output / 'comparison.csv', rows)
    summary = dict(data=str(data_path.resolve()), masks={m: str(p.resolve()) for m, p in mask_paths.items()},
                   modes=args.modes, ar_comb=args.ar_comb, split_corrected=args.split_corrected,
                   components={g: {m.name: m.components for m in modes} for g, modes in preparations.items()},
                   uncertainty='Event statistical sum(w^2), conditional on fixed FFs; no model/systematic uncertainty',
                   fractions='Already included in exported FF columns; export provenance must be checked separately',
                   interpretation='Each fixed prediction versus identical SR data on common bins; no parameters fitted. '
                   'P-values are approximate, especially for sparse bins. Modes and variables share events. '
                   'No pairwise significance, combined p-value or fitted-model p-value is computed.',
                   binning='Configured edges, no underflow/overflow folding; yields reported on included bins',
                   bin_masks=details, results=rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Saved comparison tables, histograms and plots to {output}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, ImportError) as exc:
        sys.exit(f'Comparison failed: {exc}')
