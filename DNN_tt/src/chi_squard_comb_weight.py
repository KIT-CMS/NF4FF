"""Scan global tau-combination fractions for the tt split control plots.

Example (from the repository root, in an environment with the project dependencies)::

    python DNN_tt/src/chi_squard_comb_weight.py --grouping njets --variables m_vis pt_1 pt_2

The input must contain split DNN *_raw columns from ff_calculation.py. These
are already clipped, but have no combination fraction. No input is modified.
Only event statistical uncertainties are included, conditional on fixed FFs
and independent process/SR/AR samples. Model and systematic uncertainties,
including correlations from training or shared normalizations, are not included.
P-values use a Gaussian approximation, which can fail for sparse weighted bins.
Different variables share events: their p-values must not be combined as if
independent. The minimum on the grid is a diagnostic, not a calibrated fit.
"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2


BACKGROUNDS = ('diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets')
CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'


@dataclass
class Templates:
    data: np.ndarray
    data_variance: np.ndarray
    background: np.ndarray
    background_variance: np.ndarray
    tau1: np.ndarray
    tau2: np.ndarray
    variance1: np.ndarray
    variance2: np.ndarray
    covariance12: np.ndarray

    def prediction(self, fraction):
        f = float(fraction)
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError('The tau1 fraction must be between 0 and 1.')
        mean = self.background + f * self.tau1 + (1 - f) * self.tau2
        variance = (self.background_variance + f**2 * self.variance1
                    + (1 - f)**2 * self.variance2
                    + 2 * f * (1 - f) * self.covariance12)
        return mean, variance


def ff_columns(grouping, corrected=False):
    suffix = {'ungrouped': '', 'njets': '_njets', 'tau_decaymode': '_tau_dm'}[grouping]
    correction = '_corr' if corrected else ''
    return tuple(f'ff_dnn_tau{tau}{suffix}{correction}_raw' for tau in (1, 2))


def event_arrays(frame, variable, ff_column=None):
    """Reject missing/NaN FF exports instead of silently dropping events."""
    columns = [variable, 'weight'] + ([ff_column] if ff_column else [])
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}. Generate the matching split '
                         'FF export with ff_calculation.py first.')
    arrays = [np.asarray(frame[column], dtype=float) for column in columns]
    for column, array in zip(columns, arrays):
        if not np.all(np.isfinite(array)):
            raise ValueError(f'{column} contains non-finite values in the selected '
                             'region. Check the FF export and AR_comb setting.')
    values, weights = arrays[:2]
    if ff_column:
        weights = weights * arrays[2]
    if not np.all(np.isfinite(weights)):
        raise ValueError('Non-finite event weights after applying fake factors.')
    return values, weights


def histogram(values, weights, bins):
    return np.histogram(values, bins=bins, weights=weights)[0]


def build_templates(df, variable, bins, columns, ar_comb=False):
    """Use exactly the SR stack and AR subtraction of plot_closure.

    For AR_comb, the cross moment retains the covariance of two FF predictions
    on the same event. Subtraction signs disappear in all variance terms.
    """
    arrays = [np.zeros(len(bins) - 1) for _ in range(9)]
    result = Templates(*arrays)
    for process in ('data', *BACKGROUNDS):
        view = df[process]
        values, weights = event_arrays(view.SR, variable)
        counts = histogram(values, weights, bins)
        variance = histogram(values, weights**2, bins)
        if process == 'data':
            result.data += counts
            result.data_variance += variance
        else:
            result.background += counts
            result.background_variance += variance

        sign = 1 if process == 'data' else -1
        ar1 = view.AR_comb if ar_comb else view.AR_tau1
        ar2 = view.AR_comb if ar_comb else view.AR_tau2
        x1, w1 = event_arrays(ar1, variable, columns[0])
        x2, w2 = event_arrays(ar2, variable, columns[1])
        result.tau1 += sign * histogram(x1, w1, bins)
        result.tau2 += sign * histogram(x2, w2, bins)
        result.variance1 += histogram(x1, w1**2, bins)
        result.variance2 += histogram(x2, w2**2, bins)
        if ar_comb:
            result.covariance12 += histogram(x1, w1 * w2, bins)
    return result


def scan_fractions(templates, fractions):
    fractions = np.asarray(fractions, dtype=float)
    if fractions.ndim != 1 or not len(fractions):
        raise ValueError('Supply a nonempty one-dimensional fraction grid.')
    predictions, model_variances = zip(*(templates.prediction(f) for f in fractions))
    predictions, model_variances = np.asarray(predictions), np.asarray(model_variances)
    variances = model_variances + templates.data_variance
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(variances)):
        raise ValueError('Non-finite histogram contents or variances.')
    if np.any(variances < 0):
        raise ValueError('Negative residual variance.')
    # Use the same bins at every point so the scan compares the same statistic.
    valid = np.all(variances > 0, axis=0)
    if not np.any(valid):
        raise ValueError('No bins have positive variance across the entire scan.')
    residual = templates.data - predictions
    if np.any((variances == 0) & (residual != 0)):
        raise ValueError('A nonzero residual has zero variance; cannot evaluate chi-square.')
    pulls = np.full_like(predictions, np.nan)
    pulls[:, valid] = residual[:, valid] / np.sqrt(variances[:, valid])
    statistic = np.sum(pulls[:, valid]**2, axis=1)
    ndof = int(valid.sum())  # Each point is a fixed-fraction, absolute-yield test.
    return dict(fractions=fractions, prediction=predictions,
                model_variance=model_variances, residual_variance=variances,
                valid=valid, pulls=pulls, chi2=statistic, ndof=ndof,
                reduced_chi2=statistic / ndof, pvalue=chi2.sf(statistic, ndof))


def get_bins(config, variable):
    spec = config['bins_by_variable'][variable]
    if len(spec) == 3:
        bins = np.linspace(float(spec[0]), float(spec[1]), int(spec[2]))
    else:
        bins = np.asarray(spec, dtype=float)
    if len(bins) < 2 or not np.all(np.isfinite(bins)) or np.any(np.diff(bins) <= 0):
        raise ValueError(f'Invalid bin edges for {variable}.')
    return bins


def save_variable(output, variable, label, bins, templates, scan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    f = scan['fractions']
    best = int(np.argmin(scan['chi2']))
    nominal = int(np.flatnonzero(f == 0.5)[0])
    np.savez_compressed(output / f'{variable}_histograms.npz', bins=bins,
                        data=templates.data, data_variance=templates.data_variance,
                        **scan)
    with (output / f'{variable}_scan.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['fraction_tau1', 'fraction_tau2', 'chi2', 'ndof_fixed',
                         'reduced_chi2_fixed', 'pvalue_fixed_approx',
                         'mean_pull', 'std_pull', 'max_abs_pull'])
        for i, fraction in enumerate(f):
            pulls = scan['pulls'][i, scan['valid']]
            writer.writerow([fraction, 1 - fraction, scan['chi2'][i], scan['ndof'],
                             scan['reduced_chi2'][i], scan['pvalue'][i],
                             pulls.mean(), pulls.std(), np.max(np.abs(pulls))])

    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True, layout='constrained')
    axes[0].plot(f, scan['reduced_chi2'])
    axes[0].set_ylabel(r'$\chi^2 / N_{\mathrm{bins}}$')
    axes[0].set_title(f'{variable}: event statistical uncertainties only')
    axes[1].semilogy(f, np.maximum(scan['pvalue'], 1e-300))
    axes[1].set_ylabel('Approx. fixed-fraction p-value')
    axes[1].set_xlabel(r'Tau1 fraction $f$ (tau2: $1-f$)')
    for ax in axes:
        ax.axvline(0.5, color='gray', linestyle=':', label='Nominal 0.5')
        ax.axvline(f[best], color='C1', linestyle='--', label=f'Grid minimum {f[best]:.3f}')
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.savefig(output / f'{variable}_scan.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                             height_ratios=[3, 1], layout='constrained')
    centers = (bins[:-1] + bins[1:]) / 2
    axes[0].errorbar(centers, templates.data, yerr=np.sqrt(templates.data_variance),
                     fmt='k.', label='SR data')
    for idx, color, name in [(nominal, 'C0', 'Nominal'), (best, 'C1', 'Grid minimum')]:
        mean = scan['prediction'][idx]
        error = np.sqrt(scan['model_variance'][idx])
        axes[0].stairs(mean, bins, color=color, label=f'{name}: f={f[idx]:.3f}')
        axes[0].fill_between(bins, np.r_[mean - error, (mean - error)[-1]],
                            np.r_[mean + error, (mean + error)[-1]],
                            step='post', color=color, alpha=0.15)
        axes[1].plot(centers, scan['pulls'][idx], '.', color=color)
    axes[0].set_ylabel('Weighted events / bin')
    axes[0].set_title('Total background prediction; statistical bands')
    axes[0].legend()
    axes[1].axhline(0, color='gray', linewidth=1)
    axes[1].set_ylabel('Pull')
    axes[1].set_xlabel(label)
    fig.savefig(output / f'{variable}_closure.png', dpi=160)
    plt.close(fig)

    # N-1 is only an approximate calibration for an identifiable interior fit.
    identifiable = not np.allclose(templates.tau1[scan['valid']], templates.tau2[scan['valid']])
    interior = 0 < best < len(f) - 1
    fitted_ndof = scan['ndof'] - 1
    fitted_p = (float(chi2.sf(scan['chi2'][best], fitted_ndof))
                if identifiable and interior and fitted_ndof > 0 else None)
    return dict(variable=variable, best_grid_fraction=float(f[best]),
                minimum_chi2=float(scan['chi2'][best]),
                nominal_chi2=float(scan['chi2'][nominal]),
                nominal_pvalue_approx=float(scan['pvalue'][nominal]),
                ndof_fixed=scan['ndof'], ndof_fitted_approx=fitted_ndof,
                minimum_pvalue_fitted_approx=fitted_p,
                minimum_at_scan_boundary=not interior, fraction_identifiable=identifiable,
                excluded_bin_indices=np.flatnonzero(~scan['valid']).tolist())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=CONFIG_DIR / 'config_path.yaml')
    parser.add_argument('--data', type=Path, help='Override combined_data_updated.feather')
    parser.add_argument('--masks', type=Path, help='Override the tt split region masks')
    parser.add_argument('--embedding', choices=['embedding', 'no_embedding'], default='embedding')
    parser.add_argument('--grouping', nargs='+', choices=['njets', 'tau_decaymode', 'ungrouped'],
                        default=['njets', 'tau_decaymode'])
    parser.add_argument('--corrected', action='store_true', help='Use *_corr_raw fake factors')
    parser.add_argument('--ar-comb', '--AR_comb', action='store_true',
                        help='Both FFs on AR_comb; requires an AR_comb FF export')
    parser.add_argument('--vars', choices=['small', 'large'], default='small')
    parser.add_argument('--variables', nargs='+', help='Explicit variables instead of --vars')
    parser.add_argument('--fraction-min', type=float, default=0.0)
    parser.add_argument('--fraction-max', type=float, default=1.0)
    parser.add_argument('--fraction-points', type=int, default=101)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.fraction_min < args.fraction_max <= 1:
        parser.error('Require 0 <= fraction-min < fraction-max <= 1.')
    if not args.fraction_min <= 0.5 <= args.fraction_max:
        parser.error('The scan range must include the nominal fraction 0.5.')
    if args.fraction_points < 2:
        parser.error('fraction-points must be at least 2.')
    return args


def main(argv=None):
    args = parse_args(argv)
    # Import only when running: the numerical helpers need no torch/ROOT stack.
    from classes.Loading import load_config, load_data, load_labels

    cfg = load_config(args.config)
    data_path = args.data or Path(cfg['datasets']) / args.embedding / 'combined_data_updated.feather'
    masks_path = args.masks or Path(cfg['masks'])
    plotting = load_config(cfg['cfg_plotting'])
    labels = load_labels(cfg['labels']).get('tt', {})
    variables = args.variables or plotting[f'variables_set_{args.vars}']
    bins_by_var = {var: get_bins(plotting, var) for var in variables}
    fractions = np.unique(np.r_[np.linspace(args.fraction_min, args.fraction_max,
                                           args.fraction_points), 0.5])
    output = args.output_dir or (Path(cfg['plots']) / 'tau_split' / 'chi2_global_fraction'
                                / args.embedding / ('AR_comb' if args.ar_comb else 'AR_split')
                                / ('corrected' if args.corrected else 'uncorrected'))
    print(f'Loading {data_path}', flush=True)
    df = load_data(data_path, masks_path)
    summaries = []
    for grouping in dict.fromkeys(args.grouping):
        columns = ff_columns(grouping, args.corrected)
        directory = output / grouping
        directory.mkdir(parents=True, exist_ok=True)
        for variable, bins in bins_by_var.items():
            templates = build_templates(df, variable, bins, columns, args.ar_comb)
            scan = scan_fractions(templates, fractions)
            summary = save_variable(directory, variable, labels.get(variable, variable),
                                    bins, templates, scan)
            summary.update(grouping=grouping, ff_columns=list(columns))
            summaries.append(summary)
            print(f'{grouping}/{variable}: grid minimum f={summary["best_grid_fraction"]:.3f}, '
                  f'chi2={summary["minimum_chi2"]:.3f}, bins={scan["ndof"]}, '
                  f'excluded={len(summary["excluded_bin_indices"])}', flush=True)
    metadata = dict(data=str(data_path.resolve()), masks=str(masks_path.resolve()),
                    corrected=args.corrected, ar_comb=args.ar_comb,
                    binning='Configured edges; underflow/overflow excluded as in control plots',
                    uncertainties='Event statistics only; fixed fake factors; independent samples',
                    interpretation='Fixed-point p-values are approximate. Grid minima and N-1 '
                    'p-values are diagnostic; boundaries, sparse bins and fitting require toy '
                    'calibration. Variables share events; no combined p-value is computed.',
                    results=summaries)
    (output / 'summary.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(f'Saved scans, histograms, pulls and plots to {output}', flush=True)


if __name__ == '__main__':
    main()
