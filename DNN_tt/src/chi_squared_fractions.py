"""Compare global and DNN fractions against identical observed SR data.

    python DNN_tt/src/chi_squared_fractions.py --variables m_vis pt_1 pt_2 met

Fixed configuration: taus=split, dnn_grouped=True, corrected=False, mode=dnn,
AR_comb=False. Defaults to njets grouping; --grouping tau_decaymode is optional.
Reconstructs both predictions from uncorrected *_raw FFs: global uses 0.5 per
tau, DNN uses each tau's stored fraction_dnn column (already its class
probability, so do NOT complement the tau2 column or multiply by another 0.5).
For tau_decaymode ONLY, the current calculate_fake_factor_frac implementation
also multiplies DNN weights by 1/3; this comparison preserves that behavior.

Requires a split/grouped frac=DNN export from ff_calculation.py containing raw
FFs and fractions for all selected AR data/background events. Final FF columns
are ignored, so a separate global export is unnecessary. Stored fractions must
belong to the intended classifier/export; column names do not record provenance.
No training, inference, or writes to the input Feather file occur.

Each total prediction is SR backgrounds plus AR data minus AR backgrounds,
weighted with the chosen FFs. Absolute-yield chi-square uses event statistical
sum(w^2), conditional on fixed FFs/fractions, with common usable bins and no
fitted parameters. Approximate p-values exclude FF/fraction systematics. These
are two goodness-of-fit tests, not a significance test of their difference;
variables share events and their chi-squares must not simply be added.
The additional chi2_all_variables PNG/PDF compares chi-square per degree of
freedom (per included bin here) on a linear axis, with no p-value panel.
"""

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import sys
import mplhep as hep

import numpy as np
import pandas as pd

from chi_squared_tau_modes import (
    CONFIG_DIR, build_histograms, compare_histograms, finite_column, get_bins,
    prepare_components, process_signs, read_yaml, region_mask, require_common_sr,
    save_variable, write_csv,
)


CASES = ('global', 'DNN')


def fraction_sources(grouping='njets'):
    """Column names and DNN scale matching calculate_fake_factor_frac."""
    if grouping not in ('njets', 'tau_decaymode'):
        raise ValueError('Grouped FFs require njets or tau_decaymode.')
    suffix = 'njets' if grouping == 'njets' else 'tau_dm'
    scale = 1. if grouping == 'njets' else 1. / 3.
    return [dict(region=f'AR_tau{tau}', raw_column=f'ff_dnn_tau{tau}_{suffix}_raw',
                 fraction_column=f'fraction_dnn_{tau}_{suffix}',
                 global_scale=0.5, dnn_scale=scale) for tau in (1, 2)]


def prepare_fraction(frame, config, case, grouping='njets'):
    if case not in CASES:
        raise ValueError(f'Unknown fraction prescription: {case}')
    sources = fraction_sources(grouping)
    if case == 'global':
        return prepare_components(frame, config, case,
                                  [(s['region'], s['raw_column']) for s in sources],
                                  [s['global_scale'] for s in sources])
    relevant = process_signs(frame, config) != 0
    # Shallow copy plus new columns: never modify the caller's FFs or fractions.
    weighted = frame.copy(deep=False)
    components = []
    for source in sources:
        selected = region_mask(frame, config, source['region']) & relevant
        column = source['fraction_column']
        if column not in frame.columns:
            raise ValueError(f'Missing {column!r}; export taus=split, dnn_grouped=True, '
                             'frac=DNN with DNN_tt/src/ff_calculation.py first.')
        fraction = finite_column(frame, column, selected)
        if np.any((fraction < 0) | (fraction > 1)):
            raise ValueError(f'{column} must be a probability in [0, 1] in selected AR events.')
        raw = finite_column(frame, source['raw_column'], selected)
        values = np.full(len(frame), np.nan)
        values[selected] = raw * fraction * source['dnn_scale']
        temporary = f'_chi2_fraction_{source["region"]}'
        weighted[temporary] = values
        components.append((source['region'], temporary))
    return prepare_components(weighted, config, case, components)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=CONFIG_DIR / 'config_path.yaml')
    parser.add_argument('--data', type=Path, help='Feather file with raw FFs and exported DNN fractions')
    parser.add_argument('--masks', type=Path, help='Override the split masks.yaml')
    parser.add_argument('--embedding', choices=['embedding', 'no_embedding'], default='embedding')
    parser.add_argument('--grouping', choices=['njets', 'tau_decaymode'], default='njets')
    parser.add_argument('--vars', choices=['small', 'large'], default='small')
    parser.add_argument('--variables', nargs='+', help='Explicit list instead of --vars')
    parser.add_argument('--output-dir', type=Path)
    return parser.parse_args(argv)


def CMS_CHANNEL_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        r"$\mathrm{\tau_h\tau_h}$",
        fontsize=18,
        loc="left",
        #fontproperties="Tex Gyre Heros"
    )

def CMS_CATEGORY_TITLE(ax, title="", *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        title,
        #fontsize=10,
        loc="center",
        #fontproperties="Tex Gyre Heros"
    )

def CMS_LUMI_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        r"59.8 $\mathrm{fb}^{-1}$ (2018, 13 TeV)",
        fontsize=18,
        loc="right",
        #fontproperties="Tex Gyre Heros"
    )

def CMS_LABEL(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    return ax.text(
        0.025, 0.95,
        "Private work (CMS data/simulation)",
        fontsize=20,
        verticalalignment='top',
        style ="italic",
        fontproperties="Tex Gyre Heros:italic",
        bbox=dict(facecolor="white", alpha=0, edgecolor="white", boxstyle="round,pad=0.5"),
        transform=ax.transAxes
    )


def save_summary_plot(directory, rows, *, case_labels=None):
    """Show chi-square/ndof for every variable, with one series per case."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hep.style.use(hep.style.CMS)

    if case_labels is None:
        case_labels = {'global': 'fixed weight', 'DNN': 'event-dependant weight'}
    cases = list(case_labels)
    variables = list(dict.fromkeys(row['variable'] for row in rows))
    labels_path = Path(__file__).resolve().parents[2] / 'Normalizing_Flow_tt' / 'configs' / 'labels_short.yaml'
    labels = read_yaml(labels_path)['tt']
    values = {(row['variable'], row['mode']): float(row['reduced_chi2']) for row in rows}
    x = np.arange(len(variables))
    width_per_case = .6 if len(cases) > 2 else .45
    fig, ax = plt.subplots(figsize=(max(10, width_per_case * len(cases) * len(variables)), 7),
                           layout='constrained')
    width = .72 / len(cases)

    CMS_LABEL(ax)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)
    for i, case in enumerate(cases):
        bars = ax.bar(x + (i - (len(cases) - 1) / 2) * width,
                      [values[var, case] for var in variables],
                      width=width, label=case_labels[case], color=f'C{i}')
        # Stagger adjacent labels when four methods have similar values.
        padding = 3 + 12 * (i % 2) if len(cases) > 2 else 3
        ax.bar_label(bars, fmt='%.2f', padding=padding, fontsize=12)
    ax.set_xticks(x, [labels.get(var, var) for var in variables], rotation=45 if len(variables) > 8 else 0,
                  ha='right' if len(variables) > 8 else 'center')
    ax.set(xlabel='Variable', ylabel=r'$\chi^2/N_{\mathrm{bins}}$', ylim=(0, None))
    ax.xaxis.label.set_size(16)
    ax.yaxis.label.set_size(16)
    ax.tick_params(axis='both', labelsize=13)
    ax.tick_params(axis='x', labelsize=18)
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.margins(y=.15)
    if len(cases) > 2:
        # set(ylim=...) disables autoscaling; reserve legend space explicitly.
        ax.set_ylim(0, 1.45 * max(max(values.values()), 1.))
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.25)
    ax.legend(fontsize=14, loc='upper left', bbox_to_anchor=(.025, .90), borderaxespad=0,
              ncol=2 if len(cases) > 2 else 1)
    for extension in ('png', 'pdf'):
        fig.savefig(directory / f'chi2_all_variables.{extension}', dpi=160)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    config = read_yaml(args.config)
    data_path = args.data or Path(config['datasets']) / args.embedding / 'combined_data_updated.feather'
    masks_path = args.masks or Path(config['masks'])
    masks = read_yaml(masks_path)
    plotting = read_yaml(config['cfg_plotting'])
    variables = list(dict.fromkeys(args.variables or plotting[f'variables_set_{args.vars}']))
    bins = {var: get_bins(plotting, var) for var in variables}
    output = args.output_dir or (Path(config['plots']) / 'chi2_fractions' / args.embedding
                                / 'AR_split' / 'uncorrected' / args.grouping)
    if args.grouping == 'tau_decaymode':
        print('NOTE: preserving the extra DNN fraction factor 1/3 currently applied '
              'by calculate_fake_factor_frac for tau_dm.', flush=True)
    print(f'Loading {data_path}', flush=True)
    frame = pd.read_feather(data_path)
    prepared = [prepare_fraction(frame, masks, case, args.grouping) for case in CASES]
    require_common_sr(prepared)
    output.mkdir(parents=True, exist_ok=True)
    rows, bin_masks = [], []
    for variable in variables:
        histograms = {p.name: build_histograms(frame, p, variable, bins[variable]) for p in prepared}
        result = compare_histograms(histograms)
        current = save_variable(output, variable, bins[variable], result, log_chi2=True)
        rows.extend(current)
        bin_masks.append(dict(variable=variable,
                              excluded_bin_indices=np.flatnonzero(~result['valid']).tolist()))
        for row in current:
            print(f'{variable}/{row["mode"]}: chi2/ndof={row["chi2"]:.3f}/{row["ndof"]}, '
                  f'p={row["pvalue_approx"]:.4g}', flush=True)
    write_csv(output / 'comparison.csv', rows)
    save_summary_plot(output, rows)
    summary = dict(data=str(data_path.resolve()), masks=str(masks_path.resolve()),
                   mode='dnn', taus='split', dnn_grouped=True, corrected=False, ar_comb=False,
                   grouping=args.grouping, fractions=list(CASES), components=fraction_sources(args.grouping),
                   provenance='Raw FFs and stored DNN fractions; classifier/version not encoded in columns',
                   dnn_convention='Uses each tau class probability directly; tau_decaymode additionally '
                   'uses 1/3 to match current calculate_fake_factor_frac',
                   uncertainty='Event statistical sum(w^2), conditional on fixed FFs/fractions; no systematics',
                   interpretation='Each fixed total prediction versus identical SR data on common bins. '
                   'Absolute yields; no fitted parameters. Approximate p-values. No pairwise significance '
                   'or combined test across variables.',
                   binning='Configured edges; no underflow/overflow folding; yields on included bins',
                   bin_masks=bin_masks, results=rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Saved comparison tables, histograms and plots to {output}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, ImportError) as exc:
        sys.exit(f'Comparison failed: {exc}')
