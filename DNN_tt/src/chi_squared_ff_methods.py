"""Compare SR data with four total-background predictions for taus=split.

    python DNN_tt/src/chi_squared_ff_methods.py --variables m_vis pt_1 pt_2 met mass_1 mass_2

Cases: DNN uncorrected, DNN corrected, NF uncorrected, classic corrected.
DNN is always grouped and uses global fractions: 0.5 times each *_raw FF.
This explicitly enforces frac=global even if final DNN columns were overwritten
by a different fraction prescription. --dnn-grouping defaults to njets; selecting
tau_decaymode changes only the DNN columns. NF always uses the njets export,
and classic uses the corrected columns without a grouping suffix.

All cases use AR_tau1/AR_tau2 and identical SR selections from masks.yaml.
NF/classic weights already include their tau combination factors. NF rejected
events must have zero exported FF weight; the keep flag does not filter SR data.
Corrected cases use the corrections already present in the input file; their
type/version cannot be inferred from column names. No inference or input writes.

The chi-square includes absolute yields and event statistical uncertainties
only, conditional on fixed FFs/corrections. Each case is tested against SR data
on common bins, with no fitted parameters. P-values are approximate, especially
for sparse bins. No pairwise significance or combined p-value is computed.
The chi2_all_variables PNG/PDF summarizes chi-square per included bin for all
variables on a linear axis, with short variable labels and no p-value panel.
Dependencies: numpy, scipy, pandas, pyarrow, PyYAML, matplotlib, mplhep (no torch needed).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chi_squared_tau_modes import (
    CONFIG_DIR, build_histograms, compare_histograms, finite_column, get_bins,
    prepare_components, process_signs, read_yaml, region_mask, require_common_sr,
    save_variable, write_csv,
)


CASES = ('dnn_uncorrected', 'dnn_corrected', 'nf_uncorrected', 'classic_corrected')


def save_summary_plot(directory, rows):
    """Use the fraction comparison's summary style for the four FF methods."""
    from chi_squared_fractions import save_summary_plot as save_comparison

    save_comparison(directory, rows, case_labels={
        'dnn_uncorrected': 'DNN uncorrected',
        'dnn_corrected': 'DNN corrected',
        'nf_uncorrected': 'NF uncorrected',
        'classic_corrected': 'Classic corrected',
    })


def method_components(case, dnn_grouping='njets'):
    """Return source columns and explicit scales for the requested case."""
    if case not in CASES:
        raise ValueError(f'Unknown FF method: {case}')
    if dnn_grouping not in ('njets', 'tau_decaymode'):
        raise ValueError('DNN must be grouped by njets or tau_decaymode.')
    if case.startswith('dnn_'):
        suffix = '_njets' if dnn_grouping == 'njets' else '_tau_dm'
        corr = '_corr' if case == 'dnn_corrected' else ''
        columns = [f'ff_dnn_tau{tau}{suffix}{corr}_raw' for tau in (1, 2)]
        scales = [0.5, 0.5]
    elif case == 'nf_uncorrected':
        columns = [f'ff_nf_tau{tau}_njets' for tau in (1, 2)]
        scales = [1., 1.]
    else:
        columns = [f'ff_classic_tau{tau}_corr' for tau in (1, 2)]
        scales = [1., 1.]
    return list(zip(('AR_tau1', 'AR_tau2'), columns)), scales


def validate_nf_export(frame, config):
    """Require the complete NF export and its finite zero-weight rejection convention."""
    relevant = process_signs(frame, config) != 0
    components, _ = method_components('nf_uncorrected')
    counts = {}
    for region, column in components:
        selected = region_mask(frame, config, region) & relevant
        flag = f'{column}_kept'
        if column not in frame.columns or flag not in frame.columns:
            raise ValueError(f'Missing NF export {column!r} or {flag!r}; run '
                             'Normalizing_Flow_tt/src/NF_ff_calculation.py first.')
        weights = finite_column(frame, column, selected)
        kept = finite_column(frame, flag, selected)
        if not np.all(np.isin(kept, [0, 1])):
            raise ValueError(f'{flag} must contain boolean/0/1 values in selected AR events.')
        if np.any(weights[kept == 0] != 0):
            raise ValueError(f'{column}: rejected NF events must have zero prediction weight; '
                             'rerun Normalizing_Flow_tt/src/NF_ff_calculation.py.')
        counts[region] = dict(selected=int(selected.sum()), kept=int(kept.sum()),
                              rejected=int(np.sum(kept == 0)))
    return counts


def prepare_method(frame, config, case, dnn_grouping='njets'):
    components, scales = method_components(case, dnn_grouping)
    if case == 'nf_uncorrected':
        validate_nf_export(frame, config)
    return prepare_components(frame, config, case, components, scales)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=CONFIG_DIR / 'config_path.yaml')
    parser.add_argument('--data', type=Path, help='Feather file containing all four FF exports')
    parser.add_argument('--masks', type=Path, help='Override the split masks.yaml')
    parser.add_argument('--embedding', choices=['embedding', 'no_embedding'], default='embedding')
    parser.add_argument('--dnn-grouping', choices=['njets', 'tau_decaymode'], default='njets',
                        help='Grouped DNN export; NF always uses its njets export')
    parser.add_argument('--vars', choices=['small', 'large'], default='small')
    parser.add_argument('--variables', nargs='+', help='Explicit list instead of --vars')
    parser.add_argument('--output-dir', type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = read_yaml(args.config)
    data_path = args.data or Path(config['datasets']) / args.embedding / 'combined_data_updated.feather'
    masks_path = args.masks or Path(config['masks'])
    masks = read_yaml(masks_path)
    plotting = read_yaml(config['cfg_plotting'])
    variables = list(dict.fromkeys(args.variables or plotting[f'variables_set_{args.vars}']))
    bins = {var: get_bins(plotting, var) for var in variables}
    output = args.output_dir or (Path(config['plots']) / 'chi2_ff_methods' / args.embedding
                                / 'AR_split' / f'dnn_{args.dnn_grouping}_global')
    print(f'Loading {data_path}', flush=True)
    frame = pd.read_feather(data_path)
    prepared = []
    for case in CASES:
        try:
            prepared.append(prepare_method(frame, masks, case, args.dnn_grouping))
        except (ValueError, KeyError) as exc:
            raise ValueError(f'{case}: {exc}') from exc
    require_common_sr(prepared)
    nf_acceptance = validate_nf_export(frame, masks)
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
    components = {}
    for case in CASES:
        sources, scales = method_components(case, args.dnn_grouping)
        components[case] = [dict(region=region, column=column, scale=scale)
                            for (region, column), scale in zip(sources, scales)]
    summary = dict(data=str(data_path.resolve()), masks=str(masks_path.resolve()), cases=list(CASES),
                   taus='split', ar_comb=False,
                   dnn=dict(frac='global', dnn_grouped=True, grouping=args.dnn_grouping,
                            fractions=[0.5, 0.5], source='Explicitly applied to raw FF columns'),
                   nf=dict(corrected=False, grouping='njets', acceptance=nf_acceptance),
                   classic=dict(corrected=True), components=components,
                   corrections='Uses stored corrected exports; correction type/version is not encoded in columns',
                   uncertainty='Event statistical sum(w^2), conditional on fixed FFs/corrections; no systematics',
                   interpretation='Each fixed prediction versus identical SR data on common bins. Absolute yields; '
                   'no fitted parameters. P-values are approximate. Cases and variables share events; '
                   'no pairwise significance or combined p-value is computed.',
                   binning='Configured edges; no underflow/overflow folding; yields reported on included bins',
                   bin_masks=bin_masks, results=rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Saved comparison tables, histograms and plots to {output}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, ImportError) as exc:
        sys.exit(f'Comparison failed: {exc}')
