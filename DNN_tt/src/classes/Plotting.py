import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import FuncFormatter
import mplhep as hep
from collections.abc import Iterable

import torch as t

from classes.Fraction_factor import fraction_in_bins, _build_group_masks
from classes.NeuralNetworks import load_model, FoldCombinedDNN
from classes.DataHandling import test_data
from classes.Yield_correction_qcd import calculate_qcd_yield_corrections

def _format_x_tick(value, position):
    """Show at most two decimal places without trailing zeros or negative zero."""
    label = f"{value:.2f}".rstrip('0').rstrip('.')
    return '0' if label == '-0' else label


def _format_event_axes(ax):
    """Limit x decimals and place the scientific y multiplier left of the title."""
    ax.xaxis.set_major_formatter(FuncFormatter(_format_x_tick))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True, useOffset=False)
    tick_label = ax.get_yticklabels()[0]
    offset = ax.yaxis.get_offset_text()
    # Match tick-label x positioning while retaining the exponent's vertical position.
    offset.set(
        x=tick_label.get_position()[0], ha='right',
        transform=blended_transform_factory(tick_label.get_transform(), offset.get_transform()),
    )
    ax.yaxis.labelpad = 15


def _align_closure_ylabels(fig, axes):
    """Keep panel labels aligned and left of the scientific-notation multiplier."""
    for ax in axes:
        ax.yaxis.labelpad = 15
    fig.align_ylabels(axes)


def CMS_CHANNEL_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        r"$\mathrm{\tau_h\tau_h}$",
        #fontsize=20,
        loc="left",
        #fontproperties="Tex Gyre Heros"
    )

def CMS_CATEGORY_TITLE(ax, title="tau_DM: inclusive", *args, **kwargs):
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
        #fontsize=20,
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


def validate_nf_weights(df, grouping='njets'):
    """Reject incomplete exports before NaN weights enter the histogram stack."""
    suffix = '_njets' if grouping == 'njets' else ''
    for process in ('data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets'):
        for tau in (1, 2):
            frame = getattr(df[process], f'AR_tau{tau}')
            if not len(frame):
                continue
            column = f'ff_nf_tau{tau}{suffix}'
            if column not in frame.columns or f'{column}_kept' not in frame.columns:
                raise ValueError(f'Missing NF export for {process}, AR_tau{tau}; '
                                 'rerun Normalizing_Flow_tt/src/NF_ff_calculation.py')
            invalid = ~np.isfinite(frame[column].to_numpy())
            if invalid.any():
                raise ValueError(f'{process}, AR_tau{tau}: {invalid.sum()} invalid {column} weights; '
                                 'rerun Normalizing_Flow_tt/src/NF_ff_calculation.py')


def _nf_distribution_frame(frame, column, clipped=True):
    """Show physical FFs, excluding rejected events from clipped distributions."""
    frame = frame.copy()
    if clipped:
        frame = frame.loc[frame[f'{column}_kept'].eq(True)].copy()
    # Stored weights include 0.5 for combining taus; the FF itself does not.
    frame[column] = 2.0 * frame[column]
    return frame


def _nf_distribution_bins(*values):
    finite = np.concatenate([np.asarray(value, dtype=float) for value in values])
    finite = finite[np.isfinite(finite)]
    return np.linspace(0, max(1.25, float(finite.max()) if finite.size else 0), 51)


def estimate_jet_fakes(
	df,
	bins,
	var,
	ff_var_tau1,
    ff_var_tau2,
    AR_comb=False,
):

    if AR_comb:
        counts = {}
        variances = {}

        processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']

        for proc in processes:
            ar = df[proc].AR_comb

            weights = ar.weight * (ar[ff_var_tau1] + ar[ff_var_tau2])

            counts[proc], _ = np.histogram(ar[var], bins=bins, weights=weights)
            variances[proc], _ = np.histogram(ar[var], bins=bins, weights=weights**2)

        jet_fakes = counts['data'] - sum(counts[proc] for proc in processes[1:])
        var_jet_fakes = sum(variances.values())

        return jet_fakes, var_jet_fakes
    
    counts_tau1 = {}
    counts_tau2 = {}
    variance_tau1 = {}
    variance_tau2 = {}

    list_processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']
    for proc in list_processes:
        counts_tau1[proc], _ = np.histogram(df[proc].AR_tau1[var], weights = df[proc].AR_tau1.weight * df[proc].AR_tau1[ff_var_tau1], bins = bins)
        variance_tau1[proc], _ = np.histogram(df[proc].AR_tau1[var], weights = (df[proc].AR_tau1.weight * df[proc].AR_tau1[ff_var_tau1])**2, bins = bins)
        
        counts_tau2[proc], _ = np.histogram(df[proc].AR_tau2[var], weights = df[proc].AR_tau2.weight * df[proc].AR_tau2[ff_var_tau2], bins = bins)
        variance_tau2[proc], _ = np.histogram(df[proc].AR_tau2[var], weights = (df[proc].AR_tau2.weight * df[proc].AR_tau2[ff_var_tau2])**2, bins = bins)

    jet_fakes_tau1 = counts_tau1['data'] - counts_tau1['diboson'] - counts_tau1['DYjets'] - counts_tau1['ST'] - counts_tau1['embedding'] - counts_tau1['ttbar'] - counts_tau1['wjets']
    var_jet_fakes_tau1 = variance_tau1['data'] + variance_tau1['diboson'] + variance_tau1['DYjets'] + variance_tau1['ST'] + variance_tau1['embedding'] + variance_tau1['ttbar'] + variance_tau1['wjets']

    jet_fakes_tau2 = counts_tau2['data'] - counts_tau2['diboson'] - counts_tau2['DYjets'] - counts_tau2['ST'] - counts_tau2['embedding'] - counts_tau2['ttbar'] - counts_tau2['wjets']
    var_jet_fakes_tau2 = variance_tau2['data'] + variance_tau2['diboson'] + variance_tau2['DYjets'] + variance_tau2['ST'] + variance_tau2['embedding'] + variance_tau2['ttbar'] + variance_tau2['wjets']

    jet_fakes = jet_fakes_tau1 + jet_fakes_tau2 #0.5 * (jet_fakes_tau1 + jet_fakes_tau2)
    var_jet_fakes  = var_jet_fakes_tau1 + var_jet_fakes_tau2

    return jet_fakes, var_jet_fakes

def estimate_jet_fakes_incl(
	df,
	bins,
	var,
	ff_var
):
    counts = {}
    variance = {}

    list_processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']
    for proc in list_processes:
        counts[proc], _ = np.histogram(df[proc].AR[var], weights = df[proc].AR.weight * df[proc].AR[ff_var], bins = bins)
        variance[proc], _ = np.histogram(df[proc].AR[var], weights = (df[proc].AR.weight * df[proc].AR[ff_var])**2, bins = bins)

    jet_fakes = counts['data'] - counts['diboson'] - counts['DYjets'] - counts['ST'] - counts['embedding'] - counts['ttbar'] - counts['wjets']
    var_jet_fakes = variance['data'] + variance['diboson'] + variance['DYjets'] + variance['ST'] + variance['embedding'] + variance['ttbar'] + variance['wjets']

    return jet_fakes, var_jet_fakes

def estimate_jet_fakes_3split(
	df,
	bins,
	var,
	ff1,
    ff2,
    ff3,
    AR_comb=False,
):

    if AR_comb:
        counts = {}
        variances = {}

        processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']

        for proc in processes:
            ar = df[proc].AR_comb

            weights = ar.weight * (ar[ff1] + ar[ff2] + ar[ff3])

            counts[proc], _ = np.histogram(ar[var], bins=bins, weights=weights)
            variances[proc], _ = np.histogram(ar[var], bins=bins, weights=weights**2)

        jet_fakes = counts['data'] - sum(counts[proc] for proc in processes[1:])
        var_jet_fakes = sum(variances.values())

        return jet_fakes, var_jet_fakes
    
    counts_tau1 = {}
    counts_tau2 = {}
    counts_3 = {}

    variance_tau1 = {}
    variance_tau2 = {}
    variance_3 = {}

    list_processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']
    for proc in list_processes:
        counts_tau1[proc], _ = np.histogram(df[proc].AR_1[var], weights = df[proc].AR_1.weight * df[proc].AR_1[ff1], bins = bins)
        variance_tau1[proc], _ = np.histogram(df[proc].AR_1[var], weights = (df[proc].AR_1.weight * df[proc].AR_1[ff1])**2, bins = bins)
        
        counts_tau2[proc], _ = np.histogram(df[proc].AR_2[var], weights = df[proc].AR_2.weight * df[proc].AR_2[ff2], bins = bins)
        variance_tau2[proc], _ = np.histogram(df[proc].AR_2[var], weights = (df[proc].AR_2.weight * df[proc].AR_2[ff2])**2, bins = bins)

        counts_3[proc], _ = np.histogram(df[proc].AR_3[var], weights = df[proc].AR_3.weight * df[proc].AR_3[ff3], bins = bins)
        variance_3[proc], _ = np.histogram(df[proc].AR_3[var], weights = (df[proc].AR_3.weight * df[proc].AR_3[ff3])**2, bins = bins)

    jet_fakes_tau1 = counts_tau1['data'] - counts_tau1['diboson'] - counts_tau1['DYjets'] - counts_tau1['ST'] - counts_tau1['embedding'] - counts_tau1['ttbar'] - counts_tau1['wjets']
    var_jet_fakes_tau1 = variance_tau1['data'] + variance_tau1['diboson'] + variance_tau1['DYjets'] + variance_tau1['ST'] + variance_tau1['embedding'] + variance_tau1['ttbar'] + variance_tau1['wjets']

    jet_fakes_tau2 = counts_tau2['data'] - counts_tau2['diboson'] - counts_tau2['DYjets'] - counts_tau2['ST'] - counts_tau2['embedding'] - counts_tau2['ttbar'] - counts_tau2['wjets']
    var_jet_fakes_tau2 = variance_tau2['data'] + variance_tau2['diboson'] + variance_tau2['DYjets'] + variance_tau2['ST'] + variance_tau2['embedding'] + variance_tau2['ttbar'] + variance_tau2['wjets']

    jet_fakes_3 = counts_3['data'] - counts_3['diboson'] - counts_3['DYjets'] - counts_3['ST'] - counts_3['embedding'] - counts_3['ttbar'] - counts_3['wjets']
    var_jet_fakes_3 = variance_3['data'] + variance_3['diboson'] + variance_3['DYjets'] + variance_3['ST'] + variance_3['embedding'] + variance_3['ttbar'] + variance_3['wjets']

    jet_fakes = jet_fakes_tau1 + jet_fakes_tau2 + jet_fakes_3 #0.5 * (jet_fakes_tau1 + jet_fakes_tau2)
    var_jet_fakes  = var_jet_fakes_tau1 + var_jet_fakes_tau2 + var_jet_fakes_3

    return jet_fakes, var_jet_fakes

def _prepare_input_tensor(model: t.nn.Module, X_tensor: t.Tensor, df_ar) -> t.Tensor:
    """Return the correctly shaped input tensor for the given model type."""
    if isinstance(model, FoldCombinedDNN):
        event_ids = t.from_numpy(np.asarray(df_ar['event']%2, dtype=np.float32))
        return t.cat([event_ids.unsqueeze(0), X_tensor.T], dim=0)  # [1 + n_features, N]
    return X_tensor  # [N, n_features]

def _reorder_for_rowwise_legend(handles, labels, ncol, reverse=False):
    if reverse:
        handles = handles[::-1]
        labels = labels[::-1]

    n = len(handles)
    nrows = math.ceil(n / ncol)

    new_handles, new_labels = [], []

    for col in range(ncol):
        for row in range(nrows):
            idx = row * ncol + col
            if idx < n:
                new_handles.append(handles[idx])
                new_labels.append(labels[idx])

    return new_handles, new_labels

def adjust_ylim_for_legend(ax=None, spacing=0.05):
    if ax is None:
        ax = plt.gca()

    fig = ax.figure
    fig.canvas.draw()

    if (leg := ax.get_legend()) is None:
        return

    bbox_leg, bbox_ax = leg.get_window_extent(), ax.get_window_extent()

    legend_height_ratio = bbox_leg.height / bbox_ax.height

    ymin, ymax = ax.get_ylim()
    scale = ax.get_yscale()

    if (available_fraction := 1.0 - legend_height_ratio - spacing) <= 0.1:
        available_fraction = 0.1

    if scale == "linear":
        data_max_y = ax.dataLim.y1
        data_range = data_max_y - ymin
        new_range = data_range / available_fraction
        new_ymax = ymin + new_range
        ax.set_ylim(ymin, new_ymax)

    elif scale == "log":
        log_ymin = np.log10(ymin)
        log_data_max = np.log10(ax.dataLim.y1)
        log_range = log_data_max - log_ymin
        new_log_range = log_range / available_fraction
        new_log_ymax = log_ymin + new_log_range

        new_log_ymax = np.ceil(new_log_ymax)

        new_ymax = 10 ** new_log_ymax
        ax.set_ylim(ymin, new_ymax)

def weighted_histogram(values, weights, bins):
    counts, edges = np.histogram(values, weights=weights, bins=bins)
    variances, _ = np.histogram(values, weights=weights**2, bins=bins)
    return counts, variances, edges

def draw_stacked_stepfill(ax, bin_edges, components: list[tuple[np.ndarray, str, str]]) -> np.ndarray:
    cumulative = np.zeros(len(bin_edges) - 1, dtype=float)
    final_top = cumulative.copy()

    for counts, color, label in components:
        next_cumulative = cumulative + counts
        ax.fill_between(
            bin_edges,
            np.r_[cumulative, cumulative[-1]],
            np.r_[next_cumulative, next_cumulative[-1]],
            step='post',
            color=color,
            linewidth=0,
            label=label,
        )
        ax.stairs(next_cumulative, bin_edges, color='black', linewidth=1.0)
        cumulative = next_cumulative
        final_top = next_cumulative

    return final_top

def estimate_qcd_SS(
	df,
	bins,
	var,
    yield_corr = 1.0,
    embedding=True,
):
    # controlplot in SS -> SR_like
    counts = {}
    variance = {}

    if embedding:
        list_processes = ['data', 'diboson', 'DYjets', 'ST', 'embedding', 'ttbar', 'wjets']
    else:
        list_processes = ['data', 'diboson', 'DYjets', 'ST', 'ttbar', 'wjets']
    for proc in list_processes:
        counts[proc], _ = np.histogram(df[proc].SR_like[var], weights = df[proc].SR_like.weight, bins = bins)
        variance[proc], _ = np.histogram(df[proc].SR_like[var], weights = (df[proc].SR_like.weight)**2, bins = bins)

    if embedding:    
        qcd_counts = counts['data'] - counts['diboson'] - counts['DYjets'] - counts['ST'] - counts['embedding'] - counts['ttbar'] - counts['wjets']
        qcd_var = variance['data'] + variance['diboson'] + variance['DYjets'] + variance['ST'] + variance['embedding'] + variance['ttbar'] + variance['wjets']
    else:
        qcd_counts = counts['data'] - counts['diboson'] - counts['DYjets'] - counts['ST'] - counts['ttbar'] - counts['wjets']
        qcd_var = variance['data'] + variance['diboson'] + variance['DYjets'] + variance['ST'] + variance['ttbar'] + variance['wjets']

    yield_corr = calculate_qcd_yield_corrections(df, list_processes[1:])
    print(yield_corr)
    qcd = yield_corr * qcd_counts
    var_qcd  = qcd_var

    return qcd, var_qcd


def plot_closure(
    df,
    var: str,
    bins: np.ndarray,
    label: str,
    grouping = None,
    corr_emb_ff = 1.0,
    plot_classic_ff_comp = False,
    plot_corr_hline = False,
    AR_comb = False,
    mode='dnn',
    clipped=True,
    corr=False,
    plot_proc_frac=True,
):
    hep.style.use(hep.style.CMS)

    if (mode=='nf' or mode=='classic') and grouping=='tau_decaymode':
        return None, None, None

    if not clipped and mode != 'classic': clipped = "_unclipped"
    else: clipped = ""

    if corr: corr = '_corr'
    else: corr = ''

    if grouping == 'tau_decaymode':
        ff_dnn_tau1 = f'ff{clipped}_{mode}_tau1_tau_dm{corr}'
        ff_dnn_tau2 = f'ff{clipped}_{mode}_tau2_tau_dm{corr}'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        if mode == 'classic':
            ff_dnn_tau1 = f'ff{clipped}_{mode}_tau1{corr}'
            ff_dnn_tau2 = f'ff{clipped}_{mode}_tau2{corr}'
        else:
            ff_dnn_tau1 = f'ff{clipped}_{mode}_tau1_njets{corr}'
            ff_dnn_tau2 = f'ff{clipped}_{mode}_tau2_njets{corr}'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff_dnn_tau1 = f'ff{clipped}_{mode}_tau1{corr}'
        ff_dnn_tau2 = f'ff{clipped}_{mode}_tau2{corr}'
        cat_title = 'inclusive'

    histograms = {}

    list_processes = [
        'data',
        'diboson',
        'DYjets',
        'ST',
        'ttbar',
        'embedding',
        'wjets',
    ]


    for proc in list_processes:

        proc_counts, proc_variance, bin_edges = weighted_histogram(
            values=df[proc].SR[var],
            weights=df[proc].SR.weight,
            bins=bins,
        )

        histograms[proc] = {
            'counts': proc_counts,
            'variance': proc_variance,
        }

    jet_fakes_dnn, var_jet_fakes_dnn = estimate_jet_fakes(
        df,
        bins,
        var,
        ff_dnn_tau1,
        ff_dnn_tau2,
        AR_comb=AR_comb,
    )

    histograms['jet_fakes_dnn'] = {
        'counts': jet_fakes_dnn,
        'variance': var_jet_fakes_dnn,
    }

    background_dnn = (
        histograms['diboson']['counts']
        + histograms['DYjets']['counts']
        + histograms['ST']['counts']
        + histograms['ttbar']['counts']
        + histograms['embedding']['counts']
        + histograms['wjets']['counts']
        + histograms['jet_fakes_dnn']['counts']
    )

    variance_background_dnn = (
        histograms['diboson']['variance']
        + histograms['DYjets']['variance']
        + histograms['ST']['variance']
        + histograms['ttbar']['variance']
        + histograms['embedding']['variance']
        + histograms['wjets']['variance']
        + histograms['jet_fakes_dnn']['variance']
    )

    histograms['background_dnn'] = {
        'counts': background_dnn,
        'variance': variance_background_dnn,
    }


    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    err_data = np.sqrt(histograms['data']['variance'])


    err_stat_dnn = np.sqrt(
        histograms['background_dnn']['variance']
    )


    err_stat_rel_dnn = np.divide(
        err_stat_dnn,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_stat_dnn),
        where=histograms['background_dnn']['counts'] > 0,
    )

    fig, ax = plt.subplots(
        3 if plot_proc_frac else 2,
        1,
        figsize=(12, 11.4) if plot_proc_frac else (13, 11.4),
        sharex=True,
        gridspec_kw={
            'height_ratios': [3, 1, 1] if plot_proc_frac else [3, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )    

    stack_components = [
        (histograms['diboson']['counts'], "#94a4a2", 'Diboson'),
        (histograms['ST']['counts'], "#717581", r"Single t"),
        (histograms['DYjets']['counts'], '#3f90da', r'$Z \to \ell \ell$'),
        (histograms['ttbar']['counts'], '#832db6', r'$t\bar{t}$'),
        (histograms['wjets']['counts'], '#e76300', r"W+Jets"),
        (histograms['jet_fakes_dnn']['counts'], "#a96b59", r'Jet $\rightarrow \tau_h$ (QCD)'),
        (histograms['embedding']['counts'], '#ffa90e', r'$\tau$ embedded'),
    ]

    counts_stack_total = draw_stacked_stepfill(
        ax[0],
        bin_edges,
        stack_components,
    )


    ax[0].stairs(
        counts_stack_total,
        bin_edges,
        color='black',
        linewidth=0.7,
    )
    
    ax[0].errorbar(
        bin_centers,
        histograms['data']['counts'],
        yerr=err_data,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='Data',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(
        background_dnn + err_stat_dnn,
        bin_edges,
        baseline=background_dnn - err_stat_dnn,
        fill=True,
        color='gray',
        alpha=0.3,
        linewidth=0,
        label='Bkg. Unc. (stat.)',
    )

    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    handles, labels = ax[0].get_legend_handles_labels()
    handles = handles[::-1]
    labels = labels[::-1]
    handles, labels = _reorder_for_rowwise_legend(handles, labels, ncol=3)
    ax[0].legend(handles, labels, title=' ', title_fontsize=20, loc='upper right', ncol=3, frameon=False)
    adjust_ylim_for_legend(ax[0])
    ax[0].tick_params(direction='in', top=True, right=True)

    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, title=cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ratio_dnn = np.divide(
        histograms['data']['counts'],
        histograms['background_dnn']['counts'],
        out=np.zeros_like(histograms['data']['counts'], dtype=float),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ratio_err_dnn = np.divide(
        err_data,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_data),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ax[1].errorbar(
        bin_centers,
        ratio_dnn,
        xerr=err_bin,
        yerr=ratio_err_dnn,
        fmt='o',
        color='black',
        markersize=6,
        label={'dnn': r'DNN $F_\mathrm{F}$', 'nf': r'NF $F_\mathrm{F}$',
               'classic': r'Classic $F_\mathrm{F}$'}[mode],
    )

    ax[1].fill_between(
        bin_centers,
        1 - err_stat_rel_dnn,
        1 + err_stat_rel_dnn,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    if plot_corr_hline:
        ax[1].axhline(1/corr_emb_ff, color='blue', linestyle='--', linewidth=1.5)
    ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
    
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)

    if plot_proc_frac:
        # Normalize the model components per bin, leaving empty bins blank.
        fraction_bottom = np.zeros_like(background_dnn, dtype=float)
        for counts, color, process_label in stack_components:
            fraction = np.divide(
                counts,
                background_dnn,
                out=np.zeros_like(counts, dtype=float),
                where=background_dnn > 0,
            )
            ax[2].bar(
                bin_centers,
                fraction,
                bottom=fraction_bottom,
                width=bin_widths,
                color=color,
                label=process_label,
            )
            fraction_bottom += fraction

        ax[2].set_ylabel('Proc. frac.', loc='center')
        ax[2].set_ylim(0, 1)
    ax[-1].tick_params(direction='in', top=True, right=True)
    ax[-1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax, histograms

def plot_closure_incl(
    df,
    incl,
    var: str,
    bins: np.ndarray,
    label: str,
    grouping = None,
    corr_emb_ff = 1.0,
    plot_proc_frac=True,
):
    hep.style.use(hep.style.CMS)

    if grouping == 'tau_decaymode':
        ff_dnn_tau1 = 'ff_dnn_tau1_tau_dm'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff_dnn = f'ff_dnn_incl_{incl}_njets'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff_dnn = f'ff_dnn_incl_{incl}'
        cat_title = 'inclusive'

    histograms = {}

    list_processes = [
        'data',
        'diboson',
        'DYjets',
        'ST',
        'ttbar',
        'embedding',
        'wjets',
    ]


    for proc in list_processes:

        proc_counts, proc_variance, bin_edges = weighted_histogram(
            values=df[proc].SR[var],
            weights=df[proc].SR.weight,
            bins=bins,
        )

        histograms[proc] = {
            'counts': proc_counts,
            'variance': proc_variance,
        }

    jet_fakes_dnn, var_jet_fakes_dnn = estimate_jet_fakes_incl(
        df,
        bins,
        var,
        ff_dnn
    )


    histograms['jet_fakes_dnn'] = {
        'counts': jet_fakes_dnn,
        'variance': var_jet_fakes_dnn,
    }

    background_dnn = (
        histograms['diboson']['counts']
        + histograms['DYjets']['counts']
        + histograms['ST']['counts']
        + histograms['ttbar']['counts']
        + histograms['embedding']['counts']
        + histograms['wjets']['counts']
        + histograms['jet_fakes_dnn']['counts']
    )



    variance_background_dnn = (
        histograms['diboson']['variance']
        + histograms['DYjets']['variance']
        + histograms['ST']['variance']
        + histograms['ttbar']['variance']
        + histograms['embedding']['variance']
        + histograms['wjets']['variance']
        + histograms['jet_fakes_dnn']['variance']
    )


    histograms['background_dnn'] = {
        'counts': background_dnn,
        'variance': variance_background_dnn,
    }


    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    err_data = np.sqrt(histograms['data']['variance'])


    err_stat_dnn = np.sqrt(
        histograms['background_dnn']['variance']
    )

    err_stat_rel_dnn = np.divide(
        err_stat_dnn,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_stat_dnn),
        where=histograms['background_dnn']['counts'] > 0,
    )


    fig, ax = plt.subplots(
        3 if plot_proc_frac else 2,
        1,
        figsize=(12, 11.4) if plot_proc_frac else (13, 11.4),
        sharex=True,
        gridspec_kw={
            'height_ratios': [3, 1, 1] if plot_proc_frac else [3, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )    

    stack_components = [
        (histograms['diboson']['counts'], "#94a4a2", 'Diboson'),
        (histograms['ST']['counts'], "#717581", r"Single t"),
        (histograms['DYjets']['counts'], '#3f90da', r'$Z \to \ell \ell$'),
        (histograms['ttbar']['counts'], '#832db6', r'$t\bar{t}$'),
        (histograms['wjets']['counts'], '#e76300', r"W+Jets"),
        (histograms['jet_fakes_dnn']['counts'], "#a96b59", r'Jet $\rightarrow \tau_h$ (QCD)'),
        (histograms['embedding']['counts'], '#ffa90e', r'$\tau$ embedded'),
    ]

    counts_stack_total = draw_stacked_stepfill(
        ax[0],
        bin_edges,
        stack_components,
    )


    ax[0].stairs(
        counts_stack_total,
        bin_edges,
        color='black',
        linewidth=0.7,
    )

    ax[0].errorbar(
        bin_centers,
        histograms['data']['counts'],
        yerr=err_data,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='Data',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(
        background_dnn + err_stat_dnn,
        bin_edges,
        baseline=background_dnn - err_stat_dnn,
        fill=True,
        color='gray',
        alpha=0.3,
        linewidth=0,
        label='Bkg. Unc. (stat.)',
    )

    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    handles, labels = ax[0].get_legend_handles_labels()
    handles = handles[::-1]
    labels = labels[::-1]
    handles, labels = _reorder_for_rowwise_legend(handles, labels, ncol=3)
    ax[0].legend(handles, labels, title=' ', title_fontsize=20, loc='upper right', ncol=3, frameon=False)
    adjust_ylim_for_legend(ax[0])
    ax[0].tick_params(direction='in', top=True, right=True)

    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, title=cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ratio_dnn = np.divide(
        histograms['data']['counts'],
        histograms['background_dnn']['counts'],
        out=np.zeros_like(histograms['data']['counts'], dtype=float),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ratio_err_dnn = np.divide(
        err_data,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_data),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ax[1].errorbar(
        bin_centers,
        ratio_dnn,
        xerr=err_bin,
        yerr=ratio_err_dnn,
        fmt='o',
        color='black',
        markersize=6,
        label=r'DNN $F_\mathrm{F}$',
    )

    ax[1].fill_between(
        bin_centers,
        1 - err_stat_rel_dnn,
        1 + err_stat_rel_dnn,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    
    ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
    
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)

    if plot_proc_frac:
        # Normalize the model components per bin, leaving empty bins blank.
        fraction_bottom = np.zeros_like(background_dnn, dtype=float)
        for counts, color, process_label in stack_components:
            fraction = np.divide(
                counts,
                background_dnn,
                out=np.zeros_like(counts, dtype=float),
                where=background_dnn > 0,
            )
            ax[2].bar(
                bin_centers,
                fraction,
                bottom=fraction_bottom,
                width=bin_widths,
                color=color,
                label=process_label,
            )
            fraction_bottom += fraction

        ax[2].set_ylabel('Proc. frac.', loc='center')
        ax[2].set_ylim(0, 1)
    ax[-1].tick_params(direction='in', top=True, right=True)
    ax[-1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax, histograms

def plot_closure_3split(
    df,
    var: str,
    bins: np.ndarray,
    label: str,
    grouping = None,
    corr_emb_ff = 1.0,
    plot_corr_hline = False,
    AR_comb = False,
    plot_proc_frac=True,
):
    hep.style.use(hep.style.CMS)

    if grouping == 'tau_decaymode':
        ff1 = 'ff_dnn_1_tau_dm'
        ff2 = 'ff_dnn_2_tau_dm'
        ff3 = 'ff_dnn_3_tau_dm'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff1 = 'ff_dnn_1_njets'
        ff2 = 'ff_dnn_2_njets'
        ff3 = 'ff_dnn_3_njets'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff1 = 'ff_dnn_1'
        ff2 = 'ff_dnn_2'
        ff3 = 'ff_dnn_3'
        cat_title = 'inclusive'

    histograms = {}

    list_processes = [
        'data',
        'diboson',
        'DYjets',
        'ST',
        'ttbar',
        'embedding',
        'wjets',
    ]


    for proc in list_processes:

        proc_counts, proc_variance, bin_edges = weighted_histogram(
            values=df[proc].SR[var],
            weights=df[proc].SR.weight,
            bins=bins,
        )

        histograms[proc] = {
            'counts': proc_counts,
            'variance': proc_variance,
        }

    jet_fakes_dnn, var_jet_fakes_dnn = estimate_jet_fakes_3split(
        df,
        bins,
        var,
        ff1,
        ff2,
        ff3,
        AR_comb=AR_comb,
    )

    histograms['jet_fakes_dnn'] = {
        'counts': jet_fakes_dnn,
        'variance': var_jet_fakes_dnn,
    }

    background_dnn = (
        histograms['diboson']['counts']
        + histograms['DYjets']['counts']
        + histograms['ST']['counts']
        + histograms['ttbar']['counts']
        + histograms['embedding']['counts']
        + histograms['wjets']['counts']
        + histograms['jet_fakes_dnn']['counts']
    )

    variance_background_dnn = (
        histograms['diboson']['variance']
        + histograms['DYjets']['variance']
        + histograms['ST']['variance']
        + histograms['ttbar']['variance']
        + histograms['embedding']['variance']
        + histograms['wjets']['variance']
        + histograms['jet_fakes_dnn']['variance']
    )

    histograms['background_dnn'] = {
        'counts': background_dnn,
        'variance': variance_background_dnn,
    }


    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    err_data = np.sqrt(histograms['data']['variance'])


    err_stat_dnn = np.sqrt(
        histograms['background_dnn']['variance']
    )


    err_stat_rel_dnn = np.divide(
        err_stat_dnn,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_stat_dnn),
        where=histograms['background_dnn']['counts'] > 0,
    )

    fig, ax = plt.subplots(
        3 if plot_proc_frac else 2,
        1,
        figsize=(12, 11.4) if plot_proc_frac else (13, 11.4),
        sharex=True,
        gridspec_kw={
            'height_ratios': [3, 1, 1] if plot_proc_frac else [3, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )    

    stack_components = [
        (histograms['diboson']['counts'], "#94a4a2", 'Diboson'),
        (histograms['ST']['counts'], "#717581", r"Single t"),
        (histograms['DYjets']['counts'], '#3f90da', r'$Z \to \ell \ell$'),
        (histograms['ttbar']['counts'], '#832db6', r'$t\bar{t}$'),
        (histograms['wjets']['counts'], '#e76300', r"W+Jets"),
        (histograms['jet_fakes_dnn']['counts'], "#a96b59", r'Jet $\rightarrow \tau_h$ (QCD)'),
        (histograms['embedding']['counts'], '#ffa90e', r'$\tau$ embedded'),
    ]

    counts_stack_total = draw_stacked_stepfill(
        ax[0],
        bin_edges,
        stack_components,
    )


    ax[0].stairs(
        counts_stack_total,
        bin_edges,
        color='black',
        linewidth=0.7,
    )

    ax[0].errorbar(
        bin_centers,
        histograms['data']['counts'],
        yerr=err_data,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='Data',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(
        background_dnn + err_stat_dnn,
        bin_edges,
        baseline=background_dnn - err_stat_dnn,
        fill=True,
        color='gray',
        alpha=0.3,
        linewidth=0,
        label='Bkg. Unc. (stat.)',
    )

    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    handles, labels = ax[0].get_legend_handles_labels()
    handles = handles[::-1]
    labels = labels[::-1]
    handles, labels = _reorder_for_rowwise_legend(handles, labels, ncol=3)
    ax[0].legend(handles, labels, title=' ', title_fontsize=20, loc='upper right', ncol=3, frameon=False)
    adjust_ylim_for_legend(ax[0])
    ax[0].tick_params(direction='in', top=True, right=True)

    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, title=cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ratio_dnn = np.divide(
        histograms['data']['counts'],
        histograms['background_dnn']['counts'],
        out=np.zeros_like(histograms['data']['counts'], dtype=float),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ratio_err_dnn = np.divide(
        err_data,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_data),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ax[1].errorbar(
        bin_centers,
        ratio_dnn,
        xerr=err_bin,
        yerr=ratio_err_dnn,
        fmt='o',
        color='black',
        markersize=6,
        label=r'DNN $F_\mathrm{F}$',
    )

    ax[1].fill_between(
        bin_centers,
        1 - err_stat_rel_dnn,
        1 + err_stat_rel_dnn,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    if plot_corr_hline:
        ax[1].axhline(1/corr_emb_ff, color='blue', linestyle='--', linewidth=1.5)
    ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
    
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)
    if plot_proc_frac:
        # Normalize the model components per bin, leaving empty bins blank.
        fraction_bottom = np.zeros_like(background_dnn, dtype=float)
        for counts, color, process_label in stack_components:
            fraction = np.divide(
                counts,
                background_dnn,
                out=np.zeros_like(counts, dtype=float),
                where=background_dnn > 0,
            )
            ax[2].bar(
                bin_centers,
                fraction,
                bottom=fraction_bottom,
                width=bin_widths,
                color=color,
                label=process_label,
            )
            fraction_bottom += fraction

        ax[2].set_ylabel('Proc. frac.', loc='center')
        ax[2].set_ylim(0, 1)
    ax[-1].tick_params(direction='in', top=True, right=True)
    ax[-1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax, histograms

def plot_closure_MC(
    df,
    var: str,
    bins: np.ndarray,
    label: str,
    embedding = True,
    yield_corr = 1.0,
    plot_proc_frac=True,
):
    hep.style.use(hep.style.CMS)


    histograms = {}

    if embedding:
        cat_title = 'MC + embedding'
        list_processes = [
            'data',
            'diboson',
            'DYjets',
            'ST',
            'ttbar',
            'embedding',
            'wjets',
        ]
    else:
        cat_title = 'MC only'
        list_processes = [
            'data',
            'diboson',
            'DY_jets_JL',
            'DY_jets_T',
            'ST',
            'ttbar',
            'wjets',
        ]


    for proc in list_processes:

        proc_counts, proc_variance, bin_edges = weighted_histogram(
            values=df[proc].SR[var],
            weights=df[proc].SR.weight,
            bins=bins,
        )

        histograms[proc] = {
            'counts': proc_counts,
            'variance': proc_variance,
        }

    qcd_counts, var_qcd = estimate_qcd_SS(
        df,
        bins,
        var,
        yield_corr=yield_corr,
        embedding=embedding,
    )

    histograms['qcd'] = {
        'counts': qcd_counts,
        'variance': var_qcd,
    }

    if embedding:
        background_dnn = (
            histograms['diboson']['counts']
            + histograms['DYjets']['counts']
            + histograms['ST']['counts']
            + histograms['ttbar']['counts']
            + histograms['embedding']['counts']
            + histograms['wjets']['counts']
            + histograms['qcd']['counts']
        )

        variance_background_dnn = (
            histograms['diboson']['variance']
            + histograms['DYjets']['variance']
            + histograms['ST']['variance']
            + histograms['ttbar']['variance']
            + histograms['embedding']['variance']
            + histograms['wjets']['variance']
            + histograms['qcd']['variance']
        )
    else:
        background_dnn = (
            histograms['diboson']['counts']
            + histograms['DY_jets_JL']['counts']
            + histograms['DY_jets_T']['counts']
            + histograms['ST']['counts']
            + histograms['ttbar']['counts']
            + histograms['wjets']['counts']
            + histograms['qcd']['counts']
        )
    
        variance_background_dnn = (
            histograms['diboson']['variance']
            + histograms['DY_jets_JL']['variance']
            + histograms['DY_jets_T']['variance']
            + histograms['ST']['variance']
            + histograms['ttbar']['variance']
            + histograms['wjets']['variance']
            + histograms['qcd']['variance']
        )

    histograms['background_dnn'] = {
        'counts': background_dnn,
        'variance': variance_background_dnn,
    }


    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    err_data = np.sqrt(histograms['data']['variance'])


    err_stat_dnn = np.sqrt(
        histograms['background_dnn']['variance']
    )


    err_stat_rel_dnn = np.divide(
        err_stat_dnn,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_stat_dnn),
        where=histograms['background_dnn']['counts'] > 0,
    )

    fig, ax = plt.subplots(
        3 if plot_proc_frac else 2,
        1,
        figsize=(12, 11.4) if plot_proc_frac else (13, 11.4),
        sharex=True,
        gridspec_kw={
            'height_ratios': [3, 1, 1] if plot_proc_frac else [3, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )    

    if embedding:
        stack_components = [
            (histograms['diboson']['counts'], "#94a4a2", 'Diboson'),
            (histograms['ST']['counts'], "#717581", r"Single t"),
            (histograms['DYjets']['counts'], '#3f90da', r'$Z \to \ell \ell$'),
            (histograms['ttbar']['counts'], '#832db6', r'$t\bar{t}$'),
            (histograms['wjets']['counts'], '#e76300', r"W+Jets"),
            (histograms['qcd']['counts'], "#b9ac70", r'QCD multijet'),
            (histograms['embedding']['counts'], '#ffa90e', r'$\tau$ embedded'),
        ]
    else:
        stack_components = [
                (histograms['diboson']['counts'], "#94a4a2", 'Diboson'),
                (histograms['ST']['counts'], "#717581", r"Single t"),
                (histograms['DY_jets_JL']['counts'], '#3f90da', r'$Z \to \ell \ell$'),
                (histograms['ttbar']['counts'], '#832db6', r'$t\bar{t}$'),
                (histograms['wjets']['counts'], '#e76300', r"W+Jets"),
                (histograms['qcd']['counts'], "#b9ac70", r'QCD multijet'),
                (histograms['DY_jets_T']['counts'], '#ffa90e', r'$Z \to \tau \tau$'),
            ]

    counts_stack_total = draw_stacked_stepfill(
        ax[0],
        bin_edges,
        stack_components,
    )


    ax[0].stairs(
        counts_stack_total,
        bin_edges,
        color='black',
        linewidth=0.7,
    )

    ax[0].errorbar(
        bin_centers,
        histograms['data']['counts'],
        yerr=err_data,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='Data',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(
        background_dnn + err_stat_dnn,
        bin_edges,
        baseline=background_dnn - err_stat_dnn,
        fill=True,
        color='gray',
        alpha=0.3,
        linewidth=0,
        label='Bkg. Unc. (stat.)',
    )

    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    handles, labels = ax[0].get_legend_handles_labels()
    handles = handles[::-1]
    labels = labels[::-1]
    handles, labels = _reorder_for_rowwise_legend(handles, labels, ncol=3)
    ax[0].legend(handles, labels, title=' ', title_fontsize=20, loc='upper right', ncol=3, frameon=False)
    adjust_ylim_for_legend(ax[0])
    ax[0].set_ylim(bottom=0)
    ax[0].tick_params(direction='in', top=True, right=True)

    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, title=cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ratio_dnn = np.divide(
        histograms['data']['counts'],
        histograms['background_dnn']['counts'],
        out=np.zeros_like(histograms['data']['counts'], dtype=float),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ratio_err_dnn = np.divide(
        err_data,
        histograms['background_dnn']['counts'],
        out=np.zeros_like(err_data),
        where=histograms['background_dnn']['counts'] > 0,
    )

    ax[1].errorbar(
        bin_centers,
        ratio_dnn,
        xerr=err_bin,
        yerr=ratio_err_dnn,
        fmt='o',
        color='black',
        markersize=6,
        label=r'DNN $F_\mathrm{F}$',
    )

    ax[1].fill_between(
        bin_centers,
        1 - err_stat_rel_dnn,
        1 + err_stat_rel_dnn,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    
    ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
    
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)

    if plot_proc_frac:
        # Normalize the model components per bin, leaving empty bins blank.
        fraction_bottom = np.zeros_like(background_dnn, dtype=float)
        for counts, color, process_label in stack_components:
            fraction = np.divide(
                counts,
                background_dnn,
                out=np.zeros_like(counts, dtype=float),
                where=background_dnn > 0,
            )
            ax[2].bar(
                bin_centers,
                fraction,
                bottom=fraction_bottom,
                width=bin_widths,
                color=color,
                label=process_label,
            )
            fraction_bottom += fraction

        ax[2].set_ylabel('Proc. frac.', loc='center')
        ax[2].set_ylim(0, 1)
    ax[-1].tick_params(direction='in', top=True, right=True)
    ax[-1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax, histograms



def plot_fake_factors(
        df,
        category_title = None,
        clipped = True,
        mode = 'dnn',
        corr = False,
) -> None:
    hep.style.use(hep.style.CMS)

    if corr: corr = '_corr'
    else: corr = ''
	
    if clipped:
        ff_dnn_tau1 = f'ff_{mode}_tau1{corr}'
        ff_dnn_tau2 = f'ff_{mode}_tau2{corr}'
    
        bins_tau1 = np.linspace(0, 1.25, 51)
        bins_tau2 = np.linspace(0, 1.25, 51)
    else:
        if mode == 'classic':
            return None, None
        ff_dnn_tau1 = f'ff_unclipped_{mode}_tau1{corr}'
        ff_dnn_tau2 = f'ff_unclipped_{mode}_tau2{corr}'
    
        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)
    

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))

    n = ax[0].hist(df.data.AR_tau1[ff_dnn_tau1], bins=bins_tau1, histtype = 'step', linewidth = 2, label='Tau 1')
    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    ax[0].legend()
    ax[0].set_ylim(top=1.2*np.max(n[0]))

    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title = category_title)

    ax[1].set_ylabel('Events')
    _format_event_axes(ax[1])
    ax[1].hist(df.data.AR_tau2[ff_dnn_tau2], bins=bins_tau2, histtype = 'step', linewidth = 2, label="Tau 2")
    ax[1].set_xlabel("fake_factor")
    ax[1].legend()
    return fig, ax

def plot_fake_factors_combTaus(
        df,
        clipped = True,
        mode = 'dnn',
        corr = False,
) -> None:
    hep.style.use(hep.style.CMS)

    if corr: corr = '_corr'
    else: corr = ''
	
    if clipped:
        ff_dnn_tau1 = f'ff_{mode}_tau1{corr}'
        ff_dnn_tau2 = f'ff_{mode}_tau2{corr}'
    
        bins_tau1 = np.linspace(0, 1.25, 51)
        bins_tau2 = np.linspace(0, 1.25, 51)
    else:
        ff_dnn_tau1 = f'ff_unclipped_{mode}_tau1{corr}'
        ff_dnn_tau2 = f'ff_unclipped_{mode}_tau2{corr}'
    
        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)
    

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))


    n1, binedges = np.histogram(df.data.AR_tau1[ff_dnn_tau1], bins=bins_tau1)
    n2, _ = np.histogram(df.data.AR_tau2[ff_dnn_tau2], bins=bins_tau2)

    n = n1 + n2
        
    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

    CMS_CHANNEL_TITLE(ax)
    CMS_LUMI_TITLE(ax)
    CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title=category_title)

    ax.stairs(n, binedges, linewidth=2, label=r'Combined $\tau_h$: incl')

    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel("fake_factor")
    ax.set_ylim(top=1.2*np.max(n))
    ax.legend()
    return fig, ax

def plot_fake_factors_incl(
        df,
        incl,
        category_title = None,
        clipped = True
) -> None:
    hep.style.use(hep.style.CMS)
	
    if clipped:

        ff_dnn = f'ff_dnn_incl_{incl}'    
        bins = np.linspace(0, 0.8, 51)
    else:
        ff_dnn = f'ff_unclipped_dnn_incl_{incl}'    
        bins = np.linspace(0, 0.8, 51)
    

    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))
    
    CMS_CHANNEL_TITLE([ax])
    CMS_LUMI_TITLE([ax])
    CMS_LABEL([ax])
    #CMS_CATEGORY_TITLE([ax], title = category_title)

    n = ax.hist(df.data.AR[ff_dnn], bins=bins, histtype = 'step', linewidth = 2, label='Tau incl.')
    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel("fake_factor")
    ax.set_ylim(top=1.2*np.max(n[0]))
    ax.legend()

    return fig, ax

def plot_fake_factors_3split(
        df,
        category_title = None,
        clipped = True,
        grouping = None,
        in_one_plot = False,
        AR_comb = False,
) -> None:
    hep.style.use(hep.style.CMS)

    if AR_comb:
        frame_tau1 = frame_tau2 = frame_tau3 = df.data.AR_comb
    else:
        frame_tau1, frame_tau2, frame_tau3 = df.data.AR_1, df.data.AR_2, df.data.AR_3

    if grouping is None: suffix = ''
    else: suffix = f'_{grouping}'
    if clipped:
        ff_dnn_1 = f'ff_dnn_1{suffix}'
        ff_dnn_2 = f'ff_dnn_2{suffix}'
        ff_dnn_3 = f'ff_dnn_3{suffix}'

        bins_tau1 = np.linspace(0, 0.5, 51)
        bins_tau2 = np.linspace(0, 0.5, 51)
        bins_tau3 = np.linspace(0, 0.5, 51)
    else:
        ff_dnn_1 = f'ff_unclipped_dnn_1{suffix}'
        ff_dnn_2 = f'ff_unclipped_dnn_2{suffix}'
        ff_dnn_3 = f'ff_unclipped_dnn_3{suffix}'

        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)
        bins_tau3 = np.linspace(0, 2., 51)

    if in_one_plot:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

        n1 = ax.hist(frame_tau1[ff_dnn_1], bins=bins_tau1, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 1')
        n2 = ax.hist(frame_tau2[ff_dnn_2], bins=bins_tau2, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 2')
        n3 = ax.hist(frame_tau3[ff_dnn_3], bins=bins_tau3, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 3')
        ax.set_ylabel("Events")
        _format_event_axes(ax)
        ax.set_xlabel("fake_factor")
        ax.legend()
        ax.set_ylim(top=1.2*np.max([np.max(n1[0]), np.max(n2[0]), np.max(n3[0])]))

        CMS_CHANNEL_TITLE([ax])
        CMS_LUMI_TITLE([ax])
        CMS_LABEL([ax])
        #CMS_CATEGORY_TITLE([ax], title = category_title)
    else:
        fig, ax = plt.subplots(3, 1, figsize=(11.7, 9.1))

        n = ax[0].hist(frame_tau1[ff_dnn_1], bins=bins_tau1, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 1')
        ax[0].set_ylabel("Events")
        _format_event_axes(ax[0])
        ax[0].legend()
        ax[0].set_ylim(top=1.2*np.max(n[0]))

        CMS_CHANNEL_TITLE([ax[0]])
        CMS_LUMI_TITLE([ax[0]])
        CMS_LABEL([ax[0]])
        #CMS_CATEGORY_TITLE([ax[0]], title = category_title)

        ax[1].set_ylabel('Events')
        _format_event_axes(ax[1])
        ax[1].hist(frame_tau2[ff_dnn_2], bins=bins_tau2, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 2')
        ax[1].legend()

        ax[2].hist(frame_tau3[ff_dnn_3], bins=bins_tau3, histtype = 'step', linewidth = 2, label=r'$F_F$ AR 3')
        _format_event_axes(ax[2])
        ax[2].set_xlabel("fake_factor")
        ax[2].legend()
    return fig, ax

def plot_fake_factors_combTaus_3split(
        df,
        clipped = True,
        AR_comb = False,
) -> None:
    hep.style.use(hep.style.CMS)

    if AR_comb:
        frame_tau1 = frame_tau2 = frame_tau3 = df.data.AR_comb
    else:
        frame_tau1, frame_tau2, frame_tau3 = df.data.AR_1, df.data.AR_2, df.data.AR_3
	
    if clipped:
        ff_dnn_tau1 = 'ff_dnn_1'
        ff_dnn_tau2 = 'ff_dnn_2'
        ff_dnn_tau3 = 'ff_dnn_3'
    
        bins_tau1 = np.linspace(0, 0.5, 51)
        bins_tau2 = np.linspace(0, 0.5, 51)
        bins_tau3 = np.linspace(0, 0.5, 51)
    else:
        ff_dnn_tau1 = 'ff_unclipped_dnn_1'
        ff_dnn_tau2 = 'ff_unclipped_dnn_2'
        ff_dnn_tau3 = 'ff_unclipped_dnn_3'

        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)
        bins_tau3 = np.linspace(0, 2., 51)

    n1, binedges = np.histogram(frame_tau1[ff_dnn_tau1], bins=bins_tau1)
    n2, _ = np.histogram(frame_tau2[ff_dnn_tau2], bins=bins_tau2)
    n3, _ = np.histogram(frame_tau3[ff_dnn_tau3], bins=bins_tau3)

    if AR_comb:
        # Each event contributes one total FF, just as in the closure estimate.
        total_ff = frame_tau1[ff_dnn_tau1] + frame_tau1[ff_dnn_tau2] + frame_tau1[ff_dnn_tau3]
        n, binedges = np.histogram(total_ff, bins=bins_tau1)
    else:
        n = n1 + n2 + n3

    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

    CMS_CHANNEL_TITLE(ax)
    CMS_LUMI_TITLE(ax)
    CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title=category_title)

    ax.stairs(n, binedges, linewidth=2, label=r'Combined $\tau_h$: incl')

    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel("fake_factor")
    ax.set_ylim(top=1.2*np.max(n))
    ax.legend()
    return fig, ax

def plot_classic_fake_factors(
        df,
        short,
        corr: bool,
        category_title = None,
) -> None:
    hep.style.use(hep.style.CMS)

    if corr:
        ff_tau1 = f'ff_corr_classic_tau1_{short}'
        ff_tau2 = f'ff_corr_classic_tau2_{short}'
    else:
        ff_tau1 = f'ff_classic_tau1_{short}'
        ff_tau2 = f'ff_classic_tau2_{short}'    

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))

    if short=='jv':
        bins_tau1 = np.linspace(0, 0.5, 71)
        bins_tau2 = np.linspace(0, 0.5, 71)

        group_mask_tau1 = _grouping_masks(df.data.AR_tau1_jvoss, 'njets')
        group_mask_tau2 = _grouping_masks(df.data.AR_tau2_jvoss, 'njets')

        n = ax[0].hist(df.data.AR_tau1_jvoss[ff_tau1], bins=bins_tau1, histtype = 'step', linewidth = 2, label='Tau 1')
        for mask, mask_label in group_mask_tau1:
            ax[0].hist(df.data.AR_tau1_jvoss[ff_tau1][mask], bins=bins_tau1, histtype='step', ls='--', label=f'{mask_label}')

        ax[1].hist(df.data.AR_tau2_jvoss[ff_tau2], bins=bins_tau2, histtype = 'step', linewidth = 2, label="Tau 2")
        for mask, mask_label in group_mask_tau2:
            ax[1].hist(df.data.AR_tau2_jvoss[ff_tau2][mask], bins=bins_tau2, histtype='step', ls='--', label=f'{mask_label}')
        

    elif short=='sg':
        bins_tau1 = np.linspace(0, 0.8, 51)
        bins_tau2 = np.linspace(0, 0.8, 51)

        group_mask_tau1 = _grouping_masks(df.data.AR_tau1_sgiappic, 'njets')
        group_mask_tau2 = _grouping_masks(df.data.AR_tau2_sgiappic, 'njets')

        n = ax[0].hist(df.data.AR_tau1_sgiappic[ff_tau1], bins=bins_tau1, histtype = 'step', linewidth = 2, label='Tau 1')
        for mask, mask_label in group_mask_tau1:
            ax[0].hist(df.data.AR_tau1_sgiappic[ff_tau1][mask], bins=bins_tau1, histtype='step', ls='--', label=f'{mask_label}')

        ax[1].hist(df.data.AR_tau2_sgiappic[ff_tau2], bins=bins_tau2, histtype = 'step', linewidth = 2, label="Tau 2")
        for mask, mask_label in group_mask_tau2:
            ax[1].hist(df.data.AR_tau2_sgiappic[ff_tau2][mask], bins=bins_tau2, histtype='step', ls='--', label=f'{mask_label}')

    else:
        print(f'short = {short} is not implmented. Use either jv or sg')

    ax[0].set_ylabel("Events")
    _format_event_axes(ax[0])
    ax[0].legend()
    ax[0].set_ylim(0, 1.2*np.max(n[0]))

    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title = category_title)

    ax[1].set_ylabel('Events')
    _format_event_axes(ax[1])
    ax[1].set_xlabel("fake_factor")
    ax[1].legend()
    return fig, ax

def plot_fake_factors_in_DR(
        df,
        category_title,
) -> None:

	bins_wjets = np.linspace(0, 1, 51)
	bins_qcd = np.linspace(0, 0.5, 51)

	fig, ax = plt.subplots(2, 1, figsize=(10, 7))
	ax[0].hist(df.data.AR_like_wjets.ff_dnn_wjets, bins=bins_wjets, histtype = 'step', linewidth = 2, label='Wjets: t_dm incl')
	ax[0].hist(df.data.AR_like_wjets.ff_dnn_wjets[df.data.AR_like_wjets.tau_decaymode_2 == 1], bins=bins_wjets, histtype = 'step', ls = '--', label='Wjets: t_dm = 0')
	ax[0].hist(df.data.AR_like_wjets.ff_dnn_wjets[df.data.AR_like_wjets.tau_decaymode_2 == 0], bins=bins_wjets, histtype = 'step', ls = '--', label='Wjets: t_dm = 1')
	ax[0].hist(df.data.AR_like_wjets.ff_dnn_wjets[df.data.AR_like_wjets.tau_decaymode_2 == 10], bins=bins_wjets, histtype = 'step', ls = '--', label='Wjets: t_dm = 10')
	ax[0].hist(df.data.AR_like_wjets.ff_dnn_wjets[df.data.AR_like_wjets.tau_decaymode_2 == 11], bins=bins_wjets, histtype = 'step', ls = '--', label='Wjets: t_dm = 11')
	ax[0].set_ylabel("Events")
	_format_event_axes(ax[0])
	ax[0].legend()
	ax[0].set_ylim(0, 20000)

	CMS_CHANNEL_TITLE([ax[0]])
	CMS_LUMI_TITLE([ax[0]])
	CMS_LABEL([ax[0]])
	#CMS_CATEGORY_TITLE([ax[0]], title = category_title)

	ax[1].set_ylabel('Events')
	_format_event_axes(ax[1])
	ax[1].hist(df.data.AR_like_qcd.ff_dnn_qcd, bins=bins_qcd, histtype = 'step', linewidth = 2, label="QCD: t_dm: incl")
	ax[1].hist(df.data.AR_like_qcd.ff_dnn_qcd[df.data.AR_like_qcd.tau_decaymode_2 == 0], bins=bins_qcd, histtype = 'step', ls = '--', label = "QCD: t_dm = 0")
	ax[1].hist(df.data.AR_like_qcd.ff_dnn_qcd[df.data.AR_like_qcd.tau_decaymode_2 == 1], bins=bins_qcd, histtype = 'step', ls = '--', label = "QCD: t_dm = 1")
	ax[1].hist(df.data.AR_like_qcd.ff_dnn_qcd[df.data.AR_like_qcd.tau_decaymode_2 == 10], bins=bins_qcd, histtype = 'step', ls = '--', label = "QCD : t_dm = 10")
	ax[1].hist(df.data.AR_like_qcd.ff_dnn_qcd[df.data.AR_like_qcd.tau_decaymode_2 == 11], bins=bins_qcd, histtype = 'step', ls = '--', label = "QCD : t_dm = 11")

	ax[1].set_xlabel("fake_factor")
	ax[1].legend()
	return fig, ax


def FF_closure_in_DR_tau1(
    df,
	var,
	bins,
	label,
	grouping = None,
    corr=False,
):
    hep.style.use(hep.style.CMS)

    if corr: corr = '_corr'
    else: corr = ''

    if grouping == 'tau_decaymode':
        ff_dnn_tau1 = f'ff_DR_dnn_tau1_tau_dm{corr}'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff_dnn_tau1 = f'ff_DR_dnn_tau1_njets{corr}'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff_dnn_tau1 = f'ff_DR_dnn_tau1{corr}'
        cat_title = 'inclusive'

    counts_SR_like, bin_edges = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd, bins = bins)
    counts_FF_AR_like, _ = np.histogram(df.data.AR_like_tau1[var], weights = df.data.AR_like_tau1.weight_qcd * df.data.AR_like_tau1[ff_dnn_tau1], bins = bins)

    variance_SR_like, _ = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd**2, bins = bins)
    variance_FF_AR_like, _ = np.histogram(
        df.data.AR_like_tau1[var], 
        weights = (df.data.AR_like_tau1.weight_qcd * df.data.AR_like_tau1[ff_dnn_tau1])**2,
        bins = bins)

    err_SR_like = np.sqrt(variance_SR_like)
    err_FF_AR_like = np.sqrt(variance_FF_AR_like)

    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    fig, ax = plt.subplots(
        2,
        1,
        figsize=(11.7, 9.1),
        sharex=True,
        gridspec_kw={
            'height_ratios': [4, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )
    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ax[0].errorbar(
        bin_centers,
        counts_SR_like,
        yerr=err_SR_like,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='data(SR-like)',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(counts_FF_AR_like, bin_edges, label = r'$F_\mathrm{F} \cdot $ data(AR-like, leading $\tau$)', ls = '--', linewidth = 2)

    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend()
    adjust_ylim_for_legend(ax[0])
    ratio = np.divide(counts_SR_like, counts_FF_AR_like, out=np.zeros_like(counts_SR_like, dtype=float), where=counts_FF_AR_like > 0)
    ratio_err_SR_like = np.divide(err_SR_like, counts_FF_AR_like, out=np.zeros_like(err_SR_like), where=counts_FF_AR_like > 0)
    ratio_err_FF_AR_like = np.divide(err_FF_AR_like, counts_FF_AR_like, out=np.zeros_like(err_FF_AR_like), where=counts_FF_AR_like > 0)

    ax[1].errorbar(bin_centers, ratio, xerr = err_bin, yerr = ratio_err_SR_like, fmt='o', color='black', markersize=6, label='ratio')
    ax[1].fill_between(
        bin_centers,
        1 - ratio_err_FF_AR_like,
        1 + ratio_err_FF_AR_like,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)
    ax[1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax

def FF_closure_in_DR_tau2(
    df,
	var,
	bins,
	label,
	grouping = None,
    corr = False,
):
    hep.style.use(hep.style.CMS)
    if corr: corr = '_corr'
    else: corr = ''

    if grouping == 'tau_decaymode':
        ff_dnn_tau2 = f'ff_DR_dnn_tau2_tau_dm{corr}'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff_dnn_tau2 = f'ff_DR_dnn_tau2_njets{corr}'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff_dnn_tau2 = f'ff_DR_dnn_tau2{corr}'
        cat_title = 'inclusive'

    counts_SR_like, bin_edges = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd, bins = bins)
    counts_FF_AR_like, _ = np.histogram(df.data.AR_like_tau2[var], weights = df.data.AR_like_tau2.weight_qcd * df.data.AR_like_tau2[ff_dnn_tau2], bins = bins)

    variance_SR_like, _ = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd**2, bins = bins)
    variance_FF_AR_like, _ = np.histogram(
        df.data.AR_like_tau2[var], 
        weights = (df.data.AR_like_tau2.weight_qcd * df.data.AR_like_tau2[ff_dnn_tau2])**2,
        bins = bins)

    err_SR_like = np.sqrt(variance_SR_like)
    err_FF_AR_like = np.sqrt(variance_FF_AR_like)

    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    fig, ax = plt.subplots(
        2,
        1,
        figsize=(11.7, 9.1),
        sharex=True,
        gridspec_kw={
            'height_ratios': [4, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )
    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ax[0].errorbar(
        bin_centers,
        counts_SR_like,
        yerr=err_SR_like,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='data(SR-like)',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(counts_FF_AR_like, bin_edges, label = r'$F_\mathrm{F} \cdot $ data(AR-like, trailing $\tau$)', ls = '--', linewidth = 2)

    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend()
    adjust_ylim_for_legend(ax[0])
    ratio = np.divide(counts_SR_like, counts_FF_AR_like, out=np.zeros_like(counts_SR_like, dtype=float), where=counts_FF_AR_like > 0)
    ratio_err_SR_like = np.divide(err_SR_like, counts_FF_AR_like, out=np.zeros_like(err_SR_like), where=counts_FF_AR_like > 0)
    ratio_err_FF_AR_like = np.divide(err_FF_AR_like, counts_FF_AR_like, out=np.zeros_like(err_FF_AR_like), where=counts_FF_AR_like > 0)

    ax[1].errorbar(bin_centers, ratio, xerr = err_bin, yerr = ratio_err_SR_like, fmt='o', color='black', markersize=6, label='ratio')
    ax[1].fill_between(
        bin_centers,
        1 - ratio_err_FF_AR_like,
        1 + ratio_err_FF_AR_like,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)
    ax[1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax

def FF_closure_in_DR_incl(
    df,
    incl,
	var,
	bins,
	label,
	grouping = None,
):
    hep.style.use(hep.style.CMS)

    if grouping == 'tau_decaymode':
        ff_dnn = f'ff_DR_dnn_incl_{incl}_tau_dm'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff_dnn = f'ff_DR_dnn_incl_{incl}_njets'
        cat_title = r'N_{jets} inclusive'
    else:
        ff_dnn = f'ff_DR_dnn_incl_{incl}'
        cat_title = 'inclusive'

    counts_SR_like, bin_edges = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd, bins = bins)
    counts_FF_AR_like, _ = np.histogram(df.data.AR_like[var], weights = df.data.AR_like.weight_qcd * df.data.AR_like[ff_dnn], bins = bins)

    variance_SR_like, _ = np.histogram(df.data.SR_like[var], weights = df.data.SR_like.weight_qcd**2, bins = bins)
    variance_FF_AR_like, _ = np.histogram(
        df.data.AR_like[var], 
        weights = (df.data.AR_like.weight_qcd * df.data.AR_like[ff_dnn])**2,
        bins = bins)

    err_SR_like = np.sqrt(variance_SR_like)
    err_FF_AR_like = np.sqrt(variance_FF_AR_like)

    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    fig, ax = plt.subplots(
        2,
        1,
        figsize=(11.7, 9.1),
        sharex=True,
        gridspec_kw={
            'height_ratios': [4, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )

    CMS_LABEL(ax)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)
    CMS_CATEGORY_TITLE(ax, cat_title)

    ax[0].errorbar(
        bin_centers,
        counts_SR_like,
        yerr=err_SR_like,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='data(SR-like)',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(counts_FF_AR_like, bin_edges, label = r'$F_\mathrm{F} \cdot $ data(AR-like)', ls = '--', linewidth = 2)

    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend()
    adjust_ylim_for_legend(ax[0])
    ratio = np.divide(counts_SR_like, counts_FF_AR_like, out=np.zeros_like(counts_SR_like, dtype=float), where=counts_FF_AR_like > 0)
    ratio_err_SR_like = np.divide(err_SR_like, counts_FF_AR_like, out=np.zeros_like(err_SR_like), where=counts_FF_AR_like > 0)
    ratio_err_FF_AR_like = np.divide(err_FF_AR_like, counts_FF_AR_like, out=np.zeros_like(err_FF_AR_like), where=counts_FF_AR_like > 0)

    ax[1].errorbar(bin_centers, ratio, xerr = err_bin, yerr = ratio_err_SR_like, fmt='o', color='black', markersize=6, label='ratio')
    ax[1].fill_between(
        bin_centers,
        1 - ratio_err_FF_AR_like,
        1 + ratio_err_FF_AR_like,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)
    ax[1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax

def FF_closure_in_DR_3split(
    df_srlike,
    df_arlike,
	var,
	bins,
	label,
    split,
	grouping = None,
):
    hep.style.use(hep.style.CMS)

    if grouping == 'tau_decaymode':
        ff_dnn = f'ff_DR_dnn_{split}_tau_dm'
        cat_title = r'$\tau$ DM: inclusive'
    elif grouping == 'njets':
        ff_dnn = f'ff_DR_dnn_{split}_njets'
        cat_title = r'$N_{jets}$: inclusive'
    else:
        ff_dnn = f'ff_DR_dnn_{split}'
        cat_title = 'inclusive'

    counts_SR_like, bin_edges = np.histogram(df_srlike[var], weights = df_srlike.weight_qcd, bins = bins)
    counts_FF_AR_like, _ = np.histogram(df_arlike[var], weights = df_arlike.weight_qcd * df_arlike[ff_dnn], bins = bins)

    variance_SR_like, _ = np.histogram(df_srlike[var], weights = df_srlike.weight_qcd**2, bins = bins)
    variance_FF_AR_like, _ = np.histogram(
        df_arlike[var], 
        weights = (df_arlike.weight_qcd * df_arlike[ff_dnn])**2,
        bins = bins)

    err_SR_like = np.sqrt(variance_SR_like)
    err_FF_AR_like = np.sqrt(variance_FF_AR_like)

    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    err_bin = 0.5 * bin_widths


    fig, ax = plt.subplots(
        2,
        1,
        figsize=(11.7, 9.1),
        sharex=True,
        gridspec_kw={
            'height_ratios': [4, 1],
            'hspace': 0.05,
        },
        constrained_layout=True,
    )
    CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, cat_title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    ax[0].errorbar(
        bin_centers,
        counts_SR_like,
        yerr=err_SR_like,
        xerr=err_bin,
        fmt='o',
        color='black',
        label='data(SR-like)',
        markersize=6,
        elinewidth=1.2,
        capsize=0,
    )

    ax[0].stairs(counts_FF_AR_like, bin_edges, label = r'$F_\mathrm{F} \cdot $ data(AR-like, leading $\tau$)', ls = '--', linewidth = 2)

    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend()
    adjust_ylim_for_legend(ax[0])
    ratio = np.divide(counts_SR_like, counts_FF_AR_like, out=np.zeros_like(counts_SR_like, dtype=float), where=counts_FF_AR_like > 0)
    ratio_err_SR_like = np.divide(err_SR_like, counts_FF_AR_like, out=np.zeros_like(err_SR_like), where=counts_FF_AR_like > 0)
    ratio_err_FF_AR_like = np.divide(err_FF_AR_like, counts_FF_AR_like, out=np.zeros_like(err_FF_AR_like), where=counts_FF_AR_like > 0)

    ax[1].errorbar(bin_centers, ratio, xerr = err_bin, yerr = ratio_err_SR_like, fmt='o', color='black', markersize=6, label='ratio')
    ax[1].fill_between(
        bin_centers,
        1 - ratio_err_FF_AR_like,
        1 + ratio_err_FF_AR_like,
        color='gray',
        alpha=0.3,
        step='mid',
        label='Stat. Unc.',
    )
    ax[1].set_ylabel("Data / Model", loc='center')
    ax[1].set_ylim([0.75, 1.25])
    ax[1].grid(True, linestyle=':', alpha=0.7)
    ax[1].tick_params(direction='in', top=True, right=True)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, frameon=False)
    ax[1].set_xlabel(label)
    ax[0].set_xlim(bins[0], bins[-1])
    _align_closure_ylabels(fig, ax)

    return fig, ax

def _grouping_masks(frame, grouping):
    if grouping == 'tau_decaymode':
        grouping = 'tau_decaymode_2'

    if grouping == 'tau_decaymode_2':
        return [
            (frame.tau_decaymode_2 == 0, r't_dm $=$ 0'),
            (frame.tau_decaymode_2 == 1, r't_dm $=$ 1'),
            (frame.tau_decaymode_2 == 10, r't_dm $=$ 10'),
            (frame.tau_decaymode_2 == 11, r't_dm $=$ 11'),
        ]

    if grouping == 'njets':
        return [
            (frame.njets == 0, r'njets $=$ 0'),
            (frame.njets == 1, r'njets $=$ 1'),
            (frame.njets >= 2, r'njets $\geq$ 2'),
        ]

    if grouping == 'tau_decaymode_1':
        return [
            (frame.tau_decaymode_1 == 0, r't_dm $=$ 0'),
            (frame.tau_decaymode_1 == 1, r't_dm $=$ 1'),
            (frame.tau_decaymode_1 == 10, r't_dm $=$ 10'),
            (frame.tau_decaymode_1 == 11, r't_dm $=$ 11'),
        ]

    raise ValueError(f'Unsupported grouping: {grouping}')


def plot_fake_factors_grouped(df, category_title, grouping='njets', clipped = True, mode='dnn', corr=False):
    hep.style.use(hep.style.CMS)

    if (mode=='nf' or mode=='classic') and grouping=='tau_decaymode':
        return None, None

    if mode == 'classic' and not clipped:
        return None, None

    if corr: corr = '_corr'
    else: corr = ''

    if clipped:
        if corr:
            bins_tau1 = np.linspace(0, 0.6, 51) if mode == 'classic' else np.linspace(0, 1.25, 51)
            bins_tau2 = np.linspace(0, 0.6, 51) if mode == 'classic' else np.linspace(0, 1.25, 51)
        else:
            bins_tau1 = np.linspace(0.2, 0.4, 51) if mode == 'classic' else np.linspace(0, 1.25, 51)
            bins_tau2 = np.linspace(0.2, 0.4, 51) if mode == 'classic' else np.linspace(0, 1.25, 51)
            
        if grouping == 'tau_decaymode':
            ff_tau1 = f'ff_{mode}_tau1_tau_dm{corr}'
            ff_tau2 = f'ff_{mode}_tau2_tau_dm{corr}'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            if mode == 'classic':
                ff_tau1 = f'ff_{mode}_tau1{corr}'
                ff_tau2 = f'ff_{mode}_tau2{corr}'
            else:
                ff_tau1 = f'ff_{mode}_tau1_njets{corr}'
                ff_tau2 = f'ff_{mode}_tau2_njets{corr}'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')
    else:
        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)

        if grouping == 'tau_decaymode':
            ff_tau1 = f'ff_unclipped_{mode}_tau1_tau_dm{corr}'
            ff_tau2 = f'ff_unclipped_{mode}_tau2_tau_dm{corr}'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            ff_tau1 = f'ff_unclipped_{mode}_tau1_njets{corr}'
            ff_tau2 = f'ff_unclipped_{mode}_tau2_njets{corr}'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')


    frame_tau1 = df.data.AR_tau1
    frame_tau2 = df.data.AR_tau2
    if mode == 'nf':
        frame_tau1 = _nf_distribution_frame(frame_tau1, ff_tau1, clipped=clipped)
        frame_tau2 = _nf_distribution_frame(frame_tau2, ff_tau2, clipped=clipped)
        bins_tau1 = bins_tau2 = _nf_distribution_bins(frame_tau1[ff_tau1], frame_tau2[ff_tau2])

    if isinstance(grouping, list):
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping[0])
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping[1])
    else:
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping)
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping)

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))


    n1 = ax[0].hist(frame_tau1[ff_tau1], bins=bins_tau1, histtype='step', linewidth=2, label=r'Leading $\tau_h$: incl')
    for group_index, (mask, mask_label) in enumerate(group_mask_tau1):
        color = 'green' if grouping == 'njets' and group_index == 2 else None
        ax[0].hist(frame_tau1[ff_tau1][mask], bins=bins_tau1, histtype='step', ls='--', color=color, label=f'{mask_label}')
    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend(loc = 'upper right', prop={'size': 15})
    ax[0].set_ylim(top=1.2 * np.max(n1[0]))


    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title=category_title)

    ax[1].set_ylabel('Events')
    _format_event_axes(ax[1])
    n2 = ax[1].hist(frame_tau2[ff_tau2], bins=bins_tau2, histtype='step', linewidth=2, label=r'Trailing $\tau_h$: incl')
    for group_index, (mask, mask_label) in enumerate(group_mask_tau2):
        color = 'green' if grouping == 'njets' and group_index == 2 else None
        ax[1].hist(frame_tau2[ff_tau2][mask], bins=bins_tau2, histtype='step', ls='--', color=color, label=f'{mask_label}')
    ax[1].set_xlabel(r'$F_{\mathrm{F}}$ value')
    ax[1].legend(loc = 'upper right', prop={'size': 15})

    return fig, ax

def plot_fake_factors_grouped_incl(df, incl, category_title, grouping='tau_decaymode', clipped = True):
    hep.style.use(hep.style.CMS)

    if clipped:
        bins = np.linspace(0, 0.8, 51)

        if grouping == 'tau_decaymode':
            ff = f'ff_dnn_incl_{incl}_tau_dm'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            ff = f'ff_dnn_incl_{incl}_njets'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')
    else:
        bins = np.linspace(0, 0.8, 51)

        if grouping == 'tau_decaymode':
            ff = f'ff_unclipped_dnn_incl_{incl}_tau_dm'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            ff = f'ff_unclipped_dnn_incl_{incl}_njets'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')


    frame = df.data.AR

    group_mask = _grouping_masks(frame, grouping)

    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))


    n1 = ax.hist(frame[ff], bins=bins, histtype='step', linewidth=2, label=r'$\tau_h$ incl: $N_{jets}$ incl')
    for mask, mask_label in group_mask:
        ax.hist(frame[ff][mask], bins=bins, histtype='step', ls='--', label=f'{mask_label}')
    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.legend(loc = 'upper right', prop={'size': 20})
    ax.set_ylim(top=1.2 * np.max(n1[0]))


    CMS_CHANNEL_TITLE([ax])
    CMS_LUMI_TITLE([ax])
    CMS_LABEL([ax])
    #CMS_CATEGORY_TITLE([ax], title=category_title)

    return fig, ax

def plot_fake_factors_grouped_3split(
    df, category_title, grouping='tau_decaymode', clipped = True, AR_comb=False
    ):
    hep.style.use(hep.style.CMS)

    if clipped:
        bins_tau1 = np.linspace(0, 0.5, 51)
        bins_tau2 = np.linspace(0, 0.5, 51)
        bins_tau3 = np.linspace(0, 0.5, 51)

        if grouping == 'tau_decaymode':
            ff_tau1 = 'ff_dnn_1_tau_dm'
            ff_tau2 = 'ff_dnn_2_tau_dm'
            ff_tau3 = 'ff_dnn_3_tau_dm'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            ff_tau1 = 'ff_dnn_1_njets'
            ff_tau2 = 'ff_dnn_2_njets'
            ff_tau3 = 'ff_dnn_3_njets'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')
    else:
        bins_tau1 = np.linspace(0, 2., 51)
        bins_tau2 = np.linspace(0, 2., 51)
        bins_tau3 = np.linspace(0, 2., 51)

        if grouping == 'tau_decaymode':
            ff_tau1 = 'ff_unclipped_dnn_1_tau_dm'
            ff_tau2 = 'ff_unclipped_dnn_2_tau_dm'
            ff_tau3 = 'ff_unclipped_dnn_3_tau_dm'
            grouping = ['tau_decaymode_1', 'tau_decaymode_2']
        elif grouping == 'njets':
            ff_tau1 = 'ff_unclipped_dnn_1_njets'
            ff_tau2 = 'ff_unclipped_dnn_2_njets'
            ff_tau3 = 'ff_unclipped_dnn_3_njets'
        else:
            raise ValueError(f'Unsupported grouping: {grouping}')


    if AR_comb:
        frame_tau1 = frame_tau2 = frame_tau3 = df.data.AR_comb
    else:
        frame_tau1, frame_tau2, frame_tau3 = df.data.AR_1, df.data.AR_2, df.data.AR_3

    if isinstance(grouping, list):
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping[0])
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping[1])
        group_mask_tau3 = _grouping_masks(frame_tau3, grouping[2])
    else:
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping)
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping)
        group_mask_tau3 = _grouping_masks(frame_tau3, grouping)

    fig, ax = plt.subplots(3, 1, figsize=(11.7, 9.1))


    n1 = ax[0].hist(frame_tau1[ff_tau1], bins=bins_tau1, histtype='step', linewidth=2, label=r'AR 1: $N_{jets}$ incl')
    for mask, mask_label in group_mask_tau1:
        ax[0].hist(frame_tau1[ff_tau1][mask], bins=bins_tau1, histtype='step', ls='--', label=f'{mask_label}')
    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend(loc = 'upper right', prop={'size': 15})
    ax[0].set_ylim(top=1.2 * np.max(n1[0]))


    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title=category_title)

    n2 = ax[1].hist(frame_tau2[ff_tau2], bins=bins_tau2, histtype='step', linewidth=2, label=r'AR 2: $N_{jets}$ incl')
    for mask, mask_label in group_mask_tau2:
        ax[1].hist(frame_tau2[ff_tau2][mask], bins=bins_tau2, histtype='step', ls='--', label=f'{mask_label}')
    _format_event_axes(ax[1])
    ax[1].set_xlabel(r'$F_{\mathrm{F}}$ value')
    ax[1].legend(loc = 'upper right', prop={'size': 15})

    ax[2].set_ylabel('Events')
    _format_event_axes(ax[2])
    n3 = ax[2].hist(frame_tau3[ff_tau3], bins=bins_tau3, histtype='step', linewidth=2, label=r'AR 3: $N_{jets}$ incl')
    for mask, mask_label in group_mask_tau3:
        ax[2].hist(frame_tau3[ff_tau3][mask], bins=bins_tau3, histtype='step', ls='--', label=f'{mask_label}')
    ax[2].set_xlabel(r'$F_{\mathrm{F}}$ value')
    ax[2].legend(loc = 'upper right', prop={'size': 15})

    return fig, ax

def plot_fake_factors_grouped_combTaus(df, category_title, grouping='tau_decaymode', mode='dnn', corr=False):
    hep.style.use(hep.style.CMS)

    if (mode=='nf' or mode=='classic') and grouping=='tau_decaymode':
        return None, None

    if corr: corr = '_corr'
    else: corr = ''

    if grouping == 'tau_decaymode':
        ff1 = f'ff_{mode}_tau1_tau_dm{corr}'
        ff2 = f'ff_{mode}_tau2_tau_dm{corr}'
        grouping = ['tau_decaymode_1', 'tau_decaymode_2']
    elif grouping == 'njets':
        if mode == 'classic':
            ff1 = f'ff_{mode}_tau1{corr}'
            ff2 = f'ff_{mode}_tau2{corr}'
        else:
            ff1 = f'ff_{mode}_tau1_njets{corr}'
            ff2 = f'ff_{mode}_tau2_njets{corr}'
    else:
        raise ValueError(f'Unsupported grouping: {grouping}')

    bins_tau1 = np.linspace(0, 1.25, 51)
    bins_tau2 = np.linspace(0, 1.25, 51)

    frame_tau1 = df.data.AR_tau1
    frame_tau2 = df.data.AR_tau2
    if mode == 'nf':
        frame_tau1 = _nf_distribution_frame(frame_tau1, ff1, clipped=True)
        frame_tau2 = _nf_distribution_frame(frame_tau2, ff2, clipped=True)
        bins_tau1 = bins_tau2 = _nf_distribution_bins(frame_tau1[ff1], frame_tau2[ff2])

    if isinstance(grouping, list):
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping[0])
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping[1])
    else:
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping)
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping)

    n1, binedges = np.histogram(frame_tau1[ff1], bins=bins_tau1)
    n2, _ = np.histogram(frame_tau2[ff2], bins=bins_tau2)

    n = n1 + n2

    n1_split = []
    n2_split = []

    for mask, mask_label in group_mask_tau1:
        h,_ = np.histogram(frame_tau1[ff1][mask], bins=bins_tau1)
        n1_split.append(h)

    for mask, mask_label in group_mask_tau2:
        h,_ = np.histogram(frame_tau2[ff2][mask], bins=bins_tau2)
        n2_split.append(h)

    n_split = []
    for i in range(len(n1_split)):
        n_split.append(n1_split[i] + n2_split[i])
      
    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))
    CMS_CHANNEL_TITLE(ax)
    CMS_LUMI_TITLE(ax)
    CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title=category_title)

    ax.stairs(n, binedges, linewidth=2, label=r'Combined $\tau_h$: incl')

    for x, (_, mask_label) in zip(n_split, group_mask_tau1):
        ax.stairs(x, binedges, ls='--', label=f'{mask_label}')

    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel(r'$F_{\mathrm{F}}$ value')
    ax.set_ylim(top=1.2*np.max(n))
    ax.legend(loc = 'upper right', prop={'size': 20})

    return fig, ax

def plot_fake_factors_grouped_combTaus_3split(df, category_title, grouping='njets', AR_comb=False):
    hep.style.use(hep.style.CMS)

    if grouping == 'tau_decaymode':
        ff1 = 'ff_dnn_1_tau_dm'
        ff2 = 'ff_dnn_2_tau_dm'
        ff3 = 'ff_dnn_3_tau_dm'
        grouping = ['tau_decaymode_1', 'tau_decaymode_2']
    elif grouping == 'njets':
        ff1 = 'ff_dnn_1_njets'
        ff2 = 'ff_dnn_2_njets'
        ff3 = 'ff_dnn_3_njets'
    else:
        raise ValueError(f'Unsupported grouping: {grouping}')

    bins_tau1 = np.linspace(0, 0.5, 51)
    bins_tau2 = np.linspace(0, 0.5, 51)
    bins_tau3 = np.linspace(0, 0.5, 51)

    if AR_comb:
        frame_tau1 = frame_tau2 = frame_tau3 = df.data.AR_comb
    else:
        frame_tau1, frame_tau2, frame_tau3 = df.data.AR_1, df.data.AR_2, df.data.AR_3

    if isinstance(grouping, list):
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping[0])
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping[1])
        group_mask_tau3 = _grouping_masks(frame_tau3, grouping[2])
    else:
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping)
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping)
        group_mask_tau3 = _grouping_masks(frame_tau3, grouping)

    n1, binedges = np.histogram(frame_tau1[ff1], bins=bins_tau1)
    n2, _ = np.histogram(frame_tau2[ff2], bins=bins_tau2)
    n3, _ = np.histogram(frame_tau3[ff3], bins=bins_tau3)

    if AR_comb:
        total_ff = frame_tau1[ff1] + frame_tau1[ff2] + frame_tau1[ff3]
        n, binedges = np.histogram(total_ff, bins=bins_tau1)
    else:
        n = n1 + n2 + n3

    n1_split = []
    n2_split = []
    n3_split = []

    for mask, mask_label in group_mask_tau1:
        h,_ = np.histogram(frame_tau1[ff1][mask], bins=bins_tau1)
        n1_split.append(h)

    for mask, mask_label in group_mask_tau2:
        h,_ = np.histogram(frame_tau2[ff2][mask], bins=bins_tau2)
        n2_split.append(h)

    for mask, mask_label in group_mask_tau3:
        h,_ = np.histogram(frame_tau3[ff3][mask], bins=bins_tau3)
        n3_split.append(h)

    n_split = []
    for i in range(len(n1_split)):
        if AR_comb:
            mask, _ = group_mask_tau1[i]
            h, _ = np.histogram(total_ff[mask], bins=bins_tau1)
            n_split.append(h)
        else:
            n_split.append(n1_split[i] + n2_split[i] + n3_split[i])

    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))
    CMS_CHANNEL_TITLE(ax)
    CMS_LUMI_TITLE(ax)
    CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title=category_title)

    ax.stairs(n, binedges, linewidth=2, label=r'Combined $F_F$: $N_{jets}$ incl')

    for x, (_, mask_label) in zip(n_split, group_mask_tau1):
        ax.stairs(x, binedges, ls='--', label=f'{mask_label}')

    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel(r'$F_{\mathrm{F}}$ value')
    ax.set_ylim(top=1.2*np.max(n))
    ax.legend(loc = 'upper right', prop={'size': 20})

    return fig, ax

def plot_fake_factors_in_dr_grouped(df, category_title, grouping='tau_decaymode', mode='dnn', corr=False):
    hep.style.use(hep.style.CMS)

    if mode=='nf' or mode=='classic':
        return None, None

    #if corr: corr = '_corr'
    #else: corr = ''
    corr = ''

    if grouping == 'tau_decaymode':
        ff_tau1 = f'ff_DR_dnn_tau1_tau_dm{corr}'
        ff_tau2 = f'ff_DR_dnn_tau2_tau_dm{corr}'
        grouping = ['tau_decaymode_1', 'tau_decaymode_2']
    elif grouping == 'njets':
        ff_tau1 = f'ff_DR_dnn_tau1_njets{corr}'
        ff_tau2 = f'ff_DR_dnn_tau2_njets{corr}'
    else:
        raise ValueError(f'Unsupported grouping: {grouping}')

    bins_tau1 = np.linspace(0, 1.0, 51)
    bins_tau2 = np.linspace(0, 1.0, 51)

    frame_tau1 = df.data.AR_like_tau1
    frame_tau2 = df.data.AR_like_tau2

    if isinstance(grouping, list):
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping[0])
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping[1])
    else:
        group_mask_tau1 = _grouping_masks(frame_tau1, grouping)
        group_mask_tau2 = _grouping_masks(frame_tau2, grouping)

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))
    n1 = ax[0].hist(frame_tau1[ff_tau1], bins=bins_tau1, histtype='step', linewidth=2, label=r'Leading $\tau_h$: incl')
    for mask, mask_label in group_mask_tau1:
        ax[0].hist(frame_tau1[ff_tau1][mask], bins=bins_tau1, histtype='step', ls='--', label=f'{mask_label}')
    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].legend(loc = 'center left', prop={'size': 15})
    ax[0].set_ylim(top=1.2 * np.max(n1[0]))

    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title=category_title)

    ax[1].set_ylabel('Events')
    _format_event_axes(ax[1])
    ax[1].hist(frame_tau2[ff_tau2], bins=bins_tau2, histtype='step', linewidth=2, label=r'Trailing $\tau_h$: incl')
    for mask, mask_label in group_mask_tau2:
        ax[1].hist(frame_tau2[ff_tau2][mask], bins=bins_tau2, histtype='step', ls='--', label=f'{mask_label}')
    ax[1].legend(loc = 'upper left', prop={'size': 15})

    return fig, ax

def plot_NN_output_FF(
        NN_output_SR_like,
        NN_output_AR_like,
        FF,
        process = 'Wjets',
        ):
    hep.style.use(hep.style.CMS)
    bins = np.linspace(0, 1, 51)

    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    ax[0].hist(NN_output_SR_like, bins=bins, histtype='step', linewidth=2, label='SR-like')
    ax[0].hist(NN_output_AR_like, bins=bins, histtype='step', linewidth=2, label='AR-like')
    
    ax[0].set_ylabel('Events')
    _format_event_axes(ax[0])
    ax[0].set_ylabel('NN output')
    ax[0].legend(prop={'size': 9}, loc = 'upper right')
    ax[0].set_ylim(0, 20000)

    CMS_CHANNEL_TITLE([ax[0]])
    CMS_LUMI_TITLE([ax[0]])
    CMS_LABEL([ax[0]])
    #CMS_CATEGORY_TITLE([ax[0]], title=process)

    ax[1].set_ylabel('Events')
    _format_event_axes(ax[1])
    ax[1].hist(FF, bins=bins, histtype='step', linewidth=2)
    ax[1].set_xlabel('fake factors')
    return fig, ax

def plot_fake_factors_ungrouped_splitAndincl(
        df_split,
        df_incl,
        incl = 'or',
        norm = False
) -> None:
    hep.style.use(hep.style.CMS)
	

    ff_dnn_tau1 = 'ff_dnn_tau1'
    ff_dnn_tau2 = 'ff_dnn_tau2'
    ff_dnn_incl = f'ff_dnn_incl_{incl}'

    bins_tau1 = np.linspace(0, 1., 51)
    bins_tau2 = np.linspace(0, 1., 51)
    bins = np.linspace(0, 1., 51)
    print(bins)
    

    fig, ax = plt.subplots(2, 1, figsize=(11.7, 9.1))


    

    lenff_split = len(df_split.data.AR_tau1[ff_dnn_tau1]) + len(df_split.data.AR_tau2[ff_dnn_tau2])
    lenar_split = len(df_split.data.AR_tau1) + len(df_split.data.AR_tau2)
    lenw_split = np.sum(df_split.data.AR_tau1['weight']) + np.sum(df_split.data.AR_tau2['weight'])
    lenff_incl = len(df_incl.data.AR[ff_dnn_incl])
    lenar_incl = len(df_incl.data.AR)
    lenw_incl = np.sum(df_incl.data.AR['weight'])

    """
    print("tau split:")
    print(lenff_split)
    print(lenar_split)
    print(lenw_split)

    print("tau incl:")
    print(lenff_incl)
    print(lenar_incl)
    print(lenw_incl)
    """

    fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

    CMS_CHANNEL_TITLE(ax)
    CMS_LUMI_TITLE(ax)
    CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title='inclusive')

    if norm:
        n1, binedges = np.histogram(df_split.data.AR_tau1[ff_dnn_tau1]*0.5, bins=bins_tau1, density=True)
        n2, _ = np.histogram(df_split.data.AR_tau2[ff_dnn_tau2]*0.5, bins=bins_tau2, density=True)
        n = n1 + n2
        ax.stairs(n/2, binedges, linewidth=2, label=r'$\tau_h$ split')
        m = ax.hist(df_incl.data.AR[ff_dnn_incl], bins=bins, density=True, histtype = 'step', linewidth = 2, label=r'$\tau_h$ inclusive')
        print(np.sum(n/2) *0.02)
        print(np.sum(m[0]))
    else:
        n1, binedges = np.histogram(df_split.data.AR_tau1[ff_dnn_tau1]*0.5, bins=bins_tau1)
        n2, _ = np.histogram(df_split.data.AR_tau2[ff_dnn_tau2]*0.5, bins=bins_tau2)
        n = n1 + n2
        ax.stairs(n, binedges, linewidth=2, label=r'$\tau_h$ split')
        m = ax.hist(df_incl.data.AR[ff_dnn_incl], bins=bins, histtype = 'step', linewidth = 2, label=r'$\tau_h$ inclusive')

    ax.set_ylabel('Events')
    _format_event_axes(ax)
    ax.set_xlabel("fake_factor")
    ax.set_ylim(top=1.2*np.max([np.max(n), np.max(m[0])]))
    ax.legend()
    return fig, ax

def plot_fractions(title, frac, var1_edges, var2_edges, global_frac, global_std, label, var1='pt_1', var2='pt_2'):
    hep.style.use(hep.style.CMS)
    frac = np.array(frac)
    n_var1, n_var2 = frac.shape
    labels_above = var1 != 'pt_1' or var2 != 'pt_2'

    if labels_above:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.5))
    else:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

    cms_label = CMS_LABEL(ax)
    #CMS_CATEGORY_TITLE(ax, title=title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    if labels_above:
        cms_label.set_position((0.0, 1.08))
        cms_label.set_verticalalignment('bottom')

    diff = np.abs(np.nanmin(frac.T)) if np.abs(np.nanmin(frac.T))> np.abs(np.nanmax(frac.T)) else np.abs(np.nanmax(frac.T))

    image = ax.imshow(
        frac.T,
        origin="lower",
        aspect="equal",
        interpolation="none",
        cmap="RdBu",
        extent=(-0.5, n_var1 - 0.5, -0.5, n_var2 - 0.5),
        vmin=0.4 if title=='AR' or title=='AR_like' else -diff,
        vmax=0.6 if title=='AR' or title=='AR_like' else diff,
    )

    for var2_bin in range(n_var2):
        for var1_bin in range(n_var1):
            value = frac.T[var2_bin, var1_bin]

            if np.isfinite(value):
                ax.text(
                    var1_bin,
                    var2_bin,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="black" if value > (0.43 if title=='AR' or title=='AR_like' else -0.06) and value < (0.57 if title=='AR' or title=='AR_like' else 0.06) else "white",
                    fontsize=8,
                )

            # Values outside of range get outlined black
            #if (value < 0.4 or value > 0.609) and (title=='AR' or title=='AR_like'):
            #    rectangle = plt.Rectangle(
            #        (var1_bin - 0.5, var2_bin - 0.5),
            #        1,
            #        1,
            #        fill=False,
            #        edgecolor="grey",
            #        linewidth=2,
            #    )
            #    ax.add_patch(rectangle)

    # Positions of bin boundaries.
    x_boundaries = np.arange(n_var1 + 1) - 0.5
    y_boundaries = np.arange(n_var2 + 1) - 0.5

    # Format the actual var bin edges.
    edge_labels_x = [
        f"{edge:.1f}" if np.isfinite(edge) else "∞"
        for edge in var1_edges
    ]
    edge_labels_y = [
            f"{edge:.1f}" if np.isfinite(edge) else "∞"
            for edge in var2_edges
        ]

    

    ax.set_xticks(x_boundaries)
    ax.set_yticks(y_boundaries)
    ax.set_xticklabels(edge_labels_x, rotation=45, ha="right", fontsize=15)
    ax.set_yticklabels(edge_labels_y, fontsize=15)

    if labels_above:
        ax.text(0.0, 1.04,
                f"Mean = {global_frac:.3f}   Std = {global_std:.3f}",
                fontsize=18, ha='left', va='bottom', transform=ax.transAxes)
    else:
        ax.text(0.04, 0.85,
                f"Mean = {global_frac:.3f} \nStd = {global_std:.3f}",
                fontsize=18, ha='left', va='top', transform=ax.transAxes, ma='left')

    # Draw lines along the square boundaries.
    ax.grid(
        which="major",
        color="white",
        linewidth=0.6,
        alpha=0.6,
    )

    ax.set_xlabel(label(var1))
    ax.set_ylabel(label(var2))

    fig.colorbar(image, ax=ax, label="Fraction factor")
    fig.tight_layout()
    return fig, ax

def plot_fractions_3split(title, frac, var1_edges, var2_edges, global_frac, global_std, label, var1='pt_1', var2='pt_2', max_bins=0):
    """Plot fractions, optionally averaging adjacent cells for display only.

    max_bins limits each axis (0 keeps the original grid). Block means give
    equal weight to finite cells, not to events. Global statistics stay unchanged.
    """
    hep.style.use(hep.style.CMS)
    frac = np.asarray(frac, dtype=float)
    if max_bins < 0:
        raise ValueError('max_bins must be non-negative')
    averaged = max_bins > 0 and max(frac.shape) > max_bins
    if averaged:
        boundaries = [
            np.linspace(0, n, min(n, max_bins) + 1, dtype=int)
            for n in frac.shape
        ]
        reduced = np.full(tuple(len(b) - 1 for b in boundaries), np.nan)
        for i, (start_x, end_x) in enumerate(zip(boundaries[0][:-1], boundaries[0][1:])):
            for j, (start_y, end_y) in enumerate(zip(boundaries[1][:-1], boundaries[1][1:])):
                block = frac[start_x:end_x, start_y:end_y]
                finite = block[np.isfinite(block)]
                if finite.size:
                    reduced[i, j] = finite.mean()
        frac = reduced
        var1_edges = np.asarray(var1_edges)[boundaries[0]]
        var2_edges = np.asarray(var2_edges)[boundaries[1]]

    n_var1, n_var2 = frac.shape
    labels_above = var1 != 'pt_1' or var2 != 'pt_2'

    if labels_above:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.5))
    else:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

    cms_label = CMS_LABEL(ax)
    CMS_CATEGORY_TITLE(ax, title=title)
    CMS_LUMI_TITLE(ax)
    CMS_CHANNEL_TITLE(ax)

    if labels_above:
        cms_label.set_position((0.0, 1.08))
        cms_label.set_verticalalignment('bottom')

    diff = np.abs(np.nanmin(frac.T)) if np.abs(np.nanmin(frac.T))> np.abs(np.nanmax(frac.T)) else np.abs(np.nanmax(frac.T))

    image = ax.imshow(
        frac.T,
        origin="lower",
        aspect="equal",
        interpolation="none",
        cmap="RdBu",
        extent=(-0.5, n_var1 - 0.5, -0.5, n_var2 - 0.5),
        vmin=0.2 if title=='AR' or title=='AR_like' else -diff,
        vmax=0.46 if title=='AR' or title=='AR_like' else diff,
    )

    for var2_bin in range(n_var2):
        for var1_bin in range(n_var1):
            value = frac.T[var2_bin, var1_bin]

            if np.isfinite(value):
                ax.text(
                    var1_bin,
                    var2_bin,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="black" if value > (0.24 if title=='AR' or title=='AR_like' else -0.06) and value < (0.42 if title=='AR' or title=='AR_like' else 0.06) else "white",
                    fontsize=8,
                )

            # Values outside of range get outlined red
            #if (value < 0.2 or value > 0.469) and (title=='AR' or title=='AR_like'):
            #    rectangle = plt.Rectangle(
            #        (var1_bin - 0.5, var2_bin - 0.5),
            #        1,
            #        1,
            #        fill=False,
            #        edgecolor="red",
            #        linewidth=2,
            #    )
            #    ax.add_patch(rectangle)

    # Positions of bin boundaries.
    x_boundaries = np.arange(n_var1 + 1) - 0.5
    y_boundaries = np.arange(n_var2 + 1) - 0.5

    # Format the actual var bin edges.
    edge_labels_x = [
        f"{edge:.1f}" if np.isfinite(edge) else "∞"
        for edge in var1_edges
    ]
    edge_labels_y = [
            f"{edge:.1f}" if np.isfinite(edge) else "∞"
            for edge in var2_edges
        ]

    

    ax.set_xticks(x_boundaries)
    ax.set_yticks(y_boundaries)
    ax.set_xticklabels(edge_labels_x, rotation=45, ha="right", fontsize=15)
    ax.set_yticklabels(edge_labels_y, fontsize=15)

    if labels_above:
        ax.text(0.0, 1.04,
                f"Mean = {global_frac:.3f}   Std = {global_std:.3f}",
                fontsize=18, ha='left', va='bottom', transform=ax.transAxes)
    else:
        ax.text(0.04, 0.85,
                f"Mean = {global_frac:.3f} \nStd = {global_std:.3f}",
                fontsize=18, ha='left', va='top', transform=ax.transAxes, ma='left')

    # Draw lines along the square boundaries.
    ax.grid(
        which="major",
        color="white",
        linewidth=0.6,
        alpha=0.6,
    )

    ax.set_xlabel(label(var1))
    ax.set_ylabel(label(var2))

    fig.colorbar(image, ax=ax, label="Fraction factor (mean of original bins)" if averaged else "Fraction factor")
    fig.tight_layout()
    return fig, ax

def plot_fractions_grouped(title, grouped_frac, grouping, safe_path, label, var1='pt_1', var2='pt_2'):
    hep.style.use(hep.style.CMS)
    if grouping == 'tau_decaymode':
        grouping_key = ['0', '1', '10', '11']
        group_name = 'tau_dm'
        cat_title = r'$\tau$ DM'
    elif grouping == 'njets':
        grouping_key = ['0', '1', '2_1000']
        group_name = 'njets'
        cat_title = r'$N_{jets}$'
    else:
        raise ValueError(f'Unsupported grouping: {grouping}')

    labels_above = var1 != 'pt_1' or var2 != 'pt_2'

    for key in grouping_key:
        frac_arlike = grouped_frac[key]

        if isinstance(frac_arlike, dict):
            frac = frac_arlike['fraction']
            var1_edges = frac_arlike['pt1_edges']
            var2_edges = frac_arlike['pt2_edges']
            global_frac = frac_arlike['global_frac']
            global_std = frac_arlike['global_std']
        else:
            frac, var1_edges, var2_edges, global_frac, global_std = frac_arlike
        


        frac = np.array(frac)
        n_var1, n_var2 = frac.shape

        if labels_above:
            fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.5))
        else:
            fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

        cms_label = CMS_LABEL(ax)
        CMS_CATEGORY_TITLE(ax, title=title)
        CMS_LUMI_TITLE(ax)
        CMS_CHANNEL_TITLE(ax)

        if labels_above:
            cms_label.set_position((0.0, 1.08))
            cms_label.set_verticalalignment('bottom')

        diff = np.abs(np.nanmin(frac.T)) if np.abs(np.nanmin(frac.T))> np.abs(np.nanmax(frac.T)) else np.abs(np.nanmax(frac.T))

        image = ax.imshow(
            frac.T,
            origin="lower",
            aspect="equal",
            interpolation="none",
            cmap="RdBu",
            extent=(-0.5, n_var1 - 0.5, -0.5, n_var2 - 0.5),
            vmin=0.4 if title=='AR' or title=='AR_like' else -diff,
            vmax=0.6 if title=='AR' or title=='AR_like' else diff,
        )

        for var2_bin in range(n_var2):
            for var1_bin in range(n_var1):
                value = frac.T[var2_bin, var1_bin]

                if np.isfinite(value):
                    ax.text(
                        var1_bin,
                        var2_bin,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color="black" if value < 0.57 and value > 0.43 else "white",
                        fontsize=8,
                    )

        geq = r'$\geq$'
        cat = f"{cat_title}{geq}2" if key=="2_1000" else f"{cat_title}={key}"
        
        if labels_above:
            ax.text(0.0, 1.04,
                    f"{cat}: Mean = {global_frac:.3f}   Std = {global_std:.3f}",
                    fontsize=18, ha='left', va='bottom', transform=ax.transAxes)
        else:
            ax.text(0.04, 0.85, f"{cat}:", fontsize=20,  ha='left', va='top', transform=ax.transAxes, ma='left')
            ax.text(0.14, 0.80, "Mean\nStd", fontsize=20, ha="right", va="top", transform=ax.transAxes)
            ax.text(0.145, 0.80, f"= {global_frac:.3f}\n= {global_std:.3f}", fontsize=20, ha="left", va="top", transform=ax.transAxes)

        # Positions of bin boundaries.
        x_boundaries = np.arange(n_var1 + 1) - 0.5
        y_boundaries = np.arange(n_var2 + 1) - 0.5

        # Format the actual var bin edges.
        edge_labels_x = [
            f"{edge:.1f}" if np.isfinite(edge) else "∞"
            for edge in var1_edges
        ]
        edge_labels_y = [
                f"{edge:.1f}" if np.isfinite(edge) else "∞"
                for edge in var2_edges
            ]

        

        ax.set_xticks(x_boundaries)
        ax.set_yticks(y_boundaries)
        ax.set_xticklabels(edge_labels_x, rotation=45, ha="right", fontsize=15)
        ax.set_yticklabels(edge_labels_y, fontsize=15)

        # Draw lines along the square boundaries.
        ax.grid(
            which="major",
            color="white",
            linewidth=0.6,
            alpha=0.6,
        )

        ax.set_xlabel(label(var1))
        ax.set_ylabel(label(var2))

        fig.colorbar(image, ax=ax, label="Fraction factor")
        fig.tight_layout()
        plt.savefig(safe_path / f'plot_fractions_{title}_{key}.png', dpi=150, bbox_inches='tight')
        plt.savefig(safe_path / f'plot_fractions_{title}_{key}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)

def plot_fractions_grouped_3split(title, grouped_frac, grouping, safe_path, tau, var1='pt_1', var2='pt_2', label=None):
    hep.style.use(hep.style.CMS)
    if grouping == 'tau_decaymode':
        grouping_key = ['0', '1', '10', '11']
        group_name = 'tau_dm'
        cat_title = r'$\tau$ DM'
    elif grouping == 'njets':
        grouping_key = ['0', '1', '2_1000']
        group_name = 'njets'
        cat_title = r'$N_{jets}$'
    else:
        raise ValueError(f'Unsupported grouping: {grouping}')

    labels_above = var1 != 'pt_1' or var2 != 'pt_2'

    for key in grouping_key:
        frac_arlike = grouped_frac[key]

        if isinstance(frac_arlike, dict):
            frac = frac_arlike['fraction']
            var1_edges = frac_arlike['pt1_edges']
            var2_edges = frac_arlike['pt2_edges']
            global_frac = frac_arlike['global_frac']
            global_std = frac_arlike['global_std']
        else:
            frac, var1_edges, var2_edges, global_frac, global_std = frac_arlike

        frac = np.array(frac)
        n_var1, n_var2 = frac.shape

        if labels_above:
            fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.5))
        else:
            fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

        cms_label = CMS_LABEL(ax)
        CMS_CATEGORY_TITLE(ax, title=title)
        CMS_LUMI_TITLE(ax)
        CMS_CHANNEL_TITLE(ax)

        if labels_above:
            cms_label.set_position((0.0, 1.08))
            cms_label.set_verticalalignment('bottom')

        diff = np.abs(np.nanmin(frac.T)) if np.abs(np.nanmin(frac.T))> np.abs(np.nanmax(frac.T)) else np.abs(np.nanmax(frac.T))

        image = ax.imshow(
            frac.T,
            origin="lower",
            aspect="equal",
            interpolation="none",
            cmap="RdBu",
            extent=(-0.5, n_var1 - 0.5, -0.5, n_var2 - 0.5),
            vmin=0.2 if title=='AR' or title=='AR_like' else -diff,
            vmax=0.46 if title=='AR' or title=='AR_like' else diff,
        )

        for var2_bin in range(n_var2):
            for var1_bin in range(n_var1):
                value = frac.T[var2_bin, var1_bin]

                if np.isfinite(value):
                    ax.text(
                        var1_bin,
                        var2_bin,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color="black" if value > 0.24 and value < 0.42 else "white",
                        fontsize=8,
                    )

                # Values outside of range get outlined red
                #if (value < 0.2 or value > 0.469) and (title=='AR' or title=='AR_like'):
                #    rectangle = plt.Rectangle(
                #        (var1_bin - 0.5, var2_bin - 0.5),
                #        1,
                #        1,
                #        fill=False,
                #        edgecolor="black",
                #        linewidth=2,
                #    )
                #    ax.add_patch(rectangle)

        geq = r'$\geq$'
        cat = f"{cat_title}{geq}2" if key=="2_1000" else f"{cat_title}={key}"
        if labels_above:
            ax.text(0.0, 1.04,
                    f"{cat}: Mean = {global_frac:.3f}   Std = {global_std:.3f}",
                    fontsize=18, ha='left', va='bottom', transform=ax.transAxes)
        else:
            ax.text(0.04, 0.85, f"{cat}:", fontsize=20,  ha='left', va='top', transform=ax.transAxes, ma='left')
            ax.text(0.14, 0.80, "Mean\nStd", fontsize=20, ha="right", va="top", transform=ax.transAxes)
            ax.text(0.145, 0.80, f"= {global_frac:.3f}\n= {global_std:.3f}", fontsize=20, ha="left", va="top", transform=ax.transAxes)
        
        # Positions of bin boundaries.
        x_boundaries = np.arange(n_var1 + 1) - 0.5
        y_boundaries = np.arange(n_var2 + 1) - 0.5

        # Format the actual var bin edges.
        edge_labels_x = [
            f"{edge:.1f}" if np.isfinite(edge) else "∞"
            for edge in var1_edges
        ]
        edge_labels_y = [
                f"{edge:.1f}" if np.isfinite(edge) else "∞"
                for edge in var2_edges
            ]

        

        ax.set_xticks(x_boundaries)
        ax.set_yticks(y_boundaries)
        ax.set_xticklabels(edge_labels_x, rotation=45, ha="right", fontsize=15)
        ax.set_yticklabels(edge_labels_y, fontsize=15)

        # Draw lines along the square boundaries.
        ax.grid(
            which="major",
            color="white",
            linewidth=0.6,
            alpha=0.6,
        )

        axis_labels = {'pt_1': r"$p_{T,1}$ [GeV]", 'pt_2': r"$p_{T,2}$ [GeV]", 'm_vis': r"$m_{vis}$ [GeV]"}
        ax.set_xlabel(label(var1) if label else axis_labels.get(var1, var1))
        ax.set_ylabel(label(var2) if label else axis_labels.get(var2, var2))

        fig.colorbar(image, ax=ax, label="Fraction factor")
        fig.tight_layout()
        plt.savefig(safe_path / f'plot_fractions_{title}_{key}.png', dpi=150, bbox_inches='tight')
        plt.savefig(safe_path / f'plot_fractions_{title}_{key}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)

def plot_in_hist1d(input_values, label, cat_title, input_name, save_dir, save_name, region='AR_like'):
    hep.style.use(hep.style.CMS)
    bins = np.linspace(0.0, 1.0, 51)

    if not isinstance(input_values, list):
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 9.1))

        CMS_LABEL(ax)
        CMS_CATEGORY_TITLE(ax, title=cat_title)
        CMS_LUMI_TITLE(ax)
        CMS_CHANNEL_TITLE(ax)

        ax.hist(input_values, bins=bins, histtype='step', linewidth=2, label=label)
        ax.set_xlabel(input_name)
        ax.set_ylabel('Events')
        _format_event_axes(ax)
        legend = ax.legend(loc="upper right", frameon=False)
        ax.annotate(
            f"Mean = {np.mean(input_values[i]):.3f}\n"
            f"Std = {np.std(input_values[i]):.3f}",
            xy=(1, 0),
            xycoords=legend,
            xytext=(0, -6),
            textcoords="offset points",
            fontsize=18,
            ha="right",
            va="top",
            multialignment="right",
            )
        fig.tight_layout()

        plt.savefig(save_dir / f'plot_f{save_name}_1d_{region}.png', dpi=150, bbox_inches='tight')
        plt.savefig(save_dir / f'plot_{save_name}_1d_{region}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)

    else:
        fig, ax = plt.subplots(len(input_values), 1, figsize=(11.7, 11.7))

        CMS_LABEL(ax[0])
        CMS_CATEGORY_TITLE(ax[0], title=cat_title)
        CMS_LUMI_TITLE(ax[0])
        CMS_CHANNEL_TITLE(ax[0])

        for i in range(len(input_values)): 
        
            ax[i].hist(input_values[i], bins=bins, histtype='step', linewidth=2, label=label[i])
            # A fixed location avoids recursive placement with legend-anchored text.
            legend = ax[i].legend(loc="upper right", frameon=False)
            ax[i].annotate(
                f"Mean = {np.mean(input_values[i]):.3f}\n"
                f"Std = {np.std(input_values[i]):.3f}",
                xy=(1, 0),
                xycoords=legend,
                xytext=(0, -6),
                textcoords="offset points",
                fontsize=18,
                ha="right",
                va="top",
                multialignment="right",
                )
            ax[i].set_ylabel('Events')
            _format_event_axes(ax[i])
            

        ax[len(input_values)-1].set_xlabel(input_name)
        fig.tight_layout()
        plt.savefig(save_dir / f'plot_{save_name}_{region}.png', dpi=150, bbox_inches='tight')
        plt.savefig(save_dir / f'plot_{save_name}_{region}.pdf', dpi=150, bbox_inches='tight')
        plt.close(fig)

def _nn_fraction_predictions(df, model_path, n_classes, training_variables, grouping=None, *, group_key=None, grouping_definition=None, wo_train=False, return_event_ids=False):
    """Return scores, weights, and optionally aligned IDs for selected events."""
    grouping = 'ungrouped' if grouping is None else grouping
    if n_classes not in (2, 3):
        raise ValueError("n_classes must be 2 or 3.")

    df = [df.data.AR_like_tau1, df.data.AR_like_tau2] if n_classes==2 else [df.data.AR_like_1, df.data.AR_like_2, df.data.AR_like_3]
    if grouping == 'njets':
        if group_key is None or grouping_definition is None:
            raise ValueError("njets plots require group_key and grouping_definition.")
        selected_frames = []
        for region in df:
            masks = dict(_build_group_masks(np.asarray(region['njets']), grouping_definition))
            if group_key not in masks:
                raise ValueError(f"Unknown njets group {group_key!r}; expected one of {list(masks)}.")
            selected_frames.append(region.loc[masks[group_key]])
        df = selected_frames
    elif grouping == 'tau_dm':
        if group_key not in (None, 'combined'):
            raise ValueError("The tau_dm fraction model uses the inclusive 'combined' group.")
        training_variables = list(training_variables)
        for variable in ('tau_decaymode_1', 'tau_decaymode_2'):
            if variable not in training_variables:
                training_variables.append(variable)
    elif grouping != 'ungrouped':
        raise ValueError(f"Unsupported grouping: {grouping!r}.")
    elif group_key is not None:
        raise ValueError("group_key requires a grouped model.")

    event_weights = []
    for class_idx, frame in enumerate(df, start=1):
        if len(frame) == 0:
            raise ValueError(f"Class {class_idx} is empty for grouping {grouping!r}, group {group_key!r}.")
        weights = frame['weight_qcd'].to_numpy(dtype=np.float64)
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError(f"Class {class_idx} requires finite, nonnegative weight_qcd values with positive sum.")
        event_weights.append(weights)

    if wo_train:
        model = load_model(model_path, device="cpu")

        # Reinitialize weights and biases in both folds.
        # Keep the input scaler unchanged for a fair comparison.
        with t.random.fork_rng(devices=[]):
            t.manual_seed(42)
            for layer in model.modules():
                if isinstance(layer, t.nn.Linear):
                    layer.reset_parameters()

        model.eval()  # Disable dropout when plotting.
    else:
        model = load_model(model_path, device="cpu")
        model.eval()

    predictions = []
    for frame in df:
        data = test_data(frame, training_variables)
        X = _prepare_input_tensor(model, t.from_numpy(data.X), frame)
        with t.inference_mode():
            logits = model(X).reshape(-1, n_classes)
            predictions.append(t.softmax(logits, dim=1).cpu().numpy())
    if return_event_ids:
        event_ids = [frame['event'].to_numpy(copy=True) for frame in df]
        return predictions, event_weights, event_ids
    return predictions, event_weights

def plot_NN_output_frac_stacked(df, cat_title, model_path, n_classes, training_variables, grouping=None, save_dir=None, save_name='', *, group_key=None, grouping_definition=None, wo_train=False):
    """Plot QCD-weighted score yields and their combined weighted mean/std.

    For njets, pass the model's group_key and grouping_definition. The combined
    tau_dm model is inclusive and takes both tau decay modes as input features.
    """
    hep.style.use(hep.style.CMS)
    predictions, event_weights = _nn_fraction_predictions(
        df, model_path, n_classes, training_variables, grouping,
        group_key=group_key, grouping_definition=grouping_definition,
        wo_train=wo_train,
    )
    all_weights = np.concatenate(event_weights)
    colors = ['darkorange', 'dodgerblue', 'lawngreen']
    labels = [r'$ARlike_1$', r'$ARlike_2$', r'$ARlike_3$']

    bins = np.linspace(0, 1.0, 51)

    fig, ax = plt.subplots(n_classes, 1, figsize=(11.7, 11.7))

    

    
    for i in range(n_classes):
        outputs_i = []
        stack_components = []

        for j in range(n_classes):
            values = predictions[j][:, i]
            outputs_i.append(values)
            counts_j, bin_edges = np.histogram(values, bins=bins, weights=event_weights[j])

            comp = (counts_j, colors[j], f'class {i+1}: '+labels[j])
            stack_components.append(comp)

        all_values = np.concatenate(outputs_i)
        weighted_mean = np.average(all_values, weights=all_weights)
        weighted_std = np.sqrt(np.average((all_values - weighted_mean)**2, weights=all_weights))
        counts_stack_total = draw_stacked_stepfill(ax[i], bin_edges, stack_components)

        ax[i].stairs(counts_stack_total, bin_edges, color='black', linewidth=0.7)
        ax[i].axvline(1/n_classes, color='black', label=f'1/{n_classes}')
        legend = ax[i].legend(loc="upper right", frameon=False, fontsize=18)
        ax[i].annotate(
            f"Mean = {weighted_mean:.3f}\n"
            f"Std = {weighted_std:.3f}",
            xy=(1, 0),
            xycoords=legend,
            xytext=(-8, -6),
            textcoords="offset points",
            fontsize=18,
            ha="right",
            va="top",
            multialignment="right",
            )
        ax[i].set_ylim(top=1.1*counts_stack_total.max())
        ax[i].set_ylabel('Weighted events')
        _format_event_axes(ax[i])


    CMS_LABEL(ax[0])
    CMS_CATEGORY_TITLE(ax[0], title=cat_title)
    CMS_LUMI_TITLE(ax[0])
    CMS_CHANNEL_TITLE(ax[0])

    ax[-1].set_xlabel('NN output')
    fig.tight_layout()
    plt.savefig(save_dir / f'plot_{save_name}.png', dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / f'plot_{save_name}.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_NN_output_frac_overlay(df, cat_title, model_path, n_classes, training_variables, grouping=None, save_dir=None, save_name='', *, group_key=None, grouping_definition=None, wo_train=False):
    """Overlay QCD-weighted score densities, normalized per source class.

    Uses the same selections as plot_NN_output_frac_stacked. Each curve has
    unit area; output names end in _overlay to preserve the stacked figures.
    """
    hep.style.use(hep.style.CMS)
    predictions, event_weights = _nn_fraction_predictions(
        df, model_path, n_classes, training_variables, grouping,
        group_key=group_key, grouping_definition=grouping_definition,
        wo_train=wo_train,
    )
    colors = ['darkorange', 'dodgerblue', 'forestgreen']
    labels = [r'$ARlike_1$', r'$ARlike_2$', r'$ARlike_3$']
    bins = np.linspace(0, 1.0, 51)
    fig, axes = plt.subplots(n_classes, 1, figsize=(11.7, 11.7))

    for i, ax in enumerate(axes):
        for j in range(n_classes):
            ax.hist(
                predictions[j][:, i], bins=bins, weights=event_weights[j],
                density=True, histtype='step', linewidth=2,
                color=colors[j], label=labels[j],
            )
        ax.axvline(1/n_classes, color='black', linestyle='--', linewidth=1, label=f'1/{n_classes}')
        ax.set_xlabel(f'NN score for class {i + 1}')
        ax.set_ylabel('Weighted')
        _format_event_axes(ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper right', frameon=False)

    CMS_LABEL(axes[0])
    CMS_CATEGORY_TITLE(axes[0], title=cat_title)
    CMS_LUMI_TITLE(axes[0])
    CMS_CHANNEL_TITLE(axes[0])
    fig.tight_layout()
    plt.savefig(save_dir / f'plot_{save_name}_overlay.png', dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / f'plot_{save_name}_overlay.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_NN_output_frac_ratio(df, cat_title, model_path, n_classes, training_variables, grouping=None, save_dir=None, save_name='', *, group_key=None, grouping_definition=None, wo_train=False):
    """Plot ARlike_i / sum(ARlike_j, j != i) in bins of NN score i.

    Each histogram contains weight_qcd yields with no per-class normalization.
    Bins with zero background yield are undefined and omitted from the curve.
    Uses the same selections as the other score plots; files end in _ratio.
    """
    hep.style.use(hep.style.CMS)
    predictions, event_weights = _nn_fraction_predictions(
        df, model_path, n_classes, training_variables, grouping,
        group_key=group_key, grouping_definition=grouping_definition,
        wo_train=wo_train
    )
    colors = ['darkorange', 'dodgerblue', 'forestgreen']
    labels = [r'ARlike_1', r'ARlike_2', r'ARlike_3']
    bins = np.linspace(0, 1.0, 51)
    fig, axes = plt.subplots(n_classes, 1, figsize=(11.7, 11.7))

    for i, ax in enumerate(axes):
        background_classes = [k for k in range(n_classes) if k != i]
        yields = [
            np.histogram(predictions[j][:, i], bins=bins, weights=event_weights[j])[0]
            for j in range(n_classes)
        ]
        signal = yields[i]
        background = np.sum([yields[j] for j in background_classes], axis=0)
        ratios = np.divide(
            signal, background, out=np.full(signal.shape, np.nan),
            where=background > 0,
        )
        denominator = ' + '.join(labels[j] for j in background_classes)
        ax.stairs(
            ratios, bins, color=colors[i], linewidth=2, baseline=None,
            label=f'${labels[i]}/({denominator})$',
        )
        ax.axhline(1, color='black', linestyle='--', linewidth=1, label='Signal = background')
        ax.set_xlabel(f'NN score for class {i + 1}')
        ax.set_ylabel('Weighted yield ratio')
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.legend(loc='center left', frameon=False)

    CMS_LABEL(axes[0])
    CMS_CATEGORY_TITLE(axes[0], title=cat_title)
    CMS_LUMI_TITLE(axes[0])
    CMS_CHANNEL_TITLE(axes[0])
    fig.tight_layout()
    plt.savefig(save_dir / f'plot_{save_name}_ratio.png', dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / f'plot_{save_name}_ratio.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_NN_output_frac_events(df, cat_title, model_path, n_classes, training_variables, grouping=None, save_dir=None, save_name='', *, group_key=None, grouping_definition=None, wo_train=False):
    """Plot all class probabilities per event, one panel per AR-like region.

    In region i, sort by increasing probability of class i and apply that same
    permutation to every class. The x positions are event ranks with no numeric
    tick labels. Probabilities are not event-weighted.
    """
    hep.style.use(hep.style.CMS)
    predictions, _ = _nn_fraction_predictions(
        df, model_path, n_classes, training_variables, grouping,
        group_key=group_key, grouping_definition=grouping_definition,
        wo_train=wo_train,
    )
    colors = ['darkorange', 'dodgerblue', 'forestgreen']
    fig, axes = plt.subplots(n_classes, 1, figsize=(11.7, 4.5 * n_classes))

    for i, ax in enumerate(axes):
        order = np.argsort(predictions[i][:, i], kind='stable')
        probabilities = predictions[i][order]
        positions = np.arange(len(order))
        for j in range(n_classes):
            own_class = j == i
            ax.plot(
                positions, probabilities[:, j], color=colors[j],
                label=f'Class {j + 1}' + (' (signal)' if own_class else ' (background)'),
                linestyle='-' if own_class else 'None',
                marker='.' if not own_class or len(order) == 1 else None,
                markersize=2, linewidth=3.0 if own_class else 1.5, alpha=1.0 if own_class else 0.5,
                zorder=3 if own_class else 2, rasterized=True,
            )
        ax.set_xticks([])
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel(f'Event ID (ordered by increasing class-{i + 1} probability)')
        ax.set_ylabel('Class probability')
        ax.legend(loc='upper right', fontsize=14, frameon=True, facecolor='white', edgecolor='gray', framealpha=0.9)
        CMS_CATEGORY_TITLE(ax, title=rf'$ARlike_{{{i + 1}}}$')

    CMS_LABEL(axes[0])
    CMS_CATEGORY_TITLE(axes[0], title=cat_title + r' — $ARlike_1$')
    CMS_LUMI_TITLE(axes[0])
    CMS_CHANNEL_TITLE(axes[0])
    fig.tight_layout()
    plt.savefig(save_dir / f'plot_{save_name}_events.png', dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / f'plot_{save_name}_events.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_NN_output_frac(nn_output, cat_title, label, save_dir=None, save_name=''):
    hep.style.use(hep.style.CMS)
    bins = np.linspace(0, 1.0, 51)
    nn_output = np.asarray(nn_output).T

    fig, ax = plt.subplots(len(nn_output), 1, figsize=(11.7, 11.7))

    CMS_LABEL(ax[0])
    CMS_CATEGORY_TITLE(ax[0], title=cat_title)
    CMS_LUMI_TITLE(ax[0])
    CMS_CHANNEL_TITLE(ax[0])

    for i in range(len(nn_output)): 
    
        ax[i].hist(nn_output[i], bins=bins, histtype='step', linewidth=2, label=label[i])
        # A fixed location avoids recursive placement with legend-anchored text.
        legend = ax[i].legend(loc="upper right", frameon=False)
        ax[i].annotate(
            f"Mean = {np.mean(nn_output[i]):.3f}\n"
            f"Std = {np.std(nn_output[i]):.3f}",
            xy=(1, 0),
            xycoords=legend,
            xytext=(0, -6),
            textcoords="offset points",
            fontsize=18,
            ha="right",
            va="top",
            multialignment="right",
            )
        ax[i].axvline(1/len(nn_output), color='red', label='0.5')
        ax[i].set_ylabel('Events')
        _format_event_axes(ax[i])


    ax[len(nn_output)-1].set_xlabel('NN output')
    fig.tight_layout()
    plt.savefig(save_dir / f'plot_{save_name}.png', dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / f'plot_{save_name}.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
