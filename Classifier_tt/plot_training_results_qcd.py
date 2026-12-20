import random
import logging
import os
from dataclasses import KW_ONLY, dataclass

import math
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tap import Tap
import torch
import torch as t
import torch.nn as nn
from torch.utils.data import TensorDataset
from typing import Any, Dict, List, Literal, Tuple, Union
from collections.abc import Iterable

import classes.helper as helper
from classes.helper import _same_sign_opposite_sign_split, _collection
from classes.Logging import setup_logging
from classes.models import BinaryClassifier
from classes.Collection import load_config

# ----- seeds -----

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
t.set_num_threads(8)

# ----- tap ------

class Args(Tap):
    loc: Literal['present', 'remote'] = 'present'
    embedding: Literal["embedding", "no_embedding"] = "embedding"
    bins: Literal['equi_populated' , 'uniform'] ='equi_populated'
    n_bins: int = 20
    data_complete_path: str = 'data/data_complete.feather'
    output_dir: str = 'plots'
    ckpt_pth_fold1: str = 'fold1/last/'
    ckpt_pth_fold2: str = 'fold2/last/'
    write_back: bool = True




# ------- lists ----




CHECKPOINT_PATH = (
    "../src/Categorizer_results/2026-01-29/0_16-32-09/model_checkpoint.pth"
)

LOG_PATH = (
    "../src/Categorizer_results/2026-01-29/0_16-32-09/training_logs.pkl"
)


# ----- Logging -----

logger = setup_logging(logger=logging.getLogger(__name__))



# ------ config -----


@dataclass
class Config:
    bsize_train: int
    bsize_val: int
    bsize_test: int
    grad_clip: float
    n_epochs: int
    use_amp: bool
    s_scale_max: float
    lr: float

    @staticmethod
    def from_dict(cfg: Dict[str, Any]) -> "Config":
        training  = cfg["training"]
        optimizer = cfg["optimizer"]

        return Config(
            bsize_train=training["bsize_train"],
            bsize_val=training["bsize_val"],
            bsize_test=training["bsize_test"],
            grad_clip=training["grad_clip"],
            n_epochs=training["n_epochs"],
            use_amp=training["use_amp"],
            s_scale_max=training["s_scale_max"],
            lr=optimizer["lr"],
        )

'''
@dataclass
class _same_sign_opposite_sign_split(metaclass=helper.CollectionMeta):
    ss: Union[torch.Tensor, pd.DataFrame, np.ndarray]
    os: Union[torch.Tensor, pd.DataFrame, np.ndarray]

'''
@dataclass
class _component_collection(metaclass=helper.CollectionMeta):
    _: KW_ONLY
    X: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None
    Y: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None
    Label: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None
    weights: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None
    class_weights: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None
    process: Union[torch.Tensor, pd.DataFrame, np.ndarray, None] = None

'''
@dataclass
class _collection:
    values: Any
    weights: Any
    histograms: Any
    
    @property
    def unrolled(self) -> tuple[Any, ...]:
        return (self.values, self.weights, self.histograms)

'''
# ----- model -----


# ------ model utilities -----

def load_model(
    input_dim: int,
    checkpoint_path: str,
    device: torch.device,
) -> BinaryClassifier:
    model = BinaryClassifier(input_dim).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    X: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    X = X.to(device, non_blocking=True)
    logits = model(X)
    return logits.squeeze(1).cpu()


# ----- Data utilities -----


def _get_backend_and_device(tensor_or_array: Union[np.ndarray, t.Tensor]) -> tuple[Any, Any]:
    if isinstance(tensor_or_array, t.Tensor):
        return t, tensor_or_array.device
    elif isinstance(tensor_or_array, np.ndarray):
        return np, None
    else:
        raise TypeError(f"Input must be a NumPy array or PyTorch tensor, got {type(tensor_or_array)}")


def _calculate_scaled_event_weights_generalized(
    event_values: Union[np.ndarray, t.Tensor],
    event_original_weights: Union[np.ndarray, t.Tensor],
    bins: np.ndarray,
    total_subtraction_per_bin: Union[np.ndarray, t.Tensor],
) -> Union[np.ndarray, t.Tensor]:
    lib, device = _get_backend_and_device(event_values)
    is_torch = (lib == t)
    device_kwargs = {'device': device} if is_torch else {}

    raw = _collection(event_values, event_original_weights, total_subtraction_per_bin)
    
    initial = _collection(
        values=lib.asarray(raw.values, **device_kwargs),
        weights=lib.asarray(raw.weights, **device_kwargs),
        histograms=lib.asarray(raw.histograms, **device_kwargs)
    )
    
    shape_prefix = _collection(
        values=initial.values.shape[:-1],
        weights=initial.weights.shape[:-1],
        histograms=initial.histograms.shape[:-1]
    )

    bins = lib.asarray(bins, dtype=event_values.dtype, **device_kwargs)
    n_bins, n_events = len(bins) - 1, initial.values.shape[-1]

    flat = _collection(
        initial.values.reshape(-1, n_events).contiguous() if is_torch else initial.values.reshape(-1, n_events),
        initial.weights.reshape(-1, n_events),
        initial.histograms.reshape(-1, n_bins)
    )
    batch_size = _collection(
        values=flat.values.shape[0],
        weights=flat.weights.shape[0],
        histograms=flat.histograms.shape[0]
    )

    try:
        common_prefix_dim = np.broadcast_shapes(*shape_prefix.unrolled)
        max_batch_size = int(np.prod(common_prefix_dim)) if common_prefix_dim else 1
    except ValueError as e:
        raise ValueError(f"Prefix shapes {shape_prefix.unrolled} are not broadcastable. Error: {e}")

    if batch_size.values == 1 and max_batch_size > 1:
        flat.values = lib.broadcast_to(flat.values, (max_batch_size, n_events))
    if batch_size.weights == 1 and max_batch_size > 1:
        flat.weights = lib.broadcast_to(flat.weights, (max_batch_size, n_events))
    if batch_size.histograms == 1 and max_batch_size > 1:
        flat.histograms = lib.broadcast_to(flat.histograms, (max_batch_size, n_bins))

    _digitize, digitize_kwargs = (lib.bucketize, {'right': False}) if is_torch else (lib.digitize, {})
    raw_indices = _digitize(flat.values, bins, **digitize_kwargs) - 1

    is_out_of_bounds = (raw_indices < 0) | (raw_indices >= n_bins)
    event_bin_indices = lib.clip(raw_indices, 0, n_bins - 1)

    event_weights_for_summation = flat.weights.clone() if is_torch else flat.weights.copy()
    event_weights_for_summation[is_out_of_bounds] = 0.0  # Zero out weights for out-of-bounds events for sum calculation

    sum_original_weights_per_bin = lib.zeros((max_batch_size, n_bins), dtype=flat.weights.dtype, **device_kwargs)
    if is_torch:
        sum_original_weights_per_bin.scatter_add_(1, event_bin_indices.long(), event_weights_for_summation)
    else:
        for i in range(max_batch_size):
            sum_original_weights_per_bin[i] = lib.bincount(event_bin_indices[i], event_weights_for_summation[i], n_bins)

    scale_factor_per_bin = lib.ones_like(sum_original_weights_per_bin)
    non_zero_sum_mask = sum_original_weights_per_bin != 0

    scale_factor_per_bin[non_zero_sum_mask] = 1.0 - flat.histograms[non_zero_sum_mask] / sum_original_weights_per_bin[non_zero_sum_mask]

    zero_sum_non_zero_subtraction_mask = (sum_original_weights_per_bin == 0) & (flat.histograms != 0)
    scale_factor_per_bin[zero_sum_non_zero_subtraction_mask] = 0.0  # lib.nan

    # Gather Scale Factors for each Event
    if is_torch:
        scale_factors_for_events = lib.gather(scale_factor_per_bin, dim=1, index=event_bin_indices.long())
    else:
        row_idx_gather = lib.arange(max_batch_size)[:, None]
        scale_factors_for_events = scale_factor_per_bin[row_idx_gather, event_bin_indices]

    corrected_event_weights_flat = flat.weights * scale_factors_for_events
    corrected_event_weights_flat[is_out_of_bounds] = flat.weights[is_out_of_bounds]

    return corrected_event_weights_flat.reshape(initial.weights.shape)  # reshape back to original shape


def split_mc_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trainval, test = train_test_split(
        df,
        test_size=0.5,
        random_state=SEED,
        stratify=df["is_Wjets"]
        
    )
    train, val = train_test_split(
        trainval,
        test_size=0.5,
        random_state=SEED,
        stratify=trainval["is_Wjets"]
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trainval, test = train_test_split(
        df, test_size=0.5, random_state=SEED
    )
    train, val = train_test_split(
        trainval, test_size=0.5, random_state=SEED
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_tensor_dataset(
    df: pd.DataFrame,
    variables: List[str],
    scaler: StandardScaler,
) -> TensorDataset:
    X = scaler.transform(df[variables].to_numpy(np.float32))
    y = df['is_Wjets'].to_numpy(np.float32)
    w = df['weight'].to_numpy(np.float32)

    return TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y).view(-1, 1),
        torch.from_numpy(w),
    )

def equi_populated_bins(data, n_bins):

    data = np.asarray(data)
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(data, quantiles)
    return bin_edges


def mask_DR(df):

    mask_a1 = (df.q_1 * df.q_2 > 0)
    mask_a2 = ((df.extramuon_veto < 0.5) & df.extraelec_veto < 0.5 )
    mask_a3 = ((df.id_tau_vsJet_VLoose_1 > 0.5))
    mask_a4 = ((df.id_tau_vsJet_VLoose_2 > 0.5))
    mask_DR = (mask_a1 & mask_a2 & mask_a3 & mask_a4)

    return df[mask_DR].copy()



def split_even_odd(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold1 = df[df.event_var  == 0].reset_index(drop=True)
    fold2 = df[df.event_var == 1].reset_index(drop=True)

    train1, val1 = train_test_split(
        fold1, test_size=0.5, random_state=SEED
    )
    train2, val2 = train_test_split(
        fold2, test_size=0.5, random_state=SEED
    )

    return train1.reset_index(drop=True), val1.reset_index(drop=True), train2.reset_index(drop=True), val2.reset_index(drop=True)

def get_my_data(df, training_var):
    _df = df  # fold/fold_train/fold_val to load, should contain SS/OS columns
    ss_os_split = _same_sign_opposite_sign_split(
            ss=_df[(_df.SS)],
            os = [],
        )

    return _component_collection(
            X=ss_os_split.apply_func(lambda x: x[training_var].to_numpy(dtype = np.float32)),
            Y=ss_os_split.apply_func(lambda x: x["Label"].to_numpy(dtype = np.float32)),  # or ss_os_split.apply_func(extract_label)
            # instead of _same_sign_opposite_sign_split.apply(lambda x: x["Label"].to_numpy()).to_collection(ss_os_split)
            weights=ss_os_split.apply_func(lambda __df: __df["weight"].to_numpy(dtype = np.float32)),
            class_weights=ss_os_split.apply_func(lambda x: x["class_weights"].to_numpy()),
            process=ss_os_split.apply_func(lambda x: x['process'].to_numpy(dtype = np.float32)),
            Label=ss_os_split.apply_func(lambda x: x["Label"].to_numpy(dtype = np.float32))
        )
def get_my_other_data(df, training_var):
    _df = df  # fold/fold_train/fold_val to load, should contain SS/OS columns
    ss_os_split = _same_sign_opposite_sign_split(
            ss=_df[(_df.SS)],
            os=_df[((_df.OS) & (_df.process == 0))],
        )

    return _component_collection(
            X=ss_os_split.apply_func(lambda x: x[training_var].to_numpy(dtype = np.float32)),
            Y=ss_os_split.apply_func(lambda x: x["Label"].to_numpy(dtype = np.float32)),  # or ss_os_split.apply_func(extract_label)
            # instead of _same_sign_opposite_sign_split.apply(lambda x: x["Label"].to_numpy()).to_collection(ss_os_split)
            weights=ss_os_split.apply_func(lambda __df: __df["weight"].to_numpy(dtype = np.float32)),
            class_weights=ss_os_split.apply_func(lambda x: x["class_weights"].to_numpy()),
            process=ss_os_split.apply_func(lambda x: x['process'].to_numpy(dtype = np.float32)),
            Label=ss_os_split.apply_func(lambda x: x["Label"].to_numpy(dtype = np.float32))
        )
# ----- plotting -----

def CMS_CHANNEL_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        r"$\mathrm{\tau_h\tau_h}$",
        fontsize=20,
        loc="left",
        fontproperties="Tex Gyre Heros"
    )

def CMS_NJETS_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        r"$N_{jets}$ inclusive",
        fontsize=20,
        loc="center",
        fontproperties="Tex Gyre Heros"
    )


def CMS_LUMI_TITLE(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.set_title(
        "59.8 $fb^{-1}$ (2018, 13 TeV)",
        fontsize=20,
        loc="right",
        fontproperties="Tex Gyre Heros"
    )


def CMS_LABEL(ax, *args, **kwargs):
    if isinstance(ax, Iterable):
        ax = ax[0]
    ax.text(
        0.025, 0.95,
        "Private work (CMS data/simulation)",
        fontsize=20,
        verticalalignment='top',
        fontproperties="Tex Gyre Heros:italic",
        bbox=dict(facecolor="white", alpha=0, edgecolor="white", boxstyle="round,pad=0.5"),
        transform=ax.transAxes
    )


def reorder_for_rowwise_legend(handles, labels, ncol):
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


def plot_nn_output(
    outputs_ff: np.ndarray,
    outputs_nonff: np.ndarray,
    outputs_data: np.ndarray,
    weights_ff,
    weights_nff,
    weights_data,
    log_scale: bool,
    filename: str,
):
    bins = np.linspace(0, 1, 11)

    hist_ff, edges = np.histogram(outputs_ff, bins=bins, weights=weights_ff)
    hist_nonff, _  = np.histogram(outputs_nonff, bins=bins, weights=weights_nff)
    hist_data, _   = np.histogram(outputs_data, bins=bins, weights = weights_data)

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths  = edges[1:] - edges[:-1]

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        centers, hist_data, np.sqrt(hist_data),
        label="data", marker=".", linestyle="None", color="black"
    )

    plt.bar(
        centers, hist_nonff, width=widths,
        label="non FF-process",
        color="tab:blue", alpha=0.6, edgecolor="black"
    )
    plt.step(
        edges, np.r_[hist_ff, hist_ff[-1]],
        where="post", color="tab:red", lw=2.5,
        label="FF-process"
    )

    if log_scale:
        plt.yscale("log")

    plt.ylim(1e2, None)
    plt.xlabel("NN output")
    plt.ylabel("Counts")
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def _collect_processwise_probs_weights_ss(
    model1: nn.Module,
    model2: nn.Module,
    train1: _component_collection,
    val1: _component_collection,
    train2: _component_collection,
    val2: _component_collection,
    process_ids: List[int],
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    probs_by_process: Dict[int, np.ndarray] = {}
    weights_by_process: Dict[int, np.ndarray] = {}

    model_pairs = ((model1, train2, val2), (model2, train1, val1))
    for process_id in process_ids:
        prob_parts = []
        weight_parts = []
        for model, train_ds, val_ds in model_pairs:
            for ds in (train_ds, val_ds):
                mask = ds.process.ss == process_id
                prob_parts.append(predict_probabilities(model, ds.X.ss[mask], device))
                weight_parts.append(ds.weights.ss[mask])

        probs_by_process[process_id] = torch.concat(prob_parts, dim=0).detach().cpu().numpy()
        weights_by_process[process_id] = torch.concat(weight_parts, dim=0).detach().cpu().numpy()

    return probs_by_process, weights_by_process


# ------- main -------

def main() -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Loading model")

    args = Args().parse_args()

    if args.loc == "remote":
        CONFIG_SETTINGS_PATH = '/run/user/1003/gvfs/sftp:host=portal1.etp.kit.edu,user=tapp/work/tapp/TauFF/NF4FF/Classifier_tt/configs/config_settings.yaml'
    elif args.loc == "present":
        CONFIG_SETTINGS_PATH = '/work/tapp/TauFF/NF4FF/Classifier_tt/configs/config_settings.yaml'
    else:
        logger.error("Invalid location argument: %s", args.loc)
        exit()

    cfg = load_config(CONFIG_SETTINGS_PATH)

    variables = cfg["variables"]
    dim = len(variables)


    # ----- Constants

    if args.embedding == "embedding":
        PROCESS_ORDER = [0, 1, 10, 2, 3, 4, 5, 6, 7, 8, 9]  # Example process IDs, adjust as needed
    elif args.embedding == "no_embedding":
        PROCESS_ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # Example process IDs without embedding, adjust as needed
    else:
        logger.error(f"Invalid embedding argument: {args.embedding}")
        exit()


    process_map = load_config(cfg["process_map"][args.embedding][args.loc])

    model1 = load_model(dim, cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold1 + 'model_checkpoint.pth', device)
    model2 = load_model(dim, cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold2 + 'model_checkpoint.pth', device)

    logger.info("Loading data")

    data_complete = pd.read_feather(cfg["paths"]["input_dir"][args.loc] + args.embedding + "/combined_data.feather")
    data_DR = mask_DR(data_complete)

    data_DR.loc[data_DR['process'] != 0, 'Label'] = 0
    data_DR.loc[data_DR['process'] == 0, 'Label'] = 1

    train1, val1, train2, val2 = split_even_odd(data_DR)

    train1 = get_my_data(train1, variables).to_torch(device=None)
    val1   = get_my_data(val1, variables).to_torch(device=None)
    train2 = get_my_data(train2, variables).to_torch(device=None)
    val2   = get_my_data(val2, variables).to_torch(device=None)

    weights_qcd_train1 = torch.load(cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold1 + 'qcd_weights_qcd_train.pt')
    weights_qcd_val1 = torch.load(cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold1 + 'qcd_weights_qcd_val.pt')
    weights_qcd_train2 = torch.load(cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold2 + 'qcd_weights_qcd_train.pt')
    weights_qcd_val2 = torch.load(cfg['ckpt_dir'][args.loc] + args.ckpt_pth_fold2 + 'qcd_weights_qcd_val.pt')
    
    probs_by_process, weights_by_process = _collect_processwise_probs_weights_ss(
        model1=model1,
        model2=model2,
        train1=train1,
        val1=val1,
        train2=train2,
        val2=val2,
        process_ids=PROCESS_ORDER,
        device=device,
    )

    if args.embedding == "embedding":
        probs_data = probs_by_process[process_map['data']]
        probs_qcd = probs_by_process[0]
        probs_diboson_J = probs_by_process[process_map['diboson_J']]
        probs_diboson_L = probs_by_process[process_map['diboson_L']]
        probs_DYjets_J = probs_by_process[process_map['DYjets_J']]
        probs_DYjets_L = probs_by_process[process_map['DYjets_L']]
        probs_embedding = probs_by_process[process_map['embedding']]
        probs_ST_J = probs_by_process[process_map['ST_J']]
        probs_ST_L = probs_by_process[process_map['ST_L']]
        probs_ttbar_J = probs_by_process[process_map['ttbar_J']]
        probs_ttbar_L = probs_by_process[process_map['ttbar_L']]
        probs_Wjets = probs_by_process[process_map['Wjets']]

        probs_nFF = np.concatenate([probs_by_process[pid] for pid in range(1, len(PROCESS_ORDER))], axis=0)

        probs_diboson = np.concatenate([probs_diboson_J, probs_diboson_L], axis=0)
        probs_ST = np.concatenate([probs_ST_J, probs_ST_L], axis=0)
        probs_DYjets = np.concatenate([probs_DYjets_J, probs_DYjets_L], axis=0)
        probs_ttbar = np.concatenate([probs_ttbar_J, probs_ttbar_L], axis=0)

        weights_diboson_J = weights_by_process[process_map['diboson_J']]
        weights_diboson_L = weights_by_process[process_map['diboson_L']]
        weights_DYjets_J = weights_by_process[process_map['DYjets_J']]
        weights_DYjets_L = weights_by_process[process_map['DYjets_L']]
        weights_embedding = weights_by_process[process_map['embedding']]
        weights_ST_J = weights_by_process[process_map['ST_J']]
        weights_ST_L = weights_by_process[process_map['ST_L']]
        weights_ttbar_J = weights_by_process[process_map['ttbar_J']]
        weights_ttbar_L = weights_by_process[process_map['ttbar_L']]
        weights_Wjets = weights_by_process[process_map['Wjets']]

        weights_nFF = np.concatenate([weights_by_process[pid] for pid in range(1, len(PROCESS_ORDER))], axis=0)


        weights_diboson = np.concatenate([weights_diboson_J, weights_diboson_L], axis = 0)
        weights_DYjets = np.concatenate([weights_DYjets_J, weights_DYjets_L], axis = 0)
        weights_ST = np.concatenate([weights_ST_J, weights_ST_L], axis = 0)
        weights_ttbar = np.concatenate([weights_ttbar_J, weights_ttbar_L], axis = 0)
        
        weights_qcd = torch.concat([weights_qcd_train2, weights_qcd_val2, weights_qcd_train1, weights_qcd_val1], dim = 0).detach().cpu().numpy()

        logger.info(f'len of probs_qcd: {len(probs_qcd)}')
        logger.info(f'len of weights_qcd: {len(weights_qcd)}')

        logger.info(" ------- Plotting NN outputs ------- ")
        logger.info(len(probs_qcd))
        logger.info(len(weights_qcd))

        probs = [probs_qcd, probs_diboson_J, probs_diboson_L, probs_DYjets_J, probs_DYjets_L, probs_embedding, probs_ST_J, probs_ST_L, probs_ttbar_J, probs_ttbar_L, probs_Wjets]
        weights = [weights_qcd, weights_diboson_J, weights_diboson_L, weights_DYjets_J, weights_DYjets_L, weights_embedding, weights_ST_J, weights_ST_L, weights_ttbar_J, weights_ttbar_L, weights_Wjets] 
        labels = ['QCD', 'diboson_J', 'diboson_L', 'DYjets_J', 'DYjets_L', 'embedding', 'ST_J', 'ST_L', 'ttbar_J', 'ttbar_L','Wjets']
        colors = ['#b9ac70', '#9f887e', '#94a4a2', '#b9ac70', '#3f90da', '#ffa90e', '#717581', '#5882ae', '#964c88' ,'#615fc8' ,  '#b9ac70', '#e76300']

        probs_compact = [probs_qcd, probs_diboson, probs_DYjets, probs_embedding, probs_ST, probs_ttbar, probs_Wjets]
        weights_compact = [ weights_qcd, weights_diboson, weights_DYjets, weights_embedding, weights_ST, weights_ttbar, weights_Wjets]
        labels_compact = [r"QCD multijet", r"Diboson", r"Jet$\rightarrow \tau_{h}$", r"$\tau$ embedded", r"Single t", r'$t\bar{t}$', r"W+jets"]
        colors_compact = [ '#b9ac70', "#94a4a2", '#3f90da', '#ffa90e', "#717581", '#832db6', '#e76300']
    
    
        # -------- calculate 

        if args.bins == 'equi_populated':
            bins = equi_populated_bins(probs_data, args.n_bins)
        elif args.bins == 'uniform':
            bins = np.linspace(0, 1, args.n_bins + 1)

        bin_widths = np.diff(bins)

        hist_nFF, _ = np.histogram(probs_nFF,weights=weights_nFF, bins= bins)

        QCD_weights = _calculate_scaled_event_weights_generalized(
            event_values = probs_data,
            event_original_weights = np.ones_like(probs_data),
            bins = bins,
            total_subtraction_per_bin=hist_nFF,
        )


        # Add QCD_weights back into data_DR

        # Mask that corresponds exactly to the probs_data events
        mask_qcd_data = (data_DR["SS"] == True) & (data_DR["process"] == 0)

        # Extract row positions inside data_DR
        indices_qcd_DR = data_DR.index[mask_qcd_data].to_numpy()

        # Safety check
        assert len(indices_qcd_DR) == len(QCD_weights), (
            f"Error: DR mask gives {len(indices_qcd_DR)} rows but "
            f"QCD_weights has {len(QCD_weights)} entries"
        )

        # Add new column (NaN everywhere initially)
        data_DR["weight_qcd"] = np.nan
        data_DR.loc[indices_qcd_DR, "weight_qcd"] = QCD_weights

        '''
        print(data_DR["weight_qcd"].value_counts())
        print(np.isfinite(data_DR["weight_qcd"]).all())
        h = 0
        for x in QCD_weights:
            if not np.isfinite(x):
                h += 1
        print(f"Number of non-finite values in 'QCD_weights': {h}")

        h = 0
        for x in data_DR["weight_qcd"]:
            if not np.isfinite(x):
                h += 1
        print(f"Number of non-finite values in 'QCD_weights': {h}")

        print(len(QCD_weights))
        print(len(data_DR["weight_qcd"]))
        print(len(probs_data))
        exit()
        '''

        if args.write_back:
            # Insert qcd_weights into the FULL data_complete
            data_complete["weight_qcd"] = np.nan

            # Copy values from data_DR into their original row positions
            data_complete.loc[data_DR.index, "weight_qcd"] = data_DR["weight_qcd"]

            # Save updated file
            data_complete.reset_index(drop=True).to_feather(cfg["paths"]["output_dir"][args.loc] + args.embedding + "/combined_data_updated.feather")
            print(cfg["paths"]["output_dir"][args.loc] + args.embedding + "/combined_data_updated.feather")
            logger.info("Successfully inserted weight_qcd into full data_complete_updated.feather")
        else:
            logger.info("Skipped writing weight_qcd back to file (write_back=False).")



        matplotlib.rcParams.update({
            'font.size': 16,
            'axes.labelsize': 18,
            'axes.titlesize': 18,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14,
            'lines.linewidth': 1.5,
            'axes.linewidth': 1.2,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.top': True,
            'ytick.right': True
        })


        # ------- plot results ----

        data_counts, bin_edges = np.histogram(
            probs_data, bins=bins
        )
        
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])


        sim_counts, _  = np.histogram(np.concatenate(probs), weights = np.concatenate(weights), bins = bins)

        QCD_counts, _ = np.histogram(probs_qcd, weights = weights_qcd, bins=bins)
        dibosonJ_counts, _ = np.histogram(probs_diboson_J, weights = weights_diboson_J, bins = bins)
        dibosonL_counts, _ = np.histogram(probs_diboson_L, weights = weights_diboson_L, bins = bins)
        DYjetsJ_counts, _ = np.histogram(probs_DYjets_J, weights = weights_DYjets_J, bins = bins)
        DYjetsL_counts, _ = np.histogram(probs_DYjets_L, weights = weights_DYjets_L, bins = bins)
        embedding_counts, _ = np.histogram(probs_embedding, weights = weights_embedding, bins = bins)
        STJ_counts, _ = np.histogram(probs_ST_J, weights = weights_ST_J, bins = bins)
        STL_counts, _ = np.histogram(probs_ST_L, weights = weights_ST_L, bins = bins)
        ttbarJ_counts, _ = np.histogram(probs_ttbar_J, weights = weights_ttbar_J, bins = bins)
        ttbarL_counts, _ = np.histogram(probs_ttbar_L, weights = weights_ttbar_L, bins = bins)
        Wjets_counts, _ = np.histogram(probs_Wjets, weights = weights_Wjets, bins = bins)

        diboson_counts = dibosonJ_counts + dibosonL_counts
        DYjets_counts = DYjetsJ_counts + DYjetsL_counts
        ST_counts = STJ_counts + STL_counts
        ttbar_counts = ttbarJ_counts + ttbarL_counts


        hist_nFF, _ = np.histogram(probs_nFF,weights=weights_nFF, bins= bins)


        QCD_counts_norm = np.divide(QCD_counts, sim_counts)
        diboson_counts_norm = np.divide(diboson_counts, sim_counts)
        DYjets_counts_norm = np.divide(DYjets_counts, sim_counts)
        embedding_counts_norm = np.divide(embedding_counts, sim_counts)
        ST_counts_norm = np.divide(ST_counts, sim_counts)
        ttbar_counts_norm = np.divide(ttbar_counts, sim_counts)
        Wjets_counts_norm = np.divide(Wjets_counts, sim_counts)


        ratio = np.divide(data_counts, sim_counts)


        QCD_counts2, _ = np.histogram(probs_qcd, weights = weights_qcd**2, bins=bins)

        hist_nFF2, _ = np.histogram(probs_nFF,weights=weights_nFF**2, bins= bins)

        y_error = np.sqrt(data_counts)
        x_error = 0.5*bin_widths
        y_error_stat = np.sqrt(QCD_counts2)


        counts_data_reduced, _ = np.histogram(probs_data, weights = QCD_weights, bins = bins)


        # ------ plot reduces data -----
        logger.info("Plotting reduced data")

        fig, ax = plt.subplots(2,1, figsize = (12,12), sharex=True,
            gridspec_kw={'height_ratios': [3,1], 'hspace': 0.05})
        

        CMS_CHANNEL_TITLE(ax)
        CMS_LUMI_TITLE(ax)
        CMS_LABEL(ax)

        ax[0].errorbar(bin_centers,counts_data_reduced, yerr = y_error, xerr = x_error, color = 'black', fmt = 'o' ,markersize = 5, label = 'data (reduced)')
        ax[0].bar(bin_centers, QCD_counts, width = bin_widths, color ='#b9ac70', label = 'QCD')
        ax[0].set_ylabel('events')
        ax[0].set_yscale('linear')
        ax[0].legend()
        ax[0].set_ylim([7*10**3, 1.1*np.max([np.max(counts_data_reduced), np.max(QCD_counts)])])
        #adjust_ylim_for_legend(ax[0])

        ax[1].errorbar(bin_centers, counts_data_reduced/QCD_counts, yerr = y_error/data_counts, xerr = x_error, label = 'ratio', color = 'black', fmt = 'o')
        ax[1].fill_between(
        bin_centers,
        1 - y_error_stat / (QCD_counts + 1e-10),
        1 + y_error_stat / (QCD_counts + 1e-10),
        color="gray",
        alpha=0.3,
        step='mid',
        label="stat. unc.")
        
        ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
        ax[1].set_ylabel("data / model")
        ax[1].set_ylim([0.8, 1.2])
        ax[1].legend(loc='upper left')

        path_red = os.path.join(cfg["plots"][args.loc], f'{args.embedding}/')
        os.makedirs(path_red, exist_ok=True)
        fig.savefig(os.path.join(path_red, 'results_data_reduced.png'))
        fig.savefig(os.path.join(path_red, 'results_data_reduced.pdf'))


        # ------ plot QCD weights -----
        logger.info("Plotting QCD")

        fig, ax = plt.subplots(1,1, figsize = (12,10))
        

        CMS_CHANNEL_TITLE(ax)
        CMS_LUMI_TITLE(ax)
        CMS_LABEL(ax)

        n = ax.hist(weights_qcd, bins = 30, color ='#b9ac70', label = 'QCD')
        ax.set_xlabel('weights')
        ax.set_ylabel('events')
        ax.set_yscale('log')
        ax.legend(loc="upper right", fontsize=20)
        ax.set_ylim(top=3*np.max(n[0]))
        #adjust_ylim_for_legend(ax[0])


        path_red = os.path.join(cfg["plots"][args.loc], f'{args.embedding}/')
        os.makedirs(path_red, exist_ok=True)
        fig.savefig(os.path.join(path_red, 'results_qcd_weights.png'))
        fig.savefig(os.path.join(path_red, 'results_qcd_weights.pdf'))

        # ------ plot training results -----
        logger.info("Plotting training results")

        fig, ax = plt.subplots(
            3, 1,
            figsize=(12, 12),
            sharex=True,
            gridspec_kw={'height_ratios': [3,1,1], 'hspace': 0.08}
        )

        CMS_CHANNEL_TITLE(ax)
        CMS_LUMI_TITLE(ax)
        CMS_LABEL(ax)


        # X and Y error
        y_error = np.sqrt(data_counts)
        x_error = 0.5*bin_widths
        y_err_stat = np.sqrt(QCD_counts2 + hist_nFF2)

        # --- Upper panel: stacked histograms + data ---
        ax[0].hist(probs_compact, bins=bins, weights=weights_compact, histtype='barstacked',
                label=labels_compact, color=colors_compact)

        ax[0].errorbar(bin_centers, data_counts, yerr=y_error, xerr=x_error,
                    fmt='o', color='black', label='data', markersize=5)

        ax[0].set_ylabel("Events")
        ax[0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
        #ax[0].set_yscale('log')
        ax[0].set_ylim([8*10**3, 1.2*np.max([np.max(data_counts), np.max(sim_counts)])])
        ax[0].legend(loc='upper right', bbox_to_anchor=(0.99, 0.9), ncol=3, frameon=False)
        # Remove top ticks
        ax[0].tick_params(direction='in', top=True, right=True)
        # Keep the multiplier beside the channel title, nudged 2 points right.
        y_offset = ax[0].yaxis.get_offset_text()
        y_offset.set_horizontalalignment('right')
        y_offset.set_verticalalignment('baseline')
        y_offset.set_transform(y_offset.get_transform() + matplotlib.transforms.ScaledTranslation(
            (2 - ax[0].yaxis.get_major_ticks()[0].get_pad()) / 72,
            (matplotlib.rcParams['axes.titlepad'] - ax[0].yaxis.OFFSETTEXTPAD) / 72,
            fig.dpi_scale_trans,
        ))

        # --- Lower panel: ratio plot ---
        ax[1].errorbar(bin_centers, ratio, 
                    xerr=x_error,
                    yerr = y_error/data_counts,
                    fmt='o', color='black', markersize=5,
                    label = 'ratio')
        ax[1].fill_between(
        bin_centers,
        1 - y_err_stat / (Wjets_counts + QCD_counts + hist_nFF + 1e-10),
        1 + y_err_stat / (Wjets_counts + QCD_counts + hist_nFF + 1e-10),
        color="gray",
        alpha=0.3,
        step='mid',
        label="Stat. Unc.")
        ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
        ax[1].set_ylabel("Data / Sim")
        ax[1].set_ylim([0.9, 1.1])
        ax[1].grid(True, linestyle=':', alpha=0.7)
        ax[1].tick_params(direction='in', top=True, right=True)
        ax[1].legend(loc = 'upper right', ncol = 2)
        
        ax[2].bar(bin_centers, QCD_counts_norm, color =  '#b9ac70', width = bin_widths )
        ax[2].bar(bin_centers, Wjets_counts_norm, bottom = QCD_counts_norm, color ='#e76300', width = bin_widths)
        ax[2].bar(bin_centers, embedding_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm, color = '#ffa90e', width = bin_widths)
        ax[2].bar(bin_centers, diboson_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + embedding_counts_norm, color = "#94a4a2", width = bin_widths)
        ax[2].bar(bin_centers, DYjets_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + embedding_counts_norm + diboson_counts_norm, color = '#3f90da', width = bin_widths)
        ax[2].bar(bin_centers, ST_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + embedding_counts_norm + diboson_counts_norm + DYjets_counts_norm, color = '#717581', width = bin_widths)
        ax[2].bar(bin_centers, ttbar_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + embedding_counts_norm + diboson_counts_norm + DYjets_counts_norm + ST_counts_norm, color = '#832db6', width = bin_widths)
        ax[2].set_xlabel("NN output")
        ax[2].set_ylabel('Proc. frac.')
        ax[2].set_ylim(bottom=0.7)
        ax[2].set_axisbelow(False)
        ax[2].grid(True, linestyle=':', color='0.25', linewidth=1.0, alpha=0.8)
        # Tight layout

        #fig.tight_layout()
        fig.subplots_adjust(hspace=0.05)
        ax[0].set_xlim(bins[0], bins[-1])

        # ----- save figures -----
        if args.bins == 'equi_populated':
                fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_equi_QCD.png'), bbox_inches='tight', pad_inches=0.02)
                fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_equi_QCD.pdf'), bbox_inches='tight', pad_inches=0.02)
        elif args.bins == 'uniform':
            fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_uniform_QCD.png'))
            fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_uniform_QCD.pdf'))

    elif args.embedding == "no_embedding":    
        probs_data = probs_by_process[process_map['data']]
        probs_qcd = probs_by_process[0]
        probs_diboson_T = probs_by_process[process_map['diboson_T']]  
        probs_diboson_J = probs_by_process[process_map['diboson_J']]
        probs_diboson_L = probs_by_process[process_map['diboson_L']]
        probs_DYjets_T = probs_by_process[process_map['DYjets_T']]
        probs_DYjets_J = probs_by_process[process_map['DYjets_J']]
        probs_DYjets_L = probs_by_process[process_map['DYjets_L']]
        probs_ST_T = probs_by_process[process_map['ST_T']]
        probs_ST_J = probs_by_process[process_map['ST_J']]
        probs_ST_L = probs_by_process[process_map['ST_L']]
        probs_ttbar_T = probs_by_process[process_map['ttbar_T']]
        probs_ttbar_J = probs_by_process[process_map['ttbar_J']]
        probs_ttbar_L = probs_by_process[process_map['ttbar_L']]
        probs_Wjets = probs_by_process[process_map['Wjets']]

        probs_nFF = np.concatenate([probs_by_process[pid] for pid in range(1, len(PROCESS_ORDER))], axis=0)

        probs_diboson = np.concatenate([probs_diboson_T, probs_diboson_J, probs_diboson_L], axis=0)
        probs_ST = np.concatenate([probs_ST_T, probs_ST_J, probs_ST_L], axis=0)
        probs_DYjets = np.concatenate([probs_DYjets_T, probs_DYjets_J, probs_DYjets_L], axis=0)
        probs_ttbar = np.concatenate([probs_ttbar_T, probs_ttbar_J, probs_ttbar_L], axis=0)

        weights_diboson_T = weights_by_process[process_map['diboson_T']]
        weights_diboson_J = weights_by_process[process_map['diboson_J']]
        weights_diboson_L = weights_by_process[process_map['diboson_L']]
        weights_DYjets_T = weights_by_process[process_map['DYjets_T']]
        weights_DYjets_J = weights_by_process[process_map['DYjets_J']]
        weights_DYjets_L = weights_by_process[process_map['DYjets_L']]
        weights_ST_T = weights_by_process[process_map['ST_T']]
        weights_ST_J = weights_by_process[process_map['ST_J']]
        weights_ST_L = weights_by_process[process_map['ST_L']]
        weights_ttbar_T = weights_by_process[process_map['ttbar_T']]
        weights_ttbar_J = weights_by_process[process_map['ttbar_J']]
        weights_ttbar_L = weights_by_process[process_map['ttbar_L']]
        weights_Wjets = weights_by_process[process_map['Wjets']]

        weights_nFF = np.concatenate([weights_by_process[pid] for pid in range(1, len(PROCESS_ORDER))], axis=0)


        weights_diboson = np.concatenate([weights_diboson_T, weights_diboson_J, weights_diboson_L], axis = 0)
        weights_DYjets = np.concatenate([weights_DYjets_T, weights_DYjets_J, weights_DYjets_L], axis = 0)
        weights_ST = np.concatenate([weights_ST_T, weights_ST_J, weights_ST_L], axis = 0)
        weights_ttbar = np.concatenate([weights_ttbar_T, weights_ttbar_J, weights_ttbar_L], axis = 0)
        
        weights_qcd = torch.concat([weights_qcd_train2, weights_qcd_val2, weights_qcd_train1, weights_qcd_val1], dim = 0).detach().cpu().numpy()

        logger.info(f'len of probs_qcd: {len(probs_qcd)}')
        logger.info(f'len of weights_qcd: {len(weights_qcd)}')

        logger.info(" ------- Plotting NN outputs ------- ")
        logger.info(len(probs_qcd))
        logger.info(len(weights_qcd))

        probs = [probs_qcd, probs_diboson_T, probs_diboson_J, probs_diboson_L, probs_DYjets_T, probs_DYjets_J, probs_DYjets_L, probs_ST_T, probs_ST_J, probs_ST_L, probs_ttbar_T, probs_ttbar_J, probs_ttbar_L, probs_Wjets]
        weights = [weights_qcd, weights_diboson_T, weights_diboson_J, weights_diboson_L, weights_DYjets_T, weights_DYjets_J, weights_DYjets_L, weights_ST_T, weights_ST_J, weights_ST_L, weights_ttbar_T, weights_ttbar_J, weights_ttbar_L, weights_Wjets] 
        #labels = ['QCD','Wjets', 'embedding', 'diboson_J', 'diboson_L', 'DYjets_J', 'DYjets_L', 'ST_J', 'ST_L', 'ttbar_J', 'ttbar_L']
        #colors = ['#b9ac70', '#e76300', '#ffa90e', '#9f887e', '#94a4a2', '#b9ac70', '#3f90da', '#717581', '#5882ae', '#964c88' ,'#615fc8' ,  '#b9ac70']

        probs_compact = [probs_qcd, probs_diboson, probs_DYjets, probs_ST, probs_ttbar, probs_Wjets]
        weights_compact = [ weights_qcd, weights_diboson, weights_DYjets, weights_ST, weights_ttbar, weights_Wjets]
        labels_compact = [r"QCD multijet", r"Diboson", r"Jet$\rightarrow \tau_{h}$", r"Single t", r'$t\bar{t}$', r"W+jets"]
        colors_compact = [ '#b9ac70', '#b9ac70', '#717581', '#717581', '#832db6', '#e76300']
    
    
        # -------- calculate 

        if args.bins == 'equi_populated':
            bins = equi_populated_bins(probs_data, args.n_bins)
        elif args.bins == 'uniform':
            bins = np.linspace(0, 1, args.n_bins + 1)

        bin_widths = np.diff(bins)

        hist_nFF, _ = np.histogram(probs_nFF,weights=weights_nFF, bins= bins)

        QCD_weights = _calculate_scaled_event_weights_generalized(
            event_values = probs_data,
            event_original_weights = np.ones_like(probs_data),
            bins = bins,
            total_subtraction_per_bin=hist_nFF,
        )


        # Add QCD_weights back into data_DR

        # Mask that corresponds exactly to the probs_data events
        mask_qcd_data = (data_DR["SS"] == True) & (data_DR["process"] == 0)

        # Extract row positions inside data_DR
        indices_qcd_DR = data_DR.index[mask_qcd_data].to_numpy()

        # Safety check
        assert len(indices_qcd_DR) == len(QCD_weights), (
            f"Error: DR mask gives {len(indices_qcd_DR)} rows but "
            f"QCD_weights has {len(QCD_weights)} entries"
        )

        # Add new column (NaN everywhere initially)
        data_DR["weight_qcd"] = np.nan
        data_DR.loc[indices_qcd_DR, "weight_qcd"] = QCD_weights


        if args.write_back:
            # Insert qcd_weights into the FULL data_complete
            data_complete["weight_qcd"] = np.nan

            # Copy values from data_DR into their original row positions
            data_complete.loc[data_DR.index, "weight_qcd"] = data_DR["weight_qcd"]

            # Save updated file
            data_complete.reset_index(drop=True).to_feather(cfg["paths"]["output_dir"][args.loc] + args.embedding + "/combined_data_updated.feather")
            print(cfg["paths"]["output_dir"][args.loc] + args.embedding + "/combined_data_updated.feather")
            logger.info("Successfully inserted weight_qcd into full data_complete_updated.feather")
        else:
            logger.info("Skipped writing weight_qcd back to file (write_back=False).")



        matplotlib.rcParams.update({
            'font.size': 16,
            'axes.labelsize': 18,
            'axes.titlesize': 18,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14,
            'lines.linewidth': 1.5,
            'axes.linewidth': 1.2,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.top': True,
            'ytick.right': True
        })


        # ------- plot results ----

        data_counts, bin_edges = np.histogram(
            probs_data, bins=bins
        )
        
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])


        sim_counts, _  = np.histogram(np.concatenate(probs), weights = np.concatenate(weights), bins = bins)

        QCD_counts, _ = np.histogram(probs_qcd, weights = weights_qcd, bins=bins)
        dibosonT_counts, _ = np.histogram(probs_diboson_T, weights = weights_diboson_T, bins = bins)
        dibosonJ_counts, _ = np.histogram(probs_diboson_J, weights = weights_diboson_J, bins = bins)
        dibosonL_counts, _ = np.histogram(probs_diboson_L, weights = weights_diboson_L, bins = bins)
        DYjetsT_counts, _ = np.histogram(probs_DYjets_T, weights = weights_DYjets_T, bins = bins)
        DYjetsJ_counts, _ = np.histogram(probs_DYjets_J, weights = weights_DYjets_J, bins = bins)
        DYjetsL_counts, _ = np.histogram(probs_DYjets_L, weights = weights_DYjets_L, bins = bins)
        STT_counts, _ = np.histogram(probs_ST_T, weights = weights_ST_T, bins = bins)
        STJ_counts, _ = np.histogram(probs_ST_J, weights = weights_ST_J, bins = bins)
        STL_counts, _ = np.histogram(probs_ST_L, weights = weights_ST_L, bins = bins)
        ttbarT_counts, _ = np.histogram(probs_ttbar_T, weights = weights_ttbar_T, bins = bins)
        ttbarJ_counts, _ = np.histogram(probs_ttbar_J, weights = weights_ttbar_J, bins = bins)
        ttbarL_counts, _ = np.histogram(probs_ttbar_L, weights = weights_ttbar_L, bins = bins)
        Wjets_counts, _ = np.histogram(probs_Wjets, weights = weights_Wjets, bins = bins)

        diboson_counts = dibosonT_counts + dibosonJ_counts + dibosonL_counts
        DYjets_counts = DYjetsT_counts + DYjetsJ_counts + DYjetsL_counts
        ST_counts = STT_counts + STJ_counts + STL_counts
        ttbar_counts = ttbarT_counts + ttbarJ_counts + ttbarL_counts


        hist_nFF, _ = np.histogram(probs_nFF,weights=weights_nFF, bins= bins)

        #print("QCD_counts:", QCD_counts)
        #print("sim_counts:", sim_counts)

        QCD_counts_norm = np.divide(QCD_counts, sim_counts)
        diboson_counts_norm = np.divide(diboson_counts, sim_counts)
        DYjets_counts_norm = np.divide(DYjets_counts, sim_counts)
        ST_counts_norm = np.divide(ST_counts, sim_counts)
        ttbar_counts_norm = np.divide(ttbar_counts, sim_counts)
        Wjets_counts_norm = np.divide(Wjets_counts, sim_counts)


        ratio = np.divide(data_counts, sim_counts)


        QCD_counts2, _ = np.histogram(probs_qcd, weights = weights_qcd**2, bins=bins)

        hist_nFF2, _ = np.histogram(probs_nFF,weights=weights_nFF**2, bins= bins)

        y_error = np.sqrt(data_counts)
        x_error = 0.5*bin_widths
        y_error_stat = np.sqrt(QCD_counts2)


        counts_data_reduced, _ = np.histogram(probs_data, weights = QCD_weights, bins = bins)

        fig, ax = plt.subplots(2,1, figsize = (12,12), sharex=True,
            gridspec_kw={'height_ratios': [3,1], 'hspace': 0.05})
        

        CMS_CHANNEL_TITLE(ax)
        CMS_LUMI_TITLE(ax)
        CMS_LABEL(ax)

        ax[0].errorbar(bin_centers,counts_data_reduced, yerr = y_error, xerr = x_error, color = 'black', fmt = 'o' ,markersize = 5, label = 'data (reduced)')
        ax[0].bar(bin_centers, QCD_counts, width = bin_widths, color ='#b9ac70', label = 'QCD')
        ax[0].set_ylabel('events')
        ax[0].set_yscale('linear')
        ax[0].legend()
        ax[0].set_ylim([7*10**3, 1.1*np.max([np.max(counts_data_reduced), np.max(QCD_counts)])])
        #adjust_ylim_for_legend(ax[0])

        ax[1].errorbar(bin_centers, counts_data_reduced/QCD_counts, yerr = y_error/data_counts, xerr = x_error, label = 'ratio', color = 'black', fmt = 'o')
        ax[1].fill_between(
        bin_centers,
        1 - y_error_stat / (QCD_counts + 1e-10),
        1 + y_error_stat / (QCD_counts + 1e-10),
        color="gray",
        alpha=0.3,
        step='mid',
        label="stat. unc.")
        
        ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
        ax[1].set_ylabel("data / model")
        ax[1].set_ylim([0.5, 1.5])

        os.makedirs(cfg["plots"][args.loc], exist_ok=True)
        fig.savefig(os.path.join(cfg["plots"][args.loc], 'results_data_reduced.png'))
        fig.savefig(os.path.join(cfg["plots"][args.loc], 'results_data_reduced.pdf'))

        fig, ax = plt.subplots(
            3, 1,
            figsize=(12, 12),
            sharex=True,
            gridspec_kw={'height_ratios': [3,1,1], 'hspace': 0.08}
        )

        CMS_CHANNEL_TITLE(ax)
        CMS_LUMI_TITLE(ax)
        CMS_LABEL(ax)


        # X and Y error
        y_error = np.sqrt(data_counts)
        x_error = 0.5*bin_widths
        y_err_stat = np.sqrt(QCD_counts2 + hist_nFF2)

        # --- Upper panel: stacked histograms + data ---
        ax[0].hist(probs_compact, bins=bins, weights=weights_compact, histtype='barstacked',
                label=labels_compact, color=colors_compact)

        ax[0].errorbar(bin_centers, data_counts, yerr=y_error, xerr=x_error,
                    fmt='o', color='black', label='data', markersize=5)

        ax[0].set_ylabel("Events")
        #ax[0].set_yscale('log')
        ax[0].set_ylim([8*10**3, 1.2*np.max([np.max(data_counts), np.max(sim_counts)])])
        ax[0].legend(loc='upper right', bbox_to_anchor=(0.99, 0.9), ncol=3, frameon=False)
        # Remove top ticks
        ax[0].tick_params(direction='in', top=True, right=True)

        # --- Lower panel: ratio plot ---
        ax[1].errorbar(bin_centers, ratio, 
                    xerr=x_error,
                    yerr = y_error/data_counts,
                    fmt='o', color='black', markersize=5,
                    label = 'ratio')
        ax[1].fill_between(
        bin_centers,
        1 - y_err_stat / (Wjets_counts + QCD_counts + hist_nFF + 1e-10),
        1 + y_err_stat / (Wjets_counts + QCD_counts + hist_nFF + 1e-10),
        color="gray",
        alpha=0.3,
        step='mid',
        label="Stat. Unc.")
        ax[1].axhline(1, color='red', linestyle='--', linewidth=1.5)
        ax[1].set_ylabel("Data / Sim")
        ax[1].set_ylim([0.5, 1.5])
        ax[1].grid(True, linestyle=':', alpha=0.7)
        ax[1].tick_params(direction='in', top=True, right=True)
        ax[1].legend(loc = 'upper right', ncol = 2)
        
        ax[2].bar(bin_centers, QCD_counts_norm, color =  '#b9ac70', width = bin_widths )
        ax[2].bar(bin_centers, Wjets_counts_norm, bottom = QCD_counts_norm, color ='#e76300', width = bin_widths)
        ax[2].bar(bin_centers, diboson_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm, color = '#94a4a2', width = bin_widths)
        ax[2].bar(bin_centers, DYjets_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + diboson_counts_norm, color = '#b9ac70', width = bin_widths)
        ax[2].bar(bin_centers, ST_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + diboson_counts_norm + DYjets_counts_norm, color = '#717581', width = bin_widths)
        ax[2].bar(bin_centers, ttbar_counts_norm, bottom = QCD_counts_norm + Wjets_counts_norm + diboson_counts_norm + DYjets_counts_norm + ST_counts_norm, color = '#832db6', width = bin_widths)
        ax[2].set_xlabel("NN output")
        ax[2].set_ylabel('Proc. frac.')
        #ax[2].set_ylim([0,1])
        # Tight layout

        #fig.tight_layout()
        fig.subplots_adjust(hspace=0.05)

        # ----- save figures -----
        if args.bins == 'equi_populated':
                fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_equi_QCD.png'))
                fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_equi_QCD.pdf'))
        elif args.bins == 'uniform':
            fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_uniform_QCD.png'))
            fig.savefig(os.path.join(cfg["plots"][args.loc], f'{args.embedding}/', 'results_training_uniform_QCD.pdf'))
    else:
        logger.error(f"Unknown embedding type: {args.embedding}. Supported types are 'embedding' and 'no_embedding'.")

    



# ---------------

if __name__ == "__main__":
    main()
