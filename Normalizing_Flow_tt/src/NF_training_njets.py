'''
trains normalizing flows with three modes
'''

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import logging
from pathlib import Path
import random
import re
import time
from typing import Callable, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tap import Tap
import torch as t
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from classes.Collection import get_my_data_qcd, load_config
from classes.Dataclasses import RealNVP_config
from classes.NeuralNetworks import ConditionalRealNVP, GroupedNFRouter, RealNVP
from classes.Logging import LogContext, setup_logging


SEED = 42


t.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
t.set_num_threads(8)

# ----- path setup -----

cfg_path = load_config('/work/tapp/TauFF/NF4FF/Normalizing_Flow_tt/configs/config_path.yaml')

# ----- global training parameters -----
PATIENCE = 50

# ----- how to handle njets -----
TRAINING_MODEL_GROUPED = 'grouped_njets_split' #train three flows -> njet=0, njet=1, njet>=2; input: variables only, but separate density for each njets category
TRAINING_MODEL_SINGLE = 'single_nf' # train one flow -> njet inclusive
TRAINING_MODEL_CONDITIONAL = 'conditional_nf' # train one flow -> input: [njets]+variables, but density only over variables

# ----- directory names for different training modes -----
MODE_DIR_BY_TRAINING_MODEL = {
    TRAINING_MODEL_GROUPED: 'split_njets_0_1_ge2',
    TRAINING_MODEL_SINGLE: 'no_njets_split',
    TRAINING_MODEL_CONDITIONAL: 'conditional_njets_input',
}


# ----- used taining parameters
class Args(Tap):

    split_njets: bool = False  # Deprecated compatibility flag; maps to grouped mode when used alone.
    test_size: float = 0.25  # Validation fraction for the train/validation split.
    random_state: int = SEED  # Random seed used for train/validation splitting.

    training_model: Literal['grouped_njets_split', 'single_nf', 'conditional_nf'] = TRAINING_MODEL_CONDITIONAL  # Training mode: grouped split, single inclusive NF, or conditional NF with njets input.
    taus = [1, 2] #[1, 2, 12] # list of tau fakes 1, 2, 12 notimplemented
    embedding: Literal["embedding", "no_embedding"] = "embedding"
    var = "variables_61"

    for_final_plotting: bool = False

    def configure(self) -> None:
        self.add_argument('--split_njets', action='store_true')

args = Args().parse_args()

# ----- variables used in flows -----
with open(cfg_path['variables'], 'r') as f:
    variables = yaml.safe_load(f)[args.var]

logger = setup_logging(logger=logging.getLogger(__name__))
log = LogContext(logger)


def resolve_training_model(args: Args) -> str:
    # Backward compatibility with the old --split_njets flag.
    if args.split_njets and args.training_model == TRAINING_MODEL_SINGLE:
        logger.warning(
            "--split_njets is deprecated. Mapping to --training_model=%s",
            TRAINING_MODEL_GROUPED,
        )
        return TRAINING_MODEL_GROUPED

    if args.split_njets and args.training_model != TRAINING_MODEL_GROUPED:
        logger.warning("Ignoring --split_njets because --training_model=%s was provided.", args.training_model)

    return args.training_model


@dataclass(frozen=True)
class ProcessTrainingSpec:
    name: str
    region_sign_column: str
    weight_column: str
    output_root: str
    dr_mask: Callable[[pd.DataFrame], pd.DataFrame]
    data_getter: Callable
    tau: int


def build_training_variables_tag(variables: list[str]) -> str:
    variables_joined = "|".join(variables)
    variables_hash = hashlib.sha1(variables_joined.encode("utf-8")).hexdigest()[:8]
    tail_variables = variables[4:]
    if tail_variables:
        readable_tail = "_".join(tail_variables)
        readable_tail = re.sub(r"[^A-Za-z0-9_]+", "_", readable_tail).strip("_")
    else:
        readable_tail = "none"

    if 'deltaR_ditaupair' in variables and 'pt_1' in variables:
        return f"vars{len(variables)}_{readable_tail}_{variables_hash}"
    elif 'pt_1' not in variables:
        return f"vars{len(variables)}2_{readable_tail}_{variables_hash}"
    elif 'deltaR_ditaupair' not in variables and 'pt_1' in variables:
        return f"vars{len(variables)}1_{readable_tail}_{variables_hash}"
    else:
        return f"vars{len(variables)}a_{readable_tail}_{variables_hash}"


# ----- shared helpers -----

def mask_preselection_loose(df):
    mask_eta = (df.eta_1 <= 2.3) & (df.eta_2 <= 2.3)
    mask_pt = (df.pt_1 >= 40) & (df.pt_2 >= 40)
    mask_tau_decay_mode1 = (
        (df.tau_decaymode_1 == 0)
        | (df.tau_decaymode_1 == 1)
        | (df.tau_decaymode_1 == 10)
        | (df.tau_decaymode_1 == 11)
    )
    mask_tau_decay_mode2 = (
            (df.tau_decaymode_2 == 0)
            | (df.tau_decaymode_2 == 1)
            | (df.tau_decaymode_2 == 10)
            | (df.tau_decaymode_2 == 11)
        )
    return df[mask_pt & mask_tau_decay_mode1 & mask_tau_decay_mode2 & mask_eta]


#todo: muss hier noch näheres spezifiziert werden? Ein cut zum anderen tau?
def SR_like(df):
    '''
    tau id passed at tight WP of the tau specified
    tau = 1, 2
    '''
    mask1 = df['id_tau_vsJet_Tight_1'] > 0.5
    mask2 = df['id_tau_vsJet_Tight_2'] > 0.5
    mask = (mask1 & mask2)
    return df[mask]


def AR_like(df, tau):
    '''
    tau id passed at very loose WP but failed tight WP of the tau specified
    tau = 1, 2
    '''
    if tau not in [1, 2, 12]:
        raise ValueError(f"Invalid tau number: {tau}. Expected 1 or 2.")
    
    if tau == 1:
        mask1 = (df['id_tau_vsJet_VLoose_1'] > 0.5) 
        mask2 = (df['id_tau_vsJet_Tight_1'] < 0.5)
        mask3 = (df['id_tau_vsJet_Tight_2'] > 0.5)
    elif tau == 2:
        mask1 = (df['id_tau_vsJet_VLoose_2'] > 0.5) 
        mask2 = (df['id_tau_vsJet_Tight_2'] < 0.5)
        mask3 = (df['id_tau_vsJet_Tight_1'] > 0.5)
    elif tau == 12:
        mask1 = (df['id_tau_vsJet_VLoose_1'] > 0.5) & (df['id_tau_vsJet_VLoose_2'] > 0.5)
        mask2 = (df['id_tau_vsJet_Tight_1'] < 0.5) & (df['id_tau_vsJet_Tight_2'] < 0.5)
        mask3 = None
    
    mask = (mask1 & mask2 & mask3)
    return df[mask]


def mask_DR(df):
    mask_a1 = (df.q_1 * df.q_2 > 0)
    mask_a2 = ((df.extramuon_veto < 0.5) & df.extraelec_veto < 0.5 )
    mask_a3 = ((df.id_tau_vsJet_VLoose_1 > 0.5))
    mask_a4 = ((df.id_tau_vsJet_VLoose_2 > 0.5))
    mask_DR = (mask_a1 & mask_a2 & mask_a3 & mask_a4)

    return df[mask_DR].copy()


def evaluate_loader(model, loader, device):
    model.eval()
    loss_sum = 0.0
    weight_sum = 0.0

    with t.no_grad():
        for Xb, Wb in loader:
            Xb = Xb.to(device, non_blocking=True)
            Wb = Wb.to(device, non_blocking=True)

            with t.amp.autocast('cuda', enabled=False):
                log_px = model(Xb).reshape(-1)
                loss = (-(log_px) * Wb).sum()

            loss_sum += loss.item()
            weight_sum += Wb.sum().item()

    return loss_sum / max(weight_sum, 1e-12)


def build_grouped_router(config, dim, shift, scale, device):
    model_0 = RealNVP(
        dim=dim,
        n_layers=config.n_layers,
        hidden_dims=(config.hidden_dims,),
        s_scale=config.s_scale,
        use_cut_preprocessing=config.use_cut_preprocessing,
        cut_preprocessing_index=config.cut_preprocessing_index,
        cut_preprocessing_thresholds=config.cut_preprocessing_thresholds,
        cut_preprocessing_epsilon=config.cut_preprocessing_epsilon,
        use_tail_preprocessing=config.use_tail_preprocessing,
        tail_preprocessing_index=config.tail_preprocessing_index,
        tail_preprocessing_type=config.tail_preprocessing_type,
        tail_preprocessing_center=config.tail_preprocessing_center,
        tail_preprocessing_scale=config.tail_preprocessing_scale,
        tail_preprocessing_epsilon=config.tail_preprocessing_epsilon,
    ).to(device)
    model_1 = RealNVP(
        dim=dim,
        n_layers=config.n_layers,
        hidden_dims=(config.hidden_dims,),
        s_scale=config.s_scale,
        use_cut_preprocessing=config.use_cut_preprocessing,
        cut_preprocessing_index=config.cut_preprocessing_index,
        cut_preprocessing_thresholds=config.cut_preprocessing_thresholds,
        cut_preprocessing_epsilon=config.cut_preprocessing_epsilon,
        use_tail_preprocessing=config.use_tail_preprocessing,
        tail_preprocessing_index=config.tail_preprocessing_index,
        tail_preprocessing_type=config.tail_preprocessing_type,
        tail_preprocessing_center=config.tail_preprocessing_center,
        tail_preprocessing_scale=config.tail_preprocessing_scale,
        tail_preprocessing_epsilon=config.tail_preprocessing_epsilon,
    ).to(device)
    model_2 = RealNVP(
        dim=dim,
        n_layers=config.n_layers,
        hidden_dims=(config.hidden_dims,),
        s_scale=config.s_scale,
        use_cut_preprocessing=config.use_cut_preprocessing,
        cut_preprocessing_index=config.cut_preprocessing_index,
        cut_preprocessing_thresholds=config.cut_preprocessing_thresholds,
        cut_preprocessing_epsilon=config.cut_preprocessing_epsilon,
        use_tail_preprocessing=config.use_tail_preprocessing,
        tail_preprocessing_index=config.tail_preprocessing_index,
        tail_preprocessing_type=config.tail_preprocessing_type,
        tail_preprocessing_center=config.tail_preprocessing_center,
        tail_preprocessing_scale=config.tail_preprocessing_scale,
        tail_preprocessing_epsilon=config.tail_preprocessing_epsilon,
    ).to(device)

    if shift is not None and scale is not None:
        model_0.initialize_scaler(shift, scale)
        model_1.initialize_scaler(shift, scale)
        model_2.initialize_scaler(shift, scale)

    router = GroupedNFRouter().to(device)
    router._fallback_payload = model_2
    router._wrapped_delegate = model_2

    router.models.append(model_0)
    router.models.append(model_1)
    router.models.append(model_2)
    router._logic_pipeline = [
        ([(0, (0,))], model_0),
        ([(0, (1,))], model_1),
        ([(0, (2, 1000))], model_2),
    ]
    return router


def build_single_nf(config, dim, shift, scale, device):
    model = RealNVP(
        dim=dim,
        n_layers=config.n_layers,
        hidden_dims=(config.hidden_dims,),
        s_scale=config.s_scale,
        use_cut_preprocessing=config.use_cut_preprocessing,
        cut_preprocessing_index=config.cut_preprocessing_index,
        cut_preprocessing_thresholds=config.cut_preprocessing_thresholds,
        cut_preprocessing_epsilon=config.cut_preprocessing_epsilon,
        use_tail_preprocessing=config.use_tail_preprocessing,
        tail_preprocessing_index=config.tail_preprocessing_index,
        tail_preprocessing_type=config.tail_preprocessing_type,
        tail_preprocessing_center=config.tail_preprocessing_center,
        tail_preprocessing_scale=config.tail_preprocessing_scale,
        tail_preprocessing_epsilon=config.tail_preprocessing_epsilon,
    ).to(device)
    if shift is not None and scale is not None:
        model.initialize_scaler(shift, scale)
    return model


def build_conditional_nf(config, dim, shift, scale, device):
    model = ConditionalRealNVP(
        dim=dim,
        cond_dim=1,
        n_layers=config.n_layers,
        hidden_dims=(config.hidden_dims,),
        s_scale=config.s_scale,
        use_cut_preprocessing=config.use_cut_preprocessing,
        cut_preprocessing_index=config.cut_preprocessing_index,
        cut_preprocessing_thresholds=config.cut_preprocessing_thresholds,
        cut_preprocessing_epsilon=config.cut_preprocessing_epsilon,
        use_tail_preprocessing=config.use_tail_preprocessing,
        tail_preprocessing_index=config.tail_preprocessing_index,
        tail_preprocessing_type=config.tail_preprocessing_type,
        tail_preprocessing_center=config.tail_preprocessing_center,
        tail_preprocessing_scale=config.tail_preprocessing_scale,
        tail_preprocessing_epsilon=config.tail_preprocessing_epsilon,
    ).to(device)
    if shift is not None and scale is not None:
        model.initialize_scaler(shift, scale)
    return model


def _compute_preprocessed_scaler_stats(model, x_train: t.Tensor, uses_njets_context: bool):
    if uses_njets_context:
        x_features = x_train[:, 1:]
    else:
        x_features = x_train

    with t.no_grad():
        x_preprocessed, _, valid_mask = model.apply_preprocessing(x_features)

    if valid_mask.any():
        x_for_stats = x_preprocessed[valid_mask]
    else:
        raise RuntimeError("No valid events after preprocessing; cannot initialize scaler.")

    shift = x_for_stats.mean(dim=0)
    scale = x_for_stats.std(dim=0, unbiased=False).clamp_min(1e-12)
    valid_fraction = valid_mask.float().mean().item()
    return shift, scale, valid_fraction


def _initialize_model_scaler(model, shift: t.Tensor, scale: t.Tensor, training_model: str):
    if training_model == TRAINING_MODEL_GROUPED:
        for sub_model in model.models:
            sub_model.initialize_scaler(shift, scale)
    else:
        model.initialize_scaler(shift, scale)


def prepare_region_samples(data_complete, spec: ProcessTrainingSpec, test_size: float, random_state: int):
    data_dr = spec.dr_mask(data_complete)
    data_dr = data_dr[(data_dr.process == 0) & (data_dr[spec.region_sign_column] == True)].reset_index(drop=True)

    train_df, val_df = train_test_split(data_dr, test_size=test_size, random_state=random_state)

    train_ar = mask_preselection_loose(AR_like(train_df, spec.tau))
    val_ar = mask_preselection_loose(AR_like(val_df, spec.tau))
    train_sr = mask_preselection_loose(SR_like(train_df))
    val_sr = mask_preselection_loose(SR_like(val_df))

    numerator = pd.concat([train_ar[spec.weight_column], val_ar[spec.weight_column]]).sum()
    denominator = pd.concat([train_sr[spec.weight_column], val_sr[spec.weight_column]]).sum()
    if denominator == 0:
        raise ValueError(f"{spec.name}: SR-like weight sum is zero.")

    weight_corr_factor = numerator / denominator
    return {
        'AR-like': (train_ar, val_ar),
        'SR-like': (train_sr, val_sr),
    }, weight_corr_factor, data_dr


def build_dataloaders(
    train_df,
    val_df,
    spec: ProcessTrainingSpec,
    config,
    training_model: str,
):
    include_njets = training_model in (TRAINING_MODEL_GROUPED, TRAINING_MODEL_CONDITIONAL)
    input_variables = (['njets'] + variables) if include_njets else list(variables)
    train_data = spec.data_getter(train_df, input_variables).to_torch(device=None)
    val_data = spec.data_getter(val_df, input_variables).to_torch(device=None)

    x_train = train_data.X
    x_val = val_data.X
    weights_train = train_data.weights
    weights_val = val_data.weights

    weights_train = weights_train / t.sum(weights_train)
    weights_val = weights_val / t.sum(weights_val)

    # Fit normalized densities. Tau-specific AR/SR yields belong to the fake
    # factor normalization, not to the optimization of the shared SR shape.

    train_loader = DataLoader(
        TensorDataset(x_train, weights_train),
        batch_size=config.bsize_train,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, weights_val),
        batch_size=config.bsize_val,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
    )
    return train_data, val_data, train_loader, val_loader


def save_training_artifacts(checkpoint, log_rows, config, spec: ProcessTrainingSpec, region: str):
    region_dir = Path(spec.output_root) / region
    latest_dir = region_dir / 'latest'
    region_dir.mkdir(parents=True, exist_ok=True)
    latest_dir.mkdir(parents=True, exist_ok=True)

    t.save(checkpoint, region_dir / 'model_checkpoint.pth')
    t.save(checkpoint, latest_dir / 'model_checkpoint.pth')

    pd.DataFrame(log_rows).to_pickle(str(region_dir / 'training_logs.pkl'))
    pd.DataFrame(log_rows).to_pickle(str(latest_dir / 'training_logs.pkl'))

    with open(region_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)


# ----- training -----

def snapshot_training_checkpoint(model, optimizer, *, epoch, val_nll, schema, training_model):
    """Freeze the best model and optimizer together before training continues."""
    state_key = 'router_state_dict' if training_model == TRAINING_MODEL_GROUPED else 'model_state_dict'
    return deepcopy({
        state_key: model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'variables': list(variables),
        'schema': schema,
        'training_model': training_model,
        'epoch': epoch,
        'best_val_nll': val_nll,
    })


def train_region(spec: ProcessTrainingSpec, region: str, train_df, val_df, config, device, training_model: str):
    logger.info("Starting %s training for %s", region, spec.name)
    logger.info("%s %s samples: train=%d, val=%d", spec.name, region, len(train_df), len(val_df))

    train_data, val_data, train_loader, val_loader = build_dataloaders(
        train_df,
        val_df,
        spec,
        config,
        training_model,
    )

    dim = len(variables)
    uses_njets_context = training_model in (TRAINING_MODEL_GROUPED, TRAINING_MODEL_CONDITIONAL)

    if training_model == TRAINING_MODEL_GROUPED:
        model = build_grouped_router(config, dim, shift=None, scale=None, device=device)
        schema = 'grouped_nf_router_v1'
    elif training_model == TRAINING_MODEL_CONDITIONAL:
        model = build_conditional_nf(config, dim, shift=None, scale=None, device=device)
        schema = 'conditional_nf_v1'
    else:
        model = build_single_nf(config, dim, shift=None, scale=None, device=device)
        schema = 'single_nf_v1'

    shift, scale, valid_fraction = _compute_preprocessed_scaler_stats(
        model,
        train_data.X,
        uses_njets_context=uses_njets_context,
    )
    _initialize_model_scaler(model, shift, scale, training_model)
    logger.info(
        "%s %s scaler initialized on preprocessed features (valid fraction: %.4f)",
        spec.name,
        region,
        valid_fraction,
    )

    optimizer = t.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = t.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        threshold=config.scheduler_threshold,
        threshold_mode='rel',
        cooldown=config.scheduler_cooldown,
        min_lr=config.scheduler_min_lr,
        eps=config.scheduler_eps,
    )
    scaler = t.amp.GradScaler('cuda', enabled=config.use_amp)

    best_val_nll = float('inf')
    counter = 0
    log_rows = []
    checkpoint = None

    #with log.training_dashboard() as dash:
    for epoch in range(1, config.n_epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_weight_sum = 0.0

        for xb, wb in train_loader:
            xb = xb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with t.amp.autocast('cuda', enabled=False):
                log_px = model(xb).reshape(-1)
                loss = (-(log_px) * wb).sum()

            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item()
            train_weight_sum += wb.sum().item()

        avg_train_opt_nll = train_loss_sum / max(train_weight_sum, 1e-12)
        avg_train_nll = evaluate_loader(model, train_loader, device)
        avg_val_nll = evaluate_loader(model, val_loader, device)

        scheduler.step(avg_val_nll)
        epoch_time = time.time() - epoch_start
        current_lr = scheduler.get_last_lr()[0]

        logger.info(
                f"Epoch {epoch}: train={avg_train_nll:.6f}, "
                f"val={avg_val_nll:.6f}, LR={current_lr:.6e}"
            )

        log_rows.append({
            'epoch': epoch,
            'train_loss': avg_train_nll,
            'train_loss_optim': avg_train_opt_nll,
            'val_loss': avg_val_nll,
            'lr': current_lr,
            'time_s': epoch_time,
            'type': 'epoch',
        })

        if avg_val_nll < best_val_nll:
            best_val_nll = avg_val_nll
            counter = 0
            checkpoint = snapshot_training_checkpoint(
                model, optimizer, epoch=epoch, val_nll=best_val_nll,
                schema=schema, training_model=training_model,
            )
        else:
            counter += 1

        

        #dash.update(
        #    epoch=epoch,
        #    train_loss=np.round(avg_train_nll, 6),
        #    val_loss=np.round(avg_val_nll, 6),
        #    lr=current_lr,
        #    region=f"{spec.name} {region}",
        #)

        if counter >= PATIENCE:
            logger.info("Early stopping triggered for %s %s.", spec.name, region)
            break

    if checkpoint is None:
        raise RuntimeError(f"No checkpoint was created for {spec.name} {region}.")

    logger.info(
        "%s %s best checkpoint: epoch=%d, val=%.6f",
        spec.name, region, checkpoint['epoch'], checkpoint['best_val_nll'],
    )
    return checkpoint, log_rows


def train_processes(process_specs, data_complete, config, device, training_model: str, test_size: float, random_state: int):
    """Train separate AR densities and one SR density, saved at each tau path.

    Keep the existing directory layout for all downstream loaders. Each copy
    of the shared SR checkpoint has identical weights but its own AR/SR yield
    ratio as metadata; the density itself does not include that normalization.
    """
    prepared = []
    for spec in process_specs:
        logger.info("Preparing training samples for %s", spec.name)
        samples, weight_corr_factor, data_dr = prepare_region_samples(
            data_complete, spec, test_size=test_size, random_state=random_state,
        )
        logger.info(
            "%s DR selection contains %d events; AR/SR weight ratio %.6f",
            spec.name, len(data_dr), weight_corr_factor,
        )
        if prepared:
            reference_spec, reference_samples, _ = prepared[0]
            if (spec.data_getter is not reference_spec.data_getter
                    or spec.weight_column != reference_spec.weight_column
                    or any(not frame.equals(reference) for frame, reference in
                           zip(samples['SR-like'], reference_samples['SR-like']))):
                raise ValueError(
                    f"Cannot share SR-like density: {spec.name} and "
                    f"{reference_spec.name} have different SR samples or weights."
                )
        prepared.append((spec, samples, weight_corr_factor))

    shared_sr_artifacts = None
    for spec, samples, weight_corr_factor in prepared:
        logger.info("Launching %s training in mode %s", spec.name, training_model)
        for region in ['AR-like', 'SR-like']:
            if region == 'SR-like' and shared_sr_artifacts is not None:
                checkpoint, log_rows = shared_sr_artifacts
                logger.info("Reusing shared SR-like density for %s", spec.name)
            else:
                train_df, val_df = samples[region]
                checkpoint, log_rows = train_region(
                    spec, region, train_df, val_df, config, device,
                    training_model=training_model,
                )
                if region == 'SR-like':
                    shared_sr_artifacts = checkpoint, log_rows

            checkpoint = {
                **checkpoint,
                'ar_over_sr_weight_ratio': float(weight_corr_factor),
                'shared_sr_density': region == 'SR-like',
            }
            save_training_artifacts(checkpoint, log_rows, config, spec, region)
            logger.info("Saved %s training artifacts for %s", spec.name, region)


# ----- main -----

def main():
    #args = Args().parse_args()
    training_model = resolve_training_model(args)

    t.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    config_path = cfg_path['config_NF']
    config = RealNVP_config.from_yaml(config_path)

    device = t.device('cuda' if t.cuda.is_available() else 'cpu')
    logger.info("Using device: %s", device)
    logger.info("Training model mode: %s", training_model)

    mode_dir = MODE_DIR_BY_TRAINING_MODEL[training_model]
    training_variables_tag = build_training_variables_tag(variables)
    if args.for_final_plotting:
        model_root_dir = Path(cfg_path['NF_results']) / mode_dir / f"training_DNNplotting"
    else:
        model_root_dir = Path(cfg_path['NF_results']) / mode_dir / f"training_{training_variables_tag}"
    logger.info("Model output root: %s", model_root_dir)

    # ----- load data -----
    data_complete = pd.read_feather(cfg_path['datasets'] + args.embedding + '/combined_data_updated.feather')
    logger.info("Loaded %d total events", len(data_complete))
    print(cfg_path['datasets'] + args.embedding + '/combined_data_updated.feather')
    #exit()
    #data_DR = mask_DR(data_complete)
    #plt.hist(data_DR["deltaR_ditaupair"])
    #plt.savefig('test.png')
    #print('done')
    #exit()

    if args.taus == [1, 2]:
        process_specs = [
            ProcessTrainingSpec(
                name='tau1',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'tau1' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus[0],
            ),
            ProcessTrainingSpec(
                name='tau2',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'tau2' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus[1],
            ),
        ]
    elif args.taus == [1, 2, 12]:
        process_specs = [
            ProcessTrainingSpec(
                name='tau1',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'tau1' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus[0],
            ),
            ProcessTrainingSpec(
                name='tau2',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'tau2' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus[1],
            ),
            ProcessTrainingSpec(
                name='both_taus',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'tau12' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus[2],
            ),
        ]
    elif args.taus == 1:
        process_specs = [
            ProcessTrainingSpec(
                name='tau1',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'QCD' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus,
            ),
        ]
    elif args.taus == 2:
        process_specs = [
            ProcessTrainingSpec(
                name='tau2',
                region_sign_column='SS',
                weight_column='weight_qcd',
                output_root=str(model_root_dir / 'QCD' / 'all'),
                dr_mask=mask_DR,
                data_getter=get_my_data_qcd,
                tau=args.taus,
            ),
        ]    
    else:
        raise ValueError(f"Invalid taus configuration: {args.taus}. Expected 1, 2, [1, 2] or [1, 2, 12].")


    train_processes(
        process_specs,
        data_complete,
        config,
        device,
        training_model=training_model,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    logger.info("Completed all njets trainings")


if __name__ == '__main__':
    main()
