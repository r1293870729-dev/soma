from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class StructureConfig:
    initial_nodes: int = 1
    initial_common_dim: int = 1
    side_dim: int = 4
    sigma_c: float = 0.1
    structure_epsilon: float = 1e-4
    positive_floor: float = 1e-6
    edge_threshold: float = 0.05
    node_complexity_weight: float = 1.0
    edge_complexity_weight: float = 0.25
    dim_complexity_weight: float = 1.0
    max_nodes: int = 16
    min_nodes: int = 1
    max_common_dim: int = 16
    min_common_dim: int = 1
    split_edge_perturbation: float = 0.05
    split_basis_perturbation: float = 0.05
    embedding_radius: float | None = 10.0
    canonicalize_after_operator: bool = True


@dataclass(slots=True)
class ObjectiveConfig:
    beta_kl: float = 0.01
    lambda_dis: float = 0.1
    lambda_sep: float = 0.0
    lambda_use: float = 0.0
    rho_use: float = 0.5
    lambda_orth: float = 0.1
    lambda_sym: float = 1.0
    lambda_cmp: float = 0.01
    disentanglement_clip_value: float | None = 100.0
    logvar_clip_min: float = -12.0
    logvar_clip_max: float = 12.0
    likelihood: str = "gaussian"
    observation_sigma: float = 1.0
    side_prior_variance: float = 1.0
    minibatch_tc_dataset_size: int | None = None
    jacobian_batch_limit: int = 4
    jacobian_epsilon: float = 1e-8


@dataclass(slots=True)
class SymmetryConfig:
    enabled: bool = True
    sample_count: int | None = None
    generator_names: tuple[str, ...] = ("Flip", "Permute", "Rotate2D", "ScalePlus", "Shift", "Reverse")
    representation_mode: str = "geometric_2d"
    shift_pixels: int = 1
    scale_factor: float = 1.125
    rotation_quadrants: int = 1


@dataclass(slots=True)
class DecoderConfig:
    observation_shape: tuple[int, int, int]
    hidden_dims: tuple[int, ...] = (32, 64, 128)
    kernel_size: int = 4
    stride: int = 2
    padding: int = 1


@dataclass(slots=True)
class TrainerConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_gate: float = 100.0
    gradient_trigger_mode: str = "gate"
    gradient_progress_mode: str = "global_l2"
    gradient_plateau_window: int = 20
    gradient_plateau_relative_tol: float = 0.02
    gradient_plateau_absolute_tol: float = 1e-6
    anisotropy_gate: float | None = None
    anisotropy_quantile: float = 0.95
    anisotropy_calibration_steps: int = 100
    require_frozen_signal_gate: bool = False
    manual_trigger_protocol: bool = False
    gate_smoothing_checks: int = 5
    gate_consecutive_checks: int = 2
    cooldown_checks: int = 5
    anisotropy_epsilon: float = 1e-6
    anisotropy_statistic: str = "condition_number"
    anisotropy_space: str = "auto"
    trigger_signal: str = "anisotropy"
    # `structure_trigger_method` chooses the second structural gate used at each eligible check point.
    # "signal" keeps the original/Psi gate, "fixed" uses a deterministic eligible-index schedule,
    # and "random" uses a frozen rate-matched eligible-index schedule for C04 trigger controls.
    structure_trigger_method: str = "signal"
    # `fixed_trigger_interval` is measured in eligible structural-check opportunities, not raw steps.
    # A value of 1 means every eligible opportunity passes the fixed trigger.
    fixed_trigger_interval: int = 1
    # `fixed_trigger_offset` shifts the fixed schedule in eligible-index units so sensitivity analyses
    # can test whether conclusions depend on the first fixed inspection position.
    fixed_trigger_offset: int = 0
    # `random_trigger_rate=None` means use 1 - anisotropy_quantile, matching the expected q-quantile
    # Psi gate firing rate on its calibration stream; an explicit float freezes a user-chosen rate.
    random_trigger_rate: float | None = None
    # `random_trigger_seed_offset` separates the random trigger schedule from model/data RNG streams,
    # so changing the trigger control does not silently change training batches or model initialisation.
    random_trigger_seed_offset: int = 91_729
    psi_feature_dim: int | None = 128
    psi_window_samples: int = 1024
    psi_gamma: float = 0.005
    psi_alpha: float = 0.1
    psi_threshold_mode: str = "mp_edge"
    psi_spectral_readout: str = "edge"
    psi_tau_null: float = 0.0
    psi_epsilon: float = 1e-6
    psi_baseline_warmup_batches: int = 20
    psi_space: str = "observation"
    tau_check: int = 20
    residual_window_size: int = 50
    top_k_candidates: int = 3
    proposal_score_mode: str = "mahalanobis"
    proposal_complexity_weight: float = 0.01
    warmup_steps: int = 20
    warmup_batch_size: int = 16
    accept_delta: float = 0.0
    candidate_warmup_samples: int = 128
    candidate_eval_samples: int = 128
    require_independent_candidate_blocks: bool = False
    termination_grad_eps: float = 1e-4
    termination_anisotropy_eps: float = 1.5
    termination_idle_checks: int = 5
    ema_decay: float = 0.95
    proposal_rank: int | None = None
    proposal_epsilon: float = 1e-6
    cac_gamma: float = 1.0
    structural_distance_node_weight: float = 1.0
    structural_distance_edge_weight: float = 0.25
    structural_distance_dim_weight: float = 1.0
    device: str = "cpu"
    deterministic: bool = False
    log_every: int = 25
    max_steps: int | None = None
    max_epochs: int | None = None
    seed: int = 0
    extra_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DataConfig:
    source: str = "dummy"
    batch_size: int = 16
    num_batches: int = 200
    observation_shape: tuple[int, int, int] = (1, 32, 32)
    dataset_path: str | None = None
    dataset_format: str = "auto"
    train_subset_size: int | None = None
    val_subset_size: int | None = None
    subset_seed: int = 0
    num_workers: int = 0
    pin_memory: bool = False
    shuffle_train: bool = True
    return_latents: bool = False
    dummy_distribution: str = "uniform"
    dummy_mean: float = 0.5
    dummy_std: float = 0.2


@dataclass(slots=True)
class RunConfig:
    run_name: str = "soma_reference"
    output_dir: str = "runs/soma_reference"
    checkpoint_name: str = "last.pt"
    summary_name: str = "summary.json"
    save_every: int = 100
    save_logs: bool = True


@dataclass(slots=True)
class Table1Config:
    output_dir: str = "runs/table1_emergence"
    datasets: tuple[str, ...] = ("ring", "torus", "sphere")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    samples: int = 1024
    steps: int = 1000
    batch_size: int = 64
    device: str = "auto"
    skip_soma: bool = False
    skip_baselines: bool = False
    verbose_soma: bool = False


@dataclass(slots=True)
class WandbConfig:
    enabled: bool = False
    project: str = "soma-table1"
    entity: str | None = None
    group: str = "table1_mlp8_geometric_rho"
    job_type: str = "sweep"
    name: str | None = None
    mode: str = "offline"
    tags: tuple[str, ...] = ()
    log_history: bool = True


@dataclass(slots=True)
class ExperimentConfig:
    run: RunConfig = field(default_factory=RunConfig)
    table1: Table1Config = field(default_factory=Table1Config)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    data: DataConfig = field(default_factory=DataConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    symmetry: SymmetryConfig = field(default_factory=SymmetryConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    decoder: DecoderConfig = field(default_factory=lambda: DecoderConfig(observation_shape=(1, 32, 32)))
