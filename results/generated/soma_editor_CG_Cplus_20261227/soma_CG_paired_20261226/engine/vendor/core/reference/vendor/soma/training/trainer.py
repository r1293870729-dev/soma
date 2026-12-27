from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Callable, Iterable

import torch
from torch import Tensor
from torch.optim import Adam

from ..config import ObjectiveConfig, StructureConfig, SymmetryConfig, TrainerConfig
from ..models.networks import SOMAModel
from ..random import seed_everything, torch_generator
from ..runtime.buffers import ResidualSnapshot, ResidualWindow
from ..runtime.losses import (
    component_disentanglement_loss,
    kl_to_structured_prior,
    local_geometric_orthogonality,
    posterior_block_regularization,
    reconstruction_loss,
    symmetry_loss,
)
from ..runtime.operational_metrics import CumulativeAdaptationCost, flatten_batch, structural_distance, trigger_statistic
from ..runtime.psi_signal import PrecisionWeightedPsiSignal, PsiLog, ResidualFeatureProjector
from ..topology.operators import Proposal, generate_proposals
from ..topology.transforms import SymmetryTransform


@dataclass
class TrainLog:
    epoch: int
    batch_in_epoch: int
    step: int
    total_objective: float
    stage_one_objective: float
    reconstruction: float
    reconstruction_mse: float
    kl: float
    disentanglement: float
    orthogonality: float
    symmetry: float
    complexity: float
    gradient_norm_ema: float
    anisotropy: float
    accepted_edit: str | None = None


@dataclass
class EpochLog:
    epoch: int
    step_start: int
    step_end: int
    steps: int
    total_objective: float
    stage_one_objective: float
    reconstruction: float
    reconstruction_mse: float
    kl: float
    disentanglement: float
    orthogonality: float
    symmetry: float
    complexity: float
    gradient_norm_ema: float
    anisotropy: float
    successful_edit_events: int = 0
    total_edit_events: int = 0


@dataclass
class StructureSummary:
    nodes: int
    common_dim: int
    effective_edges: int


@dataclass
class StructureCheckLog:
    epoch: int
    step: int
    gradient_norm_ema: float
    anisotropy: float
    anisotropy_gate: float | None
    trigger_method: str
    signal_ready: bool
    gradient_ready: bool
    eligible_ordinal: int | None
    random_trigger_rate: float | None
    random_trigger_draw: float | None
    trigger_ready: bool
    proposals_considered: int
    candidate_names: list[str]
    candidate_scores: list[float]
    candidate_objectives: list[float | None]
    accepted_edit: str | None
    reason: str
    structure_before: StructureSummary
    structure_after: StructureSummary
    reference_objective: float | None = None
    accepted_objective: float | None = None
    reference_components: dict[str, float] | None = None
    candidate_components: list[dict[str, float] | None] = field(default_factory=list)
    candidate_details: list[str] = field(default_factory=list)
    candidate_data_source: str = "not_used"
    smoothed_gradient: float | None = None
    smoothed_signal: float | None = None
    consecutive_gate_passes: int = 0
    cooldown_remaining: int = 0


@dataclass
class TrainResult:
    logs: list[TrainLog] = field(default_factory=list)
    epoch_logs: list[EpochLog] = field(default_factory=list)
    structure_logs: list[StructureCheckLog] = field(default_factory=list)
    successful_edit_events: int = 0
    total_edit_events: int = 0
    adaptation_cost: CumulativeAdaptationCost = field(default_factory=CumulativeAdaptationCost)


class SOMATrainer:
    def __init__(
        self,
        model: SOMAModel,
        structure_config: StructureConfig,
        objective_config: ObjectiveConfig,
        trainer_config: TrainerConfig,
        symmetry_config: SymmetryConfig | None = None,
        transforms: list[SymmetryTransform] | None = None,
    ) -> None:
        self.model = model.to(trainer_config.device)
        self.structure_config = structure_config
        self.objective_config = objective_config
        self.trainer_config = trainer_config
        self.symmetry_config = symmetry_config or SymmetryConfig(enabled=False)
        self.transforms = [transform.to(trainer_config.device) for transform in (transforms or [])]
        self.optimizer = self._build_optimizer(self.model)
        self.window = ResidualWindow(trainer_config.residual_window_size)
        self.gradient_norm_ema = 0.0
        self.gradient_norm_ema_history: list[float] = []
        self.gradient_progress_history: list[float] = []
        self.gate_gradient_buffer: list[float] = []
        self.gate_signal_buffer: list[float] = []
        self.consecutive_gate_passes = 0
        self.cooldown_remaining = 0
        self.idle_checks = 0
        self.adaptation_cost = CumulativeAdaptationCost(gamma=trainer_config.cac_gamma)
        self.anisotropy_gate = trainer_config.anisotropy_gate
        self.calibration_anisotropy_values: list[float] = []
        self.candidate_warmup_pool: list[Tensor] = []
        self.candidate_eval_pool: list[Tensor] = []
        self.candidate_warmup_cursor = 0
        self.candidate_eval_cursor = 0
        self.trigger_signal = trainer_config.trigger_signal
        if self.trigger_signal not in {"anisotropy", "psi"}:
            raise ValueError(f"Unsupported trainer.trigger_signal: {self.trigger_signal}")
        self.structure_trigger_method = trainer_config.structure_trigger_method
        if self.structure_trigger_method not in {"signal", "fixed", "random"}:
            raise ValueError(f"Unsupported trainer.structure_trigger_method: {self.structure_trigger_method}")
        self.structure_trigger_eligible_count = 0
        self.random_trigger_rate = self._resolved_random_trigger_rate()
        self.random_trigger_schedule = self._build_random_trigger_schedule()
        self.psi_projector: ResidualFeatureProjector | None = None
        self.psi_signal: PrecisionWeightedPsiSignal | None = None
        self.current_psi = torch.tensor(0.0, device=next(self.model.parameters()).device)
        self.current_psi_log: PsiLog | None = None
        if self.trigger_signal == "psi":
            self.psi_projector = ResidualFeatureProjector(trainer_config.psi_feature_dim, seed=trainer_config.seed)
            self.psi_signal = PrecisionWeightedPsiSignal(
                feature_dim=int(trainer_config.psi_feature_dim or 1),
                window_samples=trainer_config.psi_window_samples,
                gamma=trainer_config.psi_gamma,
                alpha=trainer_config.psi_alpha,
                threshold_mode=trainer_config.psi_threshold_mode,
                spectral_readout=trainer_config.psi_spectral_readout,
                tau_null=trainer_config.psi_tau_null,
                epsilon=trainer_config.psi_epsilon,
                baseline_warmup_batches=trainer_config.psi_baseline_warmup_batches,
            )
        seed_everything(trainer_config.seed, deterministic=trainer_config.deterministic)
        self.training_generator = torch_generator(trainer_config.seed, "soma", "trainer")

    def fit(
        self,
        batches: Iterable[Tensor | dict[str, Tensor]],
        candidate_warmup_batches: Iterable[Tensor | dict[str, Tensor]] | None = None,
        candidate_eval_batches: Iterable[Tensor | dict[str, Tensor]] | None = None,
        progress_callback: Callable[[str, object], None] | None = None,
        checkpoint_callback: Callable[[int, "SOMATrainer"], None] | None = None,
    ) -> TrainResult:
        self._set_candidate_blocks(candidate_warmup_batches, candidate_eval_batches)
        result = TrainResult(adaptation_cost=self.adaptation_cost)
        steps_per_epoch = self._steps_per_epoch(batches)
        if progress_callback is not None:
            progress_callback(
                "train_start",
                {
                    "steps_per_epoch": steps_per_epoch,
                    "max_steps": self.trainer_config.max_steps,
                    "max_epochs": self.trainer_config.max_epochs,
                    "initial_structure": self._structure_summary(self.model.structure),
                },
            )

        global_step = 0
        epoch = 0
        stop_training = False
        while True:
            if self.trainer_config.max_epochs is not None and epoch >= self.trainer_config.max_epochs:
                break
            epoch += 1
            epoch_logs: list[TrainLog] = []
            epoch_structure_logs: list[StructureCheckLog] = []
            epoch_start_step = global_step + 1
            for batch_in_epoch, batch in enumerate(batches, start=1):
                global_step += 1
                batch = self._observation_batch(batch)
                log, structure_log = self._train_step(batch, global_step, epoch, batch_in_epoch)
                result.logs.append(log)
                epoch_logs.append(log)
                if log.accepted_edit is not None:
                    result.successful_edit_events += 1
                if structure_log is not None:
                    result.total_edit_events += 1
                    result.structure_logs.append(structure_log)
                    epoch_structure_logs.append(structure_log)
                    if progress_callback is not None:
                        progress_callback("structure_check", structure_log)
                if progress_callback is not None and self._should_emit_step_log(log):
                    progress_callback("step", log)
                if checkpoint_callback is not None:
                    checkpoint_callback(global_step, self)
                if self._should_terminate(global_step):
                    stop_training = True
                    break
                if self.trainer_config.max_steps is not None and global_step >= self.trainer_config.max_steps:
                    stop_training = True
                    break

            if not epoch_logs:
                break
            epoch_log = self._summarize_epoch(epoch, epoch_start_step, global_step, epoch_logs, epoch_structure_logs)
            result.epoch_logs.append(epoch_log)
            if progress_callback is not None:
                progress_callback("epoch_end", epoch_log)
            if stop_training:
                break
            if self.trainer_config.max_steps is None and self.trainer_config.max_epochs is None:
                break

        if progress_callback is not None:
            progress_callback(
                "train_end",
                {
                    "steps_completed": len(result.logs),
                    "epochs_completed": len(result.epoch_logs),
                    "successful_edit_events": result.successful_edit_events,
                    "total_edit_events": result.total_edit_events,
                    "final_structure": self._structure_summary(self.model.structure),
                },
            )
        return result

    def evaluate(self, batches: Iterable[Tensor | dict[str, Tensor]], max_steps: int | None = None) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        totals: dict[str, float] = {
            "reconstruction": 0.0,
            "reconstruction_mse": 0.0,
            "kl": 0.0,
            "disentanglement": 0.0,
            "orthogonality": 0.0,
            "symmetry": 0.0,
            "complexity": 0.0,
            "stage_one_objective": 0.0,
            "total_objective": 0.0,
        }
        count = 0
        try:
            for count, batch in enumerate(batches, start=1):
                batch = self._observation_batch(batch)
                losses, _ = self._loss_components(batch)
                for key in totals:
                    totals[key] += float(losses[key].item())
                if max_steps is not None and count >= max_steps:
                    break
        finally:
            if was_training:
                self.model.train()
        if count == 0:
            return {}
        return {key: value / count for key, value in totals.items()}

    def _train_step(self, batch: Tensor, step: int, epoch: int, batch_in_epoch: int) -> tuple[TrainLog, StructureCheckLog | None]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses, forward = self._loss_components(batch)
        losses["stage_one_objective"].backward()
        grad_norm = self._grad_norm()
        gradient_progress = self._gradient_progress()
        self.gradient_norm_ema = self.trainer_config.ema_decay * self.gradient_norm_ema + (1.0 - self.trainer_config.ema_decay) * grad_norm
        self.gradient_norm_ema_history.append(float(self.gradient_norm_ema))
        self.gradient_progress_history.append(float(gradient_progress))
        lr = self.optimizer.param_groups[0]["lr"]
        if self._should_update_parameters(grad_norm):
            self.optimizer.step()
            self._project_structure_embeddings(self.model)
            self.adaptation_cost.parameter_path += lr * grad_norm

        self._update_window(batch, forward)
        current_anisotropy = self._current_structure_signal()
        if self._structure_signal_calibration_ready():
            self.calibration_anisotropy_values.append(float(current_anisotropy.item()))
        structure_log = None
        if step % self.trainer_config.tau_check == 0:
            structure_log = self._maybe_edit_structure(current_anisotropy, gradient_progress, step, epoch)
        log = TrainLog(
            epoch=epoch,
            batch_in_epoch=batch_in_epoch,
            step=step,
            total_objective=float(losses["total_objective"].item()),
            stage_one_objective=float(losses["stage_one_objective"].item()),
            reconstruction=float(losses["reconstruction"].item()),
            reconstruction_mse=float(losses["reconstruction_mse"].item()),
            kl=float(losses["kl"].item()),
            disentanglement=float(losses["disentanglement"].item()),
            orthogonality=float(losses["orthogonality"].item()),
            symmetry=float(losses["symmetry"].item()),
            complexity=float(losses["complexity"].item()),
            gradient_norm_ema=float(self.gradient_norm_ema),
            anisotropy=float(current_anisotropy),
            accepted_edit=structure_log.accepted_edit if structure_log is not None else None,
        )
        return log, structure_log

    def _loss_components(self, batch: Tensor) -> tuple[dict[str, Tensor], object]:
        forward = self.model(batch)
        complexity = self.model.structure.complexity(self.structure_config)
        rec = reconstruction_loss(batch, forward.reconstruction_mean, self.objective_config)
        rec_mse = torch.mean((batch - forward.reconstruction_mean).pow(2))
        kl = kl_to_structured_prior(
            forward.common_sample,
            forward.common_mean,
            forward.common_logvar,
            forward.side_mean,
            forward.side_logvar,
            self.model.structure.B,
            self.structure_config.sigma_c,
            self.objective_config.side_prior_variance,
        )
        disentanglement = batch.new_tensor(0.0)
        if self.objective_config.lambda_dis != 0.0:
            disentanglement = component_disentanglement_loss(
                forward.common_mean,
                forward.common_logvar,
                forward.common_sample,
                forward.side_mean,
                forward.side_logvar,
                forward.side_sample,
                self.objective_config.minibatch_tc_dataset_size,
                self.objective_config.disentanglement_clip_value,
            )
        separation = batch.new_tensor(0.0)
        usage = batch.new_tensor(0.0)
        if self.objective_config.lambda_sep != 0.0 or self.objective_config.lambda_use != 0.0:
            separation, usage = posterior_block_regularization(
                forward.common_mean,
                forward.side_mean,
                forward.responsibilities,
                self.objective_config.rho_use,
                self.structure_config.structure_epsilon,
            )
        orthogonality = batch.new_tensor(0.0)
        if self.objective_config.lambda_orth != 0.0:
            orthogonality = local_geometric_orthogonality(self.model, batch, self.objective_config)
        symmetry = batch.new_tensor(0.0)
        if self.objective_config.lambda_sym != 0.0 and self.symmetry_config.enabled and self.transforms:
            transforms = self.transforms
            if self.symmetry_config.sample_count is not None:
                transforms = self.transforms[: self.symmetry_config.sample_count]
            symmetry = symmetry_loss(self.model, batch, transforms)
        stage_one = (
            rec
            + self.objective_config.beta_kl * kl
            + self.objective_config.lambda_dis * disentanglement
            + self.objective_config.lambda_sep * separation
            + self.objective_config.lambda_use * usage
            + self.objective_config.lambda_orth * orthogonality
            + self.objective_config.lambda_sym * symmetry
        )
        complexity_penalty = self.objective_config.lambda_cmp * complexity
        total = stage_one + complexity_penalty
        return {
            "reconstruction": rec,
            "reconstruction_mse": rec_mse,
            "kl": kl,
            "disentanglement": disentanglement,
            "separation": separation,
            "usage": usage,
            "orthogonality": orthogonality,
            "symmetry": symmetry,
            "complexity": complexity,
            "lambda_cmp": batch.new_tensor(float(self.objective_config.lambda_cmp)),
            "complexity_penalty": complexity_penalty,
            "stage_one_objective": stage_one,
            "total_objective": total,
        }, forward

    def _update_window(self, batch: Tensor, forward) -> None:
        with torch.no_grad():
            residual = batch - forward.reconstruction_mean
            recon_features, _, _, _, _ = self.model.encoder(forward.reconstruction_mean.detach())
            feature_residual = forward.encoder_features - recon_features
            snapshot = ResidualSnapshot(
                observation=batch.detach(),
                reconstruction=forward.reconstruction_mean.detach(),
                residual=residual.detach(),
                common_mean=forward.common_mean.detach(),
                side_mean=forward.side_mean.detach(),
                responsibilities=forward.responsibilities.detach(),
                feature_residual=feature_residual.detach(),
            )
            self.window.append(snapshot)
            self._update_psi_signal(snapshot)

    def calibrate_structure_signal_gate(
        self,
        batches: Iterable[Tensor | dict[str, Tensor]],
        max_steps: int | None = None,
        quantile: float | None = None,
    ) -> float:
        was_training = self.model.training
        values: list[float] = []
        self.model.eval()
        self.window.clear()
        if self.psi_signal is not None:
            self.psi_signal.reset_window()
        try:
            with torch.no_grad():
                for index, raw_batch in enumerate(batches, start=1):
                    batch = self._observation_batch(raw_batch)
                    forward = self.model(batch)
                    self._update_window(batch, forward)
                    if self._structure_signal_calibration_ready():
                        values.append(float(self._current_structure_signal().item()))
                    if max_steps is not None and index >= max_steps:
                        break
        finally:
            self.window.clear()
            if self.psi_signal is not None:
                self.psi_signal.reset_window()
            if was_training:
                self.model.train()
        if not values:
            raise RuntimeError("Independent calibration stream did not produce any ready structure-signal values.")
        gate_quantile = self.trainer_config.anisotropy_quantile if quantile is None else float(quantile)
        calibration_tensor = torch.tensor(values, dtype=torch.float32, device=self._model_device())
        self.anisotropy_gate = float(torch.quantile(calibration_tensor, gate_quantile).item())
        self.calibration_anisotropy_values = values
        return self.anisotropy_gate

    def _current_anisotropy(self) -> Tensor:
        if len(self.window) < 2:
            return torch.tensor(1.0, device=self._model_device())
        space = self.trainer_config.anisotropy_space
        if space == "auto":
            observation_dim = flatten_batch(self.window.observations()).shape[-1]
            space = "feature" if observation_dim > self.trainer_config.residual_window_size else "observation"
        residuals = flatten_batch(self.window.residuals(space=space))
        return trigger_statistic(
            residuals,
            mode=self.trainer_config.anisotropy_statistic,
            epsilon=self.trainer_config.anisotropy_epsilon,
        )

    def _current_structure_signal(self) -> Tensor:
        if self.trigger_signal == "anisotropy":
            return self._current_anisotropy()
        return self.current_psi.to(self._model_device())

    def _model_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _structure_signal_calibration_ready(self) -> bool:
        if self.trigger_signal == "anisotropy":
            return len(self.window) >= self.trainer_config.residual_window_size
        return self.psi_signal is not None and self.psi_signal.readout_ready()

    def _update_psi_signal(self, snapshot: ResidualSnapshot) -> None:
        if self.psi_signal is None or self.psi_projector is None:
            return
        source = snapshot.residual
        if self.trainer_config.psi_space == "feature":
            if snapshot.feature_residual is None:
                raise RuntimeError("trainer.psi_space='feature' requires buffered feature residuals.")
            source = snapshot.feature_residual
        elif self.trainer_config.psi_space != "observation":
            raise ValueError(f"Unsupported trainer.psi_space: {self.trainer_config.psi_space}")
        features = self.psi_projector(source)
        self.psi_signal.update_baseline(features)
        self.psi_signal.update_window(features)
        self.current_psi, self.current_psi_log = self.psi_signal.signal(features)

    def _maybe_edit_structure(self, current_anisotropy: Tensor, gradient_progress: float, step: int, epoch: int) -> StructureCheckLog:
        before = self._structure_summary(self.model.structure)
        if len(self.window) < self.trainer_config.residual_window_size:
            return StructureCheckLog(
                epoch=epoch,
                step=step,
                gradient_norm_ema=float(self.gradient_norm_ema),
                anisotropy=float(current_anisotropy.item()),
                anisotropy_gate=self.anisotropy_gate,
                trigger_method=self.structure_trigger_method,
                signal_ready=False,
                gradient_ready=False,
                eligible_ordinal=None,
                random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                random_trigger_draw=None,
                trigger_ready=False,
                proposals_considered=0,
                candidate_names=[],
                candidate_scores=[],
                candidate_objectives=[],
                accepted_edit=None,
                reason="window_not_ready",
                structure_before=before,
                structure_after=before,
            )
        if self.anisotropy_gate is None:
            if self.trainer_config.require_frozen_signal_gate:
                raise RuntimeError(
                    "A frozen structure-signal gate is required; call calibrate_structure_signal_gate() "
                    "on an independent calibration stream before fit()."
                )
            if step < self.trainer_config.anisotropy_calibration_steps:
                if self.structure_trigger_method == "signal":
                    return StructureCheckLog(
                        epoch=epoch,
                        step=step,
                        gradient_norm_ema=float(self.gradient_norm_ema),
                        anisotropy=float(current_anisotropy.item()),
                        anisotropy_gate=None,
                        trigger_method=self.structure_trigger_method,
                        signal_ready=False,
                        gradient_ready=False,
                        eligible_ordinal=None,
                        random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                        random_trigger_draw=None,
                        trigger_ready=False,
                        proposals_considered=0,
                        candidate_names=[],
                        candidate_scores=[],
                        candidate_objectives=[],
                        accepted_edit=None,
                        reason="calibrating_gate",
                        structure_before=before,
                        structure_after=before,
                    )
            if not self.calibration_anisotropy_values:
                self.anisotropy_gate = float(current_anisotropy.item())
            else:
                calibration_tensor = torch.tensor(self.calibration_anisotropy_values, dtype=current_anisotropy.dtype, device=current_anisotropy.device)
                self.anisotropy_gate = float(torch.quantile(calibration_tensor, self.trainer_config.anisotropy_quantile).item())
            if self.structure_trigger_method == "signal":
                return StructureCheckLog(
                    epoch=epoch,
                    step=step,
                    gradient_norm_ema=float(self.gradient_norm_ema),
                    anisotropy=float(current_anisotropy.item()),
                    anisotropy_gate=self.anisotropy_gate,
                    trigger_method=self.structure_trigger_method,
                    signal_ready=False,
                    gradient_ready=False,
                    eligible_ordinal=None,
                    random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                    random_trigger_draw=None,
                    trigger_ready=False,
                    proposals_considered=0,
                    candidate_names=[],
                    candidate_scores=[],
                    candidate_objectives=[],
                    accepted_edit=None,
                    reason="gate_calibrated",
                    structure_before=before,
                    structure_after=before,
                )
        gradient_ready = self._gradient_trigger_ready()
        signal_ready = float(current_anisotropy.item()) >= self.anisotropy_gate
        trigger_ready, eligible_ordinal, random_draw, smoothed_gradient, smoothed_signal = self._structure_trigger_ready(
            signal_ready,
            gradient_ready,
            gradient_progress,
            float(current_anisotropy.item()),
        )
        if self.trainer_config.manual_trigger_protocol:
            gradient_ready = smoothed_gradient is not None and smoothed_gradient < self.trainer_config.gradient_gate
            if self.structure_trigger_method == "signal":
                signal_ready = smoothed_signal is not None and smoothed_signal >= float(self.anisotropy_gate or 0.0)
        if not trigger_ready:
            if self.gradient_norm_ema < self.trainer_config.termination_grad_eps and float(current_anisotropy.item()) < self.trainer_config.termination_anisotropy_eps:
                self.idle_checks += 1
            else:
                self.idle_checks = 0
            return StructureCheckLog(
                epoch=epoch,
                step=step,
                gradient_norm_ema=float(self.gradient_norm_ema),
                anisotropy=float(current_anisotropy.item()),
                anisotropy_gate=self.anisotropy_gate,
                trigger_method=self.structure_trigger_method,
                signal_ready=signal_ready,
                gradient_ready=gradient_ready,
                eligible_ordinal=eligible_ordinal,
                random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                random_trigger_draw=random_draw,
                trigger_ready=False,
                proposals_considered=0,
                candidate_names=[],
                candidate_scores=[],
                candidate_objectives=[],
                accepted_edit=None,
                reason=self._trigger_not_ready_reason(gradient_ready, signal_ready, eligible_ordinal),
                structure_before=before,
                structure_after=before,
                smoothed_gradient=smoothed_gradient,
                smoothed_signal=smoothed_signal,
                consecutive_gate_passes=self.consecutive_gate_passes,
                cooldown_remaining=self.cooldown_remaining,
            )

        proposals = generate_proposals(self.model, self.window, self.trainer_config)
        if not proposals:
            self.idle_checks += 1
            return StructureCheckLog(
                epoch=epoch,
                step=step,
                gradient_norm_ema=float(self.gradient_norm_ema),
                anisotropy=float(current_anisotropy.item()),
                anisotropy_gate=self.anisotropy_gate,
                trigger_method=self.structure_trigger_method,
                signal_ready=signal_ready,
                gradient_ready=gradient_ready,
                eligible_ordinal=eligible_ordinal,
                random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                random_trigger_draw=random_draw,
                trigger_ready=True,
                proposals_considered=0,
                candidate_names=[],
                candidate_scores=[],
                candidate_objectives=[],
                accepted_edit=None,
                reason="no_proposals",
                structure_before=before,
                structure_after=before,
                smoothed_gradient=smoothed_gradient,
                smoothed_signal=smoothed_signal,
                consecutive_gate_passes=self.consecutive_gate_passes,
                cooldown_remaining=self.cooldown_remaining,
            )

        warmup_observations, eval_observations, candidate_data_source = self._warmup_eval_blocks()
        warmup_indices = self._shared_warmup_indices(warmup_observations)
        reference_components = self._evaluate_objective_components(self.model, eval_observations)
        reference_value = reference_components["total_objective"]
        null_model = deepcopy(self.model).to(self.trainer_config.device)
        self._warmup(null_model, warmup_observations, warmup_indices)
        null_components = self._evaluate_objective_components(null_model, eval_observations)
        null_value = null_components["total_objective"]
        acceptance_baseline = min(reference_value, null_value)
        candidate_names = [proposal.name for proposal in proposals]
        candidate_scores = [float(proposal.score) for proposal in proposals]
        candidate_objectives: list[float | None] = [None] * len(proposals)
        candidate_components: list[dict[str, float] | None] = [None] * len(proposals)
        candidate_details = [self._proposal_detail(proposal) for proposal in proposals]
        for proposal_index, proposal in enumerate(proposals):
            candidate_model = self._candidate_model(proposal)
            self._warmup(candidate_model, warmup_observations, warmup_indices)
            evaluated_candidate_components = self._evaluate_objective_components(candidate_model, eval_observations)
            candidate_value = evaluated_candidate_components["total_objective"]
            candidate_objectives[proposal_index] = candidate_value
            candidate_components[proposal_index] = evaluated_candidate_components
            if candidate_value < acceptance_baseline - self.trainer_config.accept_delta:
                self._accept_candidate(candidate_model, proposal)
                self.idle_checks = 0
                return StructureCheckLog(
                    epoch=epoch,
                    step=step,
                    gradient_norm_ema=float(self.gradient_norm_ema),
                    anisotropy=float(current_anisotropy.item()),
                    anisotropy_gate=self.anisotropy_gate,
                    trigger_method=self.structure_trigger_method,
                    signal_ready=signal_ready,
                    gradient_ready=gradient_ready,
                    eligible_ordinal=eligible_ordinal,
                    random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
                    random_trigger_draw=random_draw,
                    trigger_ready=True,
                    proposals_considered=len(proposals),
                    candidate_names=candidate_names,
                    candidate_scores=candidate_scores,
                    candidate_objectives=candidate_objectives,
                    candidate_details=candidate_details,
                    accepted_edit=proposal.name,
                    reason="accepted",
                    structure_before=before,
                    structure_after=self._structure_summary(self.model.structure),
                    reference_objective=reference_value,
                    accepted_objective=candidate_value,
                    reference_components=reference_components,
                    candidate_components=candidate_components,
                    candidate_data_source=candidate_data_source,
                    smoothed_gradient=smoothed_gradient,
                    smoothed_signal=smoothed_signal,
                    consecutive_gate_passes=self.consecutive_gate_passes,
                    cooldown_remaining=self.cooldown_remaining,
                )
        self.idle_checks += 1
        if self.trainer_config.manual_trigger_protocol:
            self.consecutive_gate_passes = 0
        return StructureCheckLog(
            epoch=epoch,
            step=step,
            gradient_norm_ema=float(self.gradient_norm_ema),
            anisotropy=float(current_anisotropy.item()),
            anisotropy_gate=self.anisotropy_gate,
            trigger_method=self.structure_trigger_method,
            signal_ready=signal_ready,
            gradient_ready=gradient_ready,
            eligible_ordinal=eligible_ordinal,
            random_trigger_rate=self.random_trigger_rate if self.structure_trigger_method == "random" else None,
            random_trigger_draw=random_draw,
            trigger_ready=True,
            proposals_considered=len(proposals),
            candidate_names=candidate_names,
            candidate_scores=candidate_scores,
            candidate_objectives=candidate_objectives,
            candidate_details=candidate_details,
            accepted_edit=None,
            reason="rejected_all_candidates",
            structure_before=before,
            structure_after=before,
            reference_objective=reference_value,
            reference_components=reference_components,
            candidate_components=candidate_components,
            candidate_data_source=candidate_data_source,
            smoothed_gradient=smoothed_gradient,
            smoothed_signal=smoothed_signal,
            consecutive_gate_passes=self.consecutive_gate_passes,
            cooldown_remaining=self.cooldown_remaining,
        )

    def _candidate_model(self, proposal: Proposal) -> SOMAModel:
        candidate_model = deepcopy(self.model)
        if proposal.name == "grow":
            candidate_model.grow_common_dim(int(proposal.metadata.get("grow_count", 1)))
        elif proposal.name == "prune":
            keep = proposal.metadata["keep_common_indices"]
            if not isinstance(keep, Tensor):
                raise TypeError("Prune proposals must carry keep_common_indices as a Tensor.")
            candidate_model.prune_common_dim(keep.to(candidate_model.encoder.mu_c.weight.device))
        candidate_model.structure = proposal.structure.to(self.trainer_config.device)
        return candidate_model.to(self.trainer_config.device)

    def _warmup(self, candidate_model: SOMAModel, observations: Tensor, index_batches: list[Tensor]) -> None:
        optimizer = self._build_optimizer(candidate_model)
        for indices in index_batches:
            batch = observations[indices.to(observations.device)]
            optimizer.zero_grad(set_to_none=True)
            losses, _ = self._loss_components_for_model(candidate_model, batch)
            losses["stage_one_objective"].backward()
            optimizer.step()
            self._project_structure_embeddings(candidate_model)

    def _set_candidate_blocks(
        self,
        candidate_warmup_batches: Iterable[Tensor | dict[str, Tensor]] | None,
        candidate_eval_batches: Iterable[Tensor | dict[str, Tensor]] | None,
    ) -> None:
        self.candidate_warmup_pool = self._materialize_candidate_pool(candidate_warmup_batches)
        self.candidate_eval_pool = self._materialize_candidate_pool(candidate_eval_batches)
        self.candidate_warmup_cursor = 0
        self.candidate_eval_cursor = 0

    def _materialize_candidate_pool(self, batches: Iterable[Tensor | dict[str, Tensor]] | None) -> list[Tensor]:
        if batches is None:
            return []
        return [self._observation_batch(batch).detach().cpu() for batch in batches]

    def _warmup_eval_blocks(self) -> tuple[Tensor, Tensor, str]:
        if self.candidate_warmup_pool and self.candidate_eval_pool:
            warmup = self._next_candidate_pool_block("warmup", self.trainer_config.candidate_warmup_samples)
            evaluation = self._next_candidate_pool_block("eval", self.trainer_config.candidate_eval_samples)
            return warmup, evaluation, "independent_candidate_blocks"
        if self.trainer_config.require_independent_candidate_blocks:
            raise RuntimeError(
                "Independent candidate warm-up/evaluation blocks are required, but fit() did not receive both "
                "candidate_warmup_batches and candidate_eval_batches."
            )
        observations = self.window.observations().detach()
        if observations.shape[0] < 2:
            return observations, observations, "residual_window_fallback"
        split = max(1, observations.shape[0] // 2)
        warmup = observations[:split]
        evaluation = observations[split:]
        if evaluation.shape[0] == 0:
            evaluation = warmup
        return warmup, evaluation, "residual_window_fallback"

    def _next_candidate_pool_block(self, pool_name: str, target_samples: int) -> Tensor:
        pool = self.candidate_warmup_pool if pool_name == "warmup" else self.candidate_eval_pool
        cursor_attr = "candidate_warmup_cursor" if pool_name == "warmup" else "candidate_eval_cursor"
        if not pool:
            raise RuntimeError(f"Candidate {pool_name} pool is empty.")
        target = max(1, int(target_samples))
        pieces: list[Tensor] = []
        total = 0
        cursor = getattr(self, cursor_attr)
        while total < target:
            batch = pool[cursor % len(pool)]
            pieces.append(batch)
            total += int(batch.shape[0])
            cursor += 1
        setattr(self, cursor_attr, cursor)
        block = torch.cat(pieces, dim=0)[:target]
        return block.to(self.trainer_config.device)

    def _shared_warmup_indices(self, observations: Tensor) -> list[Tensor]:
        batch_size = min(self.trainer_config.warmup_batch_size, observations.shape[0])
        return [
            torch.randint(0, observations.shape[0], (batch_size,), generator=self.training_generator, device="cpu")
            for _ in range(self.trainer_config.warmup_steps)
        ]

    def _loss_components_for_model(self, model: SOMAModel, batch: Tensor) -> tuple[dict[str, Tensor], object]:
        original = self.model
        self.model = model
        try:
            return self._loss_components(batch)
        finally:
            self.model = original

    def _evaluate_total_objective(self, model: SOMAModel, batch: Tensor) -> float:
        return self._evaluate_objective_components(model, batch)["total_objective"]

    def _evaluate_objective_components(self, model: SOMAModel, batch: Tensor) -> dict[str, float]:
        was_training = model.training
        model.eval()
        try:
            losses, _ = self._loss_components_for_model(model, batch)
        finally:
            if was_training:
                model.train()
        return {name: float(value.item()) for name, value in losses.items()}

    def _accept_candidate(self, candidate_model: SOMAModel, proposal: Proposal) -> None:
        previous = self.model.structure
        current = proposal.structure
        recent_observations = self.window.observations().detach()
        self.adaptation_cost.topology_cost += structural_distance(
            previous_nodes=previous.K,
            current_nodes=current.K,
            previous_edges=int(previous.effective_edge_count(self.structure_config.edge_threshold).item()),
            current_edges=int(current.effective_edge_count(self.structure_config.edge_threshold).item()),
            previous_common_dim=previous.common_dim,
            current_common_dim=current.common_dim,
            node_weight=self.trainer_config.structural_distance_node_weight,
            edge_weight=self.trainer_config.structural_distance_edge_weight,
            dim_weight=self.trainer_config.structural_distance_dim_weight,
        )
        self.model = candidate_model
        self.optimizer = self._build_optimizer(self.model)
        self.window.clear()
        if self.psi_signal is not None:
            self.psi_signal.reset_window()
        self.gate_gradient_buffer.clear()
        self.gate_signal_buffer.clear()
        self.consecutive_gate_passes = 0
        if self.trainer_config.manual_trigger_protocol:
            self.cooldown_remaining = max(0, int(self.trainer_config.cooldown_checks))
            return
        with torch.no_grad():
            batch_size = min(self.trainer_config.warmup_batch_size, recent_observations.shape[0])
            for start in range(0, recent_observations.shape[0], batch_size):
                batch = recent_observations[start : start + batch_size]
                forward = self.model(batch)
                self._update_window(batch, forward)

    def _proposal_detail(self, proposal: Proposal) -> str:
        if proposal.name == "prune":
            prune_index = int(proposal.metadata["prune_index"])
            column_norm = float(self.model.structure.B[:, prune_index].norm().item())
            return f"prune_idx={prune_index} column_norm={column_norm:.4f}"
        if proposal.name == "grow":
            grow_count = int(proposal.metadata.get("grow_count", 1))
            return f"grow_count={grow_count}"
        return ""

    def _grad_norm(self) -> float:
        total = 0.0
        for parameter in list(self.model.parameters()) + [self.model.structure.B]:
            if parameter.grad is not None:
                total += float(parameter.grad.pow(2).sum().item())
        return total**0.5

    def _gradient_progress(self) -> float:
        if self.trainer_config.gradient_progress_mode == "per_parameter_rms":
            squared_sum = 0.0
            element_count = 0
            for parameter in list(self.model.parameters()) + [self.model.structure.B]:
                if parameter.grad is not None:
                    squared_sum += float(parameter.grad.pow(2).sum().item())
                    element_count += int(parameter.grad.numel())
            return (squared_sum / max(element_count, 1)) ** 0.5
        if self.trainer_config.gradient_progress_mode == "global_l2":
            return self._grad_norm()
        raise ValueError(f"Unsupported gradient_progress_mode: {self.trainer_config.gradient_progress_mode}")

    def _should_update_parameters(self, grad_norm: float) -> bool:
        if self.trainer_config.gradient_trigger_mode == "plateau":
            return True
        return grad_norm > self.trainer_config.gradient_gate

    def _gradient_trigger_ready(self) -> bool:
        if self.trainer_config.manual_trigger_protocol:
            return True
        mode = self.trainer_config.gradient_trigger_mode
        if mode == "gate":
            return self.gradient_norm_ema < self.trainer_config.gradient_gate
        if mode == "plateau":
            return self._gradient_plateau_ready()
        raise ValueError(f"Unsupported gradient_trigger_mode: {mode}")

    def _gradient_plateau_ready(self) -> bool:
        window = max(int(self.trainer_config.gradient_plateau_window), 2)
        if len(self.gradient_norm_ema_history) < window:
            return False
        recent = self.gradient_norm_ema_history[-window:]
        span = max(recent) - min(recent)
        scale = max(abs(sum(recent) / len(recent)), abs(recent[0]), 1e-12)
        relative_span = span / scale
        return (
            span <= self.trainer_config.gradient_plateau_absolute_tol
            or relative_span <= self.trainer_config.gradient_plateau_relative_tol
        )

    def _resolved_random_trigger_rate(self) -> float | None:
        # Non-random trigger methods should log `None`, because no random schedule exists for them.
        if self.trainer_config.structure_trigger_method != "random":
            return None
        # An explicit config value freezes the rate supplied by the experiment manifest.
        if self.trainer_config.random_trigger_rate is not None:
            return max(0.0, min(1.0, float(self.trainer_config.random_trigger_rate)))
        # With a q-quantile Psi gate, the expected tail firing rate is approximately 1-q.
        return max(0.0, min(1.0, 1.0 - float(self.trainer_config.anisotropy_quantile)))

    def _build_random_trigger_schedule(self) -> set[int]:
        # Only the random control needs a pre-frozen schedule.
        if self.trainer_config.structure_trigger_method != "random":
            return set()
        # `max_steps` gives the finite controlled stream length; without it we cannot freeze a full schedule.
        if self.trainer_config.max_steps is None:
            raise ValueError("trainer.max_steps is required for structure_trigger_method='random'.")
        # The largest possible eligible ordinal is bounded by the number of tau_check endpoints.
        max_opportunities = max(1, int(math.ceil(float(self.trainer_config.max_steps) / float(max(1, self.trainer_config.tau_check)))))
        # The frozen rate determines how many eligible ordinals are selected without replacement.
        sample_count = int(round(max_opportunities * float(self.random_trigger_rate or 0.0)))
        # A rate of zero is legal and means the random trigger never inspects.
        if sample_count <= 0:
            return set()
        # A rate of one selects every possible eligible ordinal.
        sample_count = min(sample_count, max_opportunities)
        # The generator seed is separate from data/model RNG, preserving reproducibility across trigger methods.
        generator = torch.Generator(device="cpu").manual_seed(int(self.trainer_config.seed) + int(self.trainer_config.random_trigger_seed_offset))
        # `randperm` gives a without-replacement ordering over 1-based eligible ordinals.
        selected = torch.randperm(max_opportunities, generator=generator)[:sample_count] + 1
        # A Python set makes membership tests deterministic and cheap during online training.
        return {int(value.item()) for value in selected}

    def _structure_trigger_ready(
        self,
        signal_ready: bool,
        gradient_ready: bool,
        gradient_progress: float,
        signal_value: float,
    ) -> tuple[bool, int | None, float | None, float | None, float | None]:
        smoothed_gradient: float | None = None
        smoothed_signal: float | None = None
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return False, None, None, None, None
        if self.trainer_config.manual_trigger_protocol:
            self.gate_gradient_buffer.append(float(gradient_progress))
            self.gate_signal_buffer.append(float(signal_value))
            check_window = max(1, int(self.trainer_config.gate_smoothing_checks))
            self.gate_gradient_buffer = self.gate_gradient_buffer[-check_window:]
            self.gate_signal_buffer = self.gate_signal_buffer[-check_window:]
            if len(self.gate_gradient_buffer) < check_window or len(self.gate_signal_buffer) < check_window:
                self.consecutive_gate_passes = 0
                return False, None, None, None, None
            smoothed_gradient = sum(self.gate_gradient_buffer) / len(self.gate_gradient_buffer)
            smoothed_signal = sum(self.gate_signal_buffer) / len(self.gate_signal_buffer)
            gradient_ready = smoothed_gradient < self.trainer_config.gradient_gate
            signal_ready = smoothed_signal >= float(self.anisotropy_gate or 0.0)
            if not gradient_ready:
                self.consecutive_gate_passes = 0
                return False, None, None, smoothed_gradient, smoothed_signal
            if self.structure_trigger_method == "signal":
                if signal_ready:
                    self.consecutive_gate_passes += 1
                else:
                    self.consecutive_gate_passes = 0
                if self.consecutive_gate_passes < max(1, int(self.trainer_config.gate_consecutive_checks)):
                    return False, None, None, smoothed_gradient, smoothed_signal
        # If the parameter-progress gate is not ready, this endpoint is not in the C04 eligible domain.
        if not gradient_ready:
            return False, None, None, None, None
        # Once the parameter gate is ready, this check endpoint becomes the next eligible opportunity.
        self.structure_trigger_eligible_count += 1
        # The current 1-based eligible ordinal is what fixed/random schedules operate on.
        eligible_ordinal = self.structure_trigger_eligible_count
        # `signal` is the Psi/aniso trigger: it passes only when the measured structural signal clears its gate.
        if self.structure_trigger_method == "signal":
            return bool(signal_ready), eligible_ordinal, None, smoothed_gradient, smoothed_signal
        # `fixed` ignores signal magnitude and passes every Nth eligible opportunity after the configured offset.
        if self.structure_trigger_method == "fixed":
            interval = max(1, int(self.trainer_config.fixed_trigger_interval))
            offset = int(self.trainer_config.fixed_trigger_offset)
            return ((eligible_ordinal - 1 - offset) % interval == 0), eligible_ordinal, None, smoothed_gradient, smoothed_signal
        # `random` ignores signal magnitude and passes if this eligible ordinal was preselected without replacement.
        if self.structure_trigger_method == "random":
            selected = eligible_ordinal in self.random_trigger_schedule
            return selected, eligible_ordinal, 1.0 if selected else 0.0, smoothed_gradient, smoothed_signal
        # The constructor validates the method, so this branch only protects future edits.
        raise ValueError(f"Unsupported structure_trigger_method: {self.structure_trigger_method}")

    def _trigger_not_ready_reason(self, gradient_ready: bool, signal_ready: bool, eligible_ordinal: int | None) -> str:
        signal_name = "psi" if self.trigger_signal == "psi" else "anisotropy"
        if self.trainer_config.gradient_trigger_mode == "plateau" and not gradient_ready and not signal_ready:
            return f"gradient_not_plateau_and_{signal_name}_not_ready"
        if self.trainer_config.gradient_trigger_mode == "plateau" and not gradient_ready:
            return "gradient_not_plateau"
        if not gradient_ready and not signal_ready:
            return f"gradient_gate_and_{signal_name}_not_ready"
        if not gradient_ready:
            return "gradient_gate_not_ready"
        if self.structure_trigger_method == "fixed":
            return "fixed_schedule_not_selected"
        if self.structure_trigger_method == "random":
            return "random_schedule_not_selected"
        if eligible_ordinal is None:
            return "not_eligible"
        return f"{signal_name}_not_ready"

    def _observation_batch(self, batch: Tensor | dict[str, Tensor]) -> Tensor:
        if isinstance(batch, Tensor):
            return batch.to(self.trainer_config.device)
        if isinstance(batch, dict) and "image" in batch:
            return batch["image"].to(self.trainer_config.device)
        raise TypeError("Expected a Tensor batch or a dict containing an 'image' tensor.")

    def _should_emit_step_log(self, log: TrainLog) -> bool:
        if log.step == 1:
            return True
        if log.accepted_edit is not None:
            return True
        return self.trainer_config.log_every > 0 and log.step % self.trainer_config.log_every == 0

    def _steps_per_epoch(self, batches: Iterable[Tensor | dict[str, Tensor]]) -> int | None:
        try:
            return len(batches)  # type: ignore[arg-type]
        except TypeError:
            return None

    def _summarize_epoch(
        self,
        epoch: int,
        step_start: int,
        step_end: int,
        logs: list[TrainLog],
        structure_logs: list[StructureCheckLog],
    ) -> EpochLog:
        count = len(logs)
        return EpochLog(
            epoch=epoch,
            step_start=step_start,
            step_end=step_end,
            steps=count,
            total_objective=sum(log.total_objective for log in logs) / count,
            stage_one_objective=sum(log.stage_one_objective for log in logs) / count,
            reconstruction=sum(log.reconstruction for log in logs) / count,
            reconstruction_mse=sum(log.reconstruction_mse for log in logs) / count,
            kl=sum(log.kl for log in logs) / count,
            disentanglement=sum(log.disentanglement for log in logs) / count,
            orthogonality=sum(log.orthogonality for log in logs) / count,
            symmetry=sum(log.symmetry for log in logs) / count,
            complexity=sum(log.complexity for log in logs) / count,
            gradient_norm_ema=logs[-1].gradient_norm_ema,
            anisotropy=logs[-1].anisotropy,
            successful_edit_events=sum(1 for event in structure_logs if event.accepted_edit is not None),
            total_edit_events=len(structure_logs),
        )

    def _structure_summary(self, structure) -> StructureSummary:
        return StructureSummary(
            nodes=structure.K,
            common_dim=structure.common_dim,
            effective_edges=int(structure.effective_edge_count(self.structure_config.edge_threshold).item()),
        )

    def _build_optimizer(self, model: SOMAModel):
        return Adam(self._optimized_parameters(model), lr=self.trainer_config.learning_rate, weight_decay=self.trainer_config.weight_decay)

    def _optimized_parameters(self, model: SOMAModel) -> list[Tensor]:
        model.structure.W_A = model.structure.W_A.detach()
        model.structure.B = model.structure.B.detach().requires_grad_(True)
        return list(model.parameters()) + [model.structure.B]

    def _project_structure_embeddings(self, model: SOMAModel) -> None:
        with torch.no_grad():
            model.structure.B.sub_(model.structure.B.mean(dim=0, keepdim=True))
            radius = self.structure_config.embedding_radius
            if radius is None:
                return
            max_norm = float(radius) * (max(model.structure.K, 1) ** 0.5)
            current_norm = model.structure.B.norm().clamp_min(1e-12)
            if float(current_norm.item()) > max_norm:
                model.structure.B.mul_(max_norm / current_norm)

    def _should_terminate(self, step: int) -> bool:
        if len(self.window) < 2:
            return False
        anisotropy = float(self._current_structure_signal().item())
        return (
            self.gradient_norm_ema < self.trainer_config.termination_grad_eps
            and anisotropy < self.trainer_config.termination_anisotropy_eps
            and self.idle_checks >= self.trainer_config.termination_idle_checks
        )
