from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import torch
from torch import Tensor

from ..config import StructureConfig, TrainerConfig
from ..models.networks import SOMAModel
from ..models.structure import StructureState
from ..runtime.buffers import ResidualWindow
from ..runtime.operational_metrics import flatten_batch, sample_covariance


@dataclass
class Proposal:
    name: str
    structure: StructureState
    direction: Tensor
    metadata: dict[str, Tensor | int | float] = field(default_factory=dict)
    score: float = 0.0


def generate_proposals(model: SOMAModel, window: ResidualWindow, trainer_config: TrainerConfig) -> list[Proposal]:
    structure = model.structure
    structure_config = model.structure_config
    observations = window.observations()
    common_means = window.common_means()
    residuals = flatten_batch(window.residuals(space="observation"))
    responsibilities = window.responsibilities()
    proposals: list[Proposal] = []

    for node_index in range(structure.K):
        if structure.K < structure_config.max_nodes:
            split_direction = _weighted_principal_direction(residuals, responsibilities[:, node_index])
            if split_direction is not None:
                latent_direction = _project_observation_direction_to_common(model, observations, split_direction)
                proposals.append(
                    Proposal(
                        name="split",
                        structure=_split_state(structure, node_index, common_means, responsibilities[:, node_index], latent_direction, structure_config),
                        direction=split_direction,
                        metadata={"node_index": node_index},
                    )
                )

    if structure.K > structure_config.min_nodes:
        for i, j in combinations(range(structure.K), 2):
            merge_direction = _merge_direction(residuals, responsibilities[:, i], responsibilities[:, j])
            if merge_direction is None:
                continue
            proposals.append(
                Proposal(
                    name="merge",
                    structure=_merge_state(structure, i, j, responsibilities, common_means, structure_config),
                    direction=merge_direction,
                    metadata={"left": i, "right": j},
                )
            )

    if structure.common_dim < structure_config.max_common_dim:
        grow_direction = _orthogonal_complement_principal_direction(model, observations, residuals)
        if grow_direction is not None:
            new_row = _grow_row_from_direction(responsibilities, residuals, grow_direction, structure.K)
            proposals.append(
                Proposal(
                    name="grow",
                    structure=_grow_state(structure, new_row, structure_config),
                    direction=grow_direction,
                    metadata={"grow_count": 1},
                )
            )

    if structure.common_dim > structure_config.min_common_dim:
        for prune_index in range(structure.common_dim):
            keep = torch.tensor([i for i in range(structure.common_dim) if i != prune_index], device=structure.device, dtype=torch.long)
            prune_direction = _decoder_common_direction(model, observations, prune_index)
            proposals.append(
                Proposal(
                    name="prune",
                    structure=_prune_state(structure, prune_index, structure_config),
                    direction=prune_direction,
                    metadata={"prune_index": prune_index, "keep_common_indices": keep},
                )
            )

    covariance = sample_covariance(residuals, trainer_config.proposal_epsilon)
    rank = trainer_config.proposal_rank or max(min(trainer_config.residual_window_size, residuals.shape[1]) - 1, 1)
    covariance_inverse = _truncated_inverse(covariance, rank, trainer_config.proposal_epsilon)
    for proposal in proposals:
        evidence = proposal.direction @ covariance_inverse @ proposal.direction
        if trainer_config.proposal_score_mode in {"manual_sop", "manual_sop_proxy"}:
            delta_complexity = proposal.structure.complexity(structure_config) - structure.complexity(structure_config)
            score = evidence - float(trainer_config.proposal_complexity_weight) * delta_complexity
            proposal.metadata["eop_proxy"] = float(evidence.detach().item())
            proposal.metadata["delta_complexity"] = float(delta_complexity.detach().item())
        elif trainer_config.proposal_score_mode == "mahalanobis":
            score = evidence
        else:
            raise ValueError(f"Unsupported proposal_score_mode: {trainer_config.proposal_score_mode}")
        proposal.score = float(score.detach().item())

    proposals.sort(key=lambda item: item.score, reverse=True)
    return proposals[: trainer_config.top_k_candidates]


def _split_state(
    state: StructureState,
    node_index: int,
    common_means: Tensor,
    node_weights: Tensor,
    fallback_direction: Tensor,
    config: StructureConfig,
) -> StructureState:
    device = state.device
    k_old = state.K
    k_new = k_old + 1
    new_index = k_new - 1
    A_new = torch.zeros(k_new, k_new, device=device, dtype=state.A.dtype)
    A_new[:k_old, :k_old] = (state.A > config.positive_floor).to(dtype=state.A.dtype)
    source_row = A_new[node_index, :k_old].clone()
    A_new[node_index, :k_old] = source_row
    A_new[new_index, :k_old] = source_row
    A_new[:k_old, node_index] = source_row
    A_new[:k_old, new_index] = source_row
    A_new[node_index, new_index] = 1.0
    A_new[new_index, node_index] = 1.0

    B_new = torch.zeros(k_new, state.common_dim, device=device, dtype=state.B.dtype)
    B_new[:k_old, :] = state.B
    local_center = _weighted_mean(common_means, node_weights, fallback=state.B[node_index])
    split_direction = _weighted_principal_direction(common_means, node_weights)
    if split_direction is None:
        split_direction = fallback_direction
    split_direction = split_direction / split_direction.norm().clamp_min(1e-8)
    B_new[node_index, :] = local_center + config.split_basis_perturbation * split_direction
    B_new[new_index, :] = local_center - config.split_basis_perturbation * split_direction
    return StructureState.from_binary_A(A=A_new.detach(), B=B_new.detach(), embedding_radius=config.embedding_radius)


def _merge_state(
    state: StructureState,
    left: int,
    right: int,
    responsibilities: Tensor,
    common_means: Tensor,
    config: StructureConfig,
) -> StructureState:
    keep = [index for index in range(state.K) if index != right]
    A_binary = (state.A > 1e-6).to(dtype=state.A.dtype)
    A_kept = A_binary[keep][:, keep].clone()
    B_kept = state.B[keep, :].clone()
    weights = responsibilities[:, [left, right]].sum(dim=0)
    w_left, w_right = weights[0].item(), weights[1].item()
    total = max(w_left + w_right, 1e-8)
    merged_column = (w_left * state.B[left] + w_right * state.B[right]) / total
    merged_row = torch.maximum(A_binary[left, keep], A_binary[right, keep])
    merged_col = torch.maximum(A_binary[keep, left], A_binary[keep, right])
    left_new_index = keep.index(left)
    B_kept[left_new_index, :] = merged_column
    A_kept[left_new_index, :] = merged_row
    A_kept[:, left_new_index] = merged_col
    A_kept[left_new_index, left_new_index] = 0.0
    return StructureState.from_binary_A(A=A_kept.detach(), B=B_kept.detach(), embedding_radius=config.embedding_radius)


def _grow_state(state: StructureState, new_row: Tensor, config: StructureConfig) -> StructureState:
    grown = torch.cat([state.B, new_row.unsqueeze(1)], dim=1)
    return StructureState.from_positive_A(A=state.A.detach().clone(), B=grown.detach(), embedding_radius=config.embedding_radius)


def _prune_state(state: StructureState, prune_index: int, config: StructureConfig) -> StructureState:
    keep = [index for index in range(state.common_dim) if index != prune_index]
    return StructureState.from_positive_A(A=state.A.detach().clone(), B=state.B[:, keep].detach().clone(), embedding_radius=config.embedding_radius)


def _principal_direction(samples: Tensor) -> Tensor | None:
    if samples.shape[0] < 2:
        return None
    covariance = sample_covariance(samples)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    return eigenvectors[:, -1]


def _orthogonal_complement_principal_direction(model: SOMAModel, observations: Tensor, residuals: Tensor) -> Tensor | None:
    principal = _principal_direction(residuals)
    if principal is None:
        return None
    basis = _common_observation_basis(model, observations)
    if basis is None:
        return principal
    projected = principal - basis @ (basis.transpose(0, 1) @ principal)
    norm = projected.norm()
    if norm <= 0:
        return principal
    return projected / norm


def _weighted_principal_direction(samples: Tensor, weights: Tensor) -> Tensor | None:
    if torch.allclose(weights.sum(), weights.new_tensor(0.0)):
        return None
    normalized = weights / weights.sum().clamp_min(1e-8)
    centered = samples - (normalized.unsqueeze(1) * samples).sum(dim=0, keepdim=True)
    covariance = (centered * normalized.unsqueeze(1)).transpose(0, 1) @ centered
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    return eigenvectors[:, -1]


def _merge_direction(samples: Tensor, weights_left: Tensor, weights_right: Tensor) -> Tensor | None:
    if weights_left.sum() <= 0 or weights_right.sum() <= 0:
        return None
    mean_left = (weights_left.unsqueeze(1) * samples).sum(dim=0) / weights_left.sum().clamp_min(1e-8)
    mean_right = (weights_right.unsqueeze(1) * samples).sum(dim=0) / weights_right.sum().clamp_min(1e-8)
    direction = mean_left - mean_right
    norm = direction.norm()
    if norm <= 0:
        return None
    return direction / norm


def _weighted_mean(samples: Tensor, weights: Tensor, fallback: Tensor) -> Tensor:
    total = weights.sum()
    if total <= 0:
        return fallback.clone()
    return (weights.unsqueeze(1) * samples).sum(dim=0) / total.clamp_min(1e-8)


def _grow_row_from_direction(responsibilities: Tensor, residuals: Tensor, direction: Tensor, nodes: int) -> Tensor:
    projection = residuals @ direction
    weighted = responsibilities * projection.unsqueeze(1)
    row = weighted.sum(dim=0) / responsibilities.sum(dim=0).clamp_min(1e-8)
    if row.numel() != nodes:
        raise RuntimeError("Grow-row construction produced an unexpected number of nodes.")
    return row


def _project_observation_direction_to_common(model: SOMAModel, observations: Tensor, direction: Tensor) -> Tensor:
    subset = observations[: min(4, observations.shape[0])].detach()
    rows: list[Tensor] = []
    for sample in subset:
        sample = sample.unsqueeze(0).requires_grad_(True)
        _, common_mean, _, _, _ = model.encoder(sample)
        for component in common_mean.squeeze(0):
            grads = torch.autograd.grad(component, sample, retain_graph=True)[0]
            rows.append(grads.reshape(-1))
    if not rows:
        return torch.zeros(model.common_dim, device=observations.device)
    jacobian = torch.stack(rows, dim=0).reshape(subset.shape[0], model.common_dim, -1).mean(dim=0)
    latent_direction = jacobian @ direction
    return latent_direction / latent_direction.norm().clamp_min(1e-8)


def _common_observation_basis(model: SOMAModel, observations: Tensor) -> Tensor | None:
    if model.common_dim == 0 or observations.shape[0] == 0:
        return None
    basis_vectors: list[Tensor] = []
    for common_index in range(model.common_dim):
        basis_vectors.append(_decoder_common_direction(model, observations, common_index))
    basis = torch.stack(basis_vectors, dim=1)
    orthonormal, _ = torch.linalg.qr(basis, mode="reduced")
    if orthonormal.numel() == 0:
        return None
    return orthonormal


def _decoder_common_direction(model: SOMAModel, observations: Tensor, common_index: int) -> Tensor:
    subset = observations[: min(4, observations.shape[0])].detach()
    directions: list[Tensor] = []
    for sample in subset:
        with torch.enable_grad():
            forward = model(sample.unsqueeze(0))
            common = forward.common_mean.detach().clone().requires_grad_(True)
            side = forward.side_mean.detach().clone()
            responsibilities = model.node_responsibilities(common)
            structure_readout = responsibilities @ model.structure.readout_table()
            if getattr(model.decoder, "readout_dim", 0):
                decoder_input = torch.cat([common, side, structure_readout], dim=-1)
            else:
                decoder_input = torch.cat([common, side], dim=-1)
            reconstruction = model.decoder(decoder_input).reshape(-1)
            column_entries = []
            for output_index in range(reconstruction.shape[0]):
                grad = torch.autograd.grad(reconstruction[output_index], common, retain_graph=True)[0]
                column_entries.append(grad[0, common_index])
            directions.append(torch.stack(column_entries))
    mean_direction = torch.stack(directions).mean(dim=0)
    return mean_direction / mean_direction.norm().clamp_min(1e-8)


def _truncated_inverse(covariance: Tensor, rank: int, epsilon: float) -> Tensor:
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    keep = min(rank, covariance.shape[0])
    values = eigenvalues[-keep:].clamp_min(epsilon)
    vectors = eigenvectors[:, -keep:]
    return vectors @ torch.diag(values.reciprocal()) @ vectors.transpose(0, 1)
