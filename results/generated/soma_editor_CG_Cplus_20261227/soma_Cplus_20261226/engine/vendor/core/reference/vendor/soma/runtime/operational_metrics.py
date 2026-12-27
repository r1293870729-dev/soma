from __future__ import annotations

from dataclasses import dataclass
import math
import random

import torch
from torch import Tensor


def flatten_batch(tensor: Tensor) -> Tensor:
    return tensor.reshape(tensor.shape[0], -1)


def sample_covariance(samples: Tensor, epsilon: float = 1e-8) -> Tensor:
    centered = samples - samples.mean(dim=0, keepdim=True)
    denom = max(samples.shape[0] - 1, 1)
    covariance = centered.transpose(0, 1) @ centered / denom
    eye = torch.eye(covariance.shape[0], device=samples.device, dtype=samples.dtype)
    return covariance + epsilon * eye


def residual_anisotropy(samples: Tensor, epsilon: float = 1e-6) -> Tensor:
    covariance = sample_covariance(samples, epsilon)
    eigenvalues = torch.linalg.eigvalsh(covariance)
    return eigenvalues.max() / eigenvalues.min().clamp_min(epsilon)


def residual_participation_ratio(samples: Tensor, epsilon: float = 1e-6) -> Tensor:
    covariance = sample_covariance(samples, epsilon)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(epsilon)
    return eigenvalues.sum().pow(2) / eigenvalues.pow(2).sum().clamp_min(epsilon)


def residual_pca_concentration(samples: Tensor, topk_ratio: float = 0.25, epsilon: float = 1e-6) -> Tensor:
    covariance = sample_covariance(samples, epsilon)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(epsilon)
    k = max(int(round(eigenvalues.numel() * topk_ratio)), 1)
    return eigenvalues[-k:].sum() / eigenvalues.sum().clamp_min(epsilon)


def trigger_statistic(samples: Tensor, mode: str = "condition_number", epsilon: float = 1e-6) -> Tensor:
    if mode == "condition_number":
        return residual_anisotropy(samples, epsilon)
    if mode == "inverse_participation_ratio":
        return 1.0 / residual_participation_ratio(samples, epsilon)
    if mode == "pca_concentration":
        return residual_pca_concentration(samples, epsilon=epsilon)
    raise ValueError(f"Unsupported trigger statistic mode: {mode}")


def structural_distance(
    previous_nodes: int,
    current_nodes: int,
    previous_edges: int,
    current_edges: int,
    previous_common_dim: int,
    current_common_dim: int,
    node_weight: float,
    edge_weight: float,
    dim_weight: float,
) -> float:
    return (
        node_weight * abs(current_nodes - previous_nodes)
        + edge_weight * abs(current_edges - previous_edges)
        + dim_weight * abs(current_common_dim - previous_common_dim)
    )


@dataclass
class CumulativeAdaptationCost:
    parameter_path: float = 0.0
    topology_cost: float = 0.0
    gamma: float = 1.0

    @property
    def total(self) -> float:
        return self.parameter_path + self.gamma * self.topology_cost


@dataclass
class EditBoundaryAlignment:
    # Number of accepted structural edits observed in this run.
    accepted_edits: int
    # Number of externally known controlled-stream boundaries available for offline evaluation.
    boundary_count: int
    # Number of accepted edits that can be one-to-one matched to a boundary inside the TAEF tolerance.
    matched_edits: int
    # Fraction from Eq. 7.1: |Match_Delta(E_acc, B)| / |E_acc|, or 0 when no edit was accepted.
    taef: float
    # Fraction of true boundaries covered by at least one accepted edit inside the tolerance window.
    boundary_hit_rate: float
    # One for a no-edit run and zero otherwise, so no-edit seeds stay visible in aggregate reports.
    no_edit_fraction: float
    # Mean signed delay edit_step - boundary_step over matched pairs; positive means edit after boundary.
    mean_signed_delay: float | None
    # Mean absolute delay over matched pairs, measuring temporal tightness independent of sign.
    mean_abs_delay: float | None
    # Monte Carlo opportunity mean E0 from drawing |E_acc| eligible endpoints without replacement.
    opportunity_mean: float
    # Opportunity-corrected enrichment CE = (TAEF_obs - E0) / (1 - E0), undefined when E0 is one.
    opportunity_corrected_enrichment: float | None
    # The tolerance Delta_TAEF in training-step units used by the one-to-one matching.
    tolerance_steps: int
    # Number of eligible check endpoints used as the null sampling population.
    eligible_count: int


def compute_edit_boundary_alignment(
    accepted_steps: list[int],
    boundary_steps: list[int],
    eligible_steps: list[int],
    tolerance_steps: int,
    null_samples: int = 1000,
    seed: int = 0,
) -> EditBoundaryAlignment:
    # Deduplicate and sort accepted edit times so repeated log rows cannot inflate TAEF.
    accepted = sorted({int(step) for step in accepted_steps})
    # Deduplicate and sort true boundaries; in controlled streams these are fixed offline labels.
    boundaries = sorted({int(step) for step in boundary_steps})
    # Deduplicate and sort eligible endpoints; the random null may sample only from actual opportunities.
    eligible = sorted({int(step) for step in eligible_steps})
    # Clamp the tolerance to a non-negative integer because negative windows have no physical meaning.
    tolerance = max(0, int(tolerance_steps))
    # Match observed edits to boundaries with the maximum number of tolerance-valid one-to-one pairs.
    observed_pairs = _match_steps_within_tolerance(accepted, boundaries, tolerance)
    # Count accepted edits once for Eq. 7.1's denominator.
    accepted_count = len(accepted)
    # Count external boundaries once for boundary coverage.
    boundary_count = len(boundaries)
    # Count one-to-one matched observed pairs.
    matched_count = len(observed_pairs)
    # Implement Eq. 7.1 exactly: no accepted edit gives TAEF zero instead of an undefined ratio.
    taef = float(matched_count / accepted_count) if accepted_count > 0 else 0.0
    # Boundary hit rate uses the boundary side as denominator, complementing TAEF's edit-side denominator.
    boundary_hit_rate = float(matched_count / boundary_count) if boundary_count > 0 else 0.0
    # No-edit fraction keeps silent runs visible when aggregating over seeds/generators.
    no_edit_fraction = 1.0 if accepted_count == 0 else 0.0
    # Signed delays are edit minus boundary; the helper stores pairs as (edit_step, boundary_step).
    signed_delays = [float(edit_step - boundary_step) for edit_step, boundary_step in observed_pairs]
    # Mean signed delay is absent when there are no matched edit-boundary pairs.
    mean_signed_delay = float(sum(signed_delays) / len(signed_delays)) if signed_delays else None
    # Mean absolute delay is likewise absent when no match exists.
    mean_abs_delay = float(sum(abs(delay) for delay in signed_delays) / len(signed_delays)) if signed_delays else None
    # Estimate E0 only when there are accepted edits and enough eligible opportunities to sample from.
    opportunity_mean = _estimate_opportunity_taef(
        accepted_count=accepted_count,
        boundaries=boundaries,
        eligible=eligible,
        tolerance=tolerance,
        null_samples=int(null_samples),
        seed=int(seed),
    )
    # CE is undefined when the opportunity process already reaches TAEF one.
    ce = None if math.isclose(opportunity_mean, 1.0) else float((taef - opportunity_mean) / max(1e-12, 1.0 - opportunity_mean))
    # Return one structured object so CSV/report code cannot silently mix denominators.
    return EditBoundaryAlignment(
        accepted_edits=accepted_count,
        boundary_count=boundary_count,
        matched_edits=matched_count,
        taef=taef,
        boundary_hit_rate=boundary_hit_rate,
        no_edit_fraction=no_edit_fraction,
        mean_signed_delay=mean_signed_delay,
        mean_abs_delay=mean_abs_delay,
        opportunity_mean=opportunity_mean,
        opportunity_corrected_enrichment=ce,
        tolerance_steps=tolerance,
        eligible_count=len(eligible),
    )


def _match_steps_within_tolerance(edit_steps: list[int], boundary_steps: list[int], tolerance: int) -> list[tuple[int, int]]:
    # Build every tolerance-valid edge in the edit-boundary bipartite graph.
    candidate_pairs = [
        (abs(int(edit_step) - int(boundary_step)), int(edit_step), int(boundary_step))
        for edit_step in edit_steps
        for boundary_step in boundary_steps
        if abs(int(edit_step) - int(boundary_step)) <= tolerance
    ]
    # Sorting by absolute delay gives the minimum-total-delay greedy solution for the tiny controlled graphs.
    candidate_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    # Track edits already consumed by a previous one-to-one match.
    used_edits: set[int] = set()
    # Track boundaries already consumed by a previous one-to-one match.
    used_boundaries: set[int] = set()
    # Store accepted one-to-one pairs as (edit_step, boundary_step).
    matches: list[tuple[int, int]] = []
    # Walk from shortest to longest delay, keeping only pairs whose two endpoints are both unused.
    for _, edit_step, boundary_step in candidate_pairs:
        # Skip this candidate if the edit or the boundary has already been matched.
        if edit_step in used_edits or boundary_step in used_boundaries:
            continue
        # Reserve this edit endpoint for the current match.
        used_edits.add(edit_step)
        # Reserve this boundary endpoint for the current match.
        used_boundaries.add(boundary_step)
        # Record the pair for delay statistics.
        matches.append((edit_step, boundary_step))
    # Return the maximum-cardinality greedy match used by the TAEF computation.
    return matches


def _estimate_opportunity_taef(
    accepted_count: int,
    boundaries: list[int],
    eligible: list[int],
    tolerance: int,
    null_samples: int,
    seed: int,
) -> float:
    # With no accepted edits, the null TAEF is defined as zero to match Eq. 7.1's no-edit branch.
    if accepted_count <= 0:
        return 0.0
    # With no eligible opportunities, the null process cannot match anything.
    if not eligible:
        return 0.0
    # The null draws the same number of edit opportunities, capped by available eligible endpoints.
    draw_count = min(int(accepted_count), len(eligible))
    # Use Python's isolated RNG so this offline metric never perturbs PyTorch training randomness.
    rng = random.Random(int(seed))
    # Use at least one Monte Carlo draw when a null estimate is requested.
    samples = max(1, int(null_samples))
    # Accumulate null TAEF values across repeated without-replacement schedules.
    total = 0.0
    # Repeat the frozen-null thought experiment enough times for a stable opportunity mean.
    for _ in range(samples):
        # Draw eligible endpoints without replacement, matching the document's opportunity correction rule.
        sampled = rng.sample(eligible, draw_count)
        # Compute the same edit-side TAEF denominator for the sampled pseudo-edits.
        total += len(_match_steps_within_tolerance(sampled, boundaries, tolerance)) / float(draw_count)
    # Return E0, the opportunity-level expected TAEF for this eligible domain and edit count.
    return float(total / samples)
