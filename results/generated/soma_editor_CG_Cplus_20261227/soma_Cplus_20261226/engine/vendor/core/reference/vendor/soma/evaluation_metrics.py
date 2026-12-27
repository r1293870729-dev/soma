from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mutual_info_score
from torch import Tensor

from .topology.transforms import SymmetryTransform


def common_subspace_invariance(model, observation: Tensor, transforms: list[SymmetryTransform], epsilon: float = 1e-8) -> Tensor:
    if not transforms:
        return observation.new_tensor(1.0)
    base = model(observation).common_mean
    scores: list[Tensor] = []
    for transform in transforms:
        shifted = model(transform.apply(observation)).common_mean
        numerator = (shifted - base).pow(2).sum(dim=-1)
        denominator = base.pow(2).sum(dim=-1) + epsilon
        scores.append(1.0 - numerator / denominator)
    return torch.stack(scores).mean()


def side_equivariance_consistency(model, observation: Tensor, transforms: list[SymmetryTransform], epsilon: float = 1e-8) -> Tensor:
    if not transforms:
        return observation.new_tensor(1.0)
    base = model(observation).side_mean
    scores: list[Tensor] = []
    for transform in transforms:
        shifted = model(transform.apply(observation)).side_mean
        expected = base @ transform.representation.transpose(0, 1)
        numerator = (shifted - expected).pow(2).sum(dim=-1)
        denominator = expected.pow(2).sum(dim=-1) + epsilon
        scores.append(1.0 - numerator / denominator)
    return torch.stack(scores).mean()


def beneficial_edit_yield(successful_events: int, total_events: int) -> float:
    if total_events == 0:
        return 0.0
    return successful_events / total_events


def few_shot_auc(shots: np.ndarray | list[int], scores: np.ndarray | list[float], normalize: bool = False) -> float:
    shots_arr = np.asarray(shots, dtype=float)
    scores_arr = np.asarray(scores, dtype=float)
    order = np.argsort(shots_arr)
    auc = float(np.trapz(scores_arr[order], shots_arr[order]))
    if normalize and len(shots_arr) > 1:
        width = shots_arr[order][-1] - shots_arr[order][0]
        if width > 0:
            auc /= width
    return auc


def linear_probe_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    c_value: float = 1.0,
    max_iter: int = 1000,
    seed: int = 0,
) -> float:
    clf = LogisticRegression(C=c_value, max_iter=max_iter, random_state=seed, n_jobs=None)
    clf.fit(train_features, train_labels)
    predictions = clf.predict(test_features)
    return float(accuracy_score(test_labels, predictions))


def mig_score(latents: np.ndarray, factors: np.ndarray, bins: int = 20) -> float:
    latents = np.asarray(latents)
    factors = np.asarray(factors)
    discretized_latents = np.stack([_discretize(latents[:, i], bins) for i in range(latents.shape[1])], axis=1)
    discretized_factors = np.stack([_discretize(factors[:, j], bins) for j in range(factors.shape[1])], axis=1)
    mig_terms = []
    for factor_index in range(discretized_factors.shape[1]):
        mi_values = [mutual_info_score(discretized_latents[:, latent_index], discretized_factors[:, factor_index]) for latent_index in range(discretized_latents.shape[1])]
        mi_values = np.sort(np.asarray(mi_values))[::-1]
        entropy = _discrete_entropy(discretized_factors[:, factor_index])
        if entropy <= 0:
            continue
        top = mi_values[0]
        second = mi_values[1] if mi_values.shape[0] > 1 else 0.0
        mig_terms.append((top - second) / entropy)
    if not mig_terms:
        return 0.0
    return float(np.mean(mig_terms))


def dci_scores(
    train_latents: np.ndarray,
    train_factors: np.ndarray,
    test_latents: np.ndarray,
    test_factors: np.ndarray,
    n_estimators: int = 200,
    random_state: int = 0,
) -> dict[str, float]:
    train_latents = np.asarray(train_latents)
    train_factors = np.asarray(train_factors)
    test_latents = np.asarray(test_latents)
    test_factors = np.asarray(test_factors)

    importance_matrix = np.zeros((train_latents.shape[1], train_factors.shape[1]), dtype=float)
    informativeness_terms: list[float] = []
    for factor_index in range(train_factors.shape[1]):
        model = GradientBoostingClassifier(n_estimators=n_estimators, random_state=random_state)
        model.fit(train_latents, train_factors[:, factor_index])
        predictions = model.predict(test_latents)
        informativeness_terms.append(float(accuracy_score(test_factors[:, factor_index], predictions)))
        importance_matrix[:, factor_index] = np.abs(model.feature_importances_)

    disentanglement = _weighted_entropy_complement(importance_matrix, axis=1)
    completeness = _weighted_entropy_complement(importance_matrix, axis=0)
    informativeness = float(np.mean(informativeness_terms)) if informativeness_terms else 0.0
    return {
        "disentanglement": disentanglement,
        "completeness": completeness,
        "informativeness": informativeness,
    }


def normalized_cac(raw_cac: float, baseline_cac: float, epsilon: float = 1e-8) -> float:
    return float(raw_cac / max(baseline_cac, epsilon))


def _discretize(values: np.ndarray, bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return np.zeros_like(values, dtype=int)
    value_min = float(finite_values.min())
    value_max = float(finite_values.max())
    if not np.isfinite(value_min) or not np.isfinite(value_max) or np.isclose(value_min, value_max):
        return np.zeros_like(values, dtype=int)
    try:
        edges = np.histogram_bin_edges(finite_values, bins=bins)
    except ValueError:
        return np.zeros_like(values, dtype=int)
    if edges.size < 2 or not np.all(np.isfinite(edges)) or np.isclose(edges[0], edges[-1]):
        return np.zeros_like(values, dtype=int)
    discretized = np.zeros_like(values, dtype=int)
    finite_mask = np.isfinite(values)
    discretized[finite_mask] = np.digitize(values[finite_mask], edges[1:-1], right=False)
    return discretized


def _discrete_entropy(values: np.ndarray) -> float:
    counts = np.bincount(values.astype(int))
    probs = counts[counts > 0] / counts.sum()
    return float(-(probs * np.log(probs + 1e-12)).sum())


def _weighted_entropy_complement(matrix: np.ndarray, axis: int) -> float:
    if matrix.size == 0 or np.allclose(matrix.sum(), 0.0):
        return 0.0
    scores = []
    weights = []
    slices = matrix if axis == 1 else matrix.T
    for vector in slices:
        total = vector.sum()
        if total <= 0:
            continue
        distribution = vector / total
        entropy = -(distribution[distribution > 0] * np.log(distribution[distribution > 0])).sum()
        normalizer = math.log(len(distribution)) if len(distribution) > 1 else 1.0
        scores.append(1.0 - entropy / normalizer if normalizer > 0 else 0.0)
        weights.append(total)
    if not scores:
        return 0.0
    weights_arr = np.asarray(weights, dtype=float)
    return float(np.average(np.asarray(scores, dtype=float), weights=weights_arr))
