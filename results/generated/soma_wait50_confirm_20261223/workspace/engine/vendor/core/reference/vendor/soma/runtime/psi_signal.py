from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class PsiLog:
    lambda_max: float
    psi: float
    threshold: float
    trace_baseline: float
    feature_dim: int
    baseline_ready: bool
    window_ready: bool
    spike_rank: int
    spectral_readout: str = "edge"


class ResidualFeatureProjector:
    """Fixed residual readout h(epsilon) used before the Psi spectrum."""

    def __init__(self, feature_dim: int | None, seed: int = 0) -> None:
        self.feature_dim = feature_dim
        self.seed = int(seed)
        self._matrix: Tensor | None = None
        self._input_dim: int | None = None

    def __call__(self, residual: Tensor) -> Tensor:
        flat = residual.flatten(start_dim=1).float()
        input_dim = int(flat.shape[1])
        if self.feature_dim is None or int(self.feature_dim) >= input_dim:
            return flat
        matrix = self._get_matrix(input_dim, flat.device, flat.dtype)
        return flat @ matrix

    def _get_matrix(self, input_dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if self._matrix is not None and self._input_dim == input_dim and self._matrix.device == device:
            return self._matrix
        seed = self.seed + input_dim * 1009 + int(self.feature_dim or 0)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        matrix = torch.randn(input_dim, int(self.feature_dim), generator=generator)
        matrix = matrix / math.sqrt(float(self.feature_dim))
        self._matrix = matrix.to(device=device, dtype=dtype)
        self._input_dim = input_dim
        return self._matrix


class PrecisionWeightedPsiSignal:
    """Xi-B/Psi readout: spectrum of precision-weighted residual windows.

    The training model never optimizes this value here.  It is a diagnostic
    gate for SOMA's Stage-II structural edit trigger.
    """

    def __init__(
        self,
        feature_dim: int,
        window_samples: int,
        gamma: float,
        alpha: float,
        threshold_mode: str = "mp_edge",
        spectral_readout: str = "edge",
        tau_null: float = 0.0,
        epsilon: float = 1e-6,
        baseline_warmup_batches: int = 20,
    ) -> None:
        if threshold_mode not in {"mp_edge", "empirical"}:
            raise ValueError(f"Unsupported psi threshold_mode: {threshold_mode}")
        if spectral_readout not in {"edge", "mass", "gap"}:
            raise ValueError(f"Unsupported psi spectral_readout: {spectral_readout}")
        self.feature_dim = int(feature_dim)
        self.window_samples = max(2, int(window_samples))
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.threshold_mode = threshold_mode
        self.spectral_readout = spectral_readout
        self.tau_null = float(tau_null)
        self.epsilon = float(epsilon)
        self.baseline_warmup_batches = max(1, int(baseline_warmup_batches))
        self.mu: Tensor | None = None
        self.cov: Tensor | None = None
        self._window: deque[Tensor] = deque(maxlen=self.window_samples)
        self._warmup_features: list[Tensor] = []

    def reset_window(self) -> None:
        self._window.clear()

    def baseline_ready(self) -> bool:
        return self.mu is not None and self.cov is not None

    def readout_ready(self) -> bool:
        return self.baseline_ready() and len(self._window) >= self.window_samples

    def update_baseline(self, features: Tensor) -> None:
        detached = features.detach()
        if self.mu is None or self.cov is None:
            self._warmup_features.append(detached)
            if len(self._warmup_features) >= self.baseline_warmup_batches:
                self._initialize(torch.cat(self._warmup_features, dim=0))
            return
        batch_mu = detached.mean(dim=0)
        new_mu = (1.0 - self.gamma) * self.mu + self.gamma * batch_mu
        centered = detached - new_mu
        batch_cov = centered.transpose(0, 1) @ centered / float(max(1, centered.shape[0] - 1))
        self.mu = new_mu
        self.cov = (1.0 - self.gamma) * self.cov + self.gamma * batch_cov

    def update_window(self, features: Tensor) -> None:
        if self.mu is None or self.cov is None:
            return
        invsqrt = self._inverse_sqrt_cov(features.device, features.dtype).detach()
        eta = (features.detach() - self.mu.detach()) @ invsqrt.transpose(0, 1)
        for row in eta.cpu():
            self._window.append(row)

    def signal(self, features: Tensor) -> tuple[Tensor, PsiLog]:
        if self.mu is None or self.cov is None or len(self._window) < self.window_samples:
            return self._zero_signal(features)
        stacked = torch.stack(list(self._window), dim=0).to(device=features.device, dtype=features.dtype)
        centered = stacked - stacked.mean(dim=0, keepdim=True)
        cov = centered.transpose(0, 1) @ centered / float(max(1, centered.shape[0] - 1))
        trace = torch.trace(cov).clamp_min(self.epsilon)
        cov = cov * (float(cov.shape[0]) / trace)
        eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        lambda_max = eigenvalues.max()
        threshold = self.threshold(features.device, features.dtype)
        psi = self._spectral_readout(eigenvalues, threshold)
        return psi, PsiLog(
            lambda_max=float(lambda_max.detach().item()),
            psi=float(psi.detach().item()),
            threshold=float(threshold.detach().item()),
            trace_baseline=float(torch.trace(self.cov.detach()).item()),
            feature_dim=int(self.feature_dim),
            baseline_ready=True,
            window_ready=True,
            spike_rank=int((eigenvalues.detach() > threshold.detach()).sum().item()),
            spectral_readout=self.spectral_readout,
        )

    def mp_edge(self) -> float:
        aspect = float(self.feature_dim) / float(max(2, self.window_samples - 1))
        return float((1.0 + math.sqrt(aspect)) ** 2)

    def threshold(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        value = self.mp_edge() if self.threshold_mode == "mp_edge" else self.tau_null
        return torch.tensor(value, device=device, dtype=dtype)

    def _initialize(self, features: Tensor) -> None:
        dim = int(features.shape[1])
        self.feature_dim = dim
        self.mu = features.detach().mean(dim=0)
        centered = features.detach() - self.mu
        self.cov = centered.transpose(0, 1) @ centered / float(max(1, centered.shape[0] - 1))
        self.cov = self.cov + self.epsilon * torch.eye(dim, device=features.device, dtype=features.dtype)
        self._warmup_features.clear()

    def _zero_signal(self, features: Tensor) -> tuple[Tensor, PsiLog]:
        threshold = self.mp_edge() if self.threshold_mode == "mp_edge" else self.tau_null
        trace_baseline = float(torch.trace(self.cov.detach()).item()) if self.cov is not None else 0.0
        return features.new_tensor(0.0), PsiLog(
            lambda_max=0.0,
            psi=0.0,
            threshold=threshold,
            trace_baseline=trace_baseline,
            feature_dim=int(features.shape[1]),
            baseline_ready=self.baseline_ready(),
            window_ready=len(self._window) >= self.window_samples,
            spike_rank=0,
            spectral_readout=self.spectral_readout,
        )

    def _spectral_readout(self, eigenvalues: Tensor, threshold: Tensor) -> Tensor:
        lambda_1 = eigenvalues[-1]
        edge = threshold.clamp_min(self.epsilon)
        if self.spectral_readout == "edge":
            return torch.relu(lambda_1 / edge - 1.0)
        if self.spectral_readout == "mass":
            return torch.relu(eigenvalues / edge - 1.0).sum()
        lambda_2_or_edge = edge
        if eigenvalues.numel() >= 2:
            lambda_2_or_edge = torch.maximum(eigenvalues[-2], edge)
        return torch.relu((lambda_1 - lambda_2_or_edge) / edge)

    def _regularized_cov(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        assert self.cov is not None
        cov = self.cov.to(device=device, dtype=dtype)
        dim = int(cov.shape[0])
        avg_scale = torch.trace(cov).clamp_min(self.epsilon) / float(dim)
        eye = torch.eye(dim, device=device, dtype=dtype)
        return cov + self.alpha * avg_scale * eye + self.epsilon * eye

    def _inverse_sqrt_cov(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        cov_reg = self._regularized_cov(device, dtype)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_reg)
        invsqrt_values = eigenvalues.clamp_min(self.epsilon).rsqrt()
        return (eigenvectors * invsqrt_values.unsqueeze(0)) @ eigenvectors.transpose(0, 1)
