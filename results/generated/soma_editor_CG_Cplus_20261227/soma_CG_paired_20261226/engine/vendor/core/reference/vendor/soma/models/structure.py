from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ..config import StructureConfig


@dataclass
class StructureState:
    W_A: Tensor
    B: Tensor

    @property
    def K(self) -> int:
        return int(self.W_A.shape[0])

    @property
    def common_dim(self) -> int:
        return int(self.B.shape[1])

    @property
    def device(self) -> torch.device:
        return self.W_A.device

    @property
    def A(self) -> Tensor:
        adjacency = (self.W_A > 0.5).to(dtype=self.W_A.dtype)
        adjacency = torch.maximum(adjacency, adjacency.transpose(0, 1))
        adjacency = adjacency.clone()
        adjacency.fill_diagonal_(0.0)
        return adjacency

    def clone(self) -> "StructureState":
        return StructureState(W_A=self.W_A.clone(), B=self.B.clone())

    def apply(self, fn) -> "StructureState":
        return StructureState(W_A=fn(self.W_A), B=fn(self.B))

    def to(self, device: torch.device | str) -> "StructureState":
        return StructureState(W_A=self.W_A.to(device), B=self.B.to(device))

    def asym(self) -> Tensor:
        return self.A

    def effective_edge_count(self, threshold: float) -> Tensor:
        mask = torch.triu(self.asym() > threshold, diagonal=1)
        mask.fill_diagonal_(False)
        return mask.sum().to(dtype=self.W_A.dtype)

    def complexity(self, config: StructureConfig) -> Tensor:
        return (
            config.node_complexity_weight * self.W_A.new_tensor(float(self.K))
            + config.edge_complexity_weight * self.effective_edge_count(config.edge_threshold)
            + config.dim_complexity_weight * self.W_A.new_tensor(float(self.common_dim))
        )

    def centered_embeddings(self) -> Tensor:
        return self.B - self.B.mean(dim=0, keepdim=True)

    def normalized_adjacency(self) -> Tensor:
        adjacency_with_self = self.A + torch.eye(self.K, device=self.device, dtype=self.W_A.dtype)
        degree = adjacency_with_self.sum(dim=1).clamp_min(1e-8)
        inv_sqrt_degree = degree.rsqrt()
        return inv_sqrt_degree[:, None] * adjacency_with_self * inv_sqrt_degree[None, :]

    def neighbor_embeddings(self) -> Tensor:
        return self.normalized_adjacency() @ self.centered_embeddings()

    def readout_table(self) -> Tensor:
        return torch.cat([self.centered_embeddings(), self.neighbor_embeddings()], dim=1)

    @classmethod
    def minimal(cls, config: StructureConfig, device: torch.device | str = "cpu") -> "StructureState":
        A = torch.zeros(config.initial_nodes, config.initial_nodes, device=device)
        B = torch.randn(config.initial_nodes, config.initial_common_dim, device=device) * 0.05
        return cls.from_binary_A(A=A, B=B)

    @classmethod
    def from_positive_A(
        cls,
        A: Tensor,
        B: Tensor,
        positive_floor: float = 1e-6,
        embedding_radius: float | None = None,
    ) -> "StructureState":
        return cls.from_binary_A((A > positive_floor).to(dtype=A.dtype), B, embedding_radius=embedding_radius)

    @classmethod
    def from_binary_A(cls, A: Tensor, B: Tensor, embedding_radius: float | None = None) -> "StructureState":
        symmetric = torch.maximum(A, A.transpose(0, 1)).to(dtype=B.dtype, device=B.device)
        symmetric = symmetric.clone()
        symmetric.fill_diagonal_(0.0)
        canonical_B = B - B.mean(dim=0, keepdim=True)
        if embedding_radius is not None:
            row_norm = canonical_B.norm(dim=1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(float(embedding_radius) / row_norm, max=1.0)
            canonical_B = canonical_B * scale
        return cls(W_A=symmetric.detach(), B=canonical_B.detach())


def _inverse_softplus(tensor: Tensor) -> Tensor:
    return tensor + torch.log(-torch.expm1(-tensor))


def _positive_definite_stabilize(matrix: Tensor, epsilon: float) -> Tensor:
    symmetric = 0.5 * (matrix + matrix.transpose(-2, -1))
    symmetric = torch.nan_to_num(symmetric, nan=0.0, posinf=1e6, neginf=-1e6)
    dtype = symmetric.dtype
    symmetric64 = symmetric.to(torch.float64)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric64)
    scale = eigenvalues.abs().max().clamp_min(1.0)
    relative_floor = scale * symmetric.shape[-1] * torch.finfo(dtype).eps * 16.0
    floor = torch.maximum(
        symmetric64.new_tensor(float(epsilon)),
        relative_floor,
    )
    stabilized64 = (eigenvectors * eigenvalues.clamp_min(floor).unsqueeze(0)) @ eigenvectors.transpose(-2, -1)
    stabilized = stabilized64.to(dtype)
    stabilized = 0.5 * (stabilized + stabilized.transpose(-2, -1))
    eye = torch.eye(stabilized.shape[-1], device=stabilized.device, dtype=dtype)
    return stabilized + eye * floor.to(dtype)
