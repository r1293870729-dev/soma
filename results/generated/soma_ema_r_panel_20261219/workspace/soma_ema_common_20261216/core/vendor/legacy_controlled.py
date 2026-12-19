import math
import torch
from torch import Tensor
from torch.utils.data import Dataset
PHASES=("s1","t2","local_split")

class ControlledPhaseDataset(Dataset[dict[str, Tensor]]):
    """Three-stage controlled stream used by the Xi-B/Psi experiments."""

    def __init__(
        self,
        phase: str,
        embedding: Tensor,
        size: int,
        noise_std: float,
        seed: int,
        factor_bins: int,
        split_offset: float,
        local_probability: float,
    ) -> None:
        if phase not in PHASES:
            raise ValueError(f"Unknown controlled phase: {phase}")
        self.phase = phase
        self.embedding = embedding.float()
        self.size = int(size)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.factor_bins = int(factor_bins)
        self.split_offset = float(split_offset)
        self.local_probability = float(local_probability)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        generator = torch.Generator(device="cpu").manual_seed(self.seed * 1_000_003 + int(index))
        theta = 2.0 * math.pi * torch.rand((), generator=generator)
        phi = 2.0 * math.pi * torch.rand((), generator=generator)
        coord = torch.zeros(self.embedding.shape[1])
        theta_bin = _bin_angle(theta, self.factor_bins)
        phi_bin = 0
        split_bin = 0
        stage_id = PHASES.index(self.phase)

        coord[0] = torch.cos(theta)
        coord[1] = torch.sin(theta)
        if self.phase in {"t2", "local_split"}:
            coord[2] = torch.cos(phi)
            coord[3] = torch.sin(phi)
            phi_bin = 1 + _bin_angle(phi, self.factor_bins)

        if self.phase == "local_split" and torch.rand((), generator=generator).item() < self.local_probability:
            split_class = int(torch.clamp(torch.floor(phi / (2.0 * math.pi) * 4), 0, 3).item())
            split_bin = 1 + split_class
            centers = torch.eye(4, dtype=coord.dtype)
            jitter = 0.1 * (2.0 * torch.rand(4, generator=generator) - 1.0)
            coord[4:8] = self.split_offset * (centers[split_class] + jitter)

        observed = self.embedding @ coord
        if self.noise_std > 0.0:
            observed = observed + self.noise_std * torch.randn(observed.shape, generator=generator)
        image = observed.float().reshape(1, 8, 8).contiguous()
        factor_classes = torch.tensor([theta_bin, phi_bin, split_bin, stage_id], dtype=torch.long)
        factor_values = torch.tensor([float(theta), float(phi), float(split_bin), float(stage_id)], dtype=torch.float32)
        return {
            "image": image,
            "factor_classes": factor_classes,
            "factor_values": factor_values,
            "true_intrinsic_dim": torch.tensor(1 if self.phase == "s1" else 2, dtype=torch.long),
        }

def _make_orthogonal_embedding(observation_dim: int, intrinsic_dim: int, seed: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    matrix = torch.randn(observation_dim, intrinsic_dim, generator=generator)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q.float()

def _bin_angle(angle: Tensor, bins: int) -> int:
    return int(torch.clamp(torch.floor(angle / (2.0 * math.pi) * bins), 0, bins - 1).item())
