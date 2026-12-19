from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset

from ..random import numpy_rng, torch_generator


@dataclass(slots=True)
class ControlledManifoldConfig:
    name: str
    sample_count: int = 4096
    image_size: int = 64
    channels: int = 1
    noise_std: float = 0.05
    split: tuple[float, float, float] = (0.7, 0.15, 0.15)
    batch_size: int = 64
    seed: int = 0
    num_workers: int = 0
    pin_memory: bool = False


class ControlledManifoldDataset(Dataset[dict[str, Tensor]]):
    """Synthetic ring/torus/sphere observations with known generative factors."""

    def __init__(self, config: ControlledManifoldConfig) -> None:
        self.config = config
        factors, classes, intrinsic_dim, clean_points = _sample_manifold(config)
        self.images = _orthogonal_observations(clean_points, config)
        self.factor_values = torch.as_tensor(factors, dtype=torch.float32)
        self.factor_classes = torch.as_tensor(classes, dtype=torch.long)
        self.true_intrinsic_dim = intrinsic_dim

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "image": self.images[index],
            "factor_values": self.factor_values[index],
            "factor_classes": self.factor_classes[index],
            "true_intrinsic_dim": torch.tensor(self.true_intrinsic_dim, dtype=torch.long),
        }


def build_controlled_manifold_loaders(config: ControlledManifoldConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    dataset = ControlledManifoldDataset(config)
    train_indices, val_indices, test_indices = _split_indices(len(dataset), config.split, config.seed)
    generator = torch_generator(config.seed, "controlled", config.name, "loader")
    train = DataLoader(
        Subset(dataset, train_indices),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    val = DataLoader(
        Subset(dataset, val_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    test = DataLoader(
        Subset(dataset, test_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return train, val, test


def _sample_manifold(config: ControlledManifoldConfig) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    rng = numpy_rng(config.seed, "controlled", config.name, "factors")
    n = config.sample_count
    if config.name == "ring":
        theta = rng.uniform(0.0, 2.0 * pi, size=(n, 1))
        classes = np.floor(theta / (2.0 * pi) * 40).astype(np.int64)
        points = np.concatenate([np.cos(theta), np.sin(theta)], axis=1)
        return theta.astype(np.float32), classes, 1, points.astype(np.float32)
    if config.name == "torus":
        factors = rng.uniform(0.0, 2.0 * pi, size=(n, 2))
        classes = np.floor(factors / (2.0 * pi) * 32).astype(np.int64)
        theta = factors[:, 0:1]
        phi = factors[:, 1:2]
        points = np.concatenate([np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)], axis=1)
        return factors.astype(np.float32), classes, 2, points.astype(np.float32)
    if config.name == "sphere":
        azimuth = rng.uniform(0.0, 2.0 * pi, size=(n, 1))
        z = rng.uniform(-1.0, 1.0, size=(n, 1))
        elevation = np.arccos(z)
        factors = np.concatenate([azimuth, elevation], axis=1)
        az_class = np.floor(azimuth / (2.0 * pi) * 32)
        el_class = np.floor(elevation / pi * 16)
        classes = np.concatenate([az_class, el_class], axis=1).astype(np.int64)
        radius = np.sqrt(np.clip(1.0 - z**2, a_min=0.0, a_max=None))
        points = np.concatenate([radius * np.cos(azimuth), radius * np.sin(azimuth), z], axis=1)
        return factors.astype(np.float32), classes, 2, points.astype(np.float32)
    raise ValueError(f"Unsupported controlled manifold: {config.name}")


def _orthogonal_observations(clean_points: np.ndarray, config: ControlledManifoldConfig) -> Tensor:
    rng = numpy_rng(config.seed, "controlled", config.name, "embedding_noise")
    observation_dim = config.channels * config.image_size * config.image_size
    if clean_points.shape[1] > observation_dim:
        raise ValueError("Observation dimension must be at least the clean manifold embedding dimension.")
    random_matrix = rng.normal(size=(observation_dim, clean_points.shape[1])).astype(np.float32)
    orthogonal_basis, _ = np.linalg.qr(random_matrix, mode="reduced")
    observations = clean_points @ orthogonal_basis.T
    if config.noise_std > 0.0:
        observations = observations + rng.normal(scale=config.noise_std, size=observations.shape).astype(np.float32)
    tensor = torch.as_tensor(observations, dtype=torch.float32)
    return tensor.reshape(config.sample_count, config.channels, config.image_size, config.image_size).contiguous()


def _split_indices(total: int, split: tuple[float, float, float], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isclose(sum(split), 1.0):
        raise ValueError("Controlled manifold split ratios must sum to 1.")
    rng = numpy_rng(seed, "controlled", "split")
    indices = rng.permutation(total)
    train_end = int(total * split[0])
    val_end = train_end + int(total * split[1])
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]
