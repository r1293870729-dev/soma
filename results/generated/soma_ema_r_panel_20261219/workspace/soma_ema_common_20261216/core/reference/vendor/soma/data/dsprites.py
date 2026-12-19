from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..config import DataConfig


@dataclass(frozen=True)
class DspritesSubset:
    images: Tensor
    latents_values: Tensor | None
    latents_classes: Tensor | None
    metadata: dict[str, Any] | None

    def __len__(self) -> int:
        return int(self.images.shape[0])


class DspritesDataset(Dataset[Tensor | dict[str, Tensor]]):
    def __init__(self, subset: DspritesSubset, return_latents: bool = False) -> None:
        self.subset = subset
        self.return_latents = return_latents

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> Tensor | dict[str, Tensor]:
        image = self.subset.images[index]
        if not self.return_latents:
            return image
        sample: dict[str, Tensor] = {"image": image}
        if self.subset.latents_values is not None:
            sample["latents_values"] = self.subset.latents_values[index]
        if self.subset.latents_classes is not None:
            sample["latents_classes"] = self.subset.latents_classes[index]
        return sample


def load_dsprites_splits(config: DataConfig) -> tuple[DspritesDataset, DspritesDataset | None]:
    data_path = _require_dataset_path(config)
    fmt = _resolve_format(data_path, config.dataset_format)
    total_count = _dataset_size(data_path, fmt)
    train_count, val_count = _resolve_split_sizes(config, total_count)
    train_indices, val_indices = _sample_split_indices(total_count, train_count, val_count, seed=config.subset_seed)
    archive = _load_subset_archive(data_path, fmt, train_indices, val_indices)

    train_subset = DspritesSubset(
        images=_prepare_images(archive.train_images),
        latents_values=_prepare_tensor(archive.train_latents_values, dtype=torch.float32),
        latents_classes=_prepare_tensor(archive.train_latents_classes, dtype=torch.long),
        metadata=archive.metadata,
    )
    val_subset = None
    if archive.val_images is not None:
        val_subset = DspritesSubset(
            images=_prepare_images(archive.val_images),
            latents_values=_prepare_tensor(archive.val_latents_values, dtype=torch.float32),
            latents_classes=_prepare_tensor(archive.val_latents_classes, dtype=torch.long),
            metadata=archive.metadata,
        )
    train_dataset = DspritesDataset(train_subset, return_latents=config.return_latents)
    val_dataset = DspritesDataset(val_subset, return_latents=config.return_latents) if val_subset is not None else None
    return train_dataset, val_dataset


@dataclass(frozen=True)
class _ArchiveSubset:
    train_images: np.ndarray
    val_images: np.ndarray | None
    train_latents_values: np.ndarray | None
    val_latents_values: np.ndarray | None
    train_latents_classes: np.ndarray | None
    val_latents_classes: np.ndarray | None
    metadata: dict[str, Any] | None


def _require_dataset_path(config: DataConfig) -> Path:
    if config.dataset_path is None:
        raise ValueError("dSprites configuration requires data.dataset_path to point to the downloaded archive.")
    path = Path(config.dataset_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"dSprites archive not found: {path}")
    return path


def _resolve_format(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested.lower()
    suffixes = {suffix.lower() for suffix in path.suffixes}
    if ".npz" in suffixes:
        return "npz"
    if ".h5" in suffixes or ".hdf5" in suffixes:
        return "hdf5"
    raise ValueError(f"Unable to infer dSprites format from path: {path}")


def _dataset_size(path: Path, fmt: str) -> int:
    if fmt == "npz":
        with np.load(path, allow_pickle=True) as archive:
            if "latents_classes" in archive:
                return int(archive["latents_classes"].shape[0])
            return int(archive["imgs"].shape[0])
    if fmt == "hdf5":
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("Loading dSprites HDF5 archives requires h5py to be installed.") from exc
        with h5py.File(path, "r") as handle:
            return int(handle["imgs"].shape[0])
    raise ValueError(f"Unsupported dSprites format: {fmt}")


def _resolve_split_sizes(config: DataConfig, total_count: int) -> tuple[int, int]:
    train_count = config.train_subset_size
    val_count = config.val_subset_size or 0
    if train_count is None:
        train_count = total_count - val_count
    if train_count <= 0:
        raise ValueError("train_subset_size must be positive after resolving the train/val split.")
    if train_count + val_count > total_count:
        raise ValueError(
            f"Requested dSprites subset sizes exceed dataset length: train={train_count}, val={val_count}, total={total_count}."
        )
    return int(train_count), int(val_count)


def _sample_split_indices(total_count: int, train_count: int, val_count: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    generator = np.random.default_rng(seed)
    permutation = generator.permutation(total_count)
    train_indices = np.sort(permutation[:train_count])
    if val_count == 0:
        return train_indices, None
    val_indices = np.sort(permutation[train_count : train_count + val_count])
    return train_indices, val_indices


def _load_subset_archive(path: Path, fmt: str, train_indices: np.ndarray, val_indices: np.ndarray | None) -> _ArchiveSubset:
    if fmt == "npz":
        return _load_npz_subset(path, train_indices, val_indices)
    if fmt == "hdf5":
        return _load_hdf5_subset(path, train_indices, val_indices)
    raise ValueError(f"Unsupported dSprites format: {fmt}")


def _load_npz_subset(path: Path, train_indices: np.ndarray, val_indices: np.ndarray | None) -> _ArchiveSubset:
    with np.load(path, allow_pickle=True) as archive:
        images = archive["imgs"]
        latents_values = archive["latents_values"] if "latents_values" in archive else None
        latents_classes = archive["latents_classes"] if "latents_classes" in archive else None
        metadata = archive["metadata"].item() if "metadata" in archive else None
        return _ArchiveSubset(
            train_images=images[train_indices],
            val_images=images[val_indices] if val_indices is not None else None,
            train_latents_values=latents_values[train_indices] if latents_values is not None else None,
            val_latents_values=latents_values[val_indices] if val_indices is not None and latents_values is not None else None,
            train_latents_classes=latents_classes[train_indices] if latents_classes is not None else None,
            val_latents_classes=latents_classes[val_indices] if val_indices is not None and latents_classes is not None else None,
            metadata=metadata,
        )


def _load_hdf5_subset(path: Path, train_indices: np.ndarray, val_indices: np.ndarray | None) -> _ArchiveSubset:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Loading dSprites HDF5 archives requires h5py to be installed.") from exc

    with h5py.File(path, "r") as handle:
        images = handle["imgs"]
        latents_group = handle["latents"] if "latents" in handle else None
        latents_values = None
        latents_classes = None
        if latents_group is not None:
            latents_values = latents_group["values"] if "values" in latents_group else None
            latents_classes = latents_group["classes"] if "classes" in latents_group else None
        else:
            latents_values = handle["latents_values"] if "latents_values" in handle else None
            latents_classes = handle["latents_classes"] if "latents_classes" in handle else None
        metadata = None
        return _ArchiveSubset(
            train_images=images[train_indices],
            val_images=images[val_indices] if val_indices is not None else None,
            train_latents_values=latents_values[train_indices] if latents_values is not None else None,
            val_latents_values=latents_values[val_indices] if val_indices is not None and latents_values is not None else None,
            train_latents_classes=latents_classes[train_indices] if latents_classes is not None else None,
            val_latents_classes=latents_classes[val_indices] if val_indices is not None and latents_classes is not None else None,
            metadata=metadata,
        )


def _prepare_images(images: np.ndarray) -> Tensor:
    tensor = torch.from_numpy(np.asarray(images, dtype=np.float32))
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(1)
    elif tensor.ndim == 4 and tensor.shape[-1] == 1:
        tensor = tensor.permute(0, 3, 1, 2)
    if tensor.max().item() > 1.0:
        tensor = tensor / 255.0
    return tensor.contiguous()


def _prepare_tensor(values: np.ndarray | None, dtype: torch.dtype) -> Tensor | None:
    if values is None:
        return None
    return torch.as_tensor(values, dtype=dtype).contiguous()
