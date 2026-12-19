from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Iterable

import numpy as np
import torch
from torch import Tensor

from ..evaluation_metrics import dci_scores, mig_score
from ..models.networks import SOMAModel
from .vae_baselines import BaselineVAE


@dataclass(slots=True)
class EmergenceMetrics:
    method: str
    dataset: str
    seed: int
    sinv: float
    mig: float
    dci_disentanglement: float
    dci_completeness: float
    dci_informativeness: float
    k_final: int | None
    dc_final: int | None
    true_intrinsic_dim: int | None

    def to_dict(self) -> dict[str, float | int | str | None]:
        return asdict(self)


def evaluate_emergence(
    model: SOMAModel | BaselineVAE,
    loader: Iterable[dict[str, Tensor]],
    method: str,
    dataset: str,
    seed: int,
    device: str = "cpu",
) -> EmergenceMetrics:
    latents, factor_values, factor_classes, true_dim = extract_latents_and_factors(model, loader, device=device)
    sinv = controlled_sinv(model, loader, device=device)
    dci = dci_scores(latents, factor_classes, latents, factor_classes, random_state=seed)
    return EmergenceMetrics(
        method=method,
        dataset=dataset,
        seed=seed,
        sinv=sinv,
        mig=mig_score(latents, factor_classes),
        dci_disentanglement=dci["disentanglement"],
        dci_completeness=dci["completeness"],
        dci_informativeness=dci["informativeness"],
        k_final=_final_nodes(model),
        dc_final=_final_common_dim(model, latents),
        true_intrinsic_dim=true_dim,
    )


def extract_latents_and_factors(
    model: SOMAModel | BaselineVAE,
    loader: Iterable[dict[str, Tensor]],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    model.to(device)
    model.eval()
    latent_chunks: list[np.ndarray] = []
    value_chunks: list[np.ndarray] = []
    class_chunks: list[np.ndarray] = []
    true_dims: list[int] = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            latents = _encode_mean(model, images)
            latent_chunks.append(latents.detach().cpu().numpy())
            value_chunks.append(batch["factor_values"].detach().cpu().numpy())
            class_chunks.append(batch["factor_classes"].detach().cpu().numpy())
            if "true_intrinsic_dim" in batch:
                true_dims.extend(int(value) for value in batch["true_intrinsic_dim"].view(-1).tolist())
    true_dim = int(np.bincount(np.asarray(true_dims)).argmax()) if true_dims else None
    return np.concatenate(latent_chunks), np.concatenate(value_chunks), np.concatenate(class_chunks), true_dim


def controlled_sinv(
    model: SOMAModel | BaselineVAE,
    loader: Iterable[dict[str, Tensor]],
    device: str = "cpu",
    max_batches: int = 4,
    epsilon: float = 1e-8,
) -> float:
    model.to(device)
    model.eval()
    scores: list[float] = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            images = batch["image"].to(device)
            base = _encode_mean(model, images)
            transformed_scores = []
            for transformed in (torch.flip(images, dims=(-1,)), torch.flip(images, dims=(-2,))):
                shifted = _encode_mean(model, transformed)
                numerator = (shifted - base).pow(2).sum(dim=-1)
                denominator = base.pow(2).sum(dim=-1).clamp_min(epsilon)
                transformed_scores.append((1.0 - numerator / denominator).mean())
            scores.append(float(torch.stack(transformed_scores).mean().item()))
            if batch_index + 1 >= max_batches:
                break
    return float(np.mean(scores)) if scores else 0.0


def summarize_emergence(metrics: list[EmergenceMetrics]) -> list[dict[str, float | int | str | None]]:
    rows: list[dict[str, float | int | str | None]] = []
    grouped: dict[tuple[str, str], list[EmergenceMetrics]] = {}
    for metric in metrics:
        grouped.setdefault((metric.method, metric.dataset), []).append(metric)
    for (method, dataset), values in grouped.items():
        row: dict[str, float | int | str | None] = {"method": method, "dataset": dataset, "n": len(values)}
        for field in ("sinv", "mig", "dci_disentanglement", "dci_completeness", "dci_informativeness"):
            arr = np.asarray([float(getattr(value, field)) for value in values], dtype=float)
            row[f"{field}_mean"] = float(arr.mean())
            row[f"{field}_sem"] = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        row["k_final_values"] = ",".join(str(value.k_final) for value in values)
        row["dc_final_values"] = ",".join(str(value.dc_final) for value in values)
        row["true_intrinsic_dim"] = values[0].true_intrinsic_dim
        rows.append(row)
    return rows


def _encode_mean(model: SOMAModel | BaselineVAE, images: Tensor) -> Tensor:
    if isinstance(model, SOMAModel):
        return model(images).common_mean
    return model.encode_mean(images)


def _final_nodes(model: SOMAModel | BaselineVAE) -> int | None:
    if isinstance(model, SOMAModel):
        return model.structure.K
    return None


def _final_common_dim(model: SOMAModel | BaselineVAE, latents: np.ndarray) -> int | None:
    if isinstance(model, SOMAModel):
        return model.structure.common_dim
    return int(latents.shape[1])
