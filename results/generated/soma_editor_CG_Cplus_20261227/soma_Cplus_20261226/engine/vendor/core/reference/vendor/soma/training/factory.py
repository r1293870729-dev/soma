from __future__ import annotations

import json
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from ..config import DataConfig, DecoderConfig, ExperimentConfig, ObjectiveConfig, RunConfig, StructureConfig, SymmetryConfig, Table1Config, TrainerConfig, WandbConfig
from ..data import load_dsprites_splits
from ..models.networks import ConvDecoder, ConvEncoder, SOMAModel
from ..models.structure import StructureState
from ..random import seed_everything, torch_generator
from ..topology.transforms import build_generator_set


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    data_cfg = DataConfig(**_normalize_section(raw.get("data", {}), {"observation_shape"}))
    decoder_section = _normalize_section(raw.get("decoder", {}), {"observation_shape", "hidden_dims"})
    if "observation_shape" not in decoder_section:
        decoder_section["observation_shape"] = data_cfg.observation_shape
    decoder_cfg = DecoderConfig(**decoder_section)
    return ExperimentConfig(
        run=RunConfig(**raw.get("run", {})),
        table1=Table1Config(**_normalize_section(raw.get("table1", {}), {"datasets", "seeds"})),
        wandb=WandbConfig(**_normalize_section(raw.get("wandb", {}), {"tags"})),
        data=data_cfg,
        structure=StructureConfig(**raw.get("structure", {})),
        objective=ObjectiveConfig(**raw.get("objective", {})),
        symmetry=SymmetryConfig(**_normalize_section(raw.get("symmetry", {}), {"generator_names"})),
        trainer=TrainerConfig(**raw.get("trainer", {})),
        decoder=decoder_cfg,
    )


def build_model(config: ExperimentConfig) -> SOMAModel:
    seed_everything(config.trainer.seed, deterministic=config.trainer.deterministic)
    if tuple(config.decoder.observation_shape) != tuple(config.data.observation_shape):
        raise ValueError(
            "decoder.observation_shape must match data.observation_shape so the autoencoder reconstructs the input resolution exactly."
        )
    structure = StructureState.minimal(config.structure)
    encoder = ConvEncoder(config.decoder, common_dim=structure.common_dim, side_dim=config.structure.side_dim)
    decoder = ConvDecoder(config.decoder, common_dim=structure.common_dim, side_dim=config.structure.side_dim, readout_dim=2 * structure.common_dim)
    model = SOMAModel(encoder, decoder, structure, config.structure, config.objective)
    _validate_autoencoder_shapes(model, config)
    return model


def build_transforms(config: ExperimentConfig) -> list:
    return build_generator_set(config.symmetry, side_dim=config.structure.side_dim, device=config.trainer.device)


def build_dummy_batches(config: ExperimentConfig) -> list[torch.Tensor]:
    generator = torch_generator(config.trainer.seed, "dummy", "batches")
    channels, height, width = config.data.observation_shape
    batches: list[torch.Tensor] = []
    for _ in range(config.data.num_batches):
        if config.data.dummy_distribution == "normal":
            batch = torch.randn(config.data.batch_size, channels, height, width, generator=generator) * config.data.dummy_std + config.data.dummy_mean
        else:
            batch = torch.rand(config.data.batch_size, channels, height, width, generator=generator)
        batches.append(batch.clamp(0.0, 1.0))
    return batches


def build_dsprites_dataloaders(config: ExperimentConfig) -> tuple[DataLoader[Tensor], DataLoader[Tensor] | None]:
    train_dataset, val_dataset = load_dsprites_splits(config.data)
    loader_generator = torch_generator(config.data.subset_seed, "dsprites", "loader")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=config.data.shuffle_train,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        generator=loader_generator,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
        )
    if config.objective.minibatch_tc_dataset_size is None:
        config.objective.minibatch_tc_dataset_size = len(train_dataset)
    return train_loader, val_loader


def build_data_streams(config: ExperimentConfig) -> tuple[Iterable[Tensor], Iterable[Tensor] | None]:
    if config.data.source == "dummy":
        return build_dummy_batches(config), None
    if config.data.source == "dsprites":
        return build_dsprites_dataloaders(config)
    raise NotImplementedError(f"Unsupported data source: {config.data.source}")


def build_experiment_from_toml(path: str | Path) -> tuple[ExperimentConfig, SOMAModel, list]:
    config = load_experiment_config(path)
    model = build_model(config)
    transforms = build_transforms(config)
    return config, model, transforms


def dump_config_json(config: ExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")


def _normalize_section(section: dict, tuple_keys: set[str]) -> dict:
    normalized = dict(section)
    for key in tuple_keys:
        if key in normalized:
            normalized[key] = tuple(normalized[key])
    return normalized


def _validate_autoencoder_shapes(model: SOMAModel, config: ExperimentConfig) -> None:
    sample = torch.zeros(2, *config.data.observation_shape)
    with torch.inference_mode():
        forward = model(sample)
    if tuple(forward.reconstruction_mean.shape[1:]) != tuple(config.data.observation_shape):
        raise ValueError(
            "Autoencoder output shape mismatch: "
            f"expected {config.data.observation_shape}, got {tuple(forward.reconstruction_mean.shape[1:])}."
        )
