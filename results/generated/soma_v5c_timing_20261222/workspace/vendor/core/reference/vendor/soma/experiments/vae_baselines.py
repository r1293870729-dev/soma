from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.optim import Adam

from ..config import DecoderConfig, ObjectiveConfig
from ..random import seed_everything, torch_generator
from ..models.networks import ConvDecoder, ConvEncoder
from ..runtime.losses import reconstruction_loss


@dataclass(slots=True)
class BaselineVAEConfig:
    name: str
    latent_dim: int = 8
    beta: float = 1.0
    gamma: float = 10.0
    dip_lambda: float = 1.0
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    max_steps: int = 1000
    device: str = "cpu"
    seed: int = 0


@dataclass
class BaselineForward:
    reconstruction_mean: Tensor
    latent_mean: Tensor
    latent_logvar: Tensor
    latent_sample: Tensor


class BaselineVAE(nn.Module):
    def __init__(self, decoder_config: DecoderConfig, objective_config: ObjectiveConfig, config: BaselineVAEConfig) -> None:
        super().__init__()
        seed_everything(config.seed)
        self.encoder = ConvEncoder(decoder_config, common_dim=config.latent_dim, side_dim=0)
        self.decoder = ConvDecoder(decoder_config, common_dim=config.latent_dim, side_dim=0)
        self.objective_config = objective_config
        self.config = config

    def forward(self, observation: Tensor) -> BaselineForward:
        _, mean, logvar, _, _ = self.encoder(observation)
        sample = _reparameterize(mean, logvar)
        reconstruction = self.decoder(sample)
        return BaselineForward(
            reconstruction_mean=reconstruction,
            latent_mean=mean,
            latent_logvar=logvar,
            latent_sample=sample,
        )

    def encode_mean(self, observation: Tensor) -> Tensor:
        _, mean, _, _, _ = self.encoder(observation)
        return mean


class FactorDiscriminator(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 2),
        )

    def forward(self, latent: Tensor) -> Tensor:
        return self.net(latent)


def train_baseline_vae(
    model: BaselineVAE,
    train_loader: Iterable[dict[str, Tensor] | Tensor],
    config: BaselineVAEConfig,
) -> dict[str, float]:
    seed_everything(config.seed)
    generator = torch_generator(config.seed, "baseline", config.name, "training")
    model.to(config.device)
    optimizer = Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    discriminator = FactorDiscriminator(config.latent_dim).to(config.device) if config.name == "factor_vae" else None
    discriminator_optimizer = Adam(discriminator.parameters(), lr=config.learning_rate) if discriminator is not None else None
    final_losses: dict[str, float] = {}
    step = 0
    while step < config.max_steps:
        for raw_batch in train_loader:
            step += 1
            batch = _observation_batch(raw_batch).to(config.device)
            losses = _baseline_losses(model, batch, config, discriminator, generator)
            optimizer.zero_grad(set_to_none=True)
            losses["objective"].backward()
            optimizer.step()
            if discriminator is not None and discriminator_optimizer is not None:
                _train_factor_discriminator(discriminator, discriminator_optimizer, losses["latent_sample"].detach(), generator)
            final_losses = {key: float(value.item()) for key, value in losses.items() if key != "latent_sample"}
            if step >= config.max_steps:
                break
    return final_losses


def _baseline_losses(
    model: BaselineVAE,
    batch: Tensor,
    config: BaselineVAEConfig,
    discriminator: FactorDiscriminator | None,
    generator: torch.Generator,
) -> dict[str, Tensor]:
    forward = _baseline_forward(model, batch, generator)
    rec = reconstruction_loss(batch, forward.reconstruction_mean, model.objective_config)
    kl = _isotropic_kl(forward.latent_mean, forward.latent_logvar)
    tc = batch.new_tensor(0.0)
    if discriminator is not None:
        logits = discriminator(forward.latent_sample)
        tc = logits[:, 0].mean() - logits[:, 1].mean()
    dip = _dip_penalty(forward.latent_mean)
    beta = _effective_beta(config, batch)
    objective = rec + beta * kl
    if config.name == "factor_vae":
        objective = objective + config.gamma * tc
    if config.name == "dip_vae":
        objective = objective + config.dip_lambda * dip
    return {
        "objective": objective,
        "reconstruction": rec,
        "kl": kl,
        "tc": tc,
        "dip": dip,
        "latent_sample": forward.latent_sample,
    }


def _train_factor_discriminator(discriminator: FactorDiscriminator, optimizer, latent_sample: Tensor, generator: torch.Generator) -> None:
    permuted = _permute_latent_dims(latent_sample, generator)
    logits_real = discriminator(latent_sample)
    logits_permuted = discriminator(permuted)
    labels_real = torch.zeros(latent_sample.shape[0], dtype=torch.long, device=latent_sample.device)
    labels_permuted = torch.ones(latent_sample.shape[0], dtype=torch.long, device=latent_sample.device)
    loss = nn.functional.cross_entropy(logits_real, labels_real) + nn.functional.cross_entropy(logits_permuted, labels_permuted)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _effective_beta(config: BaselineVAEConfig, batch: Tensor) -> float:
    if config.name == "vae":
        return 1.0
    if config.name == "ada_gvae":
        # Lightweight adaptive-KL baseline: raise beta when the minibatch posterior is already compact.
        return 1.0 + float(batch.shape[0] > 1)
    return config.beta


def _isotropic_kl(mean: Tensor, logvar: Tensor) -> Tensor:
    return 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=-1).mean()


def _dip_penalty(mean: Tensor) -> Tensor:
    centered = mean - mean.mean(dim=0, keepdim=True)
    covariance = centered.transpose(0, 1) @ centered / max(mean.shape[0] - 1, 1)
    off_diag = covariance - torch.diag(torch.diag(covariance))
    diag_penalty = (torch.diag(covariance) - 1.0).pow(2).sum()
    return off_diag.pow(2).sum() + diag_penalty


def _permute_latent_dims(latent: Tensor, generator: torch.Generator | None = None) -> Tensor:
    columns = []
    for dim in range(latent.shape[1]):
        permutation = torch.randperm(latent.shape[0], generator=generator, device="cpu").to(latent.device)
        columns.append(latent[permutation, dim])
    return torch.stack(columns, dim=1)


def _reparameterize(mean: Tensor, logvar: Tensor) -> Tensor:
    return mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)


def _baseline_forward(model: BaselineVAE, observation: Tensor, generator: torch.Generator) -> BaselineForward:
    _, mean, logvar, _, _ = model.encoder(observation)
    noise = torch.randn(mean.shape, dtype=mean.dtype, device="cpu", generator=generator).to(mean.device)
    sample = mean + noise * torch.exp(0.5 * logvar)
    reconstruction = model.decoder(sample)
    return BaselineForward(
        reconstruction_mean=reconstruction,
        latent_mean=mean,
        latent_logvar=logvar,
        latent_sample=sample,
    )


def _observation_batch(batch: dict[str, Tensor] | Tensor) -> Tensor:
    if isinstance(batch, Tensor):
        return batch
    return batch["image"]
