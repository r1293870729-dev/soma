from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..config import DecoderConfig, ObjectiveConfig, StructureConfig
from .structure import StructureState


@dataclass
class ForwardPass:
    reconstruction_mean: Tensor
    common_mean: Tensor
    common_logvar: Tensor
    side_mean: Tensor
    side_logvar: Tensor
    common_sample: Tensor
    side_sample: Tensor
    latent_sample: Tensor
    structure_readout: Tensor
    responsibilities: Tensor
    encoder_features: Tensor


class ConvEncoder(nn.Module):
    def __init__(self, config: DecoderConfig, common_dim: int, side_dim: int) -> None:
        super().__init__()
        channels, height, width = config.observation_shape
        blocks: list[nn.Module] = []
        in_channels = channels
        h, w = height, width
        for hidden in config.hidden_dims:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden, kernel_size=config.kernel_size, stride=config.stride, padding=config.padding),
                    nn.ReLU(inplace=True),
                )
            )
            in_channels = hidden
            h = (h + 2 * config.padding - config.kernel_size) // config.stride + 1
            w = (w + 2 * config.padding - config.kernel_size) // config.stride + 1
        self.backbone = nn.Sequential(*blocks)
        self.flatten_dim = in_channels * h * w
        self.hidden_shape = (in_channels, h, w)
        self.mu_c = nn.Linear(self.flatten_dim, common_dim)
        self.logvar_c = nn.Linear(self.flatten_dim, common_dim)
        self.mu_r = nn.Linear(self.flatten_dim, side_dim)
        self.logvar_r = nn.Linear(self.flatten_dim, side_dim)

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        features = self.backbone(observation)
        flat = features.flatten(start_dim=1)
        return flat, self.mu_c(flat), self.logvar_c(flat), self.mu_r(flat), self.logvar_r(flat)

    def grow_common_dim(self, count: int = 1) -> None:
        self.mu_c = _grow_linear_out(self.mu_c, count)
        self.logvar_c = _grow_linear_out(self.logvar_c, count)

    def prune_common_dim(self, indices_to_keep: Tensor) -> None:
        self.mu_c = _prune_linear_out(self.mu_c, indices_to_keep)
        self.logvar_c = _prune_linear_out(self.logvar_c, indices_to_keep)


class ConvDecoder(nn.Module):
    def __init__(self, config: DecoderConfig, common_dim: int, side_dim: int, readout_dim: int = 0) -> None:
        super().__init__()
        self.common_dim = common_dim
        self.side_dim = side_dim
        self.readout_dim = int(readout_dim)
        channels, _, _ = config.observation_shape
        hidden_channels, hidden_h, hidden_w = _decoder_hidden_shape(config)
        self.hidden_shape = (hidden_channels, hidden_h, hidden_w)
        self.input_proj = nn.Linear(common_dim + side_dim + self.readout_dim, hidden_channels * hidden_h * hidden_w)
        blocks: list[nn.Module] = []
        hidden_dims = list(config.hidden_dims)
        hidden_dims.reverse()
        for in_channels, out_channels in zip(hidden_dims[:-1], hidden_dims[1:]):
            blocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_channels, out_channels, kernel_size=config.kernel_size, stride=config.stride, padding=config.padding),
                    nn.ReLU(inplace=True),
                )
            )
        self.backbone = nn.Sequential(*blocks)
        last_hidden = hidden_dims[-1]
        self.output_layer = nn.ConvTranspose2d(
            last_hidden,
            channels,
            kernel_size=config.kernel_size,
            stride=config.stride,
            padding=config.padding,
        )

    def forward(self, latent: Tensor) -> Tensor:
        hidden = self.input_proj(latent)
        hidden = hidden.view(latent.shape[0], *self.hidden_shape)
        decoded = self.backbone(hidden)
        return self.output_layer(decoded)

    def grow_common_dim(self, count: int = 1) -> None:
        self.input_proj = _insert_linear_inputs(self.input_proj, insert_at=self.common_dim, count=count)
        if self.readout_dim:
            self.input_proj = _insert_linear_inputs(self.input_proj, insert_at=self.input_proj.in_features, count=2 * count)
            self.readout_dim += 2 * count
        self.common_dim += count

    def prune_common_dim(self, indices_to_keep: Tensor) -> None:
        common_keep = indices_to_keep
        side_keep = torch.arange(self.side_dim, device=indices_to_keep.device) + self.common_dim
        keep_parts = [common_keep, side_keep]
        if self.readout_dim:
            readout_start = self.common_dim + self.side_dim
            readout_keep = torch.cat([indices_to_keep, indices_to_keep + self.common_dim]) + readout_start
            keep_parts.append(readout_keep)
        keep = torch.cat(keep_parts)
        self.input_proj = _prune_linear_in(self.input_proj, keep)
        self.common_dim = int(indices_to_keep.numel())
        if self.readout_dim:
            self.readout_dim = 2 * self.common_dim


class SOMAModel(nn.Module):
    def __init__(
        self,
        encoder: ConvEncoder,
        decoder: ConvDecoder,
        structure: StructureState,
        structure_config: StructureConfig,
        objective_config: ObjectiveConfig,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.structure = structure
        self.structure_config = structure_config
        self.objective_config = objective_config

    def _apply(self, fn):
        super()._apply(fn)
        self.structure = self.structure.apply(fn)
        return self

    @property
    def common_dim(self) -> int:
        return self.structure.common_dim

    @property
    def side_dim(self) -> int:
        return self.encoder.mu_r.out_features

    def forward(self, observation: Tensor) -> ForwardPass:
        features, mu_c, logvar_c, mu_r, logvar_r = self.encoder(observation)
        logvar_c = logvar_c.clamp(
            min=self.objective_config.logvar_clip_min,
            max=self.objective_config.logvar_clip_max,
        )
        logvar_r = logvar_r.clamp(
            min=self.objective_config.logvar_clip_min,
            max=self.objective_config.logvar_clip_max,
        )
        z_c = self._reparameterize(mu_c, logvar_c)
        z_r = self._reparameterize(mu_r, logvar_r)
        responsibilities = self.node_responsibilities(z_c)
        structure_readout = responsibilities @ self.structure.readout_table()
        if getattr(self.decoder, "readout_dim", 0):
            latent = torch.cat([z_c, z_r, structure_readout], dim=-1)
        else:
            latent = torch.cat([z_c, z_r], dim=-1)
        reconstruction_mean = self.decoder(latent)
        return ForwardPass(
            reconstruction_mean=reconstruction_mean,
            common_mean=mu_c,
            common_logvar=logvar_c,
            side_mean=mu_r,
            side_logvar=logvar_r,
            common_sample=z_c,
            side_sample=z_r,
            latent_sample=latent,
            structure_readout=structure_readout,
            responsibilities=responsibilities,
            encoder_features=features,
        )

    def prior_common_covariance(self) -> Tensor:
        eye = torch.eye(self.common_dim, device=self.structure.device, dtype=self.structure.B.dtype)
        return (self.structure_config.sigma_c**2) * eye

    def node_responsibilities(self, common_means: Tensor) -> Tensor:
        prototypes = self.structure.centered_embeddings()
        squared_distances = torch.cdist(common_means, prototypes).square()
        temperature = max(self.structure_config.sigma_c**2, 1e-8)
        return torch.softmax(-squared_distances / (2.0 * temperature), dim=-1)

    def grow_common_dim(self, count: int = 1) -> None:
        self.encoder.grow_common_dim(count)
        self.decoder.grow_common_dim(count)

    def prune_common_dim(self, indices_to_keep: Tensor) -> None:
        self.encoder.prune_common_dim(indices_to_keep)
        self.decoder.prune_common_dim(indices_to_keep)

    @staticmethod
    def _reparameterize(mean: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std


def _grow_linear_out(layer: nn.Linear, count: int) -> nn.Linear:
    expanded = nn.Linear(layer.in_features, layer.out_features + count, bias=layer.bias is not None).to(layer.weight.device)
    with torch.no_grad():
        expanded.weight[: layer.out_features].copy_(layer.weight)
        expanded.weight[layer.out_features :].zero_()
        if layer.bias is not None and expanded.bias is not None:
            expanded.bias[: layer.out_features].copy_(layer.bias)
            expanded.bias[layer.out_features :].zero_()
    return expanded


def _prune_linear_out(layer: nn.Linear, indices_to_keep: Tensor) -> nn.Linear:
    pruned = nn.Linear(layer.in_features, int(indices_to_keep.numel()), bias=layer.bias is not None).to(layer.weight.device)
    with torch.no_grad():
        pruned.weight.copy_(layer.weight[indices_to_keep])
        if layer.bias is not None and pruned.bias is not None:
            pruned.bias.copy_(layer.bias[indices_to_keep])
    return pruned


def _prune_linear_in(layer: nn.Linear, indices_to_keep: Tensor) -> nn.Linear:
    pruned = nn.Linear(int(indices_to_keep.numel()), layer.out_features, bias=layer.bias is not None).to(layer.weight.device)
    with torch.no_grad():
        pruned.weight.copy_(layer.weight[:, indices_to_keep])
        if layer.bias is not None and pruned.bias is not None:
            pruned.bias.copy_(layer.bias)
    return pruned


def _insert_linear_inputs(layer: nn.Linear, insert_at: int, count: int) -> nn.Linear:
    expanded = nn.Linear(layer.in_features + count, layer.out_features, bias=layer.bias is not None).to(layer.weight.device)
    with torch.no_grad():
        expanded.weight[:, :insert_at].copy_(layer.weight[:, :insert_at])
        expanded.weight[:, insert_at : insert_at + count].zero_()
        expanded.weight[:, insert_at + count :].copy_(layer.weight[:, insert_at:])
        if layer.bias is not None and expanded.bias is not None:
            expanded.bias.copy_(layer.bias)
    return expanded


def _decoder_hidden_shape(config: DecoderConfig) -> tuple[int, int, int]:
    channels, height, width = config.observation_shape
    hidden_dims = list(config.hidden_dims)
    hidden_channels = hidden_dims[-1]
    h, w = height, width
    for _ in hidden_dims:
        h = (h + 2 * config.padding - config.kernel_size) // config.stride + 1
        w = (w + 2 * config.padding - config.kernel_size) // config.stride + 1
    return hidden_channels, h, w
