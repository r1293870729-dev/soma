from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ..config import SymmetryConfig


@dataclass(frozen=True)
class SymmetryTransform:
    name: str
    apply: Callable[[Tensor], Tensor]
    representation: Tensor

    def to(self, device: torch.device | str) -> "SymmetryTransform":
        return SymmetryTransform(name=self.name, apply=self.apply, representation=self.representation.to(device))


def build_generator_set(config: SymmetryConfig, side_dim: int, device: torch.device | str = "cpu") -> list[SymmetryTransform]:
    transforms: list[SymmetryTransform] = []
    for name in config.generator_names:
        transforms.append(_build_single_transform(name=name, config=config, side_dim=side_dim, device=device))
    return transforms


def _build_single_transform(name: str, config: SymmetryConfig, side_dim: int, device: torch.device | str) -> SymmetryTransform:
    representation = _representation(name, side_dim, config, device)
    if name == "Flip":
        return SymmetryTransform(name=name, apply=lambda x: torch.flip(x, dims=(-1,)), representation=representation)
    if name == "Permute":
        return SymmetryTransform(name=name, apply=lambda x: x.transpose(-1, -2), representation=representation)
    if name == "Rotate2D":
        return SymmetryTransform(
            name=name,
            apply=lambda x: torch.rot90(x, k=config.rotation_quadrants, dims=(-2, -1)),
            representation=representation,
        )
    if name == "ScalePlus":
        return SymmetryTransform(
            name=name,
            apply=lambda x: _scale_and_center_crop(x, scale_factor=config.scale_factor),
            representation=representation,
        )
    if name == "Shift":
        return SymmetryTransform(
            name=name,
            apply=lambda x: torch.roll(x, shifts=config.shift_pixels, dims=-1),
            representation=representation,
        )
    if name == "Reverse":
        return SymmetryTransform(name=name, apply=lambda x: torch.flip(x, dims=(-2,)), representation=representation)
    if name == "Identity":
        return SymmetryTransform(name=name, apply=lambda x: x, representation=representation)
    raise ValueError(f"Unsupported symmetry generator: {name}")


def _representation(name: str, side_dim: int, config: SymmetryConfig, device: torch.device | str) -> Tensor:
    if config.representation_mode == "identity":
        return torch.eye(side_dim, device=device)
    if config.representation_mode == "geometric_2d":
        return _geometric_2d_representation(name, side_dim, config, device)
    raise ValueError(f"Unsupported representation mode: {config.representation_mode}")


def _geometric_2d_representation(name: str, side_dim: int, config: SymmetryConfig, device: torch.device | str) -> Tensor:
    representation = torch.eye(side_dim, device=device)
    if side_dim < 2:
        return representation

    if name == "Flip":
        block = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], device=device)
    elif name == "Reverse":
        block = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=device)
    elif name == "Permute":
        block = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device)
    elif name == "Rotate2D":
        angle = config.rotation_quadrants * pi / 2.0
        block = torch.tensor([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]], device=device)
    elif name == "ScalePlus":
        block = torch.eye(2, device=device) * config.scale_factor
    elif name in {"Shift", "Identity"}:
        # Pixel shifts are translations, so they are affine rather than linear in a
        # two-coordinate side subspace. Keep rho(g)=I unless a homogeneous side
        # coordinate is introduced.
        block = torch.eye(2, device=device)
    else:
        block = torch.eye(2, device=device)

    # Apply the same 2D geometric action to every side-latent pair:
    # (r0, r1), (r2, r3), ... . If side_dim is odd, the final scalar is left
    # unchanged because a single coordinate cannot carry a 2D linear action.
    for start in range(0, side_dim - 1, 2):
        representation[start : start + 2, start : start + 2] = block
    return representation


def _scale_and_center_crop(tensor: Tensor, scale_factor: float) -> Tensor:
    original_h, original_w = tensor.shape[-2:]
    scaled = F.interpolate(tensor, scale_factor=scale_factor, mode="bilinear", align_corners=False)
    h, w = scaled.shape[-2:]
    start_h = max((h - original_h) // 2, 0)
    start_w = max((w - original_w) // 2, 0)
    end_h = start_h + original_h
    end_w = start_w + original_w
    cropped = scaled[..., start_h:end_h, start_w:end_w]
    if cropped.shape[-2:] != (original_h, original_w):
        cropped = F.interpolate(cropped, size=(original_h, original_w), mode="bilinear", align_corners=False)
    return cropped
