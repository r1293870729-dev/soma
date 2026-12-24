from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ResidualSnapshot:
    observation: Tensor
    reconstruction: Tensor
    residual: Tensor
    common_mean: Tensor
    side_mean: Tensor
    responsibilities: Tensor
    feature_residual: Tensor | None = None


class ResidualWindow:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: deque[ResidualSnapshot] = deque(maxlen=capacity)

    def append(self, snapshot: ResidualSnapshot) -> None:
        self._items.append(snapshot)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def observations(self) -> Tensor:
        return torch.cat([item.observation for item in self._items], dim=0)

    def reconstructions(self) -> Tensor:
        return torch.cat([item.reconstruction for item in self._items], dim=0)

    def residuals(self, space: str = "observation") -> Tensor:
        if space == "feature":
            features = [item.feature_residual for item in self._items if item.feature_residual is not None]
            if not features:
                raise RuntimeError("Feature residuals requested but no feature residuals were buffered.")
            return torch.cat(features, dim=0)
        return torch.cat([item.residual for item in self._items], dim=0)

    def common_means(self) -> Tensor:
        return torch.cat([item.common_mean for item in self._items], dim=0)

    def side_means(self) -> Tensor:
        return torch.cat([item.side_mean for item in self._items], dim=0)

    def responsibilities(self) -> Tensor:
        return torch.cat([item.responsibilities for item in self._items], dim=0)
