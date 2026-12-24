from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Hashable

import numpy as np
import torch


def derive_seed(master_seed: int, *labels: Hashable) -> int:
    """Derive a stable 32-bit child seed from a master seed and named stream labels."""
    text = "::".join([str(int(master_seed)), *(str(label) for label in labels)])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**32)


def numpy_rng(master_seed: int, *labels: Hashable) -> np.random.Generator:
    return np.random.default_rng(derive_seed(master_seed, *labels))


def torch_generator(master_seed: int, *labels: Hashable, device: torch.device | str = "cpu") -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(derive_seed(master_seed, *labels))
    return generator


def seed_everything(seed: int, deterministic: bool = False) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
