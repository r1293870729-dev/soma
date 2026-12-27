from .controlled_manifolds import ControlledManifoldConfig, ControlledManifoldDataset, build_controlled_manifold_loaders
from .vae_baselines import BaselineVAE, BaselineVAEConfig, train_baseline_vae

_EVALUATION_EXPORTS = {"EmergenceMetrics", "evaluate_emergence"}


def __getattr__(name: str):
    if name in _EVALUATION_EXPORTS:
        from . import eval_table1_emergence

        return getattr(eval_table1_emergence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaselineVAE",
    "BaselineVAEConfig",
    "ControlledManifoldConfig",
    "ControlledManifoldDataset",
    "EmergenceMetrics",
    "build_controlled_manifold_loaders",
    "evaluate_emergence",
    "train_baseline_vae",
]
