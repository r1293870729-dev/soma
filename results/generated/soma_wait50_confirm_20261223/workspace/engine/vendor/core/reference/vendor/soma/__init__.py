from .config import DataConfig, DecoderConfig, ExperimentConfig, ObjectiveConfig, RunConfig, StructureConfig, SymmetryConfig, TrainerConfig
from .data import DspritesDataset, DspritesSubset, load_dsprites_splits
from .models import ConvDecoder, ConvEncoder, SOMAModel, StructureState
from .training import SOMATrainer

_EVALUATION_EXPORTS = {
    "beneficial_edit_yield",
    "common_subspace_invariance",
    "dci_scores",
    "few_shot_auc",
    "linear_probe_accuracy",
    "mig_score",
    "normalized_cac",
    "side_equivariance_consistency",
}


def __getattr__(name: str):
    if name in _EVALUATION_EXPORTS:
        from . import evaluation_metrics

        return getattr(evaluation_metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ConvDecoder",
    "ConvEncoder",
    "DataConfig",
    "DecoderConfig",
    "DspritesDataset",
    "DspritesSubset",
    "ExperimentConfig",
    "ObjectiveConfig",
    "RunConfig",
    "SOMAModel",
    "SOMATrainer",
    "StructureConfig",
    "StructureState",
    "SymmetryConfig",
    "TrainerConfig",
    "beneficial_edit_yield",
    "common_subspace_invariance",
    "dci_scores",
    "few_shot_auc",
    "linear_probe_accuracy",
    "mig_score",
    "normalized_cac",
    "side_equivariance_consistency",
    "load_dsprites_splits",
]
