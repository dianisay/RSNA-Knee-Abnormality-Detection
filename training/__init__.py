"""RSNA knee training: MIL head, losses, CV trainer, and fine-tuning."""

from training.head import HeadConfig, MultiTargetMILHead, build_head
from training.losses import CombinedLoss, LossConfig, pairwise_ranking_loss, weighted_bce_with_logits

__all__ = [
    "HeadConfig",
    "LossConfig",
    "TrainerConfig",
    "FinetuneConfig",
    "MultiTargetMILHead",
    "CombinedLoss",
    "FinetuneModel",
    "FinetuneSliceDataset",
    "EmbeddingStudyDataset",
    "build_head",
    "weighted_bce_with_logits",
    "pairwise_ranking_loss",
    "augment_slices",
    "load_folds",
    "load_embeddings_from_cache",
    "predict_studies",
    "train_one_fold",
    "run_cross_validation",
    "train_and_predict_test",
    "run_finetune_fold",
    "finetune_predict_test",
]


def __getattr__(name: str):
    """Lazy imports for modules that depend on torch/pydicom at runtime."""
    if name == "TrainerConfig":
        from training.trainer import TrainerConfig

        return TrainerConfig
    if name == "FinetuneConfig":
        from training.finetune import FinetuneConfig

        return FinetuneConfig
    if name == "FinetuneModel":
        from training.finetune import FinetuneModel

        return FinetuneModel
    if name == "FinetuneSliceDataset":
        from training.finetune import FinetuneSliceDataset

        return FinetuneSliceDataset
    if name == "EmbeddingStudyDataset":
        from training.trainer import EmbeddingStudyDataset

        return EmbeddingStudyDataset
    if name == "augment_slices":
        from training.finetune import augment_slices

        return augment_slices
    if name == "load_folds":
        from training.trainer import load_folds

        return load_folds
    if name == "load_embeddings_from_cache":
        from training.trainer import load_embeddings_from_cache

        return load_embeddings_from_cache
    if name == "predict_studies":
        from training.trainer import predict_studies

        return predict_studies
    if name == "train_one_fold":
        from training.trainer import train_one_fold

        return train_one_fold
    if name == "run_cross_validation":
        from training.trainer import run_cross_validation

        return run_cross_validation
    if name == "train_and_predict_test":
        from training.trainer import train_and_predict_test

        return train_and_predict_test
    if name == "run_finetune_fold":
        from training.finetune import run_finetune_fold

        return run_finetune_fold
    if name == "finetune_predict_test":
        from training.finetune import finetune_predict_test

        return finetune_predict_test
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
