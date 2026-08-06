"""RSNA knee imaging pipeline: DICOM preprocessing and DINOv2 encoding."""

from imaging.constants import FEATURE_DIM, SLOT_NAMES, SLOT_SLICE_COUNTS

__all__ = [
    "SLOT_NAMES",
    "SLOT_SLICE_COUNTS",
    "FEATURE_DIM",
    "PreprocessConfig",
    "EncodeConfig",
    "EncodeBudgetTracker",
    "DINOv2Encoder",
    "StudyEmbeddingCache",
    "central_slice_per_slot",
    "detect_study_laterality",
    "encode_studies_with_budget",
    "load_series_metadata",
    "load_study_embeddings",
    "preprocess_study",
    "preprocess_studies",
    "save_study_embeddings",
    "series_to_slot",
]


def __getattr__(name: str):
    if name in {
        "PreprocessConfig",
        "central_slice_per_slot",
        "detect_study_laterality",
        "load_series_metadata",
        "preprocess_study",
        "preprocess_studies",
        "series_to_slot",
    }:
        from imaging import dicom_preprocessing as dp

        return getattr(dp, name)
    if name in {
        "EncodeConfig",
        "EncodeBudgetTracker",
        "DINOv2Encoder",
        "StudyEmbeddingCache",
        "encode_studies_with_budget",
        "load_study_embeddings",
        "save_study_embeddings",
    }:
        from imaging import encoder as enc

        return getattr(enc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
