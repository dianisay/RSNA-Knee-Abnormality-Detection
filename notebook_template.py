#!/usr/bin/env python3
"""
RSNA Knee Abnormality Detection — Kaggle notebook entry point.

Runs end-to-end within the 9-hour GPU budget:
  Phase 1: Encode test studies (never subsampled)
  Phase 2: Encode train studies (subsample if clock is tight)
  Phase 3: Train MIL head per fold
  Phase 4: (Optional) Fine-tune backbone on one fold
  Phase 5: Rank-blend frozen + fine-tuned predictions
  Phase 6: Write submission.csv

Copy this script into a Kaggle notebook or run locally with competition data mounted.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Ensure rsna-knee package root is importable (notebook + local dev)
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from ensemble.rank_ensemble import EnsembleConfig, build_submission  # noqa: E402
from imaging.constants import SLOT_NAMES
from imaging.encoder import (  # noqa: E402
    DINOv2Encoder,
    EncodeConfig,
    encode_studies_with_budget,
)
from labels._common import TARGETS  # noqa: E402
from training.finetune import FinetuneConfig, finetune_predict_test, run_finetune_fold  # noqa: E402
from training.trainer import TrainerConfig, load_folds, train_and_predict_test  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rsna_knee_notebook")

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Track selection — set to "MAIN" or "EFFICIENCY"
# ---------------------------------------------------------------------------
TRACK: str = "MAIN"  # "MAIN" | "EFFICIENCY"

TOTAL_BUDGET_SEC: float = 9 * 3600 - 300  # 9h minus 5min safety margin
TEST_ENCODE_BUDGET_SEC: float = 9_000.0
TRAIN_ENCODE_BUDGET_SEC: float = 14_000.0
HEAD_TRAIN_BUDGET_SEC: float = 2_400.0
FINETUNE_BUDGET_SEC: float = 6_000.0
SIZE_LADDER: tuple[int, ...] = (336, 280, 224)
DEFAULT_IMAGE_SIZE: int = 336
EFFICIENCY_IMAGE_SIZE: int = 224
EFFICIENCY_SLICES_PER_SLOT: int = 3
CHECKPOINT_DIR_NAME: str = "dinov2-vits14"
N_FOLDS: int = 5
SEEDS: tuple[int, ...] = (42, 123, 456)
ENABLE_FINETUNE: bool = True
FINETUNE_FOLD: int = 0
FROZEN_BLEND_WEIGHT: float = 0.6
FINETUNED_BLEND_WEIGHT: float = 0.4
USE_RIDGE_HEAD: bool = False


def apply_track_config() -> None:
    """Apply MAIN vs EFFICIENCY track presets."""
    global DEFAULT_IMAGE_SIZE, SIZE_LADDER, ENABLE_FINETUNE, SEEDS, USE_RIDGE_HEAD
    if TRACK.upper() == "EFFICIENCY":
        DEFAULT_IMAGE_SIZE = EFFICIENCY_IMAGE_SIZE
        SIZE_LADDER = (EFFICIENCY_IMAGE_SIZE,)
        ENABLE_FINETUNE = False
        SEEDS = (42,)
        USE_RIDGE_HEAD = True
        logger.info(
            "EFFICIENCY track: %dpx, %d slices/slot, ridge head, fine-tune OFF",
            EFFICIENCY_IMAGE_SIZE,
            EFFICIENCY_SLICES_PER_SLOT,
        )
    else:
        logger.info("MAIN track: %dpx default, MIL head, fine-tune ON", DEFAULT_IMAGE_SIZE)


@dataclass
class PipelinePaths:
    """Resolved input/output paths for Kaggle or local runs."""

    input_root: Path
    train_csv: Path
    train_series_csv: Path
    train_dicom_root: Path
    test_dicom_root: Path
    labels_parquet: Path
    folds_parquet: Path
    checkpoint_dir: Path
    cache_dir: Path
    output_dir: Path


class WallClock:
    """Global wall-clock tracker."""

    def __init__(self, budget_sec: float) -> None:
        self.budget_sec = budget_sec
        self.start = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget_sec - self.elapsed)

    def log(self, msg: str) -> None:
        logger.info("%s | elapsed=%.0fs remaining=%.0fs", msg, self.elapsed, self.remaining)


def detect_paths() -> PipelinePaths:
    """Detect Kaggle competition mount or local dev layout."""
    candidates = [
        Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
        Path("/kaggle/input/rsna-knee-abnormality-detection"),
        Path("data"),
        Path("."),
    ]
    input_root = next((p for p in candidates if p.exists()), Path("."))

    def _first(*names: str) -> Path:
        for name in names:
            for base in (input_root, Path("/kaggle/input"), Path(".")):
                path = base / name
                if path.exists():
                    return path
        return input_root / names[0]

    train_csv = _first("train.csv")
    train_series_csv = _first("train_series.csv")
    train_dicom = _first("train", "train_images")
    test_dicom = _first("test", "test_images")

    labels_parquet = _first(
        "pseudo_labels.parquet",
        "labels/pseudo_labels.parquet",
        "rsna-knee-pseudo-labels/pseudo_labels.parquet",
    )
    folds_parquet = _first(
        "folds.parquet",
        "labels/folds.parquet",
        "rsna-knee-pseudo-labels/folds.parquet",
    )
    checkpoint_dir = _first(
        CHECKPOINT_DIR_NAME,
        f"rsna-knee-models/{CHECKPOINT_DIR_NAME}",
    )

    cache_dir = Path("/kaggle/working/embeddings") if Path("/kaggle/working").exists() else Path("embeddings")
    output_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    return PipelinePaths(
        input_root=input_root,
        train_csv=train_csv,
        train_series_csv=train_series_csv,
        train_dicom_root=train_dicom,
        test_dicom_root=test_dicom,
        labels_parquet=labels_parquet,
        folds_parquet=folds_parquet,
        checkpoint_dir=checkpoint_dir,
        cache_dir=cache_dir,
        output_dir=output_dir,
    )


def load_test_study_ids(test_dicom_root: Path, train_csv: Path) -> list[str]:
    """Infer test study UIDs from test DICOM tree or sample submission."""
    if test_dicom_root.exists():
        uids = sorted(d.name for d in test_dicom_root.iterdir() if d.is_dir())
        if uids:
            return uids
    sample = Path("sample_submission.csv")
    if sample.exists():
        return pd.read_csv(sample)["StudyInstanceUID"].astype(str).tolist()
    train_ids = set(pd.read_csv(train_csv)["StudyInstanceUID"].astype(str))
    series = pd.read_csv(Path("train_series.csv") if Path("train_series.csv").exists() else train_csv.parent / "train_series.csv")
    all_ids = set(series["StudyInstanceUID"].astype(str))
    test_ids = sorted(all_ids - train_ids)
    return test_ids


def pick_image_size(clock: WallClock, ladder: tuple[int, ...] = SIZE_LADDER) -> int:
    """Select resolution from size ladder based on remaining budget."""
    frac = clock.remaining / clock.budget_sec
    if frac > 0.6:
        return ladder[0]
    if frac > 0.35 and len(ladder) > 1:
        return ladder[1]
    return ladder[-1]


def main() -> None:
    apply_track_config()
    clock = WallClock(TOTAL_BUDGET_SEC)
    paths = detect_paths()
    clock.log(f"Input root: {paths.input_root}")

    # ------------------------------------------------------------------
    # Load metadata
    # ------------------------------------------------------------------
    train_df = pd.read_csv(paths.train_csv)
    series_df = pd.read_csv(paths.train_series_csv)
    labels_df = pd.read_parquet(paths.labels_parquet)
    folds_df = load_folds(paths.folds_parquet)

    train_ids = train_df["StudyInstanceUID"].astype(str).tolist()
    test_ids = load_test_study_ids(paths.test_dicom_root, paths.train_csv)
    clock.log(f"Train studies={len(train_ids)} test studies={len(test_ids)}")

    image_size = pick_image_size(clock)
    clock.log(f"Initial image size: {image_size}px")

    slice_counts = None
    if TRACK.upper() == "EFFICIENCY":
        slice_counts = {slot: EFFICIENCY_SLICES_PER_SLOT for slot in SLOT_NAMES}

    encoder = DINOv2Encoder(paths.checkpoint_dir, device="cuda")

    # ------------------------------------------------------------------
    # Phase 1: Encode TEST first (never subsampled)
    # ------------------------------------------------------------------
    clock.log("Phase 1: encoding test studies (full fidelity)")
    test_encode_cfg = EncodeConfig(
        checkpoint_dir=paths.checkpoint_dir,
        image_size=image_size,
        cache_dir=paths.cache_dir / "test",
        budget_sec=min(TEST_ENCODE_BUDGET_SEC, clock.remaining * 0.45),
        size_ladder=SIZE_LADDER,
    )
    test_embeddings, test_tracker = encode_studies_with_budget(
        encoder,
        test_ids,
        series_df,
        paths.test_dicom_root,
        test_encode_cfg,
        subsample=False,
        preprocess_overrides={"slot_slice_counts": slice_counts} if slice_counts else None,
    )
    clock.log(f"Test encode done: {test_tracker.encoded_studies} studies")

    # Downshift if test encoding blew budget
    if test_tracker.terminated_early:
        image_size = SIZE_LADDER[min(SIZE_LADDER.index(image_size) + 1, len(SIZE_LADDER) - 1)]
        clock.log(f"Test budget tight — downshifted to {image_size}px for train")

    # ------------------------------------------------------------------
    # Phase 2: Encode TRAIN (subsample allowed)
    # ------------------------------------------------------------------
    clock.log("Phase 2: encoding train studies")
    train_encode_cfg = EncodeConfig(
        checkpoint_dir=paths.checkpoint_dir,
        image_size=image_size,
        cache_dir=paths.cache_dir / "train",
        budget_sec=min(TRAIN_ENCODE_BUDGET_SEC, clock.remaining * 0.55),
        size_ladder=SIZE_LADDER,
    )
    train_embeddings, train_tracker = encode_studies_with_budget(
        encoder,
        train_ids,
        series_df,
        paths.train_dicom_root,
        train_encode_cfg,
        subsample=True,
        preprocess_overrides={"slot_slice_counts": slice_counts} if slice_counts else None,
    )
    clock.log(f"Train encode done: {train_tracker.encoded_studies}/{len(train_ids)} studies")

    skip_finetune = train_tracker.terminated_early and train_tracker.encoded_studies < len(train_ids) * 0.5
    if skip_finetune:
        logger.warning("Skipping fine-tune due to encoding budget pressure")

    # ------------------------------------------------------------------
    # Phase 3: Train MIL head (5-fold CV, multi-seed)
    # ------------------------------------------------------------------
    clock.log("Phase 3: training MIL head")
    trainer_cfg = TrainerConfig(
        n_folds=N_FOLDS,
        seeds=SEEDS,
        budget_sec=min(HEAD_TRAIN_BUDGET_SEC, clock.remaining * 0.7),
        use_ridge_head=USE_RIDGE_HEAD,
    )
    frozen_test_preds: list[pd.DataFrame] = []

    # train_and_predict_test trains each fold model and averages test preds
    frozen_submission = train_and_predict_test(
        labels_df,
        train_embeddings,
        test_embeddings,
        folds_df,
        config=trainer_cfg,
        output_dir=paths.output_dir / "checkpoints",
    )
    frozen_test_preds.append(frozen_submission)
    clock.log("Frozen-path test predictions ready")

    # ------------------------------------------------------------------
    # Phase 4: Optional fine-tune on one fold
    # ------------------------------------------------------------------
    finetuned_test_preds: list[pd.DataFrame] | None = None
    if ENABLE_FINETUNE and not skip_finetune and clock.remaining > FINETUNE_BUDGET_SEC * 0.5:
        clock.log(f"Phase 4: fine-tuning backbone (fold {FINETUNE_FOLD})")
        merged = labels_df.merge(folds_df, on="StudyInstanceUID", how="inner")
        ft_train_ids = (
            merged.loc[merged["fold"] != FINETUNE_FOLD, "StudyInstanceUID"].astype(str).tolist()
        )
        ft_train_ids = [u for u in ft_train_ids if u in train_embeddings]

        ft_cfg = FinetuneConfig(
            budget_sec=min(FINETUNE_BUDGET_SEC, clock.remaining * 0.85),
            image_size=image_size,
            seed=SEEDS[0],
        )
        ft_model = run_finetune_fold(
            ft_train_ids,
            labels_df,
            series_df,
            paths.train_dicom_root,
            encoder,
            config=ft_cfg,
            output_dir=paths.output_dir / "finetune",
        )
        ft_pred = finetune_predict_test(
            ft_model,
            test_ids,
            series_df,
            paths.test_dicom_root,
            image_size=image_size,
            device=ft_cfg.device,
        )
        finetuned_test_preds = [ft_pred]
        clock.log("Fine-tuned test predictions ready")
    else:
        clock.log("Phase 4: fine-tune skipped (budget or disabled)")

    # ------------------------------------------------------------------
    # Phase 5: Rank-blend frozen + fine-tuned
    # ------------------------------------------------------------------
    clock.log("Phase 5: rank ensemble")
    ensemble_cfg = EnsembleConfig(
        frozen_weight=FROZEN_BLEND_WEIGHT,
        finetuned_weight=FINETUNED_BLEND_WEIGHT,
    )
    submission_path = paths.output_dir / "submission.csv"
    final_preds = build_submission(
        frozen_test_preds,
        finetuned_test_preds,
        config=ensemble_cfg,
        output_path=submission_path,
    )

    # ------------------------------------------------------------------
    # Phase 6: Done
    # ------------------------------------------------------------------
    clock.log(f"Phase 6: submission written -> {submission_path}")
    logger.info("Target columns: %s", ", ".join(TARGETS))
    logger.info("Submission shape: %s", final_preds.shape)
    print(f"\nDone in {clock.elapsed:.0f}s. Submission: {submission_path}")


if __name__ == "__main__":
    main()
