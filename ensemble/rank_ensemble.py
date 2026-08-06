"""Rank-based ensemble and submission writing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labels._common import TARGETS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_FROZEN_WEIGHT: float = 0.6
DEFAULT_FINETUNED_WEIGHT: float = 0.4


@dataclass
class EnsembleConfig:
    """Rank ensemble configuration."""

    frozen_weight: float = DEFAULT_FROZEN_WEIGHT
    finetuned_weight: float = DEFAULT_FINETUNED_WEIGHT
    average_seeds: bool = True


def predictions_to_ranks(df: pd.DataFrame, targets: list[str] | None = None) -> pd.DataFrame:
    """Convert per-target predictions to ranks (higher prediction -> higher rank)."""
    targets = targets or TARGETS
    out = df[["StudyInstanceUID"]].copy()
    for t in targets:
        out[t] = df[t].rank(method="average", ascending=True).astype(np.float64)
    return out


def average_rank_predictions(pred_dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Rank-average multiple prediction DataFrames."""
    if not pred_dfs:
        raise ValueError("No prediction DataFrames provided")
    if len(pred_dfs) == 1:
        return pred_dfs[0].copy()

    base = pred_dfs[0][["StudyInstanceUID"]].copy()
    rank_dfs = [predictions_to_ranks(df) for df in pred_dfs]
    merged = base.copy()
    for t in TARGETS:
        rank_stack = np.stack([r[t].values for r in rank_dfs], axis=0)
        merged[t] = rank_stack.mean(axis=0)
    # Re-rank averaged ranks for submission consistency
    for t in TARGETS:
        merged[t] = merged[t].rank(method="average", ascending=True)
    return merged


def blend_frozen_finetuned(
    frozen_preds: pd.DataFrame,
    finetuned_preds: pd.DataFrame | None,
    config: EnsembleConfig | None = None,
) -> pd.DataFrame:
    """
    Blend frozen-path and fine-tuned-path predictions via rank averaging.

    If finetuned_preds is None, returns rank-normalized frozen predictions.
    """
    cfg = config or EnsembleConfig()
    frozen_rank = predictions_to_ranks(frozen_preds)
    if finetuned_preds is None or finetuned_preds.empty:
        return frozen_rank

    ft_rank = predictions_to_ranks(finetuned_preds)
    merged = frozen_rank.merge(ft_rank, on="StudyInstanceUID", suffixes=("_f", "_t"))
    out = merged[["StudyInstanceUID"]].copy()
    w_f = cfg.frozen_weight
    w_t = cfg.finetuned_weight
    total_w = w_f + w_t
    for t in TARGETS:
        blended = (w_f * merged[f"{t}_f"] + w_t * merged[f"{t}_t"]) / total_w
        out[t] = blended.rank(method="average", ascending=True)
    return out


def average_seed_predictions(
    pred_dfs: list[pd.DataFrame],
    *,
    use_ranks: bool = True,
) -> pd.DataFrame:
    """Average predictions (or ranks) across multiple seeds."""
    if not pred_dfs:
        raise ValueError("No seed predictions provided")
    uids = pred_dfs[0]["StudyInstanceUID"].astype(str).tolist()
    out = pd.DataFrame({"StudyInstanceUID": uids})
    for t in TARGETS:
        stack = np.stack([df.set_index("StudyInstanceUID").loc[uids, t].values for df in pred_dfs], axis=0)
        if use_ranks:
            rank_stack = np.stack([pd.Series(row).rank(method="average").values for row in stack], axis=0)
            out[t] = rank_stack.mean(axis=0)
        else:
            out[t] = stack.mean(axis=0)
    return out


def write_submission(predictions: pd.DataFrame, output_path: Path) -> Path:
    """
    Write submission.csv: StudyInstanceUID + 12 target columns.

    Values are rank-based scores suitable for AUC evaluation.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["StudyInstanceUID", *TARGETS]
    missing = [c for c in cols if c not in predictions.columns]
    if missing:
        raise ValueError(f"Missing submission columns: {missing}")
    sub = predictions[cols].copy()
    sub.to_csv(output_path, index=False)
    logger.info("Wrote submission to %s (%d rows)", output_path, len(sub))
    return output_path


def build_submission(
    frozen_test_preds: list[pd.DataFrame],
    finetuned_test_preds: list[pd.DataFrame] | None = None,
    config: EnsembleConfig | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Full ensemble pipeline: multi-seed averaging + frozen/finetuned blend.

    Parameters
    ----------
    frozen_test_preds
        List of test prediction DataFrames (one per seed or fold model).
    finetuned_test_preds
        Optional fine-tuned path predictions.
    """
    cfg = config or EnsembleConfig()
    frozen_avg = average_seed_predictions(frozen_test_preds, use_ranks=True)
    ft_avg = None
    if finetuned_test_preds:
        ft_avg = average_seed_predictions(finetuned_test_preds, use_ranks=True)
    final = blend_frozen_finetuned(frozen_avg, ft_avg, cfg)
    if output_path is not None:
        write_submission(final, output_path)
    return final
