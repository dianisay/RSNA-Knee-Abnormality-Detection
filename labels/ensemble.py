"""Label ensemble and leakage-proof cross-validation fold builder."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from labels._common import (
    DEFAULT_WEIGHT,
    GOLD_WEIGHT,
    TARGETS,
    default_train_path,
    detect_language,
    gold_mask,
    report_hash,
    target_to_columns,
)

logger = logging.getLogger(__name__)


def rank_average_series(a: pd.Series, b: pd.Series) -> pd.Series:
    """Rank-average two score series, returning values in (0, 1]."""
    n = len(a)
    if n == 0:
        return a
    ranks = (a.rank(method="average") + b.rank(method="average")) / 2.0
    return ranks / n


def ensemble_labels(
    llm_df: pd.DataFrame,
    rules_df: pd.DataFrame,
) -> pd.DataFrame:
    """Rank-average LLM and rule-based label scores per target."""
    merged = llm_df.merge(rules_df, on="StudyInstanceUID", suffixes=("_llm", "_rules"))
    out = merged[["StudyInstanceUID"]].copy()

    for target in TARGETS:
        score_col, conf_col, mention_col = target_to_columns(target)
        llm_score = f"{score_col}_llm"
        rules_score = f"{score_col}_rules"
        llm_conf = f"{conf_col}_llm"
        rules_conf = f"{conf_col}_rules"
        llm_mention = f"{mention_col}_llm"
        rules_mention = f"{mention_col}_rules"

        if llm_score not in merged.columns or rules_score not in merged.columns:
            raise KeyError(f"Missing score columns for target {target}")

        out[score_col] = rank_average_series(merged[llm_score], merged[rules_score])
        out[conf_col] = merged[[llm_conf, rules_conf]].max(axis=1)
        out[mention_col] = merged[[llm_mention, rules_mention]].any(axis=1)

    return out


def build_folds(
    train_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    stratify_language: bool = True,
    random_state: int = 42,
    report_col: str = "Report",
) -> pd.DataFrame:
    """Build leakage-proof folds grouped by report hash."""
    df = train_df[["StudyInstanceUID", report_col]].copy()
    df["report_hash"] = df[report_col].fillna("").map(report_hash)
    df["language"] = df[report_col].fillna("").map(detect_language)

    groups = df["report_hash"].values
    if stratify_language:
        labels = df["language"].values
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        split_iter = splitter.split(df, labels, groups=groups)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(df, groups=groups)

    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(split_iter):
        df.iloc[val_idx, df.columns.get_loc("fold")] = fold_idx

    if (df["fold"] < 0).any():
        raise RuntimeError("Some studies were not assigned to a fold.")

    return df[["StudyInstanceUID", "fold", "report_hash", "language"]]


def add_gold_weights(labels_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Add gold_weight column: 8.0 for gold-labeled studies, 1.0 otherwise."""
    out = labels_df.copy()
    gold_uids = set(train_df.loc[gold_mask(train_df), "StudyInstanceUID"].astype(str))
    out["gold_weight"] = out["StudyInstanceUID"].astype(str).map(
        lambda uid: GOLD_WEIGHT if uid in gold_uids else DEFAULT_WEIGHT
    )
    return out


def run_ensemble(
    llm_path: Path,
    rules_path: Path,
    train_path: Path,
    output_labels: Path,
    output_folds: Path,
    *,
    n_splits: int = 5,
    stratify_language: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full ensemble pipeline."""
    logger.info("Loading LLM labels from %s", llm_path)
    llm_df = pd.read_parquet(llm_path)
    logger.info("Loading rule labels from %s", rules_path)
    rules_df = pd.read_parquet(rules_path)
    logger.info("Loading train metadata from %s", train_path)
    train_df = pd.read_csv(train_path)

    labels = ensemble_labels(llm_df, rules_df)
    labels = add_gold_weights(labels, train_df)

    folds = build_folds(
        train_df,
        n_splits=n_splits,
        stratify_language=stratify_language,
    )

    output_labels.parent.mkdir(parents=True, exist_ok=True)
    output_folds.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(output_labels, index=False)
    folds.to_parquet(output_folds, index=False)

    n_gold = int((labels["gold_weight"] > DEFAULT_WEIGHT).sum())
    n_unique_hashes = folds["report_hash"].nunique()
    logger.info(
        "Wrote %s (%d rows, %d gold-weighted) and %s (%d folds, %d unique report hashes)",
        output_labels,
        len(labels),
        n_gold,
        output_folds,
        n_splits,
        n_unique_hashes,
    )
    return labels, folds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ensemble LLM + rule labels and build CV folds")
    parser.add_argument("--llm", type=Path, default=Path("labels_llm.parquet"), help="LLM labels parquet")
    parser.add_argument("--rules", type=Path, default=Path("labels_rules.parquet"), help="Rule labels parquet")
    parser.add_argument("--train", type=Path, default=default_train_path(), help="train.csv for folds/weights")
    parser.add_argument("--output-labels", type=Path, default=Path("labels_ensemble.parquet"))
    parser.add_argument("--output-folds", type=Path, default=Path("folds.parquet"))
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument(
        "--no-stratify-language",
        action="store_true",
        help="Disable language-stratified GroupKFold",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    for path, name in [(args.llm, "LLM"), (args.rules, "rules"), (args.train, "train")]:
        if not path.exists():
            logger.error("%s file not found: %s", name, path)
            return 1

    run_ensemble(
        args.llm,
        args.rules,
        args.train,
        args.output_labels,
        args.output_folds,
        n_splits=args.folds,
        stratify_language=not args.no_stratify_language,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
