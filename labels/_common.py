"""Shared constants and utilities for the RSNA knee label pipeline."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

TARGETS: list[str] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]

GOLD_WEIGHT = 8.0
DEFAULT_WEIGHT = 1.0

# Turkish dotted/dotless i must be folded before casefolding.
_PRE = str.maketrans(
    {
        "ı": "i",
        "İ": "i",
        "I": "i",
        "ß": "ss",
        "đ": "d",
        "Đ": "d",
        "ø": "o",
        "Ø": "o",
        "æ": "ae",
        "Æ": "ae",
    }
)

_STOPWORDS: dict[str, tuple[str, ...]] = {
    "en": ("the", "and", "with", "without", "no", "not", "is", "are", "of", "in"),
    "es": ("de", "la", "el", "en", "con", "sin", "no", "del", "los", "las"),
    "fr": ("de", "la", "le", "en", "avec", "sans", "pas", "du", "des", "est"),
    "nl": ("de", "het", "en", "van", "met", "zonder", "niet", "geen", "is", "zijn"),
    "de": ("der", "die", "das", "und", "mit", "ohne", "nicht", "keine", "ist", "sind"),
    "tr": ("ve", "ile", "icin", "degil", "yok", "olan", "olarak", "bulunmaktadir", "izlen"),
    "hr": ("i", "u", "na", "je", "nije", "nema", "bez", "sa", "od", "su"),
    "el": ("και", "με", "χωρις", "δεν", "είναι", "της", "του", "στο", "στη", "από"),
    "bg": ("и", "на", "не", "без", "с", "в", "е", "са", "от", "за"),
}

_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


def normalize_report_text(text: str) -> str:
    """Fold case, diacritics, and separators for hashing and matching."""
    if not isinstance(text, str):
        return ""
    text = text.translate(_PRE).lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u00ad", "")
    text = re.sub(r"[_\-/\\]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def report_hash(text: str) -> str:
    """SHA-1 hash of normalized report text for leakage-proof grouping."""
    normalized = normalize_report_text(text)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def detect_language(text: str) -> str:
    """Detect report language from script and stopword counts."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"
    if _GREEK_RE.search(text):
        return "el"
    if _CYRILLIC_RE.search(text):
        return "bg"

    norm = normalize_report_text(text)
    words = set(re.findall(r"[a-z]{2,}", norm))
    scores: dict[str, int] = {}
    for lang, stops in _STOPWORDS.items():
        if lang in ("el", "bg"):
            continue
        scores[lang] = sum(1 for w in stops if w in words)

    if not scores:
        return "unknown"
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_lang, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if best_score >= 3 and best_score >= runner_up + 2:
        return best_lang
    return "unknown"


def target_to_columns(target: str) -> tuple[str, str, str]:
    """Return (score_col, conf_col, mentioned_col) for a target."""
    slug = (
        target.replace(" ", "_")
        .replace("'", "")
        .replace("/", "_")
    )
    return f"score_{slug}", f"conf_{slug}", f"mentioned_{slug}"


def labels_to_dataframe(
    study_ids: Iterable[str],
    labels: list[dict[str, dict[str, float | bool]]],
) -> pd.DataFrame:
    """Convert list of per-study label dicts to a wide DataFrame."""
    rows: list[dict] = []
    for uid, study_labels in zip(study_ids, labels, strict=True):
        row: dict = {"StudyInstanceUID": uid}
        for target in TARGETS:
            score_col, conf_col, mention_col = target_to_columns(target)
            entry = study_labels.get(target, {"score": 0.0, "confidence": 0.05, "mentioned": False})
            row[score_col] = float(entry["score"])
            row[conf_col] = float(entry["confidence"])
            row[mention_col] = bool(entry["mentioned"])
        rows.append(row)
    return pd.DataFrame(rows)


def gold_mask(df: pd.DataFrame) -> pd.Series:
    """True for studies with all 12 gold label columns present."""
    cols = [c for c in TARGETS if c in df.columns]
    if len(cols) != len(TARGETS):
        return pd.Series(False, index=df.index)
    return df[TARGETS].notna().all(axis=1)


def study_gold_flags(labels_df: pd.DataFrame) -> dict[str, bool]:
    """
    Map StudyInstanceUID -> gold flag for training loss weighting.

    Prefers the ``gold_weight`` column from the label ensemble pipeline;
    falls back to raw gold label columns when present (e.g. train.csv).
    """
    uids = labels_df["StudyInstanceUID"].astype(str)
    if "gold_weight" in labels_df.columns:
        flags = labels_df["gold_weight"].astype(float) > DEFAULT_WEIGHT
        return {uid: bool(flag) for uid, flag in zip(uids, flags.values, strict=False)}
    mask = gold_mask(labels_df)
    return {uid: bool(flag) for uid, flag in zip(uids, mask.values, strict=False)}


def validate_against_gold(
    labels_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    score_prefix: str = "score_",
) -> pd.DataFrame:
    """Compute per-target AUC against gold-labeled studies."""
    merged = train_df[["StudyInstanceUID", *TARGETS]].merge(
        labels_df,
        on="StudyInstanceUID",
        how="inner",
    )
    mask = merged[TARGETS].notna().all(axis=1)
    gold = merged.loc[mask]
    if gold.empty:
        logger.warning("No gold-labeled studies found for validation.")
        return pd.DataFrame(columns=["target", "auc", "n_pos", "n_neg", "n_total"])

    rows: list[dict] = []
    for target in TARGETS:
        slug = target.replace(" ", "_").replace("'", "")
        score_col = f"{score_prefix}{slug}"
        if score_col not in gold.columns:
            logger.warning("Missing score column %s", score_col)
            continue
        y = gold[target].astype(int).values
        scores = gold[score_col].astype(float).values
        if len(np.unique(y)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y, scores))
        rows.append(
            {
                "target": target,
                "auc": auc,
                "n_pos": int(y.sum()),
                "n_neg": int(len(y) - y.sum()),
                "n_total": int(len(y)),
            }
        )
    return pd.DataFrame(rows)


def print_validation_results(results: pd.DataFrame) -> None:
    """Pretty-print validation AUC table."""
    if results.empty:
        print("No validation results.")
        return
    print("\nGold-label validation (sanity gauge, n≈58):")
    print("-" * 60)
    for _, row in results.iterrows():
        auc = row["auc"]
        auc_str = f"{auc:.3f}" if pd.notna(auc) else "n/a"
        print(
            f"  {row['target']:<20} AUC={auc_str}  "
            f"(pos={row['n_pos']}, neg={row['n_neg']})"
        )
    macro = results["auc"].mean(skipna=True)
    print("-" * 60)
    print(f"  Macro AUC: {macro:.3f}")


def default_train_path() -> Path:
    """Common train.csv locations."""
    candidates = [
        Path("train.csv"),
        Path("data/train.csv"),
        Path("../data/train.csv"),
        Path("/kaggle/input/competitions/rsna-knee-abnormality-detection/train.csv"),
        Path("/kaggle/input/rsna-knee-abnormality-detection/train.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return Path("train.csv")
