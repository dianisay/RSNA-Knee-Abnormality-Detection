"""Training loop: grouped CV, embedding dataset, EMA, multi-seed."""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from imaging.constants import FEATURE_DIM
from imaging.encoder import StudyEmbeddingCache, load_study_embeddings
from labels._common import GOLD_WEIGHT, TARGETS, study_gold_flags
from training.head import HeadConfig, MultiTargetMILHead
from training.losses import CombinedLoss, LossConfig, target_conf_columns, target_score_columns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_EPOCHS: int = 18
DEFAULT_LR: float = 2.5e-3
DEFAULT_WEIGHT_DECAY: float = 1e-2
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_NUM_WORKERS: int = 0
DEFAULT_EMA_DECAY: float = 0.995
SLICE_DROPOUT_MIN: float = 0.10
SLICE_DROPOUT_MAX: float = 0.20
DEFAULT_N_FOLDS: int = 5
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456)
DEFAULT_TRAIN_BUDGET_SEC: float = 2_400.0
DEFAULT_RIDGE_C: float = 1.0


@dataclass
class TrainerConfig:
    """Frozen-head training configuration."""

    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS
    ema_decay: float = DEFAULT_EMA_DECAY
    slice_dropout_min: float = SLICE_DROPOUT_MIN
    slice_dropout_max: float = SLICE_DROPOUT_MAX
    n_folds: int = DEFAULT_N_FOLDS
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    budget_sec: float = DEFAULT_TRAIN_BUDGET_SEC
    use_ridge_head: bool = False
    ridge_c: float = DEFAULT_RIDGE_C
    head: HeadConfig = field(default_factory=HeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class EmbeddingStudyDataset(Dataset):
    """Dataset of cached study embeddings with pseudo-labels."""

    def __init__(
        self,
        study_ids: list[str],
        labels_df: pd.DataFrame,
        embeddings: dict[str, np.ndarray],
        *,
        augment: bool = False,
        slice_dropout_range: tuple[float, float] = (SLICE_DROPOUT_MIN, SLICE_DROPOUT_MAX),
    ) -> None:
        self.study_ids = study_ids
        self.labels_df = labels_df.set_index("StudyInstanceUID")
        self.embeddings = embeddings
        self.augment = augment
        self.slice_dropout_range = slice_dropout_range
        self.score_cols = target_score_columns()
        self.conf_cols = target_conf_columns()
        self._gold_map = study_gold_flags(labels_df)

    def __len__(self) -> int:
        return len(self.study_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        uid = str(self.study_ids[idx])
        emb = self.embeddings[uid].astype(np.float32)
        if self.augment:
            emb = slice_dropout_augment(emb, self.slice_dropout_range)
        row = self.labels_df.loc[uid]
        targets = np.array([float(row[c]) for c in self.score_cols], dtype=np.float32)
        weights = np.array([float(row[c]) for c in self.conf_cols], dtype=np.float32)
        is_gold = bool(self._gold_map.get(uid, False))
        return {
            "study_uid": uid,
            "embeddings": torch.from_numpy(emb),
            "targets": torch.from_numpy(targets),
            "weights": torch.from_numpy(weights),
            "gold": torch.tensor(is_gold, dtype=torch.bool),
        }


def slice_dropout_augment(
    emb: np.ndarray,
    dropout_range: tuple[float, float] = (SLICE_DROPOUT_MIN, SLICE_DROPOUT_MAX),
) -> np.ndarray:
    """Randomly zero 10-20% of slice embeddings."""
    out = emb.copy()
    rate = np.random.uniform(*dropout_range)
    n_slots, n_slices, _ = out.shape
    n_total = n_slots * n_slices
    n_drop = int(round(n_total * rate))
    if n_drop <= 0:
        return out
    flat_idx = np.random.choice(n_total, size=n_drop, replace=False)
    for fi in flat_idx:
        s, sl = divmod(int(fi), n_slices)
        out[s, sl] = 0.0
    return out


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "study_uid": [b["study_uid"] for b in batch],
        "embeddings": torch.stack([b["embeddings"] for b in batch]),
        "targets": torch.stack([b["targets"] for b in batch]),
        "weights": torch.stack([b["weights"] for b in batch]),
        "gold": torch.stack([b["gold"] for b in batch]),
    }


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = DEFAULT_EMA_DECAY) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s_param, param in zip(self.shadow.parameters(), model.parameters(), strict=True):
            s_param.lerp_(param.data, 1.0 - self.decay)

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow.state_dict())


def cosine_lr(epoch: int, total_epochs: int, base_lr: float, min_lr: float = 1e-6) -> float:
    if total_epochs <= 1:
        return base_lr
    progress = epoch / max(total_epochs - 1, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * progress))


def load_folds(folds_path: Path) -> pd.DataFrame:
    """Load fold assignments from folds.parquet."""
    df = pd.read_parquet(folds_path)
    required = {"StudyInstanceUID", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"folds.parquet missing columns: {sorted(missing)}")
    return df


def load_embeddings_from_cache(
    study_ids: list[str],
    cache_dir: Path,
    image_size: int,
) -> dict[str, np.ndarray]:
    cache = StudyEmbeddingCache(cache_dir, image_size)
    out: dict[str, np.ndarray] = {}
    for uid in study_ids:
        emb = cache.get(uid)
        if emb is not None:
            out[uid] = emb
    return out


@torch.no_grad()
def predict_studies(
    model: MultiTargetMILHead,
    embeddings: dict[str, np.ndarray],
    device: str,
    batch_size: int = 32,
) -> pd.DataFrame:
    model.eval()
    uids = list(embeddings.keys())
    preds: list[np.ndarray] = []
    for start in range(0, len(uids), batch_size):
        batch_uids = uids[start : start + batch_size]
        batch_emb = torch.stack(
            [torch.from_numpy(embeddings[u].astype(np.float32)) for u in batch_uids]
        ).to(device)
        logits = model(batch_emb)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds.append(probs)
    all_preds = np.concatenate(preds, axis=0)
    data = {"StudyInstanceUID": uids}
    for i, target in enumerate(TARGETS):
        data[target] = all_preds[:, i]
    return pd.DataFrame(data)


def _pool_study_features(emb: np.ndarray) -> np.ndarray:
    """Mean-pool slice embeddings to a single study vector."""
    flat = emb.reshape(-1, emb.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    valid = flat[norms > 1e-6]
    if valid.size == 0:
        return np.zeros(emb.shape[-1], dtype=np.float32)
    return valid.mean(axis=0).astype(np.float32)


class RidgeStudyHead:
    """Lightweight per-target logistic ridge head for the efficiency track."""

    def __init__(self, n_targets: int = len(TARGETS), c: float = DEFAULT_RIDGE_C) -> None:
        from sklearn.linear_model import LogisticRegression

        self.n_targets = n_targets
        self.models = [
            LogisticRegression(C=c, max_iter=500, solver="lbfgs", class_weight=None)
            for _ in range(n_targets)
        ]

    def fit(
        self,
        train_ids: list[str],
        labels_df: pd.DataFrame,
        embeddings: dict[str, np.ndarray],
        gold_flags: dict[str, bool],
    ) -> None:
        score_cols = target_score_columns()
        conf_cols = target_conf_columns()
        labels = labels_df.set_index("StudyInstanceUID")
        x_rows: list[np.ndarray] = []
        y_rows: list[list[float]] = []
        w_rows: list[list[float]] = []
        for uid in train_ids:
            if uid not in embeddings:
                continue
            row = labels.loc[uid]
            x_rows.append(_pool_study_features(embeddings[uid]))
            y_rows.append([float(row[c]) for c in score_cols])
            weights = [float(row[c]) for c in conf_cols]
            if gold_flags.get(uid, False):
                weights = [w * GOLD_WEIGHT for w in weights]
            w_rows.append(weights)

        if not x_rows:
            raise ValueError("No training studies with embeddings for ridge head.")

        x = np.stack(x_rows, axis=0)
        y = np.array(y_rows, dtype=np.float32)
        w = np.array(w_rows, dtype=np.float32)

        for t, model in enumerate(self.models):
            y_t = (y[:, t] >= 0.5).astype(int)
            if len(np.unique(y_t)) < 2:
                model.classes_ = np.array([0, 1])
                model.coef_ = np.zeros((1, x.shape[1]))
                model.intercept_ = np.array([0.0])
                continue
            model.fit(x, y_t, sample_weight=w[:, t])

    def predict_proba(self, embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
        uids = list(embeddings.keys())
        x = np.stack([_pool_study_features(embeddings[u]) for u in uids], axis=0)
        preds = np.zeros((len(uids), self.n_targets), dtype=np.float64)
        for t, model in enumerate(self.models):
            if hasattr(model, "coef_") and model.coef_ is not None:
                preds[:, t] = model.predict_proba(x)[:, 1]
            else:
                preds[:, t] = 0.5
        out = pd.DataFrame({"StudyInstanceUID": uids})
        for i, target in enumerate(TARGETS):
            out[target] = preds[:, i]
        return out


def train_ridge_fold(
    fold: int,
    train_ids: list[str],
    val_ids: list[str],
    labels_df: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    config: TrainerConfig,
    *,
    seed: int,
    output_dir: Path | None = None,
) -> tuple[RidgeStudyHead, pd.DataFrame]:
    """Train sklearn ridge/logistic head on one fold."""
    del seed  # deterministic sklearn solver
    gold_flags = study_gold_flags(labels_df)
    head = RidgeStudyHead(c=config.ridge_c)
    head.fit(train_ids, labels_df, embeddings, gold_flags)

    val_preds = (
        head.predict_proba({u: embeddings[u] for u in val_ids})
        if val_ids
        else pd.DataFrame(columns=["StudyInstanceUID", *TARGETS])
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        val_preds.to_csv(output_dir / f"oof_fold{fold}_ridge.csv", index=False)

    logger.info("Fold %d ridge head done (train=%d val=%d)", fold, len(train_ids), len(val_ids))
    return head, val_preds


def train_one_fold(
    fold: int,
    train_ids: list[str],
    val_ids: list[str],
    labels_df: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    config: TrainerConfig,
    *,
    seed: int,
    output_dir: Path | None = None,
    deadline: float | None = None,
) -> tuple[MultiTargetMILHead | RidgeStudyHead, pd.DataFrame, pd.DataFrame]:
    """Train head on one fold and return model + val predictions + history."""
    if config.use_ridge_head:
        head, val_preds = train_ridge_fold(
            fold, train_ids, val_ids, labels_df, embeddings, config, seed=seed, output_dir=output_dir
        )
        return head, val_preds, pd.DataFrame()

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = config.device
    train_ds = EmbeddingStudyDataset(train_ids, labels_df, embeddings, augment=True)
    val_ds = EmbeddingStudyDataset(val_ids, labels_df, embeddings, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_batch,
    )

    model = MultiTargetMILHead(config.head).to(device)
    loss_fn = CombinedLoss(config.loss)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    ema = EMA(model, decay=config.ema_decay)

    history: list[dict[str, float]] = []
    start = time.time()

    for epoch in range(config.epochs):
        if deadline is not None and time.time() >= deadline:
            logger.warning("Training budget reached at fold %d epoch %d", fold, epoch)
            break

        lr = cosine_lr(epoch, config.epochs, config.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            emb = batch["embeddings"].to(device)
            targets = batch["targets"].to(device)
            weights = batch["weights"].to(device)
            gold = batch["gold"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(emb)
            losses = loss_fn(logits, targets, weights, gold_mask=gold)
            losses["total"].backward()
            optimizer.step()
            ema.update(model)
            epoch_loss += float(losses["total"].item())
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "loss": avg_loss, "lr": lr})
        logger.info("Fold %d seed %d epoch %d loss=%.4f lr=%.2e", fold, seed, epoch, avg_loss, lr)

    ema.copy_to(model)
    val_preds = predict_studies(model, {u: embeddings[u] for u in val_ids}, device)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_dir / f"head_fold{fold}_seed{seed}.pt")
        val_preds.to_csv(output_dir / f"oof_fold{fold}_seed{seed}.csv", index=False)
        with (output_dir / f"history_fold{fold}_seed{seed}.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    elapsed = time.time() - start
    logger.info("Fold %d seed %d done in %.1fs", fold, seed, elapsed)
    return model, val_preds, pd.DataFrame(history)


def run_cross_validation(
    labels_df: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    folds_df: pd.DataFrame,
    config: TrainerConfig | None = None,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Run grouped k-fold training with multi-seed averaging.

    Returns out-of-fold predictions averaged across seeds.
    """
    cfg = config or TrainerConfig()
    cfg = copy.deepcopy(cfg)
    deadline = time.time() + cfg.budget_sec

    merged = labels_df.merge(folds_df, on="StudyInstanceUID", how="inner")
    oof_parts: list[pd.DataFrame] = []

    for fold in range(cfg.n_folds):
        if time.time() >= deadline:
            logger.warning("Global training budget exhausted before fold %d", fold)
            break

        train_ids = merged.loc[merged["fold"] != fold, "StudyInstanceUID"].astype(str).tolist()
        val_ids = merged.loc[merged["fold"] == fold, "StudyInstanceUID"].astype(str).tolist()
        train_ids = [u for u in train_ids if u in embeddings]
        val_ids = [u for u in val_ids if u in embeddings]
        if not train_ids or not val_ids:
            logger.warning("Skipping fold %d due to missing embeddings", fold)
            continue

        seed_preds: list[pd.DataFrame] = []
        for seed in cfg.seeds:
            if time.time() >= deadline:
                break
            _, val_pred, _ = train_one_fold(
                fold,
                train_ids,
                val_ids,
                labels_df,
                embeddings,
                cfg,
                seed=seed,
                output_dir=output_dir,
                deadline=deadline,
            )
            seed_preds.append(val_pred)

        if seed_preds:
            avg = seed_preds[0].copy()
            pred_cols = TARGETS
            avg[pred_cols] = np.mean([p[pred_cols].values for p in seed_preds], axis=0)
            oof_parts.append(avg)

    if not oof_parts:
        return pd.DataFrame(columns=["StudyInstanceUID", *TARGETS])
    return pd.concat(oof_parts, ignore_index=True)


def train_and_predict_test(
    labels_df: pd.DataFrame,
    train_embeddings: dict[str, np.ndarray],
    test_embeddings: dict[str, np.ndarray],
    folds_df: pd.DataFrame,
    config: TrainerConfig | None = None,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Train on all folds (full CV) and produce test predictions averaged over
    fold models and seeds.
    """
    cfg = config or TrainerConfig()
    merged = labels_df.merge(folds_df, on="StudyInstanceUID", how="inner")
    test_ids = list(test_embeddings.keys())
    test_pred_accum = np.zeros((len(test_ids), len(TARGETS)), dtype=np.float64)
    n_models = 0

    for fold in range(cfg.n_folds):
        train_ids = merged.loc[merged["fold"] != fold, "StudyInstanceUID"].astype(str).tolist()
        train_ids = [u for u in train_ids if u in train_embeddings]
        for seed in cfg.seeds:
            model, _, _ = train_one_fold(
                fold,
                train_ids,
                [],
                labels_df,
                train_embeddings,
                cfg,
                seed=seed,
                output_dir=output_dir,
            )
            if isinstance(model, RidgeStudyHead):
                fold_test = model.predict_proba(test_embeddings)
            else:
                fold_test = predict_studies(model, test_embeddings, cfg.device)
            fold_test = fold_test.set_index("StudyInstanceUID").loc[test_ids]
            test_pred_accum += fold_test[TARGETS].values
            n_models += 1

    test_pred_accum /= max(n_models, 1)
    out = pd.DataFrame({"StudyInstanceUID": test_ids})
    for i, t in enumerate(TARGETS):
        out[t] = test_pred_accum[:, i]
    return out
