"""Fine-tuning: unfreeze last N DINOv2 blocks with 2.5D input and dual LR."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from imaging.dicom_preprocessing import (
    SLOT_NAMES,
    PreprocessConfig,
    central_slice_per_slot,
    preprocess_study,
)
from imaging.encoder import DINOv2Encoder
from labels._common import TARGETS, study_gold_flags
from training.head import HeadConfig, MultiTargetMILHead
from training.losses import CombinedLoss, LossConfig, target_conf_columns, target_score_columns
from training.trainer import EMA, collate_batch, cosine_lr, predict_studies

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_UNFREEZE_BLOCKS: int = 4
DEFAULT_ENCODER_LR: float = 1e-5
DEFAULT_HEAD_LR: float = 2.5e-3
DEFAULT_FINETUNE_EPOCHS: int = 8
DEFAULT_WEIGHT_DECAY: float = 1e-2
DEFAULT_BATCH_SIZE: int = 4
DEFAULT_EMA_DECAY: float = 0.995
DEFAULT_FINETUNE_BUDGET_SEC: float = 6_000.0
ROTATION_DEG: float = 5.0
SCALE_RANGE: tuple[float, float] = (0.9, 1.1)
SHIFT_FRACTION: float = 0.05
INTENSITY_JITTER: float = 0.10


@dataclass
class FinetuneConfig:
    """Fine-tuning configuration."""

    unfreeze_blocks: int = DEFAULT_UNFREEZE_BLOCKS
    encoder_lr: float = DEFAULT_ENCODER_LR
    head_lr: float = DEFAULT_HEAD_LR
    epochs: int = DEFAULT_FINETUNE_EPOCHS
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    batch_size: int = DEFAULT_BATCH_SIZE
    ema_decay: float = DEFAULT_EMA_DECAY
    budget_sec: float = DEFAULT_FINETUNE_BUDGET_SEC
    image_size: int = 336
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    head: HeadConfig = field(default_factory=HeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    seed: int = 42


class FinetuneSliceDataset(Dataset):
    """2.5D dataset: one central slice per slot per study."""

    def __init__(
        self,
        study_ids: list[str],
        labels_df: pd.DataFrame,
        series_df: pd.DataFrame,
        dicom_root: Path,
        *,
        image_size: int = 336,
        augment: bool = False,
    ) -> None:
        self.study_ids = study_ids
        self.labels_df = labels_df.set_index("StudyInstanceUID")
        self.series_df = series_df
        self.dicom_root = Path(dicom_root)
        self.pp_config = PreprocessConfig(image_size=image_size)
        self.augment = augment
        self.score_cols = target_score_columns()
        self.conf_cols = target_conf_columns()
        self._gold_map = study_gold_flags(labels_df)

    def __len__(self) -> int:
        return len(self.study_ids)

    def _load_central_slices(self, uid: str) -> np.ndarray:
        tensors = preprocess_study(uid, self.series_df, self.dicom_root, self.pp_config)
        central = central_slice_per_slot(tensors)
        stack = np.stack([central[slot] for slot in SLOT_NAMES], axis=0)
        if self.augment:
            stack = augment_slices(stack)
        return stack.astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        uid = str(self.study_ids[idx])
        slices = self._load_central_slices(uid)
        row = self.labels_df.loc[uid]
        targets = np.array([float(row[c]) for c in self.score_cols], dtype=np.float32)
        weights = np.array([float(row[c]) for c in self.conf_cols], dtype=np.float32)
        return {
            "study_uid": uid,
            "slices": torch.from_numpy(slices),
            "targets": torch.from_numpy(targets),
            "weights": torch.from_numpy(weights),
            "gold": torch.tensor(bool(self._gold_map.get(uid, False)), dtype=torch.bool),
        }


def augment_slices(stack: np.ndarray) -> np.ndarray:
    """
    Augment 5 central slices: rotation, scale, shift, intensity jitter.

    No horizontal or vertical flip (medial/lateral and femoral/tibial semantics).
    """
    import cv2

    out = stack.copy()
    n, h, w = out.shape
    angle = np.random.uniform(-ROTATION_DEG, ROTATION_DEG)
    scale = np.random.uniform(*SCALE_RANGE)
    tx = np.random.uniform(-SHIFT_FRACTION, SHIFT_FRACTION) * w
    ty = np.random.uniform(-SHIFT_FRACTION, SHIFT_FRACTION) * h
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty

    for i in range(n):
        out[i] = cv2.warpAffine(
            out[i],
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        jitter = 1.0 + np.random.uniform(-INTENSITY_JITTER, INTENSITY_JITTER)
        out[i] = np.clip(out[i] * jitter, 0.0, 1.0)
    return out


def collate_finetune_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "study_uid": [b["study_uid"] for b in batch],
        "slices": torch.stack([b["slices"] for b in batch]),
        "targets": torch.stack([b["targets"] for b in batch]),
        "weights": torch.stack([b["weights"] for b in batch]),
        "gold": torch.stack([b["gold"] for b in batch]),
    }


class FinetuneModel(nn.Module):
    """Encoder + MIL head for end-to-end fine-tuning on 2.5D input."""

    def __init__(self, encoder: DINOv2Encoder, head: MultiTargetMILHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, slices: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        slices : (B, n_slots, H, W) grayscale in [0, 1]
        """
        b, n_slots, h, w = slices.shape
        flat = slices.reshape(b * n_slots, h, w)
        feats = self.encoder.encode_slices_tensor(flat, batch_size=b * n_slots)
        feats_t = feats.reshape(b, n_slots, -1)
        emb = feats_t.unsqueeze(2)
        return self.head(emb)


def run_finetune_fold(
    train_ids: list[str],
    labels_df: pd.DataFrame,
    series_df: pd.DataFrame,
    dicom_root: Path,
    encoder: DINOv2Encoder,
    config: FinetuneConfig | None = None,
    output_dir: Path | None = None,
) -> FinetuneModel:
    """Fine-tune on a single fold with budget tracking."""
    cfg = config or FinetuneConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    encoder.unfreeze_last_n_blocks(cfg.unfreeze_blocks)
    for p in encoder.model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    head = MultiTargetMILHead(cfg.head)
    model = FinetuneModel(encoder, head).to(cfg.device)
    loss_fn = CombinedLoss(cfg.loss)
    ema = EMA(model, decay=cfg.ema_decay)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": cfg.encoder_lr},
            {"params": head_params, "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )

    dataset = FinetuneSliceDataset(
        train_ids,
        labels_df,
        series_df,
        dicom_root,
        image_size=cfg.image_size,
        augment=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_finetune_batch,
    )

    deadline = time.time() + cfg.budget_sec
    start = time.time()

    for epoch in range(cfg.epochs):
        if time.time() >= deadline:
            logger.warning("Fine-tune budget exhausted at epoch %d", epoch)
            break

        lr_enc = cosine_lr(epoch, cfg.epochs, cfg.encoder_lr, min_lr=1e-7)
        lr_head = cosine_lr(epoch, cfg.epochs, cfg.head_lr, min_lr=1e-5)
        optimizer.param_groups[0]["lr"] = lr_enc
        optimizer.param_groups[1]["lr"] = lr_head

        model.train()
        epoch_loss = 0.0
        n_batches = 0
        use_amp = cfg.device.startswith("cuda")

        for batch in loader:
            if time.time() >= deadline:
                break
            slices = batch["slices"].to(cfg.device)
            targets = batch["targets"].to(cfg.device)
            weights = batch["weights"].to(cfg.device)
            gold = batch["gold"].to(cfg.device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device.split(":")[0], enabled=use_amp):
                logits = model(slices)
                losses = loss_fn(logits, targets, weights, gold_mask=gold)
            losses["total"].backward()
            optimizer.step()
            ema.update(model)
            epoch_loss += float(losses["total"].item())
            n_batches += 1

        logger.info(
            "Finetune epoch %d loss=%.4f (enc_lr=%.2e head_lr=%.2e)",
            epoch,
            epoch_loss / max(n_batches, 1),
            lr_enc,
            lr_head,
        )

    ema.copy_to(model)
    elapsed = time.time() - start
    logger.info("Fine-tune completed in %.1fs", elapsed)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_dir / "finetuned_model.pt")

    return model


@torch.no_grad()
def finetune_predict_test(
    model: FinetuneModel,
    test_ids: list[str],
    series_df: pd.DataFrame,
    dicom_root: Path,
    image_size: int,
    device: str,
) -> pd.DataFrame:
    """Generate test predictions from a fine-tuned model."""
    model.eval()
    pp = PreprocessConfig(image_size=image_size)
    preds: list[list[float]] = []
    uids: list[str] = []

    for uid in test_ids:
        tensors = preprocess_study(uid, series_df, dicom_root, pp)
        central = central_slice_per_slot(tensors)
        stack = np.stack([central[s] for s in SLOT_NAMES], axis=0)
        sl = torch.from_numpy(stack.astype(np.float32)).unsqueeze(0).to(device)
        logits = model(sl)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
        preds.append(probs.tolist())
        uids.append(uid)

    out = pd.DataFrame({"StudyInstanceUID": uids})
    for i, t in enumerate(TARGETS):
        out[t] = [p[i] for p in preds]
    return out
