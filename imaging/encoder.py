"""DINOv2 slice encoding with caching and wall-clock budget management."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from imaging.constants import (
    DEFAULT_IMAGE_SIZE,
    EMBED_DIM,
    FEATURE_DIM,
    SIZE_LADDER,
    SLOT_NAMES,
    SLOT_SLICE_COUNTS,
)
from imaging.dicom_preprocessing import PreprocessConfig, preprocess_study

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_CHECKPOINT_DIR: str = "dinov2-vits14"
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_ENCODE_BUDGET_SEC: float = 14_000.0


@dataclass
class EncodeConfig:
    """Configuration for DINOv2 encoding."""

    checkpoint_dir: Path = Path(DEFAULT_CHECKPOINT_DIR)
    image_size: int = DEFAULT_IMAGE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    cache_dir: Path | None = None
    budget_sec: float = DEFAULT_ENCODE_BUDGET_SEC
    size_ladder: tuple[int, ...] = SIZE_LADDER


@dataclass
class EncodeBudgetTracker:
    """Track encoding wall time and support early termination / size downshift."""

    budget_sec: float
    start_time: float = field(default_factory=time.time)
    encoded_studies: int = 0
    terminated_early: bool = False

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget_sec - self.elapsed)

    def should_stop(self) -> bool:
        if self.elapsed >= self.budget_sec:
            self.terminated_early = True
            return True
        return False

    def suggest_image_size(self, current: int, ladder: tuple[int, ...]) -> int:
        """Downshift resolution when budget is tight."""
        if self.remaining > self.budget_sec * 0.25:
            return current
        try:
            idx = ladder.index(current)
        except ValueError:
            idx = 0
        if idx + 1 < len(ladder):
            new_size = ladder[idx + 1]
            logger.warning(
                "Budget tight (%.0fs left); downshifting %d -> %d px",
                self.remaining,
                current,
                new_size,
            )
            return new_size
        return current


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 encoder with CLS + mean/max patch pooling."""

    def __init__(self, checkpoint_dir: Path, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False
        self.register_buffer(
            "_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _load_model(self) -> nn.Module:
        try:
            from transformers import Dinov2Model

            model = Dinov2Model.from_pretrained(str(self.checkpoint_dir), local_files_only=True)
            logger.info("Loaded DINOv2 from %s", self.checkpoint_dir)
            return model
        except Exception as exc:  # noqa: BLE001
            logger.warning("transformers load failed (%s); trying torch hub", exc)
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            return model

    @property
    def embed_dim(self) -> int:
        return EMBED_DIM

    @property
    def feature_dim(self) -> int:
        return FEATURE_DIM

    def _prepare_batch(self, slices: np.ndarray) -> Tensor:
        """Grayscale (N,H,W) -> normalized 3-channel tensor."""
        if slices.ndim == 2:
            slices = slices[np.newaxis, ...]
        t = torch.from_numpy(slices).to(self.device)
        if t.ndim == 3:
            t = t.unsqueeze(1)
        t = t.repeat(1, 3, 1, 1)
        t = (t - self._mean) / self._std
        return t

    @torch.inference_mode()
    def encode_slices(
        self,
        slices: np.ndarray | Tensor,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> np.ndarray:
        """Encode slices to (N, FEATURE_DIM) float32."""
        if isinstance(slices, Tensor):
            slices = slices.detach().cpu().numpy()
        if slices.size == 0:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32)

        outputs: list[np.ndarray] = []
        use_amp = self.device.type == "cuda"
        for start in range(0, len(slices), batch_size):
            batch = self._prepare_batch(slices[start : start + batch_size])
            with torch.autocast(device_type=self.device.type, enabled=use_amp, dtype=torch.float16):
                feats = self._forward_features(batch)
            outputs.append(feats.float().cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32)

    @torch.inference_mode()
    def encode_slices_tensor(
        self,
        slices: Tensor,
        batch_size: int | None = None,
    ) -> Tensor:
        """Encode slices tensor (N,H,W) on device, returning (N, FEATURE_DIM)."""
        if slices.numel() == 0:
            return torch.zeros((0, FEATURE_DIM), device=self.device)
        batch_size = batch_size or len(slices)
        outputs: list[Tensor] = []
        use_amp = self.device.type == "cuda"
        for start in range(0, len(slices), batch_size):
            batch = slices[start : start + batch_size]
            if batch.ndim == 3:
                batch = batch.unsqueeze(1)
            batch = batch.repeat(1, 3, 1, 1)
            batch = (batch - self._mean) / self._std
            batch = batch.to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=use_amp, dtype=torch.float16):
                feats = self._forward_features(batch)
            outputs.append(feats.float())
        return torch.cat(outputs, dim=0)

    def _forward_features(self, batch: Tensor) -> Tensor:
        if hasattr(self.model, "forward"):
            out = self.model(pixel_values=batch, return_dict=True)
            if hasattr(out, "last_hidden_state"):
                hidden = out.last_hidden_state
            elif hasattr(out, "pooler_output"):
                cls = out.pooler_output.unsqueeze(1)
                hidden = cls
            else:
                hidden = out[0]
        else:
            hidden = self.model.forward_features(batch)
            if isinstance(hidden, dict):
                hidden = hidden["x_norm_patchtokens"]
                cls = hidden.mean(dim=1, keepdim=True)
                hidden = torch.cat([cls, hidden], dim=1)

        cls_token = hidden[:, 0]
        patch_tokens = hidden[:, 1:]
        patch_mean = patch_tokens.mean(dim=1)
        patch_max = patch_tokens.max(dim=1).values
        return torch.cat([cls_token, patch_mean, patch_max], dim=1)

    def encode_study_tensors(
        self,
        study: dict[str, np.ndarray],
        max_slices_per_slot: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> np.ndarray:
        """
        Encode a preprocessed study.

        Returns
        -------
        np.ndarray
            Shape (n_slots, max_slices, FEATURE_DIM).
        """
        max_slices = max_slices_per_slot or max(
            (v.shape[0] for v in study.values()),
            default=1,
        )
        n_slots = len(SLOT_NAMES)
        out = np.zeros((n_slots, max_slices, FEATURE_DIM), dtype=np.float32)
        for i, slot in enumerate(SLOT_NAMES):
            stack = study.get(slot)
            if stack is None or stack.size == 0:
                continue
            feats = self.encode_slices(stack, batch_size=batch_size)
            n = min(len(feats), max_slices)
            out[i, :n] = feats[:n]
        return out

    def unfreeze_last_n_blocks(self, n: int = 4) -> None:
        """Unfreeze the last N transformer blocks for fine-tuning."""
        blocks = None
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
            blocks = self.model.encoder.layer
        elif hasattr(self.model, "blocks"):
            blocks = self.model.blocks
        if blocks is None:
            logger.warning("Could not locate transformer blocks for unfreezing")
            return
        for p in self.model.parameters():
            p.requires_grad = False
        n = min(n, len(blocks))
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        logger.info("Unfroze last %d transformer blocks", n)


def cache_path(cache_dir: Path, study_uid: str, image_size: int) -> Path:
    return cache_dir / f"{study_uid}_s{image_size}.npz"


def save_study_embeddings(path: Path, embeddings: np.ndarray, meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"embeddings": embeddings.astype(np.float32)}
    if meta:
        payload.update(meta)
    np.savez_compressed(path, **payload)


def load_study_embeddings(path: Path) -> np.ndarray:
    data = np.load(path)
    return data["embeddings"].astype(np.float32)


def encode_study_from_dicom(
    encoder: DINOv2Encoder,
    study_uid: str,
    series_df: Any,
    dicom_root: Path,
    preprocess_config: PreprocessConfig,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """End-to-end: DICOM -> tensors -> embeddings."""
    tensors = preprocess_study(study_uid, series_df, dicom_root, preprocess_config)
    return encoder.encode_study_tensors(tensors, batch_size=batch_size)


class StudyEmbeddingCache:
    """Disk cache wrapper for study-level embeddings."""

    def __init__(self, cache_dir: Path, image_size: int) -> None:
        self.cache_dir = Path(cache_dir)
        self.image_size = image_size
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, study_uid: str) -> np.ndarray | None:
        path = cache_path(self.cache_dir, study_uid, self.image_size)
        if not path.exists():
            return None
        try:
            return load_study_embeddings(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load cache %s: %s", path, exc)
            return None

    def put(self, study_uid: str, embeddings: np.ndarray, meta: dict[str, Any] | None = None) -> Path:
        path = cache_path(self.cache_dir, study_uid, self.image_size)
        save_study_embeddings(path, embeddings, meta)
        return path


def encode_studies_with_budget(
    encoder: DINOv2Encoder,
    study_uids: list[str],
    series_df: Any,
    dicom_root: Path,
    config: EncodeConfig,
    *,
    subsample: bool = False,
    preprocess_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], EncodeBudgetTracker]:
    """
    Encode studies with caching and budget tracking.

    Parameters
    ----------
    subsample
        If True, allow slice-count reduction when budget is exhausted.
    """
    tracker = EncodeBudgetTracker(budget_sec=config.budget_sec)
    cache = StudyEmbeddingCache(config.cache_dir, config.image_size) if config.cache_dir else None
    image_size = config.image_size
    results: dict[str, np.ndarray] = {}

    pp_cfg = PreprocessConfig(
        image_size=image_size,
        subsample_train=subsample,
    )
    if preprocess_overrides:
        for k, v in preprocess_overrides.items():
            setattr(pp_cfg, k, v)

    for i, uid in enumerate(study_uids):
        if tracker.should_stop():
            logger.warning("Encoding budget exhausted after %d studies", i)
            break

        if cache is not None:
            cached = cache.get(uid)
            if cached is not None:
                results[uid] = cached
                tracker.encoded_studies += 1
                continue

        if subsample and tracker.remaining < config.budget_sec * 0.3:
            image_size = tracker.suggest_image_size(image_size, config.size_ladder)
            pp_cfg.image_size = image_size

        emb = encode_study_from_dicom(
            encoder,
            uid,
            series_df,
            dicom_root,
            pp_cfg,
            batch_size=config.batch_size,
        )
        results[uid] = emb
        tracker.encoded_studies += 1

        if cache is not None:
            cache.put(uid, emb, meta={"image_size": image_size})

        if (i + 1) % 25 == 0:
            logger.info(
                "Encoded %d/%d studies (%.0fs elapsed, %.0fs remaining)",
                i + 1,
                len(study_uids),
                tracker.elapsed,
                tracker.remaining,
            )

    return results, tracker
