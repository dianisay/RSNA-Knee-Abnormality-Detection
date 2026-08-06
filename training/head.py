"""Per-target attention-pooled MIL classification head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from imaging.constants import FEATURE_DIM
from labels._common import TARGETS

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_HIDDEN_DIM: int = 512
DEFAULT_DROPOUT: float = 0.2
N_TARGETS: int = len(TARGETS)


@dataclass
class HeadConfig:
    """Configuration for the MIL classification head."""

    embed_dim: int = FEATURE_DIM
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    dropout: float = DEFAULT_DROPOUT
    n_targets: int = N_TARGETS
    n_slots: int = 5
    use_slot_stats: bool = True


class TargetAttentionHead(nn.Module):
    """Single-target attention pooling + 2-layer MLP."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.Linear(embed_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Parameters
        ----------
        x : Tensor
            (batch, n_slices, embed_dim)
        mask : Tensor, optional
            (batch, n_slices) with 1 for valid slices, 0 for padding.
        """
        logits = self.attention(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(mask <= 0, -1e4)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
        return self.mlp(pooled).squeeze(-1)


class MultiTargetMILHead(nn.Module):
    """
    Per-target attention-pooled MIL head over study slice embeddings.

    Optionally augments slice features with per-slot mean/max statistics before
    the attention layer.
    """

    def __init__(self, config: HeadConfig | None = None) -> None:
        super().__init__()
        self.config = config or HeadConfig()
        cfg = self.config

        input_dim = cfg.embed_dim
        if cfg.use_slot_stats:
            # Per-slot mean + max concatenated as extra virtual slices.
            input_dim = cfg.embed_dim  # attention still on slice dim

        self.use_slot_stats = cfg.use_slot_stats
        self.n_slots = cfg.n_slots
        self.embed_dim = cfg.embed_dim

        self.heads = nn.ModuleList(
            [
                TargetAttentionHead(cfg.embed_dim, cfg.hidden_dim, cfg.dropout)
                for _ in range(cfg.n_targets)
            ]
        )

    def _append_slot_stats(self, x: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """Append per-slot mean and max as additional tokens."""
        b, n, d = x.shape
        if n == 0:
            return x, mask

        slices_per_slot = max(1, n // self.n_slots)
        stats: list[Tensor] = []
        stat_masks: list[Tensor] = []
        for s in range(self.n_slots):
            start = s * slices_per_slot
            end = min(n, (s + 1) * slices_per_slot) if s < self.n_slots - 1 else n
            slot_x = x[:, start:end, :]
            if slot_x.shape[1] == 0:
                continue
            if mask is not None:
                slot_m = mask[:, start:end]
                denom = slot_m.sum(dim=1, keepdim=True).clamp(min=1.0)
                mean = (slot_x * slot_m.unsqueeze(-1)).sum(dim=1) / denom
                masked_x = slot_x.masked_fill(slot_m.unsqueeze(-1) <= 0, -1e4)
                mx = masked_x.max(dim=1).values
                valid = (slot_m.sum(dim=1) > 0).float()
            else:
                mean = slot_x.mean(dim=1)
                mx = slot_x.max(dim=1).values
                valid = torch.ones(b, device=x.device)
            stats.extend([mean.unsqueeze(1), mx.unsqueeze(1)])
            stat_masks.extend([valid.unsqueeze(1), valid.unsqueeze(1)])

        if not stats:
            return x, mask

        stats_t = torch.cat(stats, dim=1)
        x_aug = torch.cat([x, stats_t], dim=1)
        if mask is not None:
            mask_aug = torch.cat([mask] + stat_masks, dim=1)
        else:
            mask_aug = None
        return x_aug, mask_aug

    def flatten_study_embeddings(self, emb: Tensor) -> tuple[Tensor, Tensor]:
        """
        Flatten (batch, n_slots, max_slices, dim) -> (batch, n_tokens, dim).

        Returns token tensor and validity mask.
        """
        b, n_slots, max_slices, d = emb.shape
        flat = emb.reshape(b, n_slots * max_slices, d)
        norms = flat.norm(dim=-1)
        mask = (norms > 1e-6).float()
        return flat, mask

    def forward(
        self,
        embeddings: Tensor,
        *,
        flat_input: bool = False,
        mask: Tensor | None = None,
    ) -> Tensor:
        """
        Parameters
        ----------
        embeddings : Tensor
            Either (B, n_slots, max_slices, embed_dim) or (B, n_slices, embed_dim)
            when flat_input=True.
        """
        if not flat_input:
            x, mask = self.flatten_study_embeddings(embeddings)
        else:
            x = embeddings

        if self.use_slot_stats:
            x, mask = self._append_slot_stats(x, mask)

        preds = torch.stack([head(x, mask) for head in self.heads], dim=1)
        return preds

    def predict_proba(self, embeddings: Tensor, **kwargs) -> Tensor:
        return torch.sigmoid(self.forward(embeddings, **kwargs))


def build_head(config: HeadConfig | None = None) -> MultiTargetMILHead:
    return MultiTargetMILHead(config)
