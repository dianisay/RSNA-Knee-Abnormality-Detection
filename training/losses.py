"""Loss functions: weighted BCE and pairwise ranking (AUC surrogate)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from labels._common import GOLD_WEIGHT, TARGETS

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_BCE_WEIGHT: float = 1.0
DEFAULT_RANK_WEIGHT: float = 0.25
DEFAULT_PAIRS_PER_TARGET: int = 32
RANK_MARGIN: float = 0.0


@dataclass
class LossConfig:
    """Combined loss configuration."""

    bce_weight: float = DEFAULT_BCE_WEIGHT
    rank_weight: float = DEFAULT_RANK_WEIGHT
    pairs_per_target: int = DEFAULT_PAIRS_PER_TARGET
    rank_margin: float = RANK_MARGIN
    gold_weight: float = GOLD_WEIGHT


def weighted_bce_with_logits(
    logits: Tensor,
    targets: Tensor,
    sample_weight: Tensor,
    *,
    gold_mask: Tensor | None = None,
    gold_multiplier: float = GOLD_WEIGHT,
) -> Tensor:
    """
    Binary cross-entropy with per-sample confidence weights.

    Parameters
    ----------
    logits, targets : (B, n_targets)
    sample_weight : (B, n_targets) confidence weights
    gold_mask : (B,) optional bool mask for gold-labeled studies
    """
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weight = sample_weight
    if gold_mask is not None:
        mult = torch.where(
            gold_mask.unsqueeze(1),
            torch.full_like(loss, gold_multiplier),
            torch.ones_like(loss),
        )
        weight = weight * mult
    return (loss * weight).mean()


def _sample_pairs(
    scores: Tensor,
    labels: Tensor,
    n_pairs: int,
) -> tuple[Tensor, Tensor] | None:
    """Sample positive/negative index pairs for one target within a batch."""
    pos_idx = torch.nonzero(labels > 0.5, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(labels <= 0.5, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return None

    n_pairs = min(n_pairs, int(pos_idx.numel() * neg_idx.numel()))
    n_pairs = max(n_pairs, 1)

    pos_pick = pos_idx[torch.randint(0, pos_idx.numel(), (n_pairs,), device=scores.device)]
    neg_pick = neg_idx[torch.randint(0, neg_idx.numel(), (n_pairs,), device=scores.device)]
    return scores[pos_pick], scores[neg_pick]


def pairwise_ranking_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    pairs_per_target: int = DEFAULT_PAIRS_PER_TARGET,
    margin: float = RANK_MARGIN,
) -> Tensor:
    """
    Efficient pairwise ranking loss sampling a fixed number of pairs per target.

    Parameters
    ----------
    logits : (B, n_targets)
    targets : (B, n_targets)
    """
    scores = logits
    n_targets = scores.shape[1]
    losses: list[Tensor] = []

    for t in range(n_targets):
        pairs = _sample_pairs(scores[:, t], targets[:, t], pairs_per_target)
        if pairs is None:
            continue
        pos_s, neg_s = pairs
        losses.append(F.relu(margin - (pos_s - neg_s)).mean())

    if not losses:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    return torch.stack(losses).mean()


class CombinedLoss(torch.nn.Module):
    """Weighted BCE + pairwise ranking with gold study multiplier."""

    def __init__(self, config: LossConfig | None = None) -> None:
        super().__init__()
        self.config = config or LossConfig()

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        sample_weight: Tensor,
        *,
        gold_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        bce = weighted_bce_with_logits(
            logits,
            targets,
            sample_weight,
            gold_mask=gold_mask,
            gold_multiplier=cfg.gold_weight,
        )
        rank = pairwise_ranking_loss(
            logits,
            targets,
            pairs_per_target=cfg.pairs_per_target,
            margin=cfg.rank_margin,
        )
        total = cfg.bce_weight * bce + cfg.rank_weight * rank
        return {"total": total, "bce": bce, "rank": rank}


def target_score_columns() -> list[str]:
    """Return pseudo-label score column names aligned with TARGETS order."""
    cols: list[str] = []
    for t in TARGETS:
        slug = t.replace(" ", "_").replace("'", "")
        cols.append(f"score_{slug}")
    return cols


def target_conf_columns() -> list[str]:
    cols: list[str] = []
    for t in TARGETS:
        slug = t.replace(" ", "_").replace("'", "")
        cols.append(f"conf_{slug}")
    return cols
