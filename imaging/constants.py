"""Shared imaging constants (no heavy dependencies)."""

from __future__ import annotations

EMBED_DIM: int = 384
FEATURE_DIM: int = EMBED_DIM * 3

SLOT_NAMES: tuple[str, ...] = (
    "Sagittal_Fluid",
    "Sagittal_Structural",
    "Coronal_Fluid",
    "Coronal_Structural",
    "Axial_Fluid",
)

SLOT_SLICE_COUNTS: dict[str, int] = {
    "Sagittal_Fluid": 12,
    "Sagittal_Structural": 12,
    "Coronal_Fluid": 8,
    "Coronal_Structural": 6,
    "Axial_Fluid": 8,
}

DEFAULT_IMAGE_SIZE: int = 336
SIZE_LADDER: tuple[int, ...] = (336, 280, 224)
