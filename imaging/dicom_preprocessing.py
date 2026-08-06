"""DICOM preprocessing: slot assignment, ordering, windowing, and canonicalization."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------
DEFAULT_IMAGE_SIZE: int = 336
WINDOW_PERCENTILES: tuple[float, float] = (0.5, 99.5)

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

# Fraction of the physically ordered stack used before uniform subsampling.
SLOT_WINDOW_FRACTIONS: dict[str, float] = {
    "Sagittal_Fluid": 1.0,
    "Sagittal_Structural": 1.0,
    "Coronal_Fluid": 1.0,
    "Coronal_Structural": 1.0,
    "Axial_Fluid": 1.0,
}

PLANE_ALIASES: dict[str, str] = {
    "sag": "Sagittal",
    "sagittal": "Sagittal",
    "cor": "Coronal",
    "coronal": "Coronal",
    "ax": "Axial",
    "axial": "Axial",
    "tra": "Axial",
    "transverse": "Axial",
}


@dataclass
class PreprocessConfig:
    """Runtime configuration for the DICOM preprocessing pipeline."""

    image_size: int = DEFAULT_IMAGE_SIZE
    slot_slice_counts: dict[str, int] = field(default_factory=lambda: dict(SLOT_SLICE_COUNTS))
    slot_window_fractions: dict[str, float] = field(
        default_factory=lambda: dict(SLOT_WINDOW_FRACTIONS)
    )
    window_percentiles: tuple[float, float] = WINDOW_PERCENTILES
    subsample_train: bool = True


def _normalize_plane(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower()
    for key, canonical in PLANE_ALIASES.items():
        if key in text:
            return canonical
    return None


def _normalize_fluid(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "fluid", "fluid_sensitive", "t2", "stir", "pd fs"}:
        return True
    if text in {"0", "false", "no", "n", "structural", "struct", "pd", "t1"}:
        return False
    return None


def series_to_slot(plane: Any, fluid_sensitive: Any) -> str | None:
    """Map (Anatomical_Plane, Fluid_Sensitive) to one of five slot names."""
    p = _normalize_plane(plane)
    f = _normalize_fluid(fluid_sensitive)
    if p is None or f is None:
        return None
    return f"{p}_{'Fluid' if f else 'Structural'}"


def _read_dicom(path: Path) -> Dataset | None:
    """Read a DICOM file with fallbacks for common transfer syntaxes."""
    try:
        ds = pydicom.dcmread(str(path), force=True)
        if not hasattr(ds, "pixel_array"):
            return None
        _ = ds.pixel_array  # trigger decode
        return ds
    except Exception as exc:  # noqa: BLE001 - robust decode across syntaxes
        logger.debug("DICOM decode failed for %s: %s", path, exc)
        return None


def _slice_normal(iop: np.ndarray) -> np.ndarray:
    """Compute unit slice normal from ImageOrientationPatient (6 values)."""
    row = iop[:3]
    col = iop[3:6]
    normal = np.cross(row, col)
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normal / norm


def _project_position(ds: Dataset) -> float:
    """Scalar position along the slice stack normal."""
    iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
    ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
    normal = _slice_normal(iop)
    return float(np.dot(ipp, normal))


def _patient_x_projection(ds: Dataset) -> float:
    """Signed projection of slice origin onto patient left-right (x) axis."""
    ipp = np.asarray(getattr(ds, "ImagePositionPatient", [0.0, 0.0, 0.0]), dtype=np.float64)
    return float(ipp[0])


def _read_laterality(ds: Dataset) -> str | None:
    for tag in ("ImageLaterality", "Laterality"):
        val = getattr(ds, tag, None)
        if val is None:
            continue
        text = str(val).strip().upper()
        if text in {"L", "LEFT"}:
            return "L"
        if text in {"R", "RIGHT"}:
            return "R"
    return None


def detect_study_laterality(series_slices: dict[str, list[tuple[Path, Dataset]]]) -> str:
    """Determine study laterality from DICOM tags or x-axis projection fallback."""
    tag_votes: list[str] = []
    x_vals: list[float] = []
    for slices in series_slices.values():
        for _, ds in slices:
            lat = _read_laterality(ds)
            if lat is not None:
                tag_votes.append(lat)
            x_vals.append(_patient_x_projection(ds))
    if tag_votes:
        return max(set(tag_votes), key=tag_votes.count)
    if x_vals:
        return "R" if float(np.median(x_vals)) > 0 else "L"
    return "L"


def _to_float32(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def _series_window(arrays: list[np.ndarray], percentiles: tuple[float, float]) -> tuple[float, float]:
    stacked = np.concatenate([a.ravel() for a in arrays if a.size > 0])
    if stacked.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(stacked, percentiles)
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def _apply_window(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    clipped = np.clip(arr, lo, hi)
    return ((clipped - lo) / (hi - lo)).astype(np.float32)


def _resize_slice(arr: np.ndarray, size: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == size and w == size:
        return arr
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def _uniform_sample(indices: np.ndarray, n: int) -> np.ndarray:
    if len(indices) == 0:
        return indices
    if len(indices) <= n:
        return indices
    positions = np.linspace(0, len(indices) - 1, num=n)
    picks = np.round(positions).astype(int)
    return indices[picks]


def _window_slice_range(n: int, fraction: float) -> slice:
    if n <= 0:
        return slice(0, 0)
    fraction = float(np.clip(fraction, 0.05, 1.0))
    if fraction >= 1.0 or n == 1:
        return slice(0, n)
    margin = int(round((1.0 - fraction) * n / 2.0))
    start = margin
    end = n - margin
    if end <= start:
        center = n // 2
        half = max(1, int(round(fraction * n / 2.0)))
        start = max(0, center - half)
        end = min(n, center + half)
    return slice(start, end)


def load_series_metadata(series_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and enrich series metadata with slot assignments."""
    required = {"SeriesInstanceUID", "StudyInstanceUID", "Anatomical_Plane", "Fluid_Sensitive"}
    missing = required - set(series_df.columns)
    if missing:
        raise ValueError(f"train_series.csv missing columns: {sorted(missing)}")
    out = series_df.copy()
    out["slot"] = [
        series_to_slot(p, f)
        for p, f in zip(out["Anatomical_Plane"], out["Fluid_Sensitive"], strict=True)
    ]
    return out


def _collect_series_files(
    study_uid: str,
    study_series: pd.DataFrame,
    dicom_root: Path,
) -> dict[str, list[tuple[Path, Dataset]]]:
    """Load and order DICOM slices per series UID."""
    result: dict[str, list[tuple[Path, Dataset]]] = {}
    for series_uid in study_series["SeriesInstanceUID"].astype(str).unique():
        series_dir = dicom_root / study_uid / series_uid
        if not series_dir.is_dir():
            logger.warning("Missing series directory: %s", series_dir)
            result[series_uid] = []
            continue
        paths = sorted(series_dir.glob("*.dcm"))
        if not paths:
            paths = sorted(series_dir.iterdir())
        decoded: list[tuple[Path, Dataset, float]] = []
        for path in paths:
            if not path.is_file():
                continue
            ds = _read_dicom(path)
            if ds is None:
                continue
            try:
                pos = _project_position(ds)
            except Exception:  # noqa: BLE001
                pos = float(len(decoded))
            decoded.append((path, ds, pos))
        decoded.sort(key=lambda t: t[2])
        result[series_uid] = [(p, ds) for p, ds, _ in decoded]
    return result


def _process_series_stack(
    slices: list[tuple[Path, Dataset]],
    *,
    n_slices: int,
    window_fraction: float,
    image_size: int,
    percentiles: tuple[float, float],
    flip_horizontal: bool,
) -> np.ndarray:
    if not slices:
        return np.zeros((n_slices, image_size, image_size), dtype=np.float32)

    arrays: list[np.ndarray] = []
    for _, ds in slices:
        try:
            arrays.append(_to_float32(ds.pixel_array))
        except Exception as exc:  # noqa: BLE001
            logger.debug("pixel_array failed: %s", exc)

    if not arrays:
        return np.zeros((n_slices, image_size, image_size), dtype=np.float32)

    lo, hi = _series_window(arrays, percentiles)
    processed = [_apply_window(a, lo, hi) for a in arrays]
    if flip_horizontal:
        processed = [np.fliplr(a) for a in processed]

    n = len(processed)
    sl = _window_slice_range(n, window_fraction)
    windowed = processed[sl]
    idx = np.arange(len(windowed))
    sampled_idx = _uniform_sample(idx, n_slices)
    selected = [windowed[i] for i in sampled_idx]
    while len(selected) < n_slices:
        selected.append(selected[-1] if selected else np.zeros_like(processed[0]))
    resized = [_resize_slice(s, image_size) for s in selected[:n_slices]]
    return np.stack(resized, axis=0).astype(np.float32)


def preprocess_study(
    study_uid: str,
    series_df: pd.DataFrame,
    dicom_root: Path,
    config: PreprocessConfig | None = None,
) -> dict[str, np.ndarray]:
    """
    Preprocess one study into slot tensors.

    Returns
    -------
    dict
        Mapping slot_name -> float32 array of shape (n_slices, H, W).
    """
    cfg = config or PreprocessConfig()
    study_series = series_df.loc[series_df["StudyInstanceUID"].astype(str) == str(study_uid)]
    if study_series.empty:
        logger.warning("No series metadata for study %s", study_uid)
        return {
            slot: np.zeros(
                (cfg.slot_slice_counts[slot], cfg.image_size, cfg.image_size),
                dtype=np.float32,
            )
            for slot in SLOT_NAMES
        }

    series_files = _collect_series_files(study_uid, study_series, dicom_root)
    laterality = detect_study_laterality(series_files)
    flip = laterality == "R"

    slot_to_series: dict[str, str] = {}
    for _, row in study_series.iterrows():
        slot = row.get("slot")
        if slot is None or (isinstance(slot, float) and np.isnan(slot)):
            slot = series_to_slot(row["Anatomical_Plane"], row["Fluid_Sensitive"])
        if slot is None:
            continue
        slot_to_series[str(slot)] = str(row["SeriesInstanceUID"])

    output: dict[str, np.ndarray] = {}
    for slot in SLOT_NAMES:
        n_slices = cfg.slot_slice_counts.get(slot, SLOT_SLICE_COUNTS[slot])
        fraction = cfg.slot_window_fractions.get(slot, 1.0)
        series_uid = slot_to_series.get(slot)
        slices = series_files.get(series_uid, []) if series_uid else []
        output[slot] = _process_series_stack(
            slices,
            n_slices=n_slices,
            window_fraction=fraction,
            image_size=cfg.image_size,
            percentiles=cfg.window_percentiles,
            flip_horizontal=flip,
        )
    return output


def preprocess_studies(
    study_uids: Iterator[str] | list[str],
    series_df: pd.DataFrame,
    dicom_root: Path,
    config: PreprocessConfig | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Preprocess multiple studies."""
    cfg = config or PreprocessConfig()
    series_df = load_series_metadata(series_df)
    results: dict[str, dict[str, np.ndarray]] = {}
    for uid in study_uids:
        results[str(uid)] = preprocess_study(str(uid), series_df, dicom_root, cfg)
    return results


def central_slice_per_slot(study_tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Select the central slice from each slot (2.5D fine-tuning input)."""
    out: dict[str, np.ndarray] = {}
    for slot, stack in study_tensors.items():
        if stack.size == 0:
            out[slot] = stack
        else:
            out[slot] = stack[len(stack) // 2]
    return out
