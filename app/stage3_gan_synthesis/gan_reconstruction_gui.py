from __future__ import annotations

import json
import math
import queue
import re
import shutil
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import SimpleITK as sitk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image


# ============================================================
# Configuration
# ============================================================

MODALITY_CHOICES = ("PET", "CT", "MRI")
INPUT_MODALITY_PLACEHOLDER = "Select modality"

# Output-mode IDs.
#
# inverse_scaled_nifti  : default. Each generated uint8 slice is mapped back
#                         into target-modality physical units via the linear
#                         inverse of the forward auto-window. Output is float32
#                         NIfTI in HU / SUV / native MR intensity.
# raw_uint8_nifti       : skip inverse-scaling. Each generated slice is written
#                         directly as uint8 [0,255]. NIfTI keeps the same
#                         spacing/origin/direction as the reference but
#                         intensities are NOT in physical units.
# numpy_slices          : skip both inverse-scaling and NIfTI. The per-direction
#                         (Z, Y, X) uint8 stack is saved to a .npz that bundles
#                         the slice array with a JSON-encoded metadata blob.
OUTPUT_MODE_INVERSE_SCALED = "inverse_scaled_nifti"
OUTPUT_MODE_RAW_UINT8      = "raw_uint8_nifti"
OUTPUT_MODE_NUMPY          = "numpy_slices"
OUTPUT_MODE_CHOICES = (OUTPUT_MODE_INVERSE_SCALED, OUTPUT_MODE_RAW_UINT8, OUTPUT_MODE_NUMPY)

# Fill-strategy IDs. The first three are valid only in inverse-scaled mode; the
# last two are valid only in raw-uint8 / numpy modes. The GUI's reactive combo
# repopulates from FILL_STRATEGY_BY_MODE when the output mode changes.
FILL_COPY_PHYS               = "copy_from_paired"             # physical-units copy
FILL_CONSTANT_PHYS           = "constant_fill"                # cmin / cmax
FILL_COPY_NORMALIZED         = "copy_from_paired_normalized"  # u8 of paired slice
FILL_CONSTANT_U8             = "constant_fill_u8"             # 0 / 255

FILL_STRATEGY_BY_MODE: Dict[str, Tuple[str, ...]] = {
    OUTPUT_MODE_INVERSE_SCALED: (FILL_COPY_PHYS, FILL_CONSTANT_PHYS),
    OUTPUT_MODE_RAW_UINT8:      (FILL_COPY_NORMALIZED, FILL_CONSTANT_U8),
    OUTPUT_MODE_NUMPY:          (FILL_COPY_NORMALIZED, FILL_CONSTANT_U8),
}
DEFAULT_FILL_BY_MODE: Dict[str, str] = {
    OUTPUT_MODE_INVERSE_SCALED: FILL_COPY_PHYS,
    OUTPUT_MODE_RAW_UINT8:      FILL_COPY_NORMALIZED,
    OUTPUT_MODE_NUMPY:          FILL_COPY_NORMALIZED,
}

# Human-readable labels (kept here so GUI strings match log strings exactly).
FILL_STRATEGY_LABEL: Dict[str, str] = {
    FILL_COPY_PHYS:        "Copy from paired original (physical units)",
    FILL_CONSTANT_PHYS:    "Constant fill (target window min/max)",
    FILL_COPY_NORMALIZED:  "Copy from paired original, normalized to [0, 255]",
    FILL_CONSTANT_U8:      "Constant fill (0 = black, 255 = white)",
}
OUTPUT_MODE_LABEL: Dict[str, str] = {
    OUTPUT_MODE_INVERSE_SCALED: "Inverse-scaled NIfTI (physical units)",
    OUTPUT_MODE_RAW_UINT8:      "Raw [0-255] NIfTI (uint8, no inverse scaling)",
    OUTPUT_MODE_NUMPY:          "NumPy slice stack (.npz, no NIfTI)",
}

MODEL_SIZE = 256

# Tokens used to auto-detect modality from a NIfTI filename / parent dir name.
# Tokens are matched against the lowercase, separator-split path components,
# so "patient001" cannot accidentally match "pt".
_MODALITY_TOKEN_MAP = {
    "CT":  {"ct", "cta", "cbct"},
    "PET": {"pet", "pt"},
    "MRI": {"mri", "mr", "mra", "t1", "t1w", "t1wi", "t2", "t2w", "t2wi", "flair", "t2flair"},
}


def guess_modality_from_path(path) -> Optional[str]:
    """Best-effort modality inference from filename and parent directory name.

    Splits the path on common separators and checks for an exact-token match
    against PET / CT / MRI keywords. Returns None if nothing matches — the
    caller should leave the dropdown on its placeholder in that case.
    """
    s = str(path).lower()
    tokens = [t for t in re.split(r"[_\-./\\\s]+", s) if t]
    for token in tokens:
        for modality, keywords in _MODALITY_TOKEN_MAP.items():
            if token in keywords:
                return modality
    return None

# Fixed modality-wise normalization choices matched with the standalone
# SimpleITK normalization/extraction/reconstruction reference code.
# CT  : robust auto-window using HU percentiles [0.5, 99.5], bounded by broad CT HU range.
# MRI : nonzero foreground percentile min-max [1, 99].
# PET : nonzero foreground SUV/intensity percentile min-max [0, 99.9].
CT_BROAD_RANGE = (-1024.0, 3071.0)
CT_AUTO_PERCENTILES = (0.5, 99.5)
MRI_PERCENTILES = (1.0, 99.0)
PET_HIGH_PERCENTILE = 99.9


# ============================================================
# Utility functions
# ============================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_nifti_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def save_png_uncompressed(path: Path, image_u8: np.ndarray) -> None:
    if image_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 PNG array, got {image_u8.dtype}")
    if image_u8.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {image_u8.shape}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing PNG: {path}")
    img = Image.fromarray(image_u8, mode="L")
    img.save(str(path), format="PNG", compress_level=0, optimize=False)
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError(f"PNG validation failed for: {path}")
    with Image.open(path) as reopened:
        if reopened.mode != "L" or reopened.size != (int(image_u8.shape[1]), int(image_u8.shape[0])):
            raise RuntimeError(f"PNG validation failed; mode/size mismatch: {path}")
        loaded = np.asarray(reopened)
    if loaded.dtype != np.uint8 or loaded.shape != image_u8.shape or not np.array_equal(loaded, image_u8):
        raise RuntimeError(f"PNG validation failed; pixel data mismatch: {path}")


def as_uint8_image(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 3:
            arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]

    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image after conversion, got shape={arr.shape}")

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32, copy=False)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.where(finite, arr, 0.0)

    amin = float(np.min(arr))
    amax = float(np.max(arr))
    if math.isclose(amin, amax):
        return np.zeros(arr.shape, dtype=np.uint8)

    if amin >= 0.0 and amax <= 1.0:
        out = arr * 255.0
    elif amin >= -1.0 and amax <= 1.0:
        out = (arr + 1.0) * 127.5
    else:
        out = (arr - amin) / (amax - amin) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def is_pure_black_or_white_array(image_u8: np.ndarray, threshold: float = 0.99) -> str:
    image = image_u8.astype(np.uint8, copy=False)
    total_pixels = image.size
    if total_pixels == 0:
        return "black"
    black_proportion = float(np.sum(image == 0)) / total_pixels
    white_proportion = float(np.sum(image == 255)) / total_pixels
    if black_proportion >= threshold:
        return "black"
    if white_proportion >= threshold:
        return "white"
    return "mixed"


# ============================================================
# SimpleITK NIfTI handling
# ============================================================

@dataclass
class SitkRasData:
    path: Path
    image: sitk.Image
    # Numpy array in (Z, Y, X) order — SITK's natural GetArrayFromImage layout.
    # Axial slice k is data_zyx[k, :, :] with rows = Y, cols = X. This matches
    # the training pipeline's saved-PNG convention. Do NOT transpose here; an
    # earlier version transposed to (X, Y, Z), which produced rotated PNGs
    # relative to the GAN's training data.
    data_zyx: np.ndarray
    original_orientation: str
    final_orientation: str
    was_reoriented: bool
    original_size_xyz: Tuple[int, int, int]      # SITK GetSize() — (X, Y, Z)
    final_size_xyz: Tuple[int, int, int]         # SITK GetSize() — (X, Y, Z)
    spacing_xyz: Tuple[float, float, float]      # SITK GetSpacing() — (X, Y, Z)
    origin_xyz: Tuple[float, float, float]       # SITK GetOrigin() — (X, Y, Z)
    direction_3x3: Tuple[float, ...]


def get_orientation_code(image: sitk.Image) -> str:
    return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(image.GetDirection())


def load_nifti_ras(nifti_path: str) -> SitkRasData:
    path = Path(nifti_path)
    if not path.exists():
        raise FileNotFoundError(f"Input NIfTI not found: {path}")
    if not is_nifti_path(path):
        raise ValueError(f"Only .nii and .nii.gz are allowed. Got: {path.name}")

    image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    if image.GetDimension() != 3:
        raise ValueError(f"Expected 3D NIfTI image, got dimension={image.GetDimension()}")

    original_orientation = get_orientation_code(image)
    original_size_xyz = tuple(int(x) for x in image.GetSize())

    if original_orientation != "RAS":
        image = sitk.DICOMOrient(image, "RAS")
        was_reoriented = True
    else:
        was_reoriented = False

    final_orientation = get_orientation_code(image)
    if final_orientation != "RAS":
        raise ValueError(f"Failed to convert image to RAS. Final orientation: {final_orientation}")

    # SITK GetArrayFromImage returns (Z, Y, X) order. Keep that — the training
    # pipeline saves arr[k] directly with rows=Y, cols=X, and we must match.
    arr_zyx = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    arr_zyx = np.nan_to_num(arr_zyx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    return SitkRasData(
        path=path,
        image=image,
        data_zyx=arr_zyx,
        original_orientation=original_orientation,
        final_orientation=final_orientation,
        was_reoriented=was_reoriented,
        original_size_xyz=original_size_xyz,
        final_size_xyz=tuple(int(x) for x in image.GetSize()),
        spacing_xyz=tuple(float(x) for x in image.GetSpacing()),
        origin_xyz=tuple(float(x) for x in image.GetOrigin()),
        direction_3x3=tuple(float(x) for x in image.GetDirection()),
    )


def validate_paired_geometry(a: SitkRasData, b: SitkRasData) -> None:
    """Ensure two volumes share the same RAS grid. Pipeline assumes voxel-parallel correspondence."""
    if a.final_size_xyz != b.final_size_xyz:
        raise ValueError(
            f"Paired modalities have different shapes: {a.final_size_xyz} vs {b.final_size_xyz}. "
            "Re-register or resample to a common grid before running."
        )
    if not np.allclose(a.spacing_xyz, b.spacing_xyz, rtol=1e-4, atol=1e-4):
        raise ValueError(f"Paired modalities have different spacing: {a.spacing_xyz} vs {b.spacing_xyz}")
    if not np.allclose(a.origin_xyz, b.origin_xyz, rtol=1e-4, atol=1e-4):
        raise ValueError(f"Paired modalities have different origin: {a.origin_xyz} vs {b.origin_xyz}")
    if not np.allclose(a.direction_3x3, b.direction_3x3, rtol=1e-4, atol=1e-4):
        raise ValueError("Paired modalities have different orientation/direction matrix.")


def make_sitk_image_from_zyx(
    volume_zyx: np.ndarray,
    reference: SitkRasData,
    dtype: np.dtype = np.float32,
) -> sitk.Image:
    """Wrap a (Z, Y, X) array as an SITK image, copying geometry from the reference.

    Default dtype is float32 (used by the inverse-scaled physical-units output).
    Pass ``dtype=np.uint8`` for the raw [0, 255] output mode — NIfTI accepts
    uint8 cleanly (sitkUInt8). Other dtypes are not validated; pass at your
    own risk.

    Input is already in SITK's natural numpy layout, so no transpose is needed.
    The synthetic volume now matches the reference shape exactly (no output_size
    parameter), so spacing/origin/direction are copied directly with no scaling.
    """
    if volume_zyx.ndim != 3:
        raise ValueError(f"Expected ZYX volume, got shape={volume_zyx.shape}")
    # SITK GetSize() returns (X, Y, Z); compare with shape reversed.
    expected_zyx = (
        int(reference.final_size_xyz[2]),
        int(reference.final_size_xyz[1]),
        int(reference.final_size_xyz[0]),
    )
    if tuple(int(s) for s in volume_zyx.shape) != expected_zyx:
        raise ValueError(
            f"Synthetic shape {volume_zyx.shape} (ZYX) does not match reference shape "
            f"{expected_zyx} (ZYX, derived from SITK size {reference.final_size_xyz}); "
            "reconstruction is supposed to preserve in-plane shape."
        )

    out_img = sitk.GetImageFromArray(volume_zyx.astype(dtype))
    out_img.SetSpacing(reference.spacing_xyz)
    out_img.SetOrigin(reference.origin_xyz)
    out_img.SetDirection(reference.direction_3x3)
    return out_img


# ============================================================
# Fixed modality-wise normalization
# ============================================================

def safe_float_percentile(values: np.ndarray, percentile: float, default: float) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(default)
    return float(np.percentile(values, percentile))


def finite_nonzero_sample(volume: np.ndarray) -> np.ndarray:
    finite = volume[np.isfinite(volume)]
    nonzero = finite[finite > 0]
    return nonzero if nonzero.size > 0 else finite


def compute_normalization_params(nifti: SitkRasData, modality: str) -> Dict[str, Any]:
    """Return modality-specific linear clip range computed once from the loaded volume."""
    modality = modality.upper().strip()
    volume = nifti.data_zyx.astype(np.float32, copy=False)
    finite = volume[np.isfinite(volume)]

    if finite.size == 0:
        return {
            "method": f"{modality.lower()}_fallback_empty",
            "clip_min": 0.0,
            "clip_max": 1.0,
            "sample": "empty_or_nonfinite_volume",
        }

    if modality == "CT":
        clipped_for_stats = np.clip(finite, CT_BROAD_RANGE[0], CT_BROAD_RANGE[1])
        cmin = safe_float_percentile(clipped_for_stats, CT_AUTO_PERCENTILES[0], -160.0)
        cmax = safe_float_percentile(clipped_for_stats, CT_AUTO_PERCENTILES[1], 240.0)
        cmin = max(float(cmin), CT_BROAD_RANGE[0])
        cmax = min(float(cmax), CT_BROAD_RANGE[1])
        method = "ct_autowindow_p0_5_p99_5_bounded_hu"
        extra = {
            "broad_hu_range": [float(CT_BROAD_RANGE[0]), float(CT_BROAD_RANGE[1])],
            "percentile_low": float(CT_AUTO_PERCENTILES[0]),
            "percentile_high": float(CT_AUTO_PERCENTILES[1]),
            "sample": "finite_voxels_clipped_to_broad_hu_range",
        }

    elif modality == "MRI":
        sample = finite_nonzero_sample(volume)
        cmin = safe_float_percentile(sample, MRI_PERCENTILES[0], float(np.min(finite)))
        cmax = safe_float_percentile(sample, MRI_PERCENTILES[1], float(np.max(finite)))
        method = "mri_nonzero_percentile_minmax_p1_p99"
        extra = {
            "percentile_low": float(MRI_PERCENTILES[0]),
            "percentile_high": float(MRI_PERCENTILES[1]),
            "sample": "nonzero_finite_voxels" if np.any(finite > 0) else "finite_voxels",
        }

    elif modality == "PET":
        sample = finite_nonzero_sample(volume)
        cmin = 0.0
        cmax = safe_float_percentile(sample, PET_HIGH_PERCENTILE, float(np.max(finite)))
        method = "pet_nonzero_percentile_minmax_0_p99_9"
        extra = {
            "percentile_low": 0.0,
            "percentile_high": float(PET_HIGH_PERCENTILE),
            "sample": "nonzero_finite_voxels" if np.any(finite > 0) else "finite_voxels",
        }

    else:
        raise ValueError(f"Unsupported modality: {modality}")

    if not np.isfinite(cmin):
        cmin = 0.0
    if not np.isfinite(cmax) or math.isclose(float(cmin), float(cmax)):
        cmax = float(cmin) + 1.0

    out: Dict[str, Any] = {
        "method": method,
        "clip_min": float(cmin),
        "clip_max": float(cmax),
    }
    out.update(extra)
    return out


def normalize_slice_to_png(slice_array: np.ndarray, norm_params: Dict[str, Any]) -> np.ndarray:
    """Apply precomputed volume-level clip range and convert one axial slice to uint8 PNG."""
    cmin = float(norm_params["clip_min"])
    cmax = float(norm_params["clip_max"])
    if math.isclose(cmin, cmax):
        return np.zeros(slice_array.shape, dtype=np.uint8)

    arr = np.nan_to_num(slice_array.astype(np.float32, copy=False), nan=cmin, posinf=cmax, neginf=cmin)
    arr = np.clip(arr, cmin, cmax)
    out = (arr - cmin) / (cmax - cmin)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


# ============================================================
# Extraction (per-direction)
# ============================================================

def extract_axial_slices_for_direction(
    input_nifti: SitkRasData,
    input_modality: str,
    input_norm_rule: Dict[str, Any],
    target_modality: str,
    target_norm_rule: Dict[str, Any],
    direction_output_dir: Path,
    progress_callback: Callable[[int, str], None],
    progress_lo: int,
    progress_hi: int,
) -> Dict[str, Any]:
    """Extract axial slices for one direction.

    Saves PNG slices and the formatted A|B pairs for the GAN. Persists both
    rules in the per-direction JSON sidecar (input rule for the encoding we did
    here, target rule for the inverse normalization that reconstruction will
    apply later).
    """
    slices_dir = direction_output_dir / "axial_slices_png"
    formatted_dir = direction_output_dir / "axial_formatted" / "test"
    ensure_dir(slices_dir)
    ensure_dir(formatted_dir)

    if any(slices_dir.glob("*.png")):
        raise FileExistsError(f"Output slice directory already contains PNG files: {slices_dir}")
    if any(formatted_dir.glob("*.png")):
        raise FileExistsError(f"Formatted model directory already contains PNG files: {formatted_dir}")

    data = input_nifti.data_zyx
    num_slices = int(data.shape[0])

    slice_records: List[Dict] = []
    skipped_records: List[Dict] = []
    valid_records: List[Dict] = []

    for z in range(num_slices):
        # Slice along the Z axis. Resulting (Y, X) layout matches the training
        # pipeline's saved-PNG convention exactly — no transpose, no flip.
        slice_array = data[z, :, :]
        png_u8 = normalize_slice_to_png(slice_array, input_norm_rule)

        slice_name = f"slice_{z:04d}.png"
        raw_png_path = slices_dir / slice_name
        save_png_uncompressed(raw_png_path, png_u8)

        status = is_pure_black_or_white_array(png_u8)
        record = {
            "slice_index": int(z),
            "png_filename": slice_name,
            "black_white_status": status,
            "source_shape_yx": [int(slice_array.shape[0]), int(slice_array.shape[1])],
        }
        slice_records.append(record)

        if status in ("black", "white"):
            skipped_records.append(record)
            continue

        # Resize to MODEL_SIZE for the GAN (round-trip happens at reconstruction).
        if png_u8.shape != (MODEL_SIZE, MODEL_SIZE):
            interp = cv2.INTER_AREA if MODEL_SIZE < png_u8.shape[0] else cv2.INTER_CUBIC
            model_left = cv2.resize(png_u8, (MODEL_SIZE, MODEL_SIZE), interpolation=interp)
        else:
            model_left = png_u8
        model_right = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.uint8)
        combined = np.hstack((model_left, model_right))
        formatted_path = formatted_dir / slice_name
        save_png_uncompressed(formatted_path, combined)
        valid_records.append(record)

        if z % max(1, num_slices // 20) == 0:
            pct = progress_lo + int((progress_hi - progress_lo) * z / max(1, num_slices))
            progress_callback(pct, f"[{input_modality}->{target_modality}] Prepared slice {z + 1}/{num_slices}")

    if not valid_records:
        raise ValueError("All slices were pure black/white; no valid slices available for model inference.")

    metadata = {
        "input_nifti": str(input_nifti.path),
        "input_modality": input_modality,
        "target_modality": target_modality,
        "input_normalization_rule": input_norm_rule,
        "target_normalization_rule": target_norm_rule,
        "bit_depth": 8,
        "orientation_backend": "SimpleITK DICOMOrient",
        "original_orientation": input_nifti.original_orientation,
        "final_orientation": input_nifti.final_orientation,
        "was_reoriented": bool(input_nifti.was_reoriented),
        # Numpy array shape after RAS reorient — (Z, Y, X). This is the array
        # axial slices were sliced along axis 0 of.
        "source_shape_zyx": [int(x) for x in data.shape],
        # SITK GetSize() returns (X, Y, Z) — geometric size, not array shape.
        "sitk_size_xyz": [int(x) for x in input_nifti.final_size_xyz],
        "spacing_xyz": [float(x) for x in input_nifti.spacing_xyz],
        "origin_xyz": [float(x) for x in input_nifti.origin_xyz],
        "direction_3x3_rowmajor": [float(x) for x in input_nifti.direction_3x3],
        "number_of_slices": num_slices,
        "number_of_valid_model_slices": len(valid_records),
        "number_of_skipped_slices": len(skipped_records),
        "slice_order": slice_records,
        "valid_slices": valid_records,
        "skipped_slices": skipped_records,
        "slices_dir": str(slices_dir),
        "formatted_dir": str(formatted_dir),
    }

    with open(direction_output_dir / "preprocess_slice_map.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


# ============================================================
# Reconstruction (per-direction, target-modality physical units)
# ============================================================

def _normalize_paired_phys_to_u8(
    paired_phys_slice: np.ndarray,
    target_norm_rule: Dict[str, Any],
) -> np.ndarray:
    """Map a real paired slice in physical units to uint8 [0, 255].

    Uses the target volume's auto-window range (clip_min / clip_max) — same
    formula as ``normalize_slice_to_png`` but exposed as a helper so the raw-
    uint8 and numpy modes can fill skipped slices with a normalized copy of
    the paired ground truth at the same z.
    """
    return normalize_slice_to_png(paired_phys_slice, target_norm_rule)


def _finalize_slice(
    z: int,
    output_mode: str,
    fill_strategy: str,
    skipped_status: Optional[str],
    generated_slices: Dict[int, np.ndarray],
    paired_volume_zyx: np.ndarray,
    target_norm_rule: Dict[str, Any],
    src_y: int, src_x: int,
    inv_scale: float, cmin: float, cmax: float,
) -> Tuple[np.ndarray, Optional[Dict]]:
    """Produce the final slice for index ``z`` in the dtype dictated by ``output_mode``.

    Returns ``(slice_array, fill_record_or_None)`` — ``fill_record_or_None`` is
    populated for skipped (pure-black/white) input slices and None otherwise.

    Per output mode:
      - inverse_scaled : float32 in target physical units (HU/SUV/native MR).
      - raw_uint8      : uint8 in [0, 255], no inverse-scaling applied.
      - numpy          : uint8 in [0, 255], same content as raw_uint8.
                         (The npz-vs-NIfTI choice happens at the writer level.)
    """
    is_uint8_mode = output_mode in (OUTPUT_MODE_RAW_UINT8, OUTPUT_MODE_NUMPY)

    if skipped_status is not None:
        # Skipped (pure black / pure white) input slice — fill per strategy.
        if fill_strategy == FILL_COPY_PHYS:
            # Inverse-scaled mode only. Paired real volume is in physical units.
            fill_slice = paired_volume_zyx[z, :, :].astype(np.float32, copy=True)
            return fill_slice, {
                "slice_index": int(z),
                "input_status": skipped_status,
                "source": f"paired_phys_z={z}",
            }
        if fill_strategy == FILL_CONSTANT_PHYS:
            fill_value = cmax if skipped_status == "white" else cmin
            fill_slice = np.full((src_y, src_x), fill_value, dtype=np.float32)
            return fill_slice, {
                "slice_index": int(z),
                "input_status": skipped_status,
                "source": f"constant_phys={fill_value}",
            }
        if fill_strategy == FILL_COPY_NORMALIZED:
            # Uint8 modes. Take the paired real slice (physical units) and
            # apply the target's normalization to land back in [0, 255].
            paired_phys = paired_volume_zyx[z, :, :]
            fill_slice = _normalize_paired_phys_to_u8(paired_phys, target_norm_rule)
            return fill_slice, {
                "slice_index": int(z),
                "input_status": skipped_status,
                "source": f"paired_normalized_u8_z={z}",
            }
        if fill_strategy == FILL_CONSTANT_U8:
            fill_value = 255 if skipped_status == "white" else 0
            fill_slice = np.full((src_y, src_x), fill_value, dtype=np.uint8)
            return fill_slice, {
                "slice_index": int(z),
                "input_status": skipped_status,
                "source": f"constant_u8={fill_value}",
            }
        raise ValueError(f"Unknown fill_strategy: {fill_strategy!r}")

    # Non-skipped slice — generated tensor must exist.
    if z not in generated_slices:
        raise ValueError(f"Missing generated synthetic slice for original slice index {z}")
    gen_u8 = as_uint8_image(generated_slices[z])

    # Resize from MODEL_SIZE back to original in-plane (Y, X) shape if needed.
    # cv2.resize takes (width, height) = (cols, rows) = (X, Y).
    if gen_u8.shape[0] != src_y or gen_u8.shape[1] != src_x:
        interp = cv2.INTER_AREA if (src_y * src_x) < (gen_u8.shape[0] * gen_u8.shape[1]) else cv2.INTER_CUBIC
        gen_u8 = cv2.resize(gen_u8, (src_x, src_y), interpolation=interp)

    if is_uint8_mode:
        # No inverse-scaling. The GAN output is already in [0, 255] and the
        # caller wants exactly that preserved.
        return gen_u8.astype(np.uint8, copy=False), None

    # Inverse-scaled mode: uint8 -> physical units of target modality.
    phys = gen_u8.astype(np.float32) * inv_scale + cmin
    return phys, None


def _write_npz_with_metadata(
    out_path: Path,
    volume_zyx_u8: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """Save a uint8 (Z, Y, X) array plus JSON-encoded metadata into one .npz.

    On-disk layout:
      slices.npy      — uint8, shape (Z, Y, X)
      meta_json.npy   — uint8 byte array; UTF-8 encoded JSON of ``metadata``

    Loading from user code:

        import numpy as np, json
        z = np.load("file.npz")
        slices = z["slices"]
        meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))

    No ``allow_pickle`` flag needed — the metadata is plain JSON bytes, not
    a Python pickle.
    """
    if volume_zyx_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 slice array, got dtype={volume_zyx_u8.dtype}")
    meta_bytes = json.dumps(metadata, indent=2).encode("utf-8")
    meta_arr = np.frombuffer(meta_bytes, dtype=np.uint8)
    # Use savez (uncompressed); compressed npz with savez_compressed costs
    # CPU on every load and the slice volumes are already small (uint8).
    np.savez(str(out_path), slices=volume_zyx_u8, meta_json=meta_arr)


def reconstruct_synthetic_nifti_for_direction(
    generated_slices: Dict[int, np.ndarray],
    preprocess_meta: Dict[str, Any],
    reference_nifti: SitkRasData,
    paired_volume_zyx: np.ndarray,
    target_norm_rule: Dict[str, Any],
    direction_output_dir: Path,
    synthetic_output_dir: Path,
    input_modality: str,
    target_modality: str,
    fill_strategy: str,
    output_mode: str = OUTPUT_MODE_INVERSE_SCALED,
) -> Path:
    """Build the synthetic output for one direction.

    Three output modes (selected via ``output_mode``):

      ``inverse_scaled_nifti`` (default):
          float32 NIfTI in target-modality physical units. Each generated
          uint8 slice is mapped back via ``phys = u8 * (cmax - cmin) / 255 + cmin``.
          File: ``synthetic_<TGT>_from_<SRC>_RAS.nii.gz``.

      ``raw_uint8_nifti``:
          uint8 NIfTI in [0, 255]; no inverse-scaling. Geometry (spacing /
          origin / direction) still matches the reference, but voxel
          intensities are NOT in physical units.
          File: ``synthetic_<TGT>_from_<SRC>_RAS_uint8.nii.gz``.

      ``numpy_slices``:
          (Z, Y, X) uint8 stack saved as a .npz that bundles the slice array
          with a JSON-encoded metadata blob (shape, spacing, origin, direction,
          modality, source_modality, skip_indices, fill_strategy, target rule).
          No NIfTI is written.
          File: ``slices_<TGT>_from_<SRC>.npz``.

    Skip-slice fill strategies (validated against the chosen output mode):

      Inverse-scaled mode:
        - ``copy_from_paired``  : copy the real paired slice (physical units).
        - ``constant_fill``     : fill with target ``cmin`` (black) or ``cmax`` (white).

      Raw-uint8 / NumPy modes:
        - ``copy_from_paired_normalized`` (default): apply the target's
          normalization to the real paired slice → uint8 [0, 255].
        - ``constant_fill_u8`` : fill with 0 (black) or 255 (white).

    Output volume matches ``reference_nifti``'s shape, spacing, origin, and
    direction exactly. All arrays are in (Z, Y, X) — SITK's natural numpy
    layout.
    """
    if output_mode not in OUTPUT_MODE_CHOICES:
        raise ValueError(f"Unknown output_mode: {output_mode!r}. Allowed: {OUTPUT_MODE_CHOICES}")
    valid_fills = FILL_STRATEGY_BY_MODE[output_mode]
    if fill_strategy not in valid_fills:
        raise ValueError(
            f"fill_strategy {fill_strategy!r} is not valid for output_mode {output_mode!r}. "
            f"Allowed: {valid_fills}"
        )
    ensure_dir(direction_output_dir)
    ensure_dir(synthetic_output_dir)

    num_slices = int(preprocess_meta["number_of_slices"])
    src_z, src_y, src_x = (int(v) for v in preprocess_meta["source_shape_zyx"])
    if src_z != num_slices:
        raise ValueError(f"Slice count mismatch in preprocess metadata: {src_z} vs {num_slices}")
    if paired_volume_zyx.shape != (src_z, src_y, src_x):
        raise ValueError(
            f"Paired volume shape {paired_volume_zyx.shape} does not match input shape "
            f"({src_z}, {src_y}, {src_x}) (Z, Y, X)."
        )

    skipped_by_index = {int(r["slice_index"]): r["black_white_status"] for r in preprocess_meta["skipped_slices"]}

    cmin = float(target_norm_rule["clip_min"])
    cmax = float(target_norm_rule["clip_max"])
    if math.isclose(cmin, cmax):
        cmax = cmin + 1.0
    inv_scale = (cmax - cmin) / 255.0  # only used in inverse-scaled mode

    filled_records: List[Dict] = []
    final_slices: List[np.ndarray] = []

    for z in range(num_slices):
        skipped_status = skipped_by_index.get(z)
        slice_arr, fill_record = _finalize_slice(
            z=z,
            output_mode=output_mode,
            fill_strategy=fill_strategy,
            skipped_status=skipped_status,
            generated_slices=generated_slices,
            paired_volume_zyx=paired_volume_zyx,
            target_norm_rule=target_norm_rule,
            src_y=src_y, src_x=src_x,
            inv_scale=inv_scale, cmin=cmin, cmax=cmax,
        )
        final_slices.append(slice_arr)
        if fill_record is not None:
            filled_records.append(fill_record)

    # Stack along Z (axis 0). Dtype follows the mode.
    if output_mode == OUTPUT_MODE_INVERSE_SCALED:
        synthetic_volume_zyx = np.stack(final_slices, axis=0).astype(np.float32)
    else:
        synthetic_volume_zyx = np.stack(final_slices, axis=0).astype(np.uint8)

    # Common metadata shared across all three modes' sidecars.
    skip_indices = sorted(skipped_by_index.keys())
    base_meta = {
        "input_modality": input_modality,
        "target_modality": target_modality,
        "output_mode": output_mode,
        "fill_strategy": fill_strategy,
        "target_normalization_rule": target_norm_rule,
        "shape_zyx": [int(x) for x in synthetic_volume_zyx.shape],
        "spacing_xyz": [float(x) for x in reference_nifti.spacing_xyz],
        "origin_xyz": [float(x) for x in reference_nifti.origin_xyz],
        "direction_3x3_rowmajor": [float(x) for x in reference_nifti.direction_3x3],
        "filled_slices": filled_records,
        "generated_slice_indices": sorted([int(k) for k in generated_slices.keys()]),
        "skipped_slice_indices": skip_indices,
    }

    # ---- Branch on output mode for the actual write ----
    if output_mode == OUTPUT_MODE_INVERSE_SCALED:
        synthetic_image = make_sitk_image_from_zyx(synthetic_volume_zyx, reference_nifti, dtype=np.float32)
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; physical units")
        synthetic_image.SetMetaData("modality", target_modality)
        out_path = synthetic_output_dir / f"synthetic_{target_modality}_from_{input_modality}_RAS.nii.gz"
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing NIfTI: {out_path}")
        sitk.WriteImage(synthetic_image, str(out_path), True)
        base_meta["physical_units"] = True

    elif output_mode == OUTPUT_MODE_RAW_UINT8:
        synthetic_image = make_sitk_image_from_zyx(synthetic_volume_zyx, reference_nifti, dtype=np.uint8)
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; uint8 [0,255] (no inverse-scaling)")
        synthetic_image.SetMetaData("modality", target_modality)
        out_path = synthetic_output_dir / f"synthetic_{target_modality}_from_{input_modality}_RAS_uint8.nii.gz"
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing NIfTI: {out_path}")
        sitk.WriteImage(synthetic_image, str(out_path), True)
        base_meta["physical_units"] = False

    else:  # OUTPUT_MODE_NUMPY
        out_path = synthetic_output_dir / f"slices_{target_modality}_from_{input_modality}.npz"
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing slice array: {out_path}")
        # The npz file already carries the metadata; we still also write the
        # per-direction reconstruction_log.json (below) for symmetry with the
        # NIfTI modes, so log readers don't have to special-case Mode 3.
        npz_meta = dict(base_meta)
        npz_meta["embedded_metadata_format"] = "json_bytes_in_meta_json_array"
        _write_npz_with_metadata(out_path, synthetic_volume_zyx, npz_meta)
        base_meta["physical_units"] = False

    # Per-direction log JSON (same structure for all three modes; the
    # ``output_path`` and ``physical_units`` fields tell the reader which mode
    # produced this output).
    recon_meta = {
        "synthetic_output": str(out_path),
        **base_meta,
        # Shape printed via SITK conventions for the NIfTI modes; for the
        # numpy mode we synthesize the same fields from the reference.
        "sitk_size_xyz": [int(x) for x in reference_nifti.final_size_xyz],
    }
    with open(direction_output_dir / "reconstruction_log.json", "w", encoding="utf-8") as f:
        json.dump(recon_meta, f, indent=2)

    return out_path


# ============================================================
# Inference — one function per translation direction.
# Each builds its own opt, data loader, and model from scratch.
# ============================================================

def run_inference_m1_to_m2(
    direction_output_dir: Path,
    checkpoints_root: str,
    model_name: str,
    preprocess_meta: Dict[str, Any],
    progress_callback: Callable[[int, str], None],
    progress_lo: int,
    progress_hi: int,
) -> Dict[int, np.ndarray]:
    """GAN inference for direction Modality 1 → Modality 2."""
    from options.test_options import TestOptions
    from data import CreateDataLoader
    from models import create_model

    result_dir = direction_output_dir / "testresult"
    ensure_dir(result_dir)

    stem_to_index: Dict[str, int] = {
        Path(r["png_filename"]).stem: int(r["slice_index"])
        for r in preprocess_meta["valid_slices"]
    }

    opt = TestOptions().parse()
    opt.name = model_name
    opt.gpu_ids = [0]
    opt.model = "i2i_mamba_one"
    opt.which_model_netG = "i2i_mamba"
    opt.which_direction = "AtoB"
    opt.dataset_mode = "aligned"
    opt.norm = "batch"
    opt.phase = "test"
    opt.output_nc = 1
    opt.input_nc = 1
    opt.how_many = 100000
    opt.serial_batches = True
    opt.fineSize = MODEL_SIZE
    opt.loadSize = MODEL_SIZE
    opt.results_dir = str(result_dir)
    opt.checkpoints_dir = str(checkpoints_root)
    opt.dataroot = str(direction_output_dir / "axial_formatted")
    opt.nThreads = 1
    opt.batchSize = 1
    opt.no_flip = True

    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    model = create_model(opt)

    generated_slices: Dict[int, np.ndarray] = {}
    total_valid = int(preprocess_meta["number_of_valid_model_slices"])

    for i, data in enumerate(dataset):
        if i >= opt.how_many:
            break

        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        fake_B = visuals.get("fake_B")
        if fake_B is None:
            raise ValueError("Model visuals does not contain fake_B (M1->M2).")

        img_path = model.get_image_paths()
        filename_stem = Path(img_path[0]).stem
        if filename_stem not in stem_to_index:
            raise ValueError(f"Cannot map model output filename to original slice index: {filename_stem}")
        original_slice_index = stem_to_index[filename_stem]

        for suffix, image_obj in (("realA", visuals.get("real_A")), ("realB", visuals.get("real_B")), ("fakeB", fake_B)):
            if image_obj is None:
                continue
            image_u8 = as_uint8_image(image_obj)
            save_path = result_dir / f"{filename_stem}_{suffix}.png"
            if not save_path.exists():
                save_png_uncompressed(save_path, image_u8)
            if suffix == "fakeB":
                generated_slices[original_slice_index] = image_u8

        if (i + 1) % max(1, total_valid // 20) == 0 or (i + 1) == total_valid:
            pct = progress_lo + int((progress_hi - progress_lo) * (i + 1) / max(1, total_valid))
            progress_callback(pct, f"[M1->M2] Generated synthetic slice {i + 1}/{total_valid}")

    if len(generated_slices) != total_valid:
        raise ValueError(
            f"M1->M2 generated slice count mismatch: got {len(generated_slices)}, expected {total_valid}"
        )

    with open(direction_output_dir / "generated_slice_map.json", "w", encoding="utf-8") as f:
        json.dump({str(k): "generated" for k in sorted(generated_slices.keys())}, f, indent=2)

    return generated_slices


def run_inference_m2_to_m1(
    direction_output_dir: Path,
    checkpoints_root: str,
    model_name: str,
    preprocess_meta: Dict[str, Any],
    progress_callback: Callable[[int, str], None],
    progress_lo: int,
    progress_hi: int,
) -> Dict[int, np.ndarray]:
    """GAN inference for direction Modality 2 → Modality 1."""
    from options.test_options import TestOptions
    from data import CreateDataLoader
    from models import create_model

    result_dir = direction_output_dir / "testresult"
    ensure_dir(result_dir)

    stem_to_index: Dict[str, int] = {
        Path(r["png_filename"]).stem: int(r["slice_index"])
        for r in preprocess_meta["valid_slices"]
    }

    opt = TestOptions().parse()
    opt.name = model_name
    opt.gpu_ids = [0]
    opt.model = "i2i_mamba_one"
    opt.which_model_netG = "i2i_mamba"
    opt.which_direction = "AtoB"
    opt.dataset_mode = "aligned"
    opt.norm = "batch"
    opt.phase = "test"
    opt.output_nc = 1
    opt.input_nc = 1
    opt.how_many = 100000
    opt.serial_batches = True
    opt.fineSize = MODEL_SIZE
    opt.loadSize = MODEL_SIZE
    opt.results_dir = str(result_dir)
    opt.checkpoints_dir = str(checkpoints_root)
    opt.dataroot = str(direction_output_dir / "axial_formatted")
    opt.nThreads = 1
    opt.batchSize = 1
    opt.no_flip = True

    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    model = create_model(opt)

    generated_slices: Dict[int, np.ndarray] = {}
    total_valid = int(preprocess_meta["number_of_valid_model_slices"])

    for i, data in enumerate(dataset):
        if i >= opt.how_many:
            break

        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        fake_B = visuals.get("fake_B")
        if fake_B is None:
            raise ValueError("Model visuals does not contain fake_B (M2->M1).")

        img_path = model.get_image_paths()
        filename_stem = Path(img_path[0]).stem
        if filename_stem not in stem_to_index:
            raise ValueError(f"Cannot map model output filename to original slice index: {filename_stem}")
        original_slice_index = stem_to_index[filename_stem]

        for suffix, image_obj in (("realA", visuals.get("real_A")), ("realB", visuals.get("real_B")), ("fakeB", fake_B)):
            if image_obj is None:
                continue
            image_u8 = as_uint8_image(image_obj)
            save_path = result_dir / f"{filename_stem}_{suffix}.png"
            if not save_path.exists():
                save_png_uncompressed(save_path, image_u8)
            if suffix == "fakeB":
                generated_slices[original_slice_index] = image_u8

        if (i + 1) % max(1, total_valid // 20) == 0 or (i + 1) == total_valid:
            pct = progress_lo + int((progress_hi - progress_lo) * (i + 1) / max(1, total_valid))
            progress_callback(pct, f"[M2->M1] Generated synthetic slice {i + 1}/{total_valid}")

    if len(generated_slices) != total_valid:
        raise ValueError(
            f"M2->M1 generated slice count mismatch: got {len(generated_slices)}, expected {total_valid}"
        )

    with open(direction_output_dir / "generated_slice_map.json", "w", encoding="utf-8") as f:
        json.dump({str(k): "generated" for k in sorted(generated_slices.keys())}, f, indent=2)

    return generated_slices


# ============================================================
# Top-level paired pipeline
# ============================================================

def run_paired_reconstruction(
    nifti_path_m1: str,
    nifti_path_m2: str,
    modality_m1: str,
    modality_m2: str,
    checkpoints_root: str,
    model_name_m1_to_m2: str,
    model_name_m2_to_m1: str,
    output_root: str,
    fill_strategy: str,
    output_mode: str,
    progress_callback: Callable[[int, str], None],
) -> str:
    """Run both directions sequentially, producing two synthetic outputs.

    The output directory is cleaned (or created) at the start of the run so
    repeated runs don't fail on existing files. Both synthetic outputs land in
    ``<output_root>/synthetic/``; per-direction working files (PNGs, formatted
    dataset, GAN testresult, JSON sidecars) live in ``m1_to_m2/`` and
    ``m2_to_m1/`` subdirectories.

    ``output_mode`` selects the output format:
      - ``inverse_scaled_nifti`` : default. float32 NIfTI in physical units.
      - ``raw_uint8_nifti``      : uint8 NIfTI in [0, 255] (no inverse-scaling).
      - ``numpy_slices``         : .npz with embedded JSON metadata, no NIfTI.
    """
    output_root_path = Path(output_root)

    modality_m1 = modality_m1.upper().strip()
    modality_m2 = modality_m2.upper().strip()
    if modality_m1 not in MODALITY_CHOICES:
        raise ValueError(f"Invalid modality 1: {modality_m1}")
    if modality_m2 not in MODALITY_CHOICES:
        raise ValueError(f"Invalid modality 2: {modality_m2}")
    if output_mode not in OUTPUT_MODE_CHOICES:
        raise ValueError(f"Invalid output_mode: {output_mode}")
    if fill_strategy not in FILL_STRATEGY_BY_MODE[output_mode]:
        raise ValueError(
            f"fill_strategy {fill_strategy!r} is not valid for output_mode {output_mode!r}. "
            f"Allowed: {FILL_STRATEGY_BY_MODE[output_mode]}"
        )
    if not model_name_m1_to_m2 or not model_name_m2_to_m1:
        raise ValueError("Both model checkpoint names must be provided.")
    if not checkpoints_root:
        raise ValueError("Checkpoints root directory must be provided.")

    # Verify the named checkpoint subdirectories actually exist under the root.
    ckpt_root_path = Path(checkpoints_root)
    if not (ckpt_root_path / model_name_m1_to_m2).is_dir():
        raise ValueError(f"Model 1 checkpoint subdir not found: {ckpt_root_path / model_name_m1_to_m2}")
    if not (ckpt_root_path / model_name_m2_to_m1).is_dir():
        raise ValueError(f"Model 2 checkpoint subdir not found: {ckpt_root_path / model_name_m2_to_m1}")

    # 0. Clean / recreate the output root before anything else. Repeated runs
    #    against the same output dir would otherwise fail on existing PNGs.
    if output_root_path.exists():
        progress_callback(1, f"Cleaning existing output directory: {output_root_path}")
        shutil.rmtree(output_root_path)
    output_root_path.mkdir(parents=True, exist_ok=True)

    # Single folder for both synthetic .nii.gz outputs.
    synthetic_dir = output_root_path / "synthetic"
    synthetic_dir.mkdir()

    # 1. Load both volumes once (used for both directions: as input in one,
    #    as paired ground truth in the other).
    progress_callback(2, f"Loading Modality 1 ({modality_m1}) NIfTI...")
    nifti_m1 = load_nifti_ras(nifti_path_m1)
    progress_callback(5, f"Loaded {modality_m1}: orientation={nifti_m1.final_orientation}, array shape ZYX={nifti_m1.data_zyx.shape}")

    progress_callback(7, f"Loading Modality 2 ({modality_m2}) NIfTI...")
    nifti_m2 = load_nifti_ras(nifti_path_m2)
    progress_callback(10, f"Loaded {modality_m2}: orientation={nifti_m2.final_orientation}, array shape ZYX={nifti_m2.data_zyx.shape}")

    # 2. Validate paired-registered geometry. Pipeline is voxel-parallel.
    progress_callback(12, "Validating paired geometry (shape, spacing, origin, direction)...")
    validate_paired_geometry(nifti_m1, nifti_m2)

    # 3. Compute auto-rules once per volume; each plays both roles across the two directions.
    progress_callback(14, f"Computing auto-window for {modality_m1}...")
    rule_m1 = compute_normalization_params(nifti_m1, modality_m1)
    progress_callback(16, f"  {modality_m1} window: [{rule_m1['clip_min']:.4g}, {rule_m1['clip_max']:.4g}]  ({rule_m1['method']})")

    progress_callback(18, f"Computing auto-window for {modality_m2}...")
    rule_m2 = compute_normalization_params(nifti_m2, modality_m2)
    progress_callback(20, f"  {modality_m2} window: [{rule_m2['clip_min']:.4g}, {rule_m2['clip_max']:.4g}]  ({rule_m2['method']})")

    # ---- Direction A: M1 -> M2 ----
    dir_a_root = output_root_path / "m1_to_m2"
    ensure_dir(dir_a_root)
    progress_callback(22, f"=== Direction 1: {modality_m1} -> {modality_m2} ===")
    progress_callback(23, "Extracting M1 axial slices (encoded with M1 input rule)...")
    pre_a = extract_axial_slices_for_direction(
        input_nifti=nifti_m1,
        input_modality=modality_m1,
        input_norm_rule=rule_m1,
        target_modality=modality_m2,
        target_norm_rule=rule_m2,
        direction_output_dir=dir_a_root,
        progress_callback=progress_callback,
        progress_lo=23,
        progress_hi=35,
    )

    progress_callback(38, f"Running M1->M2 GAN inference ({pre_a['number_of_valid_model_slices']} valid slices, {pre_a['number_of_skipped_slices']} skipped)...")
    gen_a = run_inference_m1_to_m2(
        direction_output_dir=dir_a_root,
        checkpoints_root=checkpoints_root,
        model_name=model_name_m1_to_m2,
        preprocess_meta=pre_a,
        progress_callback=progress_callback,
        progress_lo=38,
        progress_hi=48,
    )

    progress_callback(48, f"Reconstructing synthetic {modality_m2} (target rule: M2; output_mode: {output_mode}; fill: {fill_strategy})...")
    synth_a_path = reconstruct_synthetic_nifti_for_direction(
        generated_slices=gen_a,
        preprocess_meta=pre_a,
        reference_nifti=nifti_m1,
        paired_volume_zyx=nifti_m2.data_zyx,
        target_norm_rule=rule_m2,
        direction_output_dir=dir_a_root,
        synthetic_output_dir=synthetic_dir,
        input_modality=modality_m1,
        target_modality=modality_m2,
        fill_strategy=fill_strategy,
        output_mode=output_mode,
    )
    progress_callback(50, f"Saved synthetic {modality_m2}: {synth_a_path.name}")

    # ---- Direction B: M2 -> M1 ----
    dir_b_root = output_root_path / "m2_to_m1"
    ensure_dir(dir_b_root)
    progress_callback(52, f"=== Direction 2: {modality_m2} -> {modality_m1} ===")
    progress_callback(53, "Extracting M2 axial slices (encoded with M2 input rule)...")
    pre_b = extract_axial_slices_for_direction(
        input_nifti=nifti_m2,
        input_modality=modality_m2,
        input_norm_rule=rule_m2,
        target_modality=modality_m1,
        target_norm_rule=rule_m1,
        direction_output_dir=dir_b_root,
        progress_callback=progress_callback,
        progress_lo=53,
        progress_hi=65,
    )

    progress_callback(68, f"Running M2->M1 GAN inference ({pre_b['number_of_valid_model_slices']} valid slices, {pre_b['number_of_skipped_slices']} skipped)...")
    gen_b = run_inference_m2_to_m1(
        direction_output_dir=dir_b_root,
        checkpoints_root=checkpoints_root,
        model_name=model_name_m2_to_m1,
        preprocess_meta=pre_b,
        progress_callback=progress_callback,
        progress_lo=68,
        progress_hi=92,
    )

    progress_callback(92, f"Reconstructing synthetic {modality_m1} (target rule: M1; output_mode: {output_mode}; fill: {fill_strategy})...")
    synth_b_path = reconstruct_synthetic_nifti_for_direction(
        generated_slices=gen_b,
        preprocess_meta=pre_b,
        reference_nifti=nifti_m2,
        paired_volume_zyx=nifti_m1.data_zyx,
        target_norm_rule=rule_m1,
        direction_output_dir=dir_b_root,
        synthetic_output_dir=synthetic_dir,
        input_modality=modality_m2,
        target_modality=modality_m1,
        fill_strategy=fill_strategy,
        output_mode=output_mode,
    )
    progress_callback(98, f"Saved synthetic {modality_m1}: {synth_b_path.name}")

    # Run-level summary at the output root.
    summary = {
        "output_root": str(output_root_path),
        "synthetic_dir": str(synthetic_dir),
        "modality_1": modality_m1,
        "modality_2": modality_m2,
        "input_nifti_m1": str(nifti_m1.path),
        "input_nifti_m2": str(nifti_m2.path),
        "checkpoints_root": str(checkpoints_root),
        "model_name_m1_to_m2": model_name_m1_to_m2,
        "model_name_m2_to_m1": model_name_m2_to_m1,
        "output_mode": output_mode,
        "fill_strategy": fill_strategy,
        "rule_m1": rule_m1,
        "rule_m2": rule_m2,
        "synthetic_m2_from_m1": str(synth_a_path),
        "synthetic_m1_from_m2": str(synth_b_path),
        "shape_xyz": [int(x) for x in nifti_m1.final_size_xyz],
        "spacing_xyz": [float(x) for x in nifti_m1.spacing_xyz],
    }
    with open(output_root_path / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    progress_callback(100, "Completed successfully.")
    return (
        "Paired reconstruction finished.\n"
        f"Output root: {output_root_path}\n"
        f"Synthetic outputs in: {synthetic_dir}\n"
        f"Modality 1 ({modality_m1}): {nifti_path_m1}\n"
        f"Modality 2 ({modality_m2}): {nifti_path_m2}\n"
        f"Checkpoints root: {checkpoints_root}\n"
        f"Model M1->M2: {model_name_m1_to_m2}\n"
        f"Model M2->M1: {model_name_m2_to_m1}\n"
        f"Output mode: {output_mode}\n"
        f"Fill strategy: {fill_strategy}\n"
        f"Synthetic {modality_m2} (from {modality_m1}): {synth_a_path}\n"
        f"Synthetic {modality_m1} (from {modality_m2}): {synth_b_path}\n"
    )


# ============================================================
# GUI
# ============================================================

@dataclass
class AppState:
    nifti_path_m1: str = ""
    nifti_path_m2: str = ""
    checkpoints_root: str = ""
    model_name_m1_to_m2: str = ""
    model_name_m2_to_m1: str = ""
    output_root: str = ""


class BackgroundWorker(threading.Thread):
    def __init__(self, target: Callable, args: tuple, message_queue: queue.Queue):
        super().__init__(daemon=True)
        self.target = target
        self.args = args
        self.message_queue = message_queue

    def run(self) -> None:
        try:
            result = self.target(*self.args)
            self.message_queue.put(("done", result))
        except Exception as exc:
            tb = traceback.format_exc()
            self.message_queue.put(("error", f"{exc}\n\nTraceback:\n{tb}"))


class NiftiGanGuiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Paired NIfTI GAN Reconstruction Utility")
        self.root.geometry("1080x860")
        self.root.minsize(900, 700)
        self.state = AppState()
        self.message_queue: queue.Queue = queue.Queue()
        self.current_worker: Optional[BackgroundWorker] = None
        self._build_ui()
        self._poll_queue()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Paired NIfTI Axial Slice → GAN Synthetic Volume Reconstruction",
            font=("Arial", 15, "bold"),
        ).pack(anchor="w", pady=(0, 12))

        # ---- Modality 1 / Modality 2 input panel ----
        inputs_frame = ttk.LabelFrame(outer, text="Paired Inputs", padding=10)
        inputs_frame.pack(fill="x", pady=(0, 10))

        # Modality 1
        ttk.Label(inputs_frame, text="Modality 1:").grid(row=0, column=0, sticky="w", pady=4)
        self.m1_modality_var = tk.StringVar(value=INPUT_MODALITY_PLACEHOLDER)
        self.m1_modality_combo = ttk.Combobox(
            inputs_frame, textvariable=self.m1_modality_var,
            values=(INPUT_MODALITY_PLACEHOLDER,) + MODALITY_CHOICES, state="readonly", width=18,
        )
        self.m1_modality_combo.grid(row=0, column=1, sticky="w", padx=(8, 12), pady=4)

        self.m1_browse_button = ttk.Button(inputs_frame, text="Browse Modality 1 NIfTI...", command=self.on_browse_m1)
        self.m1_browse_button.grid(row=0, column=2, sticky="ew", padx=(0, 8), pady=4)
        self.m1_path_var = tk.StringVar(value="Not selected")
        ttk.Entry(inputs_frame, textvariable=self.m1_path_var, state="readonly").grid(row=0, column=3, sticky="ew", padx=(0, 0), pady=4)

        # Modality 2
        ttk.Label(inputs_frame, text="Modality 2:").grid(row=1, column=0, sticky="w", pady=4)
        self.m2_modality_var = tk.StringVar(value=INPUT_MODALITY_PLACEHOLDER)
        self.m2_modality_combo = ttk.Combobox(
            inputs_frame, textvariable=self.m2_modality_var,
            values=(INPUT_MODALITY_PLACEHOLDER,) + MODALITY_CHOICES, state="readonly", width=18,
        )
        self.m2_modality_combo.grid(row=1, column=1, sticky="w", padx=(8, 12), pady=4)

        self.m2_browse_button = ttk.Button(inputs_frame, text="Browse Modality 2 NIfTI...", command=self.on_browse_m2)
        self.m2_browse_button.grid(row=1, column=2, sticky="ew", padx=(0, 8), pady=4)
        self.m2_path_var = tk.StringVar(value="Not selected")
        ttk.Entry(inputs_frame, textvariable=self.m2_path_var, state="readonly").grid(row=1, column=3, sticky="ew", padx=(0, 0), pady=4)

        inputs_frame.columnconfigure(3, weight=1)

        # ---- Model checkpoints ----
        models_frame = ttk.LabelFrame(outer, text="Model Checkpoints", padding=10)
        models_frame.pack(fill="x", pady=(0, 10))

        self.checkpoints_root_button = ttk.Button(
            models_frame,
            text="Browse Checkpoints Root Directory...",
            command=self.on_browse_checkpoints_root,
        )
        self.checkpoints_root_button.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=4)
        self.checkpoints_root_var = tk.StringVar(value="Not selected")
        ttk.Entry(models_frame, textvariable=self.checkpoints_root_var, state="readonly").grid(
            row=0, column=1, columnspan=2, sticky="ew", pady=4,
        )

        ttk.Label(models_frame, text="Model 1 (M1 → M2):").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
        self.model_a_var = tk.StringVar(value="")
        self.model_a_combo = ttk.Combobox(
            models_frame, textvariable=self.model_a_var, state="readonly", values=(),
        )
        self.model_a_combo.grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(models_frame, text="Model 2 (M2 → M1):").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
        self.model_b_var = tk.StringVar(value="")
        self.model_b_combo = ttk.Combobox(
            models_frame, textvariable=self.model_b_var, state="readonly", values=(),
        )
        self.model_b_combo.grid(row=2, column=1, sticky="ew", pady=4)

        models_frame.columnconfigure(1, weight=1)

        # ---- Output and reconstruction settings ----
        settings_frame = ttk.LabelFrame(outer, text="Output and Settings", padding=10)
        settings_frame.pack(fill="x", pady=(0, 10))

        self.output_button = ttk.Button(settings_frame, text="Browse Output Directory...", command=self.on_browse_output)
        self.output_button.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=4)
        self.output_path_var = tk.StringVar(value="Not selected")
        ttk.Entry(settings_frame, textvariable=self.output_path_var, state="readonly").grid(row=0, column=1, sticky="ew", columnspan=3, pady=4)

        ttk.Label(settings_frame, text="Output mode:").grid(row=1, column=0, sticky="w", pady=(8, 4))
        self.output_mode_var = tk.StringVar(value=OUTPUT_MODE_INVERSE_SCALED)
        # Combo holds the displayed labels; we map back to mode IDs via OUTPUT_MODE_LABEL.
        self.output_mode_combo = ttk.Combobox(
            settings_frame,
            state="readonly",
            values=[OUTPUT_MODE_LABEL[m] for m in OUTPUT_MODE_CHOICES],
            width=48,
        )
        self.output_mode_combo.current(0)  # inverse-scaled = default
        self.output_mode_combo.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=(8, 4))
        self.output_mode_combo.bind("<<ComboboxSelected>>", self._on_output_mode_changed)

        ttk.Label(settings_frame, text="Fill strategy for empty slices:").grid(row=2, column=0, sticky="w", pady=(4, 4))
        self.fill_strategy_var = tk.StringVar()
        # Filled in reactively by ``_repopulate_fill_strategy_combo``.
        self.fill_strategy_combo = ttk.Combobox(
            settings_frame,
            state="readonly",
            values=[],
            width=48,
        )
        self.fill_strategy_combo.grid(row=2, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=(4, 4))
        self._repopulate_fill_strategy_combo()

        settings_frame.columnconfigure(1, weight=1)

        # ---- Run button ----
        run_frame = ttk.Frame(outer)
        run_frame.pack(fill="x", pady=(0, 10))
        self.run_button = ttk.Button(run_frame, text="Run Reconstruction (both directions)", command=self.on_run)
        self.run_button.pack(fill="x")

        # ---- Progress and logs ----
        progress_frame = ttk.LabelFrame(outer, text="Progress", padding=10)
        progress_frame.pack(fill="x", pady=(0, 10))
        self.progress_var = tk.IntVar(value=0)
        ttk.Progressbar(progress_frame, orient="horizontal", mode="determinate",
                        maximum=100, variable=self.progress_var).pack(fill="x", pady=(0, 8))
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(progress_frame, textvariable=self.status_var).pack(anchor="w")

        log_frame = ttk.LabelFrame(outer, text="Logs", padding=10)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, wrap="word", height=24)
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_text.configure(state="disabled")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scrollbar.set)

    # --------- Helpers ---------

    def append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def set_busy_state(self, is_busy: bool) -> None:
        state = "disabled" if is_busy else "normal"
        for w in (
            self.m1_browse_button, self.m2_browse_button,
            self.checkpoints_root_button,
            self.output_button, self.run_button,
        ):
            w.configure(state=state)
        readonly_state = "disabled" if is_busy else "readonly"
        self.m1_modality_combo.configure(state=readonly_state)
        self.m2_modality_combo.configure(state=readonly_state)
        self.model_a_combo.configure(state=readonly_state)
        self.model_b_combo.configure(state=readonly_state)

    def update_progress(self, percent: int, status_text: str) -> None:
        self.progress_var.set(max(0, min(100, int(percent))))
        self.status_var.set(status_text)
        self.append_log(status_text)

    def make_progress_callback(self) -> Callable[[int, str], None]:
        def callback(percent: int, text: str) -> None:
            self.message_queue.put(("progress", (percent, text)))
        return callback

    def start_worker(self, target: Callable, args: tuple) -> None:
        if self.current_worker is not None and self.current_worker.is_alive():
            messagebox.showwarning("Busy", "Another task is already running.")
            return
        self.progress_var.set(0)
        self.status_var.set("Starting...")
        self.set_busy_state(True)
        self.current_worker = BackgroundWorker(target=target, args=args, message_queue=self.message_queue)
        self.current_worker.start()

    def _poll_queue(self) -> None:
        try:
            while True:
                msg_type, payload = self.message_queue.get_nowait()
                if msg_type == "progress":
                    percent, text = payload
                    self.update_progress(percent, text)
                elif msg_type == "done":
                    self.set_busy_state(False)
                    self.progress_var.set(100)
                    self.status_var.set("Completed")
                    self.append_log("\n=== FINAL RESULT ===")
                    self.append_log(payload)
                    self.append_log("====================\n")
                elif msg_type == "error":
                    self.set_busy_state(False)
                    self.status_var.set("Error")
                    self.append_log(f"ERROR: {payload}")
                    messagebox.showerror("Error", payload)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._poll_queue)

    # --------- Browse handlers ---------

    def on_browse_m1(self) -> None:
        f = filedialog.askopenfilename(
            title="Select Modality 1 NIfTI",
            filetypes=(("NIfTI files", "*.nii *.nii.gz"), ("All files", "*.*")),
        )
        if f:
            p = Path(f)
            if not is_nifti_path(p):
                messagebox.showerror("Invalid file", "Only .nii and .nii.gz files are allowed.")
                return
            self.state.nifti_path_m1 = f
            self.m1_path_var.set(f)
            self.append_log(f"Modality 1 NIfTI selected: {f}")
            # Auto-detect modality from filename / parent directory.
            guess = guess_modality_from_path(f)
            if guess:
                self.m1_modality_var.set(guess)
                self.append_log(f"  Auto-detected Modality 1 type: {guess}")
            else:
                self.append_log("  Could not auto-detect modality; please set it manually.")

    def on_browse_m2(self) -> None:
        f = filedialog.askopenfilename(
            title="Select Modality 2 NIfTI",
            filetypes=(("NIfTI files", "*.nii *.nii.gz"), ("All files", "*.*")),
        )
        if f:
            p = Path(f)
            if not is_nifti_path(p):
                messagebox.showerror("Invalid file", "Only .nii and .nii.gz files are allowed.")
                return
            self.state.nifti_path_m2 = f
            self.m2_path_var.set(f)
            self.append_log(f"Modality 2 NIfTI selected: {f}")
            guess = guess_modality_from_path(f)
            if guess:
                self.m2_modality_var.set(guess)
                self.append_log(f"  Auto-detected Modality 2 type: {guess}")
            else:
                self.append_log("  Could not auto-detect modality; please set it manually.")

    def on_browse_checkpoints_root(self) -> None:
        d = filedialog.askdirectory(title="Select Checkpoints Root Directory")
        if not d:
            return
        root_path = Path(d)
        try:
            subdirs = sorted([sd.name for sd in root_path.iterdir() if sd.is_dir()])
        except OSError as exc:
            messagebox.showerror("Cannot read directory", f"Failed to list subdirectories of:\n{d}\n\n{exc}")
            return

        if not subdirs:
            messagebox.showwarning(
                "No subdirectories",
                f"No subdirectories found in:\n{d}\n\n"
                "The checkpoints root must contain one subfolder per trained model "
                "(each subfolder name becomes opt.name at inference time).",
            )
            self.state.checkpoints_root = ""
            self.checkpoints_root_var.set("Not selected")
            self.model_a_combo.configure(values=())
            self.model_b_combo.configure(values=())
            self.model_a_var.set("")
            self.model_b_var.set("")
            return

        self.state.checkpoints_root = d
        self.checkpoints_root_var.set(d)
        self.model_a_combo.configure(values=tuple(subdirs))
        self.model_b_combo.configure(values=tuple(subdirs))
        # Reset previous selections — they may not exist in the new root.
        self.model_a_var.set("")
        self.model_b_var.set("")
        self.append_log(f"Checkpoints root selected: {d}")
        self.append_log(f"  Found {len(subdirs)} model subdirectories: {', '.join(subdirs)}")

    def _current_output_mode(self) -> str:
        """Convert the displayed combo label back to its OUTPUT_MODE_* ID."""
        label = self.output_mode_combo.get()
        for mode_id, mode_label in OUTPUT_MODE_LABEL.items():
            if mode_label == label:
                return mode_id
        return OUTPUT_MODE_INVERSE_SCALED

    def _current_fill_strategy(self) -> str:
        """Convert the displayed fill-strategy label back to its FILL_* ID."""
        label = self.fill_strategy_combo.get()
        for strat_id, strat_label in FILL_STRATEGY_LABEL.items():
            if strat_label == label:
                return strat_id
        # Combo wasn't populated yet; fall back to mode default.
        return DEFAULT_FILL_BY_MODE[self._current_output_mode()]

    def _repopulate_fill_strategy_combo(self) -> None:
        """Refresh the fill-strategy combo to match the active output mode.

        Called once at startup and again whenever the output-mode combo
        changes. Resets the selection to the per-mode default.
        """
        mode_id = self._current_output_mode()
        valid_ids = FILL_STRATEGY_BY_MODE[mode_id]
        labels = [FILL_STRATEGY_LABEL[s] for s in valid_ids]
        default_id = DEFAULT_FILL_BY_MODE[mode_id]
        default_label = FILL_STRATEGY_LABEL[default_id]
        self.fill_strategy_combo["values"] = labels
        self.fill_strategy_combo.set(default_label)

    def _on_output_mode_changed(self, _event=None) -> None:
        self._repopulate_fill_strategy_combo()
        mode_id = self._current_output_mode()
        self.append_log(f"Output mode set to: {mode_id} ({OUTPUT_MODE_LABEL[mode_id]})")

    def on_browse_output(self) -> None:
        d = filedialog.askdirectory(title="Select Output Root Directory")
        if d:
            self.state.output_root = d
            self.output_path_var.set(d)
            self.append_log(f"Output directory selected: {d}")

    def on_run(self) -> None:
        # Validate inputs
        if not self.state.nifti_path_m1:
            messagebox.showwarning("Missing input", "Please select Modality 1 NIfTI.")
            return
        if not self.state.nifti_path_m2:
            messagebox.showwarning("Missing input", "Please select Modality 2 NIfTI.")
            return
        if not self.state.checkpoints_root:
            messagebox.showwarning("Missing checkpoints", "Please select the checkpoints root directory.")
            return
        model_a = self.model_a_var.get().strip()
        model_b = self.model_b_var.get().strip()
        if not model_a:
            messagebox.showwarning("Missing model", "Please select the M1 → M2 model from the dropdown.")
            return
        if not model_b:
            messagebox.showwarning("Missing model", "Please select the M2 → M1 model from the dropdown.")
            return
        if not self.state.output_root:
            messagebox.showwarning("Missing output", "Please select the output directory.")
            return

        m1 = self.m1_modality_var.get().strip()
        m2 = self.m2_modality_var.get().strip()
        if m1 not in MODALITY_CHOICES:
            messagebox.showwarning("Missing modality", "Please select Modality 1 type.")
            return
        if m2 not in MODALITY_CHOICES:
            messagebox.showwarning("Missing modality", "Please select Modality 2 type.")
            return
        if m1 == m2:
            if not messagebox.askyesno(
                "Same modality on both sides",
                f"Modality 1 and Modality 2 are both {m1}. Continue anyway?",
            ):
                return

        if model_a == model_b:
            if not messagebox.askyesno(
                "Same model for both directions",
                f"Both directions point to the same checkpoint subfolder ({model_a}). Continue anyway?",
            ):
                return

        output_mode = self._current_output_mode()
        if output_mode not in OUTPUT_MODE_CHOICES:
            messagebox.showwarning("Invalid setting", "Please select a valid output mode.")
            return
        fill_strategy = self._current_fill_strategy()
        if fill_strategy not in FILL_STRATEGY_BY_MODE[output_mode]:
            messagebox.showwarning(
                "Invalid setting",
                f"Fill strategy {fill_strategy!r} is not valid for output mode "
                f"{output_mode!r}. Please re-select.",
            )
            return

        # Output directory cleaning. The worker thread will do the actual rmtree;
        # here we just confirm with the user when the directory has contents,
        # so they don't accidentally wipe something important.
        out_dir = Path(self.state.output_root)
        if out_dir.exists():
            try:
                has_content = any(out_dir.iterdir())
            except OSError:
                has_content = False
            if has_content:
                if not messagebox.askyesno(
                    "Output directory not empty",
                    f"The output directory\n\n{out_dir}\n\nis not empty. "
                    "ALL existing contents will be deleted before reconstruction. Proceed?",
                ):
                    return

        self.state.model_name_m1_to_m2 = model_a
        self.state.model_name_m2_to_m1 = model_b

        self.append_log(
            f"Starting paired NIfTI GAN reconstruction run "
            f"(output_mode={output_mode}, fill_strategy={fill_strategy})..."
        )
        self.start_worker(
            run_paired_reconstruction,
            (
                self.state.nifti_path_m1,
                self.state.nifti_path_m2,
                m1,
                m2,
                self.state.checkpoints_root,
                self.state.model_name_m1_to_m2,
                self.state.model_name_m2_to_m1,
                self.state.output_root,
                fill_strategy,
                output_mode,
                self.make_progress_callback(),
            ),
        )


def main() -> None:
    root = tk.Tk()
    NiftiGanGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
