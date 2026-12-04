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

FILL_STRATEGY_CHOICES = ("copy_from_paired", "constant_fill")
OUTPUT_INTENSITY_MODE_CHOICES = ("inverse_scaled", "raw_0_255")

MODEL_SIZE = 256

# Tokens used to auto-detect modality from a NIfTI filename / parent dir name.
_MODALITY_TOKEN_MAP = {
    "CT":  {"ct", "cta", "cbct"},
    "PET": {"pet", "pt"},
    "MRI": {"mri", "mr", "mra", "t1", "t1w", "t1wi", "t2", "t2w", "t2wi", "flair", "t2flair"},
}


def guess_modality_from_path(path) -> Optional[str]:
    s = str(path).lower()
    tokens = [t for t in re.split(r"[_\-./\\\s]+", s) if t]
    for token in tokens:
        for modality, keywords in _MODALITY_TOKEN_MAP.items():
            if token in keywords:
                return modality
    return None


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
    data_zyx: np.ndarray
    original_orientation: str
    final_orientation: str
    was_reoriented: bool
    original_size_xyz: Tuple[int, int, int]
    final_size_xyz: Tuple[int, int, int]
    spacing_xyz: Tuple[float, float, float]
    origin_xyz: Tuple[float, float, float]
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


def make_sitk_image_from_zyx(volume_zyx: np.ndarray, reference: SitkRasData) -> sitk.Image:
    if volume_zyx.ndim != 3:
        raise ValueError(f"Expected ZYX volume, got shape={volume_zyx.shape}")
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

    out_img = sitk.GetImageFromArray(volume_zyx.astype(np.float32))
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
    cmin = float(norm_params["clip_min"])
    cmax = float(norm_params["clip_max"])
    if math.isclose(cmin, cmax):
        return np.zeros(slice_array.shape, dtype=np.uint8)

    arr = np.nan_to_num(slice_array.astype(np.float32, copy=False), nan=cmin, posinf=cmax, neginf=cmin)
    arr = np.clip(arr, cmin, cmax)
    out = (arr - cmin) / (cmax - cmin)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


# ============================================================
# Save normalized original NIfTI as raw 0-255 uint8
# ============================================================

def save_normalized_original_nifti(
    nifti: SitkRasData,
    norm_rule: Dict[str, Any],
    modality: str,
    original_output_dir: Path,
) -> Path:
    """Normalize the full volume to 0-255 uint8 and save as NIfTI, preserving geometry."""
    ensure_dir(original_output_dir)

    volume = nifti.data_zyx.astype(np.float32, copy=False)
    cmin = float(norm_rule["clip_min"])
    cmax = float(norm_rule["clip_max"])
    if math.isclose(cmin, cmax):
        cmax = cmin + 1.0

    volume = np.nan_to_num(volume, nan=cmin, posinf=cmax, neginf=cmin)
    volume = np.clip(volume, cmin, cmax)
    normalized = (volume - cmin) / (cmax - cmin)
    normalized_u8 = np.clip(np.round(normalized * 255.0), 0, 255).astype(np.float32)

    out_img = sitk.GetImageFromArray(normalized_u8)
    out_img.SetSpacing(nifti.spacing_xyz)
    out_img.SetOrigin(nifti.origin_xyz)
    out_img.SetDirection(nifti.direction_3x3)
    out_img.SetMetaData("descrip", f"Normalized {modality} RAS raw 0-255")
    out_img.SetMetaData("modality", modality)

    # Build output filename: original stem + _normalized suffix
    original_stem = nifti.path.name
    # Strip .nii.gz or .nii
    if original_stem.endswith(".nii.gz"):
        base = original_stem[:-7]
    elif original_stem.endswith(".nii"):
        base = original_stem[:-4]
    else:
        base = original_stem

    out_name = f"{base}_normalized.nii.gz"
    out_path = original_output_dir / out_name

    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing NIfTI: {out_path}")

    sitk.WriteImage(out_img, str(out_path), True)
    return out_path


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
        "source_shape_zyx": [int(x) for x in data.shape],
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
# Reconstruction (per-direction)
# ============================================================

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
    output_intensity_mode: str,
) -> Path:
    if fill_strategy not in FILL_STRATEGY_CHOICES:
        raise ValueError(f"Unknown fill_strategy: {fill_strategy}. Allowed: {FILL_STRATEGY_CHOICES}")
    if output_intensity_mode not in OUTPUT_INTENSITY_MODE_CHOICES:
        raise ValueError(
            f"Unknown output_intensity_mode: {output_intensity_mode}. "
            f"Allowed: {OUTPUT_INTENSITY_MODE_CHOICES}"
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
    inv_scale = (cmax - cmin) / 255.0

    filled_records: List[Dict] = []
    final_slices: List[np.ndarray] = []

    for z in range(num_slices):
        if z in skipped_by_index:
            status = skipped_by_index[z]
            if fill_strategy == "copy_from_paired":
                fill_u8 = normalize_slice_to_png(paired_volume_zyx[z, :, :], target_norm_rule)
                filled_records.append({
                    "slice_index": int(z),
                    "input_status": status,
                    "source": f"normalized_paired_{target_modality}_z={z}",
                })
            else:
                fill_value = 255 if status == "white" else 0
                fill_u8 = np.full((src_y, src_x), fill_value, dtype=np.uint8)
                filled_records.append({
                    "slice_index": int(z),
                    "input_status": status,
                    "source": f"constant_0_255={fill_value}",
                })
            slice_u8 = fill_u8
        else:
            if z not in generated_slices:
                raise ValueError(f"Missing generated synthetic slice for original slice index {z}")
            slice_u8 = as_uint8_image(generated_slices[z])

            if slice_u8.shape[0] != src_y or slice_u8.shape[1] != src_x:
                interp = cv2.INTER_AREA if (src_y * src_x) < (slice_u8.shape[0] * slice_u8.shape[1]) else cv2.INTER_CUBIC
                slice_u8 = cv2.resize(slice_u8, (src_x, src_y), interpolation=interp)

        if output_intensity_mode == "inverse_scaled":
            out_slice = slice_u8.astype(np.float32) * inv_scale + cmin
        else:
            out_slice = slice_u8.astype(np.float32)

        final_slices.append(out_slice)

    synthetic_volume_zyx = np.stack(final_slices, axis=0).astype(np.float32)
    synthetic_image = make_sitk_image_from_zyx(synthetic_volume_zyx, reference_nifti)
    if output_intensity_mode == "inverse_scaled":
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; inverse-scaled target physical units")
        out_name = f"synthetic_{target_modality}_from_{input_modality}_RAS.nii.gz"
        physical_units = True
        saved_intensity_range = [float(cmin), float(cmax)]
    else:
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; raw GAN 0-255 intensities")
        out_name = f"synthetic_{target_modality}_from_{input_modality}_RAS_raw_0_255.nii.gz"
        physical_units = False
        saved_intensity_range = [0.0, 255.0]
    synthetic_image.SetMetaData("modality", target_modality)
    synthetic_image.SetMetaData("intensity_mode", output_intensity_mode)

    out_path = synthetic_output_dir / out_name
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing NIfTI: {out_path}")
    sitk.WriteImage(synthetic_image, str(out_path), True)

    recon_meta = {
        "synthetic_nifti": str(out_path),
        "input_modality": input_modality,
        "target_modality": target_modality,
        "fill_strategy": fill_strategy,
        "output_intensity_mode": output_intensity_mode,
        "target_normalization_rule": target_norm_rule,
        "physical_units": physical_units,
        "saved_intensity_range": saved_intensity_range,
        "shape_zyx": [int(x) for x in synthetic_volume_zyx.shape],
        "sitk_size_xyz": [int(x) for x in synthetic_image.GetSize()],
        "spacing_xyz": [float(x) for x in synthetic_image.GetSpacing()],
        "origin_xyz": [float(x) for x in synthetic_image.GetOrigin()],
        "direction_3x3_rowmajor": [float(x) for x in synthetic_image.GetDirection()],
        "filled_slices": filled_records,
        "generated_slice_indices": sorted([int(k) for k in generated_slices.keys()]),
    }
    with open(direction_output_dir / "reconstruction_log.json", "w", encoding="utf-8") as f:
        json.dump(recon_meta, f, indent=2)

    return out_path


# ============================================================
# Inference — two separate functions per direction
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
# Subdirectory discovery and modality pairing
# ============================================================

def discover_input_pairs(input_root: str) -> List[Dict[str, Any]]:
    """Scan input_root for subdirectories containing exactly two NIfTI files.

    Returns a list of dicts, each with:
      - subdir_name: str
      - subdir_path: Path
      - nifti_m1_path: Path   (first by guessed modality sort order)
      - nifti_m2_path: Path
      - modality_m1: str
      - modality_m2: str
      - errors: list of str  (non-empty means this subdir will be skipped)
    """
    root = Path(input_root)
    results = []

    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue

        nifti_files = [f for f in sorted(subdir.iterdir()) if is_nifti_path(f)]
        entry: Dict[str, Any] = {
            "subdir_name": subdir.name,
            "subdir_path": subdir,
            "errors": [],
        }

        if len(nifti_files) != 2:
            entry["errors"].append(
                f"Expected exactly 2 NIfTI files, found {len(nifti_files)}: "
                + ", ".join(f.name for f in nifti_files)
            )
            results.append(entry)
            continue

        # Guess modality for each file from its filename
        modalities = []
        for f in nifti_files:
            guess = guess_modality_from_path(f)
            modalities.append(guess)

        if None in modalities:
            unresolved = [nifti_files[i].name for i, m in enumerate(modalities) if m is None]
            entry["errors"].append(
                f"Could not auto-detect modality for: {', '.join(unresolved)}. "
                "Rename files to include ct/pet/mri token."
            )
            results.append(entry)
            continue

        if modalities[0] == modalities[1]:
            entry["errors"].append(
                f"Both files detected as the same modality ({modalities[0]}): "
                + ", ".join(f.name for f in nifti_files)
            )
            results.append(entry)
            continue

        entry["nifti_m1_path"] = nifti_files[0]
        entry["nifti_m2_path"] = nifti_files[1]
        entry["modality_m1"] = modalities[0]
        entry["modality_m2"] = modalities[1]
        results.append(entry)

    return results


# ============================================================
# Per-subdirectory paired pipeline
# ============================================================

def run_paired_reconstruction_for_subdir(
    subdir_name: str,
    nifti_path_m1: str,
    nifti_path_m2: str,
    modality_m1: str,
    modality_m2: str,
    checkpoints_root: str,
    model_name_m1_to_m2: str,
    model_name_m2_to_m1: str,
    subdir_output_root: Path,
    fill_strategy: str,
    output_intensity_mode: str,
    progress_callback: Callable[[int, str], None],
    progress_lo: int,
    progress_hi: int,
) -> str:
    """Run full paired reconstruction for a single input subdirectory.

    Output layout under subdir_output_root:
      synthetic/   — two synthetic .nii.gz files (one per direction)
      original/    — two normalized original .nii.gz files (raw 0-255)
      m1_to_m2/    — working files for direction A
      m2_to_m1/    — working files for direction B
      run_summary.json
    """
    def pct(lo, hi, frac):
        return lo + int((hi - lo) * frac)

    # Clean and recreate this subdir's output tree
    if subdir_output_root.exists():
        progress_callback(progress_lo, f"[{subdir_name}] Cleaning existing output: {subdir_output_root}")
        shutil.rmtree(subdir_output_root)
    subdir_output_root.mkdir(parents=True, exist_ok=True)

    synthetic_dir = subdir_output_root / "synthetic"
    original_dir = subdir_output_root / "original"
    synthetic_dir.mkdir()
    original_dir.mkdir()

    p0 = pct(progress_lo, progress_hi, 0.02)
    progress_callback(p0, f"[{subdir_name}] Loading {modality_m1} NIfTI...")
    nifti_m1 = load_nifti_ras(nifti_path_m1)

    p1 = pct(progress_lo, progress_hi, 0.07)
    progress_callback(p1, f"[{subdir_name}] Loading {modality_m2} NIfTI...")
    nifti_m2 = load_nifti_ras(nifti_path_m2)

    p2 = pct(progress_lo, progress_hi, 0.10)
    progress_callback(p2, f"[{subdir_name}] Validating paired geometry...")
    validate_paired_geometry(nifti_m1, nifti_m2)

    p3 = pct(progress_lo, progress_hi, 0.12)
    progress_callback(p3, f"[{subdir_name}] Computing normalization windows...")
    rule_m1 = compute_normalization_params(nifti_m1, modality_m1)
    rule_m2 = compute_normalization_params(nifti_m2, modality_m2)
    progress_callback(p3, f"[{subdir_name}] {modality_m1} window: [{rule_m1['clip_min']:.4g}, {rule_m1['clip_max']:.4g}]")
    progress_callback(p3, f"[{subdir_name}] {modality_m2} window: [{rule_m2['clip_min']:.4g}, {rule_m2['clip_max']:.4g}]")

    # --- Save normalized originals (raw 0-255 uint8) ---
    p4 = pct(progress_lo, progress_hi, 0.14)
    progress_callback(p4, f"[{subdir_name}] Saving normalized original {modality_m1}...")
    norm_orig_m1 = save_normalized_original_nifti(nifti_m1, rule_m1, modality_m1, original_dir)
    progress_callback(p4, f"[{subdir_name}] Saved: {norm_orig_m1.name}")

    progress_callback(p4, f"[{subdir_name}] Saving normalized original {modality_m2}...")
    norm_orig_m2 = save_normalized_original_nifti(nifti_m2, rule_m2, modality_m2, original_dir)
    progress_callback(p4, f"[{subdir_name}] Saved: {norm_orig_m2.name}")

    # --- Direction A: M1 -> M2 ---
    dir_a_root = subdir_output_root / "m1_to_m2"
    ensure_dir(dir_a_root)
    lo_a = pct(progress_lo, progress_hi, 0.16)
    hi_a_extract = pct(progress_lo, progress_hi, 0.28)
    progress_callback(lo_a, f"[{subdir_name}] === Direction: {modality_m1} -> {modality_m2} ===")
    pre_a = extract_axial_slices_for_direction(
        input_nifti=nifti_m1,
        input_modality=modality_m1,
        input_norm_rule=rule_m1,
        target_modality=modality_m2,
        target_norm_rule=rule_m2,
        direction_output_dir=dir_a_root,
        progress_callback=progress_callback,
        progress_lo=lo_a,
        progress_hi=hi_a_extract,
    )

    lo_a_inf = hi_a_extract
    hi_a_inf = pct(progress_lo, progress_hi, 0.46)
    progress_callback(lo_a_inf, f"[{subdir_name}] Running M1->M2 inference ({pre_a['number_of_valid_model_slices']} valid slices)...")
    gen_a = run_inference_m1_to_m2(
        direction_output_dir=dir_a_root,
        checkpoints_root=checkpoints_root,
        model_name=model_name_m1_to_m2,
        preprocess_meta=pre_a,
        progress_callback=progress_callback,
        progress_lo=lo_a_inf,
        progress_hi=hi_a_inf,
    )

    lo_a_rec = hi_a_inf
    hi_a_rec = pct(progress_lo, progress_hi, 0.50)
    progress_callback(lo_a_rec, f"[{subdir_name}] Reconstructing synthetic {modality_m2}...")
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
        output_intensity_mode=output_intensity_mode,
    )
    progress_callback(hi_a_rec, f"[{subdir_name}] Saved: {synth_a_path.name}")

    # --- Direction B: M2 -> M1 ---
    dir_b_root = subdir_output_root / "m2_to_m1"
    ensure_dir(dir_b_root)
    lo_b = pct(progress_lo, progress_hi, 0.52)
    hi_b_extract = pct(progress_lo, progress_hi, 0.64)
    progress_callback(lo_b, f"[{subdir_name}] === Direction: {modality_m2} -> {modality_m1} ===")
    pre_b = extract_axial_slices_for_direction(
        input_nifti=nifti_m2,
        input_modality=modality_m2,
        input_norm_rule=rule_m2,
        target_modality=modality_m1,
        target_norm_rule=rule_m1,
        direction_output_dir=dir_b_root,
        progress_callback=progress_callback,
        progress_lo=lo_b,
        progress_hi=hi_b_extract,
    )

    lo_b_inf = hi_b_extract
    hi_b_inf = pct(progress_lo, progress_hi, 0.92)
    progress_callback(lo_b_inf, f"[{subdir_name}] Running M2->M1 inference ({pre_b['number_of_valid_model_slices']} valid slices)...")
    gen_b = run_inference_m2_to_m1(
        direction_output_dir=dir_b_root,
        checkpoints_root=checkpoints_root,
        model_name=model_name_m2_to_m1,
        preprocess_meta=pre_b,
        progress_callback=progress_callback,
        progress_lo=lo_b_inf,
        progress_hi=hi_b_inf,
    )

    lo_b_rec = hi_b_inf
    hi_b_rec = pct(progress_lo, progress_hi, 0.96)
    progress_callback(lo_b_rec, f"[{subdir_name}] Reconstructing synthetic {modality_m1}...")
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
        output_intensity_mode=output_intensity_mode,
    )
    progress_callback(hi_b_rec, f"[{subdir_name}] Saved: {synth_b_path.name}")

    summary = {
        "subdir_name": subdir_name,
        "output_root": str(subdir_output_root),
        "synthetic_dir": str(synthetic_dir),
        "original_dir": str(original_dir),
        "modality_1": modality_m1,
        "modality_2": modality_m2,
        "input_nifti_m1": str(nifti_m1.path),
        "input_nifti_m2": str(nifti_m2.path),
        "checkpoints_root": str(checkpoints_root),
        "model_name_m1_to_m2": model_name_m1_to_m2,
        "model_name_m2_to_m1": model_name_m2_to_m1,
        "fill_strategy": fill_strategy,
        "output_intensity_mode": output_intensity_mode,
        "rule_m1": rule_m1,
        "rule_m2": rule_m2,
        "normalized_original_m1": str(norm_orig_m1),
        "normalized_original_m2": str(norm_orig_m2),
        "synthetic_m2_from_m1": str(synth_a_path),
        "synthetic_m1_from_m2": str(synth_b_path),
        "shape_xyz": [int(x) for x in nifti_m1.final_size_xyz],
        "spacing_xyz": [float(x) for x in nifti_m1.spacing_xyz],
    }
    with open(subdir_output_root / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    p_done = pct(progress_lo, progress_hi, 1.0)
    progress_callback(p_done, f"[{subdir_name}] Done.")

    return (
        f"[{subdir_name}] Completed.\n"
        f"  synthetic/{synth_a_path.name}\n"
        f"  synthetic/{synth_b_path.name}\n"
        f"  original/{norm_orig_m1.name}\n"
        f"  original/{norm_orig_m2.name}\n"
    )


# ============================================================
# Top-level batch pipeline
# ============================================================

def run_batch_reconstruction(
    input_root: str,
    checkpoints_root: str,
    model_name_m1_to_m2: str,
    model_name_m2_to_m1: str,
    output_root: str,
    fill_strategy: str,
    output_intensity_mode: str,
    progress_callback: Callable[[int, str], None],
) -> str:
    """Discover all valid subdirectories and process each sequentially.

    Output structure:
      <output_root>/
        <subdir_name>/
          synthetic/
            synthetic_<M2>_from_<M1>_RAS_raw_0_255.nii.gz
            synthetic_<M1>_from_<M2>_RAS_raw_0_255.nii.gz
          original/
            <original_m1_filename>_normalized.nii.gz
            <original_m2_filename>_normalized.nii.gz
          m1_to_m2/  (working files)
          m2_to_m1/  (working files)
          run_summary.json
        batch_summary.json
    """
    if fill_strategy not in FILL_STRATEGY_CHOICES:
        raise ValueError(f"Invalid fill_strategy: {fill_strategy}")
    if output_intensity_mode not in OUTPUT_INTENSITY_MODE_CHOICES:
        raise ValueError(f"Invalid output_intensity_mode: {output_intensity_mode}")
    if not model_name_m1_to_m2 or not model_name_m2_to_m1:
        raise ValueError("Both model checkpoint names must be provided.")
    if not checkpoints_root:
        raise ValueError("Checkpoints root directory must be provided.")

    ckpt_root_path = Path(checkpoints_root)
    if not (ckpt_root_path / model_name_m1_to_m2).is_dir():
        raise ValueError(f"Model 1 checkpoint subdir not found: {ckpt_root_path / model_name_m1_to_m2}")
    if not (ckpt_root_path / model_name_m2_to_m1).is_dir():
        raise ValueError(f"Model 2 checkpoint subdir not found: {ckpt_root_path / model_name_m2_to_m1}")

    progress_callback(1, f"Scanning input directory: {input_root}")
    pairs = discover_input_pairs(input_root)

    valid_pairs = [p for p in pairs if not p["errors"]]
    invalid_pairs = [p for p in pairs if p["errors"]]

    if not valid_pairs:
        raise ValueError(
            f"No valid subdirectories found in {input_root}.\n"
            + "\n".join(f"  {p['subdir_name']}: {p['errors']}" for p in invalid_pairs)
        )

    progress_callback(2, f"Found {len(valid_pairs)} valid subdirectories, {len(invalid_pairs)} skipped.")
    for p in invalid_pairs:
        progress_callback(2, f"  SKIP [{p['subdir_name']}]: {'; '.join(p['errors'])}")

    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    n = len(valid_pairs)
    per_subdir_range = (100 - 3) // n  # spread 3..100 across all subdirs

    all_results = []
    batch_errors = []

    for i, pair in enumerate(valid_pairs):
        subdir_name = pair["subdir_name"]
        progress_lo = 3 + i * per_subdir_range
        progress_hi = 3 + (i + 1) * per_subdir_range

        progress_callback(progress_lo, f"=== Processing subdirectory {i + 1}/{n}: {subdir_name} ===")

        subdir_output = output_root_path / subdir_name
        try:
            result = run_paired_reconstruction_for_subdir(
                subdir_name=subdir_name,
                nifti_path_m1=str(pair["nifti_m1_path"]),
                nifti_path_m2=str(pair["nifti_m2_path"]),
                modality_m1=pair["modality_m1"],
                modality_m2=pair["modality_m2"],
                checkpoints_root=checkpoints_root,
                model_name_m1_to_m2=model_name_m1_to_m2,
                model_name_m2_to_m1=model_name_m2_to_m1,
                subdir_output_root=subdir_output,
                fill_strategy=fill_strategy,
                output_intensity_mode=output_intensity_mode,
                progress_callback=progress_callback,
                progress_lo=progress_lo,
                progress_hi=progress_hi,
            )
            all_results.append({"subdir": subdir_name, "status": "success", "detail": result})
        except Exception as exc:
            tb = traceback.format_exc()
            msg = f"[{subdir_name}] FAILED: {exc}"
            progress_callback(progress_lo, msg)
            progress_callback(progress_lo, tb)
            batch_errors.append({"subdir": subdir_name, "error": str(exc), "traceback": tb})
            all_results.append({"subdir": subdir_name, "status": "error", "error": str(exc)})

    batch_summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "checkpoints_root": str(checkpoints_root),
        "model_name_m1_to_m2": model_name_m1_to_m2,
        "model_name_m2_to_m1": model_name_m2_to_m1,
        "fill_strategy": fill_strategy,
        "output_intensity_mode": output_intensity_mode,
        "total_subdirs": len(pairs),
        "processed": len(valid_pairs),
        "skipped": len(invalid_pairs),
        "succeeded": len([r for r in all_results if r["status"] == "success"]),
        "failed": len(batch_errors),
        "skipped_details": [{"subdir": p["subdir_name"], "reasons": p["errors"]} for p in invalid_pairs],
        "results": all_results,
    }
    with open(output_root_path / "batch_summary.json", "w", encoding="utf-8") as f:
        json.dump(batch_summary, f, indent=2)

    progress_callback(100, "Batch completed.")

    lines = [
        "=== Batch Reconstruction Complete ===",
        f"Input root:  {input_root}",
        f"Output root: {output_root}",
        f"Processed: {len(valid_pairs)} subdirs | "
        f"Succeeded: {batch_summary['succeeded']} | "
        f"Failed: {batch_summary['failed']} | "
        f"Skipped: {len(invalid_pairs)}",
        "",
    ]
    for r in all_results:
        if r["status"] == "success":
            lines.append(f"  ✓ {r['subdir']}")
            for detail_line in r["detail"].splitlines():
                if detail_line.strip():
                    lines.append(f"      {detail_line.strip()}")
        else:
            lines.append(f"  ✗ {r['subdir']}: {r['error']}")
    if invalid_pairs:
        lines.append("")
        lines.append("Skipped (could not auto-detect modalities or wrong file count):")
        for p in invalid_pairs:
            lines.append(f"  - {p['subdir_name']}: {'; '.join(p['errors'])}")

    return "\n".join(lines)


# ============================================================
# GUI
# ============================================================

@dataclass
class AppState:
    input_root: str = ""
    checkpoints_root: str = ""
    model_name_m1_to_m2: str = ""
    model_name_m2_to_m1: str = ""
    output_root: str = ""
    output_intensity_mode: str = "raw_0_255"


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
        self.root.title("Batch Paired NIfTI GAN Reconstruction Utility")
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
            text="Batch Paired NIfTI GAN Reconstruction — All Subdirectories",
            font=("Arial", 15, "bold"),
        ).pack(anchor="w", pady=(0, 12))

        # ---- Input directory ----
        input_frame = ttk.LabelFrame(outer, text="Input Directory", padding=10)
        input_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            input_frame,
            text=(
                "Select the root input directory. Each subdirectory must contain exactly\n"
                "two NIfTI files (.nii / .nii.gz) with filenames that identify their modality\n"
                "(keywords: ct, pet, mri, t1, t2, flair, …)."
            ),
            justify="left",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

        self.input_browse_button = ttk.Button(
            input_frame, text="Browse Input Root Directory...", command=self.on_browse_input
        )
        self.input_browse_button.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=4)
        self.input_path_var = tk.StringVar(value="Not selected")
        ttk.Entry(input_frame, textvariable=self.input_path_var, state="readonly").grid(
            row=1, column=1, sticky="ew", pady=4
        )
        input_frame.columnconfigure(1, weight=1)

        # Preview panel
        self.preview_text = tk.Text(input_frame, height=6, wrap="word", state="disabled", bg="#f5f5f5")
        self.preview_text.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        input_frame.columnconfigure(1, weight=1)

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

        # ---- Output and settings ----
        settings_frame = ttk.LabelFrame(outer, text="Output and Settings", padding=10)
        settings_frame.pack(fill="x", pady=(0, 10))

        self.output_button = ttk.Button(settings_frame, text="Browse Output Directory...", command=self.on_browse_output)
        self.output_button.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=4)
        self.output_path_var = tk.StringVar(value="Not selected")
        ttk.Entry(settings_frame, textvariable=self.output_path_var, state="readonly").grid(
            row=0, column=1, sticky="ew", columnspan=3, pady=4
        )

        ttk.Label(settings_frame, text="Fill strategy for empty slices:").grid(row=1, column=0, sticky="w", pady=(8, 4))
        self.fill_strategy_var = tk.StringVar(value="copy_from_paired")
        ttk.Radiobutton(
            settings_frame, text="Use normalized paired target slice (recommended)",
            variable=self.fill_strategy_var, value="copy_from_paired",
        ).grid(row=1, column=1, sticky="w", pady=(8, 4), padx=(8, 8))
        ttk.Radiobutton(
            settings_frame, text="Constant fill (black→0, white→255)",
            variable=self.fill_strategy_var, value="constant_fill",
        ).grid(row=1, column=2, sticky="w", pady=(8, 4), padx=(8, 8))

        ttk.Label(settings_frame, text="Save output intensity mode:").grid(row=2, column=0, sticky="w", pady=(8, 4))
        self.output_intensity_mode_var = tk.StringVar(value="raw_0_255")
        ttk.Radiobutton(
            settings_frame, text="Inverse-scale to target modality units",
            variable=self.output_intensity_mode_var, value="inverse_scaled",
        ).grid(row=2, column=1, sticky="w", pady=(8, 4), padx=(8, 8))
        ttk.Radiobutton(
            settings_frame, text="Raw GAN 0-255 (recommended — matches normalized originals)",
            variable=self.output_intensity_mode_var, value="raw_0_255",
        ).grid(row=2, column=2, sticky="w", pady=(8, 4), padx=(8, 8))

        settings_frame.columnconfigure(1, weight=1)

        # ---- Run button ----
        run_frame = ttk.Frame(outer)
        run_frame.pack(fill="x", pady=(0, 10))
        self.run_button = ttk.Button(
            run_frame,
            text="Run Batch Reconstruction (all subdirectories, both directions)",
            command=self.on_run,
        )
        self.run_button.pack(fill="x")

        # ---- Progress ----
        progress_frame = ttk.LabelFrame(outer, text="Progress", padding=10)
        progress_frame.pack(fill="x", pady=(0, 10))
        self.progress_var = tk.IntVar(value=0)
        ttk.Progressbar(
            progress_frame, orient="horizontal", mode="determinate",
            maximum=100, variable=self.progress_var,
        ).pack(fill="x", pady=(0, 8))
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(progress_frame, textvariable=self.status_var).pack(anchor="w")

        # ---- Logs ----
        log_frame = ttk.LabelFrame(outer, text="Logs", padding=10)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, wrap="word", height=20)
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
            self.input_browse_button,
            self.checkpoints_root_button,
            self.output_button,
            self.run_button,
        ):
            w.configure(state=state)
        readonly_state = "disabled" if is_busy else "readonly"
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
                    self.append_log("\n=== BATCH COMPLETE ===")
                    self.append_log(payload)
                    self.append_log("======================\n")
                elif msg_type == "error":
                    self.set_busy_state(False)
                    self.status_var.set("Error")
                    self.append_log(f"ERROR: {payload}")
                    messagebox.showerror("Error", payload)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._poll_queue)

    def _refresh_input_preview(self, input_root: str) -> None:
        """Scan the input directory and show a preview of discovered pairs."""
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        try:
            pairs = discover_input_pairs(input_root)
            valid = [p for p in pairs if not p["errors"]]
            invalid = [p for p in pairs if p["errors"]]
            lines = [f"Found {len(valid)} valid subdirectories, {len(invalid)} will be skipped:\n"]
            for p in pairs:
                if not p["errors"]:
                    lines.append(
                        f"  ✓ {p['subdir_name']}  "
                        f"[{p['modality_m1']}] {p['nifti_m1_path'].name}  +  "
                        f"[{p['modality_m2']}] {p['nifti_m2_path'].name}"
                    )
                else:
                    lines.append(f"  ✗ {p['subdir_name']}  — {'; '.join(p['errors'])}")
            self.preview_text.insert("end", "\n".join(lines))
        except Exception as exc:
            self.preview_text.insert("end", f"Error scanning directory: {exc}")
        self.preview_text.configure(state="disabled")

    # --------- Browse handlers ---------

    def on_browse_input(self) -> None:
        d = filedialog.askdirectory(
            title="Select Input Root Directory",
        )
        if not d:
            return
        self.state.input_root = d
        self.input_path_var.set(d)
        self.append_log(f"Input root selected: {d}")
        self._refresh_input_preview(d)

    def on_browse_checkpoints_root(self) -> None:
        d = filedialog.askdirectory(
            title="Select Checkpoints Root Directory",
        )
        if not d:
            return
        root_path = Path(d)
        try:
            subdirs = sorted([sd.name for sd in root_path.iterdir() if sd.is_dir()])
        except OSError as exc:
            messagebox.showerror("Cannot read directory", f"Failed to list subdirectories:\n{d}\n\n{exc}")
            return

        if not subdirs:
            messagebox.showwarning(
                "No subdirectories",
                f"No subdirectories found in:\n{d}\n\n"
                "The checkpoints root must contain one subfolder per trained model.",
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
        self.model_a_var.set("")
        self.model_b_var.set("")
        self.append_log(f"Checkpoints root: {d}")
        self.append_log(f"  Found {len(subdirs)} model subdirs: {', '.join(subdirs)}")

    def on_browse_output(self) -> None:
        d = filedialog.askdirectory(
            title="Select Output Root Directory",
        )
        if d:
            self.state.output_root = d
            self.output_path_var.set(d)
            self.append_log(f"Output directory: {d}")

    # --------- Run handler ---------

    def on_run(self) -> None:
        if not self.state.input_root:
            messagebox.showwarning("Missing input", "Please select the input root directory.")
            return
        if not self.state.checkpoints_root:
            messagebox.showwarning("Missing checkpoints", "Please select the checkpoints root directory.")
            return
        model_a = self.model_a_var.get().strip()
        model_b = self.model_b_var.get().strip()
        if not model_a:
            messagebox.showwarning("Missing model", "Please select the M1 → M2 model.")
            return
        if not model_b:
            messagebox.showwarning("Missing model", "Please select the M2 → M1 model.")
            return
        if not self.state.output_root:
            messagebox.showwarning("Missing output", "Please select the output directory.")
            return

        if model_a == model_b:
            if not messagebox.askyesno(
                "Same model for both directions",
                f"Both directions point to the same checkpoint ({model_a}). Continue?",
            ):
                return

        fill_strategy = self.fill_strategy_var.get().strip()
        output_intensity_mode = self.output_intensity_mode_var.get().strip()

        # Quick pre-scan to catch empty/all-invalid situation before starting
        try:
            pairs = discover_input_pairs(self.state.input_root)
            valid = [p for p in pairs if not p["errors"]]
        except Exception as exc:
            messagebox.showerror("Scan error", str(exc))
            return

        if not valid:
            messagebox.showerror(
                "No valid subdirectories",
                "No subdirectories with valid paired NIfTI files found.\n"
                "Check the log preview for details.",
            )
            return

        self.state.model_name_m1_to_m2 = model_a
        self.state.model_name_m2_to_m1 = model_b
        self.state.output_intensity_mode = output_intensity_mode

        self.append_log(
            f"Starting batch run: {len(valid)} subdirectory(ies) to process."
        )
        self.start_worker(
            run_batch_reconstruction,
            (
                self.state.input_root,
                self.state.checkpoints_root,
                self.state.model_name_m1_to_m2,
                self.state.model_name_m2_to_m1,
                self.state.output_root,
                fill_strategy,
                output_intensity_mode,
                self.make_progress_callback(),
            ),
        )


def main() -> None:
    root = tk.Tk()
    NiftiGanGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()