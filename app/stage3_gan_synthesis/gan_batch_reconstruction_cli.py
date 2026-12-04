from __future__ import annotations

"""Standalone batch paired NIfTI GAN reconstruction script.

All configuration is hardcoded in the CONFIG block at the top of this file.
Run with:
    python gan_batch_reconstruction_cli.py
"""

import json
import math
import os
import re
import shutil
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import SimpleITK as sitk
from PIL import Image


# ============================================================
# CONFIG — edit these values before running
# ============================================================

INPUT_ROOT        = "/path/to/input_root"            # root dir; each subdir has 2 NIfTI files
OUTPUT_ROOT       = "/path/to/output_root"           # results land here
CHECKPOINTS_ROOT  = "/path/to/checkpoints_root"      # contains one subdir per model
MODEL_M1_TO_M2    = "model_m1_to_m2"                 # subdir name inside CHECKPOINTS_ROOT
MODEL_M2_TO_M1    = "model_m2_to_m1"                 # subdir name inside CHECKPOINTS_ROOT
FILL_STRATEGY     = "copy_from_paired"               # "copy_from_paired" | "constant_fill"
OUTPUT_INTENSITY  = "raw_0_255"                      # "raw_0_255" | "inverse_scaled"
SAVE_SLICES       = True                             # also export axial PNGs per modality

# ============================================================
# Constants
# ============================================================

FILL_STRATEGY_CHOICES     = ("copy_from_paired", "constant_fill")
OUTPUT_INTENSITY_CHOICES  = ("inverse_scaled", "raw_0_255")
MODEL_SIZE                = 256

CT_BROAD_RANGE       = (-1024.0, 3071.0)
CT_AUTO_PERCENTILES  = (0.5, 99.5)
MRI_PERCENTILES      = (1.0, 99.0)
PET_HIGH_PERCENTILE  = 99.9

_MODALITY_TOKEN_MAP = {
    "CT":  {"ct", "cta", "cbct"},
    "PET": {"pet", "pt"},
    "MRI": {"mri", "mr", "mra", "t1", "t1w", "t1wi", "t2", "t2w", "t2wi", "flair", "t2flair"},
}


# ============================================================
# Logging
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def progress(pct: int, msg: str) -> None:
    print(f"[{pct:3d}%] {msg}", flush=True)


# ============================================================
# Utility
# ============================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_nifti_path(path: Path) -> bool:
    n = path.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


def guess_modality_from_path(path) -> Optional[str]:
    s = str(path).lower()
    tokens = [t for t in re.split(r"[_\-./\\\s]+", s) if t]
    for token in tokens:
        for modality, keywords in _MODALITY_TOKEN_MAP.items():
            if token in keywords:
                return modality
    return None


def save_png_uncompressed(path: Path, image_u8: np.ndarray) -> None:
    if image_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 array, got {image_u8.dtype}")
    if image_u8.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {image_u8.shape}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    img = Image.fromarray(image_u8, mode="L")
    img.save(str(path), format="PNG", compress_level=0, optimize=False)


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
        raise ValueError(f"Expected 2D after conversion, got shape={arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32, copy=False)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.where(finite, arr, 0.0)
    amin, amax = float(np.min(arr)), float(np.max(arr))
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
    total = image.size
    if total == 0:
        return "black"
    if float(np.sum(image == 0)) / total >= threshold:
        return "black"
    if float(np.sum(image == 255)) / total >= threshold:
        return "white"
    return "mixed"


# ============================================================
# SimpleITK NIfTI loading
# ============================================================

from dataclasses import dataclass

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
        raise FileNotFoundError(f"NIfTI not found: {path}")
    if not is_nifti_path(path):
        raise ValueError(f"Only .nii/.nii.gz allowed. Got: {path.name}")
    image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    if image.GetDimension() != 3:
        raise ValueError(f"Expected 3D image, got dim={image.GetDimension()}")
    original_orientation = get_orientation_code(image)
    original_size_xyz = tuple(int(x) for x in image.GetSize())
    if original_orientation != "RAS":
        image = sitk.DICOMOrient(image, "RAS")
        was_reoriented = True
    else:
        was_reoriented = False
    final_orientation = get_orientation_code(image)
    if final_orientation != "RAS":
        raise ValueError(f"Failed to reorient to RAS. Got: {final_orientation}")
    arr_zyx = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    arr_zyx = np.nan_to_num(arr_zyx, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return SitkRasData(
        path=path, image=image, data_zyx=arr_zyx,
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
        raise ValueError(f"Shape mismatch: {a.final_size_xyz} vs {b.final_size_xyz}")
    if not np.allclose(a.spacing_xyz, b.spacing_xyz, rtol=1e-4, atol=1e-4):
        raise ValueError(f"Spacing mismatch: {a.spacing_xyz} vs {b.spacing_xyz}")
    if not np.allclose(a.origin_xyz, b.origin_xyz, rtol=1e-4, atol=1e-4):
        raise ValueError(f"Origin mismatch: {a.origin_xyz} vs {b.origin_xyz}")
    if not np.allclose(a.direction_3x3, b.direction_3x3, rtol=1e-4, atol=1e-4):
        raise ValueError("Direction matrix mismatch.")


def make_sitk_image_from_zyx(volume_zyx: np.ndarray, reference: SitkRasData) -> sitk.Image:
    expected_zyx = (
        int(reference.final_size_xyz[2]),
        int(reference.final_size_xyz[1]),
        int(reference.final_size_xyz[0]),
    )
    if tuple(int(s) for s in volume_zyx.shape) != expected_zyx:
        raise ValueError(f"Shape {volume_zyx.shape} != expected {expected_zyx}")
    out = sitk.GetImageFromArray(volume_zyx.astype(np.float32))
    out.SetSpacing(reference.spacing_xyz)
    out.SetOrigin(reference.origin_xyz)
    out.SetDirection(reference.direction_3x3)
    return out


# ============================================================
# Normalization
# ============================================================

def safe_float_percentile(values: np.ndarray, pct: float, default: float) -> float:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, pct)) if values.size > 0 else float(default)


def finite_nonzero_sample(volume: np.ndarray) -> np.ndarray:
    finite = volume[np.isfinite(volume)]
    nonzero = finite[finite > 0]
    return nonzero if nonzero.size > 0 else finite


def compute_normalization_params(nifti: SitkRasData, modality: str) -> Dict[str, Any]:
    modality = modality.upper().strip()
    volume = nifti.data_zyx.astype(np.float32, copy=False)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return {"method": "fallback_empty", "clip_min": 0.0, "clip_max": 1.0}

    if modality == "CT":
        clipped = np.clip(finite, CT_BROAD_RANGE[0], CT_BROAD_RANGE[1])
        cmin = max(safe_float_percentile(clipped, CT_AUTO_PERCENTILES[0], -160.0), CT_BROAD_RANGE[0])
        cmax = min(safe_float_percentile(clipped, CT_AUTO_PERCENTILES[1], 240.0), CT_BROAD_RANGE[1])
        method = "ct_autowindow_p0_5_p99_5_bounded_hu"
    elif modality == "MRI":
        sample = finite_nonzero_sample(volume)
        cmin = safe_float_percentile(sample, MRI_PERCENTILES[0], float(np.min(finite)))
        cmax = safe_float_percentile(sample, MRI_PERCENTILES[1], float(np.max(finite)))
        method = "mri_nonzero_percentile_minmax_p1_p99"
    elif modality == "PET":
        sample = finite_nonzero_sample(volume)
        cmin = 0.0
        cmax = safe_float_percentile(sample, PET_HIGH_PERCENTILE, float(np.max(finite)))
        method = "pet_nonzero_percentile_minmax_0_p99_9"
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    if not np.isfinite(cmin):
        cmin = 0.0
    if not np.isfinite(cmax) or math.isclose(float(cmin), float(cmax)):
        cmax = float(cmin) + 1.0
    return {"method": method, "clip_min": float(cmin), "clip_max": float(cmax)}


def normalize_slice_to_png(slice_array: np.ndarray, norm: Dict[str, Any]) -> np.ndarray:
    cmin, cmax = float(norm["clip_min"]), float(norm["clip_max"])
    if math.isclose(cmin, cmax):
        return np.zeros(slice_array.shape, dtype=np.uint8)
    arr = np.nan_to_num(slice_array.astype(np.float32), nan=cmin, posinf=cmax, neginf=cmin)
    arr = np.clip(arr, cmin, cmax)
    return np.clip(np.round((arr - cmin) / (cmax - cmin) * 255.0), 0, 255).astype(np.uint8)


# ============================================================
# Save normalized original NIfTI (raw 0-255)
# ============================================================

def save_normalized_original_nifti(
    nifti: SitkRasData,
    norm_rule: Dict[str, Any],
    modality: str,
    out_dir: Path,
) -> Path:
    ensure_dir(out_dir)
    volume = nifti.data_zyx.astype(np.float32, copy=False)
    cmin, cmax = float(norm_rule["clip_min"]), float(norm_rule["clip_max"])
    if math.isclose(cmin, cmax):
        cmax = cmin + 1.0
    volume = np.nan_to_num(volume, nan=cmin, posinf=cmax, neginf=cmin)
    volume = np.clip(volume, cmin, cmax)
    normalized_u8 = np.clip(np.round((volume - cmin) / (cmax - cmin) * 255.0), 0, 255).astype(np.float32)
    out_img = sitk.GetImageFromArray(normalized_u8)
    out_img.SetSpacing(nifti.spacing_xyz)
    out_img.SetOrigin(nifti.origin_xyz)
    out_img.SetDirection(nifti.direction_3x3)
    out_img.SetMetaData("descrip", f"Normalized {modality} RAS raw 0-255")
    out_img.SetMetaData("modality", modality)
    stem = nifti.path.name
    base = stem[:-7] if stem.endswith(".nii.gz") else stem[:-4] if stem.endswith(".nii") else stem
    out_path = out_dir / f"{base}_normalized.nii.gz"
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {out_path}")
    sitk.WriteImage(out_img, str(out_path), True)
    return out_path


# ============================================================
# Save axial PNG slices (uncompressed)
# ============================================================

def save_axial_slices_as_png(
    volume_zyx: np.ndarray,
    out_dir: Path,
    label: str,
) -> int:
    """Save every axial slice of a 0-255 volume as axial_0001.png, axial_0002.png, …"""
    ensure_dir(out_dir)
    num_slices = int(volume_zyx.shape[0])
    for z in range(num_slices):
        slice_arr = np.clip(np.round(volume_zyx[z, :, :]), 0, 255).astype(np.uint8)
        out_path = out_dir / f"axial_{z + 1:04d}.png"
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite: {out_path}")
        img = Image.fromarray(slice_arr, mode="L")
        img.save(str(out_path), format="PNG", compress_level=0, optimize=False)
        if z % max(1, num_slices // 20) == 0:
            log(f"  [{label}] PNG slice {z + 1}/{num_slices}")
    return num_slices


# ============================================================
# Extraction
# ============================================================

def extract_axial_slices_for_direction(
    input_nifti: SitkRasData,
    input_modality: str,
    input_norm_rule: Dict[str, Any],
    target_modality: str,
    target_norm_rule: Dict[str, Any],
    direction_output_dir: Path,
    pct_lo: int,
    pct_hi: int,
) -> Dict[str, Any]:
    slices_dir = direction_output_dir / "axial_slices_png"
    formatted_dir = direction_output_dir / "axial_formatted" / "test"
    ensure_dir(slices_dir)
    ensure_dir(formatted_dir)

    data = input_nifti.data_zyx
    num_slices = int(data.shape[0])
    slice_records, skipped_records, valid_records = [], [], []

    for z in range(num_slices):
        slice_array = data[z, :, :]
        png_u8 = normalize_slice_to_png(slice_array, input_norm_rule)
        slice_name = f"slice_{z:04d}.png"
        save_png_uncompressed(slices_dir / slice_name, png_u8)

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
        combined = np.hstack((model_left, np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.uint8)))
        save_png_uncompressed(formatted_dir / slice_name, combined)
        valid_records.append(record)

        if z % max(1, num_slices // 20) == 0:
            pct = pct_lo + int((pct_hi - pct_lo) * z / max(1, num_slices))
            progress(pct, f"[{input_modality}->{target_modality}] Prepared slice {z + 1}/{num_slices}")

    if not valid_records:
        raise ValueError("All slices were pure black/white — no valid slices for inference.")

    metadata = {
        "input_nifti": str(input_nifti.path),
        "input_modality": input_modality,
        "target_modality": target_modality,
        "input_normalization_rule": input_norm_rule,
        "target_normalization_rule": target_norm_rule,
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
# Reconstruction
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
    ensure_dir(direction_output_dir)
    ensure_dir(synthetic_output_dir)

    num_slices = int(preprocess_meta["number_of_slices"])
    _, src_y, src_x = (int(v) for v in preprocess_meta["source_shape_zyx"])
    skipped_by_index = {
        int(r["slice_index"]): r["black_white_status"]
        for r in preprocess_meta["skipped_slices"]
    }

    cmin, cmax = float(target_norm_rule["clip_min"]), float(target_norm_rule["clip_max"])
    if math.isclose(cmin, cmax):
        cmax = cmin + 1.0
    inv_scale = (cmax - cmin) / 255.0

    filled_records: List[Dict] = []
    final_slices: List[np.ndarray] = []

    for z in range(num_slices):
        if z in skipped_by_index:
            status = skipped_by_index[z]
            if fill_strategy == "copy_from_paired":
                slice_u8 = normalize_slice_to_png(paired_volume_zyx[z, :, :], target_norm_rule)
                filled_records.append({"slice_index": z, "source": f"paired_{target_modality}"})
            else:
                fill_value = 255 if status == "white" else 0
                slice_u8 = np.full((src_y, src_x), fill_value, dtype=np.uint8)
                filled_records.append({"slice_index": z, "source": f"constant_{fill_value}"})
        else:
            if z not in generated_slices:
                raise ValueError(f"Missing generated slice for index {z}")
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
        out_name = f"synthetic_{target_modality}_from_{input_modality}_RAS.nii.gz"
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; inverse-scaled")
    else:
        out_name = f"synthetic_{target_modality}_from_{input_modality}_RAS_raw_0_255.nii.gz"
        synthetic_image.SetMetaData("descrip", f"Synthetic {target_modality} from {input_modality}; RAS; raw 0-255")
    synthetic_image.SetMetaData("modality", target_modality)

    out_path = synthetic_output_dir / out_name
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {out_path}")
    sitk.WriteImage(synthetic_image, str(out_path), True)

    with open(direction_output_dir / "reconstruction_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "synthetic_nifti": str(out_path),
            "input_modality": input_modality,
            "target_modality": target_modality,
            "fill_strategy": fill_strategy,
            "output_intensity_mode": output_intensity_mode,
            "filled_slices": filled_records,
        }, f, indent=2)

    return out_path


# ============================================================
# GPU cleanup helper
# ============================================================

def _flush_gpu(model=None, data_loader=None, dataset=None) -> None:
    """Delete model objects and flush CUDA memory cache."""
    try:
        import torch
        if model is not None:
            del model
        if data_loader is not None:
            del data_loader
        if dataset is not None:
            del dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


# ============================================================
# Inference
# ============================================================

def _run_inference(
    direction_output_dir: Path,
    checkpoints_root: str,
    model_name: str,
    preprocess_meta: Dict[str, Any],
    direction_label: str,
    pct_lo: int,
    pct_hi: int,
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

    # Pass only the script name so argparse does not read sys.argv,
    # which would cause 'error: --dataroot is required'.
    import sys
    _real_argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        opt = TestOptions().parse()
    finally:
        sys.argv = _real_argv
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

    # Set expandable segments to reduce CUDA fragmentation
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()

    # Suppress torchinfo.summary() inside model.initialize() — it runs a full
    # dummy forward pass that wastes GPU memory needed for actual inference.
    model = None
    try:
        import torchinfo as _torchinfo
        _real_summary = _torchinfo.summary
        _torchinfo.summary = lambda *a, **kw: None
    except ImportError:
        _real_summary = None
        _torchinfo = None
    try:
        model = create_model(opt)
    finally:
        if _torchinfo is not None and _real_summary is not None:
            _torchinfo.summary = _real_summary
        del _real_summary, _torchinfo

    generated_slices: Dict[int, np.ndarray] = {}
    total_valid = int(preprocess_meta["number_of_valid_model_slices"])

    try:
        for i, data in enumerate(dataset):
            if i >= opt.how_many:
                break
            model.set_input(data)
            model.test()
            visuals = model.get_current_visuals()
            fake_B = visuals.get("fake_B")
            if fake_B is None:
                raise ValueError(f"Model visuals missing fake_B ({direction_label})")
            img_path = model.get_image_paths()
            filename_stem = Path(img_path[0]).stem
            if filename_stem not in stem_to_index:
                raise ValueError(f"Cannot map output filename to slice index: {filename_stem}")
            original_slice_index = stem_to_index[filename_stem]

            for suffix, image_obj in (
                ("realA", visuals.get("real_A")),
                ("realB", visuals.get("real_B")),
                ("fakeB", fake_B),
            ):
                if image_obj is None:
                    continue
                image_u8 = as_uint8_image(image_obj)
                save_path = result_dir / f"{filename_stem}_{suffix}.png"
                if not save_path.exists():
                    save_png_uncompressed(save_path, image_u8)
                if suffix == "fakeB":
                    generated_slices[original_slice_index] = image_u8

            if (i + 1) % max(1, total_valid // 20) == 0 or (i + 1) == total_valid:
                pct = pct_lo + int((pct_hi - pct_lo) * (i + 1) / max(1, total_valid))
                progress(pct, f"[{direction_label}] Generated slice {i + 1}/{total_valid}")
    finally:
        # Always flush GPU memory after inference, even if an exception occurred
        _flush_gpu(model=model, data_loader=data_loader, dataset=dataset)

    if len(generated_slices) != total_valid:
        raise ValueError(
            f"[{direction_label}] Slice count mismatch: got {len(generated_slices)}, expected {total_valid}"
        )

    with open(direction_output_dir / "generated_slice_map.json", "w", encoding="utf-8") as f:
        json.dump({str(k): "generated" for k in sorted(generated_slices.keys())}, f, indent=2)

    return generated_slices


# ============================================================
# Subdirectory discovery
# ============================================================

def discover_input_pairs(input_root: str) -> List[Dict[str, Any]]:
    root = Path(input_root)
    results = []
    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue
        nifti_files = [f for f in sorted(subdir.iterdir()) if is_nifti_path(f)]
        entry: Dict[str, Any] = {"subdir_name": subdir.name, "subdir_path": subdir, "errors": []}

        if len(nifti_files) != 2:
            entry["errors"].append(
                f"Expected 2 NIfTI files, found {len(nifti_files)}: "
                + ", ".join(f.name for f in nifti_files)
            )
            results.append(entry)
            continue

        modalities = [guess_modality_from_path(f) for f in nifti_files]
        if None in modalities:
            unresolved = [nifti_files[i].name for i, m in enumerate(modalities) if m is None]
            entry["errors"].append(f"Cannot detect modality for: {', '.join(unresolved)}")
            results.append(entry)
            continue

        if modalities[0] == modalities[1]:
            entry["errors"].append(f"Both files detected as {modalities[0]}")
            results.append(entry)
            continue

        entry["nifti_m1_path"] = nifti_files[0]
        entry["nifti_m2_path"] = nifti_files[1]
        entry["modality_m1"] = modalities[0]
        entry["modality_m2"] = modalities[1]
        results.append(entry)
    return results


# ============================================================
# Per-subdirectory pipeline
# ============================================================

def process_subdir(
    pair: Dict[str, Any],
    checkpoints_root: str,
    model_name_m1_to_m2: str,
    model_name_m2_to_m1: str,
    output_root: Path,
    fill_strategy: str,
    output_intensity_mode: str,
    save_slices: bool,
    pct_lo: int,
    pct_hi: int,
) -> None:
    def pct(lo, hi, frac):
        return lo + int((hi - lo) * frac)

    subdir_name  = pair["subdir_name"]
    modality_m1  = pair["modality_m1"]
    modality_m2  = pair["modality_m2"]
    nifti_path_m1 = str(pair["nifti_m1_path"])
    nifti_path_m2 = str(pair["nifti_m2_path"])

    subdir_out = output_root / subdir_name
    if subdir_out.exists():
        progress(pct_lo, f"[{subdir_name}] Cleaning existing output...")
        shutil.rmtree(subdir_out)
    subdir_out.mkdir(parents=True, exist_ok=True)

    synthetic_dir = subdir_out / "synthetic"
    original_dir  = subdir_out / "original"
    synthetic_dir.mkdir()
    original_dir.mkdir()

    # Load
    progress(pct(pct_lo, pct_hi, 0.02), f"[{subdir_name}] Loading {modality_m1}...")
    nifti_m1 = load_nifti_ras(nifti_path_m1)
    progress(pct(pct_lo, pct_hi, 0.06), f"[{subdir_name}] Loading {modality_m2}...")
    nifti_m2 = load_nifti_ras(nifti_path_m2)

    progress(pct(pct_lo, pct_hi, 0.09), f"[{subdir_name}] Validating geometry...")
    validate_paired_geometry(nifti_m1, nifti_m2)

    # Normalization rules
    progress(pct(pct_lo, pct_hi, 0.11), f"[{subdir_name}] Computing normalization windows...")
    rule_m1 = compute_normalization_params(nifti_m1, modality_m1)
    rule_m2 = compute_normalization_params(nifti_m2, modality_m2)
    log(f"  {modality_m1} window: [{rule_m1['clip_min']:.4g}, {rule_m1['clip_max']:.4g}]")
    log(f"  {modality_m2} window: [{rule_m2['clip_min']:.4g}, {rule_m2['clip_max']:.4g}]")

    # Save normalized originals
    p_orig = pct(pct_lo, pct_hi, 0.13)
    progress(p_orig, f"[{subdir_name}] Saving normalized originals...")
    norm_orig_m1 = save_normalized_original_nifti(nifti_m1, rule_m1, modality_m1, original_dir)
    norm_orig_m2 = save_normalized_original_nifti(nifti_m2, rule_m2, modality_m2, original_dir)
    log(f"  Saved: {norm_orig_m1.name}")
    log(f"  Saved: {norm_orig_m2.name}")

    # Optional original PNG slices
    if save_slices:
        for nifti_src, norm_rule, mod in ((nifti_m1, rule_m1, modality_m1), (nifti_m2, rule_m2, modality_m2)):
            progress(p_orig, f"[{subdir_name}] Exporting original {mod} PNG slices...")
            vol = nifti_src.data_zyx.astype(np.float32, copy=False)
            cmin, cmax = float(norm_rule["clip_min"]), float(norm_rule["clip_max"])
            if math.isclose(cmin, cmax): cmax = cmin + 1.0
            vol = np.nan_to_num(vol, nan=cmin, posinf=cmax, neginf=cmin)
            vol = np.clip(vol, cmin, cmax)
            vol_u8 = np.clip(np.round((vol - cmin) / (cmax - cmin) * 255.0), 0, 255).astype(np.float32)
            n = save_axial_slices_as_png(vol_u8, original_dir / mod, label=f"{subdir_name}/original/{mod}")
            log(f"  Saved {n} original {mod} PNG slices.")

    # ---- Direction A: M1 -> M2 ----
    dir_a = subdir_out / "m1_to_m2"
    ensure_dir(dir_a)
    lo_a, hi_a = pct(pct_lo, pct_hi, 0.16), pct(pct_lo, pct_hi, 0.28)
    progress(lo_a, f"[{subdir_name}] === {modality_m1} -> {modality_m2} ===")
    pre_a = extract_axial_slices_for_direction(
        nifti_m1, modality_m1, rule_m1, modality_m2, rule_m2, dir_a, lo_a, hi_a,
    )
    lo_ai, hi_ai = hi_a, pct(pct_lo, pct_hi, 0.47)
    progress(lo_ai, f"[{subdir_name}] Running {modality_m1}->{modality_m2} inference ({pre_a['number_of_valid_model_slices']} slices)...")
    gen_a = _run_inference(dir_a, checkpoints_root, model_name_m1_to_m2, pre_a,
                           f"{modality_m1}->{modality_m2}", lo_ai, hi_ai)

    lo_ar = hi_ai
    progress(lo_ar, f"[{subdir_name}] Reconstructing synthetic {modality_m2}...")
    synth_a = reconstruct_synthetic_nifti_for_direction(
        gen_a, pre_a, nifti_m1, nifti_m2.data_zyx, rule_m2,
        dir_a, synthetic_dir, modality_m1, modality_m2, fill_strategy, output_intensity_mode,
    )
    log(f"  Saved: {synth_a.name}")

    # ---- Direction B: M2 -> M1 ----
    dir_b = subdir_out / "m2_to_m1"
    ensure_dir(dir_b)
    lo_b, hi_b = pct(pct_lo, pct_hi, 0.52), pct(pct_lo, pct_hi, 0.64)
    progress(lo_b, f"[{subdir_name}] === {modality_m2} -> {modality_m1} ===")
    pre_b = extract_axial_slices_for_direction(
        nifti_m2, modality_m2, rule_m2, modality_m1, rule_m1, dir_b, lo_b, hi_b,
    )
    lo_bi, hi_bi = hi_b, pct(pct_lo, pct_hi, 0.92)
    progress(lo_bi, f"[{subdir_name}] Running {modality_m2}->{modality_m1} inference ({pre_b['number_of_valid_model_slices']} slices)...")
    gen_b = _run_inference(dir_b, checkpoints_root, model_name_m2_to_m1, pre_b,
                           f"{modality_m2}->{modality_m1}", lo_bi, hi_bi)

    lo_br, hi_br = hi_bi, pct(pct_lo, pct_hi, 0.96)
    progress(lo_br, f"[{subdir_name}] Reconstructing synthetic {modality_m1}...")
    synth_b = reconstruct_synthetic_nifti_for_direction(
        gen_b, pre_b, nifti_m2, nifti_m1.data_zyx, rule_m1,
        dir_b, synthetic_dir, modality_m2, modality_m1, fill_strategy, output_intensity_mode,
    )
    log(f"  Saved: {synth_b.name}")

    # Optional synthetic PNG slices
    if save_slices:
        for synth_path, mod in ((synth_a, modality_m2), (synth_b, modality_m1)):
            progress(hi_br, f"[{subdir_name}] Exporting synthetic {mod} PNG slices...")
            synth_img = sitk.ReadImage(str(synth_path), sitk.sitkFloat32)
            synth_vol = sitk.GetArrayFromImage(synth_img)  # (Z,Y,X), values 0-255
            n = save_axial_slices_as_png(synth_vol, synthetic_dir / mod, label=f"{subdir_name}/synthetic/{mod}")
            log(f"  Saved {n} synthetic {mod} PNG slices.")

    # Run summary
    summary = {
        "subdir_name": subdir_name,
        "modality_1": modality_m1, "modality_2": modality_m2,
        "input_nifti_m1": nifti_path_m1, "input_nifti_m2": nifti_path_m2,
        "fill_strategy": fill_strategy, "output_intensity_mode": output_intensity_mode,
        "save_slices": save_slices,
        "rule_m1": rule_m1, "rule_m2": rule_m2,
        "normalized_original_m1": str(norm_orig_m1),
        "normalized_original_m2": str(norm_orig_m2),
        "synthetic_m2_from_m1": str(synth_a),
        "synthetic_m1_from_m2": str(synth_b),
        "shape_xyz": [int(x) for x in nifti_m1.final_size_xyz],
        "spacing_xyz": [float(x) for x in nifti_m1.spacing_xyz],
    }
    with open(subdir_out / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    progress(pct(pct_lo, pct_hi, 1.0), f"[{subdir_name}] Done.")


# ============================================================
# Main batch runner
# ============================================================

def run_batch() -> None:
    # ---- Validate config ----
    if FILL_STRATEGY not in FILL_STRATEGY_CHOICES:
        raise ValueError(f"FILL_STRATEGY must be one of {FILL_STRATEGY_CHOICES}")
    if OUTPUT_INTENSITY not in OUTPUT_INTENSITY_CHOICES:
        raise ValueError(f"OUTPUT_INTENSITY must be one of {OUTPUT_INTENSITY_CHOICES}")

    ckpt_root = Path(CHECKPOINTS_ROOT)
    if not (ckpt_root / MODEL_M1_TO_M2).is_dir():
        raise ValueError(f"Model checkpoint not found: {ckpt_root / MODEL_M1_TO_M2}")
    if not (ckpt_root / MODEL_M2_TO_M1).is_dir():
        raise ValueError(f"Model checkpoint not found: {ckpt_root / MODEL_M2_TO_M1}")

    log("=" * 60)
    log("Batch Paired NIfTI GAN Reconstruction")
    log(f"  Input root  : {INPUT_ROOT}")
    log(f"  Output root : {OUTPUT_ROOT}")
    log(f"  Checkpoints : {CHECKPOINTS_ROOT}")
    log(f"  Model M1->M2: {MODEL_M1_TO_M2}")
    log(f"  Model M2->M1: {MODEL_M2_TO_M1}")
    log(f"  Fill strategy    : {FILL_STRATEGY}")
    log(f"  Output intensity : {OUTPUT_INTENSITY}")
    log(f"  Save slices      : {SAVE_SLICES}")
    log("=" * 60)

    # ---- Discover subdirectories ----
    log("Scanning input directory...")
    pairs = discover_input_pairs(INPUT_ROOT)
    valid_pairs   = [p for p in pairs if not p["errors"]]
    invalid_pairs = [p for p in pairs if p["errors"]]

    log(f"Found {len(valid_pairs)} valid subdirectories, {len(invalid_pairs)} skipped.")
    for p in invalid_pairs:
        log(f"  SKIP [{p['subdir_name']}]: {'; '.join(p['errors'])}")
    for p in valid_pairs:
        log(f"  OK   [{p['subdir_name']}]: {p['modality_m1']} + {p['modality_m2']}")

    if not valid_pairs:
        raise RuntimeError(f"No valid subdirectories found in {INPUT_ROOT}")

    output_root = Path(OUTPUT_ROOT)
    output_root.mkdir(parents=True, exist_ok=True)

    n = len(valid_pairs)
    per_range = (100 - 3) // n
    all_results = []

    for i, pair in enumerate(valid_pairs):
        subdir_name = pair["subdir_name"]
        pct_lo = 3 + i * per_range
        pct_hi = 3 + (i + 1) * per_range
        log("")
        log(f"{'=' * 60}")
        log(f"Processing {i + 1}/{n}: {subdir_name}")
        log(f"{'=' * 60}")
        try:
            process_subdir(
                pair=pair,
                checkpoints_root=CHECKPOINTS_ROOT,
                model_name_m1_to_m2=MODEL_M1_TO_M2,
                model_name_m2_to_m1=MODEL_M2_TO_M1,
                output_root=output_root,
                fill_strategy=FILL_STRATEGY,
                output_intensity_mode=OUTPUT_INTENSITY,
                save_slices=SAVE_SLICES,
                pct_lo=pct_lo,
                pct_hi=pct_hi,
            )
            all_results.append({"subdir": subdir_name, "status": "success"})
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"ERROR [{subdir_name}]: {exc}")
            log(tb)
            all_results.append({"subdir": subdir_name, "status": "error", "error": str(exc)})

    # ---- Batch summary ----
    succeeded = sum(1 for r in all_results if r["status"] == "success")
    failed    = sum(1 for r in all_results if r["status"] == "error")
    batch_summary = {
        "input_root": INPUT_ROOT,
        "output_root": OUTPUT_ROOT,
        "checkpoints_root": CHECKPOINTS_ROOT,
        "model_name_m1_to_m2": MODEL_M1_TO_M2,
        "model_name_m2_to_m1": MODEL_M2_TO_M1,
        "fill_strategy": FILL_STRATEGY,
        "output_intensity_mode": OUTPUT_INTENSITY,
        "save_slices": SAVE_SLICES,
        "total": n,
        "succeeded": succeeded,
        "failed": failed,
        "skipped": len(invalid_pairs),
        "results": all_results,
    }
    with open(output_root / "batch_summary.json", "w", encoding="utf-8") as f:
        json.dump(batch_summary, f, indent=2)

    log("")
    log("=" * 60)
    log("Batch complete.")
    log(f"  Succeeded : {succeeded}")
    log(f"  Failed    : {failed}")
    log(f"  Skipped   : {len(invalid_pairs)}")
    log(f"  Summary   : {output_root / 'batch_summary.json'}")
    log("=" * 60)


if __name__ == "__main__":
    run_batch()