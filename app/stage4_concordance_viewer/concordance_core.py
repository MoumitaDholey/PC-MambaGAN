"""Helpers for the verification workspace.

Responsibilities:

- Two-folder paired loading: discover NIfTI files in an "original" and a
  "synthetic" folder, detect each file's modality from its data content
  (no filename heuristics), validate that the four volumes share geometry.
- Threshold presets per modality, in physical units.
- Slice-wise and per-pair computations used by Mode 2 and Mode 3 displays.

All comparison information lives in-app — there is no persistence layer here
(no JSON, no PDF, no review file). All four volumes share the same RAS grid;
we validate that at load time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk


# ============================================================================
# Threshold presets per modality (in physical units of the modality)
# ============================================================================

THRESHOLD_PRESETS: Dict[str, List[Tuple[str, float]]] = {
    "CT": [
        ("Subtle (15 HU)", 15.0),
        ("Moderate (50 HU)", 50.0),
        ("Substantial (150 HU)", 150.0),
    ],
    "PET": [
        ("Subtle (0.3 SUV)", 0.3),
        ("Moderate (1.0 SUV)", 1.0),
        ("Substantial (2.5 SUV)", 2.5),
    ],
    "MRI": [
        # MR has no universal scale; values are fractions of the auto-window
        # range. ``threshold_to_physical`` multiplies by (clip_max - clip_min).
        ("Subtle (5%)", 0.05),
        ("Moderate (15%)", 0.15),
        ("Substantial (30%)", 0.30),
    ],
}

THRESHOLD_UNIT_LABEL: Dict[str, str] = {
    "CT": "HU",
    "PET": "SUV",
    "MRI": "% of window",
}

COMPARISON_MODE_INVERSE_SCALED = "inverse_scaled"
COMPARISON_MODE_RAW_UINT8 = "raw_uint8"
COMPARISON_MODE_CHOICES = (COMPARISON_MODE_INVERSE_SCALED, COMPARISON_MODE_RAW_UINT8)

RAW_UINT8_THRESHOLD_PRESETS: List[Tuple[str, float]] = [
    ("Subtle (5 gray levels)", 5.0),
    ("Moderate (15 gray levels)", 15.0),
    ("Substantial (30 gray levels)", 30.0),
]


def threshold_presets_for_mode(modality: str, comparison_mode: str) -> List[Tuple[str, float]]:
    if comparison_mode == COMPARISON_MODE_RAW_UINT8:
        return list(RAW_UINT8_THRESHOLD_PRESETS)
    return list(THRESHOLD_PRESETS.get(modality.upper(), []))


def threshold_unit_for_mode(modality: str, comparison_mode: str) -> str:
    if comparison_mode == COMPARISON_MODE_RAW_UINT8:
        return "gray levels (0-255)"
    return THRESHOLD_UNIT_LABEL.get(modality.upper(), "")


# ============================================================================
# Loaded-volume / bundle dataclasses
# ============================================================================

@dataclass
class LoadedVolume:
    """One NIfTI volume in memory, in target-modality physical units."""
    name: str
    role: str                                   # real_m1 | real_m2 | synth_m1 | synth_m2
    modality: str                               # CT | PET | MRI
    path: Path
    image: sitk.Image
    data_zyx: np.ndarray                        # float32, (Z, Y, X)
    spacing_xyz: Tuple[float, float, float]
    origin_xyz: Tuple[float, float, float]
    direction_3x3: Tuple[float, ...]


@dataclass
class RunBundle:
    """The four loaded volumes plus the per-modality auto-rules.

    Modes 2 and 3 also populate this with cached signed and absolute error
    volumes plus their per-volume colorbar caps — see ``attach_error_cache``.
    """
    original_root: Path
    synthetic_root: Path
    modality_m1: str
    modality_m2: str
    real_m1: LoadedVolume
    real_m2: LoadedVolume
    synth_m1: LoadedVolume
    synth_m2: LoadedVolume
    rule_m1: Dict[str, Any]
    rule_m2: Dict[str, Any]
    comparison_mode: str = COMPARISON_MODE_INVERSE_SCALED

    # Arrays used for actual comparison and display in Mode 1/2/3.
    # inverse_scaled: original/synthetic physical-unit arrays.
    # raw_uint8: original normalized to 0-255 and synthetic clipped to 0-255.
    cmp_real_m1: Optional[np.ndarray] = None
    cmp_real_m2: Optional[np.ndarray] = None
    cmp_synth_m1: Optional[np.ndarray] = None
    cmp_synth_m2: Optional[np.ndarray] = None

    # Caches populated by attach_error_cache (so threshold changes don't
    # recompute the diff volumes — only the masks).
    signed_m1: Optional[np.ndarray] = None
    signed_m2: Optional[np.ndarray] = None
    abs_m1: Optional[np.ndarray] = None
    abs_m2: Optional[np.ndarray] = None
    abs_cap_m1: float = 1.0                     # 99th-percentile of |error|, used as colormap cap
    abs_cap_m2: float = 1.0
    # Per-axis MAE trajectories — small arrays, computed once.
    mae_traj_m1: Optional[Dict[str, np.ndarray]] = None
    mae_traj_m2: Optional[Dict[str, np.ndarray]] = None

    @property
    def shape_zyx(self) -> Tuple[int, int, int]:
        return tuple(int(s) for s in self.real_m1.data_zyx.shape)

    @property
    def voxel_volume_mm3(self) -> float:
        sx, sy, sz = self.real_m1.spacing_xyz
        return float(sx) * float(sy) * float(sz)


def attach_error_cache(bundle: RunBundle) -> None:
    """Compute and store the per-modality error volumes + MAE trajectories.

    Called once after a successful load so per-slice rendering and threshold
    changes don't trigger full-volume recomputation. The diff volumes are the
    most memory-heavy item here: each is float32 same-size as a real volume.
    """
    if bundle.comparison_mode == COMPARISON_MODE_RAW_UINT8:
        bundle.cmp_real_m1 = normalize_volume_to_uint8_float(bundle.real_m1.data_zyx, bundle.rule_m1)
        bundle.cmp_real_m2 = normalize_volume_to_uint8_float(bundle.real_m2.data_zyx, bundle.rule_m2)
        bundle.cmp_synth_m1 = clip_raw_uint8_float(bundle.synth_m1.data_zyx)
        bundle.cmp_synth_m2 = clip_raw_uint8_float(bundle.synth_m2.data_zyx)
    else:
        bundle.cmp_real_m1 = bundle.real_m1.data_zyx.astype(np.float32, copy=False)
        bundle.cmp_real_m2 = bundle.real_m2.data_zyx.astype(np.float32, copy=False)
        bundle.cmp_synth_m1 = bundle.synth_m1.data_zyx.astype(np.float32, copy=False)
        bundle.cmp_synth_m2 = bundle.synth_m2.data_zyx.astype(np.float32, copy=False)

    bundle.signed_m1 = (bundle.cmp_synth_m1 - bundle.cmp_real_m1).astype(np.float32, copy=False)
    bundle.signed_m2 = (bundle.cmp_synth_m2 - bundle.cmp_real_m2).astype(np.float32, copy=False)
    bundle.abs_m1 = np.abs(bundle.signed_m1)
    bundle.abs_m2 = np.abs(bundle.signed_m2)

    # Colorbar caps from a stable percentile so single-voxel outliers don't
    # squash the colormap. Used by both magnitude and signed renderings.
    bundle.abs_cap_m1 = float(np.percentile(bundle.abs_m1, 99.0)) if bundle.abs_m1.size else 1.0
    bundle.abs_cap_m2 = float(np.percentile(bundle.abs_m2, 99.0)) if bundle.abs_m2.size else 1.0
    if not np.isfinite(bundle.abs_cap_m1) or bundle.abs_cap_m1 <= 0:
        bundle.abs_cap_m1 = max(1e-3, float(np.max(bundle.abs_m1) if bundle.abs_m1.size else 1.0))
    if not np.isfinite(bundle.abs_cap_m2) or bundle.abs_cap_m2 <= 0:
        bundle.abs_cap_m2 = max(1e-3, float(np.max(bundle.abs_m2) if bundle.abs_m2.size else 1.0))

    # Per-axis MAE trajectories — small (length Z, Y, or X each). Used both
    # for "go to worst slice" jumps and as the underlying data for the
    # slice-MAE curve widget in Mode 2.
    bundle.mae_traj_m1 = {
        "axial":    bundle.abs_m1.mean(axis=(1, 2)).astype(np.float32),
        "coronal":  bundle.abs_m1.mean(axis=(0, 2)).astype(np.float32),
        "sagittal": bundle.abs_m1.mean(axis=(0, 1)).astype(np.float32),
    }
    bundle.mae_traj_m2 = {
        "axial":    bundle.abs_m2.mean(axis=(1, 2)).astype(np.float32),
        "coronal":  bundle.abs_m2.mean(axis=(0, 2)).astype(np.float32),
        "sagittal": bundle.abs_m2.mean(axis=(0, 1)).astype(np.float32),
    }


# ============================================================================
# Modality detection from voxel content (no filename heuristics)
# ============================================================================

@dataclass
class DetectedFile:
    """One NIfTI file discovered inside an input folder."""
    path: Path
    image: sitk.Image
    data_zyx: np.ndarray
    modality: str                               # CT | PET | MRI
    confidence: str                             # high | medium | low
    reason: str


def _is_nifti(path: Path) -> bool:
    n = path.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


def detect_modality_from_volume(data_zyx: np.ndarray) -> Tuple[str, str, str]:
    """Heuristic modality classifier reading only voxel statistics.

    Rules in priority order:
      1. CT if the volume contains strongly negative values (air ≈ -1000 HU).
      2. PET if the upper percentile is small (typical SUV / Bq·ml⁻¹) AND the
         volume is essentially non-negative. Tolerates small negative values
         from GAN inverse-normalization noise.
      3. MRI otherwise.
    """
    finite = data_zyx[np.isfinite(data_zyx)]
    if finite.size == 0:
        return ("MRI", "low", "no finite voxels (defaulted to MRI)")

    vmin = float(np.min(finite))
    p001 = float(np.percentile(finite, 0.1))
    p999 = float(np.percentile(finite, 99.9))

    if p001 < -300.0:
        confidence = "high" if p001 < -800.0 else "medium"
        return ("CT", confidence,
                f"min ≈ {p001:.0f} (CT air ≈ -1000 HU; no other modality goes this negative)")

    if p999 < 100.0 and p001 > -50.0:
        confidence = "high" if (p001 >= 0.0 and p999 < 50.0) else "medium"
        return ("PET", confidence,
                f"99.9th %ile ≈ {p999:.2f} and 0.1st %ile ≈ {p001:.2f} "
                f"(PET SUV / activity range, tolerant of small negative noise)")

    if vmin >= 0.0:
        return ("MRI", "high",
                f"non-negative range [{vmin:.1f}, {p999:.1f}], 99.9th %ile too high for PET")
    return ("MRI", "medium",
            f"range [{vmin:.1f}, {p999:.1f}] doesn't match CT or PET")


def discover_paired_nifti_in_folder(folder_path: Path) -> List[DetectedFile]:
    """Scan a folder (non-recursively) for NIfTI files and detect each modality."""
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Not a directory: {folder_path}")

    candidates = sorted(p for p in folder_path.iterdir() if p.is_file() and _is_nifti(p))
    detected: List[DetectedFile] = []
    for p in candidates:
        try:
            img = sitk.ReadImage(str(p), sitk.sitkFloat32)
        except Exception as exc:
            raise RuntimeError(f"Failed to read NIfTI: {p}\n{exc}")
        if img.GetDimension() != 3:
            continue
        arr_zyx = sitk.GetArrayFromImage(img).astype(np.float32, copy=False)
        arr_zyx = np.nan_to_num(arr_zyx, nan=0.0, posinf=0.0, neginf=0.0)
        modality, conf, reason = detect_modality_from_volume(arr_zyx)
        detected.append(DetectedFile(
            path=p, image=img, data_zyx=arr_zyx,
            modality=modality, confidence=conf, reason=reason,
        ))
    return detected


def suggest_m1_m2_assignment(
    original_files: List[DetectedFile],
    synthetic_files: List[DetectedFile],
) -> Dict[str, Any]:
    """Apply the M1/M2 ordering rule and return suggested assignment + warnings.

    Rule: CT is M1 if present; else MRI is M1; remaining modality is M2.
    """
    warnings: List[str] = []

    def _modality_set(files: List[DetectedFile]) -> Dict[str, DetectedFile]:
        m: Dict[str, DetectedFile] = {}
        for f in files:
            if f.modality in m:
                warnings.append(
                    f"Folder has two files detected as {f.modality}: "
                    f"{m[f.modality].path.name} and {f.path.name}. Confirm manually."
                )
            else:
                m[f.modality] = f
        return m

    orig_by_mod = _modality_set(original_files)
    synth_by_mod = _modality_set(synthetic_files)

    candidate_m1 = None
    if "CT" in orig_by_mod:
        candidate_m1 = "CT"
    elif "MRI" in orig_by_mod:
        candidate_m1 = "MRI"
    elif orig_by_mod:
        candidate_m1 = next(iter(orig_by_mod.keys()))

    if candidate_m1 is None:
        warnings.append("Original folder contains no recognized modality.")
        return {"m1": None, "m2": None, "warnings": warnings}

    candidate_m2 = None
    others = [m for m in orig_by_mod.keys() if m != candidate_m1]
    if others:
        candidate_m2 = others[0]
        if len(others) > 1:
            warnings.append(
                f"Original folder contains more than 2 distinct modalities: {sorted(orig_by_mod.keys())}."
            )

    for m, role in ((candidate_m1, "M1"), (candidate_m2, "M2")):
        if m is None:
            continue
        if m not in synth_by_mod:
            warnings.append(
                f"Original folder has {role}={m} but the synthetic folder has no {m} volume."
            )

    return {
        "m1": candidate_m1,
        "m2": candidate_m2,
        "real_m1": orig_by_mod.get(candidate_m1) if candidate_m1 else None,
        "real_m2": orig_by_mod.get(candidate_m2) if candidate_m2 else None,
        "synth_m1": synth_by_mod.get(candidate_m1) if candidate_m1 else None,
        "synth_m2": synth_by_mod.get(candidate_m2) if candidate_m2 else None,
        "warnings": warnings,
    }


def load_paired_folders(
    original_root: Path,
    synthetic_root: Path,
    real_m1_file: DetectedFile,
    real_m2_file: Optional[DetectedFile],
    synth_m1_file: DetectedFile,
    synth_m2_file: Optional[DetectedFile],
    modality_m1: str,
    modality_m2: Optional[str],
    comparison_mode: str = COMPARISON_MODE_INVERSE_SCALED,
) -> RunBundle:
    """Build a RunBundle from confirmed paired-folder assignments.

    Validates geometry across all four volumes. Computes per-modality auto-rules
    at load time. Does NOT populate the error cache — call ``attach_error_cache``
    on the returned bundle before opening Mode 2 / Mode 3.
    """
    if comparison_mode not in COMPARISON_MODE_CHOICES:
        raise ValueError(f"Unknown comparison_mode: {comparison_mode}")
    if real_m1_file is None or synth_m1_file is None:
        raise ValueError("M1 files (original and synthetic) are required.")
    if (real_m2_file is None) != (synth_m2_file is None):
        raise ValueError(
            "M2 must be present in both folders or neither; "
            "got real M2 present={!r}, synthetic M2 present={!r}".format(
                real_m2_file is not None, synth_m2_file is not None
            )
        )
    if real_m2_file is None or not modality_m2:
        raise ValueError(
            "Single-modality study (M1 only) is not supported. Both M1 and M2 "
            "must be present in both folders."
        )

    real_m1 = _detected_to_loaded(real_m1_file, role="real_m1", modality=modality_m1, name=f"Real {modality_m1}")
    synth_m1 = _detected_to_loaded(synth_m1_file, role="synth_m1", modality=modality_m1, name=f"Synthetic {modality_m1}")
    real_m2 = _detected_to_loaded(real_m2_file, role="real_m2", modality=modality_m2, name=f"Real {modality_m2}")
    synth_m2 = _detected_to_loaded(synth_m2_file, role="synth_m2", modality=modality_m2, name=f"Synthetic {modality_m2}")

    # Geometry sanity check across all four.
    ref = real_m1
    for v in (real_m2, synth_m1, synth_m2):
        if v.data_zyx.shape != ref.data_zyx.shape:
            raise ValueError(
                f"{v.name} has shape {v.data_zyx.shape}, expected {ref.data_zyx.shape}. "
                "All four volumes must share geometry (registered/co-located on the same grid)."
            )
        if not np.allclose(v.spacing_xyz, ref.spacing_xyz, rtol=1e-4, atol=1e-4):
            raise ValueError(f"{v.name} has spacing {v.spacing_xyz}, expected {ref.spacing_xyz}.")
        if not np.allclose(v.origin_xyz, ref.origin_xyz, rtol=1e-3, atol=1e-3):
            raise ValueError(f"{v.name} has origin {v.origin_xyz}, expected {ref.origin_xyz}.")

    rule_m1 = compute_default_rule_for_modality(modality_m1, real_m1.data_zyx)
    rule_m2 = compute_default_rule_for_modality(modality_m2, real_m2.data_zyx)

    return RunBundle(
        original_root=original_root,
        synthetic_root=synthetic_root,
        modality_m1=modality_m1,
        modality_m2=modality_m2,
        real_m1=real_m1, real_m2=real_m2,
        synth_m1=synth_m1, synth_m2=synth_m2,
        rule_m1=rule_m1, rule_m2=rule_m2,
        comparison_mode=comparison_mode,
    )


def _detected_to_loaded(d: DetectedFile, role: str, modality: str, name: str) -> LoadedVolume:
    return LoadedVolume(
        name=name,
        role=role,
        modality=modality,
        path=d.path,
        image=d.image,
        data_zyx=d.data_zyx,
        spacing_xyz=tuple(float(s) for s in d.image.GetSpacing()),
        origin_xyz=tuple(float(o) for o in d.image.GetOrigin()),
        direction_3x3=tuple(float(x) for x in d.image.GetDirection()),
    )


def compute_default_rule_for_modality(modality: str, data_zyx: np.ndarray) -> Dict[str, Any]:
    """Replicate the reconstruction pipeline's modality auto-rules.

    CT  : p0.5–p99.5 of HU clipped to [-1024, 3071]
    MRI : p1–p99 of nonzero foreground
    PET : 0–p99.9 of nonzero foreground
    """
    finite = data_zyx[np.isfinite(data_zyx)]
    if finite.size == 0:
        return {"method": "empty_volume", "clip_min": 0.0, "clip_max": 1.0}

    mod = modality.upper()
    if mod == "CT":
        clipped = np.clip(finite, -1024.0, 3071.0)
        cmin = max(float(np.percentile(clipped, 0.5)), -1024.0)
        cmax = min(float(np.percentile(clipped, 99.5)), 3071.0)
        method = "ct_autowindow_p0_5_p99_5_bounded_hu"
    elif mod == "MRI":
        nz = finite[finite > 0]
        sample = nz if nz.size > 0 else finite
        cmin = float(np.percentile(sample, 1.0))
        cmax = float(np.percentile(sample, 99.0))
        method = "mri_nonzero_percentile_minmax_p1_p99"
    elif mod == "PET":
        nz = finite[finite > 0]
        sample = nz if nz.size > 0 else finite
        cmin = 0.0
        cmax = float(np.percentile(sample, 99.9))
        method = "pet_nonzero_percentile_minmax_0_p99_9"
    else:
        cmin = float(np.min(finite))
        cmax = float(np.max(finite))
        method = "unknown_modality_minmax"

    if not np.isfinite(cmin):
        cmin = 0.0
    if not np.isfinite(cmax) or math.isclose(cmin, cmax):
        cmax = float(cmin) + 1.0
    return {"method": method, "clip_min": float(cmin), "clip_max": float(cmax)}


def normalize_volume_to_uint8_float(data_zyx: np.ndarray, rule: Dict[str, Any]) -> np.ndarray:
    """Normalize a physical/intensity volume to the same 0-255 domain used by the GAN.

    This is used by the raw-uint8 concordance viewer so original physical-unit
    volumes can be compared fairly against synthetic NIfTIs saved directly in
    raw GAN output intensity space. The returned dtype is float32 to keep all
    downstream math unchanged.
    """
    cmin = float(rule.get("clip_min", 0.0))
    cmax = float(rule.get("clip_max", 1.0))
    if not np.isfinite(cmin):
        cmin = 0.0
    if not np.isfinite(cmax) or math.isclose(cmin, cmax):
        cmax = cmin + 1.0
    arr = np.nan_to_num(data_zyx.astype(np.float32, copy=False), nan=cmin, posinf=cmax, neginf=cmin)
    arr = np.clip(arr, cmin, cmax)
    arr = (arr - cmin) / (cmax - cmin) * 255.0
    return np.clip(np.round(arr), 0.0, 255.0).astype(np.float32, copy=False)


def clip_raw_uint8_float(data_zyx: np.ndarray) -> np.ndarray:
    """Return a raw GAN/NIfTI volume as 0-255 float32 for comparison."""
    arr = np.nan_to_num(data_zyx.astype(np.float32, copy=False), nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(arr, 0.0, 255.0).astype(np.float32, copy=False)


# ============================================================================
# Threshold helpers
# ============================================================================

def threshold_to_physical(modality: str, raw_value: float, rule: Dict[str, Any], comparison_mode: str = COMPARISON_MODE_INVERSE_SCALED) -> float:
    """Convert a threshold spinbox value into target-modality physical units.

    For CT and PET, the spinbox value is already in physical units. For MRI,
    the value is a fraction of the auto-window range; multiply by
    (clip_max - clip_min) of the volume's auto-rule.
    """
    if comparison_mode == COMPARISON_MODE_RAW_UINT8:
        return float(raw_value)
    if modality.upper() == "MRI":
        cmin = float(rule.get("clip_min", 0.0))
        cmax = float(rule.get("clip_max", 1.0))
        return float(raw_value) * max(1e-6, cmax - cmin)
    return float(raw_value)


# ============================================================================
# Slice-wise computations used by Mode 2 and Mode 3
# ============================================================================

def compute_jump_metric(slice_curve: np.ndarray) -> Dict[str, Any]:
    """|MAE[z] − MAE[z−1]| trajectory plus its summary stats.

    Useful for spotting through-plane discontinuities — a single bad
    reconstructed slice that diverges from its neighbors will spike on this
    curve even when its absolute MAE isn't the maximum in the volume.
    """
    if slice_curve.size < 2:
        return {
            "jump_curve": np.zeros(0, dtype=np.float32),
            "mean_jump": 0.0, "max_jump": 0.0, "worst_jump_index": 0,
        }
    jumps = np.abs(np.diff(slice_curve.astype(np.float32))).astype(np.float32)
    return {
        "jump_curve": jumps,
        "mean_jump": float(jumps.mean()),
        "max_jump": float(jumps.max()),
        # Off-by-one note: jumps[i] = |curve[i+1] - curve[i]|, so a peak at
        # jumps[k] indicates the boundary between slices k and k+1. We report
        # the right-side index (k+1) since that's the slice the user should
        # jump to to see the discontinuity.
        "worst_jump_index": int(np.argmax(jumps)) + 1,
    }


def plane_conditioned_disagreement(
    abs_diff_zyx: np.ndarray,
    threshold_phys: float,
) -> Dict[str, float]:
    """% of voxels with |diff| > threshold, broken down by plane.

    Anisotropy across planes is the slice-stack hypothesis test: if synthetic
    volumes were generated slice-by-slice axially, errors should look larger
    when sampled in sagittal/coronal reformats.
    """
    above = abs_diff_zyx > threshold_phys
    if above.size == 0:
        return {"global": 0.0, "axial": 0.0, "sagittal": 0.0, "coronal": 0.0}
    return {
        "global":   float(above.mean()) * 100.0,
        "axial":    float(above.mean(axis=(1, 2)).mean()) * 100.0,
        "coronal":  float(above.mean(axis=(0, 2)).mean()) * 100.0,
        "sagittal": float(above.mean(axis=(0, 1)).mean()) * 100.0,
    }


def compute_pair_class_trajectory(
    bad_m1: np.ndarray,
    bad_m2: np.ndarray,
    axis: int,
) -> Dict[str, np.ndarray]:
    """Per-slice four-class percentages along the chosen axis.

    Returns four arrays each of length ``shape[axis]``: concordant, M1-only,
    M2-only, joint. Used as the data for Mode 3's bottom curve panel.
    """
    if bad_m1.shape != bad_m2.shape:
        raise ValueError(f"shape mismatch: {bad_m1.shape} vs {bad_m2.shape}")
    other = tuple(a for a in (0, 1, 2) if a != axis)
    n_total_per_slice = float(np.prod([bad_m1.shape[a] for a in other]))
    if n_total_per_slice <= 0:
        n = bad_m1.shape[axis]
        return {k: np.zeros(n, dtype=np.float32) for k in ("concordant", "m1_only", "m2_only", "joint")}

    only_m1 = bad_m1 & ~bad_m2
    only_m2 = ~bad_m1 & bad_m2
    both = bad_m1 & bad_m2
    none = ~bad_m1 & ~bad_m2

    return {
        "concordant": (none.sum(axis=other) / n_total_per_slice * 100.0).astype(np.float32),
        "m1_only":    (only_m1.sum(axis=other) / n_total_per_slice * 100.0).astype(np.float32),
        "m2_only":    (only_m2.sum(axis=other) / n_total_per_slice * 100.0).astype(np.float32),
        "joint":      (both.sum(axis=other) / n_total_per_slice * 100.0).astype(np.float32),
    }
