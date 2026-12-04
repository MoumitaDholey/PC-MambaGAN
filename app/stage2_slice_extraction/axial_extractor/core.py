from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Any

import numpy as np
from PIL import Image
import SimpleITK as sitk

try:
    import pydicom
except Exception:
    pydicom = None

SUPPORTED_VOLUME_SUFFIXES = (
    ".nii", ".nii.gz", ".nrrd", ".nhdr", ".mha", ".mhd", ".mnc", ".mgz", ".img", ".hdr"
)


@dataclass
class SeriesInfo:
    modality: str
    subject_id: str
    source_path: str
    file_type: str
    series_id: str = ""
    description: str = ""


@dataclass
class ExportRecord:
    modality: str
    subject_id: str
    source_path: str
    file_type: str
    series_id: str
    slice_index: int
    output_filename: str
    output_path: str
    orientation: str
    size_xyz: Tuple[int, int, int]
    spacing_xyz: Tuple[float, float, float]
    origin_xyz: Tuple[float, float, float]


def _split_volume_suffix(name: str) -> Tuple[str, str]:
    """'P001_CT.nii.gz' -> ('P001_CT', '.nii.gz'); returns (name, '') when not a supported volume."""
    low = name.lower()
    for s in sorted(SUPPORTED_VOLUME_SUFFIXES, key=len, reverse=True):
        if low.endswith(s):
            return name[: -len(s)], s
    return name, ""


def is_probably_dicom_file(path: Path) -> bool:
    """True only for real DICOM files (DICM preamble); stray .txt/.csv files are rejected."""
    if not path.is_file():
        return False
    if path.name.upper() == "DICOMDIR":
        return False
    if pydicom is None:
        return path.suffix.lower() in {".dcm", ".dicom"}
    try:
        pydicom.dcmread(str(path), stop_before_pixels=True, force=False, specific_tags=["SOPClassUID", "Modality"])
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------
# Modality identification from names
# ----------------------------------------------------------------------------------------------
# Equivalent spellings that should end up in the same output folder.
MODALITY_SYNONYMS = {"PT": "PET", "MR": "MRI"}
# Files whose names contain these tokens are masks/labels, not images: never treated as a modality.
IGNORE_TOKENS = {"MASK", "MASKS", "LABEL", "LABELS", "LABELMAP", "SEG", "SEGMENTATION", "ROI", "GT", "GTV"}
FOLDER_LAYOUTS = ("auto", "modality_first", "subject_first")


def _name_tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.upper()) if t]


def _normalize_modality(token: str) -> str:
    token = token.upper()
    return MODALITY_SYNONYMS.get(token, token)


def parse_modality_keywords(text: Optional[str]) -> List[str]:
    """'CT, PET' -> ['CT', 'PET']. Empty -> [] (auto: any known modality name)."""
    if not text:
        return []
    return [_normalize_modality(k) for k in re.split(r"[,;\s]+", text.strip()) if k]


def identify_modality(text: str, keywords: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], str]:
    """Find exactly one modality token in a file/folder name.

    Matching is by whole token (split on '_', '-', '.', '/', spaces), so 'CT' matches 'P001_CT'
    but not 'abstract'. Returns (label, raw_token, reason); label is None when nothing or more
    than one modality matches.
    """
    tokens = _name_tokens(text)
    ignored = [t for t in tokens if t in IGNORE_TOKENS]
    if ignored:
        return None, None, f"ignored (mask/label name: {ignored[0]})"
    wanted = set(keywords or [])
    hits: Dict[str, str] = {}
    for t in tokens:
        label = _normalize_modality(t)
        if (label in wanted) if wanted else (t in MODALITY_ALIASES and t not in IGNORE_TOKENS):
            hits.setdefault(label, t)
    if len(hits) == 1:
        label, raw = next(iter(hits.items()))
        return label, raw, "ok"
    if not hits:
        return None, None, "no modality keyword in name"
    return None, None, f"ambiguous, matches {sorted(hits)}"


def _is_modality_dir_name(name: str, keywords: Optional[List[str]]) -> bool:
    up = name.upper()
    return _normalize_modality(up) in set(keywords) if keywords else up in MODALITY_ALIASES


def _remove_token(stem: str, raw_token: str) -> str:
    out = re.sub(rf"(^|[^A-Za-z0-9]){re.escape(raw_token)}(?=$|[^A-Za-z0-9])", r"\1", stem, flags=re.IGNORECASE)
    return re.sub(r"[_\-. ]{2,}", "_", out).strip("_-. ")


# ----------------------------------------------------------------------------------------------
# Folder walking
# ----------------------------------------------------------------------------------------------
def _visible_dirs(folder: Path) -> List[Path]:
    """folder and all sub-folders, skipping hidden ones, in natural order."""
    out = [folder]
    for p in sorted(folder.rglob("*"), key=lambda x: str(x).lower()):
        if p.is_dir() and not any(part.startswith(".") for part in p.relative_to(folder).parts):
            out.append(p)
    return out


def _dicom_series_in_tree(folder: Path) -> List[Tuple[Path, str]]:
    """All DICOM series in folder and its sub-folders (nested DICOM folders included)."""
    found = []
    for d in _visible_dirs(folder):
        try:
            ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(d)) or []
        except Exception:
            ids = []
        found.extend((d, sid) for sid in ids)
    return found


def _volume_files_in_tree(folder: Path) -> List[Path]:
    files = []
    for d in _visible_dirs(folder):
        for f in sorted(d.iterdir(), key=lambda x: x.name.lower()):
            if not f.is_file() or f.name.startswith("."):
                continue
            stem, suffix = _split_volume_suffix(f.name)
            if not suffix:
                continue
            # Analyze pairs: read once through the .hdr
            if suffix == ".img" and (f.with_name(stem + ".hdr").exists() or f.with_name(stem + ".HDR").exists()):
                continue
            files.append(f)
    return files


def _dicom_series_modality_tag(folder: Path, series_id: str) -> str:
    try:
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), series_id)
        r = sitk.ImageFileReader()
        r.SetFileName(files[0])
        r.ReadImageInformation()
        return r.GetMetaData("0008|0060").strip() if r.HasMetaDataKey("0008|0060") else ""
    except Exception:
        return ""


def detect_folder_layout(root: Path, keywords: Optional[List[str]] = None) -> str:
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    if not dirs:
        return "subject_first"  # loose files directly in the input root
    modality_like = [p for p in dirs if _is_modality_dir_name(p.name, keywords)]
    if len(modality_like) == len(dirs):
        return "modality_first"
    if not modality_like:
        return "subject_first"
    raise RuntimeError(
        "Cannot auto-detect folder layout: some top-level folders look like modalities "
        f"({', '.join(p.name for p in modality_like)}) and others do not "
        f"({', '.join(p.name for p in dirs if p not in modality_like)[:200]}). "
        "Choose the layout explicitly."
    )


def _discover_modality_first(root: Path, keywords, skipped) -> List[SeriesInfo]:
    found: List[SeriesInfo] = []
    for modality_dir in [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]:
        modality = modality_dir.name.upper()
        if keywords and _normalize_modality(modality) not in keywords:
            skipped.append((str(modality_dir), "modality folder not in keywords"))
            continue
        for entry in sorted(modality_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                subject_id = entry.name
                series = _dicom_series_in_tree(entry)
                if series:
                    for d, sid in series:
                        found.append(SeriesInfo(modality, subject_id, str(d), "DICOM", sid))
                    continue
                vols = _volume_files_in_tree(entry)
                if not vols:
                    skipped.append((str(entry), "no DICOM series or volume file found"))
                for f in vols:
                    found.append(SeriesInfo(modality, subject_id, str(f), _split_volume_suffix(f.name)[1].upper().lstrip(".")))
            elif entry.is_file():
                stem, suffix = _split_volume_suffix(entry.name)
                if suffix:
                    if suffix == ".img" and entry.with_name(stem + ".hdr").exists():
                        continue
                    found.append(SeriesInfo(modality, stem, str(entry), suffix.upper().lstrip(".")))
                elif is_probably_dicom_file(entry):
                    found.append(SeriesInfo(modality, entry.stem, str(entry), "DICOM_FILE"))
                else:
                    skipped.append((str(entry), "not an image file"))
    return found


def _discover_subject_first(root: Path, keywords, skipped) -> List[SeriesInfo]:
    found: List[SeriesInfo] = []
    entries = [p for p in sorted(root.iterdir()) if not p.name.startswith(".")]
    for entry in entries:
        if entry.is_dir():
            subject_id = entry.name
            # DICOM series: modality from sub-folder names, else from the DICOM Modality tag.
            for d, sid in _dicom_series_in_tree(entry):
                rel = str(d.relative_to(entry)) if d != entry else ""
                label, _raw, reason = identify_modality(rel, keywords) if rel else (None, None, "no sub-folder name")
                if label is None and not reason.startswith(("ignored", "ambiguous")):
                    tag = _dicom_series_modality_tag(d, sid)
                    if tag:
                        label, _raw, reason = identify_modality(tag, keywords)
                        reason = f"DICOM Modality tag '{tag}': {reason}"
                if label:
                    found.append(SeriesInfo(label, subject_id, str(d), "DICOM", sid))
                else:
                    skipped.append((f"{d} [series {sid[-12:]}]", reason))
            # Volume files: modality from the file name (then from sub-folder names).
            for f in _volume_files_in_tree(entry):
                stem, suffix = _split_volume_suffix(f.name)
                label, _raw, reason = identify_modality(stem, keywords)
                if label is None and reason == "no modality keyword in name" and f.parent != entry:
                    label, _raw, reason = identify_modality(str(f.parent.relative_to(entry)), keywords)
                if label:
                    found.append(SeriesInfo(label, subject_id, str(f), suffix.upper().lstrip(".")))
                else:
                    skipped.append((str(f), reason))
        elif entry.is_file():
            # Loose files in the root: 'P001_CT.nii.gz' -> subject 'P001', modality 'CT'
            stem, suffix = _split_volume_suffix(entry.name)
            if not suffix:
                skipped.append((str(entry), "not a supported volume file"))
                continue
            if suffix == ".img" and entry.with_name(stem + ".hdr").exists():
                continue
            label, raw, reason = identify_modality(stem, keywords)
            subject_id = _remove_token(stem, raw) if label else ""
            if label and subject_id:
                found.append(SeriesInfo(label, subject_id, str(entry), suffix.upper().lstrip(".")))
            else:
                skipped.append((str(entry), reason if not label else "no subject ID left after removing modality"))
    return found


def discover_series(
    input_root: str | Path,
    layout: str = "auto",
    modality_keywords: Optional[List[str] | str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> List[SeriesInfo]:
    """Discover image series in either folder layout.

    modality_first : input_root/MODALITY/SUBJECT/...          (modality from the folder name)
    subject_first  : input_root/SUBJECT/<files or DICOM dirs>  (modality from file/folder name,
                     or the DICOM Modality tag), or loose files input_root/SUBJECT_MODALITY.nii.gz
    auto           : modality_first if every top-level folder is a modality name, else subject_first

    modality_keywords (e.g. 'CT,PET') restricts which modalities are picked up; empty = any known
    modality name (CT, PET/PT, MR/MRI, T1, T2, FLAIR, ...).
    """
    root = Path(input_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    if layout not in FOLDER_LAYOUTS:
        raise ValueError(f"Unknown folder layout: {layout}. Allowed: {FOLDER_LAYOUTS}")
    keywords = parse_modality_keywords(modality_keywords) if isinstance(modality_keywords, str) else (
        [_normalize_modality(k) for k in modality_keywords] if modality_keywords else [])

    used_layout = detect_folder_layout(root, keywords) if layout == "auto" else layout
    skipped: List[Tuple[str, str]] = []
    if used_layout == "modality_first":
        found = _discover_modality_first(root, keywords, skipped)
    else:
        found = _discover_subject_first(root, keywords, skipped)

    if log:
        log(f"Folder layout: {used_layout}" + (" (auto-detected)" if layout == "auto" else "")
            + (f" | modality keywords: {', '.join(keywords)}" if keywords else " | modality keywords: auto"))
        for path, reason in skipped:
            log(f"  skipped: {path} -> {reason}")

    # One series per (modality, subject); otherwise slice filenames would collide later.
    groups: Dict[Tuple[str, str], List[SeriesInfo]] = {}
    for s in found:
        groups.setdefault((s.modality, s.subject_id), []).append(s)
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    if dups:
        lines = [f"{m}/{sid}: " + " | ".join(Path(s.source_path).name + (f" [series {s.series_id[-12:]}]" if s.series_id else "") for s in v)
                 for (m, sid), v in list(dups.items())[:10]]
        raise RuntimeError(
            "More than one image found for the same subject and modality (keep one, or rename the extra "
            "files so their names do not contain the modality keyword):\n" + "\n".join(lines)
        )
    return found


def _dicom_slice_spacing_warnings(reader: sitk.ImageSeriesReader, n_files: int) -> List[str]:
    """Check slice positions along the slice normal for duplicates and gaps (ITK reads these silently)."""
    try:
        iop = [float(v) for v in reader.GetMetaData(0, "0020|0037").split("\\")]
        normal = np.cross(np.array(iop[:3]), np.array(iop[3:6]))
        pos = np.array([
            float(np.dot(normal, [float(v) for v in reader.GetMetaData(i, "0020|0032").split("\\")]))
            for i in range(n_files)
        ])
    except Exception:
        return ["could not read ImagePositionPatient/ImageOrientationPatient to verify slice spacing"]
    if pos.size < 2:
        return []
    steps = np.abs(np.diff(np.sort(pos)))
    warnings = []
    n_dup = int(np.sum(steps < 1e-3))
    if n_dup:
        warnings.append(f"{n_dup} duplicate slice position(s) - volume has extra slices")
    real = steps[steps >= 1e-3]
    if real.size:
        med = float(np.median(real))
        n_gap = int(np.sum(np.abs(real - med) > max(0.01, 0.01 * med)))
        if n_gap:
            warnings.append(f"non-uniform slice spacing ({n_gap} step(s) differ from median {med:.3f} mm; "
                            f"range {real.min():.3f}-{real.max():.3f} mm) - missing slices?")
    return warnings


def load_series(info: SeriesInfo, log: Optional[Callable[[str], None]] = None) -> sitk.Image:
    if info.file_type == "DICOM":
        reader = sitk.ImageSeriesReader()
        files = reader.GetGDCMSeriesFileNames(info.source_path, info.series_id)
        if not files:
            raise RuntimeError(f"No DICOM files found for series: {info.source_path} / {info.series_id}")
        reader.SetFileNames(files)
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()
        # Float output: the pixel type is otherwise chosen from the FIRST slice's RescaleSlope/Intercept.
        # With per-slice PET slopes, a first slope of 1 gives int16 output, and later slices are
        # truncated or overflow (e.g. 80000 Bq/ml wraps to 14464).
        reader.SetOutputPixelType(sitk.sitkFloat32)
        image = reader.Execute()
        if log:
            for w in _dicom_slice_spacing_warnings(reader, len(files)):
                log(f"    WARNING {info.modality}/{info.subject_id}: {w}")
        return image
    return sitk.ReadImage(info.source_path)


def reorient_to_ras(image: sitk.Image) -> sitk.Image:
    if image.GetDimension() < 3:
        raise ValueError("Only 3D image volumes are supported for axial extraction.")
    if image.GetDimension() > 3:
        image = image[..., 0]
    return sitk.DICOMOrient(image, "RAS")


MODALITY_ALIASES = {
    "CT": "CT", "CTA": "CT", "CBCT": "CT",
    "PET": "PET", "PT": "PET",
    "MR": "MRI", "MRI": "MRI", "MRA": "MRI", "MRS": "MRI",
    "T1": "MRI", "T1W": "MRI", "T1WI": "MRI",
    "T2": "MRI", "T2W": "MRI", "T2WI": "MRI",
    "FLAIR": "MRI", "T2FLAIR": "MRI",
    "NM": "NUCLEAR", "SPECT": "NUCLEAR",
    "US": "ULTRASOUND", "XA": "XRAY", "CR": "XRAY", "DX": "XRAY", "MG": "MAMMO",
    "OCT": "OCT", "SEG": "SEG", "RTDOSE": "RTDOSE",
}

def canonical_modality(modality: str) -> str:
    key = (modality or "").strip().upper().replace("-", "").replace("_", "")
    return MODALITY_ALIASES.get(key, key or "GENERIC")

# Fixed modality-wise normalization choices matching sitk_norm_extract_reconstruct.py.
# CT  : robust auto-window from finite voxels, clipped to broad CT HU range.
# MRI : nonzero foreground percentile min-max [1, 99].
# PET : nonzero foreground percentile min-max [0, 99.9].
CT_BROAD_RANGE = (-1024.0, 3071.0)
CT_AUTO_PERCENTILES = (0.5, 99.5)
MRI_PERCENTILES = (1.0, 99.0)
PET_HIGH_PERCENTILE = 99.9

ALLOWED_NORMALIZATION_MODES = (
    "auto",
    "modality_aware",
    "slice_minmax",
    "window",
    "zscore",
    "volume_minmax",
)


def safe_float_percentile(values: np.ndarray, percentile: float, default: float) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(default)
    return float(np.percentile(values, percentile))


def finite_nonzero_sample(volume: np.ndarray) -> np.ndarray:
    finite = volume[np.isfinite(volume)]
    nonzero = finite[finite > 0]
    return nonzero if nonzero.size > 0 else finite


def infer_default_normalization_mode(modality: str) -> Dict[str, Any]:
    """Return the fixed modality-aware default normalization rule label."""
    m = canonical_modality(modality)
    if m == "CT":
        return {
            "mode": "auto",
            "method": "ct_autowindow_p0_5_p99_5_bounded_hu",
            "window_min": None,
            "window_max": None,
            "note": "CT default: bounded robust HU auto-window p0.5-p99.5 within [-1024, 3071]",
        }
    if m == "MRI":
        return {
            "mode": "auto",
            "method": "mri_nonzero_percentile_minmax_p1_p99",
            "window_min": None,
            "window_max": None,
            "note": "MRI default: nonzero foreground percentile min-max p1-p99",
        }
    if m == "PET":
        return {
            "mode": "auto",
            "method": "pet_nonzero_percentile_minmax_0_p99_9",
            "window_min": None,
            "window_max": None,
            "note": "PET default: nonzero foreground percentile min-max 0-p99.9",
        }
    return {
        "mode": "volume_minmax",
        "method": "generic_volume_minmax",
        "window_min": None,
        "window_max": None,
        "note": f"{m} fallback: NumPy volume min-max",
    }


def compute_modality_default_normalization_rule(volume: np.ndarray, modality: str) -> Dict[str, Any]:
    """Compute one volume-level linear clip rule for modality-aware normalization."""
    m = canonical_modality(modality)
    volume = volume.astype(np.float32, copy=False)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return {
            "mode": "window",
            "method": f"{m.lower()}_fallback_empty",
            "clip_min": 0.0,
            "clip_max": 1.0,
            "window_min": 0.0,
            "window_max": 1.0,
            "note": f"{m} fallback: empty/invalid volume mapped with [0, 1]",
        }

    if m == "CT":
        clipped_for_stats = np.clip(finite, CT_BROAD_RANGE[0], CT_BROAD_RANGE[1])
        lo = safe_float_percentile(clipped_for_stats, CT_AUTO_PERCENTILES[0], -160.0)
        hi = safe_float_percentile(clipped_for_stats, CT_AUTO_PERCENTILES[1], 240.0)
        lo = max(float(lo), CT_BROAD_RANGE[0])
        hi = min(float(hi), CT_BROAD_RANGE[1])
        method = "ct_autowindow_p0_5_p99_5_bounded_hu"
        note = "CT default: bounded robust HU auto-window p0.5-p99.5 within [-1024, 3071]"
    elif m == "MRI":
        sample = finite_nonzero_sample(volume)
        lo = safe_float_percentile(sample, MRI_PERCENTILES[0], float(np.min(finite)))
        hi = safe_float_percentile(sample, MRI_PERCENTILES[1], float(np.max(finite)))
        method = "mri_nonzero_percentile_minmax_p1_p99"
        note = "MRI default: nonzero foreground percentile min-max p1-p99"
    elif m == "PET":
        sample = finite_nonzero_sample(volume)
        lo = 0.0
        hi = safe_float_percentile(sample, PET_HIGH_PERCENTILE, float(np.max(finite)))
        method = "pet_nonzero_percentile_minmax_0_p99_9"
        note = "PET default: nonzero foreground percentile min-max 0-p99.9"
    else:
        lo = float(np.nanmin(finite))
        hi = float(np.nanmax(finite))
        method = "generic_volume_minmax"
        note = f"{m} fallback: NumPy volume min-max"

    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or math.isclose(float(lo), float(hi)):
        hi = float(lo) + 1.0

    return {
        "mode": "window",
        "method": method,
        "clip_min": float(lo),
        "clip_max": float(hi),
        "window_min": float(lo),
        "window_max": float(hi),
        "note": note,
    }


def compute_normalization_rule_for_volume(
    volume: np.ndarray,
    modality: str,
    mode: str = "auto",
    manual_window_min: Optional[float] = None,
    manual_window_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute the normalization rule once per volume, then apply it slice-wise."""
    selected_mode = (mode or "auto").strip()
    if selected_mode in {"auto", "modality_aware", ""}:
        return compute_modality_default_normalization_rule(volume, modality)
    if selected_mode not in ALLOWED_NORMALIZATION_MODES:
        raise ValueError(f"Unknown normalization mode: {selected_mode}. Allowed: {ALLOWED_NORMALIZATION_MODES}")

    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        finite = np.array([0.0], dtype=np.float32)

    if selected_mode == "window":
        if manual_window_min is None or manual_window_max is None:
            raise ValueError("window mode needs window_min and window_max")
        cmin, cmax = float(manual_window_min), float(manual_window_max)
        if math.isclose(cmin, cmax):
            cmax = cmin + 1.0
        return {
            "mode": "window",
            "method": "manual_window",
            "clip_min": cmin,
            "clip_max": cmax,
            "window_min": cmin,
            "window_max": cmax,
            "note": "Manual NumPy window",
        }

    if selected_mode == "volume_minmax":
        cmin, cmax = float(np.nanmin(finite)), float(np.nanmax(finite))
        if math.isclose(cmin, cmax):
            cmax = cmin + 1.0
        return {
            "mode": "volume_minmax",
            "method": "manual_volume_minmax",
            "clip_min": cmin,
            "clip_max": cmax,
            "window_min": None,
            "window_max": None,
            "note": "Manual NumPy volume_minmax",
        }

    if selected_mode == "zscore":
        vmean = float(np.nanmean(finite))
        vstd = float(np.nanstd(finite))
        if math.isclose(vstd, 0.0):
            vstd = 1.0
        return {
            "mode": "zscore",
            "method": "manual_zscore_clip_minus3_plus3",
            "volume_mean": vmean,
            "volume_std": vstd,
            "window_min": None,
            "window_max": None,
            "note": "Manual NumPy zscore",
        }

    return {
        "mode": "slice_minmax",
        "method": "manual_slice_minmax",
        "window_min": None,
        "window_max": None,
        "note": "Manual NumPy slice_minmax",
    }


def normalize_slice_modality_aware(
    slice_array: np.ndarray,
    modality: str,
    volume_min: float,
    volume_max: float,
    mode: str = "auto",
    manual_window_min: Optional[float] = None,
    manual_window_max: Optional[float] = None,
    volume_mean: Optional[float] = None,
    volume_std: Optional[float] = None,
    normalization_rule: Optional[Dict[str, Any]] = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    rule = normalization_rule
    if rule is None:
        rule = compute_normalization_rule_for_volume(
            slice_array, modality, mode, manual_window_min, manual_window_max
        )
    png = normalize_slice(
        slice_array,
        rule["mode"],
        volume_min=rule.get("clip_min", volume_min),
        volume_max=rule.get("clip_max", volume_max),
        window_min=rule.get("window_min", manual_window_min),
        window_max=rule.get("window_max", manual_window_max),
        volume_mean=rule.get("volume_mean", volume_mean),
        volume_std=rule.get("volume_std", volume_std),
    )
    return png, rule


def normalize_slice(
    slice_array: np.ndarray,
    mode: str,
    volume_min: Optional[float] = None,
    volume_max: Optional[float] = None,
    window_min: Optional[float] = None,
    window_max: Optional[float] = None,
    volume_mean: Optional[float] = None,
    volume_std: Optional[float] = None,
) -> np.ndarray:
    """Convert one axial slice to uint8 using fixed modality/manual NumPy modes."""
    arr = slice_array.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if mode == "slice_minmax":
        vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
        if math.isclose(vmin, vmax):
            return np.zeros(arr.shape, dtype=np.uint8)
        out = (arr - vmin) / (vmax - vmin)
    elif mode == "volume_minmax":
        if volume_min is None or volume_max is None:
            raise ValueError("volume_minmax needs volume_min and volume_max")
        vmin, vmax = float(volume_min), float(volume_max)
        if math.isclose(vmin, vmax):
            return np.zeros(arr.shape, dtype=np.uint8)
        out = (arr - vmin) / (vmax - vmin)
    elif mode == "window":
        if window_min is None or window_max is None:
            raise ValueError("window mode needs window_min and window_max")
        vmin, vmax = float(window_min), float(window_max)
        if math.isclose(vmin, vmax):
            return np.zeros(arr.shape, dtype=np.uint8)
        arr = np.clip(arr, vmin, vmax)
        out = (arr - vmin) / (vmax - vmin)
    elif mode == "zscore":
        if volume_mean is None or volume_std is None:
            raise ValueError("zscore needs volume_mean and volume_std")
        if math.isclose(float(volume_std), 0.0):
            return np.zeros(arr.shape, dtype=np.uint8)
        z = (arr - float(volume_mean)) / float(volume_std)
        z = np.clip(z, -3.0, 3.0)
        out = (z + 3.0) / 6.0
    else:
        raise ValueError(f"Unknown normalization mode: {mode}. Allowed: {ALLOWED_NORMALIZATION_MODES}")
    out = np.clip(out, 0.0, 1.0) * 255.0
    return out.astype(np.uint8)


def validate_png_saved(array_u8: np.ndarray, out_path: str | Path) -> None:
    """Verify that a saved PNG exists, opens cleanly, and contains expected pixels."""
    out_path = Path(out_path)
    if not out_path.exists():
        raise RuntimeError(f"PNG validation failed; file was not created: {out_path}")
    if out_path.stat().st_size <= 0:
        raise RuntimeError(f"PNG validation failed; file is empty: {out_path}")
    try:
        with Image.open(out_path) as img:
            if img.format != "PNG":
                raise RuntimeError(f"PNG validation failed; not a PNG file: {out_path}")
            if img.mode != "L":
                raise RuntimeError(f"PNG validation failed; expected grayscale mode L, got {img.mode}: {out_path}")
            expected_size = (int(array_u8.shape[1]), int(array_u8.shape[0]))
            if img.size != expected_size:
                raise RuntimeError(f"PNG validation failed; expected size {expected_size}, got {img.size}: {out_path}")
            loaded = np.asarray(img)
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"PNG validation failed; cannot reopen/read: {out_path}\n{exc}") from exc
    if loaded.dtype != np.uint8 or loaded.shape != array_u8.shape or not np.array_equal(loaded, array_u8):
        raise RuntimeError(f"PNG validation failed; pixel data mismatch: {out_path}")


def save_png_uncompressed(array_u8: np.ndarray, out_path: str | Path) -> None:
    """Save grayscale PNG with compression disabled. Never overwrites existing files."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"Filename conflict: output file already exists, stopping to avoid overwrite: {out_path}")
    if array_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 PNG array, got {array_u8.dtype}: {out_path}")
    if array_u8.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {array_u8.shape}: {out_path}")

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    if tmp_path.exists():
        raise FileExistsError(f"Temporary filename conflict; remove stale temp file and retry: {tmp_path}")
    try:
        Image.fromarray(array_u8, mode="L").save(str(tmp_path), format="PNG", compress_level=0)
        validate_png_saved(array_u8, tmp_path)
        os.replace(tmp_path, out_path)
        validate_png_saved(array_u8, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


def _log_table(log: Callable[[str], None], headers: List[str], rows: List[List[object]], indent: str = "  ") -> None:
    """Write an aligned plain-text table to the log (the GUI log uses a fixed-width font)."""
    cells = [[str(h) for h in headers]] + [["" if c is None else str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    last = len(headers) - 1
    fmt = lambda r: indent + "  ".join(
        c.ljust(w) if i in (0, last) and not c.lstrip("-").replace(".", "").isdigit() else c.rjust(w)
        for i, (c, w) in enumerate(zip(r, widths))).rstrip()
    log(fmt(cells[0]))
    log(indent + "  ".join("-" * w for w in widths))
    for r in cells[1:]:
        log(fmt(r))


def _fmt_xyz(v, nd: int = 3, sep: str = " x ") -> str:
    return sep.join(f"{float(x):.{nd}f}".rstrip("0").rstrip(".") if nd else str(int(x)) for x in v)


def export_axial_slices(
    input_root: str | Path,
    output_root: str | Path,
    normalization: str = "auto",
    window_min: Optional[float] = None,
    window_max: Optional[float] = None,
    flat_naming: str = "subject_prefix",
    normalization_by_modality: Optional[Dict[str, str]] = None,
    progress: Optional[Callable[[str], None]] = None,
    progress_value: Optional[Callable[[int, int, str], None]] = None,
    layout: str = "auto",
    modality_keywords: Optional[List[str] | str] = None,
) -> Dict[str, object]:
    input_root = Path(input_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    series = discover_series(input_root, layout=layout, modality_keywords=modality_keywords, log=log)
    if not series:
        raise RuntimeError("No supported image series found.")

    records: List[ExportRecord] = []
    planned_output_paths: Set[Path] = set()
    summary: Dict[str, object] = {"input_root": str(input_root), "output_root": str(output_root), "series_count": len(series), "series": []}

    log(f"Discovered {len(series)} image series.")
    for sidx, info in enumerate(series, start=1):
        log(f"[{sidx}/{len(series)}] Loading {info.modality}/{info.subject_id} ({info.file_type})")
        image = reorient_to_ras(load_series(info, log=log))
        arr = sitk.GetArrayFromImage(image)  # z, y, x after RAS reorientation
        if arr.ndim != 3:
            raise RuntimeError(f"Expected 3D volume after loading, got shape {arr.shape}: {info.source_path}")

        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        vmean = float(np.nanmean(arr))
        vstd = float(np.nanstd(arr))
        selected_norm = (normalization_by_modality or {}).get(info.modality.upper()) or normalization
        norm_rule_for_volume = compute_normalization_rule_for_volume(
            arr, info.modality, selected_norm, window_min, window_max
        )
        size, spacing, origin = image.GetSize(), image.GetSpacing(), image.GetOrigin()
        clip = (f"clip [{norm_rule_for_volume['clip_min']:.1f}, {norm_rule_for_volume['clip_max']:.1f}]"
                if "clip_min" in norm_rule_for_volume else norm_rule_for_volume["mode"])
        log(f"    slices {size[2]} | matrix {size[0]}x{size[1]} | spacing {_fmt_xyz(spacing)} mm | "
            f"FOV {spacing[0]*size[0]:.0f}x{spacing[1]*size[1]:.0f}x{spacing[2]*size[2]:.0f} mm | "
            f"z {origin[2]:.2f} to {origin[2] + spacing[2]*(size[2]-1):.2f} mm")
        log(f"    intensity min {vmin:.1f} | max {vmax:.1f} | mean {vmean:.1f} | std {vstd:.1f} | "
            f"normalization {norm_rule_for_volume['method']} {clip}")
        modality_out = output_root / info.modality
        modality_out.mkdir(parents=True, exist_ok=True)

        for k in range(arr.shape[0]):
            png, _ = normalize_slice_modality_aware(
                arr[k], info.modality, vmin, vmax, selected_norm, window_min, window_max, vmean, vstd, norm_rule_for_volume
            )
            if flat_naming == "strict_index":
                fname = f"{k + 1}.png"
            else:
                sid_safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in info.subject_id)
                fname = f"{sid_safe}_{k + 1:04d}.png"
            out_path = modality_out / fname
            resolved = out_path.resolve()
            if resolved in planned_output_paths:
                raise RuntimeError(f"Filename conflict inside this export run: {out_path}")
            if out_path.exists():
                raise RuntimeError(f"Filename conflict with existing file. Stopping before overwrite: {out_path}")
            planned_output_paths.add(resolved)
            save_png_uncompressed(png, out_path)
            if progress_value:
                progress_value(len(records) + 1, -1, f"Exported {len(records) + 1} slices")
            records.append(ExportRecord(
                modality=info.modality, subject_id=info.subject_id, source_path=info.source_path,
                file_type=info.file_type, series_id=info.series_id, slice_index=k + 1,
                output_filename=fname, output_path=str(out_path), orientation="RAS",
                size_xyz=tuple(int(x) for x in image.GetSize()),
                spacing_xyz=tuple(float(x) for x in image.GetSpacing()),
                origin_xyz=tuple(float(x) for x in image.GetOrigin()),
            ))
            if (k + 1) == arr.shape[0]:
                log(f"    saved {arr.shape[0]} slices -> {info.modality}/{records[-arr.shape[0]].output_filename} .. {fname}")

        summary["series"].append({
            **asdict(info),
            "size_xyz": tuple(int(x) for x in image.GetSize()),
            "spacing_xyz": tuple(float(x) for x in image.GetSpacing()),
            "origin_xyz": tuple(float(x) for x in image.GetOrigin()),
            "direction": tuple(float(x) for x in image.GetDirection()),
            "orientation": "RAS",
            "slices_exported": int(arr.shape[0]),
            "intensity_min": vmin,
            "intensity_max": vmax,
            "intensity_mean": vmean,
            "intensity_std": vstd,
            "normalization_rule": norm_rule_for_volume,
        })

    all_map = [asdict(r) for r in records]
    with open(output_root / "slice_index_map.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": all_map}, f, indent=2)
    for modality in sorted({r.modality for r in records}):
        recs = [asdict(r) for r in records if r.modality == modality]
        with open(output_root / modality / "slice_index_map.json", "w", encoding="utf-8") as f:
            json.dump({"modality": modality, "records": recs}, f, indent=2)

    # Subject-wise summary across modalities
    modalities = sorted({s["modality"] for s in summary["series"]})
    by_subject: Dict[str, Dict[str, dict]] = {}
    for s in summary["series"]:
        by_subject.setdefault(s["subject_id"], {})[s["modality"]] = s
    rows = []
    for sid in sorted(by_subject, key=lambda x: natural_png_sort_key(Path(x))):
        entry = by_subject[sid]
        counts = [entry[m]["slices_exported"] if m in entry else None for m in modalities]
        zsp = [round(entry[m]["spacing_xyz"][2], 3) if m in entry else None for m in modalities]
        present = [c for c in counts if c is not None]
        if len(present) < len(modalities):
            status = "missing " + ",".join(m for m, c in zip(modalities, counts) if c is None)
        elif len(set(present)) == 1:
            status = "slices match"
        else:
            status = f"slice mismatch ({max(present) - min(present)})"
        rows.append([sid] + [c if c is not None else "-" for c in counts] + [z if z is not None else "-" for z in zsp] + [status])
    log("")
    log(f"Subject-wise extraction summary ({len(by_subject)} subjects):")
    _log_table(log, ["subject"] + [f"{m} slices" for m in modalities] + [f"{m} dz(mm)" for m in modalities] + ["status"], rows)
    n_ok = sum(r[-1] == "slices match" for r in rows)
    log(f"  {n_ok}/{len(rows)} subjects have equal slice counts in all modalities.")
    log(f"Finished axial slice export. Validated {len(records)} uncompressed PNG files.")
    return {"summary": summary, "records": all_map}


def natural_png_sort_key(path: Path) -> tuple:
    stem = path.stem
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem.lower())


def is_pure_black_or_white(image_path: str | Path, threshold: float = 0.99) -> str:
    image_path = Path(image_path)
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("L"))
    total_pixels = arr.size
    if total_pixels == 0:
        raise RuntimeError(f"Cannot classify empty image: {image_path}")
    black_proportion = float(np.sum(arr == 0)) / float(total_pixels)
    white_proportion = float(np.sum(arr == 255)) / float(total_pixels)
    if black_proportion >= threshold:
        return "black"
    if white_proportion >= threshold:
        return "white"
    return "mixed"


def _read_grayscale_png(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        if img.format != "PNG":
            raise RuntimeError(f"Expected PNG file, got {img.format}: {path}")
        return np.asarray(img.convert("L"), dtype=np.uint8)


def _resize_u8_grayscale(arr: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    return np.asarray(img.resize(size, resample=Image.Resampling.BILINEAR), dtype=np.uint8)


def merge_same_name_axial_slices(
    slice_root: str | Path,
    merged_output_root: str | Path,
    modality_a: Optional[str] = None,
    modality_b: Optional[str] = None,
    threshold: float = 0.99,
    left_modality: Optional[str] = None,
    right_modality: Optional[str] = None,
    progress_value: Optional[Callable[[int, int, str], None]] = None,
    resize_hw: tuple[int, int] = (256, 256),
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """Merge same-name PNG slices from two modality folders into 256x512 PNGs."""
    slice_root = Path(slice_root).expanduser().resolve()
    merged_output_root = Path(merged_output_root).expanduser().resolve()

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    if not slice_root.exists():
        raise FileNotFoundError(f"Slice root does not exist: {slice_root}")

    modality_dirs = [p for p in sorted(slice_root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    modality_dirs = [p for p in modality_dirs if p.name.upper() not in {"MERGED", "_MERGED", "MERGED_SLICES", "TRAIN", "VAL", "TEST"}]
    if not modality_a or not modality_b:
        names = ", ".join(p.name for p in modality_dirs) or "none"
        raise RuntimeError("Merge requires exactly two selected modalities. Found modality folders: " + names)
    dir_a = slice_root / modality_a
    dir_b = slice_root / modality_b
    if not dir_a.is_dir() or not dir_b.is_dir():
        raise RuntimeError(f"Requested modality folders not found: {dir_a}, {dir_b}")
    left_name = left_modality or modality_a
    right_name = right_modality or modality_b
    if {left_name, right_name} != {modality_a, modality_b}:
        raise RuntimeError("Left/right merge order must use the same two selected modalities.")
    dir_left = slice_root / left_name
    dir_right = slice_root / right_name

    pngs_a = {p.name: p for p in dir_left.glob("*.png")}
    pngs_b = {p.name: p for p in dir_right.glob("*.png")}
    if not pngs_a or not pngs_b:
        raise RuntimeError(f"Both modality folders must contain PNG files: {dir_left}, {dir_right}")

    names_a, names_b = set(pngs_a), set(pngs_b)
    name_key = lambda x: natural_png_sort_key(Path(x))
    only_left = sorted(names_a - names_b, key=name_key)
    only_right = sorted(names_b - names_a, key=name_key)
    common_names = names_a & names_b
    if not common_names:
        raise RuntimeError(f"No same-name PNG slices found in both {dir_left.name} and {dir_right.name}; nothing to merge.")
    if only_left or only_right:
        log(f"Filename sets differ: merging only the {len(common_names)} names present in both modalities. "
            f"Skipping {len(only_left)} only in {dir_left.name} and {len(only_right)} only in {dir_right.name} "
            f"(listed in merge_log as 'skipped_unmatched').")

    ordered_names = sorted(common_names, key=name_key)
    merged_output_root.mkdir(parents=True, exist_ok=True)

    planned_paths = [merged_output_root / f"{i}.png" for i in range(1, len(ordered_names) + 1)]
    existing = [p for p in planned_paths if p.exists()]
    if existing:
        raise RuntimeError(f"Merged filename conflict with existing output. Stopping before overwrite. First conflict: {existing[0]}")

    records: List[Dict[str, object]] = []
    saved_count = 0
    skipped_count = 0
    log(f"Merging same-name slices from {dir_left.name} and {dir_right.name}. Candidate pairs: {len(ordered_names)}")

    for idx, name in enumerate(ordered_names, start=1):
        path_a, path_b = pngs_a[name], pngs_b[name]
        check_a = is_pure_black_or_white(path_a, threshold=threshold)
        check_b = is_pure_black_or_white(path_b, threshold=threshold)
        rec: Dict[str, object] = {
            "input_filename": name,
            "left_modality": dir_left.name,
            "right_modality": dir_right.name,
            "path_a": str(path_a),
            "path_b": str(path_b),
            "black_white_check_a": check_a,
            "black_white_check_b": check_b,
            "threshold": threshold,
            "status": "skipped",
            "output_filename": "",
            "output_path": "",
        }

        if check_a == "mixed" and check_b == "mixed":
            arr_a = _resize_u8_grayscale(_read_grayscale_png(path_a), resize_hw)
            arr_b = _resize_u8_grayscale(_read_grayscale_png(path_b), resize_hw)
            combined = np.hstack((arr_a, arr_b)).astype(np.uint8)
            saved_count += 1
            out_path = merged_output_root / f"{saved_count}.png"
            if out_path.exists():
                raise RuntimeError(f"Merged output filename conflict during run: {out_path}")
            save_png_uncompressed(combined, out_path)
            rec["status"] = "saved"
            rec["output_filename"] = out_path.name
            rec["output_path"] = str(out_path)
        else:
            skipped_count += 1

        records.append(rec)
        if progress_value:
            progress_value(idx, len(ordered_names), f"Merged check {idx}/{len(ordered_names)}")
        if idx % 25 == 0 or idx == len(ordered_names):
            log(f"    checked {idx}/{len(ordered_names)} pairs | saved={saved_count}, skipped={skipped_count}")

    # Unmatched names: recorded in the log, never merged.
    for name, present_in, path_l, path_r in (
        [(n, dir_left.name, str(pngs_a[n]), "") for n in only_left]
        + [(n, dir_right.name, "", str(pngs_b[n])) for n in only_right]
    ):
        records.append({
            "input_filename": name,
            "left_modality": dir_left.name,
            "right_modality": dir_right.name,
            "path_a": path_l,
            "path_b": path_r,
            "black_white_check_a": "",
            "black_white_check_b": "",
            "threshold": threshold,
            "status": f"skipped_unmatched (only in {present_in})",
            "output_filename": "",
            "output_path": "",
        })

    with open(merged_output_root / "merge_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "slice_root": str(slice_root),
            "merged_output_root": str(merged_output_root),
            "left_modality": dir_left.name,
            "right_modality": dir_right.name,
            "candidate_pairs": len(ordered_names),
            "saved_count": saved_count,
            "skipped_count": skipped_count,
            "unmatched_only_left": len(only_left),
            "unmatched_only_right": len(only_right),
            "resize_hw": list(resize_hw),
            "records": records,
        }, f, indent=2)

    if records:
        with open(merged_output_root / "merge_log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    per_subject: Dict[str, Dict[str, int]] = {}
    for rec in records:
        try:
            sid = subject_from_slice_filename(str(rec["input_filename"]))
        except RuntimeError:
            sid = "(strict_index names)"
        d = per_subject.setdefault(sid, {"pairs": 0, "saved": 0, "blank": 0, "only_l": 0, "only_r": 0})
        st = str(rec["status"])
        if st == "saved":
            d["pairs"] += 1; d["saved"] += 1
        elif st == "skipped":
            d["pairs"] += 1; d["blank"] += 1
        elif dir_left.name in st:
            d["only_l"] += 1
        else:
            d["only_r"] += 1
    log("")
    log(f"Subject-wise merge summary ({len(per_subject)} subjects):")
    _log_table(log, ["subject", "pairs", "merged", "skipped blank", f"only {dir_left.name}", f"only {dir_right.name}"],
               [[s, d["pairs"], d["saved"], d["blank"], d["only_l"], d["only_r"]]
                for s, d in sorted(per_subject.items(), key=lambda kv: natural_png_sort_key(Path(kv[0])))])
    log(f"Finished merge. Saved {saved_count} validated uncompressed PNGs. Skipped {skipped_count} black/white pairs "
        f"and {len(only_left) + len(only_right)} unmatched slices.")
    return {
        "slice_root": str(slice_root),
        "merged_output_root": str(merged_output_root),
        "left_modality": dir_left.name,
        "right_modality": dir_right.name,
        "candidate_pairs": len(ordered_names),
        "saved_count": saved_count,
        "skipped_count": skipped_count,
        "unmatched_only_left": len(only_left),
        "unmatched_only_right": len(only_right),
        "records": records,
    }


SPLIT_LEVELS = ("patient", "slice")


def subject_from_slice_filename(filename: str) -> str:
    """Recover the subject prefix from a subject_prefix-named slice: '<subject>_0042.png' -> '<subject>'."""
    stem = Path(filename).stem
    subject, sep, index = stem.rpartition("_")
    if not sep or not subject or not index.isdigit():
        raise RuntimeError(
            f"Cannot recover patient ID from slice name '{filename}'. "
            "Patient-level split needs Naming = subject_prefix (<subject>_<NNNN>.png)."
        )
    return subject


def _patient_level_groups(
    pngs: List[Path],
    merged_output_root: Path,
    ratio: tuple[float, float, float],
    seed: int,
) -> tuple[Dict[str, List[Path]], Dict[str, List[str]], Dict[str, int]]:
    """Assign whole patients to train/val/test using merge_log.json (merged file -> source slice name)."""
    merge_log_path = merged_output_root / "merge_log.json"
    if not merge_log_path.is_file():
        raise RuntimeError(f"Patient-level split needs merge_log.json in the merged output root: {merged_output_root}")
    with open(merge_log_path, "r", encoding="utf-8") as f:
        merge_log = json.load(f)

    out_to_subject: Dict[str, str] = {}
    for rec in merge_log.get("records", []):
        if rec.get("status") == "saved" and rec.get("output_filename"):
            out_to_subject[rec["output_filename"]] = subject_from_slice_filename(rec["input_filename"])

    by_subject: Dict[str, List[Path]] = {}
    for p in pngs:
        subject = out_to_subject.get(p.name)
        if subject is None:
            raise RuntimeError(f"Merged file not found in merge_log.json, cannot assign a patient: {p}")
        by_subject.setdefault(subject, []).append(p)

    subjects = sorted(by_subject, key=lambda s: natural_png_sort_key(Path(s)))
    n = len(subjects)
    active = [i for i, r in enumerate(ratio) if r > 0]
    if n < len(active):
        raise RuntimeError(
            f"Patient-level split needs at least {len(active)} patients for ratio {ratio}; found {n}."
        )

    # Patient counts per subset: round, then make sure every subset with ratio > 0 gets >= 1 patient.
    counts = [int(round(n * r)) if r > 0 else 0 for r in ratio]
    counts[0] = n - counts[1] - counts[2]
    for i in active:
        while counts[i] < 1:
            donor = max(active, key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] += 1

    rng = random.Random(seed)
    shuffled = subjects[:]
    rng.shuffle(shuffled)
    names = ("train", "val", "test")
    patients: Dict[str, List[str]] = {}
    start = 0
    for name, c in zip(names, counts):
        patients[name] = sorted(shuffled[start:start + c], key=lambda s: natural_png_sort_key(Path(s)))
        start += c
    groups = {name: [p for s in patients[name] for p in by_subject[s]] for name in names}
    slices_per_patient = {s: len(by_subject[s]) for s in subjects}
    return groups, patients, slices_per_patient


def split_merged_dataset(
    merged_output_root: str | Path,
    split_output_root: str | Path,
    ratio: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 1337,
    split_level: str = "patient",
    progress: Optional[Callable[[str], None]] = None,
    progress_value: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, object]:
    merged_output_root = Path(merged_output_root).expanduser().resolve()
    split_output_root = Path(split_output_root).expanduser().resolve()
    def log(msg: str) -> None:
        if progress:
            progress(msg)
    if split_level not in SPLIT_LEVELS:
        raise ValueError(f"Unknown split level: {split_level}. Allowed: {SPLIT_LEVELS}")
    pngs = sorted([p for p in merged_output_root.glob("*.png")], key=natural_png_sort_key)
    if not pngs:
        raise RuntimeError(f"No merged PNG files found to split: {merged_output_root}")
    if split_output_root.exists() and any(split_output_root.iterdir()):
        raise RuntimeError(f"Split output directory already exists and is not empty: {split_output_root}")
    split_output_root.mkdir(parents=True, exist_ok=True)

    if split_level == "patient":
        groups, patients, slices_per_patient = _patient_level_groups(pngs, merged_output_root, ratio, seed)
        log(f"Patient-level split of {len(slices_per_patient)} patients: "
            + ", ".join(f"{k}={len(v)} patients" for k, v in patients.items()))
        done = 0
        assignment_rows = []
        for subset, files in groups.items():
            out_dir = split_output_root / subset
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                target = out_dir / f.name
                if target.exists():
                    raise RuntimeError(f"Split filename conflict: {target}")
                shutil.copy2(f, target)
                done += 1
                if progress_value:
                    progress_value(done, len(pngs), f"Splitting {done}/{len(pngs)}")
            for s in patients[subset]:
                assignment_rows.append({"subject": s, "subset": subset, "slices": slices_per_patient[s]})
        counts = {subset: len(list((split_output_root / subset).glob("*.png"))) for subset in ("train", "val", "test")}
        log("")
        log("Subject-wise split assignment:")
        _log_table(log, ["subject", "subset", "slices"],
                   [[r["subject"], r["subset"], r["slices"]] for r in assignment_rows])
        for subset in ("train", "val", "test"):
            log(f"  {subset:5}: {len(patients[subset])} patients, {counts[subset]} slices")
        # Leakage guard: no patient may appear in more than one subset.
        seen: Dict[str, str] = {}
        for subset, subj_list in patients.items():
            for s in subj_list:
                if s in seen:
                    raise RuntimeError(f"Patient leakage: {s} assigned to both {seen[s]} and {subset}")
                seen[s] = subset
        with open(split_output_root / "patient_split.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["subject", "subset", "slices"])
            writer.writeheader()
            writer.writerows(assignment_rows)
        with open(split_output_root / "split_log.json", "w", encoding="utf-8") as f:
            json.dump({
                "source": str(merged_output_root), "output": str(split_output_root),
                "split_level": "patient", "ratio": ratio, "seed": seed,
                "counts": counts,
                "patient_counts": {k: len(v) for k, v in patients.items()},
                "patients": patients,
            }, f, indent=2)
        log(f"Split complete (patient-level): train={counts['train']}, val={counts['val']}, test={counts['test']} slices")
        write_dataset_map(merged_output_root, split_output_root, progress=log)
        return {"source": str(merged_output_root), "output": str(split_output_root), "counts": counts,
                "split_level": "patient", "patients": patients}

    try:
        import splitfolders  # type: ignore
        tmp_source = split_output_root.parent / (split_output_root.name + "__tmp_splitfolders_source")
        if tmp_source.exists():
            raise RuntimeError(f"Temporary split source already exists: {tmp_source}")
        class_dir = tmp_source / "merged"
        class_dir.mkdir(parents=True)
        try:
            for i, p in enumerate(pngs, start=1):
                shutil.copy2(p, class_dir / p.name)
                if progress_value:
                    progress_value(i, len(pngs) * 2, f"Preparing split {i}/{len(pngs)}")
            splitfolders.ratio(str(tmp_source), output=str(split_output_root), seed=seed, ratio=ratio, group_prefix=None, move=False)
            moved = 0
            for subset in ("train", "val", "test"):
                nested = split_output_root / subset / "merged"
                if nested.exists():
                    for f in sorted(nested.glob("*.png"), key=natural_png_sort_key):
                        target = split_output_root / subset / f.name
                        if target.exists():
                            raise RuntimeError(f"Split filename conflict: {target}")
                        shutil.move(str(f), str(target))
                        moved += 1
                        if progress_value:
                            progress_value(len(pngs) + moved, len(pngs) * 2, f"Splitting {moved}/{len(pngs)}")
                    nested.rmdir()
            log("Dataset split completed with splitfolders.ratio.")
        finally:
            shutil.rmtree(tmp_source, ignore_errors=True)
    except ImportError:
        log("splitfolders is not installed; using built-in deterministic fallback split.")
        rng = random.Random(seed)
        shuffled = pngs[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * ratio[0])
        n_val = int(n * ratio[1])
        groups = {"train": shuffled[:n_train], "val": shuffled[n_train:n_train+n_val], "test": shuffled[n_train+n_val:]}
        done = 0
        for subset, files in groups.items():
            out_dir = split_output_root / subset
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, out_dir / f.name)
                done += 1
                if progress_value:
                    progress_value(done, len(pngs), f"Splitting {done}/{len(pngs)}")
    counts = {subset: len(list((split_output_root / subset).glob("*.png"))) for subset in ("train", "val", "test")}
    with open(split_output_root / "split_log.json", "w", encoding="utf-8") as f:
        json.dump({"source": str(merged_output_root), "output": str(split_output_root), "split_level": "slice", "ratio": ratio, "seed": seed, "counts": counts}, f, indent=2)
    log(f"Split complete (slice-level): train={counts['train']}, val={counts['val']}, test={counts['test']}")
    write_dataset_map(merged_output_root, split_output_root, progress=log)
    return {"source": str(merged_output_root), "output": str(split_output_root), "counts": counts, "split_level": "slice"}


# ----------------------------------------------------------------------------------------------
# Single dataset map: every PNG in train/val/test -> patient, original slice, geometry, normalization
# ----------------------------------------------------------------------------------------------
CT_MODALITY_NAMES = {"CT", "CTA", "CBCT"}

DATASET_MAP_COLUMNS = [
    "file", "split", "patient_id", "slice", "n_slices_volume",
    "z_mm", "spacing_x", "spacing_y", "spacing_z", "size_x", "size_y", "size_z",
    "png_h", "png_w", "png_spacing_x", "png_spacing_y",
    "left_modality", "left_source", "left_method", "left_lo", "left_hi",
    "right_modality", "right_source", "right_method", "right_lo", "right_hi",
    "hu_lo", "hu_hi",
]


def write_dataset_map(
    merged_output_root: str | Path,
    split_output_root: Optional[str | Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """Write dataset_map.csv + dataset_map.json next to the train/val/test folders.

    One row per paired PNG with everything needed later for patient-level metrics:
      file / split           the merged PNG name and the subset it was copied to
      patient_id, slice      subject and ORIGINAL 1-based axial index in the RAS volume
                             (blank slices skipped during merging appear as gaps)
      z_mm                   physical z position of that slice (origin + direction * index * spacing)
      spacing_*, size_*      source volume geometry (after RAS reorientation)
      png_*                  merged PNG size and the in-plane spacing after resizing
      left_/right_*          modality, source slice PNG, normalization method and the window
                             [lo, hi] that mapped that modality to PNG 0..255
      hu_lo, hu_hi           the CT window (if one side is CT): HU = hu_lo + PNG/255 * (hu_hi - hu_lo)
    The JSON adds a per-patient block (split, slice count, full normalization rules, geometry).
    """
    def log(msg: str) -> None:
        if progress:
            progress(msg)

    merged_output_root = Path(merged_output_root).expanduser().resolve()
    out_root = Path(split_output_root).expanduser().resolve() if split_output_root else merged_output_root

    with open(merged_output_root / "merge_log.json", "r", encoding="utf-8") as f:
        mlog = json.load(f)
    slice_root = Path(mlog["slice_root"])
    left_mod, right_mod = str(mlog["left_modality"]), str(mlog["right_modality"])
    png_h, png_w = [int(v) for v in mlog.get("resize_hw", [256, 256])]

    with open(slice_root / "slice_index_map.json", "r", encoding="utf-8") as f:
        smap = json.load(f)
    series = {(s["modality"].upper(), s["subject_id"]): s for s in smap["summary"]["series"]}

    # merged PNG -> which split folder it ended up in
    where: Dict[str, str] = {}
    if split_output_root:
        for subset in ("train", "val", "test"):
            d = out_root / subset
            if d.is_dir():
                for p in d.glob("*.png"):
                    if p.name in where:
                        raise RuntimeError(f"Dataset map: {p.name} found in two splits ({where[p.name]}, {subset})")
                    where[p.name] = subset

    rows: List[Dict[str, object]] = []
    patients: Dict[str, Dict[str, object]] = {}
    for rec in mlog["records"]:
        if rec.get("status") != "saved":
            continue
        out_name = rec["output_filename"]
        pid = subject_from_slice_filename(rec["input_filename"])
        k = int(Path(rec["input_filename"]).stem.rpartition("_")[2])        # 1-based axial index
        sl, sr = series.get((left_mod.upper(), pid)), series.get((right_mod.upper(), pid))
        if sl is None or sr is None:
            raise RuntimeError(f"Dataset map: no volume metadata for {pid} in {slice_root / 'slice_index_map.json'}")

        size, spacing = sl["size_xyz"], sl["spacing_xyz"]
        origin, direction = sl["origin_xyz"], sl["direction"]
        z_mm = float(origin[2]) + float(direction[8]) * (k - 1) * float(spacing[2])
        rl, rr = sl["normalization_rule"], sr["normalization_rule"]
        ct = rl if left_mod.upper() in CT_MODALITY_NAMES else (rr if right_mod.upper() in CT_MODALITY_NAMES else None)

        rows.append({
            "file": out_name,
            "split": where.get(out_name, ""),
            "patient_id": pid,
            "slice": k,
            "n_slices_volume": int(size[2]),
            "z_mm": round(z_mm, 4),
            "spacing_x": spacing[0], "spacing_y": spacing[1], "spacing_z": spacing[2],
            "size_x": size[0], "size_y": size[1], "size_z": size[2],
            "png_h": png_h, "png_w": png_w,
            "png_spacing_x": round(float(spacing[0]) * size[0] / png_w, 6),
            "png_spacing_y": round(float(spacing[1]) * size[1] / png_h, 6),
            "left_modality": left_mod, "left_source": Path(rec["path_a"]).name,
            "left_method": rl.get("method", ""), "left_lo": rl.get("clip_min", ""), "left_hi": rl.get("clip_max", ""),
            "right_modality": right_mod, "right_source": Path(rec["path_b"]).name,
            "right_method": rr.get("method", ""), "right_lo": rr.get("clip_min", ""), "right_hi": rr.get("clip_max", ""),
            "hu_lo": ct.get("clip_min", "") if ct else "", "hu_hi": ct.get("clip_max", "") if ct else "",
        })
        p = patients.setdefault(pid, {
            "split": where.get(out_name, ""), "n_png": 0,
            "volume": {"size_xyz": size, "spacing_xyz": spacing, "origin_xyz": origin, "direction": direction},
            left_mod: {"source_path": sl["source_path"], "normalization_rule": rl},
            right_mod: {"source_path": sr["source_path"], "normalization_rule": rr},
        })
        p["n_png"] += 1

    if split_output_root:
        unsplit = [r["file"] for r in rows if not r["split"]]
        if unsplit:
            raise RuntimeError(f"Dataset map: {len(unsplit)} merged PNGs are in no split folder, e.g. {unsplit[0]}")
        for pid, p in patients.items():
            splits = {r["split"] for r in rows if r["patient_id"] == pid}
            p["split"] = splits.pop() if len(splits) == 1 else "multiple (slice-level split)"

    rows.sort(key=lambda r: (str(r["split"]), natural_png_sort_key(Path(str(r["patient_id"]))), int(r["slice"])))
    with open(out_root / "dataset_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DATASET_MAP_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(out_root / "dataset_map.json", "w", encoding="utf-8") as f:
        json.dump({
            "left_modality": left_mod, "right_modality": right_mod,
            "png_hw": [png_h, png_w],
            "slice_root": str(slice_root), "merged_root": str(merged_output_root), "split_root": str(out_root),
            "columns": DATASET_MAP_COLUMNS,
            "patients": patients,
            "slices": rows,
        }, f, indent=2)

    log("")
    log(f"Dataset map written: {out_root / 'dataset_map.csv'} ({len(rows)} slices, {len(patients)} patients)")
    return {"rows": len(rows), "patients": len(patients), "csv": str(out_root / "dataset_map.csv")}