"""
subject_crawler.py
==================
Discover paired subjects across two modality folders inside an input
directory.

Expected layout
---------------
    input_dir/
        <modality_fixed>/
            <subject_id_1>/     (DICOM series, or a .nii/.nii.gz/.nrrd file)
            <subject_id_2>/
            ...
        <modality_moving>/
            <subject_id_1>/
            <subject_id_2>/
            ...

A "paired" subject is one whose subject_id folder exists under BOTH
modality directories AND contains a readable image in each.

Public API
----------
    list_modality_subdirs(input_dir)    -> List[str]
    discover_subject_pairs(input_dir, modality_fixed, modality_moving)
                                        -> CrawlResult
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import SimpleITK as sitk

from image_common import (
    detect_input_format,
    is_dicom_directory,
)


@contextmanager
def _suppressed_itk_warnings() -> Iterator[None]:
    """
    Temporarily silence ITK/GDCM C++ warnings during directory probing.

    GDCM prints "No Series were found" to stderr for every non-DICOM
    folder we probe.  That noise clutters the GUI log during a scan of
    hundreds of subjects without adding any information Python-side, so
    we flip the ITK global warning display off for the duration of the
    crawl.
    """
    try:
        sitk.ProcessObject.GlobalWarningDisplayOff()
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            sitk.ProcessObject.GlobalWarningDisplayOn()
        except Exception:
            pass

# Priority order when a subject folder contains multiple files.
# Prefer compressed NIfTI, then uncompressed, then NRRD, then other formats.
_FILE_PRIORITY: Tuple[str, ...] = (
    ".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".gipl.gz", ".gipl",
    ".hdr", ".img",
)

# Recognised multi-part extensions that must be stripped as a unit when
# deriving a subject_id from a filename (e.g. "patient_001.nii.gz" ->
# "patient_001", not "patient_001.nii").
_COMPOUND_EXTENSIONS: Tuple[str, ...] = (".nii.gz", ".gipl.gz")


def _strip_image_extension(filename: str) -> str:
    """
    Return *filename* with its medical-image extension removed.

    Handles compound suffixes like ``.nii.gz`` and ``.gipl.gz`` as a unit,
    then falls back to the single-suffix case for ``.nii``, ``.nrrd``,
    ``.mha``, ``.mhd``, ``.hdr``, ``.img``, ``.gipl``.
    """
    lower = filename.lower()
    for compound in _COMPOUND_EXTENSIONS:
        if lower.endswith(compound):
            return filename[: -len(compound)]
    p = Path(filename)
    if p.suffix.lower() in {".nii", ".nrrd", ".mha", ".mhd",
                            ".hdr", ".img", ".gipl"}:
        return p.stem
    return filename


@dataclass
class SubjectPair:
    """One paired subject ready to be processed."""
    subject_id:     str
    fixed_path:     str
    moving_path:    str
    fixed_format:   str
    moving_format:  str
    warnings:       List[str] = field(default_factory=list)


@dataclass
class CrawlResult:
    """Outcome of scanning an input directory for paired subjects."""
    pairs:               List[SubjectPair] = field(default_factory=list)
    unpaired_fixed:      List[str]         = field(default_factory=list)
    unpaired_moving:     List[str]         = field(default_factory=list)
    unreadable_subjects: List[str]         = field(default_factory=list)
    warnings:            List[str]         = field(default_factory=list)

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)


# =============================================================================
# Helpers
# =============================================================================

def list_modality_subdirs(input_dir: str) -> List[str]:
    """
    Return the immediate subdirectory names of *input_dir*, sorted.

    Used by the GUI to populate the fixed / moving modality dropdowns
    based on what actually exists on disk (avoids typos).
    """
    root = Path(input_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def _find_image_in_subject_dir(subject_dir: Path) -> Optional[Tuple[str, str]]:
    """
    Given a subject directory, locate the imaging data inside it.

    Strategy
    --------
    1. If the directory itself is a DICOM series, use it.
    2. Otherwise look for a single image file using _FILE_PRIORITY ordering.
    3. If nothing at the top level, look one level deeper (covers layouts
       where dicoms are in subject_dir/<series_name>/*.dcm).

    Returns
    -------
    (path_str, format_str) or None if no readable image was found.
    """
    if not subject_dir.is_dir():
        return None

    # Rule 1: subject dir IS a DICOM series.
    try:
        if is_dicom_directory(subject_dir):
            return str(subject_dir), "DICOM_DIR"
    except Exception:
        pass

    # Rule 2: single-file medical image at the top level.
    for ext in _FILE_PRIORITY:
        matches = sorted(subject_dir.glob(f"*{ext}"))
        if matches:
            chosen = matches[0]
            try:
                fmt = detect_input_format(str(chosen))
            except Exception:
                continue
            return str(chosen), fmt

    # Rule 3: one level deeper (common for DICOM layouts).
    for child in sorted(subject_dir.iterdir()):
        if not child.is_dir():
            continue
        try:
            if is_dicom_directory(child):
                return str(child), "DICOM_DIR"
        except Exception:
            continue
        for ext in _FILE_PRIORITY:
            matches = sorted(child.glob(f"*{ext}"))
            if matches:
                chosen = matches[0]
                try:
                    fmt = detect_input_format(str(chosen))
                except Exception:
                    continue
                return str(chosen), fmt

    return None


# =============================================================================
# Public crawler
# =============================================================================

def _build_modality_subject_map(modality_root: Path) -> Dict[str, Path]:
    """
    Scan *modality_root* one level deep and return a map
    ``subject_id -> path``.

    Two layouts are supported for each entry inside the modality folder:

    1. **Folder** — entry is a directory named after the subject; its
       contents are resolved later by :func:`_find_image_in_subject_dir`
       (DICOM series, single NIfTI/NRRD/MetaImage/Analyze/GIPL, or a
       one-level-deeper DICOM directory).
    2. **File** — entry is a medical-image file directly. The subject
       ID is the filename with the image extension stripped
       (``patient_001.nii.gz`` -> ``patient_001``).

    If the same subject ID appears as both a folder and a file (rare but
    possible), the folder wins, matching the usual DICOM-series layout.
    """
    subjects: Dict[str, Path] = {}
    if not modality_root.is_dir():
        return subjects

    # First pass: files.  Second pass: folders (which then override
    # any file entry with the same subject_id — folders are more
    # specific, e.g. DICOM series).
    files_first: Dict[str, Path] = {}
    for entry in modality_root.iterdir():
        if entry.is_file():
            name_lower = entry.name.lower()
            # Only accept files whose extension is a recognised medical
            # image format.  Anything else (README, thumbs.db, ...) is
            # ignored.
            if any(name_lower.endswith(ext) for ext in _FILE_PRIORITY):
                sid = _strip_image_extension(entry.name)
                files_first.setdefault(sid, entry)
    subjects.update(files_first)

    for entry in modality_root.iterdir():
        if entry.is_dir():
            subjects[entry.name] = entry

    return subjects


def discover_subject_pairs(
    input_dir:       str,
    modality_fixed:  str,
    modality_moving: str,
) -> CrawlResult:
    """
    Find subjects that exist under BOTH modality folders and have a
    readable image in each.

    Expected layout (each entry under a modality folder may be EITHER
    a subject folder OR a medical-image file)::

        input_dir/
            <modality_fixed>/
                <subject_id>/          # folder: DICOM series or image file inside
                <subject_id>.nii.gz    # file:   subject_id is the stem
                ...
            <modality_moving>/
                <subject_id>/
                <subject_id>.nii.gz
                ...

    A subject can appear as a folder in one modality and as a file in
    the other; it is the subject ID that must match.

    Raises
    ------
    FileNotFoundError
        If input_dir, or either modality subdirectory, does not exist.
    ValueError
        If modality_fixed == modality_moving.
    """
    if not modality_fixed or not modality_moving:
        raise ValueError("Both modality_fixed and modality_moving are required.")
    if modality_fixed == modality_moving:
        raise ValueError(
            "Fixed and moving modalities must be different "
            f"(both were '{modality_fixed}')."
        )

    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    fixed_root  = root / modality_fixed
    moving_root = root / modality_moving

    if not fixed_root.is_dir():
        raise FileNotFoundError(
            f"Fixed modality folder not found: {fixed_root}"
        )
    if not moving_root.is_dir():
        raise FileNotFoundError(
            f"Moving modality folder not found: {moving_root}"
        )

    fixed_subjects  = _build_modality_subject_map(fixed_root)
    moving_subjects = _build_modality_subject_map(moving_root)

    common_ids      = sorted(set(fixed_subjects) & set(moving_subjects))
    only_fixed_ids  = sorted(set(fixed_subjects) - set(moving_subjects))
    only_moving_ids = sorted(set(moving_subjects) - set(fixed_subjects))

    result = CrawlResult(
        unpaired_fixed  = only_fixed_ids,
        unpaired_moving = only_moving_ids,
    )

    if not common_ids:
        result.warnings.append(
            "No subject IDs are common to both modality folders."
        )
        return result

    with _suppressed_itk_warnings():
        for sid in common_ids:
            fx_info = _resolve_subject_entry(fixed_subjects[sid])
            mv_info = _resolve_subject_entry(moving_subjects[sid])

            if fx_info is None or mv_info is None:
                msg_parts = []
                if fx_info is None:
                    msg_parts.append(f"no image in {modality_fixed} entry")
                if mv_info is None:
                    msg_parts.append(f"no image in {modality_moving} entry")
                result.unreadable_subjects.append(
                    f"{sid}: {'; '.join(msg_parts)}"
                )
                continue

            fx_path, fx_fmt = fx_info
            mv_path, mv_fmt = mv_info
            result.pairs.append(SubjectPair(
                subject_id     = sid,
                fixed_path     = fx_path,
                moving_path    = mv_path,
                fixed_format   = fx_fmt,
                moving_format  = mv_fmt,
            ))

    return result


def _resolve_subject_entry(entry: Path) -> Optional[Tuple[str, str]]:
    """
    Given a subject entry (directory OR file), return the
    ``(path, format)`` tuple the pipeline should use.
    """
    if entry.is_dir():
        return _find_image_in_subject_dir(entry)
    if entry.is_file():
        try:
            fmt = detect_input_format(str(entry))
        except Exception:
            return None
        return str(entry), fmt
    return None


if __name__ == "__main__":
    raise SystemExit(
        "Import and call discover_subject_pairs(...) from another script."
    )
