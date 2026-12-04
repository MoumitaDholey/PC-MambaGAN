"""NIfTI volume loader producing volumes in the same orientation convention
as the DICOM pipeline in dicom_loader.py.

Orientation reference
---------------------
The DICOM pipeline (load_scan + get_pixels_hu) yields a (z, y, x) volume:
  axis 0 (z): superior  → inferior      (np.flipud reversed the slice stack)
  axis 1 (y): anterior  → posterior     (DICOM column / row-index direction)
  axis 2 (x): patient-right → patient-left  (DICOM row / col-index direction)

NIfTI in canonical RAS+ (what nibabel.as_closest_canonical returns) is:
  axis 0 (X, RAS+): patient-left  → patient-right
  axis 1 (Y, RAS+): posterior     → anterior
  axis 2 (Z, RAS+): inferior      → superior

Conversion: transpose (X, Y, Z) → (Z, Y, X), then reverse all three axes.
After this, NIfTI data appears in exactly the same axis layout as a DICOM
series loaded through the pipeline above, so axial / sagittal / coronal slice
extraction, crosshair mapping, and volume rendering all work without
case-by-case branches in the rest of the code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import nibabel as nib


def load_nifti_volume(path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Load a NIfTI file and return ``(volume_zyx, spacing_zyx)``.

    ``volume_zyx`` matches the DICOM-pipeline orientation (see module docstring).
    ``spacing_zyx`` is mm-per-voxel along axes (z, y, x) in that order.

    Returns int16 if the source dtype is integer and values are integer-valued
    after rescaling; float32 otherwise. This mirrors the behavior of
    dicom_loader.get_pixels_hu so downstream display/3D code sees the same
    dtype assumptions for both formats.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'NIfTI file not found: {path}')

    img = nib.load(str(p))
    img_canonical = nib.as_closest_canonical(img)  # reorient affine to RAS+

    # get_fdata applies any scl_slope / scl_inter on the way out and always
    # returns float64 — perfect for PET-style scaled data, equivalent to the
    # RescaleSlope/RescaleIntercept handling we do for DICOM.
    data = np.asarray(img_canonical.get_fdata())

    # Some NIfTI files are 4D (time series, multi-volume). Take the first
    # volume; anything fancier should be split externally.
    if data.ndim == 4:
        data = data[..., 0]
    elif data.ndim != 3:
        raise ValueError(
            f'NIfTI volume has {data.ndim} dimensions; only 3D (or 4D first-volume) is supported.'
        )

    # RAS+ (X, Y, Z) → DICOM-pipeline (Z, Y, X)
    data = np.transpose(data, (2, 1, 0))
    # Then flip all three axes — see module docstring for the per-axis reasoning.
    data = np.ascontiguousarray(data[::-1, ::-1, ::-1])

    # Spacing in mm. header.get_zooms() returns (sx, sy, sz, ...) in the
    # canonical (now-reoriented) frame, so swap into (z, y, x) volume order.
    zooms = img_canonical.header.get_zooms()[:3]
    spacing_zyx = (float(zooms[2]), float(zooms[1]), float(zooms[0]))

    # Dtype choice mirrors get_pixels_hu in dicom_loader.py:
    #   - integer source AND values are integer-valued after rescaling → int16
    #   - everything else (PET, scaled MR, etc.) → float32
    raw_dtype = img.get_data_dtype()
    if np.issubdtype(raw_dtype, np.integer) and np.allclose(data, np.round(data), atol=1e-4):
        # Clip to int16 range to avoid overflow on unusual datasets.
        data = np.clip(data, np.iinfo(np.int16).min, np.iinfo(np.int16).max)
        return data.astype(np.int16), spacing_zyx
    return data.astype(np.float32), spacing_zyx


def guess_modality(volume: np.ndarray) -> str:
    """Best-effort modality guess from intensity range.

    NIfTI does not carry a Modality tag, so we infer one. Used to seed a
    confirmation dialog rather than as the final answer — the user gets to
    override before the series is registered. Returns one of 'CT', 'MR', 'PT'.
    """
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return 'MR'
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))

    # CT in HU: air ≈ -1000, water = 0, bone > +200. Strongly negative values
    # are essentially unique to CT — neither MR nor PET produce them.
    if vmin < -300:
        return 'CT'

    # PET activity / SUV is non-negative and typically peaks well below 100.
    # The low ceiling distinguishes PET from MR's wider range.
    if vmin >= 0 and vmax < 100:
        return 'PT'

    return 'MR'


def make_nifti_metadata(modality: str) -> list:
    """Build a SeriesData-compatible metadata list for a NIfTI source.

    NIfTI doesn't carry patient demographics or institution info, so the
    fields that DICOM populates from headers come back as em-dashes.
    Modality is whatever the user confirmed in the load dialog.
    """
    return [
        ('Patient Name', 'NIfTI volume'),
        ('Patient ID', '—'),
        ('Patient Age', '—'),
        ('Patient Sex', '—'),
        ('Date', '—'),
        ('Institution', '—'),
        ('Modality', modality),
        ('Manufacturer', '—'),
    ]
