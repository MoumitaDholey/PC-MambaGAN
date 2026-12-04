from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pydicom


def _iter_dicom_files(path: str | os.PathLike[str]) -> list[str]:
    base = Path(path)
    skip_names = {'DICOMDIR', '.DS_Store', 'Thumbs.db', 'desktop.ini'}
    files = []
    for entry in sorted(base.rglob('*')):
        if not entry.is_file():
            continue
        name = entry.name
        if name in skip_names or name.startswith('.'):
            continue
        files.append(str(entry))
    return files


def _safe_getattr(ds, name, default='Unknown'):
    try:
        value = getattr(ds, name)
        if value in (None, ''):
            return default
        return str(value)
    except Exception:
        return default


def load_dcm_info(path, private):
    files = _iter_dicom_files(path)
    if not files:
        raise FileNotFoundError(f'No DICOM files found in {path}')

    slice_for_info = pydicom.dcmread(files[0], force=True, stop_before_pixels=True)

    if private:
        info = [
            ('Patient Name', 'Private'),
            ('Patient ID', 'Private'),
            ('Patient Age', 'Private'),
            ('Patient Sex', 'Private'),
            ('Date', 'Private'),
            ('Institution', 'Private'),
            ('Modality', 'Private'),
            ('Manufacturer', 'Private'),
        ]
    else:
        info = [
            ('Patient Name', _safe_getattr(slice_for_info, 'PatientName', 'Anonymous')),
            ('Patient ID', _safe_getattr(slice_for_info, 'PatientID')),
            ('Patient Age', _safe_getattr(slice_for_info, 'PatientAge')),
            ('Patient Sex', _safe_getattr(slice_for_info, 'PatientSex')),
            ('Date', _safe_getattr(slice_for_info, 'InstanceCreationDate', _safe_getattr(slice_for_info, 'StudyDate'))),
            ('Institution', _safe_getattr(slice_for_info, 'InstitutionName')),
            ('Modality', _safe_getattr(slice_for_info, 'Modality')),
            ('Manufacturer', _safe_getattr(slice_for_info, 'Manufacturer')),
        ]
    return info


def load_scan(path):
    files = _iter_dicom_files(path)
    if not files:
        raise FileNotFoundError(f'No DICOM files found in {path}')

    slices = []
    for file in files:
        try:
            ds = pydicom.dcmread(file, force=True)
            if hasattr(ds, 'PixelData'):
                slices.append(ds)
        except Exception:
            continue

    if not slices:
        raise ValueError(f'No readable DICOM image slices found in {path}')

    def sort_key(ds):
        if hasattr(ds, 'ImagePositionPatient') and len(ds.ImagePositionPatient) >= 3:
            return float(ds.ImagePositionPatient[2])
        if hasattr(ds, 'SliceLocation'):
            return float(ds.SliceLocation)
        if hasattr(ds, 'InstanceNumber'):
            return int(ds.InstanceNumber)
        return 0

    slices.sort(key=sort_key)

    if len(slices) > 1:
        try:
            slice_thickness = abs(float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2]))
        except Exception:
            try:
                slice_thickness = abs(float(slices[1].SliceLocation) - float(slices[0].SliceLocation))
            except Exception:
                slice_thickness = float(getattr(slices[0], 'SliceThickness', 1.0))
    else:
        slice_thickness = float(getattr(slices[0], 'SliceThickness', 1.0))

    for s in slices:
        s.SliceThickness = slice_thickness

    return slices


def get_spacing(scans):
    if not scans:
        return (1.0, 1.0, 1.0)
    first = scans[0]
    try:
        z = float(getattr(first, 'SliceThickness', 1.0))
    except Exception:
        z = 1.0
    try:
        y, x = [float(v) for v in first.PixelSpacing]
    except Exception:
        y, x = 1.0, 1.0
    return z, y, x


def get_pixels_hu(scans):
    image = np.flipud(np.stack([s.pixel_array for s in scans]))
    image = image.astype(np.float64)
    image[image == -2000] = 0

    intercept = float(getattr(scans[0], 'RescaleIntercept', 0.0))
    slope = float(getattr(scans[0], 'RescaleSlope', 1.0))

    # Apply slope/intercept in float to preserve PET precision (slope can be << 1).
    if slope != 1.0:
        image = slope * image
    image = image + intercept

    # Free per-slice raw pixel data once we have the stacked volume.
    # Saves ~250MB on a 500-slice CT and is harmless because metadata
    # accessors (spacing, modality, etc.) only use header attributes.
    for s in scans:
        try:
            del s.PixelData
        except (AttributeError, KeyError):
            pass
        if hasattr(s, '_pixel_array'):
            try:
                s._pixel_array = None
            except Exception:
                pass

    # CT-like data (unit slope, integer intercept) fits losslessly in int16.
    # PET / scaled data must stay in float to preserve the RescaleSlope conversion.
    if slope == 1.0 and float(intercept).is_integer():
        return image.astype(np.int16)
    return image.astype(np.float32)


