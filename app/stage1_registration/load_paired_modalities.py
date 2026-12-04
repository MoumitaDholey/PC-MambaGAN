from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import SimpleITK as sitk

from image_common import (
    DICOM_TAGS,
    detect_input_format,
    force_float32,
    image_geometry_dict,
    reorient_to_lps,
)


def _read_dicom_directory(
    path: str,
) -> Tuple[sitk.Image, Dict[str, Optional[str]], Dict[str, str]]:
    directory  = Path(path)
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory))
    if not series_ids:
        raise ValueError(f"No DICOM series found in directory: {path}")

    series_id  = series_ids[0]
    file_names = list(
        sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series_id)
    )
    if not file_names:
        raise ValueError(
            f"No DICOM files found for first series in directory: {path}"
        )

    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    reader.SetFileNames(file_names)
    image = reader.Execute()

    raw_metadata: Dict[str, str]          = {}
    meta_subset: Dict[str, Optional[str]] = {k: None for k in DICOM_TAGS}
    try:
        for key in reader.GetMetaDataKeys(0):
            raw_metadata[key.lower()] = reader.GetMetaData(0, key)
        for field_name, tag in DICOM_TAGS.items():
            if reader.HasMetaDataKey(0, tag):
                meta_subset[field_name] = reader.GetMetaData(0, tag)
    except Exception:
        pass

    return image, meta_subset, raw_metadata


def _read_single_file(
    path: str,
) -> Tuple[sitk.Image, Dict[str, Optional[str]], Dict[str, str]]:
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()

    image_io                               = reader.GetImageIO() or ""
    raw_metadata: Dict[str, str]          = {}
    meta_subset: Dict[str, Optional[str]] = {k: None for k in DICOM_TAGS}

    try:
        for key in reader.GetMetaDataKeys():
            raw_metadata[key.lower()] = reader.GetMetaData(key)
        if image_io.lower().startswith("gdcm"):
            for field_name, tag in DICOM_TAGS.items():
                if reader.HasMetaDataKey(tag):
                    meta_subset[field_name] = reader.GetMetaData(tag)
    except Exception:
        pass

    image = reader.Execute()
    return image, meta_subset, raw_metadata


def _extract_metadata(
    image_before_lps: sitk.Image,
    image_after_lps: sitk.Image,
    role: str,                          # "fixed" or "moving"
    declared_modality: str,
    input_path: str,
    input_format: str,
    dicom_meta: Dict[str, Optional[str]],
    raw_metadata: Dict[str, str],
    original_orientation: str,
    normalized_orientation: str,
) -> Dict[str, Any]:
    return {
        "role":                    role,           # "fixed" | "moving"
        "declared_modality":       str(declared_modality).upper(),
        "input_path":              str(input_path),
        "input_format":            input_format,
        "physical_coordinate_system": "LPS",
        "original_orientation":    original_orientation,
        "normalized_orientation":  normalized_orientation,
        "geometry_before_lps":     image_geometry_dict(image_before_lps),
        "geometry_after_lps":      image_geometry_dict(image_after_lps),
        "patient_id":              dicom_meta.get("patient_id"),
        "patient_name":            dicom_meta.get("patient_name"),
        "patient_sex":             dicom_meta.get("patient_sex"),
        "patient_age":             dicom_meta.get("patient_age"),
        "patient_birth_date":      dicom_meta.get("patient_birth_date"),
        "study_instance_uid":      dicom_meta.get("study_instance_uid"),
        "series_instance_uid":     dicom_meta.get("series_instance_uid"),
        "study_date":              dicom_meta.get("study_date"),
        "study_time":              dicom_meta.get("study_time"),
        "series_date":             dicom_meta.get("series_date"),
        "series_time":             dicom_meta.get("series_time"),
        "accession_number":        dicom_meta.get("accession_number"),
        "modality_from_header":    dicom_meta.get("modality_from_header"),
        "series_description":      dicom_meta.get("series_description"),
        "study_description":       dicom_meta.get("study_description"),
        "manufacturer":            dicom_meta.get("manufacturer"),
        "manufacturer_model_name": dicom_meta.get("manufacturer_model_name"),
        "institution_name":        dicom_meta.get("institution_name"),
        "station_name":            dicom_meta.get("station_name"),
        "body_part_examined":      dicom_meta.get("body_part_examined"),
        "protocol_name":           dicom_meta.get("protocol_name"),
        "image_type":              dicom_meta.get("image_type"),
        "pixel_spacing":           dicom_meta.get("pixel_spacing"),
        "slice_thickness":         dicom_meta.get("slice_thickness"),
        "spacing_between_slices":  dicom_meta.get("spacing_between_slices"),
        "rescale_intercept":       dicom_meta.get("rescale_intercept"),
        "rescale_slope":           dicom_meta.get("rescale_slope"),
        "window_center":           dicom_meta.get("window_center"),
        "window_width":            dicom_meta.get("window_width"),
        "radiopharmaceutical":     dicom_meta.get("radiopharmaceutical"),
        "raw_metadata":            raw_metadata,
        "processing_history": [
            "Loaded with SimpleITK",
            "Cast to Float32",
            "Reoriented to LPS",
        ],
    }


def _load_single_image(
    path: str,
    modality: str,
    role: str,
) -> Tuple[sitk.Image, Dict[str, Any]]:
    """Load one image, cast to float32, reorient to LPS, build metadata."""
    input_format = detect_input_format(path)
    if input_format == "DICOM_DIR":
        image, dicom_meta, raw_meta = _read_dicom_directory(path)
    else:
        image, dicom_meta, raw_meta = _read_single_file(path)

    image = force_float32(image)
    image_lps, original_orientation, normalized_orientation = reorient_to_lps(image)
    meta = _extract_metadata(
        image_before_lps       = image,
        image_after_lps        = image_lps,
        role                   = role,
        declared_modality      = modality,
        input_path             = path,
        input_format           = input_format,
        dicom_meta             = dicom_meta,
        raw_metadata           = raw_meta,
        original_orientation   = original_orientation,
        normalized_orientation = normalized_orientation,
    )
    return image_lps, meta


def load_paired_modalities(
    path_fixed: str,
    modality_fixed: str,
    path_moving: str,
    modality_moving: str,
) -> Tuple[sitk.Image, sitk.Image, Dict[str, Any], Dict[str, Any]]:
    """
    Load a fixed/moving image pair, cast both to float32, and reorient
    both to LPS.

    The fixed image (modality_fixed, e.g. "CT") is the registration
    reference.  The moving image (modality_moving, e.g. "PET") will be
    warped onto the fixed grid during registration.

    LPS orientation is enforced here so that all downstream steps
    (ANTs registration, SimpleITK resampling) operate in a single
    consistent coordinate system.

    Parameters
    ----------
    path_fixed : str
        File or directory path to the fixed image.
    modality_fixed : str
        Label for the fixed modality, e.g. "CT" or "MRI".
    path_moving : str
        File or directory path to the moving image.
    modality_moving : str
        Label for the moving modality, e.g. "PET".

    Returns
    -------
    Tuple[sitk.Image, sitk.Image, Dict[str, Any], Dict[str, Any]]
        (fixed_image, moving_image, fixed_meta, moving_meta)
    """
    fixed_image, fixed_meta   = _load_single_image(path_fixed,  modality_fixed,  role="fixed")
    moving_image, moving_meta = _load_single_image(path_moving, modality_moving, role="moving")
    return fixed_image, moving_image, fixed_meta, moving_meta


if __name__ == "__main__":
    raise SystemExit(
        "Import and call load_paired_modalities(...) from another script."
    )
