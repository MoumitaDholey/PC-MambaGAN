from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import SimpleITK as sitk


DICOM_TAGS: Dict[str, str] = {
    "patient_id":              "0010|0020",
    "patient_name":            "0010|0010",
    "patient_sex":             "0010|0040",
    "patient_age":             "0010|1010",
    "patient_birth_date":      "0010|0030",
    "study_instance_uid":      "0020|000d",
    "series_instance_uid":     "0020|000e",
    "study_date":              "0008|0020",
    "study_time":              "0008|0030",
    "series_date":             "0008|0021",
    "series_time":             "0008|0031",
    "accession_number":        "0008|0050",
    "modality_from_header":    "0008|0060",
    "series_description":      "0008|103e",
    "study_description":       "0008|1030",
    "manufacturer":            "0008|0070",
    "manufacturer_model_name": "0008|1090",
    "institution_name":        "0008|0080",
    "station_name":            "0008|1010",
    "body_part_examined":      "0018|0015",
    "protocol_name":           "0018|1030",
    "image_type":              "0008|0008",
    "pixel_spacing":           "0028|0030",
    "slice_thickness":         "0018|0050",
    "spacing_between_slices":  "0018|0088",
    "rescale_intercept":       "0028|1052",
    "rescale_slope":           "0028|1053",
    "window_center":           "0028|1050",
    "window_width":            "0028|1051",
    "radiopharmaceutical":     "0054|0016",
}


def is_dicom_directory(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return bool(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path)))
    except Exception:
        return False


def is_dicom_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        image_io = reader.GetImageIO() or ""
        return image_io.lower().startswith("gdcm")
    except Exception:
        return False


def detect_input_format(path: str) -> str:
    """
    Inspect *path* and return a format string understood by the loaders.

    Format strings
    --------------
    "DICOM_DIR"     — directory containing a GDCM-readable DICOM series
    "DICOM_FILE"    — single DICOM file
    "NIFTI"         — .nii or .nii.gz
    "NRRD"          — .nrrd
    "METAIMAGE"     — .mha / .mhd
    "ANALYZE"       — .hdr / .img
    "GIPL"          — .gipl or .gipl.gz
    "SITK_READABLE" — any other format SimpleITK can open

    Raises
    ------
    FileNotFoundError  if the path does not exist.
    ValueError         if the file cannot be read by SimpleITK.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if is_dicom_directory(p):
        return "DICOM_DIR"

    if p.is_file():
        name_lower = p.name.lower()

        # NIfTI — check .nii.gz before .gz to avoid the GIPL branch below
        # accidentally catching .nii.gz files.
        if name_lower.endswith(".nii.gz"):
            return "NIFTI"
        suffix = p.suffix.lower()
        if suffix == ".nii":
            return "NIFTI"
        if suffix == ".nrrd":
            return "NRRD"
        if suffix in {".mha", ".mhd"}:
            return "METAIMAGE"
        if suffix in {".hdr", ".img"}:
            return "ANALYZE"

        # GIPL: only match if the full filename ends with .gipl or .gipl.gz
        # (do NOT match on suffix ".gz" alone — that would catch .nii.gz
        #  and other compressed formats not handled by the GIPL reader).
        if name_lower.endswith(".gipl") or name_lower.endswith(".gipl.gz"):
            return "GIPL"

        if is_dicom_file(p):
            return "DICOM_FILE"

        # Last resort: let SimpleITK figure it out.
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(p))
            reader.ReadImageInformation()
            return "SITK_READABLE"
        except Exception as exc:
            raise ValueError(
                f"Unsupported or unreadable medical image input: {path}"
            ) from exc

    raise ValueError(f"Unsupported input path: {path}")


def force_float32(image: sitk.Image) -> sitk.Image:
    if image.GetPixelID() != sitk.sitkFloat32:
        return sitk.Cast(image, sitk.sitkFloat32)
    return image


SUPPORTED_NIFTI_ORIENTATIONS = {"LPS", "RAS"}


def reorient_image(
    image: sitk.Image,
    orientation: str,
) -> Tuple[sitk.Image, str, str]:
    """
    Reorient *image* to any standard orientation code using
    sitk.DICOMOrientImageFilter.

    Parameters
    ----------
    orientation : str
        Target orientation code, e.g. ``"LPS"``, ``"RAS"``, ``"ASL"``.

    Returns
    -------
    (reoriented_image, original_orientation_code, output_orientation_code)

    For non-3-D images the image is returned unchanged and both codes
    are ``"UNKNOWN"``.
    """
    original_orientation   = "UNKNOWN"
    normalized_orientation = "UNKNOWN"
    if image.GetDimension() != 3:
        return image, original_orientation, normalized_orientation

    orienter = sitk.DICOMOrientImageFilter()
    try:
        original_orientation = orienter.GetOrientationFromDirectionCosines(
            image.GetDirection()
        )
    except Exception:
        pass

    orienter.SetDesiredCoordinateOrientation(orientation.upper())
    reoriented = orienter.Execute(image)

    try:
        normalized_orientation = orienter.GetOrientationFromDirectionCosines(
            reoriented.GetDirection()
        )
    except Exception:
        pass

    return reoriented, original_orientation, normalized_orientation


def reorient_to_lps(image: sitk.Image) -> Tuple[sitk.Image, str, str]:
    """Reorient *image* to LPS.  Thin wrapper around reorient_image."""
    return reorient_image(image, "LPS")


def image_geometry_dict(image: sitk.Image) -> Dict[str, Any]:
    """Return a JSON-serialisable dict describing the image's voxel grid."""
    return {
        "size":                    tuple(int(v)   for v in image.GetSize()),
        "spacing":                 tuple(float(v) for v in image.GetSpacing()),
        "origin":                  tuple(float(v) for v in image.GetOrigin()),
        "direction":               tuple(float(v) for v in image.GetDirection()),
        "dimension":               int(image.GetDimension()),
        "pixel_id":                int(image.GetPixelID()),
        "pixel_id_type_as_string": image.GetPixelIDTypeAsString(),
    }


def json_safe(obj: Any) -> Any:
    """Recursively convert *obj* to a JSON-serialisable type."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def update_metadata_geometry(
    meta: Dict[str, Any],
    image: sitk.Image,
    step: str,
) -> Dict[str, Any]:
    """
    Return a deep copy of *meta* with the current image geometry recorded
    and *step* appended to the processing history.
    """
    updated = deepcopy(meta)
    updated["current_geometry"] = image_geometry_dict(image)
    updated.setdefault("processing_history", []).append(step)
    updated["physical_coordinate_system"] = "LPS"
    return updated


def mat_vec_mul(
    direction: Sequence[float],
    vector: Sequence[float],
) -> Tuple[float, float, float]:
    """Multiply a flattened 3×3 row-major matrix by a 3-vector."""
    return (
        direction[0] * vector[0] + direction[1] * vector[1] + direction[2] * vector[2],
        direction[3] * vector[0] + direction[4] * vector[1] + direction[5] * vector[2],
        direction[6] * vector[0] + direction[7] * vector[1] + direction[8] * vector[2],
    )


def compute_center_physical_point(
    image: sitk.Image,
) -> Tuple[float, float, float]:
    """Return the physical-space coordinate of the image's centre voxel."""
    size         = image.GetSize()
    center_index = [0.5 * (float(s) - 1.0) for s in size]
    center_point = image.TransformContinuousIndexToPhysicalPoint(center_index)
    return tuple(float(v) for v in center_point)
