"""
registration_similarity.py
==========================
Similarity-check helpers, geometry utilities, and SimpleITK <-> ANTsPy
image conversions.

Public API
----------
    sitk_to_ants(image)  -> ants.ANTsImage
    ants_to_sitk(image)  -> sitk.Image

    check_registration_status(
        mod1_data, mod2_data,
        mi_threshold       = None,
        cc_threshold       = None,
        alignment_check    = "physical_space",   # "geometry" | "physical_space"
        geometry_tolerance = 1e-4,
    ) -> dict

Similarity sign convention
--------------------------
ANTs returns MI and CC as **distance** values (lower = more similar;
e.g. identical images -> Correlation = -1).  All public-facing metrics in
this module are **negated** so that *higher = more similar*, matching the
intuitive interpretation used by the rest of the pipeline.

Raw (un-negated) values are available under the ``*_raw`` keys in every
metrics dict for debugging.

Conversion note
---------------
sitk_to_ants / ants_to_sitk are called **once** inside
check_registration_status.  The resulting ANTsImages are stored in the
returned dict under ``fixed_ants`` and ``moving_ants`` so that downstream
callers (e.g. register_ants.register_paired_modalities) can reuse them
without paying a second numpy transpose + array copy.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import ants
import numpy as np
import SimpleITK as sitk

from image_common import image_geometry_dict

logger = logging.getLogger("registration.similarity")

# ---------------------------------------------------------------------------
# Valid alignment-check modes
# ---------------------------------------------------------------------------
_VALID_ALIGNMENT_CHECKS: set[str] = {"geometry", "physical_space"}


# =============================================================================
# SimpleITK <-> ANTsPy conversions
# =============================================================================

def sitk_to_ants(image: sitk.Image) -> ants.ANTsImage:
    """
    Convert a SimpleITK image to an ANTsImage, preserving all spatial
    metadata (spacing, origin, direction).

    Axis convention
    ---------------
    SimpleITK stores voxel data as a numpy array in (Z, Y, X) order.
    ANTsPy expects (X, Y, Z).  The transpose is applied here so that
    physical-space coordinates are correctly preserved after the round-trip.
    """
    image = sitk.Cast(image, sitk.sitkFloat32)
    array_zyx = sitk.GetArrayFromImage(image)
    array_xyz = np.transpose(np.asarray(array_zyx, dtype=np.float32), (2, 1, 0))
    direction = np.array(image.GetDirection(), dtype=float).reshape(
        image.GetDimension(), image.GetDimension()
    )
    return ants.from_numpy(
        data           = array_xyz,
        spacing        = tuple(float(v) for v in image.GetSpacing()),
        origin         = tuple(float(v) for v in image.GetOrigin()),
        direction      = direction,
        has_components = False,
        is_rgb         = False,
    )


def ants_to_sitk(image: ants.ANTsImage) -> sitk.Image:
    """
    Convert an ANTsImage to a SimpleITK image, preserving all spatial
    metadata (spacing, origin, direction).

    Only 3-D scalar images are supported.
    """
    array_xyz = image.numpy().astype(np.float32, copy=False)
    if array_xyz.ndim != 3:
        raise ValueError(
            f"Only 3-D scalar images are supported; got ndim={array_xyz.ndim}"
        )
    array_zyx = np.transpose(array_xyz, (2, 1, 0))
    sitk_image = sitk.GetImageFromArray(array_zyx, isVector=False)
    sitk_image.SetSpacing(tuple(float(v) for v in image.spacing))
    sitk_image.SetOrigin(tuple(float(v) for v in image.origin))
    sitk_image.SetDirection(
        tuple(float(v) for v in np.asarray(image.direction).reshape(-1))
    )
    return sitk.Cast(sitk_image, sitk.sitkFloat32)


# =============================================================================
# Geometry consistency check
# =============================================================================

def _geometry_consistent(
    img1: sitk.Image,
    img2: sitk.Image,
    tolerance: float = 1e-4,
) -> Tuple[bool, List[str]]:
    """
    Return (is_consistent, list_of_mismatches) after comparing the voxel
    grids of two SimpleITK images (dimension, size, spacing, origin,
    direction) within *tolerance*.
    """
    mismatches: List[str] = []

    if img1.GetDimension() != img2.GetDimension():
        mismatches.append(
            f"dimension: {img1.GetDimension()} != {img2.GetDimension()}"
        )
        return False, mismatches

    if img1.GetSize() != img2.GetSize():
        mismatches.append(f"size: {img1.GetSize()} != {img2.GetSize()}")

    def _close(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
        return all(abs(x - y) <= tolerance for x, y in zip(a, b))

    sp1, sp2 = tuple(img1.GetSpacing()), tuple(img2.GetSpacing())
    if not _close(sp1, sp2):
        mismatches.append(f"spacing: {sp1} != {sp2}  (tol={tolerance})")

    or1, or2 = tuple(img1.GetOrigin()), tuple(img2.GetOrigin())
    if not _close(or1, or2):
        mismatches.append(f"origin: {or1} != {or2}  (tol={tolerance})")

    dir1, dir2 = tuple(img1.GetDirection()), tuple(img2.GetDirection())
    if not _close(dir1, dir2):
        mismatches.append(f"direction: {dir1} != {dir2}  (tol={tolerance})")

    return (len(mismatches) == 0), mismatches


# =============================================================================
# Similarity metrics  (sign-normalised: higher = more similar)
# =============================================================================

def _compute_similarity_metrics(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    require_same_grid: bool = True,
) -> Dict[str, Optional[float]]:
    """
    Compute MI and CC between two ANTsImages.

    Both images must already be ANTsImages (no sitk conversion here).
    If *require_same_grid* is True and the images are not in the same
    physical space, all metrics are returned as None.

    Returns
    -------
    dict with keys:
        mutual_information      (negated: higher = more similar)
        mutual_information_raw  (original ANTs distance value)
        cross_correlation       (negated: higher = more similar; range approx [-1, 1])
        cross_correlation_raw
    """
    out: Dict[str, Optional[float]] = {
        "mutual_information":     None,
        "mutual_information_raw": None,
        "cross_correlation":      None,
        "cross_correlation_raw":  None,
    }

    if require_same_grid:
        try:
            same_space = bool(
                ants.image_physical_space_consistency(fixed, moving, tolerance=1e-4)
            )
        except Exception as exc:
            logger.debug("physical_space_consistency check failed: %s", exc)
            same_space = False
        if not same_space:
            logger.debug("Images not in same physical space; MI/CC skipped.")
            return out

    try:
        raw_mi = float(ants.image_mutual_information(fixed, moving))
        out["mutual_information_raw"] = raw_mi
        out["mutual_information"]     = -raw_mi
    except Exception as exc:
        logger.debug("image_mutual_information failed: %s", exc)

    try:
        raw_cc = float(
            ants.image_similarity(fixed, moving, metric_type="Correlation")
        )
        out["cross_correlation_raw"] = raw_cc
        out["cross_correlation"]     = -raw_cc
    except Exception as exc:
        logger.debug("image_similarity(Correlation) failed: %s", exc)

    return out


def _metrics_on_common_grid(
    fixed_ants: ants.ANTsImage,
    moving_ants: ants.ANTsImage,
) -> Dict[str, Optional[float]]:
    """
    Compute similarity metrics even when *moving* lives on a different
    voxel grid than *fixed*.

    Both arguments are ANTsImages -- the sitk->ants conversion has already
    been performed once by the caller (check_registration_status).

    Strategy: if the images already share a physical space, compute
    directly.  Otherwise, resample *moving* onto *fixed*'s grid with an
    identity transform (no registration) and then compute.  This is used
    only for diagnostic scoring -- it does not affect registration inputs.
    """
    # Fast-path: already on the same grid.
    try:
        if ants.image_physical_space_consistency(
            fixed_ants, moving_ants, tolerance=1e-4
        ):
            return _compute_similarity_metrics(
                fixed_ants, moving_ants, require_same_grid=False
            )
    except Exception:
        pass

    # General path: resample moving onto fixed's grid with identity transform.
    try:
        moving_on_fixed = ants.resample_image_to_target(
            image       = moving_ants,
            target      = fixed_ants,
            interp_type = "linear",
        )
        return _compute_similarity_metrics(
            fixed_ants, moving_on_fixed, require_same_grid=False
        )
    except Exception as exc:
        logger.debug("Cross-grid metric computation failed: %s", exc)
        return {
            "mutual_information":     None,
            "mutual_information_raw": None,
            "cross_correlation":      None,
            "cross_correlation_raw":  None,
        }


# =============================================================================
# Public alignment-check function
# =============================================================================

def check_registration_status(
    mod1_data: sitk.Image,
    mod2_data: sitk.Image,
    mi_threshold: Optional[float] = None,
    cc_threshold: Optional[float] = None,
    alignment_check: str          = "physical_space",
    geometry_tolerance: float     = 1e-4,
) -> Dict[str, Any]:
    """
    Check whether two images are already aligned, by geometry, by
    similarity metrics, or both.

    The sitk->ants conversion is performed **once** here.  The resulting
    ``fixed_ants`` and ``moving_ants`` are included in the returned dict
    so that downstream callers (register_ants.register_paired_modalities) can
    reuse them without a second conversion.

    Parameters
    ----------
    mod1_data, mod2_data : sitk.Image
        Fixed and moving images (mod1 is treated as fixed).
    mi_threshold : float | None
        Minimum MI (normalised: higher = more similar).
        Typical: 0.3 (loose) to 0.8 (strict).
    cc_threshold : float | None
        Minimum CC (normalised; range approx [-1, 1]).
        Typical: 0.5 (loose) to 0.95 (strict).
    alignment_check : "geometry" | "physical_space"
        "geometry"       -- images must share the same voxel grid AND any
                            given metric thresholds must pass.  Very strict.
        "physical_space" -- only metric thresholds matter.  Falls back to
                            geometry consistency if no thresholds are given.
    geometry_tolerance : float
        Per-element tolerance for spacing / origin / direction comparisons.

    Returns
    -------
    dict with keys
        geometry_consistent       : bool
        geometry_mismatches       : List[str]
        metrics                   : dict  (MI, CC, and raw counterparts)
        likely_already_registered : bool
        alignment_check           : str
        mi_threshold              : float | None
        cc_threshold              : float | None
        mi_passes                 : bool | None
        cc_passes                 : bool | None
        fixed_geometry            : dict
        moving_geometry           : dict
        fixed_ants                : ants.ANTsImage  -- reuse in register_ants
        moving_ants               : ants.ANTsImage  -- reuse in register_ants
    """
    if alignment_check not in _VALID_ALIGNMENT_CHECKS:
        raise ValueError(
            f"alignment_check must be one of {_VALID_ALIGNMENT_CHECKS}; "
            f"got '{alignment_check}'"
        )

    fixed  = sitk.Cast(mod1_data, sitk.sitkFloat32)
    moving = sitk.Cast(mod2_data, sitk.sitkFloat32)

    # --- Convert sitk -> ants ONCE.  These objects are cached in the
    #     returned dict so register_ants never needs to convert them again. ---
    fixed_ants  = sitk_to_ants(fixed)
    moving_ants = sitk_to_ants(moving)

    geometry_consistent, mismatches = _geometry_consistent(
        fixed, moving, tolerance=geometry_tolerance
    )

    # Pass already-converted ants images directly -- no re-conversion inside.
    metrics = _metrics_on_common_grid(fixed_ants, moving_ants)

    # ---------- alignment decision -----------------------------------------
    def _metric_passes(
        value: Optional[float], threshold: Optional[float]
    ) -> Optional[bool]:
        if threshold is None:
            return None
        if value is None:
            return False
        return value >= threshold

    mi_pass = _metric_passes(metrics["mutual_information"], mi_threshold)
    cc_pass = _metric_passes(metrics["cross_correlation"],  cc_threshold)

    if alignment_check == "geometry":
        likely_aligned = geometry_consistent
        if mi_pass is not None:
            likely_aligned = likely_aligned and mi_pass
        if cc_pass is not None:
            likely_aligned = likely_aligned and cc_pass
    else:  # "physical_space"
        opinions = [x for x in (mi_pass, cc_pass) if x is not None]
        likely_aligned = all(opinions) if opinions else geometry_consistent

    return {
        "geometry_consistent":       geometry_consistent,
        "geometry_mismatches":       mismatches,
        "metrics":                   metrics,
        "likely_already_registered": bool(likely_aligned),
        "alignment_check":           alignment_check,
        "mi_threshold":              mi_threshold,
        "cc_threshold":              cc_threshold,
        "mi_passes":                 mi_pass,
        "cc_passes":                 cc_pass,
        "fixed_geometry":            image_geometry_dict(fixed),
        "moving_geometry":           image_geometry_dict(moving),
        # Cached for zero-cost reuse in register_ants.register_paired_modalities
        "fixed_ants":                fixed_ants,
        "moving_ants":               moving_ants,
    }


if __name__ == "__main__":
    raise SystemExit(
        "Import and call check_registration_status(...) from another script."
    )
