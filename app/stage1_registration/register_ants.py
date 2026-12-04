"""
register_ants.py
================
ANTs-based paired-modality image registration with pre/post geometry
verification and similarity diagnostics.

Public API
----------
    register_paired_modalities(
        mod1_data, mod2_data,
        transform_type                          = "Rigid",
        interpolator                            = "linear",
        default_value                           = 0.0,
        use_warpedmovout                        = True,
        similarity_mi_threshold                 = None,
        similarity_cc_threshold                 = None,
        skip_registration_if_already_aligned    = False,
        alignment_check                         = "physical_space",
        geometry_tolerance                      = 1e-4,
        pre_computed_status_before              = None,
        pre_converted_fixed_ants                = None,
        pre_converted_moving_ants               = None,
        output_geometry_tolerance               = 1e-4,
        force_exact_geometry_copy               = True,
        random_seed                             = 42,
        verbose                                 = False,
        **registration_kwargs,
    ) -> dict

Key design choices
------------------
1. Output geometry is guaranteed: after registration both outputs share
   identical spacing, size, origin, and direction, or RuntimeError is raised.

2. force_exact_geometry_copy (default True) copies the fixed image's exact
   header onto the warped moving output, eliminating the ~1e-7 float drift
   from the ANTs C++ round-trip.

3. pre_computed_status_before and pre_converted_fixed/moving_ants allow the
   caller (pipeline_runner) to pass in work already done by
   registration_similarity, avoiding a second sitk->ants conversion and
   a second MI/CC computation.

Reproducibility note
--------------------
random_seed alone does NOT guarantee deterministic results. For full
reproducibility also set:
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import ants
import SimpleITK as sitk

from registration_similarity import (
    _VALID_ALIGNMENT_CHECKS,
    _geometry_consistent,
    ants_to_sitk,
    check_registration_status,
    sitk_to_ants,
)

logger = logging.getLogger("registration.register_ants")


# =============================================================================
# Valid ANTs options
# =============================================================================

_VALID_TRANSFORMS: set[str] = {
    "Translation", "Rigid", "Similarity", "Affine", "AffineFast",
    "QuickRigid", "DenseRigid", "BOLDRigid", "BOLDAffine", "TRSAA",
    "SyN", "SyNRA", "SyNOnly", "SyNAggro", "SyNCC",
    "SyNabp", "SyNBold", "SyNBoldAff", "SyNLessAggro",
    "TVMSQ", "TVMSQC", "Elastic", "ElasticSyN",
    "antsRegistrationSyN[t]",       "antsRegistrationSyN[r]",
    "antsRegistrationSyN[a]",       "antsRegistrationSyN[s]",
    "antsRegistrationSyN[so]",      "antsRegistrationSyN[b]",
    "antsRegistrationSyN[bo]",
    "antsRegistrationSyNQuick[t]",  "antsRegistrationSyNQuick[r]",
    "antsRegistrationSyNQuick[a]",  "antsRegistrationSyNQuick[s]",
    "antsRegistrationSyNQuick[so]", "antsRegistrationSyNQuick[b]",
    "antsRegistrationSyNQuick[bo]",
    "antsRegistrationSyNQuickRepro[t]", "antsRegistrationSyNQuickRepro[r]",
    "antsRegistrationSyNQuickRepro[a]", "antsRegistrationSyNQuickRepro[s]",
}

_VALID_INTERPOLATORS: set[str] = {
    "linear", "nearestNeighbor", "multiLabel", "gaussian", "bSpline",
    "cosineWindowedSinc", "welchWindowedSinc",
    "hammingWindowedSinc", "lanczosWindowedSinc", "genericLabel",
}


# =============================================================================
# Internal helpers
# =============================================================================

def _copy_geometry(source: sitk.Image, target: sitk.Image) -> sitk.Image:
    """Return a copy of target with spacing/origin/direction from source."""
    if source.GetSize() != target.GetSize():
        raise RuntimeError(
            "_copy_geometry requires matching sizes: "
            f"source={source.GetSize()}  target={target.GetSize()}"
        )
    out = sitk.Image(target)
    out.SetSpacing(source.GetSpacing())
    out.SetOrigin(source.GetOrigin())
    out.SetDirection(source.GetDirection())
    return out


def _verify_output_geometry(
    img1: sitk.Image,
    img2: sitk.Image,
    tolerance: float,
    context: str,
) -> None:
    """Raise RuntimeError if img1 and img2 do not share identical geometry."""
    ok, mismatches = _geometry_consistent(img1, img2, tolerance=tolerance)
    if not ok:
        raise RuntimeError(
            f"[{context}] Output geometry mismatch:\n  - "
            + "\n  - ".join(mismatches)
            + f"\n  Tolerance: {tolerance}\n"
            "  Ensure force_exact_geometry_copy=True (default)."
        )


def _fmt(v: Optional[float]) -> str:
    return "None" if v is None else f"{v:+.4f}"


# =============================================================================
# Public registration function
# =============================================================================

def register_paired_modalities(
    mod1_data: sitk.Image,
    mod2_data: sitk.Image,
    transform_type: str                        = "Rigid",
    interpolator: str                          = "linear",
    default_value: float                       = 0.0,
    use_warpedmovout: bool                     = True,
    similarity_mi_threshold: Optional[float]   = None,
    similarity_cc_threshold: Optional[float]   = None,
    skip_registration_if_already_aligned: bool = False,
    alignment_check: str                       = "physical_space",
    geometry_tolerance: float                  = 1e-4,
    pre_computed_status_before: Optional[Dict[str, Any]] = None,
    pre_converted_fixed_ants: Optional[Any]    = None,
    pre_converted_moving_ants: Optional[Any]   = None,
    output_geometry_tolerance: float           = 1e-4,
    force_exact_geometry_copy: bool            = True,
    random_seed: Optional[int]                 = 42,
    verbose: bool                              = False,
    **registration_kwargs: Any,
) -> Dict[str, Any]:
    """
    Register mod2_data (moving) onto mod1_data (fixed) using ANTsPy.

    Parameters
    ----------
    mod1_data : sitk.Image
        Fixed image -- the registration target.
    mod2_data : sitk.Image
        Moving image -- will be warped onto mod1's grid.
    transform_type : str
        ANTsPy type_of_transform. Common: "Rigid", "Affine", "SyN", "SyNRA".
    interpolator : str
        ANTsPy interpolator. Only used when use_warpedmovout=False.
    default_value : float
        Fill value outside moving FOV. Only used when use_warpedmovout=False.
        CT -> -1024, MRI/PET -> 0.
    use_warpedmovout : bool
        True  -- use ANTs built-in warpedmovout (linear, defaultvalue=0).
        False -- call ants.apply_transforms with chosen interpolator/default.
    similarity_mi_threshold : float | None
        MI floor for the skip decision (normalised; higher = more similar).
    similarity_cc_threshold : float | None
        CC floor for the skip decision.
    skip_registration_if_already_aligned : bool
        Skip ANTs if the pre-check deems images already aligned.
    alignment_check : "geometry" | "physical_space"
        Mode for the alignment decision.
    geometry_tolerance : float
        Tolerance for input geometry consistency check.
    pre_computed_status_before : dict | None
        Status dict from check_registration_status already computed by the
        caller. Reused to avoid a second MI/CC computation.
    pre_converted_fixed_ants : ants.ANTsImage | None
        Pre-converted ANTsImage for the fixed image. Extracted from
        pre_computed_status_before["fixed_ants"] by the main pipeline.
        Avoids a second sitk->ants numpy transpose.
    pre_converted_moving_ants : ants.ANTsImage | None
        Pre-converted ANTsImage for the moving image.
    output_geometry_tolerance : float
        Tolerance for post-registration geometry verification.
    force_exact_geometry_copy : bool
        Copy fixed header onto warped output to eliminate float drift.
    random_seed : int | None
        Seed for ants.registration. Also set
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 for full determinism.
    verbose : bool
        Pass-through to ANTsPy per-iteration logging.
    **registration_kwargs
        Extra kwargs forwarded to ants.registration (mask, aff_metric, etc.).

    Returns
    -------
    dict with keys:
        registered_mod1_data, registered_mod2_data,
        registration_status_before, registration_status_after,
        registration_was_skipped, transform_type, interpolator,
        default_value, use_warpedmovout,
        forward_transforms, inverse_transforms, raw_registration_result
    """
    # Validate inputs
    if transform_type not in _VALID_TRANSFORMS:
        raise ValueError(
            f"transform_type '{transform_type}' is not recognised.\n"
            f"Valid options: {sorted(_VALID_TRANSFORMS)}"
        )
    if interpolator not in _VALID_INTERPOLATORS:
        raise ValueError(
            f"interpolator '{interpolator}' is invalid.\n"
            f"Valid options: {sorted(_VALID_INTERPOLATORS)}"
        )
    if alignment_check not in _VALID_ALIGNMENT_CHECKS:
        raise ValueError(
            f"alignment_check must be one of {_VALID_ALIGNMENT_CHECKS}; "
            f"got '{alignment_check}'"
        )

    fixed_sitk  = sitk.Cast(mod1_data, sitk.sitkFloat32)
    moving_sitk = sitk.Cast(mod2_data, sitk.sitkFloat32)

    # Pre-registration status: reuse if provided, otherwise compute.
    if pre_computed_status_before is not None:
        status_before = pre_computed_status_before
        logger.debug("Reusing pre-computed registration status.")
    else:
        status_before = check_registration_status(
            fixed_sitk, moving_sitk,
            mi_threshold       = similarity_mi_threshold,
            cc_threshold       = similarity_cc_threshold,
            alignment_check    = alignment_check,
            geometry_tolerance = geometry_tolerance,
        )

    # Short-circuit: skip registration if already aligned.
    if skip_registration_if_already_aligned and status_before["likely_already_registered"]:
        logger.info(
            "Skipping registration -- pre-check passed "
            "(geometry=%s, MI=%s, CC=%s).",
            status_before["geometry_consistent"],
            _fmt(status_before["metrics"]["mutual_information"]),
            _fmt(status_before["metrics"]["cross_correlation"]),
        )
        if status_before["geometry_consistent"]:
            registered_mod1 = sitk.Image(fixed_sitk)
            registered_mod2 = sitk.Image(moving_sitk)
            if force_exact_geometry_copy:
                registered_mod2 = _copy_geometry(registered_mod1, registered_mod2)
        else:
            # Different grids but anatomically aligned: resample moving onto
            # fixed grid using identity transform (no registration).
            _fixed_ants  = pre_converted_fixed_ants  or sitk_to_ants(fixed_sitk)
            _moving_ants = pre_converted_moving_ants or sitk_to_ants(moving_sitk)
            moving_on_fixed = ants.resample_image_to_target(
                image       = _moving_ants,
                target      = _fixed_ants,
                interp_type = "linear",
            )
            registered_mod1 = sitk.Image(fixed_sitk)
            registered_mod2 = ants_to_sitk(moving_on_fixed)
            if force_exact_geometry_copy:
                registered_mod2 = _copy_geometry(registered_mod1, registered_mod2)

        _verify_output_geometry(
            registered_mod1, registered_mod2,
            tolerance = output_geometry_tolerance,
            context   = "skip-path",
        )
        return {
            "registered_mod1_data":       registered_mod1,
            "registered_mod2_data":       registered_mod2,
            "registration_status_before": status_before,
            "registration_status_after":  status_before,
            "registration_was_skipped":   True,
            "transform_type":             None,
            "interpolator":               None,
            "default_value":              None,
            "use_warpedmovout":           None,
            "forward_transforms":         [],
            "inverse_transforms":         [],
            "raw_registration_result":    None,
        }

    # Run ANTs registration.
    # Reuse pre-converted ANTsImages if available -- avoids a second
    # numpy transpose + array copy.
    fixed_ants  = pre_converted_fixed_ants  or sitk_to_ants(fixed_sitk)
    moving_ants = pre_converted_moving_ants or sitk_to_ants(moving_sitk)

    logger.info(
        "ANTs registration | transform=%s  use_warpedmovout=%s  "
        "interpolator=%s  default_value=%s",
        transform_type, use_warpedmovout, interpolator, default_value,
    )
    reg_result = ants.registration(
        fixed             = fixed_ants,
        moving            = moving_ants,
        type_of_transform = str(transform_type),
        random_seed       = random_seed,
        verbose           = verbose,
        **registration_kwargs,
    )

    fwd_transforms: List[str] = list(reg_result.get("fwdtransforms", []) or [])
    inv_transforms: List[str] = list(reg_result.get("invtransforms", []) or [])

    # Obtain the warped moving image.
    if use_warpedmovout:
        warped_ants = reg_result["warpedmovout"]
    else:
        warped_ants = ants.apply_transforms(
            fixed         = fixed_ants,
            moving        = moving_ants,
            transformlist = fwd_transforms,
            interpolator  = interpolator,
            defaultvalue  = float(default_value),
        )

    # Convert back to SimpleITK.
    registered_mod1 = sitk.Image(fixed_sitk)
    registered_mod2 = ants_to_sitk(warped_ants)

    # Force-copy fixed header onto warped output to eliminate float drift.
    if force_exact_geometry_copy:
        if registered_mod1.GetSize() != registered_mod2.GetSize():
            raise RuntimeError(
                "ANTs warped output size does not match fixed image: "
                f"fixed={registered_mod1.GetSize()} "
                f"warped={registered_mod2.GetSize()}"
            )
        registered_mod2 = _copy_geometry(registered_mod1, registered_mod2)

    # Verify both outputs share identical voxel geometry.
    _verify_output_geometry(
        registered_mod1, registered_mod2,
        tolerance = output_geometry_tolerance,
        context   = "post-registration",
    )

    # Post-registration similarity check.
    status_after = check_registration_status(
        registered_mod1, registered_mod2,
        mi_threshold       = similarity_mi_threshold,
        cc_threshold       = similarity_cc_threshold,
        alignment_check    = alignment_check,
        geometry_tolerance = geometry_tolerance,
    )

    logger.info(
        "Registration complete | MI %s -> %s | CC %s -> %s",
        _fmt(status_before["metrics"]["mutual_information"]),
        _fmt(status_after["metrics"]["mutual_information"]),
        _fmt(status_before["metrics"]["cross_correlation"]),
        _fmt(status_after["metrics"]["cross_correlation"]),
    )

    return {
        "registered_mod1_data":       registered_mod1,
        "registered_mod2_data":       registered_mod2,
        "registration_status_before": status_before,
        "registration_status_after":  status_after,
        "registration_was_skipped":   False,
        "transform_type":             str(transform_type),
        "interpolator": (
            interpolator if not use_warpedmovout
            else "linear (from warpedmovout)"
        ),
        "default_value": (
            default_value if not use_warpedmovout else 0.0
        ),
        "use_warpedmovout":        use_warpedmovout,
        "forward_transforms":      fwd_transforms,
        "inverse_transforms":      inv_transforms,
        "raw_registration_result": reg_result,
    }


if __name__ == "__main__":
    raise SystemExit(
        "Import and call register_paired_modalities(...) from another script."
    )
