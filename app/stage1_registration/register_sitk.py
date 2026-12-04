"""
register_sitk.py
================
Pure SimpleITK-based paired-modality image registration.

Mirrors the public contract of :func:`register_ants.register_paired_modalities`
(same input parameters, same output dict keys) so the two backends are
interchangeable from the caller's perspective.  The only difference is
that this implementation uses SimpleITK's ``ImageRegistrationMethod``
exclusively — no ANTsPy dependency.

Supported transforms
--------------------
This module supports the four linear transform families most commonly
used for clinical CT / PET / MRI registration:

    "Rigid", "QuickRigid"  -> Euler3DTransform   (6 DOF: 3 rot + 3 trans)
    "Similarity"           -> Similarity3DTransform (7 DOF: rigid + iso scale)
    "Affine"               -> AffineTransform   (12 DOF)

"QuickRigid" runs the same algorithm with fewer iterations and a coarser
multi-resolution pyramid, mirroring ANTs' "Quick*" presets.

Deformable / SyN-family transforms are not supported by this backend.
Use the ANTs backend for those.

Why these choices
-----------------
The configuration below is the SimpleITK community-recommended recipe
for inter-modality CT/PET/MRI registration:

  - Mattes mutual information with 64 histogram bins
  - REGULAR sampling at 50% of voxels (stable + reproducible; RANDOM
    sampling can give a noisy gradient on real clinical data)
  - CenteredTransformInitializer with **MOMENTS** mode, which aligns the
    intensity centres-of-mass.  GEOMETRY mode (aligning grid centres) is
    a poor choice when fixed and moving have different fields of view —
    e.g. whole-body CT vs head-only PET — because the grid centres do
    not correspond to the same anatomy.
  - Gradient descent with physical-shift-scaled parameters and
    Once estimator (compute scales once at the start, not every iteration).
  - 3-level Gaussian pyramid (4-2-1 shrink, 2-1-0 sigma) in physical units.

Output geometry guarantee
-------------------------
After registration both outputs share **identical** size, spacing,
origin, and direction (the fixed image's grid).  This is the same
contract the ANTs backend offers, and is what
``pipeline_runner._verify_post_registration_geometry`` checks before
saving any NIfTI.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import SimpleITK as sitk

from registration_similarity import (
    _VALID_ALIGNMENT_CHECKS,
    _geometry_consistent,
    check_registration_status,
)

logger = logging.getLogger("registration.register_sitk")


# =============================================================================
# Transform-type vocabulary (Rigid / QuickRigid / Similarity / Affine only)
# =============================================================================

# Bucket identifiers used internally — the only difference between the
# "_quick" variant and its full counterpart is iteration budget and
# pyramid depth (see _registration_settings below).
_TRANSFORM_BUCKETS: Dict[str, str] = {
    "Rigid":       "rigid",
    "QuickRigid":  "rigid_quick",
    "Similarity":  "similarity",
    "Affine":      "affine",
}

_VALID_TRANSFORMS: set[str] = set(_TRANSFORM_BUCKETS.keys())

# Interpolator vocabulary mapped from ANTs names to SimpleITK constants.
# Only used when use_warpedmovout=False; otherwise we mirror ANTs'
# warpedmovout convention (linear, fill=0).
_INTERPOLATORS: Dict[str, int] = {
    "linear":               sitk.sitkLinear,
    "nearestNeighbor":      sitk.sitkNearestNeighbor,
    "bSpline":              sitk.sitkBSpline,
    "gaussian":             sitk.sitkGaussian,
    "cosineWindowedSinc":   sitk.sitkCosineWindowedSinc,
    "welchWindowedSinc":    sitk.sitkWelchWindowedSinc,
    "hammingWindowedSinc":  sitk.sitkHammingWindowedSinc,
    "lanczosWindowedSinc":  sitk.sitkLanczosWindowedSinc,
    # ANTs' label-aware modes have no SimpleITK equivalent — fall back
    # to nearest-neighbour (the only label-preserving option).
    "multiLabel":           sitk.sitkNearestNeighbor,
    "genericLabel":         sitk.sitkNearestNeighbor,
}
_VALID_INTERPOLATORS: set[str] = set(_INTERPOLATORS.keys())


# =============================================================================
# Internal helpers (geometry copy + verification — same as ANTs backend)
# =============================================================================

def _copy_geometry(source: sitk.Image, target: sitk.Image) -> sitk.Image:
    """Return a copy of *target* with spacing/origin/direction from *source*."""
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
# Registration recipe
# =============================================================================

def _build_initial_transform(
    fixed: sitk.Image,
    moving: sitk.Image,
    bucket: str,
) -> sitk.Transform:
    """
    Build an initial transform with image-content centroid alignment.

    Why MOMENTS (not GEOMETRY)
    --------------------------
    ``GEOMETRY`` aligns the centre voxel of fixed with the centre voxel
    of moving.  That is wrong whenever the two images cover different
    anatomical regions — e.g. whole-body CT vs head-only PET, where the
    PET centre voxel is in the head but the CT centre voxel is in the
    abdomen.  Using GEOMETRY in that case puts the optimizer thousands
    of millimetres from the right answer and it converges to a wrong
    local minimum, producing the "completely distorted" overlay that
    LIFeX shows.

    ``MOMENTS`` aligns the intensity-weighted centres of mass instead,
    which correspond to the same anatomy when the two scans share any
    significant overlap.  This is the recipe SimpleITK's own examples
    use for CT/PET pairs.
    """
    if bucket in ("rigid", "rigid_quick"):
        tx = sitk.Euler3DTransform()
    elif bucket == "similarity":
        tx = sitk.Similarity3DTransform()
    elif bucket == "affine":
        tx = sitk.AffineTransform(fixed.GetDimension())
    else:
        raise ValueError(f"Unknown transform bucket: {bucket}")

    return sitk.CenteredTransformInitializer(
        fixed, moving, tx,
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )


def _registration_settings(bucket: str) -> Dict[str, Any]:
    """
    Tunables for the optimizer and the multi-resolution pyramid.

    Quick variant uses a 2-level pyramid and 100 iterations per level —
    fast but adequate when the moments-alignment is already close.
    Full variants use a 3-level pyramid and 200 iterations per level —
    slower but much more robust.

    For RegularStepGradientDescent, ``learning_rate`` is the **maximum
    step size in physical-shift units (mm)** that the optimizer will
    take on a single iteration.  ``min_step`` is the cutoff: once the
    optimizer has shrunk its step below this, it stops.  These are not
    arbitrary numbers — they correspond to "start with up to 4 mm
    moves, refine down to 0.01 mm".
    """
    quick = bucket.endswith("_quick")
    return {
        "shrink_factors":      [4, 2, 1] if not quick else [2, 1],
        "smoothing_sigmas":    [2.0, 1.0, 0.0] if not quick else [1.0, 0.0],
        "iterations":          100 if quick else 200,
        # Maximum step size: 4 mm coarse, refined down to 0.01 mm
        "learning_rate":       4.0,
        "min_step":            0.01,
        "sampling_percentage": 0.50,
        "histogram_bins":      64,
    }


def _run_linear_registration(
    fixed: sitk.Image,
    moving: sitk.Image,
    bucket: str,
    random_seed: Optional[int],
    verbose: bool,
) -> Tuple[sitk.Transform, Dict[str, Any]]:
    """
    Run a linear (rigid/similarity/affine) registration.

    Returns
    -------
    (final_transform, info_dict)
    """
    s        = _registration_settings(bucket)
    init_tx  = _build_initial_transform(fixed, moving, bucket)
    method   = sitk.ImageRegistrationMethod()

    # --- Metric: Mattes MI is the standard for inter-modality pairs. ---
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=s["histogram_bins"])

    # --- Sampling.
    # REGULAR sampling at 50% gives reproducible MI estimates iteration
    # to iteration, which is essential for clinical multi-modal data
    # where intensity correspondences are noisy.  RANDOM sampling at
    # 10–20% (a popular choice for synthetic tests) gives a noisier
    # gradient and is more prone to wandering off into a wrong local
    # minimum on real CT/PET pairs.
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(
        s["sampling_percentage"],
        seed=random_seed if random_seed is not None else 0,
    )

    method.SetInterpolator(sitk.sitkLinear)

    # --- Optimizer: RegularStepGradientDescent with physical-shift parameter scaling.
    #
    # We chose RegularStepGradientDescent over plain GradientDescent because
    # it auto-decreases the step size when the gradient direction reverses,
    # which is exactly what happens near the optimum.  Plain GradientDescent
    # with a fixed learning rate either oscillates around the minimum or
    # converges prematurely (per-iteration metric change drops below the
    # convergence threshold while the transform is still drifting).
    #
    # Without parameter scaling, the optimizer would treat a 1-radian
    # rotation step as the same magnitude as a 1-mm translation step, which
    # makes rotations dominate the gradient and translations stagnate.
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate         = s["learning_rate"],
        minStep              = s["min_step"],
        numberOfIterations   = s["iterations"],
        gradientMagnitudeTolerance = 1e-8,
        relaxationFactor     = 0.5,
    )
    method.SetOptimizerScalesFromPhysicalShift()

    # --- Multi-resolution pyramid (in physical units).
    method.SetShrinkFactorsPerLevel(s["shrink_factors"])
    method.SetSmoothingSigmasPerLevel(s["smoothing_sigmas"])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    # --- Initial transform (in-place=False so the returned transform
    #     is a fresh copy we can hand back to the caller).
    method.SetInitialTransform(init_tx, inPlace=False)

    if verbose:
        method.AddCommand(
            sitk.sitkIterationEvent,
            lambda: logger.info(
                "  [SITK] level=%d  iter=%d  metric=%.6f",
                method.GetCurrentLevel(),
                method.GetOptimizerIteration(),
                method.GetMetricValue(),
            ),
        )

    final_tx = method.Execute(fixed, moving)
    info = {
        "stop_condition":       method.GetOptimizerStopConditionDescription(),
        "final_metric_value":   float(method.GetMetricValue()),
        "iterations":           int(method.GetOptimizerIteration()),
        "current_level":        int(method.GetCurrentLevel()),
        "shrink_factors":       list(s["shrink_factors"]),
        "smoothing_sigmas":     list(s["smoothing_sigmas"]),
        "sampling_percentage":  s["sampling_percentage"],
        "histogram_bins":       s["histogram_bins"],
        "max_step_mm":          s["learning_rate"],
        "min_step_mm":          s["min_step"],
        "initializer":          "MOMENTS",
        "optimizer":            "RegularStepGradientDescent",
    }
    return final_tx, info


# =============================================================================
# Public registration function (mirrors register_ants.register_paired_modalities)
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
    pre_converted_fixed_ants:  Optional[Any]   = None,   # accepted, not used
    pre_converted_moving_ants: Optional[Any]   = None,   # accepted, not used
    output_geometry_tolerance: float           = 1e-4,
    force_exact_geometry_copy: bool            = True,
    random_seed: Optional[int]                 = 42,
    verbose: bool                              = False,
    **registration_kwargs: Any,
) -> Dict[str, Any]:
    """
    SimpleITK-only registration.  Same signature and return-dict shape as
    :func:`register_ants.register_paired_modalities`.

    Supported transform types
    -------------------------
    "Rigid", "QuickRigid", "Similarity", "Affine"

    Other transform names (deformable / SyN-family) raise ValueError —
    use the ANTs backend for those.

    Backend-specific keys added to the result
    -----------------------------------------
    ``backend``        = "sitk"
    ``backend_notes``  = dict with stop_condition, final_metric_value,
                         iterations, sampling/pyramid settings, etc.
    """
    # ─── Validate inputs ───────────────────────────────────────────────────
    if transform_type not in _VALID_TRANSFORMS:
        raise ValueError(
            f"transform_type {transform_type!r} is not supported by the "
            f"SimpleITK backend.\n"
            f"Supported: {sorted(_VALID_TRANSFORMS)}.\n"
            "Use the ANTs backend for deformable / SyN-family transforms."
        )
    if interpolator not in _VALID_INTERPOLATORS:
        raise ValueError(
            f"interpolator {interpolator!r} is invalid.\n"
            f"Valid options: {sorted(_VALID_INTERPOLATORS)}"
        )
    if alignment_check not in _VALID_ALIGNMENT_CHECKS:
        raise ValueError(
            f"alignment_check must be one of {_VALID_ALIGNMENT_CHECKS}; "
            f"got '{alignment_check}'"
        )
    if registration_kwargs:
        # Don't silently swallow ANTs-only options like aff_metric, mask, etc.
        logger.warning(
            "SimpleITK backend ignores unknown kwargs: %s",
            sorted(registration_kwargs.keys()),
        )

    fixed_sitk  = sitk.Cast(mod1_data, sitk.sitkFloat32)
    moving_sitk = sitk.Cast(mod2_data, sitk.sitkFloat32)

    bucket = _TRANSFORM_BUCKETS[transform_type]

    # ─── Pre-registration status ───────────────────────────────────────────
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

    # ─── Skip-if-already-aligned short-circuit ─────────────────────────────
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
        else:
            # Same physical space but different grids: identity-resample
            # moving onto fixed's grid so output sizes match.
            identity = sitk.Transform(fixed_sitk.GetDimension(), sitk.sitkIdentity)
            registered_mod1 = sitk.Image(fixed_sitk)
            registered_mod2 = sitk.Resample(
                moving_sitk, fixed_sitk, identity,
                _INTERPOLATORS[interpolator],
                float(default_value),
                sitk.sitkFloat32,
            )

        if force_exact_geometry_copy:
            registered_mod2 = _copy_geometry(registered_mod1, registered_mod2)

        _verify_output_geometry(
            registered_mod1, registered_mod2,
            tolerance = output_geometry_tolerance,
            context   = "skip-path (sitk)",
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
            "backend":                    "sitk",
            "backend_notes":              {"skipped": True},
        }

    # ─── Run SimpleITK registration ────────────────────────────────────────
    logger.info(
        "SimpleITK registration | transform=%s (bucket=%s)  "
        "use_warpedmovout=%s  interpolator=%s  default_value=%s",
        transform_type, bucket, use_warpedmovout, interpolator, default_value,
    )

    final_tx, backend_notes = _run_linear_registration(
        fixed_sitk, moving_sitk, bucket, random_seed, verbose,
    )

    # ─── Resample moving onto fixed's grid ─────────────────────────────────
    # The reference image for sitk.Resample IS the fixed image, so the
    # warped output has identical size/spacing/origin/direction to fixed
    # by construction.  This is the size-equality guarantee.
    if use_warpedmovout:
        # Mirror the ANTs "warpedmovout" convention: linear, fill=0.
        sitk_interp = sitk.sitkLinear
        fill        = 0.0
    else:
        sitk_interp = _INTERPOLATORS[interpolator]
        fill        = float(default_value)

    warped_moving = sitk.Resample(
        moving_sitk,
        fixed_sitk,
        final_tx,
        sitk_interp,
        fill,
        sitk.sitkFloat32,
    )

    registered_mod1 = sitk.Image(fixed_sitk)
    registered_mod2 = warped_moving

    if force_exact_geometry_copy:
        # Belt-and-suspenders: although sitk.Resample(reference=fixed)
        # already produces matching geometry, we copy the fixed header
        # byte-for-byte to eliminate any sub-ULP float drift from
        # internal SimpleITK arithmetic.
        if registered_mod1.GetSize() != registered_mod2.GetSize():
            raise RuntimeError(
                "SimpleITK warped output size does not match fixed image: "
                f"fixed={registered_mod1.GetSize()} "
                f"warped={registered_mod2.GetSize()}"
            )
        registered_mod2 = _copy_geometry(registered_mod1, registered_mod2)

    _verify_output_geometry(
        registered_mod1, registered_mod2,
        tolerance = output_geometry_tolerance,
        context   = "post-registration (sitk)",
    )

    # ─── Post-registration similarity check ────────────────────────────────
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

    backend_notes["bucket"]             = bucket
    backend_notes["original_transform"] = str(transform_type)
    backend_notes["transform_class"]    = type(final_tx).__name__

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
        "forward_transforms":      [final_tx],
        "inverse_transforms":      [],
        "raw_registration_result": None,
        "backend":                 "sitk",
        "backend_notes":           backend_notes,
    }


if __name__ == "__main__":
    raise SystemExit(
        "Import and call register_paired_modalities(...) from another script."
    )
