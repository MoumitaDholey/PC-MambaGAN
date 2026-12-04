"""
pipeline_runner.py
==================
Subject-level wrappers around the existing registration / resampling
pipeline.  These functions are called one-per-subject from the GUI's
worker thread and return structured result dictionaries instead of
printing to stdout.

Two entry points are provided:

    run_subject_processing(...)
        Loads, (optionally) registers, (optionally) resamples, and saves
        NIfTI output for a single subject.

    run_subject_checking(...)
        Loads and runs only the similarity / geometry check.  Writes a
        JSON report; does not save images.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import SimpleITK as sitk

from registration_similarity import check_registration_status
from registration_backends import (
    DEFAULT_BACKEND as DEFAULT_REGISTRATION_BACKEND,
    register_paired_modalities,
)
from image_common import (
    image_geometry_dict,
    json_safe,
    reorient_image,
    update_metadata_geometry,
)
from load_paired_modalities import load_paired_modalities
from resample_paired_modalities import resample_paired_modalities


# Modalities that use Hounsfield Units as baseline.
_CT_MODALITIES = {"CT", "CTA"}

StageCallback = Callable[[str], None]
LogCallback   = Callable[[str], None]


def _default_fill_value(modality: str) -> float:
    return -1024.0 if modality.upper() in _CT_MODALITIES else 0.0


def _safe_call(cb: Optional[Callable], *args: Any) -> None:
    if cb is None:
        return
    try:
        cb(*args)
    except Exception:
        pass


def _write_nifti(
    image:       sitk.Image,
    output_path: Path,
    orientation: str,
    compression_level: int = 3,
) -> None:
    """Write *image* as NIfTI, reorienting to *orientation* first."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.GetDimension() == 3:
        image, _, _ = reorient_image(image, orientation)
    writer = sitk.ImageFileWriter()
    writer.SetFileName(str(output_path))
    writer.SetUseCompression(True)
    try:
        writer.SetCompressionLevel(compression_level)
    except Exception:
        pass
    writer.Execute(image)


def _write_sidecar(meta: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(meta), f, indent=2)


def _verify_post_registration_geometry(
    fixed: sitk.Image,
    warped_moving: sitk.Image,
    tolerance: float = 1e-4,
) -> Tuple[bool, List[str]]:
    """
    Belt-and-suspenders check that ANTs produced a warped moving image
    on the fixed image's grid.  Catches the case where registration
    nominally succeeded but the output geometry is inconsistent — we
    refuse to save in that case because the two saved NIfTI files would
    not be voxel-aligned.

    Returns (matches, mismatch_messages).  ``matches`` is True only
    when size is identical AND spacing/origin/direction agree to
    within *tolerance*.
    """
    mismatches: List[str] = []
    if fixed.GetDimension() != warped_moving.GetDimension():
        mismatches.append(
            f"dimension: fixed={fixed.GetDimension()} "
            f"warped={warped_moving.GetDimension()}"
        )
        return False, mismatches

    if fixed.GetSize() != warped_moving.GetSize():
        mismatches.append(
            f"size: fixed={fixed.GetSize()} warped={warped_moving.GetSize()}"
        )

    def _close(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
        return all(abs(x - y) <= tolerance for x, y in zip(a, b))

    if not _close(fixed.GetSpacing(),   warped_moving.GetSpacing()):
        mismatches.append(
            f"spacing: fixed={fixed.GetSpacing()} "
            f"warped={warped_moving.GetSpacing()}"
        )
    if not _close(fixed.GetOrigin(),    warped_moving.GetOrigin()):
        mismatches.append(
            f"origin: fixed={fixed.GetOrigin()} "
            f"warped={warped_moving.GetOrigin()}"
        )
    if not _close(fixed.GetDirection(), warped_moving.GetDirection()):
        mismatches.append("direction mismatch between fixed and warped")

    return (len(mismatches) == 0), mismatches


# =============================================================================
# Processing entry point
# =============================================================================

def run_subject_processing(
    subject_id:        str,
    fixed_path:        str,
    moving_path:       str,
    modality_fixed:    str,
    modality_moving:   str,
    output_fixed_dir:  str,
    output_moving_dir: str,
    pipeline_mode:     str = "both",
    transform_type:    str = "Rigid",
    registration_backend: str = DEFAULT_REGISTRATION_BACKEND,
    target_size:       Optional[Tuple[int,   int,   int  ]] = None,
    target_spacing:    Optional[Tuple[float, float, float]] = None,
    target_origin:     Optional[Tuple[float, float, float]] = None,
    output_orientation:str = "RAS",
    skip_policy:       str = "never",
    mi_threshold:      Optional[float] = None,
    cc_threshold:      Optional[float] = None,
    default_fill_fixed:  Optional[float] = None,
    default_fill_moving: Optional[float] = None,
    compression_level: int  = 3,
    verbose_ants:      bool = False,
    on_stage:          Optional[StageCallback] = None,
    on_log:            Optional[LogCallback]   = None,
) -> Dict[str, Any]:
    """
    Run the registration / resampling pipeline for one paired subject.

    pipeline_mode
    -------------
        "registration" -> load, check, register, save
        "resampling"   -> load, resample, save
        "both"         -> load, check, register, resample, save

    Output layout
    -------------
        output_fixed_dir/<subject_id>_registered.nii.gz   (+ .json)
        output_fixed_dir/<subject_id>_resampled.nii.gz    (+ .json)
        output_moving_dir/<subject_id>_registered.nii.gz  (+ .json)
        output_moving_dir/<subject_id>_resampled.nii.gz   (+ .json)

    Returns
    -------
    Structured dict including status, metrics_before, metrics_after,
    per-stage durations, output file paths, and (if failed) the
    exception message + traceback.
    """
    stages: Dict[str, float] = {}
    result: Dict[str, Any] = {
        "subject_id":          subject_id,
        "mode":                pipeline_mode,
        "status":              "running",
        "registration_skipped":False,
        "metrics_before":      None,
        "metrics_after":       None,
        "stages":              stages,
        "outputs":             {},
        "error":               None,
        "traceback":           None,
    }

    fill_fixed  = default_fill_fixed  if default_fill_fixed  is not None \
                    else _default_fill_value(modality_fixed)
    fill_moving = default_fill_moving if default_fill_moving is not None \
                    else _default_fill_value(modality_moving)

    needs_registration = pipeline_mode in {"registration", "both"}
    needs_resampling   = pipeline_mode in {"resampling",   "both"}

    if needs_resampling and (target_size is None or target_spacing is None):
        result["status"] = "failed"
        result["error"]  = (
            "target_size and target_spacing are required when "
            f"pipeline_mode='{pipeline_mode}'"
        )
        return result

    if skip_policy not in {"never", "geometry", "mi_cc"}:
        result["status"] = "failed"
        result["error"] = (
            "skip_policy must be one of ['never', 'geometry', 'mi_cc'], "
            f"got {skip_policy!r}"
        )
        return result

    out_fx_root = Path(output_fixed_dir)
    out_mv_root = Path(output_moving_dir)

    t_overall = time.perf_counter()

    try:
        # ── [1] Load ─────────────────────────────────────────────────────
        _safe_call(on_stage, "loading")
        _safe_call(on_log, f"[{subject_id}] loading images...")
        t0 = time.perf_counter()
        fixed_image, moving_image, fixed_meta, moving_meta = load_paired_modalities(
            path_fixed      = fixed_path,
            modality_fixed  = modality_fixed,
            path_moving     = moving_path,
            modality_moving = modality_moving,
        )
        stages["load"] = time.perf_counter() - t0

        registered_fixed  = fixed_image
        registered_moving = moving_image

        # ── [2] Registration ─────────────────────────────────────────────
        if needs_registration:
            _safe_call(on_stage, "checking similarity")
            t0 = time.perf_counter()
            effective_mi_threshold = mi_threshold if skip_policy == "mi_cc" else None
            effective_cc_threshold = cc_threshold if skip_policy == "mi_cc" else None
            alignment_check = "geometry" if skip_policy == "geometry" else "physical_space"

            status_before = check_registration_status(
                fixed_image, moving_image,
                mi_threshold    = effective_mi_threshold,
                cc_threshold    = effective_cc_threshold,
                alignment_check = alignment_check,
            )
            stages["similarity_check"] = time.perf_counter() - t0
            result["metrics_before"] = {
                "mi":           status_before["metrics"]["mutual_information"],
                "cc":           status_before["metrics"]["cross_correlation"],
                "geometry_ok":  status_before["geometry_consistent"],
                "likely_aligned": status_before["likely_already_registered"],
            }
            _safe_call(
                on_log,
                f"[{subject_id}] pre-registration  "
                f"MI={_fmt(result['metrics_before']['mi'])}  "
                f"CC={_fmt(result['metrics_before']['cc'])}"
            )

            should_skip_registration = (
                skip_policy != "never"
                and bool(status_before["likely_already_registered"])
            )

            if should_skip_registration:
                _safe_call(on_stage, "saving original pair")
                _safe_call(
                    on_log,
                    f"[{subject_id}] registration skipped by {skip_policy} pre-check; "
                    "saving original fixed/moving images"
                )
                stages["registration"] = 0.0
                registered_fixed = sitk.Image(fixed_image)
                registered_moving = sitk.Image(moving_image)
                result["registration_skipped"] = True
                result["metrics_after"] = {
                    "mi":          status_before["metrics"]["mutual_information"],
                    "cc":          status_before["metrics"]["cross_correlation"],
                    "geometry_ok": status_before["geometry_consistent"],
                }
            else:
                _safe_call(on_stage, f"registering ({registration_backend.upper()})")
                t0 = time.perf_counter()
                reg_out = register_paired_modalities(
                    mod1_data                            = fixed_image,
                    mod2_data                            = moving_image,
                    backend                              = registration_backend,
                    transform_type                       = transform_type,
                    skip_registration_if_already_aligned = False,
                    similarity_mi_threshold              = effective_mi_threshold,
                    similarity_cc_threshold              = effective_cc_threshold,
                    pre_computed_status_before           = status_before,
                    pre_converted_fixed_ants             = status_before["fixed_ants"],
                    pre_converted_moving_ants            = status_before["moving_ants"],
                    verbose                              = verbose_ants,
                )
                stages["registration"] = time.perf_counter() - t0
                registered_fixed  = reg_out["registered_mod1_data"]
                registered_moving = reg_out["registered_mod2_data"]
                result["registration_skipped"] = bool(reg_out["registration_was_skipped"])
                result["metrics_after"] = {
                    "mi":          reg_out["registration_status_after"]["metrics"]["mutual_information"],
                    "cc":          reg_out["registration_status_after"]["metrics"]["cross_correlation"],
                    "geometry_ok": reg_out["registration_status_after"]["geometry_consistent"],
                }
            _safe_call(
                on_log,
                f"[{subject_id}] post-registration "
                f"MI={_fmt(result['metrics_after']['mi'])}  "
                f"CC={_fmt(result['metrics_after']['cc'])}"
                f"{'  (skipped)' if result['registration_skipped'] else ''}"
            )

            # Post-registration geometry verification.
            # Registration MUST leave the warped moving on the fixed image's
            # grid.  If it didn't — for any reason — we refuse to save,
            # because writing two NIfTI files with mismatched voxel grids
            # downstream of "registration" would silently produce garbage
            # for any tool that assumes they're co-registered.
            if result["registration_skipped"]:
                result["post_registration_geometry_ok"] = status_before["geometry_consistent"]
                result["post_registration_geometry_mismatches"] = status_before["geometry_mismatches"]
            else:
                geom_ok, geom_mismatches = _verify_post_registration_geometry(
                    registered_fixed, registered_moving
                )
                result["post_registration_geometry_ok"]         = geom_ok
                result["post_registration_geometry_mismatches"] = geom_mismatches
                if not geom_ok:
                    msg = (
                        "post-registration geometry check failed -- refusing to "
                        "save mismatched pair. Mismatches: "
                        + "; ".join(geom_mismatches)
                    )
                    _safe_call(on_log, f"[{subject_id}] {msg}")
                    raise RuntimeError(msg)

            # Save registered pair
            _safe_call(on_stage, "saving registered")
            t0 = time.perf_counter()
            fixed_meta  = update_metadata_geometry(
                fixed_meta,  registered_fixed,
                "Kept as fixed reference during ANTs registration",
            )
            moving_meta = update_metadata_geometry(
                moving_meta, registered_moving,
                "Registered (warped) onto fixed image using ANTs",
            )
            fixed_meta["output_orientation"]  = output_orientation
            moving_meta["output_orientation"] = output_orientation

            fx_img_path  = out_fx_root / f"{subject_id}_registered.nii.gz"
            fx_json_path = out_fx_root / f"{subject_id}_registered.nii.json"
            mv_img_path  = out_mv_root / f"{subject_id}_registered.nii.gz"
            mv_json_path = out_mv_root / f"{subject_id}_registered.nii.json"

            _write_nifti(registered_fixed,  fx_img_path,  output_orientation, compression_level)
            _write_nifti(registered_moving, mv_img_path,  output_orientation, compression_level)
            _write_sidecar(fixed_meta,  fx_json_path)
            _write_sidecar(moving_meta, mv_json_path)
            stages["save_registered"] = time.perf_counter() - t0
            result["outputs"]["fixed_registered"]  = str(fx_img_path)
            result["outputs"]["moving_registered"] = str(mv_img_path)

        # ── [3] Resampling ───────────────────────────────────────────────
        if needs_resampling:
            _safe_call(on_stage, "resampling")
            t0 = time.perf_counter()
            resampled_fixed, resampled_moving, _ref = resample_paired_modalities(
                registered_mod1_data     = registered_fixed,
                registered_mod2_data     = registered_moving,
                target_spacing           = target_spacing,
                target_size              = target_size,
                target_origin            = target_origin,
                default_pixel_value_mod1 = fill_fixed,
                default_pixel_value_mod2 = fill_moving,
            )
            stages["resampling"] = time.perf_counter() - t0

            _safe_call(on_stage, "saving resampled")
            t0 = time.perf_counter()
            fixed_meta  = update_metadata_geometry(
                fixed_meta,  resampled_fixed,
                "Resampled to user-defined reference grid with SimpleITK",
            )
            moving_meta = update_metadata_geometry(
                moving_meta, resampled_moving,
                "Resampled to user-defined reference grid with SimpleITK",
            )

            fx_img_path  = out_fx_root / f"{subject_id}_resampled.nii.gz"
            fx_json_path = out_fx_root / f"{subject_id}_resampled.nii.json"
            mv_img_path  = out_mv_root / f"{subject_id}_resampled.nii.gz"
            mv_json_path = out_mv_root / f"{subject_id}_resampled.nii.json"

            _write_nifti(resampled_fixed,  fx_img_path,  output_orientation, compression_level)
            _write_nifti(resampled_moving, mv_img_path,  output_orientation, compression_level)
            _write_sidecar(fixed_meta,  fx_json_path)
            _write_sidecar(moving_meta, mv_json_path)
            stages["save_resampled"] = time.perf_counter() - t0
            result["outputs"]["fixed_resampled"]  = str(fx_img_path)
            result["outputs"]["moving_resampled"] = str(mv_img_path)

        result["status"]   = "ok"
        result["duration"] = time.perf_counter() - t_overall
        return result

    except Exception as exc:
        result["status"]    = "failed"
        result["error"]     = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["duration"]  = time.perf_counter() - t_overall
        return result


# =============================================================================
# Checking entry point
# =============================================================================

# Valid check-mode choices for run_subject_checking.
_CHECK_MODES = {"geometry", "mi", "both"}


def run_subject_checking(
    subject_id:      str,
    fixed_path:      str,
    moving_path:     str,
    modality_fixed:  str,
    modality_moving: str,
    output_report_dir: str,
    check_mode:      str = "both",
    on_stage:        Optional[StageCallback] = None,
    on_log:          Optional[LogCallback]   = None,
) -> Dict[str, Any]:
    """
    Run the pre-registration similarity check for one paired subject.

    Parameters
    ----------
    check_mode : "geometry" | "mi" | "both"
        Which aspects of alignment to evaluate.
          * "geometry" — only voxel-grid consistency (size, spacing,
            origin, direction).  MI is not computed; fast.
          * "mi"       — only mutual information (requires loading
            both images but skips nothing else of substance).
          * "both"     — run both checks (default).

    Writes one JSON report per subject:
        output_report_dir/<subject_id>/pre_registration_check.json

    The returned dict's ``metrics_before`` key has fields ``mi`` / ``cc``
    populated only when they were computed; ``geometry_ok`` populated
    only when geometry was checked.
    """
    if check_mode not in _CHECK_MODES:
        raise ValueError(
            f"check_mode must be one of {sorted(_CHECK_MODES)}, "
            f"got {check_mode!r}"
        )

    result: Dict[str, Any] = {
        "subject_id":      subject_id,
        "mode":            "checking",
        "check_mode":      check_mode,
        "status":          "running",
        "metrics_before":  None,
        "metrics_after":   None,
        "stages":          {},
        "outputs":         {},
        "error":           None,
        "traceback":       None,
    }

    t_overall = time.perf_counter()

    try:
        _safe_call(on_stage, "loading")
        t0 = time.perf_counter()
        fixed_image, moving_image, _fx_meta, _mv_meta = load_paired_modalities(
            path_fixed      = fixed_path,
            modality_fixed  = modality_fixed,
            path_moving     = moving_path,
            modality_moving = modality_moving,
        )
        result["stages"]["load"] = time.perf_counter() - t0

        # Always compute the cheap geometry comparison — we want it in
        # the JSON report regardless of mode — but only drive the verdict
        # from it when check_mode asks for it.
        _safe_call(on_stage, "checking geometry")
        t0 = time.perf_counter()
        geom_ok, geom_mismatches = _verify_post_registration_geometry(
            fixed_image, moving_image
        )
        result["stages"]["geometry_check"] = time.perf_counter() - t0

        mi_val: Optional[float] = None
        cc_val: Optional[float] = None
        mi_raw: Optional[float] = None
        cc_raw: Optional[float] = None
        fixed_geom  = None
        moving_geom = None

        if check_mode in {"mi", "both"}:
            # Delegate to check_registration_status for MI/CC + full
            # geometry records.  No thresholds are passed — the verdict
            # is informational.
            _safe_call(on_stage, "computing MI/CC")
            t0 = time.perf_counter()
            status = check_registration_status(
                fixed_image, moving_image,
                mi_threshold    = None,
                cc_threshold    = None,
                alignment_check = "physical_space",
            )
            result["stages"]["mi_cc"] = time.perf_counter() - t0
            mi_val      = status["metrics"]["mutual_information"]
            cc_val      = status["metrics"]["cross_correlation"]
            mi_raw      = status["metrics"]["mutual_information_raw"]
            cc_raw      = status["metrics"]["cross_correlation_raw"]
            fixed_geom  = status["fixed_geometry"]
            moving_geom = status["moving_geometry"]
        else:
            # Geometry-only mode: build a minimal geometry record
            # without the sitk->ants conversion cost.
            fixed_geom  = image_geometry_dict(fixed_image)
            moving_geom = image_geometry_dict(moving_image)

        # Decide the per-mode verdict.
        if check_mode == "geometry":
            verdict = bool(geom_ok)
        elif check_mode == "mi":
            # With no MI threshold configured, "likely aligned" is not
            # really meaningful -- report None so the user knows no
            # threshold-based decision was made.
            verdict = None
        else:  # both
            verdict = bool(geom_ok)  # geometry is authoritative for alignment

        metrics = {
            "mi":                  mi_val,
            "cc":                  cc_val,
            "mi_raw":              mi_raw,
            "cc_raw":              cc_raw,
            "geometry_ok":         geom_ok if check_mode != "mi" else None,
            "geometry_mismatches": geom_mismatches if check_mode != "mi" else [],
            "likely_aligned":      verdict,
        }
        result["metrics_before"] = metrics

        report = {
            "subject_id":          subject_id,
            "fixed_path":          fixed_path,
            "moving_path":         moving_path,
            "modality_fixed":      modality_fixed,
            "modality_moving":     modality_moving,
            "check_mode":          check_mode,
            "metrics":             metrics,
            "fixed_geometry":      fixed_geom,
            "moving_geometry":     moving_geom,
        }
        out_dir  = Path(output_report_dir) / subject_id
        out_path = out_dir / "pre_registration_check.json"
        _write_sidecar(report, out_path)
        result["outputs"]["report"] = str(out_path)

        parts = []
        if metrics["geometry_ok"] is not None:
            parts.append(f"geometry_ok={metrics['geometry_ok']}")
        if metrics["mi"] is not None:
            parts.append(f"MI={_fmt(metrics['mi'])}")
        if metrics["cc"] is not None:
            parts.append(f"CC={_fmt(metrics['cc'])}")
        _safe_call(on_log, f"[{subject_id}] " + "  ".join(parts))

        result["status"]   = "ok"
        result["duration"] = time.perf_counter() - t_overall
        return result

    except Exception as exc:
        result["status"]    = "failed"
        result["error"]     = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["duration"]  = time.perf_counter() - t_overall
        return result


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:+.4f}"


if __name__ == "__main__":
    raise SystemExit(
        "Import and call run_subject_processing / run_subject_checking "
        "from another script."
    )
