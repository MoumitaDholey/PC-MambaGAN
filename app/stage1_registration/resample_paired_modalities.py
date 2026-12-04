from __future__ import annotations

from typing import Optional, Tuple

import SimpleITK as sitk

from image_common import compute_center_physical_point, mat_vec_mul


def build_reference_image(
    reference_like: sitk.Image,
    target_spacing: Tuple[float, float, float],
    target_size: Tuple[int, int, int],
    target_origin: Optional[Tuple[float, float, float]] = None,
) -> sitk.Image:
    if reference_like.GetDimension() != 3:
        raise ValueError("Only 3D images are supported.")

    direction = tuple(float(v) for v in reference_like.GetDirection())
    if target_origin is None:
        center = compute_center_physical_point(reference_like)
        half_extent = (
            0.5 * (target_size[0] - 1) * target_spacing[0],
            0.5 * (target_size[1] - 1) * target_spacing[1],
            0.5 * (target_size[2] - 1) * target_spacing[2],
        )
        offset = mat_vec_mul(direction, half_extent)
        origin = (
            center[0] - offset[0],
            center[1] - offset[1],
            center[2] - offset[2],
        )
    else:
        origin = tuple(float(v) for v in target_origin)

    reference = sitk.Image(list(target_size), sitk.sitkFloat32)
    reference.SetSpacing(tuple(float(v) for v in target_spacing))
    reference.SetOrigin(origin)
    reference.SetDirection(direction)
    return reference


def resample_paired_modalities(
    registered_mod1_data: sitk.Image,
    registered_mod2_data: sitk.Image,
    target_spacing: Tuple[float, float, float],
    target_size: Tuple[int, int, int],
    target_origin: Optional[Tuple[float, float, float]] = None,
    interpolator_mod1: int = sitk.sitkLinear,
    interpolator_mod2: int = sitk.sitkLinear,
    default_pixel_value_mod1: float = -1024.0,
    default_pixel_value_mod2: float = 0.0,
) -> Tuple[sitk.Image, sitk.Image, sitk.Image]:
    fixed  = sitk.Cast(registered_mod1_data, sitk.sitkFloat32)
    moving = sitk.Cast(registered_mod2_data, sitk.sitkFloat32)

    reference = build_reference_image(
        reference_like = fixed,
        target_spacing = target_spacing,
        target_size    = target_size,
        target_origin  = target_origin,
    )

    identity = sitk.Transform(3, sitk.sitkIdentity)
    resampled_mod1 = sitk.Resample(
        fixed,
        reference,
        identity,
        interpolator_mod1,
        default_pixel_value_mod1,
        sitk.sitkFloat32,
    )
    resampled_mod2 = sitk.Resample(
        moving,
        reference,
        identity,
        interpolator_mod2,
        default_pixel_value_mod2,
        sitk.sitkFloat32,
    )
    return resampled_mod1, resampled_mod2, reference


if __name__ == "__main__":
    raise SystemExit("Import and call resample_paired_modalities(...) from another script.")