"""
registration_backends.py
========================
Single dispatcher that routes registration calls to either the ANTs-
based backend (``register_ants``) or the pure-SimpleITK backend
(``register_sitk``), based on a string identifier.

Both backends share the same public function signature and return-dict
keys, so the rest of the pipeline does not need to know which one is
running — only this module does.

Public API
----------
    REGISTRATION_BACKENDS                 -> tuple of valid backend ids
    register_paired_modalities(...)        -> dict (same shape, both backends)
"""

from __future__ import annotations

from typing import Any, Dict

import SimpleITK as sitk

# Both implementations expose register_paired_modalities with matching
# signatures.  We import them lazily inside the dispatcher to keep
# import-time cost low (the ANTs import in particular is heavy).

REGISTRATION_BACKENDS = ("ants", "sitk")
DEFAULT_BACKEND       = "ants"


def register_paired_modalities(
    mod1_data: sitk.Image,
    mod2_data: sitk.Image,
    *,
    backend: str = DEFAULT_BACKEND,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Run paired-modality registration with the requested *backend*.

    Parameters
    ----------
    backend : "ants" | "sitk"
        Which implementation to call.  All other keyword arguments are
        forwarded unchanged.  Backend-specific options that the
        receiving backend does not understand are either logged and
        ignored (sitk) or accepted as **registration_kwargs and passed
        through to ants.registration (ants).
    """
    if backend not in REGISTRATION_BACKENDS:
        raise ValueError(
            f"Unknown registration backend: {backend!r}. "
            f"Valid options: {REGISTRATION_BACKENDS}"
        )

    if backend == "ants":
        from register_ants import register_paired_modalities as _ants_register
        return _ants_register(mod1_data, mod2_data, **kwargs)

    # backend == "sitk"
    from register_sitk import register_paired_modalities as _sitk_register
    # The SimpleITK backend doesn't use the pre-converted ANTsImages
    # (it has no ANTs dependency) — it accepts and ignores them for
    # signature compatibility.  No filtering needed here.
    return _sitk_register(mod1_data, mod2_data, **kwargs)


if __name__ == "__main__":
    raise SystemExit(
        "Import register_paired_modalities(..., backend=...) from another script."
    )
