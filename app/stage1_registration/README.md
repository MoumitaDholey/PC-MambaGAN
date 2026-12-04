# Stage 1 — Paired-Modality Registration & Resampling

Desktop GUI (PyQt6) that drives a SimpleITK + ANTsPy
registration / resampling pipeline across an entire study of paired
subjects (e.g. CT + PET, T1 + T2) without blocking.

## Features

- **Batch crawling** — point at a root folder; the app finds every
  subject ID that exists under both modality subdirectories and pairs
  them automatically.  Subjects can be folders or files interchangeably.
- **Handles multiple formats** — DICOM series (directories), NIfTI
  (`.nii` / `.nii.gz`), NRRD, MetaImage, Analyze, GIPL.
- **Two registration backends** — the GUI lets you pick between
  *ANTs* (the default; widest transform vocabulary including SyN) and
  *SimpleITK* (pure-SimpleITK implementation, no ANTsPy dependency
  required for the registration step itself).  Both backends produce
  outputs with identical voxel geometry — the warped moving image is
  always on the fixed image's grid.
- **Three processing modes** — Registration only / Resampling only /
  Both.
- **Three checking modes** — *Only geometry* (fast voxel-grid check,
  skips MI), *Only MI* (mutual-information + CC), *Both* (default).
  Writes one JSON report per subject.
- **Post-registration geometry gate** — after registration, the pipeline
  verifies that the warped moving image matches the fixed image's
  voxel grid (size, spacing, origin, direction).  If the check fails
  the subject is marked failed and **no NIfTI is written**, preventing
  silently-misaligned output.
- **Non-blocking UI** — all work runs in a `QThread`; the window
  never freezes.  Progress bar, live stage labels, colour-coded status
  per subject, and a scrollable log update in real time.
- **CSV export** of per-subject results.
- **Mirrored output tree** — the output directory mimics the input
  layout: `output_dir/<modality>/<subject_id>/fixed_registered.nii.gz`
  etc., with JSON metadata sidecars next to each NIfTI.

## Registration backends

The GUI's *Setup* tab exposes a **Registration backend** radio pair
when registration is part of the task (Registration only / Both):

| Backend | When to pick it | Notes |
|---------|-----------------|-------|
| **ANTs** *(default)* | You need SyN deformable registration with ANTs' exact algorithm; you already have ANTsPy installed. | Widest transform vocabulary; well-validated for clinical CT/PET/MRI. |
| **SimpleITK** | You want fewer dependencies, or ANTsPy installation is problematic. | Linear (translation/rigid/similarity/affine) transforms map directly to `ImageRegistrationMethod` with Mattes MI + multi-resolution pyramid. SyN-family names map to `FastSymmetricForcesDemonsRegistrationFilter` after a rigid pre-alignment — conceptually similar, mathematically different from ANTs SyN. |

Both backends accept the same transform names so switching between
them is a one-click change; nothing else in the workflow needs
adjusting.

## Expected input layout

Each entry under a modality folder may be **either** a subject folder
**or** a medical-image file directly:

```
INPUT_DIR/
├── CT/                             ← "fixed" modality folder
│   ├── patient_001/                ← folder: DICOM series or single image file inside
│   ├── patient_002.nii.gz          ← file:   subject_id = "patient_002"
│   └── patient_003.nrrd            ← file:   subject_id = "patient_003"
└── PET/                            ← "moving" modality folder
    ├── patient_001.nii.gz          ← file layout on this side
    ├── patient_002/                ← folder layout on this side
    └── patient_003.nii.gz
```

A subject can appear as a folder in one modality and as a file in the
other — the only thing that must match is the **subject ID** (the folder
name, or the filename with its medical-image extension stripped).
``.nii.gz`` and ``.gipl.gz`` are handled as compound extensions (so
``patient_001.nii.gz`` → subject_id ``patient_001``).

Paired subjects are processed.  Subjects that exist on only one side
are reported but not processed.

## Install

```bash
pip install -r requirements.txt
```

Main dependencies:

- **PyQt6** ≥ 6.5 — GUI
- **SimpleITK** ≥ 2.2 — I/O, resampling, geometry
- **antspyx** ≥ 0.4 — registration
- **numpy** ≥ 1.22

ANTsPy ships wheels for common Python versions on Windows / Linux /
macOS; see its project page if the default `pip install` has trouble.

## Run

```bash
python app.py
```

Then:

1. **Setup tab**
   - Pick the input root directory.  The Fixed / Moving dropdowns
     auto-populate with whatever subdirectories exist inside.
   - Pick the output directory.
   - Pick Fixed and Moving modalities.
   - Choose **Processing** or **Checking**.
   - For Processing, pick Registration / Resampling / Both, transform,
     target grid (if resampling), orientation.
   - Click **Scan Subjects**.
2. **Subjects tab**
   - Review the paired-subject table.  Uncheck any you want to skip.
   - Click **Run**.  Progress is shown in the status bar; each row's
     status cell turns amber (running) → green (ok) or red (failed).
   - **Stop** is available between subjects; ANTs itself cannot be
     interrupted mid-registration, so a stop request takes effect once
     the current subject finishes.
3. **Log tab** — live stdout + worker events, bounded to 20 000 lines.

## Output layout

```
OUTPUT_DIR/
├── CT/
│   ├── patient_001/
│   │   ├── fixed_registered.nii.gz         (+ .nii.json sidecar)
│   │   └── fixed_resampled.nii.gz          (+ .nii.json sidecar)
│   └── ...
├── PET/
│   ├── patient_001/
│   │   ├── moving_registered.nii.gz        (+ .nii.json sidecar)
│   │   └── moving_resampled.nii.gz         (+ .nii.json sidecar)
│   └── ...
```

In **Checking** mode a single `pre_registration_check.json` per
subject is written under `OUTPUT_DIR/<subject_id>/` (no images).

## Module map

| File                            | Role                                                         |
|---------------------------------|--------------------------------------------------------------|
| `app.py`                        | Entry point — launches Qt app + main window.                 |
| `main_window.py`                | Main GUI: tabs, subjects table, progress, log.               |
| `worker.py`                     | `QThread` subclass that iterates subjects and emits signals. |
| `pipeline_runner.py`            | Subject-level wrapper returning structured result dicts.     |
| `subject_crawler.py`            | Discovers paired subjects across modality folders.           |
| `load_paired_modalities.py`     | Load + LPS reorient + metadata extraction.                   |
| `registration_similarity.py`    | MI / CC metrics + sitk ↔ ants conversions.                   |
| `register_ants.py`              | ANTs registration backend.                                   |
| `register_sitk.py`              | Pure-SimpleITK registration backend (same public contract).  |
| `registration_backends.py`      | Tiny dispatcher that routes to the chosen backend.           |
| `resample_paired_modalities.py` | Build reference grid + resample pair.                        |
| `image_common.py`               | Shared utilities (DICOM tags, format detection, reorient).   |

## Packaging as a standalone executable (optional)

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --name PairedModalityRegistration app.py
```

`ants`'s binary deps sometimes require `--collect-all ants` to be
bundled.  The first launch of the packaged exe may take a few extra
seconds as ITK warms up.
