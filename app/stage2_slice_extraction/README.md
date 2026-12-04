# Stage 2 — RAS Axial Slice Extractor, Paired Merger and Dataset Splitter

Tkinter GUI that turns paired 3D volumes into 2D training images for
PC-MambaGAN.

1. Finds every image series under an input root.
2. Reorients each volume to **RAS** and saves its axial slices as validated,
   uncompressed 8-bit grayscale PNGs.
3. Optionally merges same-name slices from two modalities into side-by-side
   `256 × 512` PNGs.
4. Optionally splits the merged images into train/val/test folders.

Supported inputs: DICOM series (including nested folders), NIfTI (`.nii`,
`.nii.gz`), NRRD/NHDR, MHA/MHD, Analyze, and other 3D volumes SimpleITK can read.

## Install and run

```bash
pip install -r requirements.txt
python run_app.py
```

## Input layout

The **Folder layout** option detects either layout automatically (`auto`) or
can be forced:

```text
modality_first                         subject_first
input_root/                            input_root/
  CT/                                    subject_001/
    subject_001/   (or subject_001.nii.gz)    CT/ or *_CT.nii.gz or DICOM
    subject_002/                              PET/ or *_PET.nii.gz or DICOM
  PET/                                   subject_001_CT.nii.gz   (loose files)
    subject_001/                         subject_001_PET.nii.gz
    subject_002/
```

- **modality_first:** the modality comes from the folder name.
- **subject_first:** the modality comes from the file or folder name, or from
  the DICOM Modality tag.

**Modality keywords** (for example `CT,PET`) limits the run to those modalities.
Leave it blank to accept any known modality name.

## Workflow modes

| Operation | Steps |
|---|---|
| Slice extraction only | Extract axial slices for every detected series |
| ExtractionCumMerge | Extract, merge, then split (tick **Split** to include the split) |

Slices are named `<subject>_<index>.png` (`subject_prefix`, default) or by index
only (`strict_index`).

## Normalization

Each volume is mapped to [0, 255]. **Scan series** sets a default per modality,
which can be changed for the two selected modalities with **Norm M1** and
**Norm M2**.

| Modality | Default (`auto`) |
|---|---|
| CT | Clip to the 0.5th–99.5th percentile of HU, bounded to [−1024, 3071] |
| MRI | Clip to the 1st–99th percentile of non-zero voxels |
| PET | Clip to 0 – 99.9th percentile of non-zero voxels |
| Other modalities | Volume min–max |

The clip range is computed once per volume, so every slice of a volume shares
the same intensity scale. Stage 3 uses the same rules at inference time.

Other modes that can be selected:

| Mode | Meaning |
|---|---|
| `slice_minmax` | Each slice scaled independently to [0, 255] |
| `window` | Clip to the manual window min/max, then scale |
| `zscore` | Volume mean/std, z-scores clipped to [−3, 3], then scaled |
| `volume_minmax` | Whole-volume min/max for all slices |

## Paired merge

After **Scan series**, choose **Modality 1**, **Modality 2**, and which of them
goes on the **Left image** and the **Right image**. The two must differ.

- Only slices with the **same file name** in both modality folders are merged.
- Slices present in only one modality are skipped and listed as
  `skipped_unmatched` in the merge log.
- Each pair is classified as black, white or mixed (with the black/white
  threshold). Only pairs where both slices are mixed are merged; the rest are
  skipped and recorded.
- Each slice is resized to 256 × 256 and the pair is saved as one 256 × 512 PNG.

Outputs: merged PNGs plus `merge_log.json` and `merge_log.csv`.

## Dataset split

Ratios (default 0.8 / 0.1 / 0.1) are editable and must sum to 1.0.

| Split level | Behaviour |
|---|---|
| `patient` (default) | All slices of a subject go to the same subset, so no subject spans two subsets |
| `slice` | Slices are split individually |

`splitfolders` is used when installed; otherwise a deterministic built-in
split is used.

```text
split_output/
├── train/  val/  test/
├── split_log.json
├── patient_split.csv
└── dataset_map.csv / dataset_map.json   (per-slice subject, original index and z position)
```

## PNG safety checks

Every PNG is written through a temporary file, reopened and checked (format,
mode, shape, dtype and pixel values). Existing files are never overwritten, and
duplicate names within a run are detected. Any failure stops the run.

## Output checklist

After a run, verify:

1. Every modality folder exists under the slice output root.
2. `slice_index_map.json` exists at the root and inside each modality folder.
3. The orientation recorded in the JSON is `RAS`.
4. In merge mode, `merge_log.json` and `merge_log.csv` exist and merged images are 256 × 512.
5. The left/right order in `merge_log.json` matches the GUI selection.
6. The split output contains `train`, `val` and `test`, and `split_log.json` reports the counts.

## Pairing report

`check_pairing.py` prints a per-subject slice-count report for an exported
slice folder and writes `pairing_report.csv`. Set `SLICE_ROOT`, `MODALITY_A`
and `MODALITY_B` in its config block, then run:

```bash
python check_pairing.py
```
