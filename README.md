# PC-MambaGAN: Parallel Contextual Mamba for Cross-Modality Medical Image Synthesis

Official PyTorch implementation of **PC-MambaGAN**, from the paper:

> **PC-MambaGAN: Parallel contextual mamba for cross-modality medical image synthesis**
> Moumita Dholey, Sanjoy Chatterjee, Rosina Ahmed, Jayanta Mukherjee
> *Expert Systems with Applications*, vol. 336, 135092, 2027.
> [[Paper]](https://www.sciencedirect.com/science/article/pii/S0957417426039941) · [[DOI: 10.1016/j.eswa.2026.135092]](https://doi.org/10.1016/j.eswa.2026.135092)

PC-MambaGAN is a deterministic, single-pass adversarial framework for paired cross-modality medical image synthesis. It has been evaluated on MRI ↔ CT (Gold Atlas) and PET ↔ CT (QIN-Breast and an in-house breast PET/CT cohort) translation.

**Highlights** (from the paper)

- Highest PSNR in 6 of 8 translation directions, and best on all three fidelity metrics (PSNR, SSIM, MS-SSIM) in 5 of them, averaging about 33 dB PSNR.
- Better than the convolutional and diffusion baselines on every metric in all 8 directions, and better than I2I-Mamba in 23 of 24 metric–direction comparisons.
- 34.2M parameters (one-third of I2I-Mamba), 0.15 GB peak activation memory, and about 31 ms per 256 × 256 slice on a single consumer GPU.

The repository also includes a set of desktop applications (`app/`) that cover the full workflow around the network: preparing paired volumes, extracting training slices, generating synthetic 3D volumes with a trained model, and checking them against the originals. See [End-to-end pipeline applications](#end-to-end-pipeline-applications-app).

> **Note:** This repository is forked from [I2I-Mamba](https://github.com/icon-lab/I2I-Mamba) and has been fully reworked. The training/testing interface (`train.py`, `test.py`, command-line options, dataset format) follows I2I-Mamba. The network, scanning strategy, fusion modules and loss functions are new.

---

## Contents

- [Method overview](#method-overview)
- [Requirements](#requirements)
- [Dataset preparation](#dataset-preparation)
- [Training](#training)
- [Testing](#testing)
- [End-to-end pipeline applications (`app/`)](#end-to-end-pipeline-applications-app)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

---

## Method overview

- **Generator.** A convolutional encoder–decoder with an interleaved bottleneck, adapted from I2I-Mamba's *episodic* bottleneck. Ten bottleneck stages alternate **PC-Mamba blocks** with MobileNetV3 refinement stages.
- **PC-Mamba block**
  - **Bidirectional square-scan SSM.** Tokens are traversed in Chebyshev-radius shells (concentric squares), forward and reverse. This keeps spatially neighbouring pixels close in the scan sequence.
  - **Frequency-Aware Channel Fusion (FACF).** Mixes channels in the Fourier domain, using EinFFT-based spectral fusion.
  - **Selective Feature Modulation Aggregation Module (SFMAM).** Cross-gates the parallel local (convolutional) and global (state-space) branches for adaptive local–global integration.
- **Training objective.** Combines adversarial, L1, MS-SSIM and feature-matching losses with a **Gray-Level Hessian Co-occurrence Matrix (GLHCM)** texture loss, which captures curvature-aware texture.

---

## Requirements

The environment is the same as I2I-Mamba's:

```
python >= 3.8.13
cuda   >= 11.6
torch >= 2.2
torchvision >= 0.17
mamba-ssm == 1.1.3
visdom
dominate
scikit-image
h5py
scipy
ml_collections
```

`mamba-ssm` needs a CUDA-capable GPU and a matching CUDA toolkit. See the [mamba repository](https://github.com/state-spaces/mamba) for installation help.

The applications in `app/` have their own, lighter requirements; see [Installing the applications](#installing-the-applications).

---

## Dataset preparation

Prepare datasets **exactly as described in the [I2I-Mamba repository](https://github.com/icon-lab/I2I-Mamba)**. Use its `data_preparetion/dataprep_one_to_one.py` script for one-to-one tasks. In summary:

1. Choose subjects and split them into train / val / test **at the patient level**, so that no subject appears in more than one split.
2. Extract 2D cross-sections from each co-registered 3D volume.
3. Normalise each 2D slice before training and before computing metrics.
4. Save each slice as one PNG with the **source on the left and the target on the right**, 512 × 256 px for one-to-one synthesis.
5. Give each slice the same filename in the corresponding folders.

Expected layout:

```
datasets/
└── <DATASET>/
    └── <SOURCE>_<TARGET>/        # e.g. T1_CT, PET_CT
        ├── train/
        │   ├── 0001.png
        │   └── ...
        ├── val/
        └── test/
```

With `--which_direction AtoB` the model learns **left → right** (source → target). Use `--which_direction BtoA` for the reverse direction on the same data.

As an alternative to the I2I-Mamba script, the [Stage 1](#stage-1--registration-and-resampling) and [Stage 2](#stage-2--axial-slice-extraction) applications produce this format from raw DICOM or NIfTI scans. Point the Stage 2 split output at `datasets/<DATASET>/<SOURCE>_<TARGET>/`.

**Datasets used in the paper**

| Dataset | Modalities | Directions |
|---|---|---|
| Gold Atlas | T1-MRI, T2-MRI, CT | T1 ↔ CT, T2 ↔ CT |
| QIN-Breast (TCIA) | PET, CT | PET ↔ CT |
| In-house breast PET/CT (HYPORT, HYPORT-B) | PET, CT | PET ↔ CT |

The in-house cohort is not publicly available.

---

## Training

Set your paths and experiment name first:

```bash
DATA_ROOT=datasets/GoldAtlas/T1_CT     # folder containing train/ val/ test/
EXPNAME=pcmambagan_goldatlas_t1_ct
CKPT_DIR=checkpoints
BS=1                                    # batch size
```

Then train:

```bash
python3 train.py \
  --dataroot "${DATA_ROOT}/" \
  --name "${EXPNAME}" \
  --gpu_ids 0 \
  --model i2i_mamba_one \
  --which_model_netG i2i_mamba \
  --which_direction AtoB \
  --lambda_A 10 \
  --dataset_mode aligned \
  --norm batch \
  --pool_size 0 \
  --output_nc 1 \
  --input_nc 1 \
  --loadSize 256 \
  --fineSize 256 \
  --niter 100 \
  --niter_decay 100 \
  --save_epoch_freq 5 \
  --checkpoints_dir "${CKPT_DIR}" \
  --display_id 0 \
  --lr 0.0001 \
  --batchSize "${BS}"
```

Key arguments:

| Argument | Meaning |
|---|---|
| `--which_direction` | `AtoB` = left image → right image; `BtoA` = the reverse |
| `--lambda_A` | Weight of the L1 reconstruction loss |
| `--niter` / `--niter_decay` | Epochs at constant learning rate / epochs with linearly decaying learning rate (200 epochs in total here) |
| `--lr` | Initial learning rate |
| `--save_epoch_freq` | Checkpoint saving frequency, in epochs |
| `--display_id 0` | Turns off visdom visualisation |

The model and generator names (`i2i_mamba_one`, `i2i_mamba`) are kept from I2I-Mamba for interface compatibility. In this repository they build the PC-MambaGAN network.

---

## Testing

```bash
TEST_DIR=results

python3 test.py \
  --dataroot "${DATA_ROOT}/" \
  --name "${EXPNAME}" \
  --gpu_ids 0 \
  --model i2i_mamba_one \
  --which_model_netG i2i_mamba \
  --which_direction AtoB \
  --dataset_mode aligned \
  --norm batch \
  --phase test \
  --output_nc 1 \
  --input_nc 1 \
  --how_many 10000 \
  --serial_batches \
  --fineSize 256 \
  --loadSize 256 \
  --results_dir "${TEST_DIR}" \
  --checkpoints_dir "${CKPT_DIR}"
```

| Argument | Meaning |
|---|---|
| `--results_dir` | Where synthesised images are written |
| `--how_many` | Maximum number of test images to process |
| `--serial_batches` | Keeps test images in order |
| `--which_epoch` | *(optional)* Checkpoint to load, e.g. `200` or `latest` (default) |

Use the same `--which_direction` at test time as at training time.

`test.py` works on 2D slices. To produce full 3D synthetic volumes from a trained model and compare them with the originals, use the applications below.

---

## End-to-end pipeline applications (`app/`)

Four desktop applications cover the workflow around the network, from raw paired scans to a voxel-level comparison of synthetic and original volumes. Each stage's output is the next stage's input.

```mermaid
flowchart LR
    A[Paired scans<br/>DICOM / NIfTI] --> S1[Stage 1<br/>Register + resample]
    S1 --> S2[Stage 2<br/>Axial slice extraction]
    S2 --> T[train.py<br/>PC-MambaGAN training]
    S1 --> S3[Stage 3<br/>Inference +<br/>3D reconstruction]
    T --> S3
    S3 --> S4[Stage 4<br/>Concordance-Discordance viewer]
    S1 --> S4
```

| Stage | Folder | Purpose | Start with |
|---|---|---|---|
| 1 | `app/stage1_registration/` | Put both modalities of each subject on one shared voxel grid | `python app.py` |
| 2 | `app/stage2_slice_extraction/` | Export axial PNG slices, merge pairs, split train/val/test | `python run_app.py` |
| 3 | `app/stage3_gan_synthesis/` | Run a trained PC-MambaGAN on test subjects and rebuild 3D NIfTI volumes | see [Stage 3](#stage-3--inference-and-3d-reconstruction) |
| 4 | `app/stage4_concordance_viewer/` | Compare original and synthetic volumes | `python main_window.py` |

### Installing the applications

Each stage has its own `requirements.txt`. Install the ones you need:

```bash
pip install -r app/stage1_registration/requirements.txt     # PyQt6, SimpleITK, ANTsPy
pip install -r app/stage2_slice_extraction/requirements.txt  # SimpleITK, pydicom, Pillow, split-folders
pip install -r app/stage3_gan_synthesis/requirements.txt     # SimpleITK, OpenCV, Pillow (+ the PC-MambaGAN environment)
pip install -r app/stage4_concordance_viewer/requirements.txt  # PyQt5, pyqtgraph, PyVista, SimpleITK
```

Stages 2 and 3 use Tkinter, which ships with most Python installs (on Debian/Ubuntu: `apt install python3-tk`). Stages 1, 2 and 4 run from inside their own folder; Stage 3 runs from the repository root.

### Stage 1 — Registration and resampling

A paired network learns a slice-to-slice mapping, so slice *z* of one modality must show the same anatomy as slice *z* of the other. Stage 1 registers the moving modality onto the fixed one and resamples both onto a common grid, giving every subject two volumes with identical shape, spacing, origin and orientation.

**Input.** Each entry under a modality folder can be a subject folder (a DICOM series or one image file) or an image file directly. Subjects are paired by ID.

```text
input_dir/
├── CT/                 fixed modality
│   ├── patient_001/
│   └── patient_002.nii.gz
└── PET/                moving modality
    ├── patient_001.nii.gz
    └── patient_002/
```

**Options.**
- **Task:** Processing (registration, resampling, or both) or Checking (geometry and/or mutual information; writes a JSON report and no images).
- **Backend:** ANTs (default) or SimpleITK.
- **Transform:** for example Rigid or Affine.
- **Target grid and output orientation:** RAS or LPS.

After registration, the warped image is checked against the fixed image's grid; a subject that fails is not written.

**Output.**

```text
output_dir/
├── CT/   <subject_id>_registered.nii.gz, <subject_id>_resampled.nii.gz (+ .nii.json sidecars)
└── PET/  <subject_id>_registered.nii.gz, <subject_id>_resampled.nii.gz (+ .nii.json sidecars)
```

These paired NIfTIs, in physical units (HU for CT, SUV or activity for PET, native intensity for MRI), are the **original volumes** used by every later stage. Details: [`app/stage1_registration/README.md`](app/stage1_registration/README.md).

### Stage 2 — Axial slice extraction

The slicer reorients each volume to RAS and saves its axial slices as 8-bit uncompressed grayscale PNGs. In **ExtractionCumMerge** mode it then builds the training set in the format described in [Dataset preparation](#dataset-preparation):

1. **Extract:** writes `output/<MODALITY>/<subject>_<index>.png` plus `slice_index_map.json`.
2. **Merge:** slices with the same file name in both modalities become one 256 × 512 PNG, with the left and right modality chosen in the GUI. All-black or all-white slices, and slices present in only one modality, are skipped and logged.
3. **Split:** train/val/test with editable ratios, by patient (default) or by slice. Writes `dataset_map.csv` and `patient_split.csv`.

**Input.** Either `input_root/<MODALITY>/<subject>/...` (files directly under the modality folder also work, as Stage 1 writes them) or `input_root/<subject>/...`, with the modality taken from file names or the DICOM Modality tag. Point it at a folder holding only the volumes to be sliced, for example only the `*_resampled.nii.gz` files.

**Normalization.** By default, each volume is mapped to [0, 255] with one clip range for the whole volume:

| Modality | Clip range (per volume) |
|---|---|
| CT | 0.5th to 99.5th percentile of HU, bounded to [−1024, 3071] |
| MRI | 1st to 99th percentile of non-zero voxels |
| PET | 0 to 99.9th percentile of non-zero voxels |

Stage 3 applies the same rules at inference time, so training and inference slices are normalized identically. Other modes and all options: [`app/stage2_slice_extraction/README.md`](app/stage2_slice_extraction/README.md).

### Stage 3 — Inference and 3D reconstruction

Stage 3 runs a trained PC-MambaGAN on a test subject's slices in both directions (M1→M2 and M2→M1), then rebuilds each generated modality as a 3D NIfTI with the original's spacing, origin and orientation.

The scripts load the network through this repository's `options`, `data` and `models` packages, so run them from the repository root with the root on `PYTHONPATH`:

```bash
PYTHONPATH=. python app/stage3_gan_synthesis/gan_reconstruction_gui.py
```

| Script | Use it for |
|---|---|
| `gan_reconstruction_gui.py` | One subject: choose the two NIfTIs and their modalities |
| `gan_batch_reconstruction_gui.py` | Many subjects: one input root, one sub-folder per subject |
| `gan_batch_reconstruction_cli.py` | Same as the batch GUI without a GUI; edit the `CONFIG` block at the top first |

**Models.** The checkpoints root is your `--checkpoints_dir`, holding one folder per trained experiment (`--name`). Choose one model per direction. Inference uses the same settings as [Testing](#testing) (`i2i_mamba_one`, `batch` norm, 1 channel, 256 × 256), with the `latest` checkpoint.

**Batch input.** Each subject sub-folder must contain exactly two NIfTIs whose file names contain the modality as a separate token, for example `patient_001_CT.nii.gz` and `patient_001_PET.nii.gz`. Recognized tokens include `ct`, `pet`/`pt`, and `mri`/`mr`/`t1`/`t2`/`flair`.

**What one run does, per subject:**

1. Load both NIfTIs and check that they share geometry.
2. Normalize each volume and extract its axial slices.
3. Run M1→M2 on M1's slices, then M2→M1 on M2's slices.
4. Resize each generated slice back to the original in-plane size.
5. Stack the slices along Z and write the volume with the original geometry.

All-black or all-white input slices are not sent to the network. They are filled from the paired original slice (default) or with a constant black/white value.

**Output formats.**

| Format | File | Values | Written by |
|---|---|---|---|
| Inverse-scaled NIfTI (default) | `synthetic_<TGT>_from_<SRC>_RAS.nii.gz` | Physical units of the target modality | All three scripts |
| Raw uint8 NIfTI | `synthetic_<TGT>_from_<SRC>_RAS_uint8.nii.gz` | Network output, 0–255 | Single-subject GUI |
| Raw 0–255 NIfTI | `synthetic_<TGT>_from_<SRC>_RAS_raw_0_255.nii.gz` | Network output, 0–255 | Batch GUI and CLI |
| NumPy slice stack | `slices_<TGT>_from_<SRC>.npz` | Network output, 0–255, plus metadata | Single-subject GUI |

Inverse scaling maps each generated value back with the target volume's own clip range: `physical = u8 × (clip_max − clip_min) / 255 + clip_min`. The batch tools also save each normalized original as `<name>_normalized.nii.gz`, and the CLI can export per-modality PNGs.

To read a NumPy output:

```python
import json, numpy as np
z = np.load("slices_PET_from_CT.npz")
volume = z["slices"]                                       # uint8, (Z, Y, X)
meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))  # geometry, rules, skipped slices
```

**Output layout** (single subject; the batch tools write one such folder per subject plus `batch_summary.json`):

```text
output_root/
├── synthetic/            both synthetic outputs
├── m1_to_m2/             working files + reconstruction_log.json
├── m2_to_m1/             working files + reconstruction_log.json
└── run_summary.json      modalities, models, output format, fill strategy, normalization rules, paths
```

### Stage 4 — Concordance-Discordance viewer

The viewer compares one subject's original pair with its synthetic pair and shows where, and in which modality, the synthetic volumes differ.

`python main_window.py` opens a launcher:

| Button | Use it with |
|---|---|
| 1. Advanced DICOM Viewer | Viewing single DICOM/NIfTI series, fusion and 3D rendering |
| 2. Concordance-Discordance Viewer (inverse-scaling) | Inverse-scaled synthetic NIfTIs |
| 3. Concordance-Discordance Viewer (raw uint8) | Raw uint8 / raw 0–255 synthetic NIfTIs |

In inverse-scaling mode, original and synthetic are compared in physical units. In raw uint8 mode, each original is normalized to 0–255 with the same per-volume rule as Stages 2 and 3, and each synthetic is clipped to 0–255, so both sides are in the network's own intensity space.

**Loading a subject.** *File → Load Original + Synthetic Folders…* asks for two folders, original first:

```text
subject_xxx/
├── original/     exactly 2 NIfTIs: real M1 and real M2, in physical units (Stage 1 output)
└── synthetic/    exactly 2 NIfTIs: synthetic M1 and synthetic M2 (Stage 3 output)
```

File names don't matter: each file's modality (CT, PET or MRI) is detected from its voxel values, and a confirmation dialog lets you correct it and set the M1/M2 order (CT is M1 by default; with no CT, MRI is M1). All four volumes must have the same shape, spacing and origin. Use the Stage 1 volumes as originals, not the `_normalized.nii.gz` copies.

**Mode 1 — Paired Series Viewer.** A 2 × 2 grid of real and synthetic M1 and M2 (blue borders for real, orange plus a watermark for synthetic), with synced scroll, plane and window/level, a spacebar A/B flip, and jumps to the worst slice.

**Mode 2 — Synthetic Error Map.** One modality at a time: original, synthetic and error panels.
- **Error views:** signed (default; blue = synthetic lower, red = higher), absolute, thresholded mask, or overlay.
- **Slice curve:** per-slice mean absolute error, or the slice-to-slice jump that exposes single bad slices; click to jump.
- **Metrics:** error statistics, % and cm³ above threshold, worst slice, and a per-plane breakdown.

**Mode 3 — Concordance / Discordance.** Original pair fusion, synthetic pair fusion and a four-class map, with separate M1 and M2 thresholds:

| Colour | Meaning |
|---|---|
| Green | Both modalities within threshold (concordant) |
| Blue | Only M1 above threshold |
| Yellow | Only M2 above threshold |
| Red | Both above threshold (joint discordance) |

A slice curve shows the four classes per slice, or the joint (red) curve alone, with a jump to the worst joint-discordance slice.

**Threshold presets.**

| Comparison mode | Modality | Subtle | Moderate (default) | Substantial |
|---|---|---|---|---|
| Inverse-scaling | CT | 15 HU | 50 HU | 150 HU |
| Inverse-scaling | PET | 0.3 SUV | 1.0 SUV | 2.5 SUV |
| Inverse-scaling | MRI | 5% of window | 15% of window | 30% of window |
| Raw uint8 | all | 5 gray levels | 15 gray levels | 30 gray levels |

Window/level only changes the display; error maps, thresholds and metrics use the underlying voxel values.

**Which synthetic file goes with which viewer.**

| Stage 3 output | Open with |
|---|---|
| `synthetic_<TGT>_from_<SRC>_RAS.nii.gz` | Button 2 (inverse-scaling) |
| `synthetic_<TGT>_from_<SRC>_RAS_uint8.nii.gz` | Button 3 (raw uint8) |
| `synthetic_<TGT>_from_<SRC>_RAS_raw_0_255.nii.gz` | Button 3 (raw uint8) |
| `slices_<TGT>_from_<SRC>.npz` | Not opened by the viewer |

### Application layout

```text
app/
├── stage1_registration/        PyQt6 app: crawl, register (ANTs / SimpleITK), resample, check
├── stage2_slice_extraction/    Tkinter app: RAS axial slicing, paired merge, dataset split
├── stage3_gan_synthesis/       Tkinter apps + CLI: inference and 3D reconstruction
└── stage4_concordance_viewer/  PyQt5 app: DICOM viewer + Concordance-Discordance workspace
```

---

## Acknowledgements

This work builds on:

- **[I2I-Mamba](https://github.com/icon-lab/I2I-Mamba)** (Atli *et al.*, 2024). This repository is forked from their codebase. We take the idea of an episodic Mamba bottleneck from their work and redesign it as our interleaved bottleneck of PC-Mamba blocks and MobileNetV3 refinement stages. We also keep their dataset preparation and training/testing interface.
- **[HMS-MambaGAN](https://github.com/jlw9999/HMS-MambaGAN)** (Jin *et al.*, 2025). Their use of GLCM texture features in the training loss motivated our Hessian-domain GLHCM texture loss.

We also thank the authors of [ResViT](https://github.com/icon-lab/ResViT) and [Mamba](https://github.com/state-spaces/mamba), whose code I2I-Mamba itself builds on.

We thank the providers of the [Gold Atlas](https://doi.org/10.1002/mp.12748) and [QIN-Breast](https://www.cancerimagingarchive.net/) datasets.

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{DHOLEY2027135092,
  title    = {PC-MambaGAN: Parallel contextual mamba for cross-modality medical image synthesis},
  author   = {Moumita Dholey and Sanjoy Chatterjee and Rosina Ahmed and Jayanta Mukherjee},
  journal  = {Expert Systems with Applications},
  volume   = {336},
  pages    = {135092},
  year     = {2027},
  issn     = {0957-4174},
  doi      = {10.1016/j.eswa.2026.135092},
  url      = {https://www.sciencedirect.com/science/article/pii/S0957417426039941}
}
```

Please also cite I2I-Mamba:

```bibtex
@article{atli2024i2imamba,
  title   = {I2I-Mamba: Multi-modal medical image synthesis via selective state space modeling},
  author  = {Omer F. Atli and Bilal Kabas and Fuat Arslan and Mahmut Yurt and Onat Dalmaz and Tolga {\c{C}}ukur},
  journal = {arXiv:2405.14022},
  year    = {2024}
}
```

---

## License

This project is released under the MIT License, inherited from I2I-Mamba. The original copyright notice (Copyright © 2024, ICON Lab) is kept in `LICENSE`.
