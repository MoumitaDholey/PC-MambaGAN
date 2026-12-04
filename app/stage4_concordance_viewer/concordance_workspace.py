"""Concordance-Discordance workspace — validation viewer for paired GAN output.

Three tabbed modes:

  Mode 1 — Paired Series Viewer
        2x2 grid (real M1, synth M1, real M2, synth M2). Synced scroll, plane,
        modality W/L. Spacebar A/B flip on the real-side panels.

  Mode 2 — Synthetic Error Map (single modality)
        Three-panel triplet (original, synthetic, error). Error display has
        four modes: absolute / signed (default) / thresholded mask / overlay.
        Slice-MAE curve below with click-to-jump and "MAE | Jump" toggle.
        Compact metrics strip on the side. W/L shared with Mode 1.

  Mode 3 — Concordance / Discordance Fusion (paired modalities)
        Three-panel triplet (original-pair fusion, synthetic-pair fusion,
        four-class CD map). Slice-wise pair-class trajectories below with
        stacked-area / joint-only toggle. Compact metrics strip.

Anatomy-aware regions, TotalSegmentator, slab fallback, radiologist trust
overrides, comments, and JSON/PDF export are intentionally absent from this
build (see prior conversation for design rationale).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyqtgraph as pg

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from concordance_core import (
    DetectedFile,
    RunBundle,
    COMPARISON_MODE_INVERSE_SCALED,
    COMPARISON_MODE_RAW_UINT8,
    attach_error_cache,
    compute_jump_metric,
    compute_pair_class_trajectory,
    discover_paired_nifti_in_folder,
    load_paired_folders,
    plane_conditioned_disagreement,
    suggest_m1_m2_assignment,
    threshold_presets_for_mode,
    threshold_to_physical,
    threshold_unit_for_mode,
)


# ============================================================
# Style constants
# ============================================================

_PANEL_LABEL_STYLE = "color:#f9fafb; background:#1f2937; padding:6px 8px; border-radius:6px;"
_SUMMARY_STYLE = "color:#f9fafb; background:#1f2937; padding:8px 10px; border-radius:6px;"

# Real / synthetic panel borders — the single most important reading aid.
_REAL_BORDER = "#2563eb"          # blue
_SYNTH_BORDER = "#ea580c"         # orange
_NEUTRAL_BORDER = "#475569"       # slate (for error / fusion / CD-map panels)
_SYNTH_LABEL = "SYNTHETIC"

# Default opacity for pair-fusion overlays in Mode 3 (PACS-style).
_DEFAULT_PAIR_OPACITY = 0.5

# Default opacity for the concordance/discordance overlay on top of the
# anatomical base in Mode 3. Concordant voxels are rendered at lower opacity
# than discordant voxels so the failure regions visually dominate.
_CD_CONCORDANT_OPACITY = 0.30
_CD_DISCORDANT_OPACITY = 0.70

# Window/level presets per modality. NaN center/width = "auto from rule".
WINDOW_PRESETS: Dict[str, List[Tuple[str, float, float]]] = {
    "CT": [
        ("Soft Tissue", 40.0, 400.0),
        ("Lung",        -600.0, 1500.0),
        ("Mediastinum", 50.0, 350.0),
        ("Bone",        300.0, 1500.0),
        ("Brain",       40.0, 80.0),
        ("Auto",        float("nan"), float("nan")),
    ],
    "PET": [
        ("SUV 0-5",   2.5, 5.0),
        ("SUV 0-10",  5.0, 10.0),
        ("SUV 0-20",  10.0, 20.0),
        ("Auto",      float("nan"), float("nan")),
    ],
    "MRI": [
        ("Auto",       float("nan"), float("nan")),
        ("50% range",  float("nan"), float("nan")),
    ],
}


def _get_image_view_class():
    """Lazy import of AnalysisImageView to avoid circular dependency with main_window."""
    from main_window import AnalysisImageView
    return AnalysisImageView


# ============================================================
# Display helpers
# ============================================================

def apply_window_level(slice_phys: np.ndarray, center: float, width: float) -> np.ndarray:
    """Map a physical-units 2D slice to uint8 grayscale via window/level."""
    lo = center - width / 2.0
    hi = center + width / 2.0
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip(slice_phys.astype(np.float32), lo, hi)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def auto_window_for_modality(modality: str, rule: Dict) -> Tuple[float, float]:
    """Default window/level from the modality auto-rule's clip range."""
    cmin = float(rule.get("clip_min", 0.0))
    cmax = float(rule.get("clip_max", 1.0))
    if cmax <= cmin:
        cmax = cmin + 1.0
    width = cmax - cmin
    if modality.upper() == "CT":
        return 40.0, 400.0  # soft tissue is the most useful default
    if modality.upper() == "PET":
        return width / 2.0, max(width, 1.0)
    return (cmin + cmax) / 2.0, max(width, 1.0)


def extract_slice(volume_zyx: np.ndarray, plane: str, slice_idx: int) -> np.ndarray:
    """Extract a 2D slice along the chosen plane.

    Conventions match the rest of the codebase (Z, Y, X) order:
        axial    -> volume[z, :, :]   shape (Y, X)
        coronal  -> volume[:, y, :]   shape (Z, X), z-flipped for sup-up display
        sagittal -> volume[:, :, x]   shape (Z, Y), z-flipped for sup-up display
    """
    z, y, x = volume_zyx.shape
    p = plane.lower()
    if p == "axial":
        s = max(0, min(z - 1, int(slice_idx)))
        return volume_zyx[s, :, :]
    if p == "coronal":
        s = max(0, min(y - 1, int(slice_idx)))
        return np.flipud(volume_zyx[:, s, :])
    if p == "sagittal":
        s = max(0, min(x - 1, int(slice_idx)))
        return np.flipud(volume_zyx[:, :, s])
    raise ValueError(f"unknown plane: {plane}")


def plane_axis(plane: str) -> int:
    return {"axial": 0, "coronal": 1, "sagittal": 2}[plane.lower()]


# ============================================================
# Error rendering helpers
# ============================================================

def signed_diff_to_rgb(diff_phys: np.ndarray, threshold: float, clim: float) -> np.ndarray:
    """Diverging blue-red overlay for signed difference. Returns BGR uint8.

    Voxels with |diff| <= threshold are rendered fully transparent (zero BGR);
    above-threshold voxels use a JET colormap that maps -clim..+clim to the
    full blue-to-red range.
    """
    diff = diff_phys.astype(np.float32, copy=False)
    abs_diff = np.abs(diff)
    above = abs_diff > threshold
    out = np.zeros((diff.shape[0], diff.shape[1], 3), dtype=np.uint8)
    if not np.any(above):
        return out
    clim = max(float(clim), threshold * 2.0, 1e-6)
    scaled = np.clip((diff + clim) / (2.0 * clim) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    out[above] = bgr[above]
    return out


def magnitude_diff_to_rgb(abs_diff_phys: np.ndarray, threshold: float, clim: float) -> np.ndarray:
    """Sequential hot overlay for magnitude. Returns BGR uint8 with zeros below threshold."""
    above = abs_diff_phys > threshold
    out = np.zeros((abs_diff_phys.shape[0], abs_diff_phys.shape[1], 3), dtype=np.uint8)
    if not np.any(above):
        return out
    clim = max(float(clim), threshold * 2.0, 1e-6)
    scaled = np.clip(abs_diff_phys / clim * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_HOT)
    out[above] = bgr[above]
    return out


def thresholded_mask_overlay(
    base_phys: np.ndarray,
    abs_diff_phys: np.ndarray,
    threshold: float,
    base_window: Tuple[float, float],
    opacity: float,
) -> np.ndarray:
    """Flat-red overlay where |diff| > threshold, on a windowed grayscale base.

    Uses a single uniform red color (BGR 0,0,255) so the overlay reads as a
    binary "above threshold" mask rather than as an error magnitude.
    """
    base_u8 = apply_window_level(base_phys, *base_window)
    base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
    above = abs_diff_phys > threshold
    if not np.any(above):
        return base_bgr
    red = np.zeros_like(base_bgr)
    red[above] = (0, 0, 255)        # BGR red
    return cv2.addWeighted(base_bgr, 1.0 - float(opacity), red, float(opacity), 0)


def four_class_fusion(
    abs_m1: np.ndarray, threshold_m1: float,
    abs_m2: np.ndarray, threshold_m2: float,
) -> np.ndarray:
    """Four-class CD map (BGR uint8).

    Class colors:
        green  = both concordant
        blue   = M1 discordant only
        yellow = M2 discordant only
        red    = both discordant
    """
    h, w = abs_m1.shape
    bad_m1 = abs_m1 >= threshold_m1
    bad_m2 = abs_m2 >= threshold_m2
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[~bad_m1 & ~bad_m2] = (0, 160, 0)
    bgr[bad_m1 & ~bad_m2]  = (255, 0, 0)
    bgr[~bad_m1 & bad_m2]  = (0, 255, 255)
    bgr[bad_m1 & bad_m2]   = (0, 0, 255)
    return bgr


def four_class_fusion_with_base(
    base_phys: np.ndarray, base_window: Tuple[float, float],
    abs_m1: np.ndarray, threshold_m1: float,
    abs_m2: np.ndarray, threshold_m2: float,
) -> np.ndarray:
    """CD map composited on a windowed grayscale base.

    Concordant voxels use lower opacity than discordant voxels so the failure
    regions visually dominate while the user can still see the underlying
    anatomy through the green class. Per-pixel alpha lookup keyed on class.
    """
    base_u8 = apply_window_level(base_phys, *base_window)
    base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    cd_bgr = four_class_fusion(abs_m1, threshold_m1, abs_m2, threshold_m2).astype(np.float32)

    # Per-pixel alpha: lower for concordant (green), higher for discordant.
    bad_m1 = abs_m1 >= threshold_m1
    bad_m2 = abs_m2 >= threshold_m2
    discordant = bad_m1 | bad_m2
    alpha = np.where(discordant, _CD_DISCORDANT_OPACITY, _CD_CONCORDANT_OPACITY).astype(np.float32)
    alpha = alpha[..., None]
    out = base_bgr * (1.0 - alpha) + cd_bgr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# Pair fusion rendering — the new Mode 3 visualization
# ============================================================

# Modality-pair colormap policy. The policy table maps (background_modality,
# overlay_modality) to a tuple (background_render, overlay_render):
#   - "gray"          : grayscale via window/level
#   - "hot"           : cv2.COLORMAP_HOT (PET-style)
#   - "cool"          : cv2.COLORMAP_COOL (cyan-magenta) for non-PET overlays
#                        on anatomical bases
# Defaults follow standard PACS conventions (PET hot over CT gray) and a
# deliberate cool overlay for MRI/CT and MRI/MRI to keep the overlay visually
# distinct from the grayscale base.

_PAIR_POLICY: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("CT", "PET"):  ("gray", "hot"),
    ("PET", "CT"):  ("hot", "gray"),       # if user inverts the background
    ("CT", "MRI"):  ("gray", "cool"),
    ("MRI", "CT"):  ("gray", "cool"),
    ("MRI", "MRI"): ("gray", "cool"),
    ("PET", "MRI"): ("gray", "hot"),
    ("MRI", "PET"): ("gray", "hot"),
    ("CT", "CT"):   ("gray", "cool"),       # unusual but handle gracefully
    ("PET", "PET"): ("gray", "hot"),
}


def _render_modality(slice_phys: np.ndarray, modality: str, render: str,
                     window: Tuple[float, float]) -> np.ndarray:
    """Render a 2D slice as BGR uint8 according to a colormap policy choice."""
    u8 = apply_window_level(slice_phys, *window)
    if render == "gray":
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    if render == "hot":
        return cv2.applyColorMap(u8, cv2.COLORMAP_HOT)
    if render == "cool":
        return cv2.applyColorMap(u8, cv2.COLORMAP_COOL)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def pair_fusion_render(
    m1_slice: np.ndarray, m2_slice: np.ndarray,
    modality_m1: str, modality_m2: str,
    wl_m1: Tuple[float, float], wl_m2: Tuple[float, float],
    background: str = "m1", opacity: float = _DEFAULT_PAIR_OPACITY,
) -> np.ndarray:
    """Render the pair (M1, M2) as a fused 2D image (BGR uint8).

    ``background='m1'`` puts M1 underneath (typical when M1 is CT/MRI base);
    ``'m2'`` swaps. The colormap for each side is looked up in ``_PAIR_POLICY``
    keyed on (background_modality, overlay_modality).
    """
    if background == "m1":
        bg_slice, bg_mod, bg_wl = m1_slice, modality_m1, wl_m1
        ov_slice, ov_mod, ov_wl = m2_slice, modality_m2, wl_m2
    else:
        bg_slice, bg_mod, bg_wl = m2_slice, modality_m2, wl_m2
        ov_slice, ov_mod, ov_wl = m1_slice, modality_m1, wl_m1

    key = (bg_mod.upper(), ov_mod.upper())
    bg_render, ov_render = _PAIR_POLICY.get(key, ("gray", "cool"))
    bg_bgr = _render_modality(bg_slice, bg_mod, bg_render, bg_wl)
    ov_bgr = _render_modality(ov_slice, ov_mod, ov_render, ov_wl)
    return cv2.addWeighted(bg_bgr, 1.0 - float(opacity), ov_bgr, float(opacity), 0)


# ============================================================
# Bordered image panel (used in Mode 1 + reference panels in Modes 2/3)
# ============================================================

class BorderedImagePanel(QWidget):
    """AnalysisImageView with a colored top label and corner watermark."""

    sliceScrolled = pyqtSignal(int)
    probeChanged = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        ImageViewClass = _get_image_view_class()
        self.view = ImageViewClass(self)
        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet(_PANEL_LABEL_STYLE)
        self.watermark = QLabel("", self.view)
        self.watermark.setStyleSheet(
            "color:#ea580c; background:rgba(0,0,0,160); padding:2px 6px; "
            "font-weight:700; font-size:11px; border-radius:4px;"
        )
        self.watermark.move(8, 8)
        self.watermark.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        layout.addWidget(self.view, 1)

        self.view.sliceScrolled.connect(self.sliceScrolled.emit)
        self.view.probeChanged.connect(self.probeChanged.emit)

    def configure(self, kind: str, label_text: str):
        """``kind`` ∈ {'real', 'synth', 'neutral'}; label_text is the header text."""
        if kind == "synth":
            color = _SYNTH_BORDER
            self.watermark.setText(_SYNTH_LABEL)
            self.watermark.adjustSize()
            self.watermark.show()
        elif kind == "real":
            color = _REAL_BORDER
            self.watermark.hide()
        else:
            color = _NEUTRAL_BORDER
            self.watermark.hide()
        self.label.setText(label_text)
        self.label.setStyleSheet(
            f"color:#f9fafb; background:{color}; padding:6px 8px; "
            "border-radius:6px; font-weight:700;"
        )
        self.view.setStyleSheet(
            f"QLabel {{background:#000000; border:2px solid {color}; border-radius:8px;}}"
        )

    def set_image(self, image: np.ndarray):
        self.view.set_image(image)

    def clear_to_black(self):
        self.view.clear_to_black()


# ============================================================
# Slice curve widget (pyqtgraph, click-to-jump, current-slice marker)
# ============================================================

class SliceCurveWidget(QWidget):
    """Curve panel for slice-wise metrics with click-to-jump and a slice marker.

    Supports 1..4 simultaneous curves. The current-slice marker is a vertical
    InfiniteLine that the parent updates whenever the displayed slice changes.
    Clicking anywhere inside the plot emits ``sliceJumpRequested`` with the
    nearest integer x-coordinate; the parent decides whether to honor it.
    """

    sliceJumpRequested = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Configure pyqtgraph for a dark theme matching the rest of the UI.
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget(background=None)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.getAxis("bottom").setPen("#9ca3af")
        self.plot.getAxis("left").setPen("#9ca3af")
        self.plot.getAxis("bottom").setTextPen("#e5e7eb")
        self.plot.getAxis("left").setTextPen("#e5e7eb")
        self.plot.setLabel("bottom", "slice index")
        self.plot.setLabel("left", "")
        self.plot.addLegend(offset=(-10, 10), labelTextColor="#e5e7eb")

        self.marker = pg.InfiniteLine(angle=90, movable=False,
                                      pen=pg.mkPen("#fbbf24", width=2))
        self.plot.addItem(self.marker)
        self._curves: List[pg.PlotDataItem] = []
        self._annotations: List[pg.InfiniteLine] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

        self.plot.scene().sigMouseClicked.connect(self._on_clicked)

    def clear_curves(self):
        for c in self._curves:
            self.plot.removeItem(c)
        self._curves.clear()
        for ann in self._annotations:
            self.plot.removeItem(ann)
        self._annotations.clear()

    def set_curves(self, curves: List[Dict], y_label: str = ""):
        """Replace all displayed curves.

        Each entry in ``curves`` is a dict with keys: 'y' (np.ndarray), 'name'
        (legend label), 'color' (hex), and optional 'fill' (bool) for stacked
        appearance.
        """
        self.clear_curves()
        if not curves:
            self.plot.setLabel("left", "")
            return
        for entry in curves:
            y = np.asarray(entry["y"], dtype=np.float32)
            x = np.arange(y.shape[0])
            pen = pg.mkPen(entry.get("color", "#60a5fa"), width=2)
            curve = self.plot.plot(x, y, name=entry.get("name", ""), pen=pen)
            if entry.get("fill"):
                curve.setFillLevel(0)
                curve.setBrush(pg.mkBrush(entry.get("color", "#60a5fa") + "40"))
            self._curves.append(curve)
        self.plot.setLabel("left", y_label)

    def annotate_x(self, x: float, color: str = "#f87171", label: Optional[str] = None):
        """Add a labeled vertical line at x (e.g., 'worst slice', 'max jump')."""
        line = pg.InfiniteLine(
            pos=x, angle=90, movable=False,
            pen=pg.mkPen(color, width=1, style=Qt.DashLine),
            label=label or "", labelOpts={"color": color, "fill": "#1f2937", "position": 0.85},
        )
        self.plot.addItem(line)
        self._annotations.append(line)

    def set_current_slice(self, idx: int):
        self.marker.setPos(int(idx))

    def _on_clicked(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        if not self._curves:
            return
        pos = ev.scenePos()
        if not self.plot.plotItem.sceneBoundingRect().contains(pos):
            return
        mp = self.plot.plotItem.vb.mapSceneToView(pos)
        x = int(round(mp.x()))
        # Clamp to the available range.
        max_x = max((c.getData()[0].max() if c.getData()[0].size else 0) for c in self._curves)
        x = max(0, min(int(max_x), x))
        self.sliceJumpRequested.emit(x)


# ============================================================
# Modality-confirm dialog
# ============================================================

class ModalityConfirmDialog(QDialog):
    """Confirm/override auto-detected modalities for files in two folders."""

    def __init__(self, original_files: List[DetectedFile], synthetic_files: List[DetectedFile],
                 suggestion: Dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Confirm Detected Modalities")
        self.setMinimumWidth(820)
        self._original_files = original_files
        self._synthetic_files = synthetic_files
        self._row_combos: Dict[Path, QComboBox] = {}
        self._build_ui(suggestion)

    def _build_ui(self, suggestion):
        layout = QVBoxLayout(self)
        intro = QLabel(
            "<b>Each file's modality was detected from its data content (intensity range), "
            "not from its filename.</b><br>"
            "Confirm the detection or override the dropdowns below. "
            "M1 / M2 ordering follows the rule: CT &rarr; M1 (preferred); "
            "if no CT, then MRI &rarr; M1; remaining modality &rarr; M2."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        warnings = suggestion.get("warnings", []) or []
        if warnings:
            warn_box = QLabel(
                "<b style='color:#b91c1c'>Warnings</b><br>" +
                "<br>".join(f"• {w}" for w in warnings)
            )
            warn_box.setWordWrap(True)
            warn_box.setStyleSheet("background:#fee2e2; color:#7f1d1d; padding:8px 10px; border-radius:6px;")
            layout.addWidget(warn_box)

        for section_label, files in (("Original folder", self._original_files),
                                     ("Synthetic folder", self._synthetic_files)):
            box = QGroupBox(section_label)
            grid = QGridLayout(box)
            for c, h in enumerate(("File", "Detected", "Confidence", "Reason", "Use as")):
                grid.addWidget(QLabel(f"<b>{h}</b>"), 0, c)
            for r, f in enumerate(files, start=1):
                grid.addWidget(QLabel(f.path.name), r, 0)
                grid.addWidget(QLabel(f.modality), r, 1)
                grid.addWidget(QLabel(f.confidence), r, 2)
                reason = QLabel(f.reason)
                reason.setWordWrap(True)
                grid.addWidget(reason, r, 3)
                combo = QComboBox()
                combo.addItems(["CT", "MRI", "PET"])
                combo.setCurrentText(f.modality)
                grid.addWidget(combo, r, 4)
                self._row_combos[f.path] = combo
            layout.addWidget(box)

        order_box = QGroupBox("M1 / M2 ordering")
        order_layout = QGridLayout(order_box)
        order_layout.addWidget(QLabel("M1:"), 0, 0)
        self.m1_combo = QComboBox()
        self.m1_combo.addItems(["CT", "MRI", "PET"])
        if suggestion.get("m1"):
            self.m1_combo.setCurrentText(suggestion["m1"])
        order_layout.addWidget(self.m1_combo, 0, 1)
        order_layout.addWidget(QLabel("M2:"), 0, 2)
        self.m2_combo = QComboBox()
        self.m2_combo.addItems(["CT", "MRI", "PET"])
        if suggestion.get("m2"):
            self.m2_combo.setCurrentText(suggestion["m2"])
        order_layout.addWidget(self.m2_combo, 0, 3)
        layout.addWidget(order_box)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_ok(self):
        m1 = self.m1_combo.currentText().strip().upper()
        m2 = self.m2_combo.currentText().strip().upper()
        if m1 == m2:
            QMessageBox.warning(self, "Invalid ordering",
                                "M1 and M2 must be different modalities.")
            return
        overrides: Dict[Path, str] = {p: c.currentText().strip().upper()
                                      for p, c in self._row_combos.items()}

        def _validate(files, folder_label):
            counts = {"CT": 0, "MRI": 0, "PET": 0}
            for f in files:
                m = overrides.get(f.path, f.modality)
                if m in counts:
                    counts[m] += 1
            if counts.get(m1, 0) != 1:
                return f"{folder_label} folder must have exactly one {m1} (found {counts.get(m1, 0)})."
            if counts.get(m2, 0) != 1:
                return f"{folder_label} folder must have exactly one {m2} (found {counts.get(m2, 0)})."
            return None

        for label, files in (("Original", self._original_files),
                             ("Synthetic", self._synthetic_files)):
            err = _validate(files, label)
            if err:
                QMessageBox.warning(self, "Invalid assignment", err)
                return

        self._final_overrides = overrides
        self._final_m1 = m1
        self._final_m2 = m2
        self.accept()

    def get_final_assignment(self) -> Dict:
        return {
            "modality_overrides": dict(self._final_overrides),
            "m1": self._final_m1,
            "m2": self._final_m2,
        }


# ============================================================
# Shared view state
# ============================================================

@dataclass
class _ViewState:
    """Mutable state shared across all three tabs."""
    plane: str = "axial"
    slice_axial: int = 0
    slice_coronal: int = 0
    slice_sagittal: int = 0

    # Window/level per modality — shared between Mode 1 and Mode 2 so the
    # user gets consistent reading.
    window_levels: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    decouple_wl: bool = False

    # Mode 2 state.
    s2_active_modality_slot: str = "m1"           # "m1" | "m2"
    s2_vis_mode: str = "signed"                   # signed (default) | absolute | thresholded | overlay
    s2_overlay_opacity: float = 0.6
    s2_curve_kind: str = "mae"                    # mae | jump
    s2_thresholds_raw: Dict[str, float] = field(default_factory=dict)

    # Mode 3 state.
    s3_thresholds_raw: Dict[str, float] = field(default_factory=dict)
    s3_pair_background: str = "m1"
    s3_pair_opacity: float = _DEFAULT_PAIR_OPACITY
    s3_curve_kind: str = "stacked"                # stacked | joint_only

    def slice_for_plane(self, plane: str) -> int:
        return {"axial": self.slice_axial,
                "coronal": self.slice_coronal,
                "sagittal": self.slice_sagittal}[plane.lower()]

    def set_slice_for_plane(self, plane: str, idx: int):
        if plane.lower() == "axial":
            self.slice_axial = idx
        elif plane.lower() == "coronal":
            self.slice_coronal = idx
        elif plane.lower() == "sagittal":
            self.slice_sagittal = idx


# ============================================================
# Main window
# ============================================================

class ConcordanceWorkspaceWindow(QMainWindow):
    """Three-tab clinical-validation viewer for paired GAN output."""

    def __init__(self, comparison_mode: str = COMPARISON_MODE_INVERSE_SCALED):
        super().__init__()
        if comparison_mode not in (COMPARISON_MODE_INVERSE_SCALED, COMPARISON_MODE_RAW_UINT8):
            comparison_mode = COMPARISON_MODE_INVERSE_SCALED
        self.comparison_mode = comparison_mode
        mode_label = self._comparison_mode_label()
        self.setWindowTitle(f"Concordance / Discordance — {mode_label}")

        self.bundle: Optional[RunBundle] = None
        self.state = _ViewState()

        self._build_menu()
        self._build_ui()
        self.showMaximized()

    # -----------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------

    def _build_menu(self):
        menu = self.menuBar().addMenu("File")
        act_load = QAction("Load Original + Synthetic Folders...", self)
        act_load.triggered.connect(self._on_load_paired_folders)
        menu.addAction(act_load)

    def _is_raw_uint8_mode(self) -> bool:
        return self.comparison_mode == COMPARISON_MODE_RAW_UINT8

    def _comparison_mode_label(self) -> str:
        if getattr(self, "comparison_mode", COMPARISON_MODE_INVERSE_SCALED) == COMPARISON_MODE_RAW_UINT8:
            return "Raw uint8 comparison (0-255)"
        return "Inverse-scaled comparison (physical units)"

    def _default_window_level(self, modality: str, rule: Dict) -> Tuple[float, float]:
        if self._is_raw_uint8_mode():
            return 127.5, 255.0
        return auto_window_for_modality(modality, rule)

    def _threshold_presets(self, modality: str):
        return threshold_presets_for_mode(modality, self.comparison_mode)

    def _threshold_unit(self, modality: str) -> str:
        return threshold_unit_for_mode(modality, self.comparison_mode)

    def _threshold_value(self, modality: str, raw_value: float, rule: Dict) -> float:
        return threshold_to_physical(modality, raw_value, rule, self.comparison_mode)

    def _display_data(self, key: str) -> np.ndarray:
        b = self.bundle
        if b is None:
            raise RuntimeError("No bundle loaded")
        cmp_key = "cmp_" + key
        arr = getattr(b, cmp_key, None)
        if arr is not None:
            return arr
        return getattr(b, key).data_zyx

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)

        self.header = QLabel(
            f"<b>{self._comparison_mode_label()}</b><br>"
            "No data loaded. Use File &rarr; Load Original + Synthetic Folders... "
            "Each folder must contain two NIfTI files (one per modality)."
        )
        self.header.setStyleSheet(_SUMMARY_STYLE)
        self.header.setWordWrap(True)
        outer.addWidget(self.header)

        self.tabs = QTabWidget(self)
        self.tabs.setEnabled(False)
        outer.addWidget(self.tabs, 1)

        self.tab_side_by_side = self._build_tab_side_by_side()
        self.tab_synth_error = self._build_tab_synthetic_error()
        self.tab_cd_fusion = self._build_tab_cd_fusion()
        self.tabs.addTab(self.tab_side_by_side, "Mode 1 — Paired Series Viewer")
        self.tabs.addTab(self.tab_synth_error, "Mode 2 — Synthetic Error Map")
        self.tabs.addTab(self.tab_cd_fusion, "Mode 3 — Concordance / Discordance")

        self.tabs.currentChanged.connect(self._on_tab_changed)

        self._ab_flip_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._ab_flip_shortcut.activated.connect(self._on_ab_flip)
        self._ab_flip_state = "real"

        # Debounce timer for threshold changes (Mode 2 + Mode 3).
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(180)
        self._render_timer.timeout.connect(self._render_active_tab)

        self.statusBar().showMessage("Ready")

    # -----------------------------------------------------------
    # Mode 1 — Paired Series Viewer
    # -----------------------------------------------------------

    def _build_tab_side_by_side(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)

        top = QHBoxLayout()
        outer.addLayout(top)

        self.s1_plane_combo = QComboBox()
        self.s1_plane_combo.addItems(["Axial", "Coronal", "Sagittal"])
        self.s1_plane_combo.currentTextChanged.connect(self._on_plane_changed)
        top.addWidget(QLabel("Plane:"))
        top.addWidget(self.s1_plane_combo)
        top.addSpacing(12)

        self.s1_wl_modality_combo = QComboBox()
        top.addWidget(QLabel("W/L for:"))
        top.addWidget(self.s1_wl_modality_combo)
        self.s1_wl_preset = QComboBox()
        top.addWidget(QLabel("Preset:"))
        top.addWidget(self.s1_wl_preset)
        self.s1_wl_center = QDoubleSpinBox()
        self.s1_wl_center.setRange(-5000.0, 50000.0)
        self.s1_wl_center.setDecimals(2)
        top.addWidget(QLabel("Center:"))
        top.addWidget(self.s1_wl_center)
        self.s1_wl_width = QDoubleSpinBox()
        self.s1_wl_width.setRange(0.1, 100000.0)
        self.s1_wl_width.setDecimals(2)
        top.addWidget(QLabel("Width:"))
        top.addWidget(self.s1_wl_width)
        self.s1_decouple = QCheckBox("Decouple Real/Synthetic W/L")
        top.addWidget(self.s1_decouple)
        top.addSpacing(12)

        self.s1_goto_worst_m1 = QPushButton("Worst slice — M1")
        self.s1_goto_worst_m2 = QPushButton("Worst slice — M2")
        top.addWidget(self.s1_goto_worst_m1)
        top.addWidget(self.s1_goto_worst_m2)

        top.addStretch(1)
        self.s1_slice_label = QLabel("Slice: —")
        self.s1_slice_label.setStyleSheet(_PANEL_LABEL_STYLE)
        top.addWidget(self.s1_slice_label)

        grid = QGridLayout()
        outer.addLayout(grid, 1)
        self.s1_real_m1 = BorderedImagePanel()
        self.s1_synth_m1 = BorderedImagePanel()
        self.s1_real_m2 = BorderedImagePanel()
        self.s1_synth_m2 = BorderedImagePanel()
        grid.addWidget(self.s1_real_m1, 0, 0)
        grid.addWidget(self.s1_synth_m1, 0, 1)
        grid.addWidget(self.s1_real_m2, 1, 0)
        grid.addWidget(self.s1_synth_m2, 1, 1)
        for panel in (self.s1_real_m1, self.s1_synth_m1, self.s1_real_m2, self.s1_synth_m2):
            panel.sliceScrolled.connect(self._on_any_panel_scroll)

        self.s1_wl_modality_combo.currentIndexChanged.connect(self._on_s1_wl_modality_changed)
        self.s1_wl_preset.currentTextChanged.connect(self._on_s1_wl_preset_changed)
        self.s1_wl_center.valueChanged.connect(self._on_wl_changed)
        self.s1_wl_width.valueChanged.connect(self._on_wl_changed)
        self.s1_decouple.toggled.connect(self._on_wl_changed)
        self.s1_goto_worst_m1.clicked.connect(lambda: self._goto_worst_slice("m1"))
        self.s1_goto_worst_m2.clicked.connect(lambda: self._goto_worst_slice("m2"))

        return w

    # -----------------------------------------------------------
    # Mode 2 — Synthetic Error Map
    # -----------------------------------------------------------

    def _build_tab_synthetic_error(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)

        # Top control bar.
        top = QHBoxLayout()
        outer.addLayout(top)
        top.addWidget(QLabel("Modality:"))
        self.s2_modality_combo = QComboBox()
        top.addWidget(self.s2_modality_combo)
        top.addSpacing(8)
        top.addWidget(QLabel("Plane:"))
        self.s2_plane_combo = QComboBox()
        self.s2_plane_combo.addItems(["Axial", "Coronal", "Sagittal"])
        self.s2_plane_combo.currentTextChanged.connect(self._on_plane_changed)
        top.addWidget(self.s2_plane_combo)
        top.addSpacing(8)
        top.addWidget(QLabel("Slice:"))
        self.s2_slice_slider = QSlider(Qt.Horizontal)
        self.s2_slice_slider.setMinimumWidth(180)
        self.s2_slice_slider.valueChanged.connect(self._on_s2_slice_slider_changed)
        top.addWidget(self.s2_slice_slider)
        self.s2_slice_value_label = QLabel("—")
        self.s2_slice_value_label.setStyleSheet(_PANEL_LABEL_STYLE)
        top.addWidget(self.s2_slice_value_label)
        top.addSpacing(8)

        top.addWidget(QLabel("View:"))
        self.s2_vis_combo = QComboBox()
        # Order matches default = signed.
        self.s2_vis_combo.addItems([
            "Signed error",
            "Absolute error",
            "Thresholded mask",
            "Overlay (abs error on original)",
        ])
        self.s2_vis_combo.currentIndexChanged.connect(self._on_s2_vis_changed)
        top.addWidget(self.s2_vis_combo)

        top.addSpacing(8)
        top.addWidget(QLabel("Threshold:"))
        self.s2_threshold_preset = QComboBox()
        self.s2_threshold_preset.currentIndexChanged.connect(self._on_s2_threshold_preset_changed)
        top.addWidget(self.s2_threshold_preset)
        self.s2_threshold_spin = QDoubleSpinBox()
        self.s2_threshold_spin.setRange(0.0, 100000.0)
        self.s2_threshold_spin.setDecimals(3)
        self.s2_threshold_spin.valueChanged.connect(self._schedule_render)
        top.addWidget(self.s2_threshold_spin)
        self.s2_threshold_unit_label = QLabel("")
        top.addWidget(self.s2_threshold_unit_label)

        top.addSpacing(8)
        top.addWidget(QLabel("Opacity:"))
        self.s2_opacity_slider = QSlider(Qt.Horizontal)
        self.s2_opacity_slider.setRange(0, 100)
        self.s2_opacity_slider.setValue(60)
        self.s2_opacity_slider.setMaximumWidth(120)
        self.s2_opacity_slider.valueChanged.connect(self._on_s2_opacity_changed)
        top.addWidget(self.s2_opacity_slider)

        top.addSpacing(8)
        self.s2_goto_worst_button = QPushButton("Go to worst slice")
        self.s2_goto_worst_button.clicked.connect(self._on_s2_goto_worst)
        top.addWidget(self.s2_goto_worst_button)

        top.addStretch(1)

        self.s2_modality_combo.currentIndexChanged.connect(self._on_s2_modality_changed)

        # Three-panel viewer.
        viewer = QHBoxLayout()
        outer.addLayout(viewer, 3)
        self.s2_real_panel = BorderedImagePanel()
        self.s2_synth_panel = BorderedImagePanel()
        self.s2_error_panel = BorderedImagePanel()
        viewer.addWidget(self.s2_real_panel, 1)
        viewer.addWidget(self.s2_synth_panel, 1)
        viewer.addWidget(self.s2_error_panel, 1)
        for p in (self.s2_real_panel, self.s2_synth_panel, self.s2_error_panel):
            p.sliceScrolled.connect(self._on_any_panel_scroll)

        # Bottom: curve + metrics.
        bottom = QHBoxLayout()
        outer.addLayout(bottom, 1)

        curve_box = QFrame()
        curve_box.setFrameShape(QFrame.StyledPanel)
        curve_layout = QVBoxLayout(curve_box)
        curve_top = QHBoxLayout()
        curve_top.addWidget(QLabel("<b>Slice-wise error curve</b>"))
        curve_top.addStretch(1)
        curve_top.addWidget(QLabel("Show:"))
        self.s2_curve_combo = QComboBox()
        self.s2_curve_combo.addItems(["MAE", "Jump (|Δ|)"])
        self.s2_curve_combo.currentIndexChanged.connect(self._on_s2_curve_kind_changed)
        curve_top.addWidget(self.s2_curve_combo)
        curve_layout.addLayout(curve_top)
        self.s2_curve_widget = SliceCurveWidget()
        self.s2_curve_widget.sliceJumpRequested.connect(self._on_curve_jump)
        curve_layout.addWidget(self.s2_curve_widget, 1)
        bottom.addWidget(curve_box, 3)

        metrics_box = QFrame()
        metrics_box.setFrameShape(QFrame.StyledPanel)
        metrics_box.setMaximumWidth(380)
        metrics_layout = QVBoxLayout(metrics_box)
        metrics_layout.addWidget(QLabel("<b>Metrics (current modality)</b>"))
        self.s2_metrics_label = QLabel("—")
        self.s2_metrics_label.setStyleSheet(_SUMMARY_STYLE)
        self.s2_metrics_label.setWordWrap(True)
        self.s2_metrics_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        metrics_layout.addWidget(self.s2_metrics_label)
        metrics_layout.addStretch(1)
        bottom.addWidget(metrics_box)

        return w

    # -----------------------------------------------------------
    # Mode 3 — Concordance / Discordance Fusion
    # -----------------------------------------------------------

    def _build_tab_cd_fusion(self) -> QWidget:
        w = QWidget()
        outer = QHBoxLayout(w)

        # Left controls column.
        left = QFrame()
        left.setFrameShape(QFrame.StyledPanel)
        left.setMaximumWidth(360)
        left_layout = QVBoxLayout(left)

        left_layout.addWidget(QLabel("<b>Plane</b>"))
        self.s3_plane_combo = QComboBox()
        self.s3_plane_combo.addItems(["Axial", "Coronal", "Sagittal"])
        self.s3_plane_combo.currentTextChanged.connect(self._on_plane_changed)
        left_layout.addWidget(self.s3_plane_combo)

        left_layout.addWidget(QLabel("<b>Slice</b>"))
        self.s3_slice_slider = QSlider(Qt.Horizontal)
        self.s3_slice_slider.valueChanged.connect(self._on_s3_slice_slider_changed)
        left_layout.addWidget(self.s3_slice_slider)
        self.s3_slice_value_label = QLabel("—")
        self.s3_slice_value_label.setStyleSheet(_PANEL_LABEL_STYLE)
        left_layout.addWidget(self.s3_slice_value_label)

        left_layout.addSpacing(8)
        left_layout.addWidget(QLabel("<b>Disagreement thresholds (physical units)</b>"))
        self.s3_threshold_widgets: Dict[str, Tuple[QDoubleSpinBox, QComboBox, QLabel]] = {}
        for slot in ("m1", "m2"):
            row = QHBoxLayout()
            tag = QLabel(f"{slot.upper()}:")
            tag.setMinimumWidth(40)
            row.addWidget(tag)
            preset = QComboBox()
            row.addWidget(preset, 1)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100000.0)
            spin.setDecimals(3)
            row.addWidget(spin)
            unit = QLabel("")
            unit.setMinimumWidth(80)
            row.addWidget(unit)
            container = QWidget()
            container.setLayout(row)
            left_layout.addWidget(container)
            self.s3_threshold_widgets[slot] = (spin, preset, unit)
            preset.currentIndexChanged.connect(lambda _i, s=slot: self._on_s3_threshold_preset_changed(s))
            spin.valueChanged.connect(self._schedule_render)

        left_layout.addSpacing(8)
        left_layout.addWidget(QLabel("<b>Pair fusion</b>"))
        bg_row = QHBoxLayout()
        bg_row.addWidget(QLabel("Background:"))
        self.s3_pair_bg_combo = QComboBox()
        self.s3_pair_bg_combo.addItems(["M1 base", "M2 base"])
        self.s3_pair_bg_combo.currentIndexChanged.connect(self._on_s3_pair_bg_changed)
        bg_row.addWidget(self.s3_pair_bg_combo)
        bg_row.addStretch(1)
        bg_container = QWidget()
        bg_container.setLayout(bg_row)
        left_layout.addWidget(bg_container)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel("Overlay opacity:"))
        self.s3_pair_opacity_slider = QSlider(Qt.Horizontal)
        self.s3_pair_opacity_slider.setRange(0, 100)
        self.s3_pair_opacity_slider.setValue(int(_DEFAULT_PAIR_OPACITY * 100))
        self.s3_pair_opacity_slider.valueChanged.connect(self._on_s3_pair_opacity_changed)
        op_row.addWidget(self.s3_pair_opacity_slider)
        op_container = QWidget()
        op_container.setLayout(op_row)
        left_layout.addWidget(op_container)

        left_layout.addSpacing(8)
        self.s3_goto_worst_joint_button = QPushButton("Go to worst joint-discordance slice")
        self.s3_goto_worst_joint_button.clicked.connect(self._on_s3_goto_worst_joint)
        left_layout.addWidget(self.s3_goto_worst_joint_button)

        left_layout.addStretch(1)

        # Center: three-panel main viewer.
        center = QWidget()
        center_layout = QVBoxLayout(center)
        viewer = QHBoxLayout()
        center_layout.addLayout(viewer, 3)
        self.s3_orig_pair_panel = BorderedImagePanel()
        self.s3_synth_pair_panel = BorderedImagePanel()
        self.s3_cd_panel = BorderedImagePanel()
        viewer.addWidget(self.s3_orig_pair_panel, 1)
        viewer.addWidget(self.s3_synth_pair_panel, 1)
        viewer.addWidget(self.s3_cd_panel, 1)
        for p in (self.s3_orig_pair_panel, self.s3_synth_pair_panel, self.s3_cd_panel):
            p.sliceScrolled.connect(self._on_any_panel_scroll)

        # Bottom: pair-class trajectory curve + metrics.
        bottom = QHBoxLayout()
        center_layout.addLayout(bottom, 1)

        curve_box = QFrame()
        curve_box.setFrameShape(QFrame.StyledPanel)
        curve_layout = QVBoxLayout(curve_box)
        curve_top = QHBoxLayout()
        curve_top.addWidget(QLabel("<b>Slice-wise pair-class trajectory</b>"))
        curve_top.addStretch(1)
        curve_top.addWidget(QLabel("Show:"))
        self.s3_curve_combo = QComboBox()
        self.s3_curve_combo.addItems(["Stacked (all four classes)", "Joint discordance only"])
        self.s3_curve_combo.currentIndexChanged.connect(self._on_s3_curve_kind_changed)
        curve_top.addWidget(self.s3_curve_combo)
        curve_layout.addLayout(curve_top)
        self.s3_curve_widget = SliceCurveWidget()
        self.s3_curve_widget.sliceJumpRequested.connect(self._on_curve_jump)
        curve_layout.addWidget(self.s3_curve_widget, 1)
        bottom.addWidget(curve_box, 3)

        metrics_box = QFrame()
        metrics_box.setFrameShape(QFrame.StyledPanel)
        metrics_box.setMaximumWidth(380)
        metrics_layout = QVBoxLayout(metrics_box)
        metrics_layout.addWidget(QLabel("<b>Pair-level metrics</b>"))
        self.s3_metrics_label = QLabel("—")
        self.s3_metrics_label.setStyleSheet(_SUMMARY_STYLE)
        self.s3_metrics_label.setWordWrap(True)
        self.s3_metrics_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        metrics_layout.addWidget(self.s3_metrics_label)

        legend_label = QLabel(
            "<b>Class colors</b><br>"
            "<span style='color:#22c55e'>● Green</span> — both concordant<br>"
            "<span style='color:#3b82f6'>● Blue</span> — M1 only<br>"
            "<span style='color:#eab308'>● Yellow</span> — M2 only<br>"
            "<span style='color:#ef4444'>● Red</span> — both discordant"
        )
        legend_label.setStyleSheet(_SUMMARY_STYLE)
        legend_label.setWordWrap(True)
        metrics_layout.addWidget(legend_label)
        metrics_layout.addStretch(1)
        bottom.addWidget(metrics_box)

        outer.addWidget(left)
        outer.addWidget(center, 1)
        return w

    # -----------------------------------------------------------
    # Loading
    # -----------------------------------------------------------

    def _on_load_paired_folders(self):
        original_dir = QFileDialog.getExistingDirectory(
            self, "Select ORIGINAL folder (real PET / CT / MRI NIfTIs)"
        )
        if not original_dir:
            return
        synthetic_dir = QFileDialog.getExistingDirectory(
            self, "Select SYNTHETIC folder (GAN-generated NIfTIs)"
        )
        if not synthetic_dir:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                original_files = discover_paired_nifti_in_folder(Path(original_dir))
                synthetic_files = discover_paired_nifti_in_folder(Path(synthetic_dir))
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to scan folders.\n\n{exc}")
            return

        if len(original_files) != 2:
            QMessageBox.critical(self, "Wrong file count",
                                 f"Original folder must contain exactly 2 NIfTI files; "
                                 f"found {len(original_files)} in {original_dir}.")
            return
        if len(synthetic_files) != 2:
            QMessageBox.critical(self, "Wrong file count",
                                 f"Synthetic folder must contain exactly 2 NIfTI files; "
                                 f"found {len(synthetic_files)} in {synthetic_dir}.")
            return

        suggestion = suggest_m1_m2_assignment(original_files, synthetic_files)
        dlg = ModalityConfirmDialog(original_files, synthetic_files, suggestion, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        confirmed = dlg.get_final_assignment()
        m1_modality = confirmed["m1"]
        m2_modality = confirmed["m2"]
        overrides: Dict[Path, str] = confirmed["modality_overrides"]

        def _pick(files, modality):
            for f in files:
                if overrides.get(f.path, f.modality) == modality:
                    return f
            return None

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                bundle = load_paired_folders(
                    original_root=Path(original_dir),
                    synthetic_root=Path(synthetic_dir),
                    real_m1_file=_pick(original_files, m1_modality),
                    real_m2_file=_pick(original_files, m2_modality),
                    synth_m1_file=_pick(synthetic_files, m1_modality),
                    synth_m2_file=_pick(synthetic_files, m2_modality),
                    modality_m1=m1_modality, modality_m2=m2_modality,
                    comparison_mode=self.comparison_mode,
                )
                attach_error_cache(bundle)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load volumes.\n\n{exc}")
            return

        self.bundle = bundle

        # Initialize state.
        z, y, x = bundle.shape_zyx
        self.state.slice_axial = z // 2
        self.state.slice_coronal = y // 2
        self.state.slice_sagittal = x // 2
        self.state.window_levels = {}
        self.state.s2_thresholds_raw = {}
        self.state.s3_thresholds_raw = {}
        for mod, rule in [(bundle.modality_m1, bundle.rule_m1),
                          (bundle.modality_m2, bundle.rule_m2)]:
            presets = self._threshold_presets(mod)
            default_raw = float(presets[1][1]) if len(presets) >= 2 else 1.0
            self.state.s2_thresholds_raw[mod] = default_raw
            self.state.s3_thresholds_raw[mod] = default_raw
            self.state.window_levels[mod] = self._default_window_level(mod, rule)
        self.state.s2_active_modality_slot = "m1"
        self.state.s2_vis_mode = "signed"
        self.state.s3_pair_background = "m1"

        # Header.
        self.header.setText(
            f"<b>Mode:</b> {self._comparison_mode_label()}<br>"
            f"<b>Loaded:</b> {bundle.modality_m1} (M1) ↔ {bundle.modality_m2} (M2)<br>"
            f"<b>Original:</b> {bundle.original_root}<br>"
            f"&nbsp;&nbsp;Real {bundle.modality_m1}: {bundle.real_m1.path.name} | "
            f"Real {bundle.modality_m2}: {bundle.real_m2.path.name}<br>"
            f"<b>Synthetic:</b> {bundle.synthetic_root}<br>"
            f"&nbsp;&nbsp;Synth {bundle.modality_m1}: {bundle.synth_m1.path.name} | "
            f"Synth {bundle.modality_m2}: {bundle.synth_m2.path.name}<br>"
            f"<b>Shape (Z,Y,X):</b> {bundle.shape_zyx} &nbsp; "
            f"<b>Spacing (mm):</b> {tuple(round(s, 3) for s in bundle.real_m1.spacing_xyz)}"
        )

        self._populate_panels_after_load()
        self.tabs.setEnabled(True)
        self.statusBar().showMessage(
            f"Loaded — Original: {Path(original_dir).name}, Synthetic: {Path(synthetic_dir).name}", 5000,
        )

    def _populate_panels_after_load(self):
        b = self.bundle
        if b is None:
            return

        # Mode 1 panels.
        self.s1_real_m1.configure("real", f"REAL {b.modality_m1}")
        self.s1_synth_m1.configure("synth", f"SYNTHETIC {b.modality_m1}")
        self.s1_real_m2.configure("real", f"REAL {b.modality_m2}")
        self.s1_synth_m2.configure("synth", f"SYNTHETIC {b.modality_m2}")

        self.s1_wl_modality_combo.blockSignals(True)
        self.s1_wl_modality_combo.clear()
        self.s1_wl_modality_combo.addItems([f"M1 ({b.modality_m1})", f"M2 ({b.modality_m2})"])
        self.s1_wl_modality_combo.blockSignals(False)
        self._reload_wl_presets_for_active()

        # Mode 2 controls.
        self.s2_modality_combo.blockSignals(True)
        self.s2_modality_combo.clear()
        self.s2_modality_combo.addItems([f"M1 ({b.modality_m1})", f"M2 ({b.modality_m2})"])
        self.s2_modality_combo.setCurrentIndex(0)
        self.s2_modality_combo.blockSignals(False)
        self._update_s2_threshold_widgets_for_modality(b.modality_m1)
        self._update_s2_slice_slider_range()

        # Mode 3 controls.
        for slot, mod in (("m1", b.modality_m1), ("m2", b.modality_m2)):
            spin, preset, unit = self.s3_threshold_widgets[slot]
            spin.blockSignals(True); preset.blockSignals(True)
            preset.clear()
            preset.addItems([name for (name, _v) in self._threshold_presets(mod)])
            preset.addItem("Custom")
            preset.setCurrentIndex(1)
            unit.setText(f"({mod}: {self._threshold_unit(mod)})")
            spin.setValue(self.state.s3_thresholds_raw.get(mod, 1.0))
            spin.blockSignals(False); preset.blockSignals(False)
        self._update_s3_slice_slider_range()

        # Initial render.
        self._render_active_tab()

    # -----------------------------------------------------------
    # Mode 1 rendering
    # -----------------------------------------------------------

    def _render_s1(self):
        b = self.bundle
        if b is None:
            return
        plane = self.state.plane
        idx = self.state.slice_for_plane(plane)
        max_idx = self._max_slice_for_plane(plane)
        self.s1_slice_label.setText(f"Slice: {idx + 1} / {max_idx + 1}")

        m1_real = extract_slice(self._display_data("real_m1"), plane, idx)
        m1_synth = extract_slice(self._display_data("synth_m1"), plane, idx)
        m2_real = extract_slice(self._display_data("real_m2"), plane, idx)
        m2_synth = extract_slice(self._display_data("synth_m2"), plane, idx)

        wl_m1 = self.state.window_levels.get(b.modality_m1, (0.0, 1.0))
        wl_m2 = self.state.window_levels.get(b.modality_m2, (0.0, 1.0))

        # A/B flip: when toggled, the left-side panels show synthetic instead
        # of real. Right-side stays synthetic so the user always knows which
        # side is the truth-side.
        if self._ab_flip_state == "synth_replaces_real":
            self.s1_real_m1.set_image(apply_window_level(m1_synth, *wl_m1))
            self.s1_real_m2.set_image(apply_window_level(m2_synth, *wl_m2))
        else:
            self.s1_real_m1.set_image(apply_window_level(m1_real, *wl_m1))
            self.s1_real_m2.set_image(apply_window_level(m2_real, *wl_m2))
        self.s1_synth_m1.set_image(apply_window_level(m1_synth, *wl_m1))
        self.s1_synth_m2.set_image(apply_window_level(m2_synth, *wl_m2))

    def _on_s1_wl_modality_changed(self):
        self._reload_wl_presets_for_active()

    def _reload_wl_presets_for_active(self):
        if self.bundle is None:
            return
        idx = max(0, self.s1_wl_modality_combo.currentIndex())
        mod = self.bundle.modality_m1 if idx == 0 else self.bundle.modality_m2
        presets = [("Raw 0-255", 127.5, 255.0)] if self._is_raw_uint8_mode() else WINDOW_PRESETS.get(mod.upper(), [])
        self.s1_wl_preset.blockSignals(True)
        self.s1_wl_preset.clear()
        for name, _c, _w in presets:
            self.s1_wl_preset.addItem(name)
        self.s1_wl_preset.addItem("Custom")
        self.s1_wl_preset.blockSignals(False)
        c, w = self.state.window_levels.get(mod, (0.0, 1.0))
        self.s1_wl_center.blockSignals(True); self.s1_wl_width.blockSignals(True)
        self.s1_wl_center.setValue(c); self.s1_wl_width.setValue(w)
        self.s1_wl_center.blockSignals(False); self.s1_wl_width.blockSignals(False)

    def _on_s1_wl_preset_changed(self, name: str):
        if self.bundle is None or not name:
            return
        idx = max(0, self.s1_wl_modality_combo.currentIndex())
        mod = self.bundle.modality_m1 if idx == 0 else self.bundle.modality_m2
        rule = self.bundle.rule_m1 if idx == 0 else self.bundle.rule_m2
        presets = [("Raw 0-255", 127.5, 255.0)] if self._is_raw_uint8_mode() else WINDOW_PRESETS.get(mod.upper(), [])
        for pname, pc, pw in presets:
            if pname == name:
                if not (pc == pc):                  # NaN means "auto"
                    pc, pw = self._default_window_level(mod, rule)
                self.s1_wl_center.blockSignals(True); self.s1_wl_width.blockSignals(True)
                self.s1_wl_center.setValue(pc); self.s1_wl_width.setValue(pw)
                self.s1_wl_center.blockSignals(False); self.s1_wl_width.blockSignals(False)
                self.state.window_levels[mod] = (float(pc), float(pw))
                self._render_active_tab()
                return

    def _on_wl_changed(self):
        if self.bundle is None:
            return
        idx = max(0, self.s1_wl_modality_combo.currentIndex())
        mod = self.bundle.modality_m1 if idx == 0 else self.bundle.modality_m2
        self.state.window_levels[mod] = (float(self.s1_wl_center.value()),
                                         float(self.s1_wl_width.value()))
        self.state.decouple_wl = self.s1_decouple.isChecked()
        # W/L is shared with Mode 2; render the active tab to reflect changes.
        self._render_active_tab()

    # -----------------------------------------------------------
    # Mode 2 rendering
    # -----------------------------------------------------------

    def _on_s2_modality_changed(self, idx: int):
        self.state.s2_active_modality_slot = "m1" if idx == 0 else "m2"
        b = self.bundle
        if b is not None:
            mod = b.modality_m1 if idx == 0 else b.modality_m2
            self._update_s2_threshold_widgets_for_modality(mod)
        self._render_s2()

    def _update_s2_threshold_widgets_for_modality(self, modality: str):
        if self.bundle is None:
            return
        presets = self._threshold_presets(modality)
        self.s2_threshold_preset.blockSignals(True)
        self.s2_threshold_spin.blockSignals(True)
        self.s2_threshold_preset.clear()
        for name, _v in presets:
            self.s2_threshold_preset.addItem(name)
        self.s2_threshold_preset.addItem("Custom")
        self.s2_threshold_preset.setCurrentIndex(1)
        self.s2_threshold_spin.setValue(self.state.s2_thresholds_raw.get(modality, 1.0))
        self.s2_threshold_unit_label.setText(f"({modality}: {self._threshold_unit(modality)})")
        self.s2_threshold_preset.blockSignals(False)
        self.s2_threshold_spin.blockSignals(False)

    def _on_s2_threshold_preset_changed(self, _idx: int):
        if self.bundle is None:
            return
        name = self.s2_threshold_preset.currentText()
        if name == "Custom":
            return
        slot = self.state.s2_active_modality_slot
        mod = self.bundle.modality_m1 if slot == "m1" else self.bundle.modality_m2
        for pname, pv in self._threshold_presets(mod):
            if pname == name:
                self.s2_threshold_spin.blockSignals(True)
                self.s2_threshold_spin.setValue(float(pv))
                self.s2_threshold_spin.blockSignals(False)
                self.state.s2_thresholds_raw[mod] = float(pv)
                self._render_s2()
                return

    def _on_s2_vis_changed(self, idx: int):
        modes = ["signed", "absolute", "thresholded", "overlay"]
        self.state.s2_vis_mode = modes[idx] if 0 <= idx < len(modes) else "signed"
        # Only thresholded/overlay use the opacity slider — disable when irrelevant.
        self.s2_opacity_slider.setEnabled(self.state.s2_vis_mode in ("thresholded", "overlay"))
        self._render_s2()

    def _on_s2_opacity_changed(self, value: int):
        self.state.s2_overlay_opacity = float(value) / 100.0
        if self.state.s2_vis_mode in ("thresholded", "overlay"):
            self._render_s2()

    def _on_s2_curve_kind_changed(self, idx: int):
        self.state.s2_curve_kind = "mae" if idx == 0 else "jump"
        self._render_s2_curve()

    def _on_s2_slice_slider_changed(self, value: int):
        plane = self.state.plane
        self.state.set_slice_for_plane(plane, value)
        self._render_s2()

    def _update_s2_slice_slider_range(self):
        if self.bundle is None:
            return
        max_idx = self._max_slice_for_plane(self.state.plane)
        self.s2_slice_slider.blockSignals(True)
        self.s2_slice_slider.setRange(0, max_idx)
        self.s2_slice_slider.setValue(self.state.slice_for_plane(self.state.plane))
        self.s2_slice_slider.blockSignals(False)

    def _render_s2(self):
        b = self.bundle
        if b is None:
            return

        slot = self.state.s2_active_modality_slot
        if slot == "m1":
            mod, rule = b.modality_m1, b.rule_m1
            abs_full, signed_full, abs_cap = b.abs_m1, b.signed_m1, b.abs_cap_m1
        else:
            mod, rule = b.modality_m2, b.rule_m2
            abs_full, signed_full, abs_cap = b.abs_m2, b.signed_m2, b.abs_cap_m2

        plane = self.state.plane
        idx = self.state.slice_for_plane(plane)
        max_idx = self._max_slice_for_plane(plane)
        self.s2_slice_value_label.setText(f"{idx + 1} / {max_idx + 1}")

        # Cache spinbox value into state in case user typed it in.
        self.state.s2_thresholds_raw[mod] = float(self.s2_threshold_spin.value())
        thr_phys = self._threshold_value(mod, self.state.s2_thresholds_raw[mod], rule)

        wl = self.state.window_levels.get(mod, self._default_window_level(mod, rule))

        if slot == "m1":
            real_sl = extract_slice(self._display_data("real_m1"), plane, idx)
            synth_sl = extract_slice(self._display_data("synth_m1"), plane, idx)
        else:
            real_sl = extract_slice(self._display_data("real_m2"), plane, idx)
            synth_sl = extract_slice(self._display_data("synth_m2"), plane, idx)
        signed_sl = extract_slice(signed_full, plane, idx)
        abs_sl = np.abs(signed_sl)

        # Real/synthetic panels use the shared W/L (linked with Mode 1).
        self.s2_real_panel.configure("real", f"REAL {mod}")
        self.s2_synth_panel.configure("synth", f"SYNTHETIC {mod}")
        self.s2_real_panel.set_image(apply_window_level(real_sl, *wl))
        self.s2_synth_panel.set_image(apply_window_level(synth_sl, *wl))

        # Error panel.
        clim = max(abs_cap, thr_phys * 2.0, 1e-6)
        if self.state.s2_vis_mode == "signed":
            overlay = signed_diff_to_rgb(signed_sl, thr_phys, clim)
            base_u8 = apply_window_level(real_sl, *wl)
            base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
            mask = (overlay.sum(axis=-1) > 0)[..., None]
            disp = np.where(mask, cv2.addWeighted(base_bgr, 0.45, overlay, 0.55, 0), base_bgr)
            self.s2_error_panel.configure("neutral", f"Signed error — {mod} (red=OVER, blue=UNDER)")
        elif self.state.s2_vis_mode == "absolute":
            overlay = magnitude_diff_to_rgb(abs_sl, thr_phys, clim)
            base_u8 = apply_window_level(real_sl, *wl)
            base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
            mask = (overlay.sum(axis=-1) > 0)[..., None]
            disp = np.where(mask, cv2.addWeighted(base_bgr, 0.45, overlay, 0.55, 0), base_bgr)
            self.s2_error_panel.configure("neutral", f"Absolute error — {mod}")
        elif self.state.s2_vis_mode == "thresholded":
            disp = thresholded_mask_overlay(real_sl, abs_sl, thr_phys, wl,
                                            self.state.s2_overlay_opacity)
            self.s2_error_panel.configure("neutral", f"Thresholded mask — {mod}")
        else:                                       # overlay
            overlay = magnitude_diff_to_rgb(abs_sl, thr_phys, clim)
            base_u8 = apply_window_level(real_sl, *wl)
            base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
            disp = cv2.addWeighted(base_bgr, 1.0 - self.state.s2_overlay_opacity,
                                   overlay, self.state.s2_overlay_opacity, 0)
            self.s2_error_panel.configure("neutral", f"Error overlay — {mod}")
        self.s2_error_panel.set_image(disp)

        self._render_s2_curve()
        self._render_s2_metrics(mod, abs_full, signed_full, thr_phys)

    def _render_s2_curve(self):
        b = self.bundle
        if b is None:
            return
        slot = self.state.s2_active_modality_slot
        mae_traj = b.mae_traj_m1 if slot == "m1" else b.mae_traj_m2
        traj = mae_traj[self.state.plane]
        if self.state.s2_curve_kind == "jump":
            jumps = compute_jump_metric(traj)
            curves = [{
                "y": jumps["jump_curve"],
                "name": "|MAE[z]−MAE[z−1]|",
                "color": "#f87171",
            }]
            self.s2_curve_widget.set_curves(curves, y_label="jump magnitude")
            if jumps["jump_curve"].size > 0:
                self.s2_curve_widget.annotate_x(
                    jumps["worst_jump_index"] - 1,            # right-bound -> jump-curve index
                    color="#fbbf24", label="max jump"
                )
        else:
            curves = [{"y": traj, "name": "slice MAE", "color": "#60a5fa"}]
            self.s2_curve_widget.set_curves(curves, y_label="MAE")
            if traj.size > 0:
                self.s2_curve_widget.annotate_x(int(np.argmax(traj)),
                                                color="#fbbf24", label="worst slice")
        self.s2_curve_widget.set_current_slice(self.state.slice_for_plane(self.state.plane))

    def _render_s2_metrics(self, modality: str, abs_full: np.ndarray,
                           signed_full: np.ndarray, thr_phys: float):
        if abs_full.size == 0:
            self.s2_metrics_label.setText("(no data)")
            return
        b = self.bundle
        slot = self.state.s2_active_modality_slot
        mae_traj = (b.mae_traj_m1 if slot == "m1" else b.mae_traj_m2)[self.state.plane]
        jump = compute_jump_metric(mae_traj)
        unit = self._threshold_unit(modality)
        plane_pc = plane_conditioned_disagreement(abs_full, thr_phys)
        vox_cm3 = b.voxel_volume_mm3 / 1000.0
        vol_above = float(np.sum(abs_full > thr_phys)) * vox_cm3

        rows = [
            f"<b>Modality:</b> {modality}",
            f"<b>Threshold:</b> {thr_phys:.3g} {unit}",
            f"<b>Mean |Δ|:</b> {float(abs_full.mean()):.4g}",
            f"<b>Median |Δ|:</b> {float(np.median(abs_full)):.4g}",
            f"<b>Max |Δ|:</b> {float(abs_full.max()):.4g}",
            f"<b>Mean signed Δ:</b> {float(signed_full.mean()):+.4g}",
            f"<b>% above threshold:</b> {plane_pc['global']:.2f}%",
            f"<b>Volume above threshold:</b> {vol_above:.2f} cm³",
            f"<b>Worst slice ({self.state.plane}):</b> #{int(np.argmax(mae_traj)) + 1} "
            f"(MAE={float(mae_traj.max()):.4g})",
            f"<b>Max jump:</b> {jump['max_jump']:.4g} between slices "
            f"#{jump['worst_jump_index']} and #{jump['worst_jump_index'] + 1}",
            f"<b>Slice-MAE std:</b> {float(mae_traj.std()):.4g}",
            f"<b>Plane breakdown:</b> "
            f"axial {plane_pc['axial']:.2f}% &nbsp; "
            f"sagittal {plane_pc['sagittal']:.2f}% &nbsp; "
            f"coronal {plane_pc['coronal']:.2f}%",
        ]
        self.s2_metrics_label.setText("<br>".join(rows))

    def _on_s2_goto_worst(self):
        b = self.bundle
        if b is None:
            return
        slot = self.state.s2_active_modality_slot
        mae_traj = (b.mae_traj_m1 if slot == "m1" else b.mae_traj_m2)[self.state.plane]
        if mae_traj.size == 0:
            return
        idx = int(np.argmax(mae_traj))
        self.state.set_slice_for_plane(self.state.plane, idx)
        self._sync_slice_sliders()
        self._render_s2()
        self.statusBar().showMessage(
            f"Jumped to {self.state.plane} slice #{idx + 1} (MAE={float(mae_traj[idx]):.4g})", 3000
        )

    # -----------------------------------------------------------
    # Mode 3 rendering
    # -----------------------------------------------------------

    def _on_s3_threshold_preset_changed(self, slot: str):
        if self.bundle is None:
            return
        spin, preset, _unit = self.s3_threshold_widgets[slot]
        name = preset.currentText()
        if name == "Custom":
            return
        mod = self.bundle.modality_m1 if slot == "m1" else self.bundle.modality_m2
        for pname, pv in self._threshold_presets(mod):
            if pname == name:
                spin.blockSignals(True)
                spin.setValue(float(pv))
                spin.blockSignals(False)
                self.state.s3_thresholds_raw[mod] = float(pv)
                self._render_s3()
                return

    def _on_s3_pair_bg_changed(self, idx: int):
        self.state.s3_pair_background = "m1" if idx == 0 else "m2"
        self._render_s3()

    def _on_s3_pair_opacity_changed(self, value: int):
        self.state.s3_pair_opacity = float(value) / 100.0
        self._render_s3()

    def _on_s3_curve_kind_changed(self, idx: int):
        self.state.s3_curve_kind = "stacked" if idx == 0 else "joint_only"
        # Curves are produced inside _render_s3_curve_and_metrics, which is
        # called from _render_s3. Re-render the tab so the change takes effect.
        self._render_s3()

    def _on_s3_slice_slider_changed(self, value: int):
        self.state.set_slice_for_plane(self.state.plane, value)
        self._render_s3()

    def _update_s3_slice_slider_range(self):
        if self.bundle is None:
            return
        max_idx = self._max_slice_for_plane(self.state.plane)
        self.s3_slice_slider.blockSignals(True)
        self.s3_slice_slider.setRange(0, max_idx)
        self.s3_slice_slider.setValue(self.state.slice_for_plane(self.state.plane))
        self.s3_slice_slider.blockSignals(False)

    def _render_s3(self):
        b = self.bundle
        if b is None:
            return

        plane = self.state.plane
        idx = self.state.slice_for_plane(plane)
        max_idx = self._max_slice_for_plane(plane)
        self.s3_slice_value_label.setText(f"slice {idx + 1} / {max_idx + 1}")

        # Cache spinbox values for both modalities.
        for slot, mod in (("m1", b.modality_m1), ("m2", b.modality_m2)):
            spin, _preset, _unit = self.s3_threshold_widgets[slot]
            self.state.s3_thresholds_raw[mod] = float(spin.value())
        thr_m1 = self._threshold_value(b.modality_m1, self.state.s3_thresholds_raw[b.modality_m1], b.rule_m1)
        thr_m2 = self._threshold_value(b.modality_m2, self.state.s3_thresholds_raw[b.modality_m2], b.rule_m2)

        wl_m1 = self.state.window_levels.get(b.modality_m1, self._default_window_level(b.modality_m1, b.rule_m1))
        wl_m2 = self.state.window_levels.get(b.modality_m2, self._default_window_level(b.modality_m2, b.rule_m2))

        m1_real_sl = extract_slice(self._display_data("real_m1"), plane, idx)
        m1_synth_sl = extract_slice(self._display_data("synth_m1"), plane, idx)
        m2_real_sl = extract_slice(self._display_data("real_m2"), plane, idx)
        m2_synth_sl = extract_slice(self._display_data("synth_m2"), plane, idx)
        abs_m1_sl = extract_slice(b.abs_m1, plane, idx)
        abs_m2_sl = extract_slice(b.abs_m2, plane, idx)

        # Pair-fusion panels (original + synthetic).
        orig_fusion = pair_fusion_render(
            m1_real_sl, m2_real_sl, b.modality_m1, b.modality_m2,
            wl_m1, wl_m2, background=self.state.s3_pair_background,
            opacity=self.state.s3_pair_opacity,
        )
        synth_fusion = pair_fusion_render(
            m1_synth_sl, m2_synth_sl, b.modality_m1, b.modality_m2,
            wl_m1, wl_m2, background=self.state.s3_pair_background,
            opacity=self.state.s3_pair_opacity,
        )
        bg_label = b.modality_m1 if self.state.s3_pair_background == "m1" else b.modality_m2
        ov_label = b.modality_m2 if self.state.s3_pair_background == "m1" else b.modality_m1
        self.s3_orig_pair_panel.configure("real", f"ORIGINAL — {ov_label} on {bg_label}")
        self.s3_synth_pair_panel.configure("synth", f"SYNTHETIC — {ov_label} on {bg_label}")
        self.s3_orig_pair_panel.set_image(orig_fusion)
        self.s3_synth_pair_panel.set_image(synth_fusion)

        # CD map composited on the chosen background's REAL slice for clarity.
        if self.state.s3_pair_background == "m1":
            base_sl, base_wl = m1_real_sl, wl_m1
        else:
            base_sl, base_wl = m2_real_sl, wl_m2
        cd_disp = four_class_fusion_with_base(base_sl, base_wl, abs_m1_sl, thr_m1, abs_m2_sl, thr_m2)
        self.s3_cd_panel.configure("neutral", f"Concordance / Discordance map ({plane})")
        self.s3_cd_panel.set_image(cd_disp)

        self._render_s3_curve_and_metrics(thr_m1, thr_m2)

    def _render_s3_curve_and_metrics(self, thr_m1: float, thr_m2: float):
        b = self.bundle
        if b is None:
            return
        axis = plane_axis(self.state.plane)
        bad_m1 = b.abs_m1 > thr_m1
        bad_m2 = b.abs_m2 > thr_m2
        traj = compute_pair_class_trajectory(bad_m1, bad_m2, axis)

        if self.state.s3_curve_kind == "stacked":
            curves = [
                {"y": traj["concordant"], "name": "concordant", "color": "#22c55e"},
                {"y": traj["m1_only"],    "name": "M1 only",    "color": "#3b82f6"},
                {"y": traj["m2_only"],    "name": "M2 only",    "color": "#eab308"},
                {"y": traj["joint"],      "name": "joint",      "color": "#ef4444"},
            ]
            self.s3_curve_widget.set_curves(curves, y_label="% of slice voxels")
        else:
            curves = [{"y": traj["joint"], "name": "joint discordance %",
                       "color": "#ef4444", "fill": True}]
            self.s3_curve_widget.set_curves(curves, y_label="% joint discordance")
        if traj["joint"].size > 0:
            self.s3_curve_widget.annotate_x(int(np.argmax(traj["joint"])),
                                            color="#fbbf24", label="worst joint")
        self.s3_curve_widget.set_current_slice(self.state.slice_for_plane(self.state.plane))

        # Pair-level metrics.
        n_total = float(bad_m1.size) if bad_m1.size else 1.0
        only_m1 = bad_m1 & ~bad_m2
        only_m2 = ~bad_m1 & bad_m2
        both = bad_m1 & bad_m2
        none = ~bad_m1 & ~bad_m2
        vox_cm3 = b.voxel_volume_mm3 / 1000.0

        worst_joint = int(np.argmax(traj["joint"])) if traj["joint"].size else 0
        worst_joint_pct = float(traj["joint"].max()) if traj["joint"].size else 0.0

        rows = [
            f"<b>{b.modality_m1} threshold:</b> {thr_m1:.3g} {self._threshold_unit(b.modality_m1)}",
            f"<b>{b.modality_m2} threshold:</b> {thr_m2:.3g} {self._threshold_unit(b.modality_m2)}",
            "",
            f"<b>Concordant:</b> {float(none.sum()) / n_total * 100.0:.2f}% &nbsp; "
            f"<span style='color:#22c55e'>(green)</span>",
            f"<b>{b.modality_m1}-only:</b> {float(only_m1.sum()) / n_total * 100.0:.2f}% &nbsp; "
            f"<span style='color:#3b82f6'>(blue)</span>",
            f"<b>{b.modality_m2}-only:</b> {float(only_m2.sum()) / n_total * 100.0:.2f}% &nbsp; "
            f"<span style='color:#eab308'>(yellow)</span>",
            f"<b>Joint:</b> {float(both.sum()) / n_total * 100.0:.2f}% &nbsp; "
            f"<span style='color:#ef4444'>(red)</span>",
            "",
            f"<b>Volumes (cm³):</b> M1-only {float(only_m1.sum()) * vox_cm3:.2f}, "
            f"M2-only {float(only_m2.sum()) * vox_cm3:.2f}, "
            f"joint {float(both.sum()) * vox_cm3:.2f}",
            f"<b>Worst joint slice ({self.state.plane}):</b> #{worst_joint + 1} "
            f"({worst_joint_pct:.2f}%)",
        ]
        self.s3_metrics_label.setText("<br>".join(rows))
        # Cache trajectories so the worst-joint button can use them without recomputing.
        self._last_pair_class_trajectory = traj

    def _on_s3_goto_worst_joint(self):
        if self.bundle is None or not hasattr(self, "_last_pair_class_trajectory"):
            return
        traj = self._last_pair_class_trajectory["joint"]
        if traj.size == 0:
            return
        idx = int(np.argmax(traj))
        self.state.set_slice_for_plane(self.state.plane, idx)
        self._sync_slice_sliders()
        self._render_s3()
        self.statusBar().showMessage(
            f"Jumped to {self.state.plane} slice #{idx + 1} (joint discordance {float(traj[idx]):.2f}%)", 3000
        )

    # -----------------------------------------------------------
    # Cross-tab plumbing
    # -----------------------------------------------------------

    def _max_slice_for_plane(self, plane: str) -> int:
        z, y, x = self.bundle.shape_zyx
        return {"axial": z - 1, "coronal": y - 1, "sagittal": x - 1}[plane.lower()]

    def _sync_slice_sliders(self):
        """Push current state.slice_for_plane into both Mode 2 and Mode 3 sliders."""
        if self.bundle is None:
            return
        idx = self.state.slice_for_plane(self.state.plane)
        for sl in (self.s2_slice_slider, self.s3_slice_slider):
            sl.blockSignals(True)
            sl.setValue(idx)
            sl.blockSignals(False)

    def _on_any_panel_scroll(self, steps: int):
        if self.bundle is None:
            return
        idx = self.state.slice_for_plane(self.state.plane) + int(steps)
        idx = max(0, min(self._max_slice_for_plane(self.state.plane), idx))
        self.state.set_slice_for_plane(self.state.plane, idx)
        self._sync_slice_sliders()
        self._render_active_tab()

    def _on_curve_jump(self, idx: int):
        if self.bundle is None:
            return
        idx = max(0, min(self._max_slice_for_plane(self.state.plane), int(idx)))
        self.state.set_slice_for_plane(self.state.plane, idx)
        self._sync_slice_sliders()
        self._render_active_tab()

    def _render_active_tab(self):
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._render_s1()
        elif idx == 1:
            self._render_s2()
        elif idx == 2:
            self._render_s3()

    def _on_tab_changed(self, _idx: int):
        self._render_active_tab()

    def _on_plane_changed(self, plane: str):
        self.state.plane = plane.lower()
        for combo in (self.s1_plane_combo, self.s2_plane_combo, self.s3_plane_combo):
            if combo.currentText() != plane:
                combo.blockSignals(True); combo.setCurrentText(plane); combo.blockSignals(False)
        if self.bundle is not None:
            self._update_s2_slice_slider_range()
            self._update_s3_slice_slider_range()
        self._render_active_tab()

    def _goto_worst_slice(self, slot: str):
        b = self.bundle
        if b is None:
            return
        traj = (b.mae_traj_m1 if slot == "m1" else b.mae_traj_m2)[self.state.plane]
        if traj.size == 0:
            return
        idx = int(np.argmax(traj))
        self.state.set_slice_for_plane(self.state.plane, idx)
        self._sync_slice_sliders()
        self._render_active_tab()
        self.statusBar().showMessage(
            f"Jumped to {self.state.plane} slice #{idx + 1} ({slot.upper()} MAE={float(traj[idx]):.4g})", 3000
        )

    def _on_ab_flip(self):
        if self.bundle is None:
            return
        if self._ab_flip_state == "real":
            self._ab_flip_state = "synth_replaces_real"
            self.statusBar().showMessage("A/B FLIP — left panels now show SYNTHETIC", 2000)
        else:
            self._ab_flip_state = "real"
            self.statusBar().showMessage("A/B FLIP — left panels show REAL", 2000)
        if self.tabs.currentIndex() == 0:
            self._render_s1()

    def _schedule_render(self, *_args):
        # Debounce — used by threshold spinboxes that fire valueChanged at every keystroke.
        self._render_timer.start()
