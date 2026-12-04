from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from scipy.ndimage import zoom

import numpy as np
import cv2
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QDoubleSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

import pyvista as pv
from pyvistaqt import QtInteractor

from dicom_viewer import dicom_loader
from dicom_viewer import nifti_loader
from dicom_viewer.slice_label import SliceLabel

pv.global_theme.multi_samples = 4
pv.global_theme.smooth_shading = True


# Shared UI styling so dark/light theming and minor tweaks don't require hunting
# through dozens of inline setStyleSheet calls.
_PANEL_LABEL_STYLE = 'color:#f9fafb; background:#1f2937; padding:6px 8px; border-radius:6px;'
_SUMMARY_STYLE = 'color:#f9fafb; background:#1f2937; padding:8px 10px; border-radius:6px;'
_VIEW_PANEL_STYLE = "QLabel {background:#000000; border:1px solid #3b4252; border-radius:6px;}"
_ANALYSIS_VIEW_STYLE = "QLabel {background:#000000; border:1px solid #3b4252; border-radius:8px;}"

@dataclass
class SeriesData:
    name: str
    path: str
    # Only populated for DICOM loads; NIfTI has no per-slice pydicom datasets.
    # Currently only stored for completeness — not read anywhere downstream.
    patient: Optional[list]
    hu_volume: np.ndarray
    display_volume: np.ndarray
    metadata: list[tuple[str, str]]
    spacing_zyx: tuple[float, float, float]


# ----------------------------------------------------------------------------
# Volume source helpers — shared by both windows so DICOM and NIfTI flow
# through identical code paths from the file picker onward.
# ----------------------------------------------------------------------------

def _open_volume_dialog(parent, name: str, source_type: str) -> str:
    """Run the file/directory picker for the chosen source type. Returns '' on cancel."""
    if source_type == 'dicom':
        return QFileDialog.getExistingDirectory(parent, f'Choose DICOM directory for {name}')
    # NIfTI
    path, _ = QFileDialog.getOpenFileName(
        parent,
        f'Choose NIfTI file for {name}',
        '',
        'NIfTI files (*.nii *.nii.gz);;All files (*)',
    )
    return path


def _load_volume_data(path: str, source_type: str, parent_for_dialogs):
    """Load a DICOM directory or a NIfTI file. Returns (hu_volume, metadata, spacing_zyx, patient_or_None).

    For NIfTI, prompts the user to confirm the inferred modality — NIfTI has no
    Modality tag so we have to ask. The DICOM path is unchanged.
    """
    if source_type == 'dicom':
        patient = dicom_loader.load_scan(path)
        hu_volume = dicom_loader.get_pixels_hu(patient)
        metadata = dicom_loader.load_dcm_info(path, private=False)
        spacing = dicom_loader.get_spacing(patient)
        return hu_volume, metadata, spacing, patient

    # NIfTI
    volume, spacing = nifti_loader.load_nifti_volume(path)
    guessed = nifti_loader.guess_modality(volume)
    options = ['CT', 'MR', 'PT', 'Other']
    try:
        default_idx = options.index(guessed)
    except ValueError:
        default_idx = 0
    chosen, ok = QInputDialog.getItem(
        parent_for_dialogs,
        'Confirm modality',
        f'NIfTI files do not store modality. Detected: {guessed}.\nConfirm or change:',
        options,
        default_idx,
        False,
    )
    if not ok:
        raise RuntimeError('Modality selection cancelled.')
    if chosen == 'Other':
        chosen = 'OT'
    metadata = nifti_loader.make_nifti_metadata(chosen)
    return volume, metadata, spacing, None


class SliceView(SliceLabel):
    sliceScrolled = pyqtSignal(str, int)

    def __init__(self, orientation: str, parent=None):
        super().__init__(parent)
        self.type = orientation
        self.orientation = orientation
        self.setMouseTracking(True)
        self.setMinimumSize(255, 255)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(_VIEW_PANEL_STYLE)
        # Wheel coalescing: a fast scroll fires many events back-to-back. The
        # first event in a burst fires immediately for responsiveness; further
        # events within a 20 ms window accumulate and emit as a single batched
        # step when the window closes. Caps render rate to ~50 Hz under fast
        # scroll without making single-notch scrolls feel laggy.
        self._wheel_accum = 0
        self._wheel_timer = QTimer(self)
        self._wheel_timer.setSingleShot(True)
        self._wheel_timer.setInterval(20)
        self._wheel_timer.timeout.connect(self._flush_wheel)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width: int) -> int:
        return width

    def sizeHint(self):
        return self.minimumSize()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            event.accept()
            return
        step = 1 if delta > 0 else -1
        if self._wheel_timer.isActive():
            # Inside the coalesce window — accumulate; the timer will flush.
            self._wheel_accum += step
        else:
            # First event in a new burst: fire now, open the window.
            self.sliceScrolled.emit(self.orientation, step)
            self._wheel_timer.start()
        event.accept()

    def _flush_wheel(self):
        if self._wheel_accum != 0:
            self.sliceScrolled.emit(self.orientation, self._wheel_accum)
            self._wheel_accum = 0


class DicomViewerMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.series1: Optional[SeriesData] = None
        self.series2: Optional[SeriesData] = None
        self.active_series_key: Optional[str] = None
        self.current_mode = "series"
        self.index_z = 0
        self.index_y = 0
        self.index_x = 0
        self.cross_recalc = True
        self._overlay_cache = {}
        # 3D caches:
        # - _grid_cache_single: pv.ImageData built from each series' hu_volume,
        #   used for single-series 3D rendering. Keyed by id(series). The
        #   construction is ~500 ms on a CT-sized volume so caching is critical.
        # - _fused_3d_cache: full output of the fused-3D prep (base/overlay
        #   grids + nan-masked overlay data). Keyed on the trio
        #   (id(series1), id(series2), fusion-base-flag). Computing the
        #   overlay percentile and nan-mask alone is several seconds for a
        #   CT-sized volume — the freeze seen in fused 3D mode.
        # Both are invalidated explicitly on series load and on reset.
        self._grid_cache_single: dict = {}
        self._fused_3d_cache: dict = {}
        # Set true whenever the user changes series, fusion base, or mode — the
        # next 3D render will then reset the camera. Otherwise camera stays put
        # while the user adjusts opacity, threshold, shading, etc.
        self._first_3d_render = True
        # Debounce timer for the 3D threshold spinbox. Without this, typing
        # "1500" triggers four full 3D rebuilds (one per keystroke).
        self._threshold_timer = QTimer(self)
        self._threshold_timer.setSingleShot(True)
        self._threshold_timer.setInterval(200)
        self._threshold_timer.timeout.connect(self._on_3d_controls_changed)

        self.setWindowTitle("Advanced DICOM Viewer")
        self._build_ui()
        self._build_menu()
        self._bind_actions()
        self._update_controls()
        self._show_startup_state()
        self.showMaximized()

    def _clear_3d_caches(self):
        """Drop cached grids and fused-3D prep. Call after any series load or reset."""
        self._grid_cache_single.clear()
        self._fused_3d_cache.clear()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        top_bar = QHBoxLayout()
        root.addLayout(top_bar)

        meta_group = QGroupBox("Series Information")
        meta_layout = QVBoxLayout(meta_group)
        self.meta_label = QLabel("Load a DICOM series from the File menu to begin.")
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet("font-size:13px; line-height:1.4;")
        meta_layout.addWidget(self.meta_label)
        top_bar.addWidget(meta_group, 3)

        controls_group = QGroupBox("Viewer Controls")
        controls_layout = QHBoxLayout(controls_group)
        self.btn_series1 = QPushButton("View Series 1")
        self.btn_series2 = QPushButton("View Series 2")
        self.btn_fused = QPushButton("Fused View")
        self.chk_enable_3d = QCheckBox("Enable 3D View")
        self.chk_enable_3d.setChecked(False)
        self.cmb_fusion_base = QComboBox()
        self.cmb_fusion_base.addItems(["Base: Series 1 | Overlay: Series 2", "Base: Series 2 | Overlay: Series 1"])
        self.cmb_fusion_colormap = QComboBox()
        self.cmb_fusion_colormap.addItems(["JET", "HOT", "TURBO", "VIRIDIS", "PLASMA", "MAGMA", "OCEAN"])
        self.cmb_fusion_base.setEnabled(False)
        self.cmb_fusion_colormap.setEnabled(False)
        for btn in (self.btn_series1, self.btn_series2, self.btn_fused):
            btn.setMinimumHeight(36)
            controls_layout.addWidget(btn)
        controls_layout.addWidget(QLabel("Fusion"))
        controls_layout.addWidget(self.cmb_fusion_base)
        controls_layout.addWidget(QLabel("Pseudocolor"))
        controls_layout.addWidget(self.cmb_fusion_colormap)
        controls_layout.addWidget(self.chk_enable_3d)
        top_bar.addWidget(controls_group, 2)

        self.render_controls_group = QGroupBox("3D Render Controls")
        rc_layout = QHBoxLayout(self.render_controls_group)
        self.cmb_render_mode = QComboBox()
        self.cmb_render_mode.addItems([
            "Volume Rendering",
            "Bone Surface",
            "Soft Tissue Surface",
            "Lung Surface",
            "Maximum Intensity Projection",
        ])
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(["Auto", "CT-Bone", "CT-Soft Tissue", "CT-Lung", "PET", "MRI-General"])
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(-1500, 4000)
        self.spin_threshold.setSingleStep(25)
        self.spin_threshold.setValue(300)
        self.sld_opacity = QSlider(Qt.Horizontal)
        self.sld_opacity.setRange(1, 100)
        self.sld_opacity.setValue(25)
        self.lbl_opacity = QLabel("0.25")
        self.chk_shading = QCheckBox("Shading")
        self.chk_shading.setChecked(True)
        self.chk_clip = QCheckBox("Clip Plane")
        self.cmb_bg_mode = QComboBox()
        self.cmb_bg_mode.addItems(["Dark", "Light"])
        self.btn_refresh_3d = QPushButton("Refresh 3D")
        self.btn_reset_cam = QPushButton("Reset Camera")
        self.btn_axial_cam = QPushButton("Axial")
        self.btn_coronal_cam = QPushButton("Coronal")
        self.btn_sagittal_cam = QPushButton("Sagittal")
        for w in (
            QLabel("Mode"), self.cmb_render_mode,
            QLabel("Preset"), self.cmb_preset,
            QLabel("Threshold"), self.spin_threshold,
            QLabel("Opacity"), self.sld_opacity, self.lbl_opacity,
            self.chk_shading, self.chk_clip,
            QLabel("Background"), self.cmb_bg_mode,
            self.btn_refresh_3d, self.btn_reset_cam,
            self.btn_axial_cam, self.btn_coronal_cam, self.btn_sagittal_cam,
        ):
            rc_layout.addWidget(w)
        root.addWidget(self.render_controls_group)

        grid = QGridLayout()
        grid.setSpacing(10)
        root.addLayout(grid, 1)

        self.axial_view = SliceView("axial")
        self.sagittal_view = SliceView("sagittal")
        self.coronal_view = SliceView("coronal")

        self.view3d_container = QFrame()
        self.view3d_container.setStyleSheet("QFrame {background:#111827; border:1px solid #3b4252; border-radius:8px;}")
        view3d_layout = QVBoxLayout(self.view3d_container)
        view3d_layout.setContentsMargins(6, 6, 6, 6)
        view3d_layout.setSpacing(6)
        self.view3d_title = QLabel("3D View")
        self.view3d_title.setStyleSheet("color:white; font-weight:600; padding-left:4px;")
        view3d_layout.addWidget(self.view3d_title)
        self.plotter = QtInteractor(self.view3d_container)
        self.plotter.set_background("#111827")
        self.plotter.add_axes(line_width=2)
        self.plotter.show_grid(color="gray")
        view3d_layout.addWidget(self.plotter.interactor, 1)

        grid.addWidget(self._wrap_panel("Axial", self.axial_view), 0, 0)
        grid.addWidget(self._wrap_panel("Sagittal", self.sagittal_view), 0, 1)
        grid.addWidget(self._wrap_panel("Coronal", self.coronal_view), 1, 0)
        grid.addWidget(self.view3d_container, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _wrap_panel(self, title: str, widget: QWidget) -> QWidget:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(widget, alignment=Qt.AlignCenter)
        return box

    def _build_menu(self):
        menu = self.menuBar().addMenu("File")

        # Each "Load Series" gets a submenu with DICOM / NIfTI options.
        # Submenus keep the menubar tidy and make the format choice explicit
        # without requiring an extra modal dialog.
        first_menu = menu.addMenu("Load First (PET/CT/MRI) Series")
        self.action_load_first_dicom = QAction("DICOM directory...", self)
        self.action_load_first_nifti = QAction("NIfTI file (.nii / .nii.gz)...", self)
        first_menu.addAction(self.action_load_first_dicom)
        first_menu.addAction(self.action_load_first_nifti)

        second_menu = menu.addMenu("Load Second (PET/CT/MRI) Series")
        self.action_load_second_dicom = QAction("DICOM directory...", self)
        self.action_load_second_nifti = QAction("NIfTI file (.nii / .nii.gz)...", self)
        second_menu.addAction(self.action_load_second_dicom)
        second_menu.addAction(self.action_load_second_nifti)

        menu.addSeparator()
        self.action_reset = QAction("Reset", self)
        menu.addAction(self.action_reset)

    def _bind_actions(self):
        self.action_load_first_dicom.triggered.connect(lambda: self.load_series("series1", "dicom"))
        self.action_load_first_nifti.triggered.connect(lambda: self.load_series("series1", "nifti"))
        self.action_load_second_dicom.triggered.connect(lambda: self.load_series("series2", "dicom"))
        self.action_load_second_nifti.triggered.connect(lambda: self.load_series("series2", "nifti"))
        self.action_reset.triggered.connect(self.reset_viewer)
        self.btn_series1.clicked.connect(lambda: self.activate_series("series1"))
        self.btn_series2.clicked.connect(lambda: self.activate_series("series2"))
        self.btn_fused.clicked.connect(self.show_fused)
        self.cmb_fusion_base.currentTextChanged.connect(self._on_fusion_controls_changed)
        self.cmb_fusion_colormap.currentTextChanged.connect(self._on_fusion_controls_changed)
        self.chk_enable_3d.toggled.connect(self.toggle_3d_panel)
        self.cmb_render_mode.currentTextChanged.connect(self._on_3d_controls_changed)
        self.cmb_preset.currentTextChanged.connect(self._on_3d_preset_changed)
        # Debounce the threshold spinbox — see _threshold_timer in __init__.
        self.spin_threshold.valueChanged.connect(lambda _=None: self._threshold_timer.start())
        self.sld_opacity.valueChanged.connect(self._sync_opacity_label)
        self.sld_opacity.sliderReleased.connect(self._on_3d_controls_changed)
        self.chk_shading.toggled.connect(self._on_3d_controls_changed)
        self.chk_clip.toggled.connect(self._on_3d_controls_changed)
        # Background mode is purely a renderer-side property — no need to
        # rebuild the volume when it changes.
        self.cmb_bg_mode.currentTextChanged.connect(self._on_3d_bg_changed)
        self.btn_refresh_3d.clicked.connect(lambda: self._render_3d(self._current_series()) if self._current_series() is not None and self.chk_enable_3d.isChecked() else None)
        self.btn_reset_cam.clicked.connect(self._reset_3d_camera)
        self.btn_axial_cam.clicked.connect(lambda: self._set_3d_camera("axial"))
        self.btn_coronal_cam.clicked.connect(lambda: self._set_3d_camera("coronal"))
        self.btn_sagittal_cam.clicked.connect(lambda: self._set_3d_camera("sagittal"))

        self.axial_view.mpsignal.connect(self.on_cross_clicked)
        self.sagittal_view.mpsignal.connect(self.on_cross_clicked)
        self.coronal_view.mpsignal.connect(self.on_cross_clicked)
        self.axial_view.sliceScrolled.connect(self.on_slice_scrolled)
        self.sagittal_view.sliceScrolled.connect(self.on_slice_scrolled)
        self.coronal_view.sliceScrolled.connect(self.on_slice_scrolled)

    def _show_startup_state(self):
        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.clear_to_black()
            view.setStyleSheet(
                "QLabel {background:#000000; border:1px solid #3b4252; border-radius:6px; color:#d8dee9;}"
            )
        self.plotter.clear()
        self._apply_3d_background()
        fg = self._background_colors()[1]
        self.plotter.add_text("3D view is disabled. Load a series and enable the checkbox.", position="upper_left", font_size=12, color=fg)

    def _update_controls(self):
        has_s1 = self.series1 is not None
        has_s2 = self.series2 is not None
        has_any = has_s1 or has_s2
        self.btn_series1.setEnabled(has_s1)
        self.btn_series2.setEnabled(has_s2)
        fused_ready = self.series1 is not None and self.series2 is not None
        self.btn_fused.setEnabled(fused_ready)
        self.cmb_fusion_base.setEnabled(fused_ready)
        self.cmb_fusion_colormap.setEnabled(fused_ready)
        self.chk_enable_3d.setEnabled(has_any)
        self.render_controls_group.setEnabled(has_any and self.chk_enable_3d.isChecked())
        if not has_any:
            self.chk_enable_3d.setChecked(False)

    @staticmethod
    def _linear_convert(volume: np.ndarray) -> np.ndarray:
        vol = np.asarray(volume, dtype=np.float32)
        vmax = float(np.max(vol))
        vmin = float(np.min(vol))
        if vmax <= vmin:
            return np.zeros_like(vol, dtype=np.uint8)
        convert_scale = 255.0 / (vmax - vmin)
        return (convert_scale * vol - (convert_scale * vmin)).astype(np.uint8)

    @staticmethod
    def _modality_from_metadata(metadata: list[tuple[str, str]]) -> str:
        return {k: v for k, v in metadata}.get("Modality", "").upper()

    def _make_display_volume(self, volume: np.ndarray, modality: str) -> np.ndarray:
        vol = np.asarray(volume, dtype=np.float32)
        modality = (modality or "").upper()

        if modality in {"PT", "PET"}:
            vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
            vol = np.maximum(vol, 0.0)
            lo = float(np.percentile(vol, 1.0))
            hi = float(np.percentile(vol, 99.7))
            if hi <= lo:
                hi = float(np.max(vol))
                lo = float(np.min(vol))
            clipped = np.clip(vol, lo, hi)
            norm = (clipped - lo) / max(hi - lo, 1e-6)
            # gamma brighten low-to-mid uptake for more useful PET slice viewing
            norm = np.power(norm, 0.65)
            return np.clip(norm * 255.0, 0, 255).astype(np.uint8)

        if "CT" in modality:
            # soft-tissue viewing window keeps CT slices natural in 2D
            center, width = 40.0, 400.0
            lo = center - width / 2.0
            hi = center + width / 2.0
            clipped = np.clip(vol, lo, hi)
            norm = (clipped - lo) / max(hi - lo, 1e-6)
            return np.clip(norm * 255.0, 0, 255).astype(np.uint8)

        lo = float(np.percentile(vol, 1.0))
        hi = float(np.percentile(vol, 99.0))
        if hi <= lo:
            return self._linear_convert(vol)
        clipped = np.clip(vol, lo, hi)
        norm = (clipped - lo) / max(hi - lo, 1e-6)
        return np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    def load_series(self, key: str, source_type: str = 'dicom'):
        name = "Series 1" if key == "series1" else "Series 2"
        path = _open_volume_dialog(self, name, source_type)
        if not path:
            return
        try:
            hu_volume, metadata, spacing, patient = _load_volume_data(path, source_type, self)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load {source_type.upper()} source.\n\n{exc}")
            return

        series = SeriesData(
            name=name,
            path=path,
            patient=patient,
            hu_volume=hu_volume,
            display_volume=self._make_display_volume(hu_volume, self._modality_from_metadata(metadata)),
            metadata=metadata,
            spacing_zyx=spacing,
        )
        setattr(self, key, series)
        self._overlay_cache.clear()
        # Drop cached grids/fused-prep that referred to the previous SeriesData
        # at this slot. New series → new id → would miss the cache anyway, but
        # this also lets the old volume be GC'd promptly.
        self._clear_3d_caches()
        status_msg = f"{name} loaded: {Path(path).name}"
        if self.active_series_key is None or self.active_series_key == key:
            self.activate_series(key)
            self.statusBar().showMessage(status_msg, 3000)
        else:
            self._update_controls()
            self.statusBar().showMessage(status_msg, 3000)
            self._refresh_metadata()

        QMessageBox.information(self, "Load Complete", f"{name} Loaded Successfully")

    def _current_series(self) -> Optional[SeriesData]:
        active_key = getattr(self, "active_series_key", None)
        if active_key == "series1":
            return getattr(self, "series1", None)
        if active_key == "series2":
            return getattr(self, "series2", None)
        return None

    def _interaction_series(self) -> Optional[SeriesData]:
        if self.current_mode == "fused":
            if self.series1 is None or self.series2 is None:
                return self.series1 or self.series2
            return self.series1 if self._fusion_base_is_series1() else self.series2
        return self._current_series()

    def activate_series(self, key: str):
        series = self.series1 if key == "series1" else self.series2
        if series is None:
            return
        self.active_series_key = key
        self.current_mode = "series"
        self._first_3d_render = True
        z, y, x = series.display_volume.shape
        self.index_z = z // 2
        self.index_y = y // 2
        self.index_x = x // 2
        self._refresh_metadata()
        self._render_slices_only()
        self._update_controls()
        self.statusBar().showMessage(f"Viewing {series.name}")

    def show_fused(self):
        if self.series1 is None or self.series2 is None:
            return
        # active_series_key follows the fusion *base* selection, not always Series 1.
        self.active_series_key = "series1" if self._fusion_base_is_series1() else "series2"
        self.current_mode = "fused"
        self._first_3d_render = True
        z, y, x = self.series1.display_volume.shape
        self.index_z = max(0, min(z - 1, self.index_z))
        self.index_y = max(0, min(y - 1, self.index_y))
        self.index_x = max(0, min(x - 1, self.index_x))
        self._refresh_metadata()
        self._render_slices_only()
        base_name = "Series 1" if self._fusion_base_is_series1() else "Series 2"
        overlay_name = "Series 2" if self._fusion_base_is_series1() else "Series 1"
        self.statusBar().showMessage(f"Fused view: {base_name} base + {overlay_name} {self.cmb_fusion_colormap.currentText()} pseudocolour")

    def reset_viewer(self):
        self.series1 = None
        self.series2 = None
        self._overlay_cache.clear()
        self._clear_3d_caches()
        self.active_series_key = None
        self.current_mode = "series"
        self.index_z = self.index_y = self.index_x = 0
        self._show_startup_state()
        self._refresh_metadata()
        self._update_controls()
        self.statusBar().showMessage("Viewer reset")

    def toggle_3d_panel(self, enabled: bool):
        self.view3d_container.setVisible(enabled)
        self.render_controls_group.setEnabled(enabled and self._current_series() is not None)
        if enabled and self._current_series() is not None:
            # Coming back from a hidden state — reset camera so the user gets a sane view.
            self._first_3d_render = True
            self._render_3d(self._current_series())
        else:
            self.plotter.clear()
            self._apply_3d_background()
            fg = self._background_colors()[1]
            self.plotter.add_text("3D view disabled. Enable 3D View to render the active series.", position="upper_left", font_size=12, color=fg)
            self.plotter.render()

    def on_slice_scrolled(self, orientation: str, step: int):
        series = self._interaction_series()
        if series is None:
            return
        v1, v2, v3 = series.display_volume.shape
        if orientation == "axial":
            self.index_z = max(0, min(v1 - 1, self.index_z + step))
        elif orientation == "sagittal":
            self.index_x = max(0, min(v3 - 1, self.index_x + step))
        elif orientation == "coronal":
            self.index_y = max(0, min(v2 - 1, self.index_y + step))
        self._render_slices_only()

    def on_cross_clicked(self, orientation: str):
        series = self._interaction_series()
        if series is None:
            return
        v1, v2, v3 = series.display_volume.shape
        self.cross_recalc = False

        if orientation == "axial":
            if self.axial_view.imgpos_x is None or self.axial_view.imgpos_y is None:
                return
            self.index_x = int(self.axial_view.imgpos_x)
            self.index_y = int(self.axial_view.imgpos_y)
        elif orientation == "sagittal":
            if self.sagittal_view.imgpos_x is None or self.sagittal_view.imgpos_y is None:
                return
            self.index_y = int(self.sagittal_view.imgpos_x)
            self.index_z = int(v1 - 1 - self.sagittal_view.imgpos_y)
        elif orientation == "coronal":
            if self.coronal_view.imgpos_x is None or self.coronal_view.imgpos_y is None:
                return
            self.index_x = int(self.coronal_view.imgpos_x)
            self.index_z = int(v1 - 1 - self.coronal_view.imgpos_y)

        self.index_z = max(0, min(v1 - 1, self.index_z))
        self.index_y = max(0, min(v2 - 1, self.index_y))
        self.index_x = max(0, min(v3 - 1, self.index_x))
        if self.current_mode == "fused" and not (self.series1 and self.series2):
            self.current_mode = "series"
        self._render_slices_only()
        self.cross_recalc = True


    def _set_view_crosscenter(self, view, x_index: int, y_index: int, x_size: int, y_size: int):
        rect = view._get_square_rect()
        if rect.width() <= 1 or rect.height() <= 1:
            view.crosscenter = [rect.left(), rect.top()]
            return

        x = rect.left() + int(round(x_index * (rect.width() - 1) / max(x_size - 1, 1)))
        y = rect.top() + int(round(y_index * (rect.height() - 1) / max(y_size - 1, 1)))
        view.crosscenter = [x, y]

    def resizeEvent(self, event):
        super().resizeEvent(event)
        series = self._interaction_series()
        if series is not None:
            self._render_slices(series)

    def _fusion_base_is_series1(self) -> bool:
        return self.cmb_fusion_base.currentIndex() == 0

    def _fusion_colormap_code(self) -> int:
        mapping = {
            "JET": cv2.COLORMAP_JET,
            "HOT": cv2.COLORMAP_HOT,
            "TURBO": cv2.COLORMAP_TURBO,
            "VIRIDIS": cv2.COLORMAP_VIRIDIS,
            "PLASMA": cv2.COLORMAP_PLASMA,
            "MAGMA": cv2.COLORMAP_MAGMA,
            "OCEAN": cv2.COLORMAP_OCEAN,
        }
        return mapping.get(self.cmb_fusion_colormap.currentText(), cv2.COLORMAP_JET)

    def _on_fusion_controls_changed(self):
        if self.current_mode == "fused" and self.series1 is not None and self.series2 is not None:
            new_key = "series1" if self._fusion_base_is_series1() else "series2"
            if new_key != self.active_series_key:
                # Swapping fusion base is a real view change — reset camera.
                self._first_3d_render = True
                self.active_series_key = new_key
            self._overlay_cache.clear()
            # Fusion text in the metadata label depends on base/colormap selection,
            # so refresh it here; _render_slices_only does not.
            self._refresh_metadata()
            self._render_slices_only()

    def _background_colors(self):
        return ("#FFFFFF", "black") if self.cmb_bg_mode.currentText() == "Light" else ("#111827", "white")

    def _apply_3d_background(self):
        bg, fg = self._background_colors()
        self.plotter.set_background(bg)
        self.view3d_container.setStyleSheet(f"QFrame {{background:{bg}; border:1px solid #3b4252; border-radius:8px;}}")
        self.view3d_title.setStyleSheet(f"color:{fg}; font-weight:600; padding-left:4px;")
        try:
            self.plotter.renderer.SetBackground(*pv.Color(bg).float_rgb)
        except Exception:
            pass
        return fg

    def _sync_opacity_label(self):
        self.lbl_opacity.setText(f"{self.sld_opacity.value()/100:.2f}")

    def _on_3d_preset_changed(self):
        preset = self.cmb_preset.currentText()
        defaults = {
            "Auto": (300, 25),
            "CT-Bone": (300, 25),
            "CT-Soft Tissue": (-150, 22),
            "CT-Lung": (-500, 20),
            "PET": (3, 35),
            "MRI-General": (150, 24),
        }
        threshold, opacity = defaults.get(preset, (300, 25))
        self.spin_threshold.blockSignals(True)
        self.sld_opacity.blockSignals(True)
        self.spin_threshold.setValue(threshold)
        self.sld_opacity.setValue(opacity)
        self.spin_threshold.blockSignals(False)
        self.sld_opacity.blockSignals(False)
        self._sync_opacity_label()
        self._on_3d_controls_changed()

    def _on_3d_controls_changed(self):
        if self.chk_enable_3d.isChecked() and self._current_series() is not None:
            self._render_3d(self._current_series())

    def _on_3d_bg_changed(self):
        """Background-only path: just apply the new colour and re-render — no volume rebuild."""
        if not self.chk_enable_3d.isChecked():
            return
        self._apply_3d_background()
        # The startup-state placeholder text reads off the foreground color,
        # but once a volume is on screen the background change alone is enough.
        self.plotter.render()

    def _reset_3d_camera(self):
        if self.chk_enable_3d.isChecked():
            self.plotter.reset_camera()
            self.plotter.render()

    def _set_3d_camera(self, orientation: str):
        if not self.chk_enable_3d.isChecked() or self._current_series() is None:
            return
        bounds = self.plotter.bounds
        cx = 0.5 * (bounds[0] + bounds[1])
        cy = 0.5 * (bounds[2] + bounds[3])
        cz = 0.5 * (bounds[4] + bounds[5])
        dx = max(bounds[1] - bounds[0], 1.0)
        dy = max(bounds[3] - bounds[2], 1.0)
        dz = max(bounds[5] - bounds[4], 1.0)
        dist = 2.2 * max(dx, dy, dz)
        if orientation == "axial":
            self.plotter.camera_position = [(cx, cy, cz + dist), (cx, cy, cz), (0, -1, 0)]
        elif orientation == "coronal":
            self.plotter.camera_position = [(cx, cy - dist, cz), (cx, cy, cz), (0, 0, 1)]
        elif orientation == "sagittal":
            self.plotter.camera_position = [(cx + dist, cy, cz), (cx, cy, cz), (0, 0, 1)]
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _refresh_metadata(self):
        series = self._current_series()
        if series is None:
            self.meta_label.setText("Load a DICOM series from the File menu to begin.")
            return
        md = {k: v for k, v in series.metadata}
        dims = " × ".join(str(v) for v in series.hu_volume.shape)
        spacing = ", ".join(f"{v:.3f}" for v in series.spacing_zyx)
        if self.current_mode == "series":
            mode_text = "Series slices"
        elif self.current_mode == "fused":
            mode_text = "Fused pseudocolour overlay"
        else:
            mode_text = self.current_mode
        text = (
            f"<b>{series.name}</b> &nbsp;|&nbsp; <b>Mode:</b> {mode_text}<br>"
            f"<b>Patient:</b> {md.get('Patient Name', 'Anonymous')} &nbsp;|&nbsp; "
            f"<b>Modality:</b> {md.get('Modality', 'Unknown')} &nbsp;|&nbsp; "
            f"<b>Institution:</b> {md.get('Institution', 'Unknown')}<br>"
            f"<b>Series Path:</b> {series.path}<br>"
            f"<b>Volume Shape:</b> {dims} &nbsp;|&nbsp; <b>Spacing (z,y,x mm):</b> {spacing}<br>"
            f"<b>Crosshair (z,y,x):</b> ({self.index_z}, {self.index_y}, {self.index_x})"
        )
        if self.current_mode == "fused" and self.series1 is not None and self.series2 is not None:
            if self._fusion_base_is_series1():
                fusion_text = f"{self.series1.name} grayscale + {self.series2.name} {self.cmb_fusion_colormap.currentText()} pseudocolour overlay"
            else:
                fusion_text = f"{self.series2.name} grayscale + {self.series1.name} {self.cmb_fusion_colormap.currentText()} pseudocolour overlay"
            text += f"<br><b>Fusion:</b> {fusion_text}"

        self.meta_label.setText(text)


    def _render_slices_only(self):
        # Hot path: called on every wheel notch and crosshair click. Does NOT
        # refresh the metadata label — its content depends on series/mode/
        # fusion-base, none of which change here. Series/mode change paths
        # (activate_series, show_fused, _on_fusion_controls_changed,
        # load_series) refresh metadata explicitly.
        series = self._current_series()
        if series is None:
            return
        self._render_slices(series)

    def _prepare_overlay_volume(self, moving: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
        cache_key = ("overlay", tuple(moving.shape), tuple(target_shape), str(moving.dtype))
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        if tuple(moving.shape) == tuple(target_shape):
            resized = moving.copy()
        else:
            zoom_factors = [t / s for t, s in zip(target_shape, moving.shape)]
            resized = zoom(moving.astype(np.float32), zoom=zoom_factors, order=1)
            support_mask = zoom((moving > 0).astype(np.uint8), zoom=zoom_factors, order=0) > 0
            resized[~support_mask] = 0
        if np.issubdtype(moving.dtype, np.integer) and moving.dtype.itemsize == 1:
            resized = np.clip(resized, 0, 255).astype(np.uint8)
        else:
            resized = resized.astype(np.float32)
        self._overlay_cache[cache_key] = resized
        return resized

    def _get_fused_3d_data(self):
        """Cached fused-3D prep — base series, grids, and overlay clim metadata.

        The percentile + nan-mask on a CT-sized volume is several seconds, and
        the grid construction adds ~500 ms on top. Both are deterministic from
        the (series1, series2, fusion-base) trio — caching here eliminates the
        multi-second freezes otherwise seen when adjusting 3D controls in
        fused mode.

        Returns (base_series, base_grid, overlay_grid, overlay_low, has_valid_overlay)
        or (None, None, None, 1.0, False).
        """
        if self.series1 is None or self.series2 is None:
            return None, None, None, 1.0, False
        base_first = self._fusion_base_is_series1()
        key = (id(self.series1), id(self.series2), base_first)
        cached = self._fused_3d_cache.get(key)
        if cached is not None:
            return cached

        base_series = self.series1 if base_first else self.series2
        overlay_series = self.series2 if base_first else self.series1
        base_data = base_series.display_volume.astype(np.float32)
        overlay_data = self._prepare_overlay_volume(overlay_series.display_volume, base_data.shape).astype(np.float32)

        valid = overlay_data[overlay_data > 0]
        if valid.size == 0:
            overlay_mask_floor = 1.0
        else:
            overlay_mask_floor = float(max(12.0, np.percentile(valid, 35.0)))
        support_mask = overlay_data >= overlay_mask_floor
        if np.any(support_mask):
            overlay_data = overlay_data.copy()
            overlay_data[~support_mask] = np.nan
        else:
            overlay_data = np.full_like(base_data, np.nan, dtype=np.float32)

        # Pre-compute the values _render_3d needs from overlay_data so we
        # don't have to keep the (large) array around.
        finite_overlay = overlay_data[np.isfinite(overlay_data)]
        has_valid_overlay = bool(finite_overlay.size)
        overlay_low = float(np.min(finite_overlay)) if has_valid_overlay else 1.0

        base_grid = self._build_grid(base_data, base_series.spacing_zyx)
        overlay_grid = self._build_grid(overlay_data, base_series.spacing_zyx)
        result = (base_series, base_grid, overlay_grid, overlay_low, has_valid_overlay)
        self._fused_3d_cache[key] = result
        return result

    def _get_single_series_grid(self, series: SeriesData):
        """Cached pv.ImageData built from series.hu_volume.

        Without this, every 3D control change rebuilds the grid (~500 ms on
        a CT). Cache is invalidated on series load and reset.
        """
        key = id(series)
        cached = self._grid_cache_single.get(key)
        if cached is not None:
            return cached
        grid = self._build_grid(series.hu_volume.astype(np.float32), series.spacing_zyx)
        self._grid_cache_single[key] = grid
        return grid


    def _compose_fused_view(self):
        # Hot path in fused mode: runs on every wheel notch and click.
        # Uses cv2.cvtColor + cv2.addWeighted (SIMD-vectorized) instead of
        # np.stack + np.clip(float-blend) for ~30% less per-frame work.
        if self.series1 is None or self.series2 is None:
            return None
        if self._fusion_base_is_series1():
            base_series = self.series1
            overlay_series = self.series2
        else:
            base_series = self.series2
            overlay_series = self.series1
        base = base_series.display_volume
        overlay = self._prepare_overlay_volume(overlay_series.display_volume, base.shape)

        v1, v2, v3 = base.shape
        a_loc = max(0, min(v1 - 1, self.index_z))
        c_loc = max(0, min(v2 - 1, self.index_y))
        s_loc = max(0, min(v3 - 1, self.index_x))
        self.index_z, self.index_y, self.index_x = a_loc, c_loc, s_loc

        # display_volume is already uint8, so np.ascontiguousarray gives us a
        # contiguous view without the redundant astype+copy round-trip.
        axial_base = np.ascontiguousarray(base[a_loc, :, :])
        sagittal_base = np.ascontiguousarray(base[:, :, s_loc])
        coronal_base = np.ascontiguousarray(base[:, c_loc, :])

        axial_overlay = np.ascontiguousarray(overlay[a_loc, :, :])
        sagittal_overlay = np.ascontiguousarray(overlay[:, :, s_loc])
        coronal_overlay = np.ascontiguousarray(overlay[:, c_loc, :])

        cmap_code = self._fusion_colormap_code()
        axial_rgb = cv2.applyColorMap(axial_overlay, cmap_code)
        sagittal_rgb = cv2.applyColorMap(sagittal_overlay, cmap_code)
        coronal_rgb = cv2.applyColorMap(coronal_overlay, cmap_code)

        # cv2.cvtColor allocates one BGR buffer per call (faster and lower-mem
        # than np.stack which builds a tmp axis then copies).
        axial_gray = cv2.cvtColor(axial_base, cv2.COLOR_GRAY2BGR)
        sagittal_gray = cv2.cvtColor(sagittal_base, cv2.COLOR_GRAY2BGR)
        coronal_gray = cv2.cvtColor(coronal_base, cv2.COLOR_GRAY2BGR)

        # 0.55 base + 0.45 colour overlay — same blend as before, in C.
        axial = cv2.addWeighted(axial_gray, 0.55, axial_rgb, 0.45, 0)
        sagittal = cv2.addWeighted(sagittal_gray, 0.55, sagittal_rgb, 0.45, 0)
        coronal = cv2.addWeighted(coronal_gray, 0.55, coronal_rgb, 0.45, 0)

        return (axial, sagittal, coronal, v1, v2, v3, a_loc, c_loc, s_loc)

    def _render_slices(self, series: SeriesData):
        vol = series.display_volume
        v1, v2, v3 = vol.shape
        a_loc = max(0, min(v1 - 1, self.index_z))
        c_loc = max(0, min(v2 - 1, self.index_y))
        s_loc = max(0, min(v3 - 1, self.index_x))
        self.index_z, self.index_y, self.index_x = a_loc, c_loc, s_loc

        if self.current_mode == "fused" and self.series1 is not None and self.series2 is not None:
            fused = self._compose_fused_view()
            if fused is not None:
                axial, sagittal, coronal, v1, v2, v3, a_loc, c_loc, s_loc = fused
            else:
                self.current_mode = "series"
                axial = vol[a_loc, :, :].astype(np.uint8).copy()
                sagittal = vol[:, :, s_loc].astype(np.uint8).copy()
                coronal = vol[:, c_loc, :].astype(np.uint8).copy()
        else:
            axial = vol[a_loc, :, :].astype(np.uint8).copy()
            sagittal = vol[:, :, s_loc].astype(np.uint8).copy()
            coronal = vol[:, c_loc, :].astype(np.uint8).copy()

        for label in (self.axial_view, self.sagittal_view, self.coronal_view):
            label.slice_loc = [s_loc, c_loc, a_loc]

        if self.cross_recalc:
            self._set_view_crosscenter(self.axial_view, s_loc, c_loc, v3, v2)
            self._set_view_crosscenter(self.sagittal_view, c_loc, v1 - 1 - a_loc, v2, v1)
            self._set_view_crosscenter(self.coronal_view, s_loc, v1 - 1 - a_loc, v3, v1)

        self.axial_view.processedImage = axial
        self.sagittal_view.processedImage = sagittal
        self.coronal_view.processedImage = coronal
        self.axial_view.display_image(1)
        self.sagittal_view.display_image(1)
        self.coronal_view.display_image(1)

    def _build_grid(self, volume_zyx: np.ndarray, spacing_zyx: tuple[float, float, float]):
        # 2D viewer keeps a flipped z-order for legacy behavior; undo that here for anatomically correct 3D rendering.
        oriented_zyx = np.flip(volume_zyx, axis=0)
        volume_xyz = np.transpose(oriented_zyx, (2, 1, 0)).copy(order="F")
        spacing_xyz = (float(spacing_zyx[2]), float(spacing_zyx[1]), float(spacing_zyx[0]))
        grid = pv.ImageData(dimensions=volume_xyz.shape, spacing=spacing_xyz, origin=(0.0, 0.0, 0.0))
        grid.point_data["values"] = volume_xyz.flatten(order="F")
        grid.set_active_scalars("values")
        return grid

    def _auto_3d_preset(self, series: SeriesData) -> str:
        modality = self._modality_from_metadata(series.metadata)
        if modality in {"PT", "PET"}:
            return "PET"
        if "CT" in modality:
            return "CT-Bone"
        if "MR" in modality or "MRI" in modality:
            return "MRI-General"
        return "MRI-General"

    def _volume_kwargs_for_preset(self, preset: str, data: np.ndarray):
        opacity = max(self.sld_opacity.value() / 100.0, 0.01)
        kwargs = {
            "mapper": "smart",
            "shade": self.chk_shading.isChecked(),
            "opacity_unit_distance": 1.5,
        }
        if preset == "CT-Bone":
            kwargs.update(dict(cmap="bone", clim=[-200, 1500], opacity=[0.0, 0.0, 0.03, 0.10, opacity, 1.0]))
        elif preset == "CT-Soft Tissue":
            kwargs.update(dict(cmap="gray", clim=[-300, 350], opacity=[0.0, 0.02, 0.07, opacity, 0.7]))
        elif preset == "CT-Lung":
            kwargs.update(dict(cmap="gray", clim=[-1000, 250], opacity=[0.0, 0.02, opacity, 0.3, 0.6]))
        elif preset == "PET":
            vmax = float(np.percentile(data, 99.5))
            kwargs.update(dict(cmap="hot", clim=[0.0, max(vmax, 1.0)], opacity=[0.0, 0.02, 0.08, opacity, 0.8]))
        else:
            kwargs.update(dict(cmap="gray", clim=[float(np.percentile(data, 1)), float(np.percentile(data, 99))], opacity="sigmoid_6"))
        return kwargs

    def _render_3d(self, series: SeriesData | None):
        if series is None:
            return
        self.plotter.clear()
        self._apply_3d_background()
        self.plotter.add_axes(line_width=2)
        self.plotter.show_grid(color="gray")

        mode = self.cmb_render_mode.currentText()
        threshold = self.spin_threshold.value()

        def add_single_series_volume(s: SeriesData):
            # Grid is cached per series — see _get_single_series_grid.
            grid = self._get_single_series_grid(s)
            data = s.hu_volume  # only used for preset selection lookups below
            preset = self.cmb_preset.currentText()
            if preset == "Auto":
                preset = self._auto_3d_preset(s)

            if mode == "Maximum Intensity Projection":
                kwargs = self._volume_kwargs_for_preset(preset, data)
                kwargs["blending"] = "maximum"
                kwargs["shade"] = False
                self.plotter.add_volume(grid, **kwargs)
            elif mode == "Volume Rendering":
                kwargs = self._volume_kwargs_for_preset(preset, data)
                self.plotter.add_volume(grid, **kwargs)
            else:
                surface = grid.contour([threshold])
                color = "ivory"
                if mode == "Soft Tissue Surface":
                    color = "lightpink"
                elif mode == "Lung Surface":
                    color = "lightblue"
                self.plotter.add_mesh(
                    surface,
                    color=color,
                    opacity=max(self.sld_opacity.value() / 100.0, 0.05),
                    smooth_shading=self.chk_shading.isChecked(),
                )

            if self.chk_clip.isChecked() and mode in {"Volume Rendering", "Maximum Intensity Projection"}:
                try:
                    self.plotter.add_volume_clip_plane(grid, normal="-x", normal_rotation=False, interaction_event="always")
                except Exception:
                    pass

        if self.current_mode == "fused" and self.series1 is not None and self.series2 is not None:
            # Cached: heavy percentile + nan-mask + grid construction runs once
            # per (series1, series2, fusion-base) combination, not per render.
            base_series, base_grid, overlay_grid, overlay_low, has_valid_overlay = self._get_fused_3d_data()
            if base_series is None:
                return

            base_kwargs = {
                "mapper": "smart",
                "shade": self.chk_shading.isChecked(),
                "opacity_unit_distance": 1.5,
                "cmap": "gray",
                "clim": [0.0, 255.0],
                "opacity": [0.0, 0.03, 0.08, 0.16, 0.35, 0.65],
            }

            overlay_opacity = max(self.sld_opacity.value() / 100.0, 0.05)
            overlay_kwargs = {
                "mapper": "smart",
                "shade": False,
                "opacity_unit_distance": 1.2,
                "cmap": self.cmb_fusion_colormap.currentText().lower(),
                "clim": [overlay_low, 255.0],
                "opacity": [0.0, 0.0, 0.0, 0.10, overlay_opacity * 0.55, min(1.0, overlay_opacity + 0.25)],
            }

            if mode == "Maximum Intensity Projection":
                base_kwargs["blending"] = "maximum"
                base_kwargs["shade"] = False
                overlay_kwargs["blending"] = "maximum"
            elif mode in {"Bone Surface", "Soft Tissue Surface", "Lung Surface"}:
                # Surface thresholds on normalized fused data are not meaningful.
                # Fall back to robust fused volume rendering.
                pass

            self.plotter.add_volume(base_grid, **base_kwargs)
            if has_valid_overlay:
                self.plotter.add_volume(overlay_grid, **overlay_kwargs)
            if self.chk_clip.isChecked():
                try:
                    self.plotter.add_volume_clip_plane(base_grid, normal="-x", normal_rotation=False, interaction_event="always")
                except Exception:
                    pass
        else:
            add_single_series_volume(series)

        # Reset the camera only on the first render after a series/mode change.
        # Subsequent renders preserve the user's current viewpoint so opacity,
        # threshold, shading toggles, etc. don't snap the view back to axial.
        if self._first_3d_render:
            self._set_3d_camera("axial")
            self._first_3d_render = False
        else:
            self.plotter.render()


class AnalysisImageView(QLabel):
    probeChanged = pyqtSignal(int, int)
    sliceScrolled = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setStyleSheet(_ANALYSIS_VIEW_STYLE)
        self._image = None
        self._rect = None
        self._iw = 0
        self._ih = 0
        self._probe = None

    def _square_rect(self):
        w = max(1, self.width())
        h = max(1, self.height())
        s = min(w, h)
        x = (w - s) // 2
        y = (h - s) // 2
        return x, y, s

    def clear_to_black(self):
        self._image = None
        canvas = QPixmap(max(1, self.width()), max(1, self.height()))
        canvas.fill(Qt.black)
        self.setPixmap(canvas)
        self._probe = None
        self.update()

    def set_image(self, image: np.ndarray):
        self._image = np.require(image, np.uint8, 'C')
        self._ih, self._iw = self._image.shape[:2]
        self._render()

    def _render(self):
        if self._image is None:
            self.clear_to_black()
            return
        x, y, s = self._square_rect()
        interp = cv2.INTER_NEAREST
        resized = cv2.resize(self._image, (s, s), interpolation=interp)
        if resized.ndim == 2:
            qimg = QImage(resized.data, s, s, resized.strides[0], QImage.Format_Grayscale8).copy()
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, s, s, rgb.strides[0], QImage.Format_RGB888).copy()
        canvas = QPixmap(max(1, self.width()), max(1, self.height()))
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawImage(x, y, qimg)
        if self._probe is not None:
            px, py = self._probe
            dx = x + int(round(px * (s - 1) / max(self._iw - 1, 1)))
            dy = y + int(round(py * (s - 1) / max(self._ih - 1, 1)))
            painter.setPen(Qt.magenta)
            painter.drawLine(dx, y, dx, y + s)
            painter.drawLine(x, dy, x + s, dy)
        painter.end()
        self.setPixmap(canvas)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()

    def _event_to_image(self, event):
        if self._image is None:
            return None
        x, y, s = self._square_rect()
        ex = event.x() - x
        ey = event.y() - y
        if ex < 0 or ey < 0 or ex >= s or ey >= s:
            return None
        ix = int(ex * self._iw / s)
        iy = int(ey * self._ih / s)
        ix = max(0, min(self._iw - 1, ix))
        iy = max(0, min(self._ih - 1, iy))
        return ix, iy

    def mouseMoveEvent(self, event):
        pos = self._event_to_image(event)
        if pos is not None:
            self._probe = pos
            self.probeChanged.emit(*pos)
            self._render()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        pos = self._event_to_image(event)
        if pos is not None:
            self._probe = pos
            self.probeChanged.emit(*pos)
            self._render()
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            steps = int(delta / 120) if delta else 0
            self.sliceScrolled.emit(steps if steps else (1 if delta > 0 else -1))
        event.accept()


class LauncherWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Choose Workspace')
        self.window1 = None
        self.window2 = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(16)
        title = QLabel('Choose startup window')
        title.setStyleSheet('font-size:24px; font-weight:700;')
        subtitle = QLabel(
            'Select the workspace. Use the inverse-scaling concordance viewer for synthetic NIfTI files saved in physical units. '
            'Use the raw-uint8 concordance viewer for synthetic NIfTI files saved directly from GAN 0-255 slices.'
        )
        subtitle.setWordWrap(True)
        btn1 = QPushButton('1. Open Advanced DICOM Viewer')
        btn2 = QPushButton('2. Open Concordance-Discordance Viewer (inverse-scaling)')
        btn3 = QPushButton('3. Open Concordance-Discordance Viewer (raw uint8)')
        btn1.setMinimumHeight(44); btn2.setMinimumHeight(44); btn3.setMinimumHeight(44)
        btn1.clicked.connect(self.open_window1)
        btn2.clicked.connect(lambda: self.open_window2('inverse_scaled'))
        btn3.clicked.connect(lambda: self.open_window2('raw_uint8'))
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(8)
        layout.addWidget(btn1)
        layout.addWidget(btn2)
        layout.addWidget(btn3)
        self.resize(720, 300)

    def open_window1(self):
        self.window1 = DicomViewerMainWindow()
        self.window1.show()
        self.close()

    def open_window2(self, comparison_mode: str):
        # Lazy import: concordance_workspace.py uses AnalysisImageView from
        # this module via a deferred lookup, so eager-importing it at module
        # load would be safe but adds startup cost. Keep it lazy and clean.
        from concordance_workspace import ConcordanceWorkspaceWindow
        self.window2 = ConcordanceWorkspaceWindow(comparison_mode=comparison_mode)
        self.window2.show()
        self.close()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setApplicationName('Advanced DICOM Viewer')
    launcher = LauncherWindow()
    launcher.show()
    sys.exit(app.exec_())
