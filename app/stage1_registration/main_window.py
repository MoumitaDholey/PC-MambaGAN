"""
main_window.py
==============
Main application window for the paired-modality registration /
resampling tool.

Layout
------
  +-----------------------------------------------------------+
  | Menu                                                      |
  +-----------------------------------------------------------+
  | QTabWidget                                                |
  |   - Setup    : input/output, modalities, task & options   |
  |   - Subjects : paired-subject table + run/stop controls   |
  |   - Log      : free-form log output                       |
  +-----------------------------------------------------------+
  | Status bar: current stage | progress bar                  |
  +-----------------------------------------------------------+

Threading
---------
All pipeline work runs in a PipelineWorker (QThread).  The GUI only
reacts to signals, so it never freezes even on long ANTs runs.
"""

from __future__ import annotations

import csv
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from subject_crawler import (
    CrawlResult,
    SubjectPair,
    discover_subject_pairs,
    list_modality_subdirs,
)
from worker import PipelineWorker, RunConfig


# =============================================================================
# Constants
# =============================================================================

APP_TITLE = "Paired-Modality Registration & Resampling"
APP_VERSION = "1.0.0"

# Transform choices shown in the GUI.  Ordered fast→slow.
# The two backends support different transform vocabularies — see
# register_ants.py and register_sitk.py for the authoritative lists.
# The GUI swaps the combo contents whenever the backend radio toggles.
_TRANSFORM_CHOICES_ANTS = [
    "QuickRigid", "Rigid", "Similarity", "Affine",
    "antsRegistrationSyNQuick[r]", "antsRegistrationSyNQuick[a]",
    "antsRegistrationSyNQuick[s]",
    "SyN", "SyNRA", "SyNOnly",
]
_TRANSFORM_CHOICES_SITK = [
    "QuickRigid", "Rigid", "Similarity", "Affine",
]

_ORIENTATION_CHOICES = ["RAS", "LPS"]

# Table columns
_COL_CHECK = 0
_COL_SID   = 1
_COL_FXFMT = 2
_COL_MVFMT = 3
_COL_STATUS= 4
_COL_STAGE = 5
_COL_DUR   = 6
_COL_MIB   = 7
_COL_CCB   = 8
_COL_MIA   = 9
_COL_CCA   = 10
_TABLE_HEADERS = [
    "", "Subject ID", "Fixed fmt", "Moving fmt",
    "Status", "Stage", "Time (s)",
    "MI before", "CC before", "MI after", "CC after",
]

_STATUS_COLOURS = {
    "queued":  QColor(235, 235, 235),
    "running": QColor(255, 243, 205),  # amber
    "ok":      QColor(212, 237, 218),  # green
    "failed":  QColor(248, 215, 218),  # red
    "skipped": QColor(222, 222, 222),
}


# =============================================================================
# Stylesheet (light, neutral, readable)
# =============================================================================

_QSS = """
QMainWindow { background-color: #f5f6f8; }
QGroupBox {
    font-weight: 600;
    border: 1px solid #cfd4dc;
    border-radius: 6px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #2c3e50;
}
QPushButton {
    padding: 6px 14px;
    border-radius: 4px;
    border: 1px solid #b8bec7;
    background: #ffffff;
}
QPushButton:hover:!disabled { background: #eaf1fb; border-color: #3b82f6; }
QPushButton:disabled { color: #9aa0a6; background: #f1f2f4; }
QPushButton#primary {
    background: #2563eb; color: white; border-color: #1d4ed8; font-weight: 600;
}
QPushButton#primary:hover:!disabled { background: #1d4ed8; }
QPushButton#primary:disabled { background: #93b5f4; border-color: #93b5f4; color: white; }
QPushButton#danger { background: #dc2626; color: white; border-color: #b91c1c; }
QPushButton#danger:hover:!disabled { background: #b91c1c; }
QPushButton#danger:disabled { background: #f3b2b2; border-color: #f3b2b2; color: white; }
QTableWidget { gridline-color: #e4e6ea; alternate-background-color: #fafbfc; }
QHeaderView::section {
    background: #eef1f6; padding: 4px 6px;
    border: 0; border-right: 1px solid #dfe3ea; border-bottom: 1px solid #dfe3ea;
    font-weight: 600;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    padding: 3px 6px; border: 1px solid #cfd4dc; border-radius: 4px; background: white;
    min-height: 20px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3b82f6;
}
QProgressBar {
    border: 1px solid #cfd4dc; border-radius: 4px; text-align: center;
    background: white; height: 18px;
}
QProgressBar::chunk { background-color: #2563eb; border-radius: 3px; }
QPlainTextEdit { background: #0f172a; color: #e2e8f0; border: 1px solid #cfd4dc;
                 border-radius: 4px; }
QLabel#hint { color: #6b7280; font-size: 11px; }
QLabel#sectionNote { color: #374151; font-size: 11px; }
"""


# =============================================================================
# Helper widget: directory picker
# =============================================================================

class _DirPicker(QWidget):
    """Line edit + 'Browse...' button for picking a directory."""
    def __init__(self, placeholder: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.edit = QLineEdit(self)
        self.edit.setPlaceholderText(placeholder)
        self.btn  = QPushButton("Browse...", self)
        self.btn.clicked.connect(self._on_browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.btn)

    def _on_browse(self) -> None:
        start = self.edit.text().strip() or str(Path.home())
        d = QFileDialog.getExistingDirectory(self, "Select directory", start)
        if d:
            self.edit.setText(d)

    def path(self) -> str:
        return self.edit.text().strip()


# =============================================================================
# Main window
# =============================================================================

class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1280, 820)
        self.setStyleSheet(_QSS)

        self._worker: Optional[PipelineWorker] = None
        self._subjects: List[SubjectPair]      = []
        # subject_id -> dict (result from pipeline_runner)
        self._results: Dict[str, Dict[str, Any]] = {}
        # subject_id -> row index in the subjects table
        self._row_index: Dict[str, int]        = {}

        self._build_ui()
        self._build_menu()
        self._update_task_enabled_state()
        self._update_run_button_state()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_menu(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        act_exit = QAction("E&xit", self)
        act_exit.triggered.connect(self.close)
        m_file.addAction(act_exit)

        m_help = mb.addMenu("&Help")
        act_about = QAction("About", self)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_about)

    def _build_ui(self) -> None:
        tabs = QTabWidget(self)
        tabs.addTab(self._build_setup_tab(),    "1. Setup")
        tabs.addTab(self._build_subjects_tab(), "2. Subjects")
        tabs.addTab(self._build_log_tab(),      "3. Log")
        self._tabs = tabs
        self.setCentralWidget(tabs)

        # Status bar with embedded progress.
        # NOTE: a QProgressBar with minimum == maximum == 0 renders as a
        # continuously-sliding "busy" indicator; setting a positive
        # maximum with value=0 renders as a flat empty bar instead,
        # which is what we want at rest.
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self._lbl_status = QLabel("Idle.", self)
        self._lbl_status.setMinimumWidth(400)
        self._progress = QProgressBar(self)
        self._progress.setFormat("%v / %m  (%p%)")
        self._progress.setMinimum(0)
        self._progress.setMaximum(1)
        self._progress.setValue(0)
        self._progress.setMinimumWidth(260)
        self._progress.setMaximumWidth(320)
        sb.addWidget(self._lbl_status, 1)
        sb.addPermanentWidget(self._progress)

    # ---- Tab 1: Setup -------------------------------------------------
    def _build_setup_tab(self) -> QWidget:
        page = QWidget(self)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner  = QWidget(scroll)
        scroll.setWidget(inner)
        v      = QVBoxLayout(inner)
        v.setSpacing(10)

        # --- Input / Output ----------------------------------------------
        g_io = QGroupBox("Input / Output", inner)
        fl = QFormLayout(g_io)
        self._input_picker  = _DirPicker("Select the root input directory", g_io)
        self._output_picker = _DirPicker("Select the output directory",     g_io)
        self._input_picker.edit.textChanged.connect(self._on_input_dir_changed)
        fl.addRow("Input directory:",  self._input_picker)
        fl.addRow("Output directory:", self._output_picker)
        hint = QLabel(
            "Expected layout: input_dir/&lt;modality&gt;/&lt;subject_id&gt; "
            "where &lt;subject_id&gt; is either a folder (DICOM series or "
            "single image file inside) or an image file directly "
            "(e.g. <tt>patient_001.nii.gz</tt>).",
            g_io,
        )
        hint.setObjectName("hint")
        fl.addRow("", hint)
        v.addWidget(g_io)

        # --- Modalities --------------------------------------------------
        g_mod = QGroupBox("Modalities (auto-populated from input directory)", inner)
        grid = QGridLayout(g_mod)
        self._combo_fixed  = QComboBox(g_mod)
        self._combo_moving = QComboBox(g_mod)
        self._combo_fixed.setMinimumWidth(220)
        self._combo_moving.setMinimumWidth(220)
        self._btn_scan = QPushButton("Scan Subjects", g_mod)
        self._btn_scan.setObjectName("primary")
        self._btn_scan.clicked.connect(self._on_scan_subjects)
        self._lbl_scan_info = QLabel("", g_mod)
        self._lbl_scan_info.setObjectName("sectionNote")
        self._lbl_scan_info.setWordWrap(True)

        grid.addWidget(QLabel("Fixed modality (reference):"),  0, 0)
        grid.addWidget(self._combo_fixed,                      0, 1)
        grid.addWidget(QLabel("Moving modality (to warp):"),   1, 0)
        grid.addWidget(self._combo_moving,                     1, 1)
        grid.addWidget(self._btn_scan,                         0, 2, 2, 1)
        grid.addWidget(self._lbl_scan_info,                    2, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        v.addWidget(g_mod)

        # --- Task --------------------------------------------------------
        g_task = QGroupBox("Task", inner)
        tlay = QVBoxLayout(g_task)

        row_task = QHBoxLayout()
        self._rb_processing = QRadioButton("Processing")
        self._rb_checking   = QRadioButton("Checking (pre-registration only)")
        self._rb_processing.setChecked(True)
        self._rb_processing.toggled.connect(self._update_task_enabled_state)
        row_task.addWidget(self._rb_processing)
        row_task.addWidget(self._rb_checking)
        row_task.addStretch(1)
        tlay.addLayout(row_task)

        # Processing sub-panel
        self._proc_group = QGroupBox("Processing options", g_task)
        pg = QVBoxLayout(self._proc_group)

        row_mode = QHBoxLayout()
        self._rb_reg   = QRadioButton("Registration only")
        self._rb_samp  = QRadioButton("Resampling only")
        self._rb_both  = QRadioButton("Both")
        self._rb_both.setChecked(True)
        for b in (self._rb_reg, self._rb_samp, self._rb_both):
            b.toggled.connect(self._update_task_enabled_state)
            row_mode.addWidget(b)
        row_mode.addStretch(1)
        pg.addLayout(row_mode)

        form = QFormLayout()

        # Registration backend selector — exposes the new pure-SimpleITK
        # implementation alongside the original ANTs one.  ANTs is the
        # default since it covers a wider transform vocabulary (notably
        # SyN); SimpleITK is offered as a no-extra-deps alternative
        # whose deformable mode is Demons-based.
        backend_row = QHBoxLayout()
        self._rb_backend_ants = QRadioButton("ANTs")
        self._rb_backend_sitk = QRadioButton("SimpleITK")
        self._rb_backend_ants.setChecked(True)
        backend_row.addWidget(self._rb_backend_ants)
        backend_row.addWidget(self._rb_backend_sitk)
        backend_row.addStretch(1)
        form.addRow("Registration backend:", self._widget_from_layout(backend_row))

        self._combo_transform = QComboBox()
        self._combo_transform.addItems(_TRANSFORM_CHOICES_ANTS)
        self._combo_transform.setCurrentText("QuickRigid")
        form.addRow("Transform type:", self._combo_transform)

        # Registration pre-check / skip selector.  The selected rule is
        # evaluated before registration.  When the rule passes, registration
        # is skipped and the original fixed/moving images are saved.
        self._combo_reg_skip_policy = QComboBox()
        self._combo_reg_skip_policy.addItem("Always perform registration", "never")
        self._combo_reg_skip_policy.addItem("Skip if geometry matches", "geometry")
        self._combo_reg_skip_policy.addItem("Skip if MI and CC match", "mi_cc")
        self._combo_reg_skip_policy.currentIndexChanged.connect(self._update_task_enabled_state)
        form.addRow("Registration pre-check:", self._combo_reg_skip_policy)

        thr_row = QHBoxLayout()
        self._spin_mi_threshold = QDoubleSpinBox()
        self._spin_mi_threshold.setDecimals(3)
        self._spin_mi_threshold.setRange(-999.0, 999.0)
        self._spin_mi_threshold.setSingleStep(0.05)
        self._spin_mi_threshold.setValue(0.30)
        self._spin_mi_threshold.setFixedWidth(100)
        self._spin_cc_threshold = QDoubleSpinBox()
        self._spin_cc_threshold.setDecimals(3)
        self._spin_cc_threshold.setRange(-1.0, 1.0)
        self._spin_cc_threshold.setSingleStep(0.05)
        self._spin_cc_threshold.setValue(0.50)
        self._spin_cc_threshold.setFixedWidth(100)
        thr_row.addWidget(QLabel("MI ≥"))
        thr_row.addWidget(self._spin_mi_threshold)
        thr_row.addSpacing(12)
        thr_row.addWidget(QLabel("CC ≥"))
        thr_row.addWidget(self._spin_cc_threshold)
        thr_row.addStretch(1)
        form.addRow("MI/CC thresholds:", self._widget_from_layout(thr_row))

        # Refresh the transform list whenever the backend changes.
        # The SimpleITK backend supports only Rigid/QuickRigid/Similarity/
        # Affine; selecting a SyN-family transform with the SimpleITK
        # backend would raise at run time, so it's better to remove
        # those names from the combo entirely.
        self._rb_backend_ants.toggled.connect(self._refresh_transform_choices)
        self._rb_backend_sitk.toggled.connect(self._refresh_transform_choices)

        # Target size / spacing
        size_row = QHBoxLayout()
        self._spin_sx = QSpinBox(); self._spin_sx.setRange(1, 4096); self._spin_sx.setValue(256)
        self._spin_sy = QSpinBox(); self._spin_sy.setRange(1, 4096); self._spin_sy.setValue(256)
        self._spin_sz = QSpinBox(); self._spin_sz.setRange(1, 4096); self._spin_sz.setValue(256)
        for w in (self._spin_sx, self._spin_sy, self._spin_sz):
            w.setFixedWidth(90)
            size_row.addWidget(w)
        size_row.addStretch(1)
        form.addRow("Target size (x, y, z):", self._widget_from_layout(size_row))

        spc_row = QHBoxLayout()
        self._spin_px = QDoubleSpinBox(); self._spin_px.setDecimals(3); self._spin_px.setRange(0.001, 100.0); self._spin_px.setValue(2.0)
        self._spin_py = QDoubleSpinBox(); self._spin_py.setDecimals(3); self._spin_py.setRange(0.001, 100.0); self._spin_py.setValue(2.0)
        self._spin_pz = QDoubleSpinBox(); self._spin_pz.setDecimals(3); self._spin_pz.setRange(0.001, 100.0); self._spin_pz.setValue(2.5)
        for w in (self._spin_px, self._spin_py, self._spin_pz):
            w.setFixedWidth(90)
            w.setSingleStep(0.1)
            spc_row.addWidget(w)
        spc_row.addStretch(1)
        form.addRow("Target spacing (mm):", self._widget_from_layout(spc_row))

        self._combo_orient = QComboBox()
        self._combo_orient.addItems(_ORIENTATION_CHOICES)
        self._combo_orient.setCurrentText("RAS")
        form.addRow("Output NIfTI orientation:", self._combo_orient)

        pg.addLayout(form)
        tlay.addWidget(self._proc_group)

        # Checking sub-panel (visible only when the Checking task is selected).
        self._check_group = QGroupBox("Checking options", g_task)
        cg = QVBoxLayout(self._check_group)
        cg.addWidget(QLabel("What to check:", self._check_group))
        check_row = QHBoxLayout()
        self._rb_check_geom = QRadioButton("Only geometry")
        self._rb_check_mi   = QRadioButton("Only MI")
        self._rb_check_both = QRadioButton("Both")
        self._rb_check_both.setChecked(True)
        for b in (self._rb_check_geom, self._rb_check_mi, self._rb_check_both):
            check_row.addWidget(b)
        check_row.addStretch(1)
        cg.addLayout(check_row)
        chint = QLabel(
            "<b>Only geometry</b> — compares voxel-grid consistency "
            "(size, spacing, origin, direction).  Fast — no MI computation.<br>"
            "<b>Only MI</b> — computes mutual information (and CC) only.<br>"
            "<b>Both</b> — runs both checks (default).",
            self._check_group,
        )
        chint.setObjectName("hint"); chint.setWordWrap(True)
        cg.addWidget(chint)
        tlay.addWidget(self._check_group)

        v.addWidget(g_task)
        v.addStretch(1)

        outer.addWidget(scroll)
        return page

    # ---- Tab 2: Subjects ---------------------------------------------
    def _build_subjects_tab(self) -> QWidget:
        page = QWidget(self)
        v = QVBoxLayout(page)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(10)

        # Action row above table
        row = QHBoxLayout()
        self._btn_select_all  = QPushButton("Select All")
        self._btn_deselect    = QPushButton("Deselect All")
        self._btn_export_csv  = QPushButton("Export Results (CSV)")
        self._btn_open_output = QPushButton("Open Output Folder")
        self._btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self._btn_deselect.clicked.connect(lambda: self._set_all_checked(False))
        self._btn_export_csv.clicked.connect(self._on_export_csv)
        self._btn_open_output.clicked.connect(self._on_open_output)
        row.addWidget(self._btn_select_all)
        row.addWidget(self._btn_deselect)
        row.addStretch(1)
        row.addWidget(self._btn_export_csv)
        row.addWidget(self._btn_open_output)
        v.addLayout(row)

        # Subjects table
        self._table = QTableWidget(0, len(_TABLE_HEADERS), page)
        self._table.setHorizontalHeaderLabels(_TABLE_HEADERS)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_SID,   QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(_COL_STAGE, QHeaderView.ResizeMode.Stretch)
        self._table.setColumnWidth(_COL_CHECK, 36)
        v.addWidget(self._table, 1)

        # Run / Stop
        ctl = QHBoxLayout()
        self._btn_run  = QPushButton("Run")
        self._btn_run.setObjectName("primary")
        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setObjectName("danger")
        self._btn_run.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_run.clicked.connect(self._on_run)
        self._btn_stop.clicked.connect(self._on_stop)
        ctl.addStretch(1)
        ctl.addWidget(self._btn_run)
        ctl.addWidget(self._btn_stop)
        v.addLayout(ctl)

        return page

    # ---- Tab 3: Log --------------------------------------------------
    def _build_log_tab(self) -> QWidget:
        page = QWidget(self)
        v = QVBoxLayout(page)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(8)

        self._log = QPlainTextEdit(page)
        self._log.setReadOnly(True)
        f = QFont("Menlo" if sys.platform == "darwin" else "Consolas")
        if not f.exactMatch():
            f = QFont("Monospace")
        f.setPointSize(10)
        self._log.setFont(f)
        self._log.setMaximumBlockCount(20000)  # bound memory on long runs

        row = QHBoxLayout()
        self._btn_clear_log  = QPushButton("Clear")
        self._btn_export_log = QPushButton("Export Log...")
        self._btn_clear_log.clicked.connect(lambda: self._log.clear())
        self._btn_export_log.clicked.connect(self._on_export_log)
        row.addStretch(1)
        row.addWidget(self._btn_clear_log)
        row.addWidget(self._btn_export_log)

        v.addWidget(self._log, 1)
        v.addLayout(row)
        return page

    # ------------------------------------------------------------------
    # Small UI helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _widget_from_layout(layout) -> QWidget:
        """Wrap a layout in a QWidget (so it can be inserted into a QFormLayout row)."""
        w = QWidget(); w.setLayout(layout); return w

    def _update_task_enabled_state(self) -> None:
        """Show/enable the right sub-panel based on the selected task."""
        proc = self._rb_processing.isChecked()

        # Only one of the two sub-panels is relevant at a time.  Hiding
        # (rather than just disabling) keeps the Setup tab uncluttered.
        self._proc_group.setVisible(proc)
        self._check_group.setVisible(not proc)

        # Within Processing, resampling spinboxes only matter for "resampling" or "both".
        needs_sampling = proc and (self._rb_samp.isChecked() or self._rb_both.isChecked())
        for w in (self._spin_sx, self._spin_sy, self._spin_sz,
                  self._spin_px, self._spin_py, self._spin_pz):
            w.setEnabled(needs_sampling)

        needs_reg = proc and (self._rb_reg.isChecked() or self._rb_both.isChecked())
        self._combo_transform.setEnabled(needs_reg)
        self._rb_backend_ants.setEnabled(needs_reg)
        self._rb_backend_sitk.setEnabled(needs_reg)
        self._combo_reg_skip_policy.setEnabled(needs_reg)
        mi_cc_policy = (self._combo_reg_skip_policy.currentData() == "mi_cc")
        self._spin_mi_threshold.setEnabled(needs_reg and mi_cc_policy)
        self._spin_cc_threshold.setEnabled(needs_reg and mi_cc_policy)

    def _refresh_transform_choices(self) -> None:
        """
        Repopulate the Transform combo box with the choices supported
        by the currently-selected backend.

        We try to preserve the user's previous selection where possible:
        if they had "Rigid" picked under ANTs and switch to SimpleITK,
        "Rigid" stays selected.  If they had "SyN" picked under ANTs and
        switch to SimpleITK (which doesn't support SyN), the selection
        falls back to "QuickRigid".
        """
        # Only respond once per toggle pair (the radio fires on both
        # the off and the on signal).
        if not self._rb_backend_ants.isChecked() and not self._rb_backend_sitk.isChecked():
            return

        previous = self._combo_transform.currentText()
        choices  = (_TRANSFORM_CHOICES_SITK
                    if self._rb_backend_sitk.isChecked()
                    else _TRANSFORM_CHOICES_ANTS)

        self._combo_transform.blockSignals(True)
        self._combo_transform.clear()
        self._combo_transform.addItems(choices)
        # Restore prior choice if it's still valid; otherwise fall back.
        if previous in choices:
            self._combo_transform.setCurrentText(previous)
        else:
            self._combo_transform.setCurrentText("QuickRigid")
        self._combo_transform.blockSignals(False)

    def _update_run_button_state(self) -> None:
        """Enable Run only if there is at least one checked subject."""
        any_checked = any(
            self._table.item(r, _COL_CHECK).checkState() == Qt.CheckState.Checked
            for r in range(self._table.rowCount())
            if self._table.item(r, _COL_CHECK) is not None
        )
        running = self._worker is not None and self._worker.isRunning()
        self._btn_run.setEnabled(any_checked and not running)
        self._btn_stop.setEnabled(running)

    # ------------------------------------------------------------------
    # Input-dir change → repopulate modality dropdowns
    # ------------------------------------------------------------------
    def _on_input_dir_changed(self) -> None:
        path = self._input_picker.path()
        mods = list_modality_subdirs(path) if path else []
        self._combo_fixed.blockSignals(True)
        self._combo_moving.blockSignals(True)
        self._combo_fixed.clear();  self._combo_fixed.addItems(mods)
        self._combo_moving.clear(); self._combo_moving.addItems(mods)
        # Default pick: first two distinct
        if len(mods) >= 2:
            self._combo_fixed.setCurrentIndex(0)
            self._combo_moving.setCurrentIndex(1)
        self._combo_fixed.blockSignals(False)
        self._combo_moving.blockSignals(False)
        if mods:
            self._lbl_scan_info.setText(
                f"Detected {len(mods)} modality folder(s): {', '.join(mods)}"
            )
        else:
            self._lbl_scan_info.setText(
                "No subdirectories detected in the input folder yet."
            )

    # ------------------------------------------------------------------
    # Scan for paired subjects
    # ------------------------------------------------------------------
    def _on_scan_subjects(self) -> None:
        input_dir = self._input_picker.path()
        if not input_dir:
            self._error("Please select an input directory first.")
            return
        mf = self._combo_fixed.currentText().strip()
        mm = self._combo_moving.currentText().strip()
        if not mf or not mm:
            self._error("Pick both the fixed and moving modality.")
            return
        if mf == mm:
            self._error("Fixed and moving modalities must be different.")
            return
        try:
            self._set_status(f"Scanning {mf} ↔ {mm} ...")
            QApplication.processEvents()
            result = discover_subject_pairs(input_dir, mf, mm)
        except FileNotFoundError as exc:
            self._error(str(exc)); self._set_status("Idle."); return
        except ValueError as exc:
            self._error(str(exc)); self._set_status("Idle."); return

        self._populate_subjects_table(result)
        info = (
            f"Found {result.n_pairs} paired subject(s).  "
            f"Unpaired in {mf}: {len(result.unpaired_fixed)}.  "
            f"Unpaired in {mm}: {len(result.unpaired_moving)}."
        )
        if result.unreadable_subjects:
            info += f"  Unreadable: {len(result.unreadable_subjects)}."
        self._lbl_scan_info.setText(info)
        self._set_status(info)

        if result.pairs:
            self._tabs.setCurrentIndex(1)  # jump to Subjects tab
        else:
            msg = ["No paired subjects were found.\n"]
            if result.unpaired_fixed:
                msg.append(f"  • {len(result.unpaired_fixed)} subject(s) exist only in '{mf}' (showing first 5): "
                           + ", ".join(result.unpaired_fixed[:5]))
            if result.unpaired_moving:
                msg.append(f"  • {len(result.unpaired_moving)} subject(s) exist only in '{mm}' (showing first 5): "
                           + ", ".join(result.unpaired_moving[:5]))
            if result.warnings:
                msg.extend(f"  • {w}" for w in result.warnings)
            self._error("\n".join(msg))

    def _populate_subjects_table(self, crawl: CrawlResult) -> None:
        self._subjects   = list(crawl.pairs)
        self._results    = {}
        self._row_index  = {}
        self._table.setRowCount(0)
        for subj in self._subjects:
            r = self._table.rowCount()
            self._table.insertRow(r)
            self._row_index[subj.subject_id] = r

            chk = QTableWidgetItem()
            chk.setFlags(chk.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            chk.setCheckState(Qt.CheckState.Checked)
            self._table.setItem(r, _COL_CHECK, chk)

            self._table.setItem(r, _COL_SID,   QTableWidgetItem(subj.subject_id))
            self._table.setItem(r, _COL_FXFMT, QTableWidgetItem(subj.fixed_format))
            self._table.setItem(r, _COL_MVFMT, QTableWidgetItem(subj.moving_format))
            self._set_status_cell(r, "queued")
            for col in (_COL_STAGE, _COL_DUR, _COL_MIB, _COL_CCB, _COL_MIA, _COL_CCA):
                self._table.setItem(r, col, QTableWidgetItem(""))

        self._table.itemChanged.connect(self._on_item_changed, Qt.ConnectionType.UniqueConnection)
        self._update_run_button_state()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == _COL_CHECK:
            self._update_run_button_state()

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._table.blockSignals(True)
        for r in range(self._table.rowCount()):
            item = self._table.item(r, _COL_CHECK)
            if item is not None:
                item.setCheckState(state)
        self._table.blockSignals(False)
        self._update_run_button_state()

    def _set_status_cell(self, row: int, status: str) -> None:
        item = self._table.item(row, _COL_STATUS)
        if item is None:
            item = QTableWidgetItem()
            self._table.setItem(row, _COL_STATUS, item)
        item.setText(status)
        item.setBackground(_STATUS_COLOURS.get(status, QColor(255, 255, 255)))

    # ------------------------------------------------------------------
    # Run / Stop
    # ------------------------------------------------------------------
    def _gather_selected_subjects(self) -> List[SubjectPair]:
        selected: List[SubjectPair] = []
        for subj in self._subjects:
            r = self._row_index.get(subj.subject_id)
            if r is None:
                continue
            item = self._table.item(r, _COL_CHECK)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(subj)
        return selected

    def _build_config(self) -> Optional[RunConfig]:
        if self._rb_processing.isChecked():
            task = "processing"
            if self._rb_reg.isChecked():
                mode = "registration"
            elif self._rb_samp.isChecked():
                mode = "resampling"
            else:
                mode = "both"
        else:
            task = "checking"; mode = "registration"  # ignored for checking

        output = self._output_picker.path()
        if not output:
            self._error("Please select an output directory.");  return None

        target_size    = None
        target_spacing = None
        if task == "processing" and mode in {"resampling", "both"}:
            target_size    = (self._spin_sx.value(), self._spin_sy.value(), self._spin_sz.value())
            target_spacing = (self._spin_px.value(), self._spin_py.value(), self._spin_pz.value())

        # Checking-mode selection (Geometry / MI / Both).
        if self._rb_check_geom.isChecked():
            check_mode = "geometry"
        elif self._rb_check_mi.isChecked():
            check_mode = "mi"
        else:
            check_mode = "both"

        reg_skip_policy = self._combo_reg_skip_policy.currentData() or "never"

        return RunConfig(
            task               = task,
            pipeline_mode      = mode,
            modality_fixed     = self._combo_fixed.currentText().strip(),
            modality_moving    = self._combo_moving.currentText().strip(),
            output_dir         = output,
            transform_type     = self._combo_transform.currentText(),
            registration_backend = ("sitk" if self._rb_backend_sitk.isChecked() else "ants"),
            registration_skip_policy = reg_skip_policy,
            registration_mi_threshold = (self._spin_mi_threshold.value() if reg_skip_policy == "mi_cc" else None),
            registration_cc_threshold = (self._spin_cc_threshold.value() if reg_skip_policy == "mi_cc" else None),
            check_mode         = check_mode,
            target_size        = target_size,
            target_spacing     = target_spacing,
            target_origin      = None,
            output_orientation = self._combo_orient.currentText(),
            compression_level  = 3,
            verbose_ants       = False,
        )

    def _on_run(self) -> None:
        selected = self._gather_selected_subjects()
        if not selected:
            self._error("No subjects are selected to run."); return
        cfg = self._build_config()
        if cfg is None:
            return

        # Confirm if output dir already contains files.
        out = Path(cfg.output_dir)
        try:
            has_content = out.exists() and any(out.iterdir())
        except Exception:
            has_content = False
        if has_content:
            reply = QMessageBox.question(
                self, "Output directory not empty",
                f"'{out}' already contains files.  Existing files with the "
                "same names will be overwritten.  Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        # Reset per-subject rows
        for s in selected:
            r = self._row_index[s.subject_id]
            self._set_status_cell(r, "queued")
            for col in (_COL_STAGE, _COL_DUR, _COL_MIB, _COL_CCB, _COL_MIA, _COL_CCA):
                self._table.item(r, col).setText("")

        self._results = {}

        # Launch worker
        self._worker = PipelineWorker(selected, cfg, parent=self)
        self._worker.subjectStarted.connect(self._on_subject_started)
        self._worker.subjectStageChanged.connect(self._on_subject_stage)
        self._worker.subjectFinished.connect(self._on_subject_finished)
        self._worker.progressChanged.connect(self._on_progress)
        self._worker.logMessage.connect(self._append_log)
        self._worker.runFinished.connect(self._on_run_finished)

        self._set_controls_running(True)
        self._progress.setMaximum(len(selected))
        self._progress.setValue(0)
        self._append_log(f"=== Run started: {cfg.task} on {len(selected)} subject(s) ===")
        self._tabs.setCurrentIndex(1)
        self._worker.start()

    def _on_stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._append_log("Stop requested -- will exit after current subject.")
            self._set_status("Stopping after current subject...")
            self._worker.stop()
            self._btn_stop.setEnabled(False)

    # ------------------------------------------------------------------
    # Worker signal handlers
    # ------------------------------------------------------------------
    def _on_subject_started(self, sid: str) -> None:
        r = self._row_index.get(sid)
        if r is None: return
        self._set_status_cell(r, "running")
        self._set_status(f"Processing {sid} ...")

    def _on_subject_stage(self, sid: str, stage: str) -> None:
        r = self._row_index.get(sid)
        if r is None: return
        item = self._table.item(r, _COL_STAGE)
        if item is not None:
            item.setText(stage)
        self._set_status(f"{sid}: {stage}")

    def _on_subject_finished(self, sid: str, result: Dict[str, Any]) -> None:
        self._results[sid] = result
        r = self._row_index.get(sid)
        if r is None: return
        status = result.get("status", "failed")
        self._set_status_cell(r, status)
        self._table.item(r, _COL_STAGE).setText("" if status == "ok" else (result.get("error") or ""))
        dur = result.get("duration")
        if dur is not None:
            self._table.item(r, _COL_DUR).setText(f"{dur:.1f}")
        mb = result.get("metrics_before") or {}
        ma = result.get("metrics_after")  or {}
        self._table.item(r, _COL_MIB).setText(_fmt_metric(mb.get("mi")))
        self._table.item(r, _COL_CCB).setText(_fmt_metric(mb.get("cc")))
        self._table.item(r, _COL_MIA).setText(_fmt_metric(ma.get("mi")))
        self._table.item(r, _COL_CCA).setText(_fmt_metric(ma.get("cc")))

        if status == "failed":
            tb = result.get("traceback")
            if tb:
                self._append_log(f"[{sid}] FAILED:\n{tb}")

    def _on_progress(self, done: int, total: int) -> None:
        self._progress.setMaximum(max(1, total))
        self._progress.setValue(done)

    def _on_run_finished(self, completed: bool) -> None:
        self._set_controls_running(False)
        n_ok     = sum(1 for r in self._results.values() if r.get("status") == "ok")
        n_failed = sum(1 for r in self._results.values() if r.get("status") == "failed")
        msg = (
            f"Done.  {n_ok} succeeded, {n_failed} failed"
            f"{' (stopped by user)' if not completed else ''}."
        )
        self._set_status(msg)
        self._append_log(f"=== {msg} ===")

    # ------------------------------------------------------------------
    # Running-state UI lock
    # ------------------------------------------------------------------
    def _set_controls_running(self, running: bool) -> None:
        for w in (
            self._input_picker, self._output_picker,
            self._combo_fixed, self._combo_moving, self._btn_scan,
            self._rb_processing, self._rb_checking,
            self._proc_group, self._check_group,
            self._btn_select_all, self._btn_deselect,
        ):
            w.setEnabled(not running)
        # Disable check-boxes inside the table too
        for r in range(self._table.rowCount()):
            item = self._table.item(r, _COL_CHECK)
            if item is not None:
                flags = item.flags()
                if running:
                    flags &= ~Qt.ItemFlag.ItemIsUserCheckable
                else:
                    flags |= Qt.ItemFlag.ItemIsUserCheckable
                item.setFlags(flags)
        self._btn_run.setEnabled(not running)
        self._btn_stop.setEnabled(running)
        if not running:
            self._update_run_button_state()

    # ------------------------------------------------------------------
    # Log / status helpers
    # ------------------------------------------------------------------
    def _append_log(self, line: str) -> None:
        # Called from GUI thread (signals cross-thread queued by Qt)
        self._log.appendPlainText(line)

    def _set_status(self, msg: str) -> None:
        self._lbl_status.setText(msg)

    def _error(self, msg: str) -> None:
        QMessageBox.warning(self, APP_TITLE, msg)

    # ------------------------------------------------------------------
    # Export / open folder
    # ------------------------------------------------------------------
    def _on_export_csv(self) -> None:
        if not self._subjects:
            self._error("No subjects to export."); return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results as CSV",
            str(Path.home() / "registration_results.csv"),
            "CSV files (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "subject_id", "status", "mode",
                    "duration_s", "registration_skipped",
                    "mi_before", "cc_before", "mi_after", "cc_after",
                    "fixed_path", "moving_path", "error",
                ])
                for subj in self._subjects:
                    r = self._results.get(subj.subject_id, {})
                    mb = r.get("metrics_before") or {}
                    ma = r.get("metrics_after")  or {}
                    w.writerow([
                        subj.subject_id,
                        r.get("status", "queued"),
                        r.get("mode", ""),
                        f"{r['duration']:.3f}" if isinstance(r.get("duration"), (int, float)) else "",
                        r.get("registration_skipped", ""),
                        _csv_metric(mb.get("mi")),
                        _csv_metric(mb.get("cc")),
                        _csv_metric(ma.get("mi")),
                        _csv_metric(ma.get("cc")),
                        subj.fixed_path,
                        subj.moving_path,
                        r.get("error") or "",
                    ])
            QMessageBox.information(self, APP_TITLE, f"Results exported:\n{path}")
        except Exception as exc:
            self._error(f"Failed to write CSV:\n{exc}")

    def _on_export_log(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export log",
            str(Path.home() / "registration_log.txt"),
            "Text files (*.txt)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._log.toPlainText())
        except Exception as exc:
            self._error(f"Failed to write log:\n{exc}")

    def _on_open_output(self) -> None:
        path = self._output_picker.path()
        if not path or not Path(path).is_dir():
            self._error("Output directory does not exist yet."); return
        try:
            if platform.system() == "Windows":
                os.startfile(path)  # type: ignore[attr-defined]
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            self._error(f"Could not open folder:\n{exc}")

    # ------------------------------------------------------------------
    def _show_about(self) -> None:
        QMessageBox.about(
            self, "About",
            f"<b>{APP_TITLE}</b><br>Version {APP_VERSION}<br><br>"
            "Paired-modality registration & resampling pipeline "
            "(SimpleITK + ANTsPy).<br>"
            "Runs entirely on a background thread — GUI stays responsive "
            "while ANTs processes each subject."
        )

    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            reply = QMessageBox.question(
                self, "Quit while running?",
                "A pipeline run is still in progress.  Stop and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore(); return
            self._worker.stop()
            if not self._worker.wait(3000):
                self._worker.terminate()
                self._worker.wait(1000)
        super().closeEvent(event)


# =============================================================================
# Small module-level helpers
# =============================================================================

def _fmt_metric(v: Optional[float]) -> str:
    return "" if v is None else f"{v:+.4f}"

def _csv_metric(v: Optional[float]) -> str:
    return "" if v is None else f"{v:.6f}"
