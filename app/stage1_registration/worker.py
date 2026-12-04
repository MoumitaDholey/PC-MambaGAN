"""
worker.py
=========
QThread worker that runs the pipeline across a list of subjects without
blocking the GUI.

Communication with the GUI is via Qt signals:
    subjectStarted(str)            -- subject_id
    subjectStageChanged(str, str)  -- subject_id, stage label
    subjectFinished(str, dict)     -- subject_id, result from pipeline_runner
    progressChanged(int, int)      -- completed, total
    logMessage(str)                -- free-form log line (stdout or callback)
    runFinished(bool)              -- True if completed, False if stopped/errored

The worker also redirects stdout for the duration of each subject so
print() calls inside the existing modules show up in the GUI log.
"""

from __future__ import annotations

import time
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from PyQt6.QtCore import QThread, pyqtSignal

from subject_crawler import SubjectPair
from pipeline_runner import (
    run_subject_checking,
    run_subject_processing,
)


# =============================================================================
# Configuration dataclass (everything the worker needs to run)
# =============================================================================

@dataclass
class RunConfig:
    """Everything the worker needs to know to process a batch of subjects."""
    task:                str                                   # "processing" | "checking"
    pipeline_mode:       str                                   # "registration" | "resampling" | "both"
    modality_fixed:      str
    modality_moving:     str
    output_dir:          str                                   # root output directory
    # Registration options
    transform_type:      str                         = "QuickRigid"
    registration_backend:str                         = "ants"  # "ants" | "sitk"
    registration_skip_policy: str                    = "never" # "never" | "geometry" | "mi_cc"
    registration_mi_threshold: Optional[float]       = None
    registration_cc_threshold: Optional[float]       = None
    # Checking-task options
    check_mode:          str                         = "both"  # "geometry" | "mi" | "both"
    # Resampling options
    target_size:         Optional[Tuple[int,int,int]]       = None
    target_spacing:      Optional[Tuple[float,float,float]] = None
    target_origin:       Optional[Tuple[float,float,float]] = None
    # Output options
    output_orientation:  str                         = "RAS"
    compression_level:   int                         = 3
    # ANTs
    verbose_ants:        bool                        = False


# =============================================================================
# Stdout capture that emits a Qt signal
# =============================================================================

class _SignalStream:
    """File-like object that forwards lines to a pyqtSignal(str)."""
    def __init__(self, signal: pyqtSignal) -> None:
        self._signal = signal
        self._buf    = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        if "\n" in self._buf:
            parts = self._buf.split("\n")
            for line in parts[:-1]:
                if line:
                    self._signal.emit(line)
            self._buf = parts[-1]
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._signal.emit(self._buf)
            self._buf = ""

    def isatty(self) -> bool:
        return False


# =============================================================================
# Pipeline worker thread
# =============================================================================

class PipelineWorker(QThread):
    """
    Runs the pipeline across a batch of subjects on a background thread.

    Thread-safety
    -------------
    The worker does not touch any Qt widgets.  It only emits signals,
    which Qt auto-queues to the GUI thread.

    Stop behaviour
    --------------
    stop() sets a flag that's checked between subjects.  The currently-
    running subject will complete before the worker exits, because ANTs
    registration is a C++ call that can't be safely interrupted.
    """

    subjectStarted      = pyqtSignal(str)           # subject_id
    subjectStageChanged = pyqtSignal(str, str)      # subject_id, stage
    subjectFinished     = pyqtSignal(str, dict)     # subject_id, result
    progressChanged     = pyqtSignal(int, int)      # completed, total
    logMessage          = pyqtSignal(str)           # free-form log line
    runFinished         = pyqtSignal(bool)          # completed=True, stopped=False

    def __init__(
        self,
        subjects: List[SubjectPair],
        config:   RunConfig,
        parent:   Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self._subjects = list(subjects)
        self._config   = config
        self._stop     = False

    # ─────────────────────────────────────────────────────────────────────
    def stop(self) -> None:
        """Request the worker to stop after the current subject finishes."""
        self._stop = True

    # ─────────────────────────────────────────────────────────────────────
    def run(self) -> None:
        cfg         = self._config
        total       = len(self._subjects)
        completed   = 0

        self.progressChanged.emit(0, total)
        self.logMessage.emit(
            f"Starting '{cfg.task}' on {total} subject(s). "
            f"fixed={cfg.modality_fixed}  moving={cfg.modality_moving}"
        )

        stream      = _SignalStream(self.logMessage)
        t_batch     = time.perf_counter()

        try:
            with redirect_stdout(stream):
                for subject in self._subjects:
                    if self._stop:
                        self.logMessage.emit(
                            "Stop requested -- exiting after current subject."
                        )
                        break

                    self._process_one(subject, cfg)
                    completed += 1
                    self.progressChanged.emit(completed, total)

            stream.flush()
        except Exception as exc:
            # Catastrophic failure: make sure the GUI re-enables itself.
            self.logMessage.emit(f"FATAL: worker crashed: {exc}")
            self.runFinished.emit(False)
            return

        elapsed = time.perf_counter() - t_batch
        self.logMessage.emit(
            f"Finished {completed}/{total} subject(s) in {elapsed:.1f}s."
        )
        self.runFinished.emit(not self._stop)

    # ─────────────────────────────────────────────────────────────────────
    def _process_one(self, subject: SubjectPair, cfg: RunConfig) -> None:
        """Run the pipeline for a single subject and emit result signals."""
        sid = subject.subject_id
        self.subjectStarted.emit(sid)

        def on_stage(label: str) -> None:
            self.subjectStageChanged.emit(sid, label)

        def on_log(line: str) -> None:
            self.logMessage.emit(line)

        if cfg.task == "checking":
            result = run_subject_checking(
                subject_id       = sid,
                fixed_path       = subject.fixed_path,
                moving_path      = subject.moving_path,
                modality_fixed   = cfg.modality_fixed,
                modality_moving  = cfg.modality_moving,
                output_report_dir= cfg.output_dir,
                check_mode       = cfg.check_mode,
                on_stage         = on_stage,
                on_log           = on_log,
            )
        else:  # "processing"
            # Output layout: output_dir/<modality>/<subject_id>/...
            out_fixed  = str(__import__("pathlib").Path(cfg.output_dir) / cfg.modality_fixed)
            out_moving = str(__import__("pathlib").Path(cfg.output_dir) / cfg.modality_moving)
            result = run_subject_processing(
                subject_id         = sid,
                fixed_path         = subject.fixed_path,
                moving_path        = subject.moving_path,
                modality_fixed     = cfg.modality_fixed,
                modality_moving    = cfg.modality_moving,
                output_fixed_dir   = out_fixed,
                output_moving_dir  = out_moving,
                pipeline_mode      = cfg.pipeline_mode,
                transform_type     = cfg.transform_type,
                registration_backend = cfg.registration_backend,
                target_size        = cfg.target_size,
                target_spacing     = cfg.target_spacing,
                target_origin      = cfg.target_origin,
                output_orientation = cfg.output_orientation,
                skip_policy        = cfg.registration_skip_policy,
                mi_threshold       = cfg.registration_mi_threshold,
                cc_threshold       = cfg.registration_cc_threshold,
                compression_level  = cfg.compression_level,
                verbose_ants       = cfg.verbose_ants,
                on_stage           = on_stage,
                on_log             = on_log,
            )

        self.subjectFinished.emit(sid, result)
