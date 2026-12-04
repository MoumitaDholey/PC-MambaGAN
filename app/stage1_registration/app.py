"""
app.py
======
Entry point for the Paired-Modality Registration & Resampling GUI.

Run with:
    python app.py
"""

from __future__ import annotations

import os
import sys

from PyQt6.QtWidgets import QApplication

from main_window import MainWindow


def main() -> int:
    # Optional: let the user force ANTs/ITK determinism via env var before
    # launching.  Don't overwrite if the user already set something.
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) - 1)))

    app = QApplication(sys.argv)
    app.setApplicationName("PairedModalityRegistration")
    app.setApplicationDisplayName("Paired-Modality Registration")

    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
