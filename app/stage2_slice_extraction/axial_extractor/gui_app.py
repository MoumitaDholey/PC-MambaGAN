from __future__ import annotations

import queue
import shutil
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .core import discover_series, export_axial_slices, infer_default_normalization_mode, merge_same_name_axial_slices, split_merged_dataset


class AxialExtractorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RAS Axial Slice Extractor, Paired Merger and Splitter")
        self.geometry("1060x780")
        self.minsize(930, 680)
        self.log_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.merge_output_var = tk.StringVar()
        self.split_output_var = tk.StringVar()
        self.operation_var = tk.StringVar(value="Slice extraction only")
        self.norm_var = tk.StringVar(value="auto")
        self.modality1_norm_var = tk.StringVar(value="auto")
        self.modality2_norm_var = tk.StringVar(value="auto")
        self.naming_var = tk.StringVar(value="subject_prefix")
        self.window_min_var = tk.StringVar(value="-1000")
        self.window_max_var = tk.StringVar(value="1000")
        self.threshold_var = tk.StringVar(value="0.99")
        self.modality1_var = tk.StringVar()
        self.modality2_var = tk.StringVar()
        self.left_var = tk.StringVar()
        self.right_var = tk.StringVar()
        self.split_after_merge_var = tk.BooleanVar(value=True)
        self.split_train_var = tk.StringVar(value="0.8")
        self.split_val_var = tk.StringVar(value="0.1")
        self.split_test_var = tk.StringVar(value="0.1")
        self.split_level_var = tk.StringVar(value="patient")
        self.layout_var = tk.StringVar(value="auto")
        self.modality_keywords_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_label_var = tk.StringVar(value="Progress: 0%")

        self._build_ui()
        self.after(100, self._poll_log_queue)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)

        paths = ttk.LabelFrame(root, text="Input / Output", padding=10)
        paths.pack(fill=tk.X)
        ttk.Label(paths, text="Input root:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(paths, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", pady=5)
        ttk.Button(paths, text="Browse", command=self._browse_input).grid(row=0, column=2, padx=(8, 0), pady=5)
        ttk.Label(paths, text="Slice output root:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(paths, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", pady=5)
        ttk.Button(paths, text="Browse", command=self._browse_output).grid(row=1, column=2, padx=(8, 0), pady=5)
        ttk.Label(paths, text="Merged output root:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(paths, textvariable=self.merge_output_var).grid(row=2, column=1, sticky="ew", pady=5)
        ttk.Button(paths, text="Browse", command=self._browse_merge_output).grid(row=2, column=2, padx=(8, 0), pady=5)
        ttk.Label(paths, text="Train/val/test output root:").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(paths, textvariable=self.split_output_var).grid(row=3, column=1, sticky="ew", pady=5)
        ttk.Button(paths, text="Browse", command=self._browse_split_output).grid(row=3, column=2, padx=(8, 0), pady=5)
        paths.columnconfigure(1, weight=1)

        opts = ttk.LabelFrame(root, text="Workflow options", padding=10)
        opts.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(opts, text="Operation:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Combobox(opts, textvariable=self.operation_var, values=["Slice extraction only", "ExtractionCumMerge"], state="readonly", width=24).grid(row=0, column=1, sticky="w", pady=5)
        ttk.Label(opts, text="Fallback normalization:").grid(row=0, column=2, sticky="w", padx=(20, 8), pady=5)
        ttk.Combobox(opts, textvariable=self.norm_var, values=["auto", "slice_minmax", "window", "zscore", "volume_minmax"], state="readonly", width=20).grid(row=0, column=3, sticky="w", pady=5)
        ttk.Label(opts, text="Naming:").grid(row=0, column=4, sticky="w", padx=(20, 8), pady=5)
        ttk.Combobox(opts, textvariable=self.naming_var, values=["subject_prefix", "strict_index"], state="readonly", width=16).grid(row=0, column=5, sticky="w", pady=5)
        ttk.Label(opts, text="Manual window min:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(opts, textvariable=self.window_min_var, width=14).grid(row=1, column=1, sticky="w", pady=5)
        ttk.Label(opts, text="Manual window max:").grid(row=1, column=2, sticky="w", padx=(20, 8), pady=5)
        ttk.Entry(opts, textvariable=self.window_max_var, width=14).grid(row=1, column=3, sticky="w", pady=5)
        ttk.Label(opts, text="Folder layout:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Combobox(opts, textvariable=self.layout_var, values=["auto", "modality_first", "subject_first"], state="readonly", width=24).grid(row=2, column=1, sticky="w", pady=5)
        ttk.Label(opts, text="Modality keywords:").grid(row=2, column=2, sticky="w", padx=(20, 8), pady=5)
        ttk.Entry(opts, textvariable=self.modality_keywords_var, width=20).grid(row=2, column=3, sticky="w", pady=5)
        ttk.Label(opts, text="e.g. CT,PET  (blank = any known modality name)").grid(row=2, column=4, columnspan=2, sticky="w", padx=(8, 0), pady=5)

        merge_opts = ttk.LabelFrame(root, text="Paired merge options", padding=10)
        merge_opts.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(merge_opts, text="Black/white threshold:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(merge_opts, textvariable=self.threshold_var, width=10).grid(row=0, column=1, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Modality 1:").grid(row=0, column=2, sticky="w", padx=(20, 8), pady=5)
        self.modality1_combo = ttk.Combobox(merge_opts, textvariable=self.modality1_var, values=[], state="readonly", width=12)
        self.modality1_combo.grid(row=0, column=3, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Modality 2:").grid(row=0, column=4, sticky="w", padx=(20, 8), pady=5)
        self.modality2_combo = ttk.Combobox(merge_opts, textvariable=self.modality2_var, values=[], state="readonly", width=12)
        self.modality2_combo.grid(row=0, column=5, sticky="w", pady=5)

        norm_values = ["auto", "slice_minmax", "window", "zscore", "volume_minmax"]
        ttk.Label(merge_opts, text="Norm M1:").grid(row=0, column=6, sticky="w", padx=(20, 8), pady=5)
        self.modality1_norm_combo = ttk.Combobox(merge_opts, textvariable=self.modality1_norm_var, values=norm_values, state="readonly", width=14)
        self.modality1_norm_combo.grid(row=0, column=7, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Norm M2:").grid(row=1, column=6, sticky="w", padx=(20, 8), pady=5)
        self.modality2_norm_combo = ttk.Combobox(merge_opts, textvariable=self.modality2_norm_var, values=norm_values, state="readonly", width=14)
        self.modality2_norm_combo.grid(row=1, column=7, sticky="w", pady=5)

        self.modality1_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_norm_default_for_selected_modalities())
        self.modality2_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_norm_default_for_selected_modalities())

        ttk.Label(merge_opts, text="Left image:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=5)
        self.left_combo = ttk.Combobox(merge_opts, textvariable=self.left_var, values=[], state="readonly", width=12)
        self.left_combo.grid(row=1, column=1, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Right image:").grid(row=1, column=2, sticky="w", padx=(20, 8), pady=5)
        self.right_combo = ttk.Combobox(merge_opts, textvariable=self.right_var, values=[], state="readonly", width=12)
        self.right_combo.grid(row=1, column=3, sticky="w", pady=5)
        ttk.Checkbutton(merge_opts, text="Split", variable=self.split_after_merge_var).grid(row=1, column=4, columnspan=3, sticky="w", padx=(20, 0), pady=5)
        ttk.Label(merge_opts, text="Train:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(merge_opts, textvariable=self.split_train_var, width=8).grid(row=2, column=1, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Val:").grid(row=2, column=2, sticky="w", padx=(20, 8), pady=5)
        ttk.Entry(merge_opts, textvariable=self.split_val_var, width=8).grid(row=2, column=3, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Test:").grid(row=2, column=4, sticky="w", padx=(20, 8), pady=5)
        ttk.Entry(merge_opts, textvariable=self.split_test_var, width=8).grid(row=2, column=5, sticky="w", pady=5)
        ttk.Label(merge_opts, text="Split level:").grid(row=2, column=6, sticky="w", padx=(20, 8), pady=5)
        ttk.Combobox(merge_opts, textvariable=self.split_level_var, values=["patient", "slice"], state="readonly", width=14).grid(row=2, column=7, sticky="w", pady=5)

        buttons = ttk.Frame(root)
        buttons.pack(fill=tk.X, pady=(10, 0))
        self.scan_button = ttk.Button(buttons, text="Scan series", command=self._scan_series)
        self.scan_button.pack(side=tk.LEFT)
        self.start_button = ttk.Button(buttons, text="Start selected operation", command=self._start_operation)
        self.start_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(buttons, textvariable=self.status_var).pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(root, mode="determinate", maximum=100, variable=self.progress_var)
        self.progress.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(root, textvariable=self.progress_label_var).pack(anchor="w")

        log_frame = ttk.LabelFrame(root, text="Realtime logs", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.log_text = tk.Text(log_frame, height=18, wrap="word")
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scroll.set)

    def _browse_input(self) -> None:
        path = filedialog.askdirectory(title="Select input root")
        if path:
            self.input_var.set(path)

    @staticmethod
    def _derive_output_roots_from_input(input_root: str) -> tuple[str, str, str]:
        input_path = Path(input_root).expanduser().resolve()
        base_dir = input_path.parent
        return (
            str(base_dir / "out_slice"),
            str(base_dir / "out_merged"),
            str(base_dir / "out_split"),
        )

    @staticmethod
    def _prepare_clean_output_dirs(input_root: str, output_dirs: tuple[str, str, str]) -> None:
        input_path = Path(input_root).expanduser().resolve()
        resolved_dirs = [Path(p).expanduser().resolve() for p in output_dirs]

        if len(set(resolved_dirs)) != len(resolved_dirs):
            raise ValueError("Slice, merged, and split output directories must be different.")

        for out_dir in resolved_dirs:
            if out_dir == input_path:
                raise ValueError(f"Refusing to clean input root as an output directory: {out_dir}")
            if input_path in out_dir.parents:
                raise ValueError(
                    "Refusing to clean an output directory inside the input root. "
                    f"Input={input_path}, output={out_dir}"
                )
            if out_dir.exists():
                if not out_dir.is_dir():
                    raise ValueError(f"Output path exists but is not a directory: {out_dir}")
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Select slice output root")
        if path:
            self.output_var.set(path)
            if not self.merge_output_var.get().strip():
                self.merge_output_var.set(str(Path(path) / "_MERGED"))
            if not self.split_output_var.get().strip():
                self.split_output_var.set(str(Path(path) / "_SPLIT"))

    def _browse_merge_output(self) -> None:
        path = filedialog.askdirectory(title="Select merged output root")
        if path:
            self.merge_output_var.set(path)

    def _browse_split_output(self) -> None:
        path = filedialog.askdirectory(title="Select train/val/test output root")
        if path:
            self.split_output_var.set(path)

    def _append_log(self, text: str) -> None:
        self.log_text.insert(tk.END, text.rstrip() + "\n")
        self.log_text.see(tk.END)

    def _set_busy(self, busy: bool) -> None:
        state = tk.DISABLED if busy else tk.NORMAL
        self.scan_button.config(state=state)
        self.start_button.config(state=state)
        if busy:
            self.status_var.set("Running...")
            self.progress_var.set(0)
            self.progress_label_var.set("Progress: running")
        else:
            self.status_var.set("Ready")

    def _apply_norm_default_for_selected_modalities(self) -> None:
        m1 = self.modality1_var.get().strip().upper()
        m2 = self.modality2_var.get().strip().upper()
        if m1:
            self.modality1_norm_var.set(infer_default_normalization_mode(m1)["mode"])
        if m2:
            self.modality2_norm_var.set(infer_default_normalization_mode(m2)["mode"])

    def _scan_series(self) -> None:
        path = self.input_var.get().strip()
        if not path:
            messagebox.showwarning("Missing input", "Please select an input root directory.")
            return
        self.log_text.delete("1.0", tk.END)
        try:
            slice_out, merged_out, split_out = self._derive_output_roots_from_input(path)
            self.output_var.set(slice_out)
            self.merge_output_var.set(merged_out)
            self.split_output_var.set(split_out)
            self._append_log(f"Auto-set slice output root: {slice_out}")
            self._append_log(f"Auto-set merged output root: {merged_out}")
            self._append_log(f"Auto-set train/val/test output root: {split_out}")

            series = discover_series(path, layout=self.layout_var.get(),
                                     modality_keywords=self.modality_keywords_var.get(), log=self._append_log)
            modalities = sorted({s.modality for s in series})
            self._append_log(f"Found {len(series)} series. Modalities detected: {', '.join(modalities)}")
            if modalities:
                self.modality1_combo.config(values=modalities)
                self.modality2_combo.config(values=modalities)
                self.left_combo.config(values=modalities)
                self.right_combo.config(values=modalities)
            if len(modalities) >= 2:
                self.modality1_var.set(modalities[0])
                self.modality2_var.set(modalities[1])
                self.left_var.set(modalities[0])
                self.right_var.set(modalities[1])
                self._apply_norm_default_for_selected_modalities()
                self._append_log(
                    f"Default normalization: {modalities[0]} -> {self.modality1_norm_var.get()}, "
                    f"{modalities[1]} -> {self.modality2_norm_var.get()}"
                )
            for s in series:
                self._append_log(f"  - {s.modality}/{s.subject_id} | {s.file_type} | {s.source_path} | series={s.series_id or '-'}")
        except Exception as exc:
            messagebox.showerror("Scan failed", str(exc))
            self._append_log(traceback.format_exc())

    def _start_operation(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        input_root = self.input_var.get().strip()
        output_root = self.output_var.get().strip()
        merge_output_root = self.merge_output_var.get().strip() or str(Path(output_root) / "_MERGED")
        split_output_root = self.split_output_var.get().strip() or str(Path(output_root) / "_SPLIT")
        operation = self.operation_var.get()
        if not input_root or not output_root:
            messagebox.showwarning("Missing path", "Please select both input root and slice output root.")
            return
        try:
            wmin = float(self.window_min_var.get())
            wmax = float(self.window_max_var.get())
            threshold = float(self.threshold_var.get())
            if not (0.0 <= threshold <= 1.0):
                raise ValueError
            train_ratio = float(self.split_train_var.get())
            val_ratio = float(self.split_val_var.get())
            test_ratio = float(self.split_test_var.get())
            if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0 or abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid numeric value", "Window values must be numeric, threshold must be 0..1, and split ratios must be positive and sum to 1.0.")
            return
        modality1 = self.modality1_var.get().strip().upper()
        modality2 = self.modality2_var.get().strip().upper()
        left = self.left_var.get().strip().upper() or modality1
        right = self.right_var.get().strip().upper() or modality2
        normalization_by_modality = {}
        if modality1:
            normalization_by_modality[modality1] = self.modality1_norm_var.get()
        if modality2:
            normalization_by_modality[modality2] = self.modality2_norm_var.get()

        # Read Tk variables here, on the main thread; the worker thread must not touch Tk.
        fallback_norm = self.norm_var.get()
        naming = self.naming_var.get()
        do_split = self.split_after_merge_var.get()
        split_level = self.split_level_var.get()
        layout = self.layout_var.get()
        modality_keywords = self.modality_keywords_var.get()

        if operation == "ExtractionCumMerge":
            if do_split and split_level == "patient" and naming != "subject_prefix":
                messagebox.showerror("Invalid naming", "Patient-level split needs Naming = subject_prefix.")
                return
            if not modality1 or not modality2:
                messagebox.showerror("Missing modalities", "ExtractionCumMerge requires exactly two selected modalities, e.g. CT and PET.")
                return
            if modality1 == modality2:
                messagebox.showerror("Invalid modalities", "Modality 1 and Modality 2 must be different.")
                return
            if {left, right} != {modality1, modality2} or left == right:
                messagebox.showerror("Invalid merge order", "Left and Right must be different and exactly match Modality 1 and Modality 2.")
                return
        try:
            self._prepare_clean_output_dirs(
                input_root=input_root,
                output_dirs=(output_root, merge_output_root, split_output_root),
            )
        except Exception as exc:
            messagebox.showerror("Output preparation failed", str(exc))
            return

        self.log_text.delete("1.0", tk.END)
        self._append_log(f"Prepared clean slice output root: {Path(output_root).expanduser().resolve()}")
        self._append_log(f"Prepared clean merged output root: {Path(merge_output_root).expanduser().resolve()}")
        self._append_log(f"Prepared clean train/val/test output root: {Path(split_output_root).expanduser().resolve()}")
        self._set_busy(True)

        def log(msg: str) -> None:
            self.log_queue.put(("log", msg))
        def prog(current: int, total: int, msg: str) -> None:
            self.log_queue.put(("progress", (current, total, msg)))

        def run() -> None:
            try:
                export_axial_slices(
                    input_root=input_root,
                    output_root=output_root,
                    normalization=fallback_norm,
                    window_min=wmin,
                    window_max=wmax,
                    flat_naming=naming,
                    normalization_by_modality=normalization_by_modality,
                    progress=log,
                    progress_value=prog,
                    layout=layout,
                    modality_keywords=modality_keywords,
                )
                if operation == "ExtractionCumMerge":
                    log("Starting strict paired same-name merge...")
                    merge_same_name_axial_slices(slice_root=output_root, merged_output_root=merge_output_root, modality_a=modality1, modality_b=modality2, threshold=threshold, left_modality=left, right_modality=right, progress=log, progress_value=prog)
                    if do_split:
                        log(f"Starting {split_level}-level train/val/test split with ratio {train_ratio}/{val_ratio}/{test_ratio}...")
                        split_merged_dataset(merged_output_root=merge_output_root, split_output_root=split_output_root, ratio=(train_ratio, val_ratio, test_ratio), split_level=split_level, progress=log, progress_value=prog)
                    self.log_queue.put(("done", "ExtractionCumMerge completed successfully."))
                else:
                    self.log_queue.put(("done", "Slice extraction completed successfully."))
            except Exception:
                self.log_queue.put(("error", traceback.format_exc()))
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _poll_log_queue(self) -> None:
        try:
            while True:
                kind, msg = self.log_queue.get_nowait()
                if kind == "log":
                    self._append_log(str(msg))
                elif kind == "progress":
                    current, total, label = msg  # type: ignore[misc]
                    if total and total > 0:
                        pct = max(0.0, min(100.0, (float(current) / float(total)) * 100.0))
                        self.progress_var.set(pct)
                        self.progress_label_var.set(f"Progress: {pct:.1f}% - {label}")
                    else:
                        # Unknown final count; animate by bounded increments so user sees movement.
                        self.progress_var.set((self.progress_var.get() + 1.0) % 100.0)
                        self.progress_label_var.set(f"Progress: {label}")
                elif kind == "done":
                    self.progress_var.set(100)
                    self.progress_label_var.set("Progress: 100%")
                    self._append_log(str(msg))
                    self._set_busy(False)
                    messagebox.showinfo("Done", str(msg))
                elif kind == "error":
                    self._append_log(str(msg))
                    self._set_busy(False)
                    messagebox.showerror("Operation failed", "See realtime logs for details.")
        except queue.Empty:
            pass
        self.after(100, self._poll_log_queue)


def main() -> None:
    app = AxialExtractorApp()
    app.mainloop()