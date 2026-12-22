"""
LiDAR Workbench — Export Dialog.

A QDialog that lets the user configure DTM / DSM export parameters:
resolution, target classes, hillshade toggle, merged vs. tiled output.
Runs the export on a background QThread so the GUI stays responsive.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..config import ASPRS_CLASS_NAMES
from ..export_manager import (
    ExportConfig,
    export_dsm_parallel,
    export_dtm_parallel,
    export_merged_raster_parallel,
)

logger = logging.getLogger("lidar_workbench.gui.export_dialog")

# ── Full ASPRS class list (0–18) matching the side panel ───────────────
DSM_CLASS_OPTIONS: List[Tuple[int, str]] = sorted(ASPRS_CLASS_NAMES.items())
DSM_DEFAULT_UNCHECKED: frozenset[int] = frozenset({0, 1, 7, 18})


class _ExportWorker(QThread):
    """Background worker that calls the parallel raster export engine."""

    progress = Signal(float, str)
    finished_ok = Signal(list)
    finished_err = Signal(str)

    def __init__(
        self,
        jobs: list,
        global_bbox: Tuple[float, float, float, float],
        config: ExportConfig,
        merged: bool,
        workers: int = 4,
        parent=None,
    ):
        super().__init__(parent)
        self._jobs = jobs
        self._global_bbox = global_bbox
        self._config = config
        self._merged = merged
        self._workers = workers

    def run(self) -> None:
        try:
            if self._merged:
                files = export_merged_raster_parallel(
                    self._jobs,
                    self._global_bbox,
                    self._config,
                    workers=self._workers,
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                )
            elif self._config.mode == "dtm":
                files = export_dtm_parallel(
                    self._jobs,
                    self._global_bbox,
                    self._config,
                    workers=self._workers,
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                )
            else:
                files = export_dsm_parallel(
                    self._jobs,
                    self._global_bbox,
                    self._config,
                    workers=self._workers,
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                )
            self.finished_ok.emit(files)
        except Exception as exc:
            logger.exception("Export failed")
            self.finished_err.emit(str(exc))


class ExportDialog(QDialog):
    """
    Modal dialog for configuring raster export.

    Tile rasters are computed in parallel worker processes via *jobs* and
    *global_bbox*, so large projects never hold all point clouds in memory
    and use all configured CPU cores.

    Usage::

        dlg = ExportDialog(jobs, global_bbox, project_dtm_dir, workers=4, parent=self)
        if dlg.exec() == QDialog.Accepted:
            print("Export complete — files:", dlg.written_files)
    """

    def __init__(
        self,
        jobs: List[dict],
        global_bbox: Tuple[float, float, float, float],
        default_output_dir: str,
        workers: int = 4,
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        overlap_m: float = 0.0,
        tile_size_m: Optional[float] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = list(jobs)
        self._global_bbox = global_bbox
        self._default_output_dir = default_output_dir
        self._workers = max(1, int(workers))
        self._crs_epsg = crs_epsg
        self._crs_wkt = crs_wkt
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m) if tile_size_m is not None else None
        self._worker: Optional[_ExportWorker] = None
        self.written_files: List[str] = []

        self.setWindowTitle("Export Raster (DTM / DSM)")
        self.setMinimumWidth(480)
        self._setup_ui()

    # ── UI construction ─────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        # ── Mode selection ──────────────────────────────────────────
        mode_group = QGroupBox("Export Mode")
        mode_layout = QVBoxLayout(mode_group)

        self._dtm_radio = QRadioButton("DTM — Digital Terrain Model (ground only)")
        self._dsm_radio = QRadioButton("DSM — Digital Surface Model (highest point)")
        self._dtm_radio.setChecked(True)
        mode_layout.addWidget(self._dtm_radio)
        mode_layout.addWidget(self._dsm_radio)
        layout.addWidget(mode_group)

        self._dtm_radio.toggled.connect(self._on_mode_changed)

        # ── Resolution ──────────────────────────────────────────────
        res_group = QGroupBox("Resolution")
        res_form = QFormLayout(res_group)

        self._res_spin = QDoubleSpinBox()
        self._res_spin.setRange(0.05, 100.0)
        self._res_spin.setValue(1.0)
        self._res_spin.setSingleStep(0.1)
        self._res_spin.setDecimals(2)
        self._res_spin.setSuffix(" m")
        res_form.addRow("Cell size:", self._res_spin)

        self._res_presets = QComboBox()
        self._res_presets.addItems(["1.0 m", "0.5 m", "0.25 m", "2.0 m", "5.0 m", "Custom…"])
        self._res_presets.setCurrentIndex(0)
        self._res_presets.currentTextChanged.connect(self._on_preset_changed)
        res_form.addRow("Preset:", self._res_presets)
        layout.addWidget(res_group)

        # ── DSM class selection ─────────────────────────────────────
        self._dsm_class_group = QGroupBox("DSM Classes (points to include)")
        self._dsm_class_group.setEnabled(False)
        dsm_layout = QVBoxLayout(self._dsm_class_group)

        self._dsm_class_checks: Dict[int, QCheckBox] = {}
        class_grid = QGridLayout()
        class_grid.setHorizontalSpacing(16)
        class_grid.setVerticalSpacing(4)
        half = (len(DSM_CLASS_OPTIONS) + 1) // 2
        for idx, (code, name) in enumerate(DSM_CLASS_OPTIONS):
            cb = QCheckBox(f"Class {code} — {name}")
            # Default: all surface/feature classes checked; 0, 1, 7 (Low Point), 18 (High Noise) unchecked
            cb.setChecked(code not in DSM_DEFAULT_UNCHECKED)
            self._dsm_class_checks[code] = cb
            row = idx % half
            col = idx // half
            class_grid.addWidget(cb, row, col)
        dsm_layout.addLayout(class_grid)

        # Select all / none buttons
        btn_row = QHBoxLayout()
        all_btn = QPushButton("Select All")
        none_btn = QPushButton("Select None")
        all_btn.clicked.connect(lambda: self._set_all_dsm_classes(True))
        none_btn.clicked.connect(lambda: self._set_all_dsm_classes(False))
        btn_row.addWidget(all_btn)
        btn_row.addWidget(none_btn)
        btn_row.addStretch()
        dsm_layout.addLayout(btn_row)

        # Void filling option
        self._fill_voids_check = QCheckBox("Fill voids / holes (interpolate over water, bridges, and data gaps)")
        self._fill_voids_check.setChecked(True)
        self._fill_voids_check.setToolTip(
            "When checked, missing data areas like unreflected water bodies (lakes, rivers) and "
            "data gaps are smoothly interpolated at the water surface or surrounding terrain level."
        )
        dsm_layout.addWidget(self._fill_voids_check)

        layout.addWidget(self._dsm_class_group)

        # ── Output options ──────────────────────────────────────────
        out_group = QGroupBox("Output")
        out_form = QFormLayout(out_group)

        # Output directory
        dir_row = QHBoxLayout()
        self._out_dir_label = QLabel(self._default_output_dir)
        self._out_dir_label.setWordWrap(True)
        dir_row.addWidget(self._out_dir_label, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output_dir)
        dir_row.addWidget(browse_btn)
        out_form.addRow("Directory:", dir_row)

        # Hillshade
        self._hillshade_check = QCheckBox("Also export hillshade raster")
        self._hillshade_check.setChecked(True)
        out_form.addRow(self._hillshade_check)

        # Overlap handling (so tiles fit together with no overlap)
        self._clip_check = QCheckBox("Clip overlap to non-overlapping tile boundary")
        self._clip_check.setChecked(True)
        self._clip_check.setToolTip(
            "When tiles have overlap (buffer), trims exported rasters to their non-overlapping core boundary "
            "so adjacent tiles fit together seamlessly without overlapping each other."
        )
        out_form.addRow(self._clip_check)

        # Tile footprints vector export
        self._footprints_check = QCheckBox("Export tile footprints layer (tile index)")
        self._footprints_check.setChecked(True)
        self._footprints_check.setToolTip(
            "Export non-overlapping tile polygon footprints with metadata attributes "
            "for QGIS and ESRI ArcGIS (ArcMap / ArcGIS Pro)."
        )
        out_form.addRow(self._footprints_check)

        fp_format_row = QHBoxLayout()
        self._footprint_format_combo = QComboBox()
        self._footprint_format_combo.addItems([
            "Both Shapefile & GeoPackage",
            "ESRI Shapefile (.shp)",
            "GeoPackage (.gpkg)",
            "GeoJSON (.geojson)",
        ])
        self._footprint_format_combo.setCurrentIndex(0)
        self._footprint_format_combo.setToolTip("Select vector format for QGIS and ESRI ArcGIS / ArcMap / ArcGIS Pro.")
        fp_format_row.addWidget(QLabel("Vector format:"))
        fp_format_row.addWidget(self._footprint_format_combo)
        fp_format_row.addStretch()
        out_form.addRow("", fp_format_row)

        self._footprints_check.toggled.connect(self._footprint_format_combo.setEnabled)

        # Merged vs tiled
        self._merged_check = QCheckBox("Export as single merged raster (instead of per-tile)")
        self._merged_check.setChecked(False)
        self._merged_check.setToolTip(
            "When checked, all tiles are combined into one large .asc file. "
            "Tiles are composited one at a time, so memory stays bounded. "
            "Unchecked: one .asc per tile (seamless — aligned to common grid)."
        )
        out_form.addRow(self._merged_check)

        layout.addWidget(out_group)

        # ── Progress bar ────────────────────────────────────────────
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        # ── Dialog buttons ──────────────────────────────────────────
        self._button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self._button_box.accepted.connect(self._on_export)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    # ── slots ───────────────────────────────────────────────────────────

    def _on_mode_changed(self) -> None:
        dsm_mode = self._dsm_radio.isChecked()
        self._dsm_class_group.setEnabled(dsm_mode)

    def _on_preset_changed(self, text: str) -> None:
        try:
            val = float(text.split()[0])
            self._res_spin.setValue(val)
        except (ValueError, IndexError):
            pass  # "Custom…" — leave current value

    def _set_all_dsm_classes(self, checked: bool) -> None:
        for cb in self._dsm_class_checks.values():
            cb.setChecked(checked)

    def _browse_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output Directory", self._default_output_dir)
        if d:
            self._out_dir_label.setText(d)

    def _on_export(self) -> None:
        """Validate config and start the background export."""
        out_dir = self._out_dir_label.text()
        if not out_dir:
            QMessageBox.warning(self, "Missing Directory", "Please select an output directory.")
            return

        fmt_text = self._footprint_format_combo.currentText()
        if "Both" in fmt_text:
            fp_fmt = "both"
        elif "Shapefile" in fmt_text:
            fp_fmt = "shp"
        elif "GeoPackage" in fmt_text:
            fp_fmt = "gpkg"
        else:
            fp_fmt = "geojson"

        # Build config
        config = ExportConfig(
            mode="dtm" if self._dtm_radio.isChecked() else "dsm",
            resolution=self._res_spin.value(),
            tile_ids=[job["tile_id"] for job in self._jobs],
            output_dir=out_dir,
            compute_hillshade=self._hillshade_check.isChecked(),
            crs_epsg=self._crs_epsg,
            crs_wkt=self._crs_wkt,
            fill_dsm_voids=self._fill_voids_check.isChecked(),
            clip_overlap=self._clip_check.isChecked(),
            overlap_m=self._overlap_m,
            tile_size_m=self._tile_size_m,
            export_footprints=self._footprints_check.isChecked(),
            footprint_format=fp_fmt,
        )

        if config.mode == "dsm":
            config.dsm_classes = {
                code for code, cb in self._dsm_class_checks.items() if cb.isChecked()
            }
            if not config.dsm_classes:
                QMessageBox.warning(
                    self, "No Classes Selected",
                    "Please select at least one class for the DSM export."
                )
                return

        # Disable UI during export
        self._set_ui_enabled(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)
        self._status_label.setText("Rasterising tiles…")

        merged = self._merged_check.isChecked()

        # Start worker
        self._worker = _ExportWorker(
            self._jobs,
            self._global_bbox,
            config,
            merged,
            workers=self._workers,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.finished_err.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, pct: float, msg: str) -> None:
        self._progress_bar.setValue(int(pct))
        self._status_label.setText(msg)

    def _on_finished(self, files: List[str]) -> None:
        self.written_files = files
        self._progress_bar.setValue(100)
        self._status_label.setText(f"Done — {len(files)} file(s) written.")

        QMessageBox.information(
            self,
            "Export Complete",
            f"Wrote {len(files)} file(s) to:\n{self._out_dir_label.text()}\n\n"
            + ("\n".join(Path(f).name for f in files[:20]))
            + ("\n…" if len(files) > 20 else ""),
        )
        self.accept()

    def _on_error(self, msg: str) -> None:
        self._status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Export Error", msg)
        self._set_ui_enabled(True)
        self._progress_bar.setVisible(False)

    def _set_ui_enabled(self, enabled: bool) -> None:
        self._dtm_radio.setEnabled(enabled)
        self._dsm_radio.setEnabled(enabled)
        self._res_spin.setEnabled(enabled)
        self._dsm_class_group.setEnabled(enabled and self._dsm_radio.isChecked())
        self._fill_voids_check.setEnabled(enabled and self._dsm_radio.isChecked())
        self._hillshade_check.setEnabled(enabled)
        self._clip_check.setEnabled(enabled)
        self._footprints_check.setEnabled(enabled)
        self._footprint_format_combo.setEnabled(enabled and self._footprints_check.isChecked())
        self._merged_check.setEnabled(enabled)
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(enabled)


# ── Standalone Tile Footprints Vector Export Dialog ─────────────────────

class ExportTileFootprintsDialog(QDialog):
    """
    Dialog for exporting non-overlapping tile footprint polygons as ESRI Shapefile,
    GeoPackage, or GeoJSON for QGIS and ESRI ArcGIS.
    """

    def __init__(
        self,
        jobs: List[dict],
        global_bbox: Tuple[float, float, float, float],
        default_output_dir: str,
        overlap_m: float = 0.0,
        tile_size_m: Optional[float] = None,
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = list(jobs)
        self._global_bbox = global_bbox
        self._default_output_dir = default_output_dir
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m) if tile_size_m is not None else None
        self._crs_epsg = crs_epsg
        self._crs_wkt = crs_wkt
        self.written_files: List[str] = []

        self.setWindowTitle("Export Tile Footprints (Shapefile / GeoPackage)")
        self.setMinimumWidth(460)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        form = QFormLayout()

        # Output directory
        dir_row = QHBoxLayout()
        self._out_dir_label = QLabel(self._default_output_dir)
        self._out_dir_label.setWordWrap(True)
        dir_row.addWidget(self._out_dir_label, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(browse_btn)
        form.addRow("Directory:", dir_row)

        # File stem
        from PySide6.QtWidgets import QLineEdit
        self._stem_edit = QLineEdit("tile_footprints")
        form.addRow("Layer name:", self._stem_edit)

        # Format
        self._format_combo = QComboBox()
        self._format_combo.addItems([
            "Both Shapefile & GeoPackage",
            "ESRI Shapefile (.shp)",
            "GeoPackage (.gpkg)",
            "GeoJSON (.geojson)",
        ])
        self._format_combo.setCurrentIndex(0)
        form.addRow("Format:", self._format_combo)

        # Clip overlap
        self._clip_check = QCheckBox("Clip overlap to non-overlapping tile boundary")
        self._clip_check.setChecked(True)
        self._clip_check.setToolTip(
            "Trims overlapping tile buffers so adjacent tile footprints touch cleanly with zero overlap."
        )
        form.addRow(self._clip_check)

        layout.addLayout(form)

        # Buttons
        self._button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._button_box.accepted.connect(self._on_export)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output Directory", self._out_dir_label.text())
        if d:
            self._out_dir_label.setText(d)

    def _on_export(self) -> None:
        from ..export_manager import compute_core_bbox, export_tile_footprints

        out_dir = self._out_dir_label.text()
        if not out_dir:
            QMessageBox.warning(self, "Missing Directory", "Please select an output directory.")
            return

        stem = self._stem_edit.text().strip() or "tile_footprints"
        fmt_text = self._format_combo.currentText()
        if "Both" in fmt_text:
            fp_fmt = "both"
        elif "Shapefile" in fmt_text:
            fp_fmt = "shp"
        elif "GeoPackage" in fmt_text:
            fp_fmt = "gpkg"
        else:
            fp_fmt = "geojson"

        clip_ov = self._clip_check.isChecked()

        # Build tile records
        records = []
        for job in self._jobs:
            raw_b = tuple(job["bbox"])
            if clip_ov and self._overlap_m > 0:
                core_b = compute_core_bbox(raw_b, self._global_bbox, self._overlap_m, tile_size_m=self._tile_size_m)
            else:
                core_b = raw_b
            records.append({
                "tile_id": job["tile_id"],
                "bbox": core_b,
                "las_file": Path(job.get("las_path", "")).name,
                "epsg": self._crs_epsg,
            })

        try:
            files = export_tile_footprints(
                records,
                output_dir=out_dir,
                stem=stem,
                formats=fp_fmt,
                crs_epsg=self._crs_epsg,
                crs_wkt=self._crs_wkt,
            )
            self.written_files = [str(f) for f in files]
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported tile footprint layer to:\n{out_dir}\n\n"
                + "\n".join(Path(f).name for f in self.written_files)
            )
            self.accept()
        except Exception as exc:
            logger.exception("Tile footprint export failed")
            QMessageBox.critical(self, "Export Error", str(exc))



# ── LAS Export ──────────────────────────────────────────────────────────

class _ExportLasWorker(QThread):
    """Background worker for exporting LAS tiles."""

    progress = Signal(int, int)          # done, total
    tile_done = Signal(str, str)         # tile_id, written path
    finished_all = Signal(int)           # number of exported tiles
    error = Signal(str)

    def __init__(
        self,
        jobs: list,
        output_dir: str,
        global_bbox: tuple,
        overlap_m: float,
        tile_size_m: float = 200.0,
        classes: Optional[Set[int]] = None,
        clip_overlap: bool = True,
        workers: int = 4,
        parent=None,
    ):
        super().__init__(parent)
        self._jobs = list(jobs)
        self._output_dir = output_dir
        self._global_bbox = tuple(global_bbox)
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m)
        self._classes = set(classes) if classes is not None else None
        self._clip_overlap = bool(clip_overlap)
        self._workers = max(1, int(workers))

    def run(self) -> None:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from ..export_manager import export_las_tile

        total = len(self._jobs)
        if total == 0:
            self.finished_all.emit(0)
            return

        done = 0
        try:
            # ThreadPoolExecutor has zero Windows process-spawn overhead and runs
            # buffered I/O + NumPy masking/slicing genuinely in parallel (GIL-free).
            with ThreadPoolExecutor(max_workers=min(self._workers, total)) as pool:
                futures = {
                    pool.submit(
                        export_las_tile,
                        job,
                        self._output_dir,
                        self._global_bbox,
                        self._overlap_m,
                        self._tile_size_m,
                        classes=self._classes,
                        clip_overlap=self._clip_overlap,
                    ): job
                    for job in self._jobs
                }
                for fut in as_completed(futures):
                    job = futures[fut]
                    try:
                        path = fut.result()
                        if path:
                            self.tile_done.emit(job["tile_id"], path)
                    except Exception as exc:
                        logger.exception("LAS export failed for %s", job["tile_id"])
                        self.error.emit(f"{job['tile_id']}: {exc}")
                    done += 1
                    self.progress.emit(done, total)
            self.finished_all.emit(done)
        except Exception as exc:
            logger.exception("LAS export failed")
            self.error.emit(str(exc))


class ExportLasDialog(QDialog):
    """
    Dialog for exporting LAS tiles with user-selected classes, clean naming,
    and optional overlap trimming.
    """

    def __init__(
        self,
        jobs: List[dict],
        global_bbox: Tuple[float, float, float, float],
        default_output_dir: str,
        overlap_m: float = 0.0,
        tile_size_m: float = 200.0,
        workers: int = 4,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = list(jobs)
        self._global_bbox = global_bbox
        self._default_output_dir = default_output_dir
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m)
        self._workers = max(1, int(workers))
        self._worker: Optional[_ExportLasWorker] = None
        self.exported_count: int = 0
        self.written_files: List[str] = []

        self.setWindowTitle("Export LAS Tiles")
        self.setMinimumWidth(480)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        info = QLabel(f"Export <b>{len(self._jobs)}</b> selected tile(s) to LAS format.")
        layout.addWidget(info)

        # ── Classes to export ─────────────────────────────────────────
        class_group = QGroupBox("Points to Export")
        class_layout = QVBoxLayout(class_group)

        self._all_points_radio = QRadioButton("All points (entire point cloud → {tile_id}.las)")
        self._ground_only_radio = QRadioButton("Ground points only (Class 2 → {tile_id}_ground.las)")
        self._all_points_radio.setChecked(True)
        class_layout.addWidget(self._all_points_radio)
        class_layout.addWidget(self._ground_only_radio)
        layout.addWidget(class_group)

        # ── Overlap margins ───────────────────────────────────────────
        ov_group = QGroupBox("Tile Boundaries")
        ov_layout = QVBoxLayout(ov_group)

        self._clip_overlap_check = QCheckBox("Cut tile overlap margins (non-overlapping core boundaries)")
        self._clip_overlap_check.setChecked(True)
        self._clip_overlap_check.setToolTip(
            "When checked, any overlapping buffer margins between tiles are clipped so adjacent "
            "exported tiles fit together seamlessly without duplicate points."
        )
        ov_layout.addWidget(self._clip_overlap_check)
        layout.addWidget(ov_group)

        # ── Output directory ──────────────────────────────────────────
        out_group = QGroupBox("Output")
        out_form = QFormLayout(out_group)

        dir_row = QHBoxLayout()
        self._out_dir_label = QLabel(self._default_output_dir)
        self._out_dir_label.setWordWrap(True)
        dir_row.addWidget(self._out_dir_label, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output_dir)
        dir_row.addWidget(browse_btn)
        out_form.addRow("Directory:", dir_row)

        self._workers_spin = QDoubleSpinBox()
        self._workers_spin.setRange(1, 32)
        self._workers_spin.setDecimals(0)
        self._workers_spin.setValue(self._workers)
        out_form.addRow("Workers:", self._workers_spin)

        layout.addWidget(out_group)

        # ── Progress bar ────────────────────────────────────────────
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        # ── Buttons ──────────────────────────────────────────────────
        self._button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self._button_box.button(QDialogButtonBox.Ok).setText("Export")
        self._button_box.accepted.connect(self._on_export)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    def _browse_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output Directory", self._out_dir_label.text())
        if d:
            self._out_dir_label.setText(d)

    def _on_export(self) -> None:
        out_dir = self._out_dir_label.text()
        if not out_dir:
            QMessageBox.warning(self, "Missing Directory", "Please select an output directory.")
            return

        classes = {2} if self._ground_only_radio.isChecked() else None
        clip_overlap = self._clip_overlap_check.isChecked()
        workers = int(self._workers_spin.value())

        self._all_points_radio.setEnabled(False)
        self._ground_only_radio.setEnabled(False)
        self._clip_overlap_check.setEnabled(False)
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setRange(0, len(self._jobs))
        self._progress_bar.setValue(0)
        self._status_label.setText("Exporting LAS tiles…")

        self._worker = _ExportLasWorker(
            self._jobs,
            out_dir,
            self._global_bbox,
            self._overlap_m,
            tile_size_m=self._tile_size_m,
            classes=classes,
            clip_overlap=clip_overlap,
            workers=workers,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.tile_done.connect(self._on_tile_done)
        self._worker.finished_all.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, done: int, total: int) -> None:
        self._progress_bar.setValue(done)
        self._status_label.setText(f"Exported {done}/{total} tiles…")

    def _on_tile_done(self, tile_id: str, path: str) -> None:
        self.written_files.append(path)

    def _on_finished(self, n: int) -> None:
        self.exported_count = n
        self._progress_bar.setValue(len(self._jobs))
        self._status_label.setText(f"Done — {n} tile(s) exported.")
        QMessageBox.information(
            self,
            "LAS Export Complete",
            f"Successfully exported {n} tile(s) to:\n{self._out_dir_label.text()}",
        )
        self.accept()

    def _on_error(self, msg: str) -> None:
        self._status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "LAS Export Error", msg)
        self._all_points_radio.setEnabled(True)
        self._ground_only_radio.setEnabled(True)
        self._clip_overlap_check.setEnabled(True)
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(True)
        self._progress_bar.setVisible(False)


# ═══════════════════════════════════════════════════════════════════════
# Export Sparse Ground (Adaptive Terrain Thinning for RealityCapture / SfM)
# ═══════════════════════════════════════════════════════════════════════

class _ExportSparseGroundWorker(QThread):
    """Background worker for terrain-adaptive sparse ground LAS/LAZ export."""

    progress = Signal(str, float)
    finished_ok = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        tile_jobs: list,
        output_path: str,
        target_points: int,
        classes: tuple,
        terrain_emphasis: float,
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._tile_jobs = tile_jobs
        self._output_path = output_path
        self._target_points = target_points
        self._classes = classes
        self._terrain_emphasis = terrain_emphasis
        self._crs_epsg = crs_epsg
        self._crs_wkt = crs_wkt
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            from ..export_manager import export_sparse_ground
            res = export_sparse_ground(
                tile_jobs=self._tile_jobs,
                output_path=self._output_path,
                target_points=self._target_points,
                classes=self._classes,
                terrain_emphasis=self._terrain_emphasis,
                crs_epsg=self._crs_epsg,
                crs_wkt=self._crs_wkt,
                progress_callback=lambda msg, pct: self.progress.emit(msg, pct),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            logger.exception("Sparse ground export failed")
            self.error.emit(str(exc))


class ExportSparseGroundDialog(QDialog):
    """
    Dialog for exporting a terrain-adaptive sparse ground point cloud (single LAS/LAZ)
    for RealityCapture / SfM orthophoto backup over water and low-texture areas.
    """

    def __init__(
        self,
        tile_jobs: list,
        default_output_path: str,
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Sparse Ground (Adaptive Terrain / RealityCapture)")
        self.setMinimumWidth(520)

        self._tile_jobs = tile_jobs
        self._crs_epsg = crs_epsg
        self._crs_wkt = crs_wkt
        self._worker: Optional[_ExportSparseGroundWorker] = None
        self.export_result: Optional[dict] = None

        layout = QVBoxLayout(self)

        info = QLabel(
            f"Export a single merged LAS/LAZ from <b>{len(tile_jobs)} tile(s)</b> with "
            "<b>terrain-adaptive point density</b>: sparse on flat ground/water, dense on "
            "hills, mountains, and riverbanks — ideal as a RealityCapture / SfM backup surface."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Target point count & terrain emphasis
        param_grp = QGroupBox("Thinning & Target Point Count")
        form = QFormLayout(param_grp)

        self._target_spin = QSpinBox()
        self._target_spin.setRange(10_000, 200_000_000)
        self._target_spin.setSingleStep(500_000)
        self._target_spin.setValue(2_000_000)
        self._target_spin.setGroupSeparatorShown(True)
        self._target_spin.setSuffix(" pts")
        self._target_spin.setToolTip("Exact final point count in the exported LAS/LAZ file.")
        form.addRow("Target Final Point Count:", self._target_spin)

        self._emphasis_combo = QComboBox()
        self._emphasis_combo.addItem("Balanced Adaptive (sparse flat, dense hills/banks — Recommended)", 1.5)
        self._emphasis_combo.addItem("Strong Mountain & Breakline Emphasis (very sparse flat, very dense steep)", 3.0)
        self._emphasis_combo.addItem("Mild Adaptive", 0.75)
        self._emphasis_combo.addItem("Uniform Spatial Thinning (equal density everywhere)", 0.0)
        form.addRow("Terrain Adaptation:", self._emphasis_combo)
        layout.addWidget(param_grp)

        # Classes to include
        cls_grp = QGroupBox("ASPRS Classes to Include")
        cls_row = QHBoxLayout(cls_grp)
        self._chk_ground = QCheckBox("Ground (Class 2)")
        self._chk_ground.setChecked(True)
        self._chk_water = QCheckBox("Water Surface (Class 9)")
        self._chk_water.setChecked(True)
        self._chk_bathy = QCheckBox("Bathymetry / Bed (Class 40)")
        self._chk_bathy.setChecked(False)
        cls_row.addWidget(self._chk_ground)
        cls_row.addWidget(self._chk_water)
        cls_row.addWidget(self._chk_bathy)
        cls_row.addStretch()
        layout.addWidget(cls_grp)

        # Output file path
        out_grp = QGroupBox("Output File (RealityCapture Ready)")
        out_row = QHBoxLayout(out_grp)
        self._out_edit = QLabel(default_output_path)
        self._out_edit.setWordWrap(True)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._on_browse)
        out_row.addWidget(self._out_edit, 1)
        out_row.addWidget(browse_btn)
        layout.addWidget(out_grp)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self._status_label)

        self._button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._button_box.button(QDialogButtonBox.Ok).setText("Export Sparse Ground")
        self._button_box.accepted.connect(self._on_export)
        self._button_box.rejected.connect(self._on_cancel)
        layout.addWidget(self._button_box)

    def _on_browse(self) -> None:
        fn, _ = QFileDialog.getSaveFileName(
            self,
            "Save Sparse Ground LAS / LAZ",
            self._out_edit.text(),
            "LAS Point Cloud (*.las);;LAZ Compressed (*.laz);;All Files (*)",
        )
        if fn:
            self._out_edit.setText(fn)

    def _on_cancel(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._status_label.setText("Cancelling…")
            return
        self.reject()

    def _on_export(self) -> None:
        classes = []
        if self._chk_ground.isChecked():
            classes.append(2)
        if self._chk_water.isChecked():
            classes.append(9)
        if self._chk_bathy.isChecked():
            classes.append(40)
        if not classes:
            QMessageBox.warning(self, "No Classes", "Please select at least one ASPRS class.")
            return

        out_path = self._out_edit.text().strip()
        if not out_path:
            QMessageBox.warning(self, "No Output Path", "Please choose an output file path.")
            return

        self._target_spin.setEnabled(False)
        self._emphasis_combo.setEnabled(False)
        self._chk_ground.setEnabled(False)
        self._chk_water.setEnabled(False)
        self._chk_bathy.setEnabled(False)
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)

        self._worker = _ExportSparseGroundWorker(
            tile_jobs=self._tile_jobs,
            output_path=out_path,
            target_points=int(self._target_spin.value()),
            classes=tuple(classes),
            terrain_emphasis=float(self._emphasis_combo.currentData()),
            crs_epsg=self._crs_epsg,
            crs_wkt=self._crs_wkt,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, msg: str, pct: float) -> None:
        self._status_label.setText(msg)
        self._progress_bar.setValue(int(pct))

    def _on_finished(self, res: dict) -> None:
        self.export_result = res
        self._progress_bar.setValue(100)
        self._status_label.setText(f"Done — {res['point_count']:,} points exported.")
        QMessageBox.information(
            self,
            "Sparse Ground Export Complete",
            f"Exported {res['point_count']:,} terrain-adaptive ground points "
            f"(from {res['total_available']:,} available across {res['tiles_used']} tiles) to:\n\n"
            f"{res['output_path']}\n\n"
            "Ready to import into RealityCapture as a LiDAR backup surface.",
        )
        self.accept()

    def _on_error(self, msg: str) -> None:
        self._status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Sparse Ground Export Error", msg)
        self._target_spin.setEnabled(True)
        self._emphasis_combo.setEnabled(True)
        self._chk_ground.setEnabled(True)
        self._chk_water.setEnabled(True)
        self._chk_bathy.setEnabled(True)
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(True)
        self._progress_bar.setVisible(False)

