"""
LiDAR Workbench — Products & Feature Extraction Dialog.

Provides a unified interface (right before PointQC) to generate derived survey products:
  - Contour Lines (GeoJSON + DXF)
  - Breaklines (3D GeoJSON + DXF)
  - Volume Calculation (Cut / Fill / Net -> JSON + CSV)
  - Powerlines & Poles (3D Catenary GeoJSON + DXF + CSV)
  - Buildings & LODs (2D Footprints GeoJSON + LOD1 & LOD2 3D OBJ + CityJSON)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import products as prod_mod

logger = logging.getLogger("lidar_workbench.gui.products_dialog")


class _ProductsWorker(QThread):
    progress = Signal(str, float)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        tile_manager,
        tile_ids: List[str],
        out_dir: Path,
        tasks: Dict[str, dict],
        crs_epsg: Optional[int] = None,
        overlap_m: float = 0.0,
        tile_size_m: Optional[float] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._tm = tile_manager
        self._tile_ids = tile_ids
        self._out_dir = out_dir
        self._tasks = tasks
        self._crs_epsg = crs_epsg
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m) if tile_size_m is not None else None
        self._merge_geojson = bool(tasks.pop("_merge_geojson", True))

    def run(self):
        try:
            enabled = [(k, v) for k, v in self._tasks.items() if v.get("enabled")]
            if not enabled:
                self.failed.emit("Please enable at least one product to generate.")
                return

            results: Dict[str, Any] = {}
            n_tasks = len(enabled)

            for t_idx, (name, params) in enumerate(enabled):
                base_pct = (t_idx / n_tasks) * 100.0
                span_pct = 100.0 / n_tasks

                def _cb(msg, pct, bp=base_pct, sp=span_pct):
                    self.progress.emit(msg, bp + (pct / 100.0) * sp)

                if name == "contours":
                    results["contours"] = prod_mod.extract_contours_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        interval=params["interval"],
                        major_every=params["major_every"],
                        min_length=params["min_length"],
                        smooth_sigma=params["smooth_sigma"],
                        max_gap_m=params["max_gap_m"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        major_color=params["major_color"],
                        minor_color=params["minor_color"],
                        major_width_mm=params["major_width_mm"],
                        minor_width_mm=params["minor_width_mm"],
                        label_major=params["label_major"],
                        label_minor=params["label_minor"],
                        label_height_m=params["label_height_m"],
                        label_spacing_m=params["label_spacing_m"],
                        label_position=params.get("label_position", "above"),
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "breaklines":
                    results["breaklines"] = prod_mod.extract_breaklines_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        curvature_percentile=params["curvature_percentile"],
                        min_length=params["min_length"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "volume":
                    results["volume"] = prod_mod.calculate_volume_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        ref_z=params.get("ref_z"),
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        progress_callback=_cb,
                    )
                elif name == "powerlines":
                    results["powerlines"] = prod_mod.extract_powerlines_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        wire_cluster_eps=params["wire_eps"],
                        pole_cluster_eps=params["pole_eps"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "buildings":
                    results["buildings"] = prod_mod.extract_buildings_and_lods_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        cluster_eps=params["cluster_eps"],
                        min_area_m2=params["min_area"],
                        build_lod1=params["lod1"],
                        build_lod2=params["lod2"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "clearance":
                    results["clearance"] = prod_mod.extract_powerline_clearance_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        crit_dist_m=params["crit_dist"],
                        warn_dist_m=params["warn_dist"],
                        min_ground_clearance_m=params["min_ground"],
                        check_fall_in=params["check_fall_in"],
                        fall_in_corridor_m=params["fall_in_corridor"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "road_markings":
                    results["road_markings"] = prod_mod.extract_road_markings_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        threshold_sigma=params["threshold_sigma"],
                        min_boost_ratio=params["min_boost_ratio"],
                        min_area_m2=params["min_area"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "forestry":
                    results["forestry"] = prod_mod.extract_trees_chm_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        min_tree_height_m=params["min_height"],
                        min_crown_radius_m=params["min_crown_r"],
                        max_crown_radius_m=params["max_crown_r"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )
                elif name == "hydrology":
                    results["hydrology"] = prod_mod.extract_hydrology_tiled(
                        self._tm,
                        self._tile_ids,
                        self._out_dir,
                        resolution=params["resolution"],
                        min_catchment_m2=params["min_catchment"],
                        min_stream_length_m=params["min_length"],
                        generate_cross_sections=params["cross_sections"],
                        cross_section_spacing_m=params["xs_spacing"],
                        cross_section_width_m=params["xs_width"],
                        overlap_m=self._overlap_m,
                        tile_size_m=self._tile_size_m,
                        workers=params.get("workers", 0),
                        crs_epsg=self._crs_epsg,
                        progress_callback=_cb,
                    )

            # Optional streaming single-file GeoJSON (+ QGIS QML) per product for 1-click QGIS overview
            if self._merge_geojson:
                _merge_specs = {
                    "contours": ("contours", "*_contours.geojson", "all_contours"),
                    "breaklines": ("breaklines", "*_breaklines.geojson", "all_breaklines"),
                    "powerlines": ("powerlines", "*_powerlines.geojson", "all_powerlines"),
                    "buildings": ("buildings", "*_building_footprints.geojson", "all_building_footprints"),
                    "clearance": ("powerline_clearance", "*_clearance.geojson", "all_clearance"),
                    "road_markings": ("road_markings", "*_road_markings.geojson", "all_road_markings"),
                    "forestry": ("forestry", "*_trees.geojson", "all_trees"),
                    "hydrology": ("hydrology", "*_hydrology.geojson", "all_hydrology"),
                }
                for pname, res_dict in results.items():
                    spec = _merge_specs.get(pname)
                    if spec and isinstance(res_dict, dict):
                        sub, pat, stem = spec
                        merged_p = prod_mod.stream_merge_product_geojsons(
                            self._out_dir / sub, pat, stem, crs_epsg=self._crs_epsg
                        )
                        if merged_p is not None:
                            res_dict["merged_geojson"] = str(merged_p)

            self.progress.emit("All selected products generated.", 100.0)
            self.finished_ok.emit(results)
        except Exception as exc:
            logger.exception("Product generation failed")
            self.failed.emit(str(exc))


class ProductsDialog(QDialog):
    """Unified dialog for Contours, Breaklines, Volume Calculation, Powerlines, and Buildings/LODs."""

    products_generated = Signal(dict)  # emits results dict

    def __init__(
        self,
        tile_manager,
        tile_ids: List[str],
        output_dir: Path,
        crs_epsg: Optional[int] = None,
        overlap_m: float = 0.0,
        tile_size_m: Optional[float] = None,
        selected_tile_ids: Optional[List[str]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._tm = tile_manager
        self._tile_ids = list(tile_ids)
        self._selected_tile_ids = [t for t in (selected_tile_ids or []) if t in set(self._tile_ids)]
        self._out_dir = Path(output_dir)
        self._crs_epsg = crs_epsg
        self._overlap_m = float(overlap_m)
        self._tile_size_m = float(tile_size_m) if tile_size_m is not None else None
        self._worker: Optional[_ProductsWorker] = None
        self._cnt_major_color: str = "#D97706"
        self._cnt_minor_color: str = "#94A3B8"

        self.setWindowTitle("Products & Feature Extraction")
        self.setMinimumSize(780, 640)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        scope_row = QHBoxLayout()
        self._rad_all_tiles = QRadioButton(f"All Project Tiles ({len(self._tile_ids)})")
        self._rad_sel_tiles = QRadioButton(f"Selected Tiles Only ({len(self._selected_tile_ids)})")
        if len(self._selected_tile_ids) >= 2:
            self._rad_sel_tiles.setChecked(True)
        else:
            self._rad_all_tiles.setChecked(True)
        if not self._selected_tile_ids:
            self._rad_sel_tiles.setEnabled(False)
        scope_row.addWidget(QLabel("<b>Scope:</b>"))
        scope_row.addWidget(self._rad_all_tiles)
        scope_row.addWidget(self._rad_sel_tiles)
        scope_row.addStretch()
        scope_row.addWidget(QLabel(f"<b>Output:</b> <code>{self._out_dir}</code>"))
        layout.addLayout(scope_row)

        tabs = QTabWidget()
        tabs.addTab(self._build_contours_tab(), "Contours")
        tabs.addTab(self._build_breaklines_tab(), "Breaklines")
        tabs.addTab(self._build_volume_tab(), "Volume")
        tabs.addTab(self._build_powerlines_tab(), "Powerlines")
        tabs.addTab(self._build_clearance_tab(), "Clearance")
        tabs.addTab(self._build_buildings_tab(), "Buildings")
        tabs.addTab(self._build_road_markings_tab(), "Road Markings")
        tabs.addTab(self._build_forestry_tab(), "Forestry / CHM")
        tabs.addTab(self._build_hydrology_tab(), "Surface Runoff")
        layout.addWidget(tabs)

        # Progress & Log
        self._status_lbl = QLabel("Configure one or more products above and click Generate.")
        layout.addWidget(self._status_lbl)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        layout.addWidget(self._progress)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(120)
        layout.addWidget(self._log)

        btn_row = QHBoxLayout()
        self._chk_merge_gj = QCheckBox("Also write merged all_<product>.geojson (+ QGIS .qml) for 1-click overview")
        self._chk_merge_gj.setChecked(True)
        self._chk_merge_gj.setToolTip(
            "Streams per-tile GeoJSONs into one combined file per product (zero extra RAM) "
            "so you can drag a single pre-styled layer into QGIS."
        )
        btn_row.addWidget(self._chk_merge_gj)
        btn_row.addStretch()
        self._run_btn = QPushButton("▶ Generate Selected Products")
        self._run_btn.setStyleSheet("QPushButton { font-weight: bold; padding: 6px 14px; }")
        self._run_btn.clicked.connect(self._on_run)
        btn_row.addStretch()
        btn_row.addWidget(self._run_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _update_color_button(self, btn: QPushButton, hex_color: str) -> None:
        c = QColor(hex_color)
        lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        fg = "#000000" if lum > 140 else "#FFFFFF"
        btn.setText(hex_color.upper())
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {hex_color}; color: {fg}; "
            f"font-weight: bold; border: 1px solid #475569; padding: 3px 10px; border-radius: 3px; }}"
        )

    def _pick_contour_color(self, which: str) -> None:
        cur = self._cnt_major_color if which == "major" else self._cnt_minor_color
        picked = QColorDialog.getColor(QColor(cur), self, f"Select {which.title()} Contour Color")
        if picked.isValid():
            hx = picked.name()
            if which == "major":
                self._cnt_major_color = hx
                self._update_color_button(self._btn_cnt_major_col, hx)
            else:
                self._cnt_minor_color = hx
                self._update_color_button(self._btn_cnt_minor_col, hx)

    def _build_contours_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_contours = QCheckBox("Generate Tiled Contour Lines (GeoJSON + Styled DXF + QGIS QML → contours/)")
        self._chk_contours.setChecked(True)
        form.addRow(self._chk_contours)

        self._cnt_res = QDoubleSpinBox(); self._cnt_res.setRange(0.2, 10.0); self._cnt_res.setValue(1.0); self._cnt_res.setSuffix(" m")
        form.addRow("DTM Grid Resolution:", self._cnt_res)

        self._cnt_int = QDoubleSpinBox(); self._cnt_int.setRange(0.1, 50.0); self._cnt_int.setValue(1.0); self._cnt_int.setSuffix(" m")
        form.addRow("Contour Interval:", self._cnt_int)

        self._cnt_maj = QSpinBox(); self._cnt_maj.setRange(1, 20); self._cnt_maj.setValue(5)
        form.addRow("Major Contour Every N:", self._cnt_maj)

        self._cnt_minlen = QDoubleSpinBox(); self._cnt_minlen.setRange(0.5, 100.0); self._cnt_minlen.setValue(5.0); self._cnt_minlen.setSuffix(" m")
        form.addRow("Min Line Length:", self._cnt_minlen)

        self._cnt_smooth = QDoubleSpinBox(); self._cnt_smooth.setRange(0.0, 5.0); self._cnt_smooth.setValue(0.8); self._cnt_smooth.setSingleStep(0.2)
        form.addRow("Smoothing Sigma:", self._cnt_smooth)

        self._cnt_maxgap = QDoubleSpinBox(); self._cnt_maxgap.setRange(0.5, 50.0); self._cnt_maxgap.setValue(5.0); self._cnt_maxgap.setSuffix(" m")
        self._cnt_maxgap.setToolTip("Cells farther than this distance from real ground points are masked out (prevents contours outside data).")
        form.addRow("Max Data Gap Mask:", self._cnt_maxgap)

        # Colors (Major & Minor)
        col_row = QHBoxLayout()
        col_row.addWidget(QLabel("Major:"))
        self._btn_cnt_major_col = QPushButton()
        self._update_color_button(self._btn_cnt_major_col, self._cnt_major_color)
        self._btn_cnt_major_col.clicked.connect(lambda: self._pick_contour_color("major"))
        col_row.addWidget(self._btn_cnt_major_col)
        col_row.addSpacing(12)
        col_row.addWidget(QLabel("Minor:"))
        self._btn_cnt_minor_col = QPushButton()
        self._update_color_button(self._btn_cnt_minor_col, self._cnt_minor_color)
        self._btn_cnt_minor_col.clicked.connect(lambda: self._pick_contour_color("minor"))
        col_row.addWidget(self._btn_cnt_minor_col)
        col_row.addStretch()
        form.addRow("Line Colors:", col_row)

        # Line thicknesses (Major & Minor)
        lw_row = QHBoxLayout()
        lw_row.addWidget(QLabel("Major:"))
        self._cnt_maj_w = QDoubleSpinBox(); self._cnt_maj_w.setRange(0.10, 5.00); self._cnt_maj_w.setValue(0.60); self._cnt_maj_w.setSingleStep(0.05); self._cnt_maj_w.setSuffix(" mm")
        lw_row.addWidget(self._cnt_maj_w)
        lw_row.addSpacing(12)
        lw_row.addWidget(QLabel("Minor:"))
        self._cnt_min_w = QDoubleSpinBox(); self._cnt_min_w.setRange(0.05, 3.00); self._cnt_min_w.setValue(0.25); self._cnt_min_w.setSingleStep(0.05); self._cnt_min_w.setSuffix(" mm")
        lw_row.addWidget(self._cnt_min_w)
        lw_row.addStretch()
        form.addRow("Line Thickness:", lw_row)

        # Elevation Labels
        lbl_row = QHBoxLayout()
        self._cnt_lbl_maj = QCheckBox("Label Major")
        self._cnt_lbl_maj.setChecked(True)
        self._cnt_lbl_min = QCheckBox("Label Minor")
        self._cnt_lbl_min.setChecked(False)
        lbl_row.addWidget(self._cnt_lbl_maj)
        lbl_row.addSpacing(12)
        lbl_row.addWidget(self._cnt_lbl_min)
        lbl_row.addSpacing(12)
        lbl_row.addWidget(QLabel("Position:"))
        self._cnt_lbl_pos = QComboBox()
        self._cnt_lbl_pos.addItem("Above line", "above")
        self._cnt_lbl_pos.addItem("On line", "on")
        lbl_row.addWidget(self._cnt_lbl_pos)
        lbl_row.addStretch()
        form.addRow("Elevation Labels:", lbl_row)

        lparam_row = QHBoxLayout()
        lparam_row.addWidget(QLabel("Text Height:"))
        self._cnt_lbl_h = QDoubleSpinBox(); self._cnt_lbl_h.setRange(0.2, 20.0); self._cnt_lbl_h.setValue(1.5); self._cnt_lbl_h.setSingleStep(0.25); self._cnt_lbl_h.setSuffix(" m")
        lparam_row.addWidget(self._cnt_lbl_h)
        lparam_row.addSpacing(12)
        lparam_row.addWidget(QLabel("Spacing:"))
        self._cnt_lbl_sp = QDoubleSpinBox(); self._cnt_lbl_sp.setRange(10.0, 500.0); self._cnt_lbl_sp.setValue(50.0); self._cnt_lbl_sp.setSingleStep(10.0); self._cnt_lbl_sp.setSuffix(" m")
        lparam_row.addWidget(self._cnt_lbl_sp)
        lparam_row.addSpacing(12)
        lparam_row.addWidget(QLabel("Workers:"))
        self._cnt_workers = QSpinBox()
        self._cnt_workers.setRange(1, 16)
        self._cnt_workers.setValue(min(6, os.cpu_count() or 4))
        lparam_row.addWidget(self._cnt_workers)
        lparam_row.addStretch()
        form.addRow("DXF / Parallel:", lparam_row)

        return w

    def _build_breaklines_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_breaklines = QCheckBox("Generate Automated Breaklines (3D GeoJSON + DXF)")
        self._chk_breaklines.setChecked(False)
        form.addRow(self._chk_breaklines)

        self._brk_res = QDoubleSpinBox(); self._brk_res.setRange(0.2, 5.0); self._brk_res.setValue(0.5); self._brk_res.setSuffix(" m")
        form.addRow("DTM Grid Resolution:", self._brk_res)

        self._brk_pct = QDoubleSpinBox(); self._brk_pct.setRange(60.0, 99.5); self._brk_pct.setValue(90.0); self._brk_pct.setSuffix(" %")
        form.addRow("Hessian Ridge/Valley Percentile:", self._brk_pct)

        self._brk_minlen = QDoubleSpinBox(); self._brk_minlen.setRange(1.0, 100.0); self._brk_minlen.setValue(8.0); self._brk_minlen.setSuffix(" m")
        form.addRow("Min Breakline Length:", self._brk_minlen)
        return w

    def _build_volume_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_volume = QCheckBox("Calculate Cut / Fill Volume (JSON + CSV Report)")
        self._chk_volume.setChecked(False)
        form.addRow(self._chk_volume)

        self._vol_res = QDoubleSpinBox(); self._vol_res.setRange(0.1, 5.0); self._vol_res.setValue(0.5); self._vol_res.setSuffix(" m")
        form.addRow("Grid Resolution:", self._vol_res)

        self._vol_auto_plane = QCheckBox("Auto-fit base plane from boundary (stockpile mode)")
        self._vol_auto_plane.setChecked(True)
        form.addRow(self._vol_auto_plane)

        self._vol_ref_z = QDoubleSpinBox(); self._vol_ref_z.setRange(-1000.0, 10000.0); self._vol_ref_z.setValue(0.0); self._vol_ref_z.setDecimals(3); self._vol_ref_z.setSuffix(" m")
        self._vol_ref_z.setEnabled(False)
        self._vol_auto_plane.toggled.connect(lambda c: self._vol_ref_z.setEnabled(not c))
        form.addRow("Constant Reference Z:", self._vol_ref_z)
        return w

    def _build_powerlines_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_powerlines = QCheckBox("Extract Powerlines (Class 14 Catenaries) & Poles (Class 15)")
        self._chk_powerlines.setChecked(False)
        form.addRow(self._chk_powerlines)

        self._pw_wire_eps = QDoubleSpinBox(); self._pw_wire_eps.setRange(0.5, 15.0); self._pw_wire_eps.setValue(2.5); self._pw_wire_eps.setSuffix(" m")
        form.addRow("Wire Cluster Radius:", self._pw_wire_eps)

        self._pw_pole_eps = QDoubleSpinBox(); self._pw_pole_eps.setRange(0.5, 15.0); self._pw_pole_eps.setValue(3.0); self._pw_pole_eps.setSuffix(" m")
        form.addRow("Pole Cluster Radius:", self._pw_pole_eps)
        return w

    def _build_buildings_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_buildings = QCheckBox("Extract Building Footprints (Class 6) & 3D LOD Models")
        self._chk_buildings.setChecked(False)
        form.addRow(self._chk_buildings)

        self._bld_eps = QDoubleSpinBox(); self._bld_eps.setRange(0.5, 10.0); self._bld_eps.setValue(1.5); self._bld_eps.setSuffix(" m")
        form.addRow("Building Cluster Radius:", self._bld_eps)

        self._bld_area = QDoubleSpinBox(); self._bld_area.setRange(2.0, 500.0); self._bld_area.setValue(12.0); self._bld_area.setSuffix(" m²")
        form.addRow("Min Footprint Area:", self._bld_area)

        self._bld_lod1 = QCheckBox("Generate LOD1 Extruded 3D Mesh (OBJ + CityJSON)")
        self._bld_lod1.setChecked(True)
        form.addRow(self._bld_lod1)

        self._bld_lod2 = QCheckBox("Generate LOD2 Roof-Plane 3D Mesh (OBJ + CityJSON)")
        self._bld_lod2.setChecked(True)
        form.addRow(self._bld_lod2)
        return w

    def _build_clearance_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_clearance = QCheckBox("Powerline Clearance & Danger-Tree Analysis (GeoJSON + DXF + CSV → powerline_clearance/)")
        self._chk_clearance.setChecked(False)
        form.addRow(self._chk_clearance)

        self._clr_crit = QDoubleSpinBox(); self._clr_crit.setRange(0.5, 20.0); self._clr_crit.setValue(3.0); self._clr_crit.setSuffix(" m")
        form.addRow("Critical 3D Distance:", self._clr_crit)

        self._clr_warn = QDoubleSpinBox(); self._clr_warn.setRange(1.0, 30.0); self._clr_warn.setValue(5.0); self._clr_warn.setSuffix(" m")
        form.addRow("Warning 3D Distance:", self._clr_warn)

        self._clr_gnd = QDoubleSpinBox(); self._clr_gnd.setRange(1.0, 30.0); self._clr_gnd.setValue(6.0); self._clr_gnd.setSuffix(" m")
        form.addRow("Min Ground Clearance:", self._clr_gnd)

        self._clr_fallin = QCheckBox("Check Fall-In Danger Trees (tree height > horizontal distance to wire)")
        self._clr_fallin.setChecked(True)
        form.addRow(self._clr_fallin)

        self._clr_corr = QDoubleSpinBox(); self._clr_corr.setRange(5.0, 50.0); self._clr_corr.setValue(15.0); self._clr_corr.setSuffix(" m")
        form.addRow("Fall-In Corridor Half-Width:", self._clr_corr)
        return w

    def _build_road_markings_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_road_markings = QCheckBox("Extract Intensity Road Markings (GeoJSON + DXF + QML → road_markings/)")
        self._chk_road_markings.setChecked(False)
        form.addRow(self._chk_road_markings)

        self._rm_res = QDoubleSpinBox(); self._rm_res.setRange(0.05, 0.50); self._rm_res.setValue(0.10); self._rm_res.setSingleStep(0.05); self._rm_res.setSuffix(" m")
        form.addRow("Intensity Grid Resolution:", self._rm_res)

        self._rm_sigma = QDoubleSpinBox(); self._rm_sigma.setRange(1.0, 6.0); self._rm_sigma.setValue(1.8); self._rm_sigma.setSingleStep(0.2); self._rm_sigma.setSuffix(" σ")
        form.addRow("Local Contrast Threshold:", self._rm_sigma)

        self._rm_boost = QDoubleSpinBox(); self._rm_boost.setRange(1.05, 3.0); self._rm_boost.setValue(1.25); self._rm_boost.setSingleStep(0.05); self._rm_boost.setSuffix(" ×")
        form.addRow("Min Reflectance Boost:", self._rm_boost)

        self._rm_area = QDoubleSpinBox(); self._rm_area.setRange(0.03, 5.0); self._rm_area.setValue(0.12); self._rm_area.setSingleStep(0.05); self._rm_area.setSuffix(" m²")
        form.addRow("Min Marking Area:", self._rm_area)
        return w

    def _build_forestry_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_forestry = QCheckBox("Single-Tree Forestry Inventory / CHM (GeoJSON + DXF + CSV → forestry/)")
        self._chk_forestry.setChecked(False)
        form.addRow(self._chk_forestry)

        self._for_res = QDoubleSpinBox(); self._for_res.setRange(0.25, 2.0); self._for_res.setValue(0.5); self._for_res.setSingleStep(0.25); self._for_res.setSuffix(" m")
        form.addRow("CHM Resolution:", self._for_res)

        self._for_minh = QDoubleSpinBox(); self._for_minh.setRange(1.0, 20.0); self._for_minh.setValue(3.0); self._for_minh.setSuffix(" m")
        form.addRow("Min Tree Height:", self._for_minh)

        self._for_minr = QDoubleSpinBox(); self._for_minr.setRange(0.5, 6.0); self._for_minr.setValue(1.8); self._for_minr.setSingleStep(0.2); self._for_minr.setSuffix(" m")
        form.addRow("Min Crown Radius:", self._for_minr)

        self._for_maxr = QDoubleSpinBox(); self._for_maxr.setRange(2.0, 20.0); self._for_maxr.setValue(8.0); self._for_maxr.setSuffix(" m")
        form.addRow("Max Crown Radius:", self._for_maxr)
        return w

    def _build_hydrology_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._chk_hydrology = QCheckBox("Surface Runoff & Drainage: D8 Flow Paths & Cross-Sections (GeoJSON + DXF → hydrology/)")
        self._chk_hydrology.setChecked(False)
        form.addRow(self._chk_hydrology)

        self._hyd_res = QDoubleSpinBox(); self._hyd_res.setRange(0.5, 5.0); self._hyd_res.setValue(1.0); self._hyd_res.setSuffix(" m")
        form.addRow("DTM Resolution:", self._hyd_res)

        self._hyd_catch = QDoubleSpinBox(); self._hyd_catch.setRange(100.0, 500000.0); self._hyd_catch.setValue(2000.0); self._hyd_catch.setSingleStep(500.0); self._hyd_catch.setSuffix(" m²")
        form.addRow("Min Catchment Area:", self._hyd_catch)

        self._hyd_minlen = QDoubleSpinBox(); self._hyd_minlen.setRange(2.0, 200.0); self._hyd_minlen.setValue(10.0); self._hyd_minlen.setSuffix(" m")
        form.addRow("Min Stream Length:", self._hyd_minlen)

        self._hyd_xs = QCheckBox("Generate Perpendicular 3D River Cross-Sections (HEC-RAS ready)")
        self._hyd_xs.setChecked(True)
        form.addRow(self._hyd_xs)

        self._hyd_xs_sp = QDoubleSpinBox(); self._hyd_xs_sp.setRange(5.0, 200.0); self._hyd_xs_sp.setValue(25.0); self._hyd_xs_sp.setSuffix(" m")
        form.addRow("Cross-Section Spacing:", self._hyd_xs_sp)

        self._hyd_xs_w = QDoubleSpinBox(); self._hyd_xs_w.setRange(5.0, 200.0); self._hyd_xs_w.setValue(30.0); self._hyd_xs_w.setSuffix(" m")
        form.addRow("Cross-Section Width:", self._hyd_xs_w)
        return w

    def _on_run(self):
        tasks = {
            "contours": {
                "enabled": self._chk_contours.isChecked(),
                "resolution": self._cnt_res.value(),
                "interval": self._cnt_int.value(),
                "major_every": self._cnt_maj.value(),
                "min_length": self._cnt_minlen.value(),
                "smooth_sigma": self._cnt_smooth.value(),
                "max_gap_m": self._cnt_maxgap.value(),
                "major_color": self._cnt_major_color,
                "minor_color": self._cnt_minor_color,
                "major_width_mm": self._cnt_maj_w.value(),
                "minor_width_mm": self._cnt_min_w.value(),
                "label_major": self._cnt_lbl_maj.isChecked(),
                "label_minor": self._cnt_lbl_min.isChecked(),
                "label_height_m": self._cnt_lbl_h.value(),
                "label_spacing_m": self._cnt_lbl_sp.value(),
                "label_position": self._cnt_lbl_pos.currentData() or "above",
                "workers": self._cnt_workers.value(),
            },
            "breaklines": {
                "enabled": self._chk_breaklines.isChecked(),
                "resolution": self._brk_res.value(),
                "curvature_percentile": self._brk_pct.value(),
                "min_length": self._brk_minlen.value(),
                "workers": self._cnt_workers.value(),
            },
            "volume": {
                "enabled": self._chk_volume.isChecked(),
                "resolution": self._vol_res.value(),
                "ref_z": None if self._vol_auto_plane.isChecked() else self._vol_ref_z.value(),
            },
            "powerlines": {
                "enabled": self._chk_powerlines.isChecked(),
                "wire_eps": self._pw_wire_eps.value(),
                "pole_eps": self._pw_pole_eps.value(),
                "workers": self._cnt_workers.value(),
            },
            "buildings": {
                "enabled": self._chk_buildings.isChecked(),
                "cluster_eps": self._bld_eps.value(),
                "min_area": self._bld_area.value(),
                "lod1": self._bld_lod1.isChecked(),
                "lod2": self._bld_lod2.isChecked(),
                "workers": self._cnt_workers.value(),
            },
            "clearance": {
                "enabled": self._chk_clearance.isChecked(),
                "crit_dist": self._clr_crit.value(),
                "warn_dist": self._clr_warn.value(),
                "min_ground": self._clr_gnd.value(),
                "check_fall_in": self._clr_fallin.isChecked(),
                "fall_in_corridor": self._clr_corr.value(),
                "workers": self._cnt_workers.value(),
            },
            "road_markings": {
                "enabled": self._chk_road_markings.isChecked(),
                "resolution": self._rm_res.value(),
                "threshold_sigma": self._rm_sigma.value(),
                "min_boost_ratio": self._rm_boost.value(),
                "min_area": self._rm_area.value(),
                "workers": self._cnt_workers.value(),
            },
            "forestry": {
                "enabled": self._chk_forestry.isChecked(),
                "resolution": self._for_res.value(),
                "min_height": self._for_minh.value(),
                "min_crown_r": self._for_minr.value(),
                "max_crown_r": self._for_maxr.value(),
                "workers": self._cnt_workers.value(),
            },
            "hydrology": {
                "enabled": self._chk_hydrology.isChecked(),
                "resolution": self._hyd_res.value(),
                "min_catchment": self._hyd_catch.value(),
                "min_length": self._hyd_minlen.value(),
                "cross_sections": self._hyd_xs.isChecked(),
                "xs_spacing": self._hyd_xs_sp.value(),
                "xs_width": self._hyd_xs_w.value(),
                "workers": self._cnt_workers.value(),
            },
        }
        if not any(v["enabled"] for v in tasks.values()):
            QMessageBox.information(self, "No Products Selected", "Check at least one product tab to generate.")
            return

        tasks["_merge_geojson"] = self._chk_merge_gj.isChecked()

        target_ids = self._selected_tile_ids if (self._rad_sel_tiles.isChecked() and self._selected_tile_ids) else self._tile_ids
        self._run_btn.setEnabled(False)
        self._log.clear()
        self._worker = _ProductsWorker(
            self._tm,
            target_ids,
            self._out_dir,
            tasks,
            crs_epsg=self._crs_epsg,
            overlap_m=self._overlap_m,
            tile_size_m=self._tile_size_m,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, msg: str, pct: float):
        self._status_lbl.setText(msg)
        self._progress.setValue(int(pct))

    def _on_finished(self, results: dict):
        self._run_btn.setEnabled(True)
        lines = ["<b>Generation Complete:</b>"]
        for k, v in results.items():
            if k == "contours":
                lines.append(
                    f"• Contours: {v.get('count', 0)} lines across {v.get('tiles_exported', 0)} tile(s) "
                    f"→ <code>contours/</code>"
                )
            elif k == "breaklines":
                lines.append(
                    f"• Breaklines: {v.get('count', 0)} 3D lines across {v.get('tiles_exported', 0)} tile(s) → <code>breaklines/</code>"
                )
            elif k == "volume":
                lines.append(
                    f"• Volume ({v.get('tiles_processed', 0)} tiles): Cut={v.get('cut_volume_m3', 0):.2f} m³, "
                    f"Fill={v.get('fill_volume_m3', 0):.2f} m³, Net={v.get('net_volume_m3', 0):.2f} m³ → <code>volume/</code>"
                )
            elif k == "powerlines":
                lines.append(
                    f"• Powerlines: {v.get('spans', 0)} spans, {v.get('poles', 0)} poles across {v.get('tiles_exported', 0)} tile(s) → <code>powerlines/</code>"
                )
            elif k == "buildings":
                lines.append(
                    f"• Buildings: {v.get('count', 0)} footprints + LOD1/LOD2 across {v.get('tiles_exported', 0)} tile(s) → <code>buildings/</code>"
                )
            elif k == "clearance":
                lines.append(
                    f"• Powerline Clearance: {v.get('critical', 0)} critical, {v.get('warning', 0)} warning, "
                    f"{v.get('fall_in', 0)} fall-in, {v.get('low_ground', 0)} low-ground → <code>powerline_clearance/</code>"
                )
            elif k == "road_markings":
                lines.append(
                    f"• Road Markings: {v.get('count', 0)} markings across {v.get('tiles_exported', 0)} tile(s) → <code>road_markings/</code>"
                )
            elif k == "forestry":
                lines.append(
                    f"• Forestry / CHM: {v.get('count', 0)} trees across {v.get('tiles_exported', 0)} tile(s) → <code>forestry/</code>"
                )
            elif k == "hydrology":
                lines.append(
                    f"• Surface Runoff & Drainage: {v.get('streams', 0)} flow paths, {v.get('cross_sections', 0)} cross-sections "
                    f"across {v.get('tiles_exported', 0)} tile(s) → <code>hydrology/</code>"
                )
        lines.append(f"<br>Saved to: <code>{self._out_dir}</code>")
        self._log.setHtml("<br>".join(lines))
        self.products_generated.emit(results)

    def _on_failed(self, msg: str):
        self._run_btn.setEnabled(True)
        self._status_lbl.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Product Extraction Failed", msg)
