"""
LiDAR Workbench — Cloud Sync & Publish Dialog.
"""

from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import requests
import numpy as np

try:
    import pyproj
except ImportError:
    pyproj = None

try:
    import laspy
except ImportError:
    laspy = None

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from ..licensing import DEFAULT_SERVER_URL, get_license_manager
from ..project_manager import ProjectManager

try:
    from ..cloud_export import (
        build_3dtiles_per_tile,
        export_cog_raster,
        merge_and_export_cog,
        export_raster_pmtiles,
        export_vector_pmtiles,
        normalize_trees_wgs84_features,
        normalize_buildings_wgs84_features,
        normalize_powerlines_wgs84_features,
    )
except ImportError:
    from cloud_export import (
        build_3dtiles_per_tile,
        export_cog_raster,
        merge_and_export_cog,
        export_raster_pmtiles,
        export_vector_pmtiles,
        normalize_trees_wgs84_features,
        normalize_buildings_wgs84_features,
        normalize_powerlines_wgs84_features,
    )

try:
    from ..qgis_parser import (
        QgisProjectParser,
        read_vector_to_wgs84_geojson,
        export_ortho_to_web_image,
        get_raster_wgs84_bounds,
    )
except ImportError:
    try:
        from qgis_parser import (
            QgisProjectParser,
            read_vector_to_wgs84_geojson,
            export_ortho_to_web_image,
            get_raster_wgs84_bounds,
        )
    except ImportError:
        QgisProjectParser = None
        read_vector_to_wgs84_geojson = None
        export_ortho_to_web_image = None
        get_raster_wgs84_bounds = None

logger = logging.getLogger("lidar_workbench.gui.cloud_publish")


class CloudPublishDialog(QDialog):
    """Dialog allowing users to publish project deliverables and generate client share links."""

    def __init__(self, pm: ProjectManager, parent=None, selected_tile_ids: Optional[List[str]] = None):
        super().__init__(parent)
        self.setWindowTitle("Publish Deliverables to Cloud")
        self.setMinimumWidth(600)
        self._pm = pm
        self._lic = get_license_manager()
        self._selected_tile_ids = list(selected_tile_ids or [])
        self._share_url: Optional[str] = None
        self._radio_scope_selected: Optional[QRadioButton] = None
        self._radio_scope_all: Optional[QRadioButton] = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        if not self._pm.is_open:
            lbl = QLabel("No project currently open. Please open a project first.")
            layout.addWidget(lbl)
            return

        proj_meta = self._pm.metadata
        proj_name = proj_meta.get("name", "Untitled Project")

        # ── Project Info Group ─────────────────────────────────────────
        info_group = QGroupBox("Project Information")
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(QLabel(f"<b>Project Name:</b> {proj_name}"))

        all_tiles = self._pm.db.get_all_tiles() if self._pm.db else []
        tiles = [t for t in all_tiles if "_noise" not in t.get("id", "") and t.get("status") != "NOISE"]
        tiles_count = len(tiles)
        processed_count = sum(
            1 for t in tiles
            if t.get("status") in ("CLASSIFIED", "GROUND", "BATHY", "EDITED") or t.get("classified")
        )
        info_layout.addWidget(QLabel(f"<b>Project Tiles:</b> {processed_count} / {tiles_count} processed"))

        if self._selected_tile_ids:
            sel_set = set(self._selected_tile_ids)
            sel_tiles = [t for t in tiles if t.get("id") in sel_set]
            sel_processed = sum(
                1 for t in sel_tiles
                if t.get("status") in ("CLASSIFIED", "GROUND", "BATHY", "EDITED") or t.get("classified")
            )
            sel_lbl = QLabel(
                f"<b>Workspace Selection:</b> <span style='color: #0284c7; font-weight: bold;'>{len(self._selected_tile_ids)} of {tiles_count} tiles selected</span> ({sel_processed} processed)"
            )
            info_layout.addWidget(sel_lbl)

            scope_row = QHBoxLayout()
            scope_row.addWidget(QLabel("<b>Publish Scope:</b>"))
            self._radio_scope_selected = QRadioButton(f"Selected Tiles only ({len(self._selected_tile_ids)})")
            self._radio_scope_all = QRadioButton(f"All Project Tiles ({tiles_count})")
            self._radio_scope_selected.setChecked(True)
            scope_row.addWidget(self._radio_scope_selected)
            scope_row.addWidget(self._radio_scope_all)
            scope_row.addStretch()
            info_layout.addLayout(scope_row)

        layout.addWidget(info_group)

        # ── Publish Settings Group ────────────────────────────────────
        opts_group = QGroupBox("Cloud Publish Settings")
        opts_layout = QVBoxLayout(opts_group)

        server_layout = QHBoxLayout()
        server_layout.addWidget(QLabel("Server URL:"))
        self._server_input = QLineEdit(getattr(self._lic, "server_url", DEFAULT_SERVER_URL))
        server_layout.addWidget(self._server_input)
        opts_layout.addLayout(server_layout)

        self._chk_globe = QCheckBox("Generate & Upload 3D GIS Globe Preview (web_preview.bin)")
        self._chk_globe.setChecked(True)
        opts_layout.addWidget(self._chk_globe)

        self._chk_3dtiles = QCheckBox("Generate & Upload Full-Res OGC 3D Tiles Octree (3dtiles_pointcloud/)")
        self._chk_3dtiles.setChecked(True)
        opts_layout.addWidget(self._chk_3dtiles)

        self._chk_dtm = QCheckBox("Upload Exported DTM Rasters (from dtm/)")
        self._chk_dtm.setChecked(True)
        opts_layout.addWidget(self._chk_dtm)

        self._chk_dsm = QCheckBox("Upload Exported DSM Rasters (from dsm/)")
        self._chk_dsm.setChecked(True)
        opts_layout.addWidget(self._chk_dsm)

        self._chk_qc = QCheckBox("Upload Quality Control (QC) Summary & Accuracy Report")
        self._chk_qc.setChecked(True)
        opts_layout.addWidget(self._chk_qc)

        self._lic = get_license_manager()
        is_ent = (self._lic.plan in ("enterprise", "pro")) or getattr(self._lic, "is_admin", False)

        if is_ent:
            self._chk_las = QCheckBox("Upload Classified LAS / LAZ Deliverable (Full Resolution)")
            quota_text = f"Company Cloud Storage: {self._lic.plan.upper()} Tier ({self._lic.company_name or 'Enterprise'}) — Multi-VPS Storage Active."
            quota_color = "#10b981"
        else:
            self._chk_las = QCheckBox("Upload Classified LAS / LAZ Deliverable (Free Tier: < 500 MB)")
            quota_text = "Cloud Limit: Maximum 1.0 GB total per project deliverable for Free tier."
            quota_color = "#94a3b8"

        self._chk_las.setChecked(True)
        opts_layout.addWidget(self._chk_las)

        self._chk_public = QCheckBox("Enable Public Stakeholder Link (viewable by end clients)")
        self._chk_public.setChecked(True)
        opts_layout.addWidget(self._chk_public)

        quota_notice = QLabel(quota_text)
        quota_notice.setStyleSheet(f"color: {quota_color}; font-size: 11px; font-weight: 500;")
        opts_layout.addWidget(quota_notice)

        layout.addWidget(opts_group)

        # ── Derived Products & Feature Extraction (selectable) ───────
        prod_group = QGroupBox("Derived Products & Feature Extraction (exports/products/)")
        prod_layout = QVBoxLayout(prod_group)
        prod_dir = (self._pm.project_dir / "exports" / "products") if (self._pm and self._pm.project_dir) else None

        def _discover_prod_files(subdir: str, patterns: list[str]) -> list[Path]:
            if prod_dir is None or not prod_dir.is_dir():
                return []
            found: list[Path] = []
            sub = prod_dir / subdir
            for pat in patterns:
                if sub.is_dir():
                    found.extend(sorted(sub.glob(pat)))
                found.extend(sorted(prod_dir.glob(pat)))
            seen = set()
            uniq: list[Path] = []
            for p in found:
                if p.is_file() and str(p) not in seen:
                    seen.add(str(p))
                    uniq.append(p)
            return uniq

        def _make_prod_chk(label: str, subdir: str, patterns: list[str]) -> QCheckBox:
            found = _discover_prod_files(subdir, patterns)
            if len(found) > 4:
                suffix = f" ({len(found)} files in {subdir}/)"
            elif found:
                suffix = f" ({', '.join(p.name for p in found)})"
            else:
                suffix = " — not generated yet"
            chk = QCheckBox(f"{label}{suffix}")
            chk.setChecked(bool(found))
            chk.setEnabled(bool(found))
            prod_layout.addWidget(chk)
            return chk

        self._chk_prod_contours = _make_prod_chk("Contour Lines", "contours", ["*_contours.geojson", "*_contours.dxf", "*_contours.qml", "contours.geojson", "contours.dxf", "contours.qml"])
        self._chk_prod_breaklines = _make_prod_chk("Breaklines (3D)", "breaklines", ["*_breaklines.geojson", "*_breaklines.dxf", "breaklines.geojson", "breaklines.dxf"])
        self._chk_prod_footprints = _make_prod_chk("Building Footprints", "buildings", ["*_building_footprints.geojson", "building_footprints.geojson"])
        self._chk_prod_lods = _make_prod_chk("3D Buildings (LOD1 / LOD2)", "buildings", ["*_buildings_lod2.obj", "*_buildings_lod2.city.json", "*_buildings_lod1.obj", "*_buildings_lod1.city.json", "buildings_lod2.obj", "buildings_lod2.city.json", "buildings_lod1.obj", "buildings_lod1.city.json"])
        self._chk_prod_powerlines = _make_prod_chk("Powerlines & Poles (3D Catenary)", "powerlines", ["*_powerlines.geojson", "*_powerlines.dxf", "*_powerlines_report.csv", "powerlines.geojson", "powerlines.dxf", "powerlines_report.csv"])
        self._chk_prod_clearance = _make_prod_chk("Powerline Clearance & Danger Trees", "powerline_clearance", ["*_clearance.geojson", "*_clearance.dxf", "*_clearance_report.csv"])
        self._chk_prod_road_markings = _make_prod_chk("Intensity Road Markings", "road_markings", ["*_road_markings.geojson", "*_road_markings.dxf"])
        self._chk_prod_forestry = _make_prod_chk("Single-Tree Forestry / CHM", "forestry", ["*_trees.geojson", "*_trees.dxf", "*_trees_inventory.csv"])
        self._chk_prod_hydrology = _make_prod_chk("Surface Runoff & Drainage (Flow Paths & Cross-Sections)", "hydrology", ["*_hydrology.geojson", "*_hydrology.dxf"])
        self._chk_prod_volume = _make_prod_chk("Volume Calculation Report", "volume", ["volume_report.json", "volume_report.csv"])
        layout.addWidget(prod_group)

        # ── QGIS & External GIS Assets Group ─────────────────────────
        gis_group = QGroupBox("QGIS Project & External GIS Assets (Orthophoto & Vectors)")
        gis_layout = QVBoxLayout(gis_group)

        gis_desc = QLabel("Publish georeferenced orthophotos and vector files from disk or a QGIS project (.qgz / .qgs). QGIS styling (stroke colors, line widths, and fill opacities) is automatically converted for 3D web viewing.")
        gis_desc.setWordWrap(True)
        gis_desc.setStyleSheet("color: #94a3b8; font-size: 11px;")
        gis_layout.addWidget(gis_desc)

        # 1. QGIS Project file
        qgis_row = QHBoxLayout()
        qgis_row.addWidget(QLabel("QGIS Project:"))
        self._qgis_input = QLineEdit()
        self._qgis_input.setPlaceholderText("Select .qgz or .qgs project file (optional)...")
        qgis_row.addWidget(self._qgis_input)
        btn_qgis_browse = QPushButton("Browse...")
        btn_qgis_browse.clicked.connect(self._browse_qgis_project)
        btn_qgis_clear = QPushButton("Clear")
        btn_qgis_clear.clicked.connect(lambda: self._qgis_input.clear())
        qgis_row.addWidget(btn_qgis_browse)
        qgis_row.addWidget(btn_qgis_clear)
        gis_layout.addLayout(qgis_row)

        self._qgis_status_lbl = QLabel("")
        self._qgis_status_lbl.setStyleSheet("color: #10b981; font-size: 11px; font-weight: 500;")
        gis_layout.addWidget(self._qgis_status_lbl)

        # 2. Orthophoto Raster file/dir
        ortho_row = QHBoxLayout()
        ortho_row.addWidget(QLabel("Orthophoto:"))
        self._ortho_input = QLineEdit()
        self._ortho_input.setPlaceholderText("GeoTIFF .tif file or directory with orthophotos...")
        ortho_row.addWidget(self._ortho_input)
        btn_ortho_file = QPushButton("Browse File...")
        btn_ortho_file.clicked.connect(self._browse_ortho_file)
        btn_ortho_dir = QPushButton("Browse Dir...")
        btn_ortho_dir.clicked.connect(self._browse_ortho_dir)
        btn_ortho_clear = QPushButton("Clear")
        btn_ortho_clear.clicked.connect(lambda: self._ortho_input.clear())
        ortho_row.addWidget(btn_ortho_file)
        ortho_row.addWidget(btn_ortho_dir)
        ortho_row.addWidget(btn_ortho_clear)
        gis_layout.addLayout(ortho_row)

        # 3. Vector Layers file/dir
        vector_row = QHBoxLayout()
        vector_row.addWidget(QLabel("Vector Layers:"))
        self._vector_input = QLineEdit()
        self._vector_input.setPlaceholderText("Shapefile (.shp), GeoJSON (.geojson), or directory...")
        vector_row.addWidget(self._vector_input)
        btn_vector_file = QPushButton("Browse File...")
        btn_vector_file.clicked.connect(self._browse_vector_file)
        btn_vector_dir = QPushButton("Browse Dir...")
        btn_vector_dir.clicked.connect(self._browse_vector_dir)
        btn_vector_clear = QPushButton("Clear")
        btn_vector_clear.clicked.connect(lambda: self._vector_input.clear())
        vector_row.addWidget(btn_vector_file)
        vector_row.addWidget(btn_vector_dir)
        vector_row.addWidget(btn_vector_clear)
        gis_layout.addLayout(vector_row)

        layout.addWidget(gis_group)

        # ── Progress & Status ─────────────────────────────────────────
        self._prog_bar = QProgressBar()
        self._prog_bar.setRange(0, 100)
        self._prog_bar.setValue(0)
        self._prog_bar.setVisible(False)
        layout.addWidget(self._prog_bar)

        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet("color: #38bdf8; font-weight: 500;")
        layout.addWidget(self._status_lbl)

        # ── Result Share Link Box ─────────────────────────────────────
        self._result_group = QGroupBox("Client Share Link")
        self._result_group.setVisible(False)
        res_layout = QVBoxLayout(self._result_group)
        
        self._link_input = QLineEdit()
        self._link_input.setReadOnly(True)
        res_layout.addWidget(self._link_input)

        link_btns = QHBoxLayout()
        copy_btn = QPushButton("Copy Link")
        copy_btn.clicked.connect(self._copy_link)
        open_btn = QPushButton("Launch 3D GIS Globe")
        open_btn.clicked.connect(self._open_in_browser)
        link_btns.addWidget(copy_btn)
        link_btns.addWidget(open_btn)
        res_layout.addLayout(link_btns)
        layout.addWidget(self._result_group)

        # ── Bottom Action Buttons ─────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self._publish_btn = QPushButton("Publish Deliverables to Cloud")
        self._publish_btn.setStyleSheet("font-weight: bold; padding: 6px 16px;")
        self._publish_btn.clicked.connect(self._on_publish)
        btn_layout.addWidget(self._publish_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

    def _browse_qgis_project(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Select QGIS Project File",
            str(self._pm.project_dir or Path.home()),
            "QGIS Projects (*.qgz *.qgs);;All Files (*)",
        )
        if f:
            self._qgis_input.setText(f)
            self._inspect_qgis_project(f)

    def _inspect_qgis_project(self, project_path: str):
        if not QgisProjectParser:
            return
        try:
            parser = QgisProjectParser(project_path)
            parser.parse()
            raster_count = len(parser.raster_layers)
            vector_count = len(parser.vector_layers)
            self._qgis_status_lbl.setText(
                f"Found {raster_count} raster orthophoto(s) and {vector_count} vector layer(s) with QGIS symbology."
            )
            if raster_count > 0 and not self._ortho_input.text():
                self._ortho_input.setText(parser.raster_layers[0]["path"])
            if vector_count > 0 and not self._vector_input.text():
                self._vector_input.setText(parser.vector_layers[0]["path"])
        except Exception as e:
            logger.warning("Could not parse QGIS project: %s", e)
            self._qgis_status_lbl.setText(f"Notice: {e}")

    def _browse_ortho_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Select Orthophoto GeoTIFF",
            str(self._pm.project_dir or Path.home()),
            "GeoTIFF Rasters (*.tif *.tiff);;All Files (*)",
        )
        if f:
            self._ortho_input.setText(f)

    def _browse_ortho_dir(self):
        d = QFileDialog.getExistingDirectory(
            self,
            "Select Orthophoto Directory",
            str(self._pm.project_dir or Path.home()),
        )
        if d:
            self._ortho_input.setText(d)

    def _browse_vector_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Select Vector File (Shapefile / GeoJSON)",
            str(self._pm.project_dir or Path.home()),
            "Vector Files (*.shp *.geojson *.json);;All Files (*)",
        )
        if f:
            self._vector_input.setText(f)

    def _browse_vector_dir(self):
        d = QFileDialog.getExistingDirectory(
            self,
            "Select Vector Directory",
            str(self._pm.project_dir or Path.home()),
        )
        if d:
            self._vector_input.setText(d)

    def _copy_link(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(self._link_input.text())
        QMessageBox.information(self, "Copied", "Client share link copied to clipboard.")

    def _open_in_browser(self):
        if self._share_url:
            QDesktopServices.openUrl(QUrl(self._share_url))

    def _resolve_tile_path(self, tile: dict) -> Optional[Path]:
        """Resolve the LAS file path for a tile dictionary, guaranteeing it is an existing file."""
        candidates = []
        fn = tile.get("filename") or tile.get("file_path") or ""
        tid = tile.get("id") or ""

        if fn:
            p = Path(fn)
            if p.is_file():
                return p.resolve()
            candidates.append(p)

        if tid:
            candidates.append(Path(f"{tid}.las"))
            candidates.append(Path(f"{tid}.laz"))
            candidates.append(Path("ground") / f"{tid}_ground.las")
            candidates.append(Path("bathy") / f"{tid}_bathy.las")

        tiles_dir = getattr(self._pm, "tiles_dir", None)
        if tiles_dir:
            for c in candidates:
                cand = tiles_dir / c
                if cand.is_file():
                    return cand.resolve()

        proj_dir = getattr(self._pm, "project_dir", None)
        if proj_dir:
            for c in candidates:
                cand = proj_dir / c
                if cand.is_file():
                    return cand.resolve()
                cand = proj_dir / "tiles" / c
                if cand.is_file():
                    return cand.resolve()

        return None

    def _resolve_exported_tile_path(self, tile: dict) -> Optional[Path]:
        """Prefer already-exported non-overlapping LAS/LAZ tile from exports/ if present."""
        tid = tile.get("id", "")
        proj_dir = getattr(self._pm, "project_dir", None)
        if not tid or not proj_dir:
            return None
        exp_root = proj_dir / "exports"
        if not exp_root.is_dir():
            return None
        for sub in (exp_root / "las", exp_root / "laz", exp_root / "tiles", exp_root):
            if not sub.is_dir():
                continue
            for ext in (".laz", ".las"):
                cand = sub / f"{tid}{ext}"
                if cand.is_file():
                    return cand.resolve()
        return None

    def _compute_tile_core_bboxes(self, tiles: List[dict]) -> dict[str, tuple[float, float, float, float]]:
        """Compute non-overlapping core bboxes for project tiles when overlap_m > 0."""
        proj_meta = getattr(self._pm, "metadata", {}) or {}
        overlap_m = float(proj_meta.get("overlap_m", 0.0) or 0.0)
        tile_size_m = float(proj_meta.get("tile_size_m", 0.0) or 0.0) or None
        if overlap_m <= 0.0 or not tiles:
            return {}
        try:
            from ..export_manager import compute_core_bbox
        except Exception:
            return {}
        raw_boxes = {}
        for t in tiles:
            tid = t.get("id")
            if tid and all(k in t and t[k] is not None for k in ("min_x", "min_y", "max_x", "max_y")):
                raw_boxes[tid] = (float(t["min_x"]), float(t["min_y"]), float(t["max_x"]), float(t["max_y"]))
        if not raw_boxes:
            return {}
        gb = (
            min(b[0] for b in raw_boxes.values()),
            min(b[1] for b in raw_boxes.values()),
            max(b[2] for b in raw_boxes.values()),
            max(b[3] for b in raw_boxes.values()),
        )
        return {
            tid: compute_core_bbox(rb, gb, overlap_m, tile_size_m=tile_size_m)
            for tid, rb in raw_boxes.items()
        }

    def _get_target_tiles(self) -> List[dict]:
        all_tiles = self._pm.db.get_all_tiles() if self._pm.db else []
        tiles = [t for t in all_tiles if "_noise" not in t.get("id", "") and t.get("status") != "NOISE"]
        if self._radio_scope_selected and self._radio_scope_selected.isChecked() and self._selected_tile_ids:
            sel_set = set(self._selected_tile_ids)
            filtered = [t for t in tiles if t.get("id") in sel_set]
            if filtered:
                return filtered
        return tiles

    def _generate_web_pointcloud_preview(self, tiles: Optional[List[dict]] = None) -> tuple[bytes, dict]:
        """
        Sample points evenly across ALL project tiles in parallel, clip overlap seams,
        convert coordinates to WGS84, and pack into binary float32 (~1.2M pts max).
        """
        if tiles is None:
            tiles = self._get_target_tiles()
        if not tiles or laspy is None:
            return b"", {}

        from concurrent.futures import ThreadPoolExecutor

        proj_meta = self._pm.metadata or {}
        crs_str = (
            f"EPSG:{proj_meta['crs_epsg']}"
            if proj_meta.get("crs_epsg")
            else proj_meta.get("crs", "EPSG:32633")
        )
        core_bboxes = self._compute_tile_core_bboxes(tiles)
        # Target ~1.2M points spread evenly across ALL tiles (not just first 25!)
        points_per_tile = max(300, min(25_000, 1_200_000 // max(1, len(tiles))))

        def _sample_one_tile(t: dict):
            fpath = self._resolve_tile_path(t)
            if not fpath or not fpath.is_file():
                return None
            try:
                with open(fpath, "rb", buffering=4 * 1024 * 1024) as fin:
                    with laspy.open(fin) as reader:
                        las = reader.read()
                n = len(las.x)
                if n == 0:
                    return None
                step = max(1, n // points_per_tile)
                xs = np.asarray(las.x[::step], dtype=np.float64)
                ys = np.asarray(las.y[::step], dtype=np.float64)
                zs = np.asarray(las.z[::step], dtype=np.float32)
                clss = np.asarray(las.classification[::step], dtype=np.float32)
                ints = (
                    np.asarray(las.intensity[::step], dtype=np.float32)
                    if hasattr(las, "intensity")
                    else np.zeros_like(zs)
                )
                cb = core_bboxes.get(t.get("id", ""))
                if cb is not None and len(xs) > 0:
                    m = (xs >= cb[0]) & (xs <= cb[2]) & (ys >= cb[1]) & (ys <= cb[3])
                    if not np.any(m):
                        return None
                    xs, ys, zs, clss, ints = xs[m], ys[m], zs[m], clss[m], ints[m]
                if pyproj:
                    tr = pyproj.Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)
                    lons, lats = tr.transform(xs, ys)
                else:
                    lons, lats = xs, ys
                return (
                    np.asarray(lons, dtype=np.float32),
                    np.asarray(lats, dtype=np.float32),
                    zs, clss, ints,
                )
            except Exception as e:
                logger.warning("Error reading tile for web preview %s: %s", fpath, e)
                return None

        all_lons, all_lats, all_alts, all_clss, all_ints = [], [], [], [], []
        n_workers = min(6, max(1, len(tiles)))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_sample_one_tile, tiles):
                if res is not None:
                    all_lons.append(res[0])
                    all_lats.append(res[1])
                    all_alts.append(res[2])
                    all_clss.append(res[3])
                    all_ints.append(res[4])

        if not all_lons:
            return b"", {}

        lons = np.concatenate(all_lons).astype(np.float32)
        lats = np.concatenate(all_lats).astype(np.float32)
        alts = np.concatenate(all_alts).astype(np.float32)
        clss = np.concatenate(all_clss).astype(np.float32)
        ints = np.concatenate(all_ints).astype(np.float32)

        stats = {
            "center_lon": float(np.mean(lons)),
            "center_lat": float(np.mean(lats)),
            "min_alt": float(np.min(alts)),
            "max_alt": float(np.max(alts)),
            "point_count": int(len(lons)),
        }

        # Pack: [lon, lat, alt, cls, intensity] as 5 x Float32 (20 bytes per point)
        packed = np.column_stack([lons, lats, alts, clss, ints]).tobytes()
        return packed, stats

    def _on_publish(self):
        server_url = self._server_input.text().strip().rstrip("/")
        if not server_url:
            QMessageBox.warning(self, "Invalid URL", "Please enter a valid server URL.")
            return

        self._publish_btn.setEnabled(False)
        self._prog_bar.setVisible(True)
        self._prog_bar.setValue(10)
        self._status_lbl.setText("Generating 3D GIS Globe point cloud preview...")
        QApplication.processEvents()

        proj_meta = self._pm.metadata
        proj_name = proj_meta.get("name", "Untitled Project")
        tiles = self._get_target_tiles()
        total_tiles = len(tiles)
        processed_tiles = sum(
            1 for t in tiles
            if t.get("status") in ("CLASSIFIED", "GROUND", "BATHY", "EDITED") or t.get("classified")
        )

        # 1. Generate Evenly-Sampled Web Point Cloud Preview (~750k-1M pts across all tiles)
        preview_bytes, geo_stats = b"", {}
        if self._chk_globe.isChecked():
            preview_bytes, geo_stats = self._generate_web_pointcloud_preview(tiles)

        # 1b. Generate Full-Resolution Per-Tile OGC 3D Tiles Octree (3dtiles_pointcloud/)
        tiles3d_files: list[Path] = []
        src_crs_str = (
            f"EPSG:{proj_meta['crs_epsg']}"
            if proj_meta.get("crs_epsg")
            else proj_meta.get("crs", "EPSG:32633")
        )
        cloud_web_dir = (self._pm.project_dir / "exports" / "cloud_web") if (self._pm and self._pm.project_dir) else None
        if self._chk_3dtiles.isChecked() and tiles and cloud_web_dir is not None and laspy is not None:
            core_bboxes_3dt = self._compute_tile_core_bboxes(tiles)
            tile_specs_3dt = []
            seen_3dt = set()
            for t in tiles:
                tid = t.get("id", "")
                exp_p = self._resolve_exported_tile_path(t)
                if exp_p and str(exp_p) not in seen_3dt:
                    seen_3dt.add(str(exp_p))
                    tile_specs_3dt.append((tid, exp_p, None))
                else:
                    raw_p = self._resolve_tile_path(t)
                    if raw_p and raw_p.is_file() and str(raw_p) not in seen_3dt:
                        seen_3dt.add(str(raw_p))
                        tile_specs_3dt.append((tid, raw_p, core_bboxes_3dt.get(tid)))
            if tile_specs_3dt:
                def _on_3dt_prog(i: int, tot: int, msg: str):
                    self._status_lbl.setText(msg)
                    self._prog_bar.setValue(10 + int((i / max(1, tot)) * 12))
                    QApplication.processEvents()
                res_3dt = build_3dtiles_per_tile(
                    tile_specs=tile_specs_3dt,
                    out_dir=cloud_web_dir / "3dtiles_pointcloud",
                    crs_str=src_crs_str,
                    max_pts_per_node=45_000,
                    max_depth=8,
                    root_overview_points=250_000,
                    progress_cb=_on_3dt_prog,
                )
                if res_3dt.get("success"):
                    tiles3d_files = list(res_3dt.get("files") or [])
                    geo_stats["tiles3d_nodes"] = res_3dt.get("nodes", 0)
                    geo_stats["tiles3d_points"] = res_3dt.get("points", 0)

        # 2. Inspect QGIS Project & External GIS Layers
        qgis_parser = None
        qgis_path_str = self._qgis_input.text().strip()
        if qgis_path_str and os.path.isfile(qgis_path_str) and QgisProjectParser:
            try:
                qgis_parser = QgisProjectParser(qgis_path_str)
                qgis_parser.parse()
            except Exception as e:
                logger.warning("Error parsing QGIS project: %s", e)

        # 2a. Resolve Orthophoto Raster
        ortho_file = None
        ortho_path_str = self._ortho_input.text().strip()
        if ortho_path_str:
            op = Path(ortho_path_str)
            if op.is_file():
                ortho_file = op
            elif op.is_dir():
                for ext in ("*.tif", "*.tiff", "*.png", "*.jpg", "*.webp"):
                    matches = list(op.glob(ext))
                    if matches:
                        ortho_file = matches[0]
                        break
        elif qgis_parser and qgis_parser.raster_layers:
            ortho_file = Path(qgis_parser.raster_layers[0]["path"])

        ortho_webp_bytes = b""
        if ortho_file and ortho_file.exists():
            self._status_lbl.setText(f"Processing orthophoto raster: {ortho_file.name}...")
            QApplication.processEvents()
            if export_ortho_to_web_image:
                ortho_webp_bytes, ortho_bounds = export_ortho_to_web_image(ortho_file)
                if ortho_bounds:
                    geo_stats["ortho_bounds"] = ortho_bounds
                    if not geo_stats.get("center_lon") or geo_stats.get("center_lon") == 0:
                        geo_stats["center_lon"] = round((ortho_bounds[0] + ortho_bounds[2]) / 2.0, 7)
                        geo_stats["center_lat"] = round((ortho_bounds[1] + ortho_bounds[3]) / 2.0, 7)
            elif get_raster_wgs84_bounds:
                ortho_bounds = get_raster_wgs84_bounds(ortho_file)
                if ortho_bounds:
                    geo_stats["ortho_bounds"] = ortho_bounds

        # 2b. Resolve Vector Layers (preserving exact QGIS symbology)
        all_vector_features = []
        if qgis_parser and qgis_parser.vector_layers and read_vector_to_wgs84_geojson:
            for vl in qgis_parser.vector_layers:
                try:
                    fc = read_vector_to_wgs84_geojson(
                        vl["path"],
                        source_crs=vl.get("crs", qgis_parser.crs),
                        style=vl.get("style"),
                        layer_name=vl.get("name"),
                    )
                    all_vector_features.extend(fc.get("features", []))
                except Exception as e:
                    logger.warning("Error reading QGIS vector %s: %s", vl.get("name"), e)

        vec_path_str = self._vector_input.text().strip()
        if vec_path_str and read_vector_to_wgs84_geojson:
            vp = Path(vec_path_str)
            vfiles = []
            if vp.is_file():
                vfiles.append(vp)
            elif vp.is_dir():
                for ext in ("*.shp", "*.geojson", "*.json"):
                    vfiles.extend(vp.glob(ext))
            for vf in vfiles:
                try:
                    fc = read_vector_to_wgs84_geojson(vf, source_crs=proj_meta.get("crs", "EPSG:4326"))
                    all_vector_features.extend(fc.get("features", []))
                except Exception as e:
                    logger.warning("Error reading standalone vector file %s: %s", vf, e)

        # 2c. Prepare individual WGS84 GeoJSON + Vector PMTiles web-viewer layers for each checked product
        # (preferring merged all_*.geojson when present so features are never duplicated, normalizing
        # 3D schemas for trees.geojson / buildings.geojson / powerlines.geojson, and exporting .pmtiles
        # for dense vector layers so millions of features stream at 60 FPS via HTTP Range requests!)
        prod_dir = (self._pm.project_dir / "exports" / "products") if (self._pm and self._pm.project_dir) else None
        per_product_wgs84_layers: list[tuple[str, bytes]] = []
        pmtiles_exports: list[tuple[str, Path]] = []
        if prod_dir and prod_dir.is_dir() and read_vector_to_wgs84_geojson:
            _prod_vec_specs = [
                (self._chk_prod_contours, "contours", "all_contours.geojson", ["*_contours.geojson", "contours.geojson"], "contours.geojson", "Contours", {"stroke": "#d97706", "stroke-width": 1.5}, "contours.pmtiles", None),
                (self._chk_prod_breaklines, "breaklines", "all_breaklines.geojson", ["*_breaklines.geojson", "breaklines.geojson"], "breaklines.geojson", "Breaklines", {"stroke": "#ec4899", "stroke-width": 2.2}, "breaklines.pmtiles", None),
                (self._chk_prod_footprints, "buildings", "all_building_footprints.geojson", ["*_building_footprints.geojson", "building_footprints.geojson"], "buildings.geojson", "Buildings", {"stroke": "#ef4444", "fill": "#ef4444", "fill-opacity": 0.35}, None, "buildings"),
                (self._chk_prod_powerlines, "powerlines", "all_powerlines.geojson", ["*_powerlines.geojson", "powerlines.geojson"], "powerlines.geojson", "Powerlines", {"stroke": "#facc15", "stroke-width": 2.5}, "powerlines.pmtiles", "powerlines"),
                (self._chk_prod_clearance, "powerline_clearance", "all_clearance.geojson", ["*_clearance.geojson"], "powerline_clearance.geojson", "Powerline Clearance", {"stroke": "#ef4444", "stroke-width": 2.5}, None, None),
                (self._chk_prod_road_markings, "road_markings", "all_road_markings.geojson", ["*_road_markings.geojson"], "road_markings.geojson", "Road Markings", {"stroke": "#ffffff", "fill": "#ffffff", "fill-opacity": 0.7}, "road_markings.pmtiles", None),
                (self._chk_prod_forestry, "forestry", "all_trees.geojson", ["*_trees.geojson"], "trees.geojson", "Forestry Trees", {"stroke": "#16a34a", "fill": "#22c55e", "fill-opacity": 0.35}, None, "trees"),
                (self._chk_prod_hydrology, "hydrology", "all_hydrology.geojson", ["*_hydrology.geojson"], "surface_runoff.geojson", "Surface Runoff & Drainage", {"stroke": "#0ea5e9", "stroke-width": 2.0}, "hydrology.pmtiles", None),
            ]
            for chk, subdir, merged_name, pats, out_fname, lname, style, pm_fname, norm_kind in _prod_vec_specs:
                if not chk.isChecked():
                    continue
                sub = prod_dir / subdir
                merged_fp = sub / merged_name if sub.is_dir() else None
                if merged_fp and merged_fp.is_file():
                    fps = [merged_fp]
                else:
                    fps = []
                    for pat in pats:
                        if sub.is_dir():
                            fps.extend(sorted(p for p in sub.glob(pat) if not p.name.startswith("all_")))
                        fps.extend(sorted(p for p in prod_dir.glob(pat) if not p.name.startswith("all_")))
                prod_feats = []
                seen_fp = set()
                for fp in fps:
                    if not fp.is_file() or str(fp) in seen_fp:
                        continue
                    seen_fp.add(str(fp))
                    try:
                        fc = read_vector_to_wgs84_geojson(fp, source_crs=src_crs_str, style=style, layer_name=lname)
                        prod_feats.extend(fc.get("features", []))
                    except Exception as e:
                        logger.warning("Error reading product vector %s: %s", fp.name, e)
                if not prod_feats:
                    continue
                if norm_kind == "trees":
                    prod_feats = normalize_trees_wgs84_features(prod_feats)
                elif norm_kind == "buildings":
                    prod_feats = normalize_buildings_wgs84_features(prod_feats)
                elif norm_kind == "powerlines":
                    prod_feats = normalize_powerlines_wgs84_features(prod_feats)
                if prod_feats:
                    fc_bytes = json.dumps(
                        {"type": "FeatureCollection", "features": prod_feats},
                        separators=(",", ":"),
                    ).encode("utf-8")
                    per_product_wgs84_layers.append((out_fname, fc_bytes))
                    if pm_fname and cloud_web_dir is not None:
                        self._status_lbl.setText(f"Building vector PMTiles: {pm_fname}...")
                        QApplication.processEvents()
                        pm_path = export_vector_pmtiles(
                            prod_feats,
                            cloud_web_dir / "pmtiles" / pm_fname,
                            layer_name=Path(pm_fname).stem,
                            min_zoom=10,
                            max_zoom=16,
                        )
                        if pm_path and pm_path.is_file():
                            pmtiles_exports.append((pm_fname, pm_path))

        vectors_geojson_bytes = b""
        if all_vector_features:
            combined_geojson = {
                "type": "FeatureCollection",
                "features": all_vector_features,
            }
            vectors_geojson_bytes = json.dumps(combined_geojson, separators=(",", ":")).encode("utf-8")

        # 3. Build QC & metadata summary
        total_pts = sum(t.get("point_count", 0) for t in tiles)
        qc_summary = {
            "total_points": total_pts,
            "tiles_count": total_tiles,
            "classified_tiles": processed_tiles,
            "coordinate_system": proj_meta.get("crs", "Local / Unspecified"),
        }
        qc_summary.update(geo_stats)

        # 4. Register metadata with server
        self._prog_bar.setValue(25)
        self._status_lbl.setText("Registering project with cloud server...")
        QApplication.processEvents()

        publish_url = f"{server_url}/api/v1/projects/publish"
        form_data = {
            "project_name": proj_name,
            "description": f"Survey deliverable with {processed_tiles}/{total_tiles} tiles processed.",
            "total_tiles": total_tiles,
            "processed_tiles": processed_tiles,
            "status": "completed" if processed_tiles >= total_tiles and total_tiles > 0 else "processing",
            "qc_summary_json": json.dumps(qc_summary),
            "make_public": self._chk_public.isChecked(),
            "user_email": self._lic.user_email or "",
        }

        headers = {}
        if self._lic.access_token:
            headers["Authorization"] = f"Bearer {self._lic.access_token}"

        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from requests.adapters import HTTPAdapter
            import time

            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)

            resp = sess.post(publish_url, data=form_data, headers=headers, timeout=20)
            resp.raise_for_status()
            res_body = resp.json()

            project_id = res_body.get("project_id")
            share_url_path = res_body.get("share_url", "")
            full_share_url = f"{server_url}{share_url_path}"
            self._share_url = full_share_url

            # 5. Upload Assets & Deliverables (supports Multi-VPS storage allocation)
            upload_url = res_body.get("upload_url") or f"/api/v1/projects/{project_id}/upload-asset"
            if not upload_url.startswith("http"):
                upload_url = f"{server_url}{upload_url}"

            # Build list of (label, asset_type, filename, payload_or_path, mime_type, timeout_s, critical)
            upload_tasks = []
            if preview_bytes:
                upload_tasks.append(("3D GIS Globe preview", "pointcloud", "web_preview.bin", preview_bytes, "application/octet-stream", 120, True))
            for f3d in tiles3d_files:
                mime3d = "application/json" if f3d.name.endswith(".json") else "application/octet-stream"
                upload_tasks.append((f"3D Tiles {f3d.name}", "3dtiles_pointcloud", f3d.name, f3d, mime3d, 180, False))
            if ortho_file and ortho_file.exists():
                if cloud_web_dir is not None and ortho_file.suffix.lower() in (".tif", ".tiff"):
                    self._status_lbl.setText(f"Converting orthophoto to COG + PMTiles: {ortho_file.name}...")
                    QApplication.processEvents()
                    ortho_cog = export_cog_raster(ortho_file, cloud_web_dir / "cog" / "ortho.tif", fallback_crs=src_crs_str)
                    if ortho_cog:
                        upload_tasks.append((f"Orthophoto COG {ortho_cog.name}", "orthophoto", ortho_cog.name, ortho_cog, "image/tiff", 300, True))
                    ortho_pm = export_raster_pmtiles(ortho_cog or ortho_file, cloud_web_dir / "pmtiles" / "ortho.pmtiles", fallback_crs=src_crs_str, mode="rgb")
                    if ortho_pm:
                        upload_tasks.append(("Orthophoto PMTiles ortho.pmtiles", "orthophoto", "ortho.pmtiles", ortho_pm, "application/octet-stream", 300, False))
                elif not ortho_webp_bytes:
                    upload_tasks.append((f"orthophoto {ortho_file.name}", "orthophoto", ortho_file.name, ortho_file, "image/tiff", 300, True))
            if ortho_webp_bytes:
                upload_tasks.append(("web-optimized orthophoto", "orthophoto", "orthophoto.webp", ortho_webp_bytes, "image/webp", 120, True))
            if vectors_geojson_bytes:
                upload_tasks.append(("styled vector layers", "vector", "vectors.geojson", vectors_geojson_bytes, "application/geo+json", 120, True))
            if qgis_path_str and os.path.isfile(qgis_path_str):
                qp = Path(qgis_path_str)
                upload_tasks.append((f"QGIS project {qp.name}", "qgis_project", qp.name, qp, "application/octet-stream", 120, True))

            def _queue_cog_rasters(candidates: list[Path], atype: str, label_prefix: str):
                """Convert & queue Cloud-Optimized GeoTIFFs (512x512 tiled + overviews + EPSG)."""
                seen_r = set()
                uniq = []
                for rf in candidates:
                    if rf.name not in seen_r and rf.is_file():
                        seen_r.add(rf.name)
                        uniq.append(rf)
                if not uniq:
                    return
                shd_files = [p for p in uniq if "hillshade" in p.name.lower() or "_shd" in p.name.lower()]
                elev_files = [p for p in uniq if p not in shd_files]
                for group_files, merged_stem in ((elev_files, f"{atype}.tif"), (shd_files, f"{atype}_hillshade.tif")):
                    if not group_files:
                        continue
                    if cloud_web_dir is not None:
                        self._status_lbl.setText(f"Building COG + PMTiles: {merged_stem}...")
                        QApplication.processEvents()
                        cog_out = merge_and_export_cog(
                            group_files,
                            cloud_web_dir / "cog" / merged_stem,
                            fallback_crs=src_crs_str,
                        )
                        if cog_out and cog_out.is_file():
                            upload_tasks.append((f"{label_prefix} COG {merged_stem}", atype, merged_stem, cog_out, "image/tiff", 300, False))
                            pm_name = f"{Path(merged_stem).stem}.pmtiles"
                            pm_mode = "hillshade" if "hillshade" in pm_name else "elevation"
                            pm_out = export_raster_pmtiles(
                                cog_out,
                                cloud_web_dir / "pmtiles" / pm_name,
                                fallback_crs=src_crs_str,
                                mode=pm_mode,
                            )
                            if pm_out and pm_out.is_file():
                                upload_tasks.append((f"{label_prefix} PMTiles {pm_name}", atype, pm_name, pm_out, "application/octet-stream", 300, False))
                            continue
                    for rf in group_files:
                        upload_tasks.append((f"{label_prefix} {rf.name}", atype, rf.name, rf, "image/tiff", 300, False))

            if self._chk_dtm.isChecked() and self._pm.project_dir:
                dtm_candidates = []
                for d_sub in (self._pm.project_dir / "exports" / "dtm", self._pm.project_dir / "dtm"):
                    if d_sub.is_dir():
                        dtm_candidates.extend(sorted(d_sub.glob("*.tif")))
                _queue_cog_rasters(dtm_candidates, "dtm", "DTM")

            if self._chk_dsm.isChecked() and self._pm.project_dir:
                dsm_candidates = []
                for d_sub in (self._pm.project_dir / "exports" / "dsm", self._pm.project_dir / "dsm"):
                    if d_sub.is_dir():
                        dsm_candidates.extend(sorted(d_sub.glob("*.tif")))
                _queue_cog_rasters(dsm_candidates, "dsm", "DSM")

            if self._chk_qc.isChecked() and self._pm.project_dir:
                qc_dir = self._pm.project_dir / "qc"
                if qc_dir.is_dir():
                    for qcf in qc_dir.glob("*.json"):
                        upload_tasks.append((f"QC Report {qcf.name}", "qc_report", qcf.name, qcf, "application/json", 60, False))
                        break

            # Individual WGS84 web-viewer product layers + Vector PMTiles (60 FPS HTTP Range streaming)
            for out_fname, fc_bytes in per_product_wgs84_layers:
                upload_tasks.append((f"Web Layer {out_fname}", "vector", out_fname, fc_bytes, "application/geo+json", 240, False))
            for pm_fname, pm_path in pmtiles_exports:
                upload_tasks.append((f"Vector PMTiles {pm_fname}", "vector", pm_fname, pm_path, "application/octet-stream", 240, False))

            # Selected derived product raw deliverables (DXF/QML/CSV/OBJ; skip redundant per-tile GeoJSONs)
            if prod_dir and prod_dir.is_dir():
                _prod_uploads = [
                    (self._chk_prod_contours, "contours", "contours", ["*_contours.dxf", "*_contours.qml", "contours.dxf", "contours.qml"]),
                    (self._chk_prod_breaklines, "breaklines", "breaklines", ["*_breaklines.dxf", "breaklines.dxf"]),
                    (self._chk_prod_lods, "buildings_lod", "buildings", ["*_buildings_lod2.obj", "*_buildings_lod2.city.json", "*_buildings_lod1.obj", "*_buildings_lod1.city.json", "buildings_lod2.obj", "buildings_lod2.city.json", "buildings_lod1.obj", "buildings_lod1.city.json"]),
                    (self._chk_prod_powerlines, "powerlines", "powerlines", ["*_powerlines.dxf", "*_powerlines_report.csv", "powerlines.dxf", "powerlines_report.csv"]),
                    (self._chk_prod_clearance, "powerline_clearance", "powerline_clearance", ["*_clearance.dxf", "*_clearance.qml", "*_clearance_report.csv"]),
                    (self._chk_prod_road_markings, "road_markings", "road_markings", ["*_road_markings.dxf", "*_road_markings.qml"]),
                    (self._chk_prod_forestry, "forestry", "forestry", ["*_trees.dxf", "*_trees.qml", "*_trees_inventory.csv"]),
                    (self._chk_prod_hydrology, "hydrology", "hydrology", ["*_hydrology.dxf", "*_hydrology.qml"]),
                    (self._chk_prod_volume, "volume_report", "volume", ["volume_report.json", "volume_report.csv"]),
                ]
                for chk, atype, subdir, pats in _prod_uploads:
                    if not chk.isChecked():
                        continue
                    sub = prod_dir / subdir
                    fps = []
                    for pat in pats:
                        if sub.is_dir():
                            fps.extend(sorted(sub.glob(pat)))
                        fps.extend(sorted(prod_dir.glob(pat)))
                    seen_u = set()
                    for fp in fps:
                        if not fp.is_file() or str(fp) in seen_u:
                            continue
                        seen_u.add(str(fp))
                        fn = fp.name
                        mime = "application/geo+json" if fn.endswith(".geojson") else (
                            "application/json" if fn.endswith(".json") else "application/octet-stream"
                        )
                        upload_tasks.append((f"Product {fn}", atype, fn, fp, mime, 180, False))

            if self._chk_las.isChecked() and tiles:
                is_ent = (self._lic.plan in ("enterprise", "pro")) or getattr(self._lic, "is_admin", False)
                max_allowed_bytes = (50 * 1024 * 1024 * 1024) if is_ent else (500 * 1024 * 1024)
                core_bboxes = self._compute_tile_core_bboxes(tiles)
                seen_las = set()
                for t in tiles:
                    tid = t.get("id", "")
                    # 1. Prefer pre-exported non-overlapping tile from exports/
                    exp_p = self._resolve_exported_tile_path(t)
                    if exp_p and str(exp_p) not in seen_las:
                        seen_las.add(str(exp_p))
                        if exp_p.stat().st_size <= max_allowed_bytes:
                            upload_tasks.append((f"LAS {exp_p.name}", "pointcloud", exp_p.name, exp_p, "application/octet-stream", 600, False))
                        continue
                    # 2. Otherwise fall back to internal tile and strip overlap on-the-fly if overlap_m > 0
                    p = self._resolve_tile_path(t)
                    if p and p.is_file() and str(p) not in seen_las:
                        seen_las.add(str(p))
                        if p.stat().st_size <= max_allowed_bytes:
                            cb = core_bboxes.get(tid)
                            payload = ("__clip_las__", p, cb) if cb is not None else p
                            upload_tasks.append((f"LAS {p.name}", "pointcloud", p.name, payload, "application/octet-stream", 600, False))

            # Persistent resume checkpoint on disk so crashes / internet drops never lose uploaded files
            import threading
            ckpt_lock = threading.Lock()
            ckpt_path = (self._pm.project_dir / ".cloud_upload_checkpoint.json") if (self._pm and self._pm.project_dir) else None
            ckpt_done: dict = {}
            if ckpt_path and ckpt_path.is_file():
                try:
                    raw_ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    if isinstance(raw_ck, dict) and str(raw_ck.get("project_id")) == str(project_id):
                        ckpt_done = dict(raw_ck.get("completed", {}))
                except Exception:
                    ckpt_done = {}

            def _task_fingerprint(atype: str, fname: str, src) -> tuple[str, str]:
                key = f"{atype}::{fname}"
                if isinstance(src, (bytes, bytearray)):
                    sig = f"bytes:{len(src)}"
                elif isinstance(src, tuple) and len(src) == 3 and src[0] == "__clip_las__":
                    try:
                        st = Path(src[1]).stat()
                        sig = f"clipped:{st.st_size}:{int(st.st_mtime)}"
                    except Exception:
                        sig = "clipped:0:0"
                else:
                    try:
                        st = Path(src).stat()
                        sig = f"file:{st.st_size}:{int(st.st_mtime)}"
                    except Exception:
                        sig = "file:0:0"
                return key, sig

            def _save_checkpoint_entry(key: str, sig: str) -> None:
                if ckpt_path is None:
                    return
                with ckpt_lock:
                    ckpt_done[key] = sig
                    try:
                        tmp = ckpt_path.with_suffix(".json.tmp")
                        tmp.write_text(
                            json.dumps({"project_id": str(project_id), "completed": ckpt_done}, indent=1),
                            encoding="utf-8",
                        )
                        tmp.replace(ckpt_path)
                    except Exception:
                        pass

            _ASSET_TARGET_FOLDERS = {
                "dtm": "dtm",
                "dsm": "dsm",
                "orthophoto": "orthophoto",
                "pointcloud": "pointcloud",
                "3dtiles_pointcloud": "3dtiles_pointcloud",
                "vector": "vectors",
                "contours": "products/contours",
                "breaklines": "products/breaklines",
                "buildings_footprints": "products/buildings",
                "buildings_lod": "products/buildings",
                "powerlines": "products/powerlines",
                "powerline_clearance": "products/powerline_clearance",
                "road_markings": "products/road_markings",
                "forestry": "products/forestry",
                "hydrology": "products/surface_runoff",
                "volume_report": "products/volume",
                "qc_report": "qc",
                "qgis_project": "qgis",
            }
            RETRY_DELAYS = (2, 5, 10, 20, 30, 45)
            RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524}

            def _do_upload(task):
                label, atype, fname, src, mime, tout, _crit = task
                ck_key, ck_sig = _task_fingerprint(atype, fname, src)
                if ckpt_done.get(ck_key) == ck_sig:
                    return ("skipped", label, 0)

                # If tile needs on-the-fly overlap clipping, write clean non-overlapping temp file once
                tmp_clip_path: Optional[Path] = None
                upload_src = src
                if isinstance(src, tuple) and len(src) == 3 and src[0] == "__clip_las__":
                    import math
                    import tempfile
                    orig_p, cb = Path(src[1]), src[2]
                    try:
                        with open(orig_p, "rb", buffering=8 * 1024 * 1024) as fin:
                            with laspy.open(fin) as reader:
                                las = reader.read()
                        sx, sy = float(las.header.scales[0]), float(las.header.scales[1])
                        ox, oy = float(las.header.offsets[0]), float(las.header.offsets[1])
                        ix0 = int(math.floor((cb[0] - ox) / sx))
                        ix1 = int(math.ceil((cb[2] - ox) / sx))
                        iy0 = int(math.floor((cb[1] - oy) / sy))
                        iy1 = int(math.ceil((cb[3] - oy) / sy))
                        X, Y = las.X, las.Y
                        mask = (X >= ix0) & (X <= ix1) & (Y >= iy0) & (Y <= iy1)
                        if not np.all(mask):
                            out_las = laspy.LasData(las.header.copy())
                            out_las.points = las.points[mask]
                            fd_t, tmp_name = tempfile.mkstemp(prefix="lw_clip_", suffix=orig_p.suffix)
                            os.close(fd_t)
                            tmp_clip_path = Path(tmp_name)
                            with open(tmp_clip_path, "wb", buffering=8 * 1024 * 1024) as fout:
                                out_las.write(fout)
                            upload_src = tmp_clip_path
                        else:
                            upload_src = orig_p
                    except Exception as clip_exc:
                        logger.warning("On-the-fly overlap clip failed for %s (%s); uploading raw tile", orig_p.name, clip_exc)
                        upload_src = orig_p

                last_exc: Exception | None = None
                try:
                    for attempt in range(len(RETRY_DELAYS) + 1):
                        form_fields = {"asset_type": atype}
                        tfolder = "" if fname.lower() == "web_preview.bin" else _ASSET_TARGET_FOLDERS.get(atype, "")
                        if tfolder:
                            form_fields["target_folder"] = tfolder
                            form_fields["rel_path"] = f"{tfolder}/{fname}"
                        try:
                            if isinstance(upload_src, (bytes, bytearray)):
                                nbytes = len(upload_src)
                                r = sess.post(upload_url, data=form_fields, files={"file": (fname, upload_src, mime)}, timeout=tout)
                            else:
                                nbytes = Path(upload_src).stat().st_size if Path(upload_src).is_file() else 0
                                with open(upload_src, "rb", buffering=8 * 1024 * 1024) as fh:
                                    r = sess.post(upload_url, data=form_fields, files={"file": (fname, fh, mime)}, timeout=tout)
                            if r.status_code in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
                                wait_s = RETRY_DELAYS[attempt]
                                logger.warning("Transient HTTP %d uploading %s — retrying in %ds (%d/%d)", r.status_code, label, wait_s, attempt + 1, len(RETRY_DELAYS))
                                time.sleep(wait_s)
                                continue
                            r.raise_for_status()
                            _save_checkpoint_entry(ck_key, ck_sig)
                            return ("uploaded", label, nbytes)
                        except requests.exceptions.HTTPError as he:
                            last_exc = he
                            status = getattr(getattr(he, "response", None), "status_code", 0)
                            if status in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
                                wait_s = RETRY_DELAYS[attempt]
                                logger.warning("HTTP %d uploading %s — retrying in %ds (%d/%d)", status, label, wait_s, attempt + 1, len(RETRY_DELAYS))
                                time.sleep(wait_s)
                                continue
                            raise
                        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError, OSError) as ne:
                            last_exc = ne
                            if attempt < len(RETRY_DELAYS):
                                wait_s = RETRY_DELAYS[attempt]
                                logger.warning("Network error uploading %s (%s) — retrying in %ds (%d/%d)", label, ne, wait_s, attempt + 1, len(RETRY_DELAYS))
                                time.sleep(wait_s)
                                continue
                            raise
                    if last_exc:
                        raise last_exc
                    return ("uploaded", label, 0)
                finally:
                    if tmp_clip_path is not None:
                        try:
                            tmp_clip_path.unlink(missing_ok=True)
                        except Exception:
                            pass

            failed_uploads: list[tuple[str, str]] = []
            skipped_uploads = 0
            uploaded_bytes = 0
            t_up_start = time.monotonic()
            if upload_tasks:
                total_tasks = len(upload_tasks)
                n_workers = min(8, total_tasks)
                self._prog_bar.setValue(35)
                self._status_lbl.setText(f"Uploading {total_tasks} deliverables ({n_workers} parallel streams, auto-retry & resume)...")
                QApplication.processEvents()
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    fut_map = {pool.submit(_do_upload, t): t for t in upload_tasks}
                    done_count = 0
                    pending = set(fut_map.keys())
                    while pending:
                        finished = [f for f in pending if f.done()]
                        if not finished:
                            QApplication.processEvents()
                            time.sleep(0.05)
                            continue
                        for fut in finished:
                            pending.remove(fut)
                            done_count += 1
                            t = fut_map[fut]
                            status_tag = "Uploaded"
                            try:
                                res_kind, _, nb = fut.result()
                                uploaded_bytes += int(nb)
                                if res_kind == "skipped":
                                    skipped_uploads += 1
                                    status_tag = "Resumed/Skipped"
                            except Exception as e:
                                logger.warning("Failed uploading %s after retries: %s", t[0], e)
                                failed_uploads.append((t[0], str(e)))
                                status_tag = "Failed"
                            pct = 35 + int((done_count / total_tasks) * 64)
                            self._prog_bar.setValue(min(pct, 99))
                            elapsed = max(0.1, time.monotonic() - t_up_start)
                            mb_s = (uploaded_bytes / (1024 * 1024)) / elapsed
                            self._status_lbl.setText(
                                f"{status_tag} {done_count}/{total_tasks} ({mb_s:.1f} MB/s): {t[0]}"
                            )
                            QApplication.processEvents()

            sess.close()

            self._prog_bar.setValue(100)
            self._link_input.setText(full_share_url)
            self._result_group.setVisible(True)
            if failed_uploads:
                ok_cnt = len(upload_tasks) - len(failed_uploads)
                self._status_lbl.setText(f"Published with {len(failed_uploads)} failed file(s) — click Publish again to resume.")
                sample = "\n".join(f"• {lbl}: {err}" for lbl, err in failed_uploads[:8])
                QMessageBox.warning(
                    self,
                    "Partial Upload (Resumable)",
                    f"{ok_cnt}/{len(upload_tasks)} files uploaded ({skipped_uploads} resumed from checkpoint), "
                    f"but {len(failed_uploads)} file(s) failed after retries:\n\n{sample}\n\n"
                    "Progress has been saved. Click 'Publish' again once your connection is back to resume only the missing files.",
                )
            else:
                resumed_note = f" ({skipped_uploads} already uploaded, skipped)" if skipped_uploads else ""
                self._status_lbl.setText(f"Successfully published to Cloud!{resumed_note}")

        except Exception as e:
            logger.error("Cloud publish failed: %s", e)
            self._status_lbl.setText("Failed to publish")
            QMessageBox.critical(self, "Publish Error", f"Could not publish to cloud server:\n{e}")
        finally:
            self._publish_btn.setEnabled(True)
