"""
LiDAR Workbench — Import Wizard.

A multi-page QWizard that guides the user through LAS/LAZ file import
and tiling configuration, then runs the import in a background thread.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWizard,
    QWizardPage,
)

from .project_manager import ProjectManager
from .tile_manager import TileManager

logger = logging.getLogger("lidar_workbench.import_wizard")


class _ImportWorker(QThread):
    """
    Background thread that runs the tile import without blocking the GUI.

    Signals:
        progress: ``(step_description: str, percentage: float)``
        finished: ``(tile_ids: list[str])``
        error:    ``(error_message: str)``
    """

    progress = Signal(str, float)
    finished_import = Signal(list)
    error_occurred = Signal(str)

    def __init__(
        self,
        tile_manager: TileManager,
        directory: str,
        tile_size_m: Optional[float],
        overlap_m: float,
        target_points_per_tile: Optional[int] = None,
        min_points_per_tile: Optional[int] = None,
        sensor_type: str = '',
        scanner_override: str = '',
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        vertical_crs_epsg: Optional[int] = None,
        keep_existing_tiles: bool = False,
        parent: Optional[QThread] = None,
    ) -> None:
        super().__init__(parent)
        self._tm = tile_manager
        self._dir = directory
        self._tile_size = tile_size_m
        self._overlap = overlap_m
        self._target_points = target_points_per_tile
        self._min_points = min_points_per_tile
        self._sensor_type = sensor_type
        self._scanner_override = scanner_override
        self._crs_epsg = crs_epsg
        self._crs_wkt = crs_wkt
        self._vertical_crs_epsg = vertical_crs_epsg
        self._keep_existing_tiles = keep_existing_tiles

    def run(self) -> None:
        """Execute the import (runs in the worker thread)."""
        try:
            if self._keep_existing_tiles:
                tile_ids = self._tm.import_existing_tiles(
                    self._dir,
                    overlap_m=self._overlap,
                    min_points_per_tile=self._min_points,
                    sensor_type=self._sensor_type,
                    scanner_override=self._scanner_override,
                    crs_epsg=self._crs_epsg,
                    crs_wkt=self._crs_wkt,
                    vertical_crs_epsg=self._vertical_crs_epsg,
                    progress_callback=lambda msg, pct: self.progress.emit(msg, pct),
                )
            else:
                tile_ids = self._tm.import_las_directory(
                    self._dir,
                    tile_size_m=self._tile_size,
                    overlap_m=self._overlap,
                    target_points_per_tile=self._target_points,
                    min_points_per_tile=self._min_points,
                    sensor_type=self._sensor_type,
                    scanner_override=self._scanner_override,
                    crs_epsg=self._crs_epsg,
                    crs_wkt=self._crs_wkt,
                    vertical_crs_epsg=self._vertical_crs_epsg,
                    progress_callback=lambda msg, pct: self.progress.emit(msg, pct),
                )
            self.finished_import.emit(tile_ids)
        except Exception as exc:
            logger.exception("Import failed")
            self.error_occurred.emit(str(exc))


# ── Page 1: file selection ─────────────────────────────────────────────


class _ImportFilePage(QWizardPage):
    """First wizard page — select LAS/LAZ files or directory."""

    def __init__(self, parent: Optional[QWizard] = None) -> None:
        super().__init__(parent)
        self.setTitle("Select LiDAR Data Source")
        self.setSubTitle("Choose a directory containing .las or .laz files to import.")

        layout = QVBoxLayout(self)

        # Instruction label
        self._label = QLabel(
            "Drag and drop a folder here, or use the button below to browse."
        )
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setMinimumHeight(80)
        self._label.setStyleSheet(
            "QLabel {"
            "  border: 2px dashed #888;"
            "  border-radius: 8px;"
            "  padding: 20px;"
            "  background: #f5f5f5;"
            "}"
        )
        layout.addWidget(self._label)

        # Browse button
        browse_btn = QPushButton("Browse for Directory…")
        browse_btn.clicked.connect(self._on_browse)
        layout.addWidget(browse_btn)

        # File list
        self._file_list = QListWidget()
        self._file_list.setVisible(False)
        layout.addWidget(self._file_list)

        # Summary label
        self._summary = QLabel("")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)

        self._directory: Optional[str] = None

        # Accept drops on the page itself
        self.setAcceptDrops(True)

    @property
    def selected_directory(self) -> Optional[str]:
        """The currently selected directory path."""
        return self._directory

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            self._set_directory(path)

    def _on_browse(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Select Directory with LAS/LAZ Files"
        )
        if directory:
            self._set_directory(directory)

    def _set_directory(self, directory: str) -> None:
        """Scan the directory for LAS/LAZ files and update the list."""
        self._directory = directory
        dir_path = Path(directory)
        las_files = sorted(
            list(dir_path.glob("*.las")) + list(dir_path.glob("*.laz"))
        )
        self._file_list.clear()
        self._file_list.setVisible(True)
        for f in las_files:
            item = QListWidgetItem(f.name)
            item.setToolTip(str(f))
            self._file_list.addItem(item)

        self._summary.setText(
            f"Found {len(las_files)} LAS/LAZ file(s) in:\n{directory}"
        )
        self._label.setStyleSheet(
            "QLabel {"
            "  border: 2px solid #4a4;"
            "  border-radius: 8px;"
            "  padding: 20px;"
            "  background: #e8f5e9;"
            "}"
        )
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self._directory is not None and Path(self._directory).is_dir()


# ── Page 2: tiling parameters ──────────────────────────────────────────


class _TilingParamsPage(QWizardPage):
    """Second wizard page — configure tile size and overlap."""

    def __init__(self, parent: Optional[QWizard] = None) -> None:
        super().__init__(parent)
        self.setTitle("Tiling Parameters")
        self.setSubTitle("Configure how the point cloud is divided into tiles.")

        layout = QVBoxLayout(self)

        # Import mode: retile vs keep existing tiles as-is
        mode_group = QGroupBox("Tiling Mode")
        mode_lay = QVBoxLayout(mode_group)
        self._retile_radio = QRadioButton("Retile input LAS/LAZ into a uniform survey grid")
        self._retile_radio.setChecked(True)
        self._keep_tiles_radio = QRadioButton("Keep existing files as tiles (no retiling — already tiled dataset)")
        self._retile_radio.toggled.connect(self._on_mode_toggled)
        mode_lay.addWidget(self._retile_radio)
        mode_lay.addWidget(self._keep_tiles_radio)
        layout.addWidget(mode_group)

        # Auto / manual toggle
        self._auto_check = QCheckBox("Auto-detect tile size (recommended)")
        self._auto_check.setChecked(True)
        self._auto_check.toggled.connect(self._on_auto_toggled)
        layout.addWidget(self._auto_check)

        # Tile size group
        size_group = QGroupBox("Tile Size")
        size_form = QFormLayout(size_group)

        self._tile_size_spin = QDoubleSpinBox()
        self._tile_size_spin.setRange(10.0, 5000.0)
        self._tile_size_spin.setValue(200.0)
        self._tile_size_spin.setSuffix(" m")
        self._tile_size_spin.setEnabled(False)
        size_form.addRow("Edge Length:", self._tile_size_spin)

        self._overlap_spin = QDoubleSpinBox()
        self._overlap_spin.setRange(0.0, 500.0)
        self._overlap_spin.setValue(10.0)
        self._overlap_spin.setSuffix(" m")
        self._overlap_spin.setToolTip(
            "In retile mode: overlap between generated grid tiles.\n"
            "In keep-existing-tiles mode: optional border buffer copied from neighboring tiles (0 m = keep exact files)."
        )
        size_form.addRow("Overlap / Neighbor Buffer:", self._overlap_spin)

        layout.addWidget(size_group)

        # Auto-detect target group
        auto_group = QGroupBox("Auto-Detect Target")
        auto_form = QFormLayout(auto_group)

        self._target_points_spin = QDoubleSpinBox()
        self._target_points_spin.setRange(0.1, 50.0)
        self._target_points_spin.setValue(1.5)
        self._target_points_spin.setDecimals(1)
        self._target_points_spin.setSingleStep(0.5)
        self._target_points_spin.setSuffix(" M pts")
        self._target_points_spin.setToolTip(
            "Target point count per tile when auto-detect is enabled"
        )
        auto_form.addRow("Target Points per Tile:", self._target_points_spin)

        layout.addWidget(auto_group)

        # Min points filter group
        filter_group = QGroupBox("Tile Filtering")
        filter_form = QFormLayout(filter_group)

        self._min_points_spin = QDoubleSpinBox()
        self._min_points_spin.setRange(0.0, 1000.0)
        self._min_points_spin.setValue(0.0)
        self._min_points_spin.setDecimals(0)
        self._min_points_spin.setSingleStep(100.0)
        self._min_points_spin.setSuffix(" K pts")
        self._min_points_spin.setToolTip(
            "Skip tiles with fewer than this many points (0 = keep all)"
        )
        filter_form.addRow("Minimum Points per Tile:", self._min_points_spin)

        layout.addWidget(filter_group)

        # Info label
        self._info_label = QLabel(
            "Auto-detect computes tile size from point density to target "
            "~1.5 million points per tile.  Manual override is useful for "
            "very sparse or very dense datasets.\n\n"
            "Set a minimum point threshold to discard near-empty fringe tiles."
        )
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        layout.addStretch()

    def _on_mode_toggled(self, retile_checked: bool) -> None:
        self._auto_check.setEnabled(retile_checked)
        self._tile_size_spin.setEnabled(retile_checked and not self._auto_check.isChecked())
        self._target_points_spin.setEnabled(retile_checked and self._auto_check.isChecked())
        if not retile_checked and self._overlap_spin.value() == 10.0:
            self._overlap_spin.setValue(5.0)

    def _on_auto_toggled(self, checked: bool) -> None:
        retile = self._retile_radio.isChecked()
        self._tile_size_spin.setEnabled(retile and not checked)
        self._target_points_spin.setEnabled(retile and checked)

    @property
    def keep_existing_tiles(self) -> bool:
        return self._keep_tiles_radio.isChecked()

    @property
    def tile_size_m(self) -> Optional[float]:
        """Return ``None`` for auto-detect, or the manual size in meters."""
        if self._auto_check.isChecked():
            return None
        return self._tile_size_spin.value()

    @property
    def overlap_m(self) -> float:
        return self._overlap_spin.value()

    @property
    def target_points_per_tile(self) -> Optional[int]:
        """Target point count for auto-detect, or None to use default."""
        return int(self._target_points_spin.value() * 1_000_000)

    @property
    def min_points_per_tile(self) -> Optional[int]:
        """Minimum points per tile; tiles below this are skipped."""
        return int(self._min_points_spin.value() * 1_000)


# ── Page 3: sensor / scanner settings ──────────────────────────────────


class _SensorParamsPage(QWizardPage):
    """Third wizard page — configure sensor type and scanner name."""

    def __init__(self, parent: Optional[QWizard] = None) -> None:
        super().__init__(parent)
        self.setTitle("Sensor & Scanner Settings")
        self.setSubTitle(
            "Select the sensor type (topography / bathymetry) and "
            "optionally override the scanner name."
        )

        layout = QVBoxLayout(self)

        # Sensor type
        type_group = QGroupBox("Sensor Type")
        type_layout = QVBoxLayout(type_group)

        self._auto_radio = QRadioButton("Auto-detect from filename (recommended)")
        self._auto_radio.setChecked(True)
        self._topo_radio = QRadioButton("Topography (topo)")
        self._bathy_radio = QRadioButton("Bathymetry (bathy)")
        self._none_radio = QRadioButton("Unspecified")

        type_layout.addWidget(self._auto_radio)
        type_layout.addWidget(self._topo_radio)
        type_layout.addWidget(self._bathy_radio)
        type_layout.addWidget(self._none_radio)
        layout.addWidget(type_group)

        # Scanner override
        scanner_group = QGroupBox("Scanner Name Override")
        scanner_layout = QFormLayout(scanner_group)

        self._scanner_edit = QLineEdit()
        self._scanner_edit.setPlaceholderText(
            "e.g. vq820g, vq580, als70 — leave empty for auto-detect"
        )
        scanner_layout.addRow("Scanner:", self._scanner_edit)
        layout.addWidget(scanner_group)

        # Info
        self._info_label = QLabel(
            "The scanner name is auto-detected from the filename "
            "(e.g. 'vq820g' from '1 - vq820g - ...').  "
            "Set an override here only when the filename does not "
            "encode the sensor or you need a custom label.\n\n"
            "<b>Auto-detect:</b> recognizes bathymetric scanners by the "
            "RIEGL -G suffix (VQ-820-G, VQ-870-G, VQ-880-G, VQ-840-G) "
            "and other known systems (Chiroptera, Hawkeye).  All other "
            "recognized scanners are treated as topographic.  Topo and "
            "bathy files can be imported together in a single run.\n\n"
            "Sensor type helps separate topography and bathymetry "
            "LiDAR for later analysis (e.g. automatic bathymetry "
            "cutting to river boundaries)."
        )
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        layout.addStretch()

    @property
    def sensor_type(self) -> str:
        if self._auto_radio.isChecked():
            return ''  # auto-detect per file from scanner name
        elif self._topo_radio.isChecked():
            return 'topo'
        elif self._bathy_radio.isChecked():
            return 'bathy'
        return ''

    @property
    def scanner_override(self) -> str:
        return self._scanner_edit.text().strip()


# ── Page 4: CRS selection ──────────────────────────────────────────

class _CrsParamsPage(QWizardPage):
    """Fourth wizard page — auto-detect or select CRS."""

    def __init__(self, parent: Optional[QWizard] = None) -> None:
        super().__init__(parent)
        self.setTitle("Coordinate Reference System")
        self.setSubTitle(
            "Select the CRS for the imported data. The CRS is "
            "read from LAS metadata when available."
        )

        layout = QVBoxLayout(self)

        # Auto / manual toggle
        self._auto_crs = QRadioButton("Auto-detect CRS from LAS files (recommended)")
        self._auto_crs.setChecked(True)
        layout.addWidget(self._auto_crs)

        self._manual_crs = QRadioButton("Assign CRS manually:")
        layout.addWidget(self._manual_crs)

        # Detection result label
        self._detect_result = QLabel("")
        self._detect_result.setWordWrap(True)
        self._detect_result.setStyleSheet(
            "QLabel { padding: 6px; border-radius: 4px; }"
        )
        self._detect_result.setVisible(False)
        layout.addWidget(self._detect_result)

        # EPSG input + full registry search button + custom WKT/.prj button
        epsg_layout = QHBoxLayout()
        epsg_layout.setContentsMargins(20, 0, 0, 0)
        self._epsg_combo = QComboBox()
        self._epsg_combo.setEditable(True)
        self._epsg_combo.setEnabled(False)
        self._epsg_combo.setMinimumWidth(300)
        if self._epsg_combo.lineEdit():
            self._epsg_combo.lineEdit().setPlaceholderText("Type EPSG code (e.g. 4326, 25832) or use Search…")
        epsg_layout.addWidget(self._epsg_combo)
        self._search_btn = QPushButton("Search…")
        self._search_btn.setEnabled(False)
        self._search_btn.setToolTip("Search all 7,000+ official EPSG codes by number, name, or country")
        self._search_btn.clicked.connect(self._on_search_crs)
        epsg_layout.addWidget(self._search_btn)
        self._custom_crs_btn = QPushButton("Custom WKT / .prj…")
        self._custom_crs_btn.setEnabled(False)
        self._custom_crs_btn.setToolTip("Load a .prj file or paste a custom WKT / PROJ string")
        self._custom_crs_btn.clicked.connect(self._on_custom_crs)
        epsg_layout.addWidget(self._custom_crs_btn)
        epsg_layout.addStretch()
        layout.addLayout(epsg_layout)

        self._auto_crs.toggled.connect(self._on_auto_toggled)
        self._manual_crs.toggled.connect(lambda c: self.completeChanged.emit())
        self._epsg_combo.currentIndexChanged.connect(lambda _: self.completeChanged.emit())
        self._epsg_combo.editTextChanged.connect(lambda _: self.completeChanged.emit())

        # Vertical CRS (Height System) selection
        vcrs_group = QGroupBox("Vertical CRS / Height System")
        vcrs_lay = QHBoxLayout(vcrs_group)
        self._vcrs_combo = QComboBox()
        self._vcrs_combo.setEditable(True)
        self._vcrs_combo.setMinimumWidth(320)
        try:
            from .crs import VERTICAL_CRS_PRESETS
            _vcrs_presets = VERTICAL_CRS_PRESETS
        except Exception:
            _vcrs_presets = [
                (0, "Ellipsoidal (WGS84 / ETRS89 — no geoid)"),
                (5773, "EGM96 height (Global)"),
                (3855, "EGM2008 height (Global)"),
                (7837, "DHHN2016 height (Germany — GCG2016)"),
                (5778, "GHA height (Austria — BEV Höhengrid + Geoid)"),
                (9274, "EVRF2000 Austria height (Austria — BEV Geoid)"),
            ]
        for vcode, vdesc in _vcrs_presets:
            label = vdesc if vcode == 0 else f"EPSG:{vcode} — {vdesc}"
            self._vcrs_combo.addItem(label, vcode)
        vcrs_lay.addWidget(self._vcrs_combo)
        vcrs_search_btn = QPushButton("Search…")
        vcrs_search_btn.clicked.connect(self._on_search_vcrs)
        vcrs_lay.addWidget(vcrs_search_btn)
        vcrs_lay.addStretch()
        layout.addWidget(vcrs_group)

        # Info
        self._crs_info_label = QLabel(
            "The Coordinate Reference System (CRS) defines how the "
            "X,Y coordinates map to real-world locations. Most LAS "
            "files include this information in their header.\n\n"
            "<b>Auto-detect:</b> reads the OGC WKT from the LAS VLR. "
            "If all files share the same CRS, it is used automatically. "
            "Mixed CRS files will trigger a warning.\n\n"
            "<b>Manual:</b> use when the LAS files lack CRS metadata "
            "or when you need to override it."
        )
        self._crs_info_label.setWordWrap(True)
        layout.addWidget(self._crs_info_label)

        layout.addStretch()

        self._detected_epsg: Optional[int] = None
        self._detected_wkt: Optional[str] = None
        self._custom_wkt: Optional[str] = None

    # ── Page lifecycle ──────────────────────────────────────────

    def initializePage(self) -> None:
        """Called when this page becomes current — try to read CRS."""
        super().initializePage()
        self._detect_crs_from_files()

    def _detect_crs_from_files(self) -> None:
        """Read CRS from the first LAS file in the selected directory."""
        wizard = self.wizard()
        if wizard is None:
            return
        pages = wizard.pageIds()
        file_page = wizard.page(pages[0])
        directory = getattr(file_page, 'selected_directory', None)
        if not directory:
            return

        from pathlib import Path
        dir_path = Path(directory)
        las_files = sorted(list(dir_path.glob("*.las")) + list(dir_path.glob("*.laz")))
        if not las_files:
            return

        try:
            from .crs import read_crs_from_las, wkt_to_epsg, get_crs_info
        except ImportError:
            return

        # Try first 3 files (some may be corrupted)
        epsg: Optional[int] = None
        wkt: Optional[str] = None
        for f in las_files[:3]:
            wkt = read_crs_from_las(f)
            if wkt:
                epsg = wkt_to_epsg(wkt)
                break

        if wkt:
            self._detected_epsg = epsg
            self._detected_wkt = wkt
            try:
                from .crs import extract_crs_components
                h_ep, v_ep = extract_crs_components(wkt)
                if h_ep:
                    self._detected_epsg = h_ep
                    epsg = h_ep
                if v_ep:
                    vidx = self._vcrs_combo.findData(v_ep)
                    if vidx < 0:
                        self._vcrs_combo.addItem(f"EPSG:{v_ep} (detected)", v_ep)
                        vidx = self._vcrs_combo.count() - 1
                    self._vcrs_combo.setCurrentIndex(vidx)
            except Exception:
                pass
            info = get_crs_info(wkt)
            epsg_tag = f"<b>EPSG:{epsg}</b> — " if epsg else "<b>Custom WKT</b> — "
            self._detect_result.setText(
                f"✅ Found: {epsg_tag}{info.get('name', 'Unknown')} "
                f"({info.get('type', '')}, {info.get('unit', '')})"
            )
            self._detect_result.setStyleSheet(
                "QLabel { background: #e8f5e9; color: #2e7d32; "
                "padding: 6px; border-radius: 4px; }"
            )
            self._auto_crs.setChecked(True)
        else:
            self._detected_epsg = None
            self._detected_wkt = None
            self._detect_result.setText(
                "⚠ <b>No CRS found</b> in LAS file metadata. "
                "Please select the CRS manually or use Search to find it."
            )
            self._detect_result.setStyleSheet(
                "QLabel { background: #fff3e0; color: #e65100; "
                "padding: 6px; border-radius: 4px; }"
            )
            self._manual_crs.setChecked(True)
            # Auto-open search after a short delay so the UI is visible
            from PySide6.QtCore import QTimer
            QTimer.singleShot(200, self._on_search_crs)

        self._detect_result.setVisible(True)
        self.completeChanged.emit()

    def _on_auto_toggled(self, checked: bool) -> None:
        self._epsg_combo.setEnabled(not checked)
        self._search_btn.setEnabled(not checked)
        if hasattr(self, "_custom_crs_btn"):
            self._custom_crs_btn.setEnabled(not checked)
        if checked and self._detected_wkt is None:
            # No CRS found — force manual
            self._detect_result.setText(
                "⚠ <b>No CRS found</b> in LAS files. Please select one manually."
            )
            self._detect_result.setStyleSheet(
                "QLabel { background: #fff3e0; color: #e65100; "
                "padding: 6px; border-radius: 4px; }"
            )
        self.completeChanged.emit()

    def _on_custom_crs(self) -> None:
        """Allow the user to load a .prj file or paste a custom WKT / PROJ / EPSG definition."""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPlainTextEdit, QFileDialog, QDialogButtonBox, QMessageBox
        from .crs import get_crs_info

        dlg = QDialog(self)
        dlg.setWindowTitle("Custom CRS (WKT / PROJ / .prj)")
        dlg.setMinimumSize(480, 280)
        lay = QVBoxLayout(dlg)

        hint = QLabel("Load a <b>.prj</b> file or paste any <b>WKT</b>, <b>PROJ</b> string (e.g. <code>+proj=tmerc ...</code>), or <b>EPSG:xxxx</b> code:")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        editor = QPlainTextEdit()
        editor.setPlaceholderText("Paste WKT / PROJ string / EPSG:4326 here, or click 'Load .prj File…'")
        if self._custom_wkt:
            editor.setPlainText(self._custom_wkt)
        lay.addWidget(editor, 1)

        row = QHBoxLayout()
        load_btn = QPushButton("Load .prj File…")
        def _browse_prj():
            fn, _ = QFileDialog.getOpenFileName(dlg, "Select .prj / WKT File", "", "CRS Files (*.prj *.wkt *.txt);;All Files (*)")
            if fn:
                try:
                    editor.setPlainText(Path(fn).read_text(encoding="utf-8", errors="replace").strip())
                except Exception as exc:
                    QMessageBox.warning(dlg, "Read Error", str(exc))
        load_btn.clicked.connect(_browse_prj)
        row.addWidget(load_btn)
        row.addStretch()
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        row.addWidget(btns)
        lay.addLayout(row)

        if dlg.exec() != QDialog.Accepted:
            return
        raw = editor.toPlainText().strip()
        if not raw:
            return
        try:
            from pyproj import CRS, WktVersion
            crs_obj = CRS.from_user_input(raw)
            wkt_str = crs_obj.to_wkt(WktVersion.WKT2_2019)
            epsg_code = crs_obj.to_epsg()
            cname = crs_obj.name or "Custom CRS"
        except Exception as exc:
            QMessageBox.warning(self, "Invalid CRS", f"Could not parse CRS definition:\n{exc}")
            return

        self._custom_wkt = wkt_str
        label = f"EPSG:{epsg_code} — {cname}" if epsg_code else f"Custom WKT — {cname}"
        idx = self._epsg_combo.findData(epsg_code) if epsg_code else -1
        if idx < 0:
            self._epsg_combo.addItem(label, epsg_code if epsg_code else -2)
            idx = self._epsg_combo.count() - 1
        self._epsg_combo.setCurrentIndex(idx)
        self._manual_crs.setChecked(True)
        self.completeChanged.emit()

    def _on_search_crs(self) -> None:
        """Open the EPSG registry search dialog (auto-opened when no CRS is detected)."""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QDialogButtonBox
        from PySide6.QtCore import Qt

        dlg = QDialog(self)
        dlg.setWindowTitle("Search EPSG Coordinate System")
        dlg.setMinimumSize(460, 340)
        layout = QVBoxLayout(dlg)

        search_edit = QLineEdit()
        search_edit.setPlaceholderText("Search EPSG code, CRS name, or country (e.g. '4326', 'UTM 33', 'ETRS89')…")
        layout.addWidget(search_edit)

        results_list = QListWidget()
        layout.addWidget(results_list)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Select")
        btns.button(QDialogButtonBox.Ok).setEnabled(False)
        layout.addWidget(btns)

        def do_search(text: str) -> None:
            if len(text.strip()) < 1:
                results_list.clear()
                btns.button(QDialogButtonBox.Ok).setEnabled(False)
                return
            try:
                from .crs import get_epsg_suggestions
                results = get_epsg_suggestions(text, limit=30)
            except ImportError:
                results = []
            results_list.clear()
            for r in results:
                item = QListWidgetItem(f"EPSG:{r['epsg']} — {r['name']}  [{r['type']}]")
                item.setData(Qt.UserRole, r['epsg'])
                results_list.addItem(item)
            if results_list.count() > 0:
                results_list.setCurrentRow(0)
                btns.button(QDialogButtonBox.Ok).setEnabled(True)
            else:
                btns.button(QDialogButtonBox.Ok).setEnabled(False)

        search_edit.textChanged.connect(do_search)
        results_list.currentItemChanged.connect(
            lambda cur, _prev: btns.button(QDialogButtonBox.Ok).setEnabled(cur is not None)
        )

        def on_pick(item: Optional[QListWidgetItem] = None) -> None:
            if item is None:
                item = results_list.currentItem()
            if item is None:
                return
            epsg = item.data(Qt.UserRole)
            if epsg:
                idx = self._epsg_combo.findData(epsg)
                if idx < 0:
                    self._epsg_combo.addItem(item.text(), epsg)
                    idx = self._epsg_combo.count() - 1
                self._epsg_combo.setCurrentIndex(idx)
            dlg.accept()

        results_list.itemDoubleClicked.connect(on_pick)
        btns.accepted.connect(lambda: on_pick(results_list.currentItem()))
        btns.rejected.connect(dlg.reject)
        search_edit.setFocus()
        dlg.exec()

    def _on_search_vcrs(self) -> None:
        """Open a search dialog for Vertical CRS EPSG codes."""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLineEdit, QListWidget, QListWidgetItem
        from PySide6.QtCore import Qt

        dlg = QDialog(self)
        dlg.setWindowTitle("Search Vertical CRS / Height System")
        dlg.setMinimumWidth(440)
        layout = QVBoxLayout(dlg)

        search_edit = QLineEdit()
        search_edit.setPlaceholderText("Type to search (e.g. 'EGM2008', 'DHHN', 'EVRF', 'GHA', 'NAVD')…")
        layout.addWidget(search_edit)

        results_list = QListWidget()
        layout.addWidget(results_list)

        def do_search(text: str) -> None:
            try:
                from .crs import get_vertical_epsg_suggestions
                results = get_vertical_epsg_suggestions(text, limit=30)
            except Exception:
                results = []
            results_list.clear()
            for r in results:
                item = QListWidgetItem(f"EPSG:{r['epsg']} — {r['name']}")
                item.setData(Qt.UserRole, r['epsg'])
                results_list.addItem(item)

        search_edit.textChanged.connect(do_search)
        do_search("")

        def on_pick(item: QListWidgetItem) -> None:
            vepsg = item.data(Qt.UserRole)
            if vepsg:
                idx = self._vcrs_combo.findData(vepsg)
                if idx < 0:
                    self._vcrs_combo.addItem(item.text(), vepsg)
                    idx = self._vcrs_combo.count() - 1
                self._vcrs_combo.setCurrentIndex(idx)
            dlg.accept()

        results_list.itemDoubleClicked.connect(on_pick)
        dlg.exec()

    @property
    def vertical_crs_epsg(self) -> Optional[int]:
        code = self._vcrs_combo.currentData()
        if code is not None and int(code) > 0:
            return int(code)
        text = self._vcrs_combo.currentText().strip()
        if text.upper().startswith("EPSG:"):
            text = text.split(":", 1)[1].split()[0]
        try:
            val = int(text)
            if val > 0:
                return val
        except ValueError:
            pass
        return None

    def _epsg_from_combo(self) -> Optional[int]:
        """Get the EPSG code from the combo, handling typed-in '3765' or 'EPSG:3765' values."""
        text = self._epsg_combo.currentText().strip()
        # Check typed text first (e.g. '3765' or 'EPSG:3765' or 'EPSG:3765 — HTRS96')
        if text:
            t_clean = text.upper()
            if t_clean.startswith("EPSG:"):
                t_clean = t_clean[5:].strip()
            tok = t_clean.split()[0].rstrip("—-:,") if t_clean.split() else ""
            if tok.isdigit() and int(tok) > 0:
                return int(tok)
        code = self._epsg_combo.currentData()
        if code and int(code) > 0:
            return int(code)
        return None

    def isComplete(self) -> bool:
        """Page is complete if auto-detect found a CRS, manual EPSG selected, or custom WKT loaded."""
        if self._auto_crs.isChecked():
            return self._detected_wkt is not None or self._detected_epsg is not None
        return self._epsg_from_combo() is not None or bool(self._custom_wkt)

    # ── Properties ──────────────────────────────────────────────

    @property
    def crs_epsg(self) -> Optional[int]:
        if self._auto_crs.isChecked():
            return self._detected_epsg
        return self._epsg_from_combo()

    @property
    def crs_wkt(self) -> Optional[str]:
        if self._auto_crs.isChecked() and self._detected_wkt:
            vepsg = self.vertical_crs_epsg
            if vepsg and self._detected_epsg:
                try:
                    from .crs import make_compound_wkt
                    cw = make_compound_wkt(self._detected_epsg, vepsg)
                    if cw:
                        return cw
                except Exception:
                    pass
            return self._detected_wkt
        epsg = self.crs_epsg
        if epsg is None:
            return self._custom_wkt
        vepsg = self.vertical_crs_epsg
        if vepsg:
            try:
                from .crs import make_compound_wkt
                wkt = make_compound_wkt(epsg, vepsg)
                if wkt:
                    return wkt
            except Exception:
                pass
        try:
            from .crs import epsg_to_wkt
            return epsg_to_wkt(epsg)
        except ImportError:
            return self._custom_wkt


# ── Page 5: progress ───────────────────────────────────────────────────


class _ProgressPage(QWizardPage):
    """Fifth wizard page — display import progress."""

    def __init__(self, parent: Optional[QWizard] = None) -> None:
        super().__init__(parent)
        self.setTitle("Importing…")
        self.setSubTitle("Please wait while the data is processed.")

        layout = QVBoxLayout(self)

        self._status_label = QLabel("Preparing…")
        layout.addWidget(self._status_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        layout.addWidget(self._progress_bar)

        self._detail_label = QLabel("")
        self._detail_label.setWordWrap(True)
        layout.addWidget(self._detail_label)

        layout.addStretch()

        self._worker: Optional[_ImportWorker] = None
        self._finished = False
        self._tile_ids: List[str] = []

    @property
    def imported_tile_ids(self) -> List[str]:
        return self._tile_ids

    def initializePage(self) -> None:
        """Kick off the import worker when this page is shown."""
        # Prevent re-triggering if going back/forward
        if self._worker is not None:
            return

        wizard = self.wizard()
        if wizard is None:
            return

        # Access pages — wizard stores data via registerField or we
        # can access the pages directly through the wizard.
        pages = wizard.pageIds()
        file_page: _ImportFilePage = wizard.page(pages[0])  # type: ignore[assignment]
        params_page: _TilingParamsPage = wizard.page(pages[1])  # type: ignore[assignment]
        sensor_page: _SensorParamsPage = wizard.page(pages[2])  # type: ignore[assignment]
        crs_page: Optional[_CrsParamsPage] = None
        if len(pages) > 3 and isinstance(wizard.page(pages[3]), _CrsParamsPage):
            crs_page = wizard.page(pages[3])  # type: ignore[assignment]

        directory = file_page.selected_directory
        if directory is None:
            self._status_label.setText("Error: no directory selected.")
            return

        # Obtain tile_manager from wizard property
        tile_manager: Optional[TileManager] = wizard.property("tile_manager")
        if tile_manager is None:
            self._status_label.setText("Error: TileManager not available.")
            return

        tile_size = params_page.tile_size_m
        overlap = params_page.overlap_m
        keep_existing = params_page.keep_existing_tiles
        target_points = params_page.target_points_per_tile
        min_points = params_page.min_points_per_tile
        sensor_type = sensor_page.sensor_type
        scanner_override = sensor_page.scanner_override
        crs_epsg = crs_page.crs_epsg if crs_page else None
        crs_wkt = crs_page.crs_wkt if crs_page else None
        vertical_crs_epsg = crs_page.vertical_crs_epsg if crs_page else None

        self._worker = _ImportWorker(
            tile_manager, directory, tile_size, overlap,
            target_points_per_tile=target_points,
            min_points_per_tile=min_points,
            sensor_type=sensor_type,
            scanner_override=scanner_override,
            crs_epsg=crs_epsg,
            crs_wkt=crs_wkt,
            vertical_crs_epsg=vertical_crs_epsg,
            keep_existing_tiles=keep_existing,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_import.connect(self._on_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, step: str, pct: float) -> None:
        self._status_label.setText(step)
        self._progress_bar.setValue(int(pct))

    def _on_finished(self, tile_ids: List[str]) -> None:
        self._tile_ids = tile_ids
        self._finished = True
        self._status_label.setText(f"Import complete — {len(tile_ids)} tile(s) created.")
        self._progress_bar.setValue(100)
        self._detail_label.setText(
            f"Tile IDs: {', '.join(tile_ids[:10])}"
            + ("…" if len(tile_ids) > 10 else "")
        )
        self.completeChanged.emit()

    def _on_error(self, msg: str) -> None:
        self._status_label.setText(f"Import failed: {msg}")
        self._detail_label.setText("Check the log for details.")
        self._finished = True
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self._finished


# ── Wizard ─────────────────────────────────────────────────────────────


class ImportWizard(QWizard):
    """
    Multi-page wizard for importing LAS/LAZ files into a project.

    Usage::

        wizard = ImportWizard(tile_manager, parent=self)
        if wizard.exec() == QWizard.Accepted:
            tile_ids = wizard.imported_tile_ids

        # Or with a pre-selected directory (skips file page):
        wizard = ImportWizard(tile_manager, parent=self,
                              preselected_dir="/data/flight_strips")
    """

    def __init__(
        self,
        tile_manager: TileManager,
        parent: Optional[QWizard] = None,
        preselected_dir: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import LiDAR Data")
        self.setMinimumSize(560, 600)

        # Store tile_manager as a property so pages can access it
        self.setProperty("tile_manager", tile_manager)

        self._file_page = _ImportFilePage(self)
        self._params_page = _TilingParamsPage(self)
        self._sensor_page = _SensorParamsPage(self)
        self._crs_page = _CrsParamsPage(self)
        self._progress_page = _ProgressPage(self)

        self.addPage(self._file_page)
        self.addPage(self._params_page)
        self.addPage(self._sensor_page)
        self.addPage(self._crs_page)
        self.addPage(self._progress_page)

        # If a directory is pre-selected, fill the file page and jump ahead
        if preselected_dir is not None:
            self._file_page._set_directory(preselected_dir)
            self.setStartId(1)  # skip file page, start at tiling params

    @property
    def imported_tile_ids(self) -> List[str]:
        """Return the tile IDs created during import."""
        return self._progress_page.imported_tile_ids
