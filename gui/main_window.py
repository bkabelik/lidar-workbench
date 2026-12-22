"""
LiDAR Workbench — Main Window.

The central QMainWindow that houses the three-panel layout (tile list,
multi-view container, properties panel), menu bar, and toolbar.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import numpy as np

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    APP_DESCRIPTION, APP_NAME, APP_ORG, APP_VERSION, APP_WEBSITE,
    DEFAULT_PROFILE_WIDTH_M, QCStatus, TileStatus,
)
from ..database import Database
from ..import_wizard import ImportWizard
from ..manual_edit import ManualEditor
from ..project_manager import ProjectManager
from ..tile_manager import TileManager
from .classification_dialog import ClassificationDialog
from .export_dialog import (
    ExportDialog,
    ExportLasDialog,
    ExportSparseGroundDialog,
    ExportTileFootprintsDialog,
    _ExportLasWorker,
)
from .filter_dialog import FilterDialog
from .ground_control_dialog import GroundControlDialog
from .multi_view_widget import MultiViewWidget
from .preview_dialog import PreviewDialog
from .processing_analysis_dialog import ProcessingAnalysisDialog
from .properties_panel import PropertiesPanel
from .settings_dialog import SettingsDialog, load_shortcuts
from .tile_list_widget import TileListWidget
from .company_nodes_dialog import CompanyNodesDialog
from ..node_worker import CompanyNodeWorker
from ..licensing import get_license_manager

logger = logging.getLogger("lidar_workbench.gui.main_window")


class MainWindow(QMainWindow):
    """
    The application main window.

    Layout (left → right):
        - **Left panel**: :class:`TileListWidget` — layer / tile manager.
        - **Center panel**: :class:`QStackedWidget` — placeholder for
          :class:`MultiViewWidget` (Phase 2+).
        - **Right panel**: :class:`QWidget` — placeholder for
          :class:`PropertiesPanel` (Phase 4+).

    The window accepts drag-and-drop of folders containing LAS/LAZ files.
    """

    def __init__(
        self,
        project_manager: ProjectManager,
        tile_manager: TileManager,
        database: Database,
    ) -> None:
        """
        Args:
            project_manager: Initialised :class:`ProjectManager`.
            tile_manager:    Initialised :class:`TileManager`.
            database:        Initialised :class:`Database`.
        """
        super().__init__()
        self._pm = project_manager
        self._tm = tile_manager
        self._db = database
        self._editor = ManualEditor(tile_manager)
        self._registered_shortcuts: list = []

        # Cached DTM reference line (preserved across classification edits)
        self._dtm_ref_distances: Optional[np.ndarray] = None
        self._dtm_ref_elevations: Optional[np.ndarray] = None

        # Cached profile line for width changes
        self._profile_start: Optional[tuple] = None
        self._profile_end: Optional[tuple] = None
        self._profile_width: float = DEFAULT_PROFILE_WIDTH_M

        # Keep preview dialog alive (prevent GC of Python wrapper)
        self._preview_dlg: Optional[PreviewDialog] = None

        # Keep ground-control dialog alive (non-modal, prevent GC of wrapper)
        self._ground_control_dlg: Optional[GroundControlDialog] = None

        # Keep Point QC map viewer window alive (modeless top-level window)
        self._point_qc_window: Optional[Any] = None

        # True when the project has changes that haven't been persisted via
        # File → Save Project (tile/geometry edits, processing results, …).
        self._project_dirty = False

        # Debounced DTM update timer for manual editing
        self._dtm_update_timer = QTimer(self)
        self._dtm_update_timer.setSingleShot(True)
        self._dtm_update_timer.timeout.connect(self._regenerate_dtm)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.setMinimumSize(1200, 700)
        self.setAcceptDrops(True)

        self._setup_menu_bar()
        self._setup_toolbar()
        self._setup_central_widget()
        self._setup_status_bar()

        # Initialise tile list with data (empty until a project is opened)
        self._refresh_tile_list()

        # Apply user-configured shortcuts (menu actions only)
        self._apply_shortcuts(load_shortcuts())
        # Register global shortcuts (selection modes, tile nav)
        self._register_shortcuts()

        # Company Node heartbeat & background worker
        self._node_heartbeat_timer = QTimer(self)
        self._node_heartbeat_timer.timeout.connect(self._send_node_heartbeat)
        self._node_heartbeat_timer.start(20000)

        self._node_worker = CompanyNodeWorker(parent=self)
        self._node_worker.worker_status_changed.connect(self._on_worker_status_changed)
        self._node_worker.task_started.connect(self._on_worker_task_started)
        self._node_worker.task_finished.connect(self._on_worker_task_finished)
        self._node_worker.start()

        # Silent background update check on frozen Windows builds
        if getattr(sys, "frozen", False):
            QTimer.singleShot(4000, lambda: self._on_check_updates(manual=False))

        # Background Project Cloud Sync timer (every 45s)
        self._project_sync_timer = QTimer(self)
        self._project_sync_timer.timeout.connect(lambda: self._sync_project_cloud(silent=True))
        self._project_sync_timer.start(15000)

        QTimer.singleShot(1500, self._send_node_heartbeat)

        logger.info("MainWindow initialised")

    def closeEvent(self, event) -> None:
        """Handle window close — ask to save the project if it is dirty.

        Tile LAS files are written immediately after every processing step,
        so the only thing that can remain unsaved is the project metadata
        (project.json).  We track that with :attr:`_project_dirty`.
        """
        if hasattr(self, "_node_worker") and self._node_worker.isRunning():
            self._node_worker.stop()
            self._node_worker.wait(1000)
        if hasattr(self, "_editor") and self._editor.tile_id and self._pm.is_open:
            try:
                lic = get_license_manager()
                if lic.is_logged_in:
                    lic.unlock_tile(self._pm.name or "LiDAR_Project", self._editor.tile_id)
            except Exception:
                pass
        if not self._confirm_save_if_needed():
            event.ignore()
            return
        if getattr(self, "_point_qc_window", None) is not None:
            try:
                self._point_qc_window.close()
            except Exception:
                pass
        if hasattr(self, "_multi_view") and self._multi_view is not None:
            try:
                self._multi_view.cleanup()
            except Exception:
                pass
        super().closeEvent(event)

    def _mark_project_dirty(self) -> None:
        """Record that the open project has unsaved changes."""
        self._project_dirty = True

    def _clear_project_dirty(self) -> None:
        self._project_dirty = False

    def _confirm_save_if_needed(self) -> bool:
        """Return ``True`` when it is safe to close/switch the project.

        If the current project has unsaved changes, prompt with
        Save / Discard / Cancel.  Returns ``False`` only on Cancel.
        """
        is_dirty = self._project_dirty or (hasattr(self, "_editor") and self._editor.is_dirty)
        if not self._pm.is_open or not is_dirty:
            return True

        reply = QMessageBox.question(
            self,
            "Unsaved Project Changes",
            "The project has unsaved changes.\n"
            "Save the project before closing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if reply == QMessageBox.Save:
            try:
                self._on_save_project()
            except Exception:
                logger.exception("Failed to save project")
                QMessageBox.critical(
                    self, "Save Failed",
                    "The project could not be saved.\n"
                    "You can cancel closing and inspect the error.",
                )
                return False
            return True
        if reply == QMessageBox.Discard:
            if hasattr(self, "_editor"):
                self._editor.close_tile(save=False)
            return True
        return False  # Cancel

    # ── menu bar ───────────────────────────────────────────────────

    def _setup_menu_bar(self) -> None:
        menu_bar = self.menuBar()

        # ----- File menu -----
        file_menu = menu_bar.addMenu("&File")

        new_action = QAction("&New Project…", self)
        new_action.setShortcut(QKeySequence.New)
        new_action.setObjectName("new_project")
        new_action.triggered.connect(self._on_new_project)
        file_menu.addAction(new_action)

        open_action = QAction("&Open Project…", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.setObjectName("open_project")
        open_action.triggered.connect(self._on_open_project)
        file_menu.addAction(open_action)

        save_action = QAction("&Save Project", self)
        save_action.setShortcut(QKeySequence.Save)
        save_action.setObjectName("save_project")
        save_action.triggered.connect(self._on_save_project)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        # Recent projects submenu
        self._recent_menu = file_menu.addMenu("Recent Projects")
        self._rebuild_recent_menu()

        file_menu.addSeparator()

        preview_action = QAction("Preview &LAS/LAZ…", self)
        preview_action.setShortcut(QKeySequence("Ctrl+Shift+P"))
        preview_action.setObjectName("preview_las")
        preview_action.triggered.connect(self._on_preview)
        file_menu.addAction(preview_action)

        import_action = QAction("&Import LAS/LAZ…", self)
        import_action.setShortcut(QKeySequence("Ctrl+I"))
        import_action.setObjectName("import_las")
        import_action.triggered.connect(self._on_import)
        file_menu.addAction(import_action)

        publish_action = QAction("&Publish to Cloud…", self)
        publish_action.setShortcut(QKeySequence("Ctrl+Shift+U"))
        publish_action.setObjectName("publish_cloud")
        publish_action.triggered.connect(self._on_cloud_publish)
        file_menu.addAction(publish_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # ----- Tools menu -----
        tools_menu = menu_bar.addMenu("&Tools")

        filter_action = QAction("&Noise Filter…", self)
        filter_action.setObjectName("filter")
        filter_action.triggered.connect(self._on_filter)
        tools_menu.addAction(filter_action)

        auto_outlier_action = QAction("&Auto Adaptive Outlier Filter…", self)
        auto_outlier_action.setObjectName("auto_outlier")
        auto_outlier_action.triggered.connect(self._on_auto_outlier)
        tools_menu.addAction(auto_outlier_action)

        strip_adj_action = QAction("&Strip Adjustment…", self)
        strip_adj_action.setObjectName("strip_adj")
        strip_adj_action.triggered.connect(self._on_strip_adjustment)
        tools_menu.addAction(strip_adj_action)

        classify_action = QAction("&Classify (Pointcept)…", self)
        classify_action.setObjectName("classify")
        classify_action.triggered.connect(self._on_classify)
        tools_menu.addAction(classify_action)

        tools_menu.addSeparator()

        ground_action = QAction("&Ground Classification…", self)
        ground_action.setObjectName("ground_classify")
        ground_action.triggered.connect(self._on_ground_classify)
        tools_menu.addAction(ground_action)

        bathy_action = QAction("&Bathymetry Processing…", self)
        bathy_action.setObjectName("bathy_process")
        bathy_action.triggered.connect(self._on_bathy_process)
        tools_menu.addAction(bathy_action)

        wsm_action = QAction("&River Water Surface Model (Centerline)…", self)
        wsm_action.setObjectName("river_water_surface_model")
        wsm_action.triggered.connect(self._on_water_surface_generator)
        tools_menu.addAction(wsm_action)

        tools_menu.addSeparator()

        ground_control_action = QAction("&Ground Control…", self)
        ground_control_action.setObjectName("ground_control")
        ground_control_action.triggered.connect(self._on_ground_control)
        tools_menu.addAction(ground_control_action)

        tools_menu.addSeparator()

        export_action = QAction("&Export Raster (DTM / DSM)…", self)
        export_action.setObjectName("export_raster")
        export_action.triggered.connect(self._on_export_raster)
        tools_menu.addAction(export_action)

        export_las_action = QAction("&Export LAS (Cut Tiles)…", self)
        export_las_action.setObjectName("export_las_tiles")
        export_las_action.triggered.connect(self._on_export_las)
        tools_menu.addAction(export_las_action)

        export_sparse_ground_action = QAction("Export &Sparse Ground (Adaptive Terrain / RealityCapture)…", self)
        export_sparse_ground_action.setObjectName("export_sparse_ground")
        export_sparse_ground_action.triggered.connect(self._on_export_sparse_ground)
        tools_menu.addAction(export_sparse_ground_action)

        export_footprints_action = QAction("&Export Tile Footprints (Shapefile / GeoPackage)…", self)
        export_footprints_action.setObjectName("export_tile_footprints")
        export_footprints_action.triggered.connect(self._on_export_tile_footprints)
        tools_menu.addAction(export_footprints_action)

        tools_menu.addSeparator()

        crs_action = QAction("&CRS / Projection…", self)
        crs_action.setObjectName("crs_projection")
        crs_action.triggered.connect(self._on_crs)
        tools_menu.addAction(crs_action)

        products_action = QAction("&Products & Feature Extraction…", self)
        products_action.setObjectName("products_extraction")
        products_action.triggered.connect(self._on_products)
        tools_menu.addAction(products_action)

        point_qc_action = QAction("&Point QC / Map Viewer…", self)
        point_qc_action.setObjectName("point_qc_viewer")
        point_qc_action.triggered.connect(self._on_point_qc)
        tools_menu.addAction(point_qc_action)

        tools_menu.addSeparator()

        analysis_action = QAction("&Processing Time Analysis…", self)
        analysis_action.setObjectName("processing_analysis")
        analysis_action.triggered.connect(self._on_processing_analysis)
        tools_menu.addAction(analysis_action)

        nodes_action = QAction("&Company Compute Nodes (Cluster)…", self)
        nodes_action.setObjectName("company_nodes")
        nodes_action.triggered.connect(self._on_company_nodes)
        tools_menu.addAction(nodes_action)

        sync_action = QAction("&Sync Project with Cloud…", self)
        sync_action.setObjectName("sync_project_cloud")
        sync_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        sync_action.triggered.connect(lambda: self._sync_project_cloud(silent=False))
        tools_menu.addAction(sync_action)

        tools_menu.addSeparator()

        settings_action = QAction("&Settings…", self)
        settings_action.triggered.connect(self._on_settings)
        tools_menu.addAction(settings_action)

        # ----- Help menu -----
        help_menu = menu_bar.addMenu("&Help")

        docs_action = QAction("&Documentation…", self)
        docs_action.setShortcut(QKeySequence("F1"))
        docs_action.triggered.connect(self._on_documentation)
        help_menu.addAction(docs_action)

        help_menu.addSeparator()

        website_action = QAction("Kabelik &Website", self)
        website_action.triggered.connect(self._on_website)
        help_menu.addAction(website_action)

        license_action = QAction("&License & Plan…", self)
        license_action.triggered.connect(self._on_license)
        help_menu.addAction(license_action)

        update_action = QAction("Check for &Updates…", self)
        update_action.triggered.connect(lambda: self._on_check_updates(manual=True))
        help_menu.addAction(update_action)

        about_action = QAction("&About", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    # ── toolbar ────────────────────────────────────────────────────

    def _setup_toolbar(self) -> None:
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        preview_btn = toolbar.addAction("Preview")
        preview_btn.setToolTip("Preview LAS/LAZ files before import (Ctrl+Shift+P)")
        preview_btn.triggered.connect(self._on_preview)

        import_btn = toolbar.addAction("Import")
        import_btn.setToolTip("Import LAS/LAZ files (Ctrl+I)")
        import_btn.triggered.connect(self._on_import)

        toolbar.addSeparator()

        filter_btn = toolbar.addAction("Filter")
        filter_btn.setToolTip("Apply noise filter to selected tiles")
        filter_btn.triggered.connect(self._on_filter)

        auto_outlier_btn = toolbar.addAction("AutoFilter")
        auto_outlier_btn.setToolTip("Automatic multi-platform adaptive outlier classification (Class 7 & 18)")
        auto_outlier_btn.triggered.connect(self._on_auto_outlier)

        strip_adj_btn = toolbar.addAction("StripAdj")
        strip_adj_btn.setToolTip("LiDAR Strip Adjustment (align overlapping flightlines via XYZ, boresight, drift)")
        strip_adj_btn.triggered.connect(self._on_strip_adjustment)

        classify_btn = toolbar.addAction("Classify")
        classify_btn.setToolTip("Run Pointcept classification on selected tiles")
        classify_btn.triggered.connect(self._on_classify)

        ground_btn = toolbar.addAction("Ground")
        ground_btn.setToolTip("Ground classification (SMRF, EP-PTD, APTD, H-PTD, DL-Hybrid)")
        ground_btn.triggered.connect(self._on_ground_classify)

        bathy_btn = toolbar.addAction("Bathy")
        bathy_btn.setToolTip("Bathymetry processing (refraction, river crop, benthic filter)")
        bathy_btn.triggered.connect(self._on_bathy_process)

        gc_btn = toolbar.addAction("GndCtrl")
        gc_btn.setToolTip("Ground control points and roof surfaces adjustment")
        gc_btn.triggered.connect(self._on_ground_control)

        toolbar.addSeparator()

        crs_btn = toolbar.addAction("CRS")
        crs_btn.setToolTip("CRS / Projection (assign, transform, height systems)")
        crs_btn.triggered.connect(self._on_crs)

        products_btn = toolbar.addAction("Products")
        products_btn.setToolTip("Products & Feature Extraction (Contours, Breaklines, Volume, Powerlines, Buildings & LODs)")
        products_btn.triggered.connect(self._on_products)

        point_qc_btn = toolbar.addAction("PointQC")
        point_qc_btn.setToolTip("Point QC & Map Viewer (raster/vector viewer, strip differences, density, spacing)")
        point_qc_btn.triggered.connect(self._on_point_qc)

        toolbar.addSeparator()

        publish_btn = toolbar.addAction("Publish")
        publish_btn.setToolTip("Publish project deliverables to cloud & get shareable client link")
        publish_btn.triggered.connect(self._on_cloud_publish)

        nodes_btn = toolbar.addAction("Nodes")
        nodes_btn.setToolTip("View Company Compute Nodes & Distributed GPU Cluster")
        nodes_btn.triggered.connect(self._on_company_nodes)

        sync_btn = toolbar.addAction("Sync")
        sync_btn.setToolTip("Sync project tile pipeline, QC reviews & colleague edits with company cloud (Ctrl+Shift+S)")
        sync_btn.triggered.connect(lambda: self._sync_project_cloud(silent=False))

    def _setup_central_widget(self) -> None:
        splitter = QSplitter(Qt.Horizontal)

        # Left panel: tile list
        self._tile_list_widget = TileListWidget()
        self._tile_list_widget.tile_selected.connect(self._on_tile_selected)
        self._tile_list_widget.open_requested.connect(self._on_tile_open)
        self._tile_list_widget.filter_requested.connect(self._on_tiles_filter)
        self._tile_list_widget.classify_requested.connect(self._on_tiles_classify)
        self._tile_list_widget.export_requested.connect(self._on_tiles_export)
        self._tile_list_widget.export_las_requested.connect(self._on_tiles_export_las)
        self._tile_list_widget.export_footprints_requested.connect(self._on_tiles_export_footprints)
        self._tile_list_widget.delete_requested.connect(self._on_tiles_delete)
        self._tile_list_widget.qc_status_changed.connect(self._on_qc_status_changed_batch)
        splitter.addWidget(self._tile_list_widget)

        # Center panel: multi-view widget
        self._multi_view = MultiViewWidget()
        self._multi_view.profile_line_defined.connect(self._on_profile_line_defined)
        # Wire profile view selection → editor
        self._multi_view._view_profile.selection_changed.connect(self._on_profile_selection)
        # Wire profile view hover → properties panel
        self._multi_view._view_profile.point_hovered.connect(self._on_point_hovered)
        # Wire profile view click → properties panel (Point Info tool)
        self._multi_view._view_profile.point_picked.connect(self._on_point_hovered)
        # Wire 3D view point pick → properties panel
        self._multi_view._view_3d.point_picked.connect(self._on_point_hovered)
        # Wire profile view width change → re-extract
        self._multi_view._view_profile.profile_width_changed.connect(self._on_profile_width_changed)

        # Apply saved tool sizes to profile view
        from .settings_dialog import load_general_settings
        settings = load_general_settings()
        self._multi_view._view_profile.set_brush_radius(settings.get("brush_radius", 2.0))
        self._multi_view._view_profile.set_rect_size(
            settings.get("rect_width", 4.0), settings.get("rect_height", 2.0))

        splitter.addWidget(self._multi_view)

        # Right panel: properties panel
        self._properties_panel = PropertiesPanel()
        self._properties_panel.classify_requested.connect(self._on_classify_selected)
        self._properties_panel.undo_requested.connect(self._on_undo)
        self._properties_panel.redo_requested.connect(self._on_redo)
        # Wire Point Info toggle → views
        self._properties_panel.point_info_toggled.connect(self._on_point_info_toggled)
        self._properties_panel.qc_status_changed.connect(self._on_properties_qc_changed)
        splitter.addWidget(self._properties_panel)

        # Proportions: 1 : 3 : 1
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 1)

        self.setCentralWidget(splitter)

    # ── status bar ─────────────────────────────────────────────────

    def _setup_status_bar(self) -> None:
        self._status_bar = self.statusBar()
        self._status_label = QLabel("Ready")
        self._status_bar.addWidget(self._status_label)

        self._worker_status_btn = QPushButton("Worker: Initializing…")
        self._worker_status_btn.setFlat(True)
        self._worker_status_btn.setCursor(Qt.PointingHandCursor)
        self._worker_status_btn.setToolTip("Company Distributed Compute Worker (Click to open Cluster dialog)")
        self._worker_status_btn.clicked.connect(self._on_company_nodes)
        self._status_bar.addPermanentWidget(self._worker_status_btn)

    def _on_worker_status_changed(self, status: str) -> None:
        if not hasattr(self, "_worker_status_btn"):
            return
        lic = get_license_manager()
        if not lic.is_logged_in:
            self._worker_status_btn.setText("Worker: Offline (Not Signed In)")
            self._worker_status_btn.setStyleSheet("color: #64748b; font-weight: normal;")
            return

        if "Processing" in status or "Busy" in status:
            self._worker_status_btn.setText(f"🟡 Worker: {status}")
            self._worker_status_btn.setStyleSheet("color: #eab308; font-weight: bold;")
        elif "Idle" in status:
            self._worker_status_btn.setText("🟢 Worker: Active (Idle)")
            self._worker_status_btn.setStyleSheet("color: #22c55e; font-weight: bold;")
        elif "Paused" in status:
            self._worker_status_btn.setText("⚪ Worker: Paused")
            self._worker_status_btn.setStyleSheet("color: #94a3b8; font-weight: normal;")
        else:
            self._worker_status_btn.setText(f"Worker: {status}")
            self._worker_status_btn.setStyleSheet("color: #0284c7; font-weight: normal;")

    def _on_worker_task_started(self, tile_id: str, job_id: int) -> None:
        self.set_status(f"⚡ Company Worker processing tile '{tile_id}' (Job #{job_id})…", timeout=10000)
        if hasattr(self, "_worker_status_btn"):
            self._worker_status_btn.setText(f"🟡 Worker: Processing '{tile_id}'")
            self._worker_status_btn.setStyleSheet("color: #eab308; font-weight: bold;")

    def _on_worker_task_finished(self, tile_id: str, job_id: int) -> None:
        self.set_status(f"✅ Company Worker completed tile '{tile_id}' (Job #{job_id})", timeout=10000)
        if hasattr(self, "_worker_status_btn"):
            self._worker_status_btn.setText("🟢 Worker: Active (Idle)")
            self._worker_status_btn.setStyleSheet("color: #22c55e; font-weight: bold;")

    def set_status(self, message: str, timeout: int = 0) -> None:
        """
        Update the status bar message.

        Args:
            message: Text to display.
            timeout: Milliseconds before the message reverts to "Ready"
                     (0 = permanent).
        """
        self._status_label.setText(message)
        if timeout > 0:
            QTimer.singleShot(timeout, lambda: self._status_label.setText("Ready"))

    # ── drag-and-drop ──────────────────────────────────────────────

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            path_obj = Path(path)
            if path_obj.is_dir():
                self._start_import(path)
            elif path_obj.suffix.lower() in (".las", ".laz"):
                # Single file — import its parent directory
                self._start_import(str(path_obj.parent))
            else:
                QMessageBox.warning(
                    self, "Unsupported File",
                    f"Cannot import '{path_obj.name}'.  Please drop a directory "
                    f"containing .las/.laz files, or a single LAS/LAZ file."
                )

    # ── keyboard shortcuts ─────────────────────────────────────

    def _register_shortcuts(self) -> None:
        """Register configurable keyboard shortcuts using QShortcut."""
        from PySide6.QtGui import QShortcut

        # Remove previously registered shortcuts
        if hasattr(self, '_registered_shortcuts'):
            for s in self._registered_shortcuts:
                s.setEnabled(False)
                s.deleteLater()
        self._registered_shortcuts = []

        scs = load_shortcuts()

        def _make(shortcut_key: str, callback):
            seq = QKeySequence(scs.get(shortcut_key, ""))
            if seq.isEmpty():
                return
            sh = QShortcut(seq, self, activated=callback)
            self._registered_shortcuts.append(sh)

        _make("sel_brush", lambda: self._multi_view._sel_mode_combo.setCurrentIndex(0))
        _make("sel_above", lambda: self._multi_view._sel_mode_combo.setCurrentIndex(1))
        _make("sel_below", lambda: self._multi_view._sel_mode_combo.setCurrentIndex(2))
        _make("sel_rectangle", lambda: self._multi_view._sel_mode_combo.setCurrentIndex(3))
        _make("sel_rect_brush", lambda: self._multi_view._sel_mode_combo.setCurrentIndex(4))
        _make("next_tile", self._tile_list_widget.select_next_tile)
        _make("prev_tile", self._tile_list_widget.select_previous_tile)

        # Quick-classify shortcuts (emit directly to properties signal handler)
        _make("classify_created", lambda: self._properties_panel.classify_requested.emit(0))
        _make("classify_unclass", lambda: self._properties_panel.classify_requested.emit(1))
        _make("classify_ground", lambda: self._properties_panel.classify_requested.emit(2))
        _make("classify_low_veg", lambda: self._properties_panel.classify_requested.emit(3))
        _make("classify_med_veg", lambda: self._properties_panel.classify_requested.emit(4))
        _make("classify_high_veg", lambda: self._properties_panel.classify_requested.emit(5))
        _make("classify_building", lambda: self._properties_panel.classify_requested.emit(6))
        _make("classify_noise", lambda: self._properties_panel.classify_requested.emit(7))
        _make("classify_model_key", lambda: self._properties_panel.classify_requested.emit(8))
        _make("classify_water", lambda: self._properties_panel.classify_requested.emit(9))
        _make("classify_rail", lambda: self._properties_panel.classify_requested.emit(10))
        _make("classify_road", lambda: self._properties_panel.classify_requested.emit(11))
        _make("classify_overlap", lambda: self._properties_panel.classify_requested.emit(12))
        _make("classify_wire_guard", lambda: self._properties_panel.classify_requested.emit(13))
        _make("classify_wire_conductor", lambda: self._properties_panel.classify_requested.emit(14))
        _make("classify_tower", lambda: self._properties_panel.classify_requested.emit(15))
        _make("classify_wire_connector", lambda: self._properties_panel.classify_requested.emit(16))
        _make("classify_bridge", lambda: self._properties_panel.classify_requested.emit(17))
        _make("classify_high_noise", lambda: self._properties_panel.classify_requested.emit(18))

    def _on_new_project(self) -> None:
        if not self._confirm_save_if_needed():
            return

        from ..licensing import get_license_manager
        from .license_dialog import LicenseDialog
        lm = get_license_manager()
        allowed, current, limit = lm.can_create_project()
        if not allowed:
            QMessageBox.warning(
                self,
                "Project Limit Reached",
                f"You have reached your current plan limit of {limit} project(s) ({current} created).\n\n"
                "To create additional projects, please upgrade or enter your License Key.",
            )
            dlg = LicenseDialog(self)
            dlg.exec()
            return

        directory = QFileDialog.getExistingDirectory(
            self, "Select Project Location"
        )
        if not directory:
            return

        # Ask for project name
        name, ok = QInputDialog.getText(
            self, "Project Name",
            "Enter a name for the project:",
            text="New Project",
        )
        if not ok or not name.strip():
            return
        name = name.strip()

        # Sanitise: replace path separators with dashes
        safe_name = name.replace("/", "-").replace("\\", "-")
        try:
            proj_dir = Path(directory) / safe_name
            self._pm.create(proj_dir, name=name)
            self._sync_db()
            self._clear_project_dirty()
            self._refresh_tile_list()
            self._add_recent_project(str(proj_dir))
            lm.register_created_project(str(proj_dir))
            self.set_status(f"Created project '{name}' in {directory}")
        except Exception as exc:
            logger.error("Failed to create project: %s", exc, exc_info=True)
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Failed to create project:\n{exc}")

    def _on_open_project(self) -> None:
        if not self._confirm_save_if_needed():
            return
        directory = QFileDialog.getExistingDirectory(
            self, "Open Project Directory"
        )
        if not directory:
            return
        try:
            self._pm.open(directory)
            self._sync_db()
            self._clear_project_dirty()
            self._refresh_tile_list()
            self._add_recent_project(directory)
            self.set_status(f"Opened project: {self._pm.metadata.get('name', directory)}")
        except Exception as exc:
            logger.error("Failed to open project: %s", exc, exc_info=True)
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Failed to open project:\n{exc}")

    def _on_save_project(self) -> None:
        if self._pm.is_open:
            if hasattr(self, "_editor") and self._editor.is_dirty:
                self.set_status("Saving open tile edits to disk…", timeout=0)
                self._editor.save_tile()
            self._pm.save()
            self._clear_project_dirty()
            self.set_status("Project saved", timeout=3000)

    def _on_import(self) -> None:
        """Launch the import wizard."""
        if not self._pm.is_open:
            QMessageBox.information(
                self, "No Project Open",
                "Please create or open a project before importing data."
            )
            return

        wizard = ImportWizard(self._tm, parent=self)
        if wizard.exec() == ImportWizard.Accepted:
            tile_ids = wizard.imported_tile_ids
            self._refresh_tile_list()
            self._mark_project_dirty()
            self.set_status(f"Imported {len(tile_ids)} tile(s)", timeout=5000)

    def _on_preview(self) -> None:
        """Open the standalone LAS/LAZ preview dialog."""
        if self._preview_dlg is not None:
            self._preview_dlg.close()
            self._preview_dlg = None
        self._preview_dlg = PreviewDialog(parent=self)
        self._preview_dlg.import_requested.connect(self._on_preview_import)
        self._preview_dlg.destroyed.connect(lambda: setattr(self, '_preview_dlg', None))
        self._preview_dlg.show()  # non-modal — user can keep interacting with main window

    def _on_preview_import(self, file_paths: list) -> None:
        """Handle import request from the preview dialog.

        Groups files by parent directory and launches the ImportWizard
        for each unique directory.
        """
        if not self._pm.is_open:
            QMessageBox.information(
                self, "No Project Open",
                "Please create or open a project before importing data."
            )
            return

        # Group files by parent directory
        dirs: dict[str, list[Path]] = defaultdict(list)
        for p in file_paths:
            dirs[str(p.parent)].append(p)

        # For now, import each unique directory via the wizard
        for directory in dirs:
            wizard = ImportWizard(self._tm, parent=self, preselected_dir=directory)
            if wizard.exec() == ImportWizard.Accepted:
                self._refresh_tile_list()
                self._mark_project_dirty()
                self.set_status(
                    f"Imported {len(wizard.imported_tile_ids)} tile(s) from "
                    f"{Path(directory).name}", timeout=5000
                )

    def _on_auto_outlier(self) -> None:
        """Open the Automatic Adaptive Outlier Classification dialog for selected tiles."""
        selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return
        self._multi_view.clear()
        from .adaptive_outlier_dialog import AdaptiveOutlierDialog
        dialog = AdaptiveOutlierDialog(self._tm, self._db, selected, parent=self)
        dialog.classification_applied.connect(self._refresh_tile_list)
        dialog.classification_applied.connect(lambda: self._sync_project_cloud(silent=True))
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _on_filter(self) -> None:
        """Open the noise filter dialog for selected tiles."""
        selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        # Clear the 3D view before filtering — Open3D background render
        # threads crash if they're still running during LAS file writes.
        self._multi_view.clear()

        dialog = FilterDialog(self._tm, selected, parent=self)
        dialog.filter_applied.connect(self._on_filter_applied)
        dialog.distributed_completed.connect(self._refresh_tile_list)
        dialog.distributed_completed.connect(lambda: self._sync_project_cloud(silent=True))
        try:
            dialog.exec()
        finally:
            dialog.cleanup()
            dialog.deleteLater()

    def _on_filter_applied(self, tile_ids: list, pipeline: list) -> None:
        """Apply a filter pipeline to the selected tiles in parallel
        with batch loading to avoid exhausting RAM on large projects."""
        from ..noise_filter import FilterWorker
        from ..gui.settings_dialog import load_general_settings
        import time as _time

        # Generate a batch ID for this processing run
        self._filter_batch_id = f"filter_{_time.strftime('%Y%m%d_%H%M%S')}"

        # Capture tile manager for thread-safe loading in worker
        tm = self._tm

        def _loader(tile_id: str):
            return tm.load_tile_points_full(tile_id)

        settings = load_general_settings()
        workers = settings.get("filter_workers", 4)

        # Progress dialog
        from PySide6.QtWidgets import QProgressDialog
        self._filter_progress = QProgressDialog(
            f"Filtering {len(tile_ids)} tile(s) with {workers} workers…",
            "Cancel", 0, len(tile_ids), self,
        )
        self._filter_progress.setWindowModality(Qt.WindowModal)
        self._filter_progress.setMinimumDuration(500)
        self._filter_progress.canceled.connect(self._on_filter_canceled)

        self._filter_worker = FilterWorker(tile_ids, pipeline, _loader, workers, self)
        self._filter_worker.progress.connect(self._on_filter_progress)
        self._filter_worker.tile_done.connect(self._on_filter_tile_done)
        self._filter_worker.finished_all.connect(self._on_filter_finished)
        self._filter_worker.error_occurred.connect(self._on_filter_error)
        self._filter_worker.start()

    def _on_filter_canceled(self):
        if hasattr(self, '_filter_worker') and self._filter_worker.isRunning():
            # Graceful: stop loading new tiles, finish in-flight ones.
            # _on_filter_finished will close the progress dialog.
            self._filter_worker.cancel()

    def _on_filter_progress(self, msg: str, pct: float):
        if hasattr(self, '_filter_progress'):
            self._filter_progress.setLabelText(msg)
            self._filter_progress.setValue(int(pct))

    def _on_filter_tile_done(self, tile_id: str, duration: float = 0.0, point_count: int = 0):
        """Write filtered tile: extract noise to tiles/noise/, keep clean points in tile."""
        if not hasattr(self, '_filter_worker'):
            return
        for tid, keep in self._filter_worker._results:
            if tid == tile_id:
                break
        else:
            return

        data = self._tm.load_tile_points_full(tile_id)
        if data is None:
            return
        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return

        from ..tile_manager import _write_las_file, _read_las_header_template

        n_total = len(data["x"])
        n_noise = int((~keep).sum())
        n_kept = int(keep.sum())

        if n_noise == 0:
            logger.info("Filter on %s: no noise points found", tile_id)
            self._tm.update_tile_status(tile_id, TileStatus.FILTERED)
            self._tile_list_widget.update_tile_status(tile_id, TileStatus.FILTERED)
            self._mark_project_dirty()
            # Record processing time even for zero-noise results
            if duration > 0:
                try:
                    with self._db.connect() as conn:
                        self._db.record_processing_time(
                            conn, tile_id, "filter",
                            duration_seconds=duration,
                            point_count=n_total,
                            params={"kept": n_kept, "noise": 0, "pipeline": self._filter_worker._pipeline},
                            batch_id=getattr(self, '_filter_batch_id', None),
                        )
                except Exception as exc:
                    logger.warning("Failed to record filter timing for %s: %s", tile_id, exc)
            return

        # Snapshot header template from original file
        las_path = tiles_dir / tile_info["filename"]
        try:
            header_template = _read_las_header_template(las_path)
        except Exception:
            header_template = None
            logger.warning("Could not read header template from %s — using fallback", las_path)

        # Helper: subset a data dict by boolean mask
        def _subset(d: dict, mask: np.ndarray) -> dict:
            return {k: v[mask] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == n_total}

        def _subset_extra_dims(d: dict, mask: np.ndarray) -> Optional[dict]:
            ed = d.get("extra_dims")
            if not ed:
                return None
            return {
                k: v[mask]
                for k, v in ed.items()
                if isinstance(v, np.ndarray) and len(v) == n_total
            }

        # ── Save noise points to tiles/noise/{tile_id}_noise.las ─────
        noise_dir = tiles_dir / "noise"
        noise_dir.mkdir(parents=True, exist_ok=True)
        noise_name = Path(tile_info["filename"]).stem + "_noise.las"
        noise_path = noise_dir / noise_name

        noise_data = _subset(data, ~keep)
        _write_las_file(
            noise_path,
            noise_data["x"], noise_data["y"], noise_data["z"],
            classes=noise_data.get("classification"),
            intensities=noise_data.get("intensity"),
            return_numbers=noise_data.get("return_number"),
            num_returns=noise_data.get("num_returns"),
            point_source_ids=noise_data.get("point_source_id"),
            gps_times=noise_data.get("gps_time"),
            scan_angle_ranks=noise_data.get("scan_angle_rank"),
            scan_direction_flags=noise_data.get("scan_direction_flag"),
            edge_of_flight_lines=noise_data.get("edge_of_flight_line"),
            user_data_array=noise_data.get("user_data"),
            reds=noise_data.get("red"),
            greens=noise_data.get("green"),
            blues=noise_data.get("blue"),
            key_points=noise_data.get("key_point"),
            synthetics=noise_data.get("synthetic"),
            withhelds=noise_data.get("withheld"),
            overlaps=noise_data.get("overlap"),
            header_template=header_template,
            extra_dims=_subset_extra_dims(data, ~keep),
        )
        logger.info("Noise file saved: %s (%d points)", noise_path, n_noise)

        # ── Register noise tile in database ──────────────────────────
        noise_tile_id = f"{tile_id}_noise"
        noise_filename = f"noise/{noise_name}"
        try:
            with self._db.connect() as conn:
                self._db.insert_tile(
                    conn,
                    tile_id=noise_tile_id,
                    filename=noise_filename,
                    bbox=(float(noise_data["x"].min()), float(noise_data["y"].min()),
                          float(noise_data["x"].max()), float(noise_data["y"].max())),
                    point_count=n_noise,
                    flight_line=tile_info.get("flight_line", 0),
                    scanner=tile_info.get("scanner", ''),
                    all_scanners=json.loads(tile_info.get("all_scanners", "[]"))
                        if isinstance(tile_info.get("all_scanners"), str) else tile_info.get("all_scanners", []),
                    sensor_type=tile_info.get("sensor_type", ''),
                    flightline_sensor_types=json.loads(tile_info.get("flightline_sensor_types", "{}"))
                        if isinstance(tile_info.get("flightline_sensor_types"), str) else tile_info.get("flightline_sensor_types", {}),
                    crs_epsg=tile_info.get("crs_epsg"),
                    crs_wkt=tile_info.get("crs_wkt"),
                    status=TileStatus.NOISE,
                    filter_params={"source_tile": tile_id, "filter": "isolated"},
                )
            logger.info("Noise tile registered: %s", noise_tile_id)
        except Exception as exc:
            logger.warning("Failed to register noise tile in DB: %s", exc)

        # ── Write kept (clean) points back to the original tile ──────
        keep_data = _subset(data, keep)
        _write_las_file(
            las_path,
            keep_data["x"], keep_data["y"], keep_data["z"],
            classes=keep_data.get("classification"),
            intensities=keep_data.get("intensity"),
            return_numbers=keep_data.get("return_number"),
            num_returns=keep_data.get("num_returns"),
            point_source_ids=keep_data.get("point_source_id"),
            gps_times=keep_data.get("gps_time"),
            scan_angle_ranks=keep_data.get("scan_angle_rank"),
            scan_direction_flags=keep_data.get("scan_direction_flag"),
            edge_of_flight_lines=keep_data.get("edge_of_flight_line"),
            user_data_array=keep_data.get("user_data"),
            reds=keep_data.get("red"),
            greens=keep_data.get("green"),
            blues=keep_data.get("blue"),
            key_points=keep_data.get("key_point"),
            synthetics=keep_data.get("synthetic"),
            withhelds=keep_data.get("withheld"),
            overlaps=keep_data.get("overlap"),
            header_template=header_template,
            extra_dims=_subset_extra_dims(data, keep),
        )

        # Update tile status
        self._tm.update_tile_status(tile_id, TileStatus.FILTERED)
        self._tile_list_widget.update_tile_status(tile_id, TileStatus.FILTERED)
        self._mark_project_dirty()
        logger.info("Filtered %s: %d kept, %d noise → %s", tile_id, n_kept, n_noise, noise_name)

        # Record processing time
        if duration > 0:
            try:
                with self._db.connect() as conn:
                    self._db.record_processing_time(
                        conn, tile_id, "filter",
                        duration_seconds=duration,
                        point_count=n_total,
                        params={"kept": n_kept, "noise": n_noise, "pipeline": self._filter_worker._pipeline},
                        batch_id=getattr(self, '_filter_batch_id', None),
                    )
            except Exception as exc:
                logger.warning("Failed to record filter timing for %s: %s", tile_id, exc)

    def _on_filter_finished(self, tile_ids: list, keep_masks: list):
        self._refresh_tile_list()
        n = len(tile_ids)
        self.set_status(f"Filter applied to {n} tile(s)", timeout=5000)
        if hasattr(self, '_filter_progress'):
            self._filter_progress.close()

        # If a filtered tile is currently open in the editor, close it
        # so the user re-opens the freshly-written file.
        # Defer the view clear to avoid Open3D segfaults from pending
        # background render operations.
        open_tid = self._editor.tile_id
        if open_tid is not None and open_tid in tile_ids:
            self._editor.close_tile()
            self._profile_start = None
            self._profile_end = None
            self._dtm_ref_distances = None
            self._dtm_ref_elevations = None
            # Defer clear to next event-loop iteration so any in-flight
            # Open3D render operations complete first.
            def _safe_clear():
                if self._editor.tile_id is None:
                    self._multi_view.clear()
            QTimer.singleShot(0, _safe_clear)
            self.set_status(
                f"Filter applied — tile '{open_tid}' was updated. "
                f"Re-open it to continue editing.",
                timeout=8000,
            )

    def _on_filter_error(self, msg: str):
        logger.error("Filter error: %s", msg)
        self.set_status(f"Filter error: {msg}", timeout=5000)

    def _on_classify(self) -> None:
        """Open the Pointcept classification dialog."""
        selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        dialog = ClassificationDialog(self._tm, self._db, selected, parent=self)
        dialog.finished.connect(lambda: self._refresh_tile_list())
        dialog.finished.connect(lambda: self._sync_project_cloud(silent=True))
        dialog.exec()

    def _on_ground_classify(self) -> None:
        """Open the ground classification dialog for the selected tiles."""
        selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return

        # Build small, picklable job descriptors for the worker processes.
        jobs = []
        for tid in selected:
            tile_info = self._db.get_tile(tid)
            if tile_info is None:
                continue
            las_path = tiles_dir / tile_info["filename"]
            if not las_path.is_file():
                continue
            fl_raw = tile_info.get("flightline_sensor_types", "{}")
            try:
                fl_map = json.loads(fl_raw) if isinstance(fl_raw, str) else fl_raw
            except Exception:
                fl_map = {}
            jobs.append({
                "tile_id": tid,
                "las_path": str(las_path),
                "flightline_sensor_types": fl_map or {},
            })

        if not jobs:
            QMessageBox.information(
                self, "No Tiles",
                "No readable LAS files found for the selected tiles."
            )
            return

        from .ground_classify_dialog import GroundClassifyDialog
        dlg = GroundClassifyDialog(jobs=jobs, db=self._db, parent=self)
        dlg.tile_processed.connect(self._on_ground_tile_done)
        dlg.ground_applied.connect(self._on_ground_all_saved)
        dlg.exec()

    def _on_ground_tile_done(self, tile_id: str, result: dict) -> None:
        """Update status after a worker process has written a tile."""
        # Nothing changed for tiles without matching source-class points.
        if result.get("n_affected", 0) == 0:
            return

        out_path = result.get("out_path")
        tiles_dir = self._pm.tiles_dir
        if out_path and tiles_dir is not None:
            rel_path = Path(out_path)
            try:
                rel_path = rel_path.relative_to(tiles_dir)
            except ValueError:
                pass
            with self._db.connect() as conn:
                self._db.update_filename(
                    conn, tile_id, rel_path.as_posix(), TileStatus.GROUND
                )

        self._tile_list_widget.update_tile_status(tile_id, TileStatus.GROUND)
        self._mark_project_dirty()

    def _on_ground_all_saved(self) -> None:
        """Called when all ground-classified tiles have been processed."""
        if self._editor.tile_id:
            reload_data = self._tm.load_tile_points_full(self._editor.tile_id)
            if reload_data:
                self._multi_load_for_edit(reload_data)
        self._refresh_tile_list()
        self._regenerate_dtm()

    def _on_bathy_process(self) -> None:
        """Open the bathymetry processing dialog for selected tiles."""
        selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        tile_info = self._db.get_tile(selected[0])
        scanner = tile_info.get("scanner", '') if tile_info else ''
        sensor_type = tile_info.get("sensor_type", '') if tile_info else ''
        data_epsg = tile_info.get("crs_epsg") if tile_info else None

        from .bathy_dialog import BathyDialog
        dlg = BathyDialog(tile_ids=selected,
                          scanner=scanner, sensor_type=sensor_type,
                          parent=self, data_epsg=data_epsg)
        dlg.tile_save_requested.connect(self._save_bathy_tile)
        dlg.bathy_applied.connect(self._on_bathy_all_saved)
        dlg.exec()

    def _on_bathy_all_saved(self) -> None:
        """Called when all bathy tiles have been saved."""
        if self._editor.tile_id:
            reload_data = self._tm.load_tile_points_full(self._editor.tile_id)
            if reload_data:
                self._multi_load_for_edit(reload_data)
        self._refresh_tile_list()
        self._regenerate_dtm()

    def _on_water_surface_generator(self) -> None:
        """Open the interactive river centerline water surface generator dialog."""
        if not self._project:
            QMessageBox.information(self, "No Project", "Please open a project first.")
            return

        all_tiles = self._db.get_all_tiles() if self._db else []
        # Filter out _noise tiles
        non_noise_tiles = [t for t in all_tiles if "_noise" not in t.get("id", "")]
        base_tiles = non_noise_tiles if non_noise_tiles else all_tiles

        if not base_tiles:
            QMessageBox.information(self, "No Tiles", "No tiles available in project.")
            return

        # Determine CRS EPSG from tiles or project metadata
        data_epsg = None
        for t in base_tiles:
            if t.get("crs_epsg"):
                try:
                    data_epsg = int(t["crs_epsg"])
                    break
                except (ValueError, TypeError):
                    pass
        if data_epsg is None and hasattr(self._project, "crs_epsg") and self._project.crs_epsg:
            try:
                data_epsg = int(self._project.crs_epsg)
            except (ValueError, TypeError):
                pass

        # Compute full project bounding box across tiles
        min_xs = [t["bbox_min_x"] for t in base_tiles if t.get("bbox_min_x") is not None]
        min_ys = [t["bbox_min_y"] for t in base_tiles if t.get("bbox_min_y") is not None]
        max_xs = [t["bbox_max_x"] for t in base_tiles if t.get("bbox_max_x") is not None]
        max_ys = [t["bbox_max_y"] for t in base_tiles if t.get("bbox_max_y") is not None]
        project_bbox = (min(min_xs), min(min_ys), max(max_xs), max(max_ys)) if min_xs else None

        user_selected = self._tile_list_widget.get_selected_tile_ids()
        user_selected = [tid for tid in user_selected if "_noise" not in tid]

        def _get_target_tile_ids(centerline_verts=None):
            # If user selected a specific subset of tiles, respect user's explicit selection
            if user_selected and len(user_selected) < len(base_tiles):
                return user_selected

            # If centerline is provided, find tiles that intersect the river corridor (60m buffer)
            if centerline_verts is not None and len(centerline_verts) >= 2:
                c_verts = np.asarray(centerline_verts, dtype=np.float64)
                intersecting = []
                for t in base_tiles:
                    tid = t["id"]
                    x0 = t.get("bbox_min_x")
                    y0 = t.get("bbox_min_y")
                    x1 = t.get("bbox_max_x")
                    y1 = t.get("bbox_max_y")
                    if None in (x0, y0, x1, y1):
                        continue
                    dx = np.maximum(0.0, np.maximum(x0 - c_verts[:, 0], c_verts[:, 0] - x1))
                    dy = np.maximum(0.0, np.maximum(y0 - c_verts[:, 1], c_verts[:, 1] - y1))
                    if float(np.min(np.hypot(dx, dy))) <= 60.0:
                        intersecting.append(tid)
                if intersecting:
                    return intersecting

            # Fallback if no centerline yet: first 20 tiles
            return [t["id"] for t in base_tiles[:20]]

        def _loader(centerline_verts=None):
            import laspy

            tids = _get_target_tile_ids(centerline_verts)
            if not tids:
                return {}

            # Hard memory budget (~6M points ≈ 200 MB RAM total instead of 30+ GB on dense 1,500 pts/m² surveys)
            MAX_TOTAL_PTS = 6_000_000
            per_tile_cap = max(25_000, MAX_TOTAL_PTS // max(1, len(tids)))
            keep_keys = ("x", "y", "z", "sensor_type", "classification", "intensity")
            combined = {k: [] for k in keep_keys}

            c_verts = None
            if centerline_verts is not None and len(centerline_verts) >= 2:
                c_verts = np.asarray(centerline_verts, dtype=np.float64)

            tile_meta_map = {t["id"]: t for t in base_tiles}
            tiles_dir = self._pm.tiles_dir

            for tid in tids:
                # Stream directly from LAS without bloating TileManager._point_cache
                t_info = tile_meta_map.get(tid) or {}
                las_path = (tiles_dir / t_info["filename"]) if (tiles_dir and t_info.get("filename")) else None
                if las_path is None or not las_path.is_file():
                    data = self._tm.load_tile_points_full(tid)
                    if not data or "x" not in data or len(data["x"]) == 0:
                        continue
                    xs = np.asarray(data["x"], dtype=np.float64)
                    ys = np.asarray(data["y"], dtype=np.float64)
                    zs = np.asarray(data["z"], dtype=np.float64)
                    cls = np.asarray(data.get("classification", np.zeros(len(xs), dtype=np.uint8)), dtype=np.uint8)
                    intens = np.asarray(data.get("intensity", np.zeros(len(xs), dtype=np.uint16)), dtype=np.uint16)
                    st = np.asarray(data.get("sensor_type", np.ones(len(xs), dtype=np.uint8)), dtype=np.uint8)
                else:
                    try:
                        las = laspy.read(str(las_path))
                    except Exception:
                        continue
                    n_raw = len(las.x)
                    if n_raw == 0:
                        continue
                    # Pre-stride ultra-dense tiles (> 2M pts) before float64 conversion to keep peak RAM tiny
                    pre_step = max(1, n_raw // max(per_tile_cap * 3, 400_000))
                    xs = np.asarray(las.x[::pre_step], dtype=np.float64)
                    ys = np.asarray(las.y[::pre_step], dtype=np.float64)
                    zs = np.asarray(las.z[::pre_step], dtype=np.float64)
                    cls = (
                        np.asarray(las.classification[::pre_step], dtype=np.uint8)
                        if hasattr(las, "classification") else np.zeros(len(xs), dtype=np.uint8)
                    )
                    intens = (
                        np.asarray(las.intensity[::pre_step], dtype=np.uint16)
                        if hasattr(las, "intensity") else np.zeros(len(xs), dtype=np.uint16)
                    )
                    # Derive sensor_type (1=topo, 2=bathy) from DB flightline_sensor_types or tile sensor_type
                    st = np.ones(len(xs), dtype=np.uint8)
                    fl_raw = t_info.get("flightline_sensor_types")
                    if fl_raw and hasattr(las, "point_source_id"):
                        try:
                            import json as _json
                            fl_map = _json.loads(fl_raw) if isinstance(fl_raw, str) else fl_raw
                            bathy_sids = [int(k) for k, v in (fl_map or {}).items() if "bathy" in str(v).lower()]
                            if bathy_sids:
                                ps = np.asarray(las.point_source_id[::pre_step], dtype=np.uint16)
                                st[np.isin(ps, np.array(bathy_sids, dtype=np.uint16))] = 2
                        except Exception:
                            pass
                    elif str(t_info.get("sensor_type", "")).lower() == "bathy":
                        st[:] = 2
                    del las

                # Exclude noise classes (7, 18) and clip spatially to 65 m corridor around centerline
                keep = (cls != 7) & (cls != 18)
                if c_verts is not None and np.any(keep):
                    # Coarse bbox clip around centerline vertices (+65 m)
                    c_min_x, c_max_x = float(c_verts[:, 0].min()) - 65.0, float(c_verts[:, 0].max()) + 65.0
                    c_min_y, c_max_y = float(c_verts[:, 1].min()) - 65.0, float(c_verts[:, 1].max()) + 65.0
                    keep &= (xs >= c_min_x) & (xs <= c_max_x) & (ys >= c_min_y) & (ys <= c_max_y)
                if not np.any(keep):
                    continue

                xs, ys, zs, cls, intens, st = xs[keep], ys[keep], zs[keep], cls[keep], intens[keep], st[keep]
                n_kept = len(xs)
                if n_kept > per_tile_cap:
                    step = max(1, n_kept // per_tile_cap)
                    xs, ys, zs = xs[::step], ys[::step], zs[::step]
                    cls, intens, st = cls[::step], intens[::step], st[::step]

                combined["x"].append(xs)
                combined["y"].append(ys)
                combined["z"].append(zs)
                combined["sensor_type"].append(st)
                combined["classification"].append(cls)
                combined["intensity"].append(intens)

            if not combined["x"]:
                return {}
            return {k: np.concatenate(v) for k, v in combined.items()}

        from .water_surface_dialog import WaterSurfaceDialog
        dlg = WaterSurfaceDialog(
            project_dir=self._project.root_dir,
            load_points_func=_loader,
            data_epsg=data_epsg,
            project_bbox=project_bbox,
            parent=self,
        )
        dlg.exec()

    def _save_bathy_tile(self, tile_id: str, result: dict) -> None:
        """Write bathy-processed data to tiles/bathy/<tile>_bathy.las."""
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return

        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return

        source_path = tiles_dir / tile_info["filename"]
        if not source_path.is_file():
            return

        import laspy

        # Read the source file to get a header template (VLRs / point format).
        with laspy.open(source_path) as reader:
            extra_dims = []
            try:
                extra_dims = list(reader.header.point_format.extra_dimensions)
            except AttributeError:
                pass
            header_template = {
                "version": reader.header.version,
                "point_format_id": reader.header.point_format.id,
                "vlrs": list(reader.header.vlrs),
                "extra_dimensions": extra_dims,
                "x_scale": reader.header.x_scale,
                "y_scale": reader.header.y_scale,
                "z_scale": reader.header.z_scale,
            }

        # Bathy results live in <tiles>/bathy — never overwrite the source tile.
        bathy_dir = tiles_dir / "bathy"
        bathy_dir.mkdir(parents=True, exist_ok=True)
        bathy_name = Path(tile_info["filename"]).stem + "_bathy.las"
        bathy_path = bathy_dir / bathy_name

        from ..tile_manager import _write_las_file
        _write_las_file(
            bathy_path,
            result["x"], result["y"], result["z"],
            classes=result.get("classification"),
            intensities=result.get("intensity"),
            return_numbers=result.get("return_number"),
            num_returns=result.get("num_returns"),
            point_source_ids=result.get("point_source_id"),
            gps_times=result.get("gps_time"),
            scan_angle_ranks=result.get("scan_angle_rank"),
            scan_direction_flags=result.get("scan_direction_flag"),
            edge_of_flight_lines=result.get("edge_of_flight_line"),
            user_data_array=result.get("user_data"),
            reds=result.get("red"),
            greens=result.get("green"),
            blues=result.get("blue"),
            key_points=result.get("key_point"),
            synthetics=result.get("synthetic"),
            withhelds=result.get("withheld"),
            overlaps=result.get("overlap"),
            header_template=header_template,
            extra_dims=result.get("extra_dims"),
        )

        new_count = len(result["x"])
        with self._db.connect() as conn:
            self._db.update_point_count(conn, tile_id, new_count)
            self._db.update_filename(
                conn, tile_id, f"bathy/{bathy_name}", TileStatus.BATHY
            )
            try:
                self._db.record_processing_time(
                    conn, tile_id, "bathy", duration_seconds=0.0, point_count=new_count
                )
            except Exception:
                pass

        self._tile_list_widget.update_tile_status(tile_id, TileStatus.BATHY)
        self._mark_project_dirty()

    def _write_tile_data_to_las(self, tile_id: str, data: dict) -> bool:
        """Write an in-memory tile data dict back to its LAS file.

        Preserves the original header template / VLRs / extra dimensions and
        updates the tile bbox + point count in the database afterwards.
        """
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None or self._pm.tiles_dir is None:
            return False
        las_path = self._pm.tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return False

        from ..tile_manager import _read_las_header_template, _write_las_file

        try:
            header_template = _read_las_header_template(las_path)
        except Exception:
            header_template = None

        _write_las_file(
            las_path,
            data["x"], data["y"], data["z"],
            classes=data.get("classification"),
            intensities=data.get("intensity"),
            return_numbers=data.get("return_number"),
            num_returns=data.get("num_returns"),
            point_source_ids=data.get("point_source_id"),
            gps_times=data.get("gps_time"),
            scan_angle_ranks=data.get("scan_angle_rank"),
            scan_angles=data.get("scan_angle"),
            scan_direction_flags=data.get("scan_direction_flag"),
            edge_of_flight_lines=data.get("edge_of_flight_line"),
            user_data_array=data.get("user_data"),
            reds=data.get("red"),
            greens=data.get("green"),
            blues=data.get("blue"),
            key_points=data.get("key_point"),
            synthetics=data.get("synthetic"),
            withhelds=data.get("withheld"),
            overlaps=data.get("overlap"),
            header_template=header_template,
            extra_dims=data.get("extra_dims"),
        )

        bbox = (
            float(data["x"].min()), float(data["y"].min()),
            float(data["x"].max()), float(data["y"].max()),
        )
        with self._db.connect() as conn:
            self._db.update_tile_bbox(conn, tile_id, bbox, point_count=len(data["x"]))
        return True

    def _on_strip_adjustment(self) -> None:
        """Open the Strip Adjustment dialog to align overlapping flightlines."""
        if not self._tm or not self._db:
            QMessageBox.information(
                self, "No Project",
                "Please open or create a project first before running Strip Adjustment.",
            )
            return

        from .strip_adjustment_dialog import StripAdjustmentDialog
        proj_dir = str(self._pm.project_root) if self._pm and self._pm.project_root else "."
        selected_tids = self._tile_list_widget.get_selected_tile_ids()
        dlg = StripAdjustmentDialog(
            tile_manager=self._tm,
            database=self._db,
            project_dir=proj_dir,
            tile_ids=selected_tids if selected_tids else None,
            parent=self,
        )
        dlg.adjustment_applied.connect(self._on_strip_adjustment_applied)
        dlg.exec_()

    def _on_strip_adjustment_applied(self, results: dict) -> None:
        """Handler called after strip adjustment is applied to project tiles."""
        self._mark_project_dirty()
        if self._editor.tile_id is not None:
            data = self._tm.load_tile_points_full(self._editor.tile_id)
            if data is not None:
                self._multi_load_for_edit(data)
        self._regenerate_dtm()
        init_rmse = results.get("initial_rmse", 0.0)
        final_rmse = results.get("final_rmse", 0.0)
        self.set_status(
            f"Strip adjustment applied: Overlap RMSE reduced from {init_rmse:.3f} m to {final_rmse:.3f} m.",
            timeout=8000,
        )

    def _on_ground_control(self) -> None:
        """Open the Ground Control dialog for selected tiles."""
        tile_ids = self._tile_list_widget.get_selected_tile_ids()
        if not tile_ids:
            tile_ids = [self._editor.tile_id] if self._editor.tile_id else []

        if not tile_ids:
            QMessageBox.information(self, "No Tiles",
                                    "Please select tiles in the tile list or open a tile first.")
            return

        # Determine a representative EPSG from the first tile with CRS info or project CRS
        data_epsg = None
        for tid in tile_ids:
            info = self._db.get_tile(tid)
            if info and info.get("crs_epsg"):
                data_epsg = info.get("crs_epsg")
                break
        if not data_epsg and self._db:
            proj_crs = self._db.get_project_crs()
            if proj_crs and proj_crs.get("epsg"):
                data_epsg = proj_crs.get("epsg")

        dlg = GroundControlDialog(
            {}, parent=self, data_epsg=data_epsg,
            tile_ids=tile_ids,
            current_tile_id=self._editor.tile_id,
            tile_manager=self._tm,
            database=self._db,
        )
        dlg.shift_applied.connect(self._apply_ground_control_shift)
        dlg.visualize_point.connect(self._on_visualize_control_point)

        # Non-modal so the user can interact with the 3-D view while the
        # dialog is open (essential for the "Go To in 3-D View" check).
        if self._ground_control_dlg is not None:
            self._ground_control_dlg.close()
            self._ground_control_dlg = None
        self._ground_control_dlg = dlg
        dlg.destroyed.connect(
            lambda: setattr(self, "_ground_control_dlg", None)
        )
        dlg.show()

    def _apply_ground_control_shift(
        self, dx: float, dy: float, dz: float, tile_ids: Optional[list] = None
    ) -> None:
        """Apply an XYZ shift to the specified tile(s) based on ground control results."""
        if not tile_ids:
            tile_ids = [self._editor.tile_id] if self._editor.tile_id else []

        if not tile_ids:
            QMessageBox.warning(self, "No Tiles", "No tiles specified to apply ground control shift.")
            return

        n_tiles = len(tile_ids)
        progress = None
        if n_tiles > 1:
            from PySide6.QtWidgets import QProgressDialog, QWidget
            parent = self if isinstance(self, QWidget) else None
            progress = QProgressDialog(
                f"Applying ground control shift to {n_tiles} tile(s)…",
                "Cancel", 0, n_tiles, parent
            )
            progress.setWindowTitle("Applying Ground Control Shift")
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(300)
            progress.show()

        applied_count = 0
        failed_tiles = []
        mag = float(np.sqrt(dx*dx + dy*dy + dz*dz))

        try:
            for idx, tid in enumerate(tile_ids):
                if progress:
                    progress.setValue(idx)
                    progress.setLabelText(f"Shifting tile {idx + 1}/{n_tiles}: {tid}…")
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        break

                data = self._tm.load_tile_points_full(tid)
                if data is None:
                    failed_tiles.append(tid)
                    continue

                # Apply XYZ shift
                data["x"] = data["x"] + dx
                data["y"] = data["y"] + dy
                data["z"] = data["z"] + dz

                if not self._write_tile_data_to_las(tid, data):
                    failed_tiles.append(tid)
                    continue

                applied_count += 1
                self._tile_list_widget.update_tile_status(tid, TileStatus.EDITED)

                # If this is the currently open tile in editor, refresh active 3D view
                if tid == self._editor.tile_id:
                    self._editor.open_tile(tid)
                    self._multi_load_for_edit(data)

            if progress:
                progress.setValue(n_tiles)

            if applied_count > 0:
                self._mark_project_dirty()
                self._regenerate_dtm()

            if dx == 0.0 and dy == 0.0:
                msg = f"Ground control Z shift ({dz:+.3f} m) applied to {applied_count} tile(s)."
            else:
                msg = (
                    f"Ground control XYZ shift applied to {applied_count} tile(s): "
                    f"({dx:+.3f}, {dy:+.3f}, {dz:+.3f}) m, |Shift|={mag:.3f} m"
                )

            self.set_status(msg, timeout=8000)

            if failed_tiles:
                QMessageBox.warning(
                    self, "Partial Shift",
                    f"Ground control shift was applied to {applied_count} tile(s).\n\n"
                    f"Failed to update {len(failed_tiles)} tile(s):\n"
                    f"{', '.join(failed_tiles[:10])}"
                )
        except Exception as exc:
            logger.exception("Failed to apply ground control shift")
            QMessageBox.critical(self, "Shift Failed", str(exc))

    def _on_visualize_control_point(self, x: float, y: float, z: float,
                                    cloud_z: Optional[float] = None,
                                    label: str = "GCP") -> None:
        """
        Navigate the 3-D view to a control point and mark it.

        Non-destructive: if the point is already inside the loaded point
        cloud, the camera simply pans/zooms to it and a precision marker
        and vertical error needle are dropped. Only when the point lies
        outside the current view is the containing tile loaded into the 3-D
        view first.
        """
        if self._db is None or self._tm is None:
            return

        view_3d = self._multi_view._view_3d

        if cloud_z is not None and z is not None:
            dz = z - cloud_z
            status_txt = (
                f"Visual check: \"{label}\" @ ({x:.2f}, {y:.2f}) | "
                f"GCP Z: {z:.3f} m | Cloud Z: {cloud_z:.3f} m | ΔZ: {dz:+.3f} m"
            )
        else:
            status_txt = f"Visual check: \"{label}\" @ ({x:.2f}, {y:.2f}) | Z: {z:.3f} m"

        # Fast path — the point is already visible; just move the camera.
        if view_3d.has_geometry and view_3d.contains_world_xy(x, y, margin=15.0):
            view_3d.focus_on_point(x, y, z, cloud_z=cloud_z, label=label)
            self.set_status(status_txt, timeout=7000)
            return

        # The point is outside the current view — load the tile that covers it.
        tile_ids = [
            info.get("id") for info in self._db.get_tiles_in_bbox(x, y, x, y)
            if info.get("id")
        ]
        if not tile_ids:
            # Check with a 10m tolerance margin
            tile_ids = [
                info.get("id") for info in self._db.get_tiles_in_bbox(x - 10.0, y - 10.0, x + 10.0, y + 10.0)
                if info.get("id")
            ]
        if not tile_ids:
            self.set_status(
                f"Visual check: point \"{label}\" at ({x:.2f}, {y:.2f}) is outside all project tiles",
                timeout=5000,
            )
            QMessageBox.warning(
                self,
                "Point Outside Project Extent",
                f"Control point '{label}' at ({x:.2f}, {y:.2f}) does not lie within any LiDAR tile in the project.\n\n"
                f"Please check that the coordinate system (EPSG) and column mapping (X/Y) are correct.\n"
                f"If Easting and Northing are reversed, click '⇄ Swap X & Y' in the Ground Control dialog.",
            )
            return

        data = None
        loaded_tid = None
        for tid in tile_ids:
            td = self._tm.load_tile_points_full(tid)
            if td is not None and len(td.get("x", [])) > 0:
                data, loaded_tid = td, tid
                break

        if data is None:
            self.set_status(
                f"Visual check: no points loaded for ({x:.2f}, {y:.2f})",
                timeout=3000,
            )
            return

        view_3d.load_point_cloud(
            data["x"], data["y"], data["z"],
            data.get("classification"), data.get("intensity"),
            data.get("return_number"), data.get("point_source_id"),
        )
        view_3d.focus_on_point(x, y, z, cloud_z=cloud_z, label=label)

        self.set_status(
            f"{status_txt} — opened {loaded_tid}",
            timeout=7000,
        )

    def _on_crs(self) -> None:
        """Open the CRS / Projection dialog."""
        # Get current CRS from the project database
        crs_info = self._db.get_project_crs() if self._db else None
        current_epsg = crs_info.get("epsg") if crs_info else None
        current_wkt = crs_info.get("wkt", "") if crs_info else ""

        from .crs_dialog import CrsDialog
        dlg = CrsDialog(
            current_crs_wkt=current_wkt or "",
            current_epsg=current_epsg,
            parent=self,
        )
        dlg.crs_assigned.connect(self._on_crs_assigned)
        dlg.transform_applied.connect(self._on_crs_transform)
        dlg.match_transform_applied.connect(self._on_match_transform_applied)
        dlg.exec()

    def _on_products(self) -> None:
        """Open the Products & Feature Extraction dialog (Contours, Breaklines, Volume, Powerlines, Buildings/LODs)."""
        if not self._pm.is_open or self._tm is None or self._db is None:
            QMessageBox.information(self, "No Project Open", "Open a project before generating products.")
            return
        selected_ids = self._tile_list_widget.get_selected_tile_ids()
        all_ids = [
            t["id"] for t in self._db.get_all_tiles()
            if str(t.get("status", "")).upper() != "NOISE" and "_noise" not in str(t.get("id", "")).lower()
        ]
        if not all_ids:
            QMessageBox.information(self, "No Tiles", "Import tiles first before generating products.")
            return
        out_dir = self._pm.exports_dir / "products"
        crs_epsg = self._pm.metadata.get("crs_epsg")
        overlap_m = float(self._pm.metadata.get("tile_overlap_m", 0.0) or 0.0)
        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)
        from .products_dialog import ProductsDialog
        dlg = ProductsDialog(
            self._tm,
            all_ids,
            out_dir,
            crs_epsg=crs_epsg,
            overlap_m=overlap_m,
            tile_size_m=tile_size_m,
            selected_tile_ids=selected_ids,
            parent=self,
        )
        dlg.exec()

    def _on_processing_analysis(self) -> None:
        """Open the processing time analysis dialog."""
        dlg = ProcessingAnalysisDialog(self._db, parent=self)
        dlg.exec()

    # ── QC status handlers ──────────────────────────────────────

    def _on_qc_status_changed_batch(self, tile_ids: list, qc_status: str,
                                     qc_comment: str) -> None:
        """Handle QC status change from tile list context menu."""
        # If NEEDS_REWORK with __PROMPT__, ask for comment
        if qc_status == QCStatus.NEEDS_REWORK and qc_comment == "__PROMPT__":
            qc_comment, ok = self._prompt_qc_comment(tile_ids)
            if not ok:
                return  # user cancelled
        elif qc_status is None:
            qc_comment = ""

        self._apply_qc_status(tile_ids, qc_status, qc_comment)

    def _on_properties_qc_changed(self, qc_status: str, qc_comment: str) -> None:
        """Handle QC status change from properties panel (single tile)."""
        tile_id = self._editor.tile_id
        if tile_id is None:
            return
        qc_status_val = qc_status if qc_status else None
        self._apply_qc_status([tile_id], qc_status_val, qc_comment)

    def _apply_qc_status(self, tile_ids: list, qc_status, qc_comment: str) -> None:
        """Persist QC status to DB and update the tree."""
        for tid in tile_ids:
            try:
                with self._db.connect() as conn:
                    self._db.set_qc_status(conn, tid, qc_status, qc_comment)
            except Exception as exc:
                logger.warning("Failed to set QC status for %s: %s", tid, exc)
                continue
            self._tile_list_widget.update_tile_qc_status(tid, qc_status, qc_comment)

        # Refresh QC info in properties panel if the open tile was affected
        if self._editor.tile_id and self._editor.tile_id in tile_ids:
            self._properties_panel.set_tile_qc_info(qc_status, qc_comment)

        label = QCStatus.LABELS.get(qc_status, "Cleared") if qc_status else "Cleared"
        self.set_status(f"QC: {label} → {len(tile_ids)} tile(s)", timeout=5000)

        # Broadcast QC review to company cloud in background
        if self._pm.is_open:
            try:
                lic = get_license_manager()
                if lic.is_logged_in:
                    proj_name = self._pm.name or "LiDAR_Project"
                    lic.update_qc_status_online(proj_name, tile_ids, qc_status, qc_comment)
            except Exception as e:
                logger.debug("Failed online QC broadcast: %s", e)

    def _prompt_qc_comment(self, tile_ids: list) -> tuple:
        """Show a dialog asking for rework comment. Returns (comment, ok)."""
        tiles_str = ", ".join(tile_ids[:3])
        if len(tile_ids) > 3:
            tiles_str += f" (+{len(tile_ids) - 3} more)"

        comment, ok = QInputDialog.getMultiLineText(
            self, "Rework Required",
            f"What needs to be reworked for:\n{tiles_str}",
            "",
        )
        return comment.strip(), ok

    def _on_crs_assigned(self, wkt: str, epsg: int) -> None:
        """Handle CRS assignment from the dialog."""
        tile_ids = self._tile_list_widget.get_selected_tile_ids()
        if not tile_ids:
            tile_ids = [t["id"] for t in self._db.list_tiles()] if self._db else []
        if tile_ids and self._db:
            for tid in tile_ids:
                self._db.set_tile_crs(tid, epsg, wkt)
            self.set_status(
                f"CRS assigned: EPSG:{epsg} to {len(tile_ids)} tile(s)",
                timeout=5000,
            )
            # Refresh metadata panel if currently open tile is among them
            if self._editor.tile_id and self._editor.tile_id in tile_ids:
                self._populate_las_header(self._editor.tile_id)

    def _on_crs_transform(self, source_crs: str, target_crs: str, options: Optional[dict] = None) -> None:
        """Handle Horizontal, Vertical (Height System), or Compound 3D CRS transformation (with optional retiling)."""
        import shutil
        import tempfile
        from ..config import get_temp_dir
        from ..crs import (
            transform_coordinates,
            make_compound_wkt,
            HAS_PYPROJ,
        )
        if not HAS_PYPROJ:
            QMessageBox.warning(self, "pyproj Required",
                                "Coordinate transformation requires pyproj.\n"
                                "Install with: pip install pyproj")
            return

        opts = options or {}
        do_retile = bool(opts.get("retile", False))
        retile_size = float(opts.get("tile_size_m", 200.0))
        retile_overlap = float(opts.get("overlap_m", 10.0))

        tile_ids = self._tile_list_widget.get_selected_tile_ids()
        if not tile_ids:
            tile_ids = [
                t["id"] for t in self._db.get_all_tiles()
                if str(t.get("status", "")).upper() != "NOISE" and "_noise" not in str(t.get("id", "")).lower()
            ] if self._db else []
        if not tile_ids:
            QMessageBox.information(self, "No Tiles Selected",
                                    "Select tiles in the tile list to transform.")
            return

        def _parse_spec(spec: str):
            spec = spec.strip()
            if "+EPSG:" in spec.upper():
                parts = spec.upper().split("+EPSG:")
                h = int(parts[0].replace("EPSG:", ""))
                v = int(parts[1])
                return h, v
            h = int(spec.upper().replace("EPSG:", ""))
            return h, 0

        try:
            src_h, src_v = _parse_spec(source_crs)
            tgt_h, tgt_v = _parse_spec(target_crs)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid CRS", f"Could not parse CRS specification: {exc}")
            return

        # Never retile on pure vertical/geoid conversion
        if src_h == tgt_h:
            do_retile = False

        src_label = f"EPSG:{src_h} + Vertical EPSG:{src_v}" if src_v else f"EPSG:{src_h} (Ellipsoidal)"
        tgt_label = f"EPSG:{tgt_h} + Vertical EPSG:{tgt_v}" if tgt_v else f"EPSG:{tgt_h} (Ellipsoidal)"
        retile_note = (
            f"\n\nAfter reprojection, tiles will be retiled into a clean axis-aligned "
            f"{retile_size:.0f} m grid ({retile_overlap:.1f} m overlap)."
            if do_retile else ""
        )

        reply = QMessageBox.question(
            self, "Confirm CRS / Height System Transform",
            f"Transform {len(tile_ids)} tile(s) from:\n  {src_label}\nto:\n  {tgt_label}{retile_note}\n\n"
            "This will modify the X, Y, Z coordinates of all points. A backup is recommended.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        tgt_wkt = make_compound_wkt(tgt_h, tgt_v if tgt_v > 0 else None)
        self.set_status(f"Transforming {len(tile_ids)} tile(s)…", timeout=0)
        try:
            for tid in tile_ids:
                data = self._tm.load_tile_points_full(tid)
                if data is None:
                    continue
                new_x, new_y, new_z = transform_coordinates(
                    data["x"], data["y"], data["z"],
                    src_h, tgt_h,
                    source_vertical_epsg=src_v,
                    target_vertical_epsg=tgt_v,
                )
                data["x"], data["y"] = new_x, new_y
                if new_z is not None:
                    data["z"] = new_z
                if self._write_tile_data_to_las(tid, data):
                    if not do_retile:
                        self._editor.open_tile(tid)
                        self._multi_load_for_edit(data)
                        self._tile_list_widget.update_tile_status(tid, TileStatus.EDITED)
                        if self._db:
                            self._db.set_tile_crs(tid, int(tgt_h), tgt_wkt)
                            self._tm.sync_tile_bbox_from_las(tid)

            if do_retile and self._pm.is_open and self._pm.tiles_dir and self._db:
                self.set_status(f"Retiling reprojected data into {retile_size:.0f} m grid…", timeout=0)
                QApplication.processEvents()
                stage_dir = Path(tempfile.mkdtemp(prefix="lw_retile_", dir=str(get_temp_dir())))
                try:
                    # Move reprojected tiles to local SSD staging dir & remove old tile DB records
                    with self._db.connect() as conn:
                        for tid in tile_ids:
                            tinfo = self._db.get_tile(tid)
                            if tinfo:
                                lp = self._pm.tiles_dir / tinfo["filename"]
                                if lp.is_file():
                                    shutil.move(str(lp), str(stage_dir / lp.name))
                            conn.execute("DELETE FROM tiles WHERE id = ?", (tid,))
                        conn.commit()
                    self._tm.clear_cache()
                    new_ids = self._tm.import_las_directory(
                        stage_dir,
                        tile_size_m=retile_size,
                        overlap_m=retile_overlap,
                        crs_epsg=int(tgt_h),
                        crs_wkt=tgt_wkt,
                        vertical_crs_epsg=int(tgt_v) if tgt_v > 0 else None,
                    )
                    self._refresh_tile_list()
                    self.set_status(
                        f"Reprojected & retiled into {len(new_ids)} clean {retile_size:.0f} m tile(s): {tgt_label}",
                        timeout=10000,
                    )
                finally:
                    shutil.rmtree(stage_dir, ignore_errors=True)
            else:
                self.set_status(
                    f"CRS transformed {len(tile_ids)} tile(s): {src_label} → {tgt_label}",
                    timeout=8000,
                )

            if self._pm.is_open:
                self._pm.metadata["crs_epsg"] = int(tgt_h)
                self._pm.metadata["vertical_crs_epsg"] = int(tgt_v)
                if tgt_wkt:
                    self._pm.metadata["crs_wkt"] = tgt_wkt
            self._mark_project_dirty()
            self._regenerate_dtm()
        except Exception as exc:
            QMessageBox.critical(self, "Transform Failed", str(exc))
            self.set_status("CRS transform failed", timeout=5000)

    def _on_match_transform_applied(self, method: str, params: dict) -> None:
        """Apply a match-points estimated transformation to selected tiles."""
        from ..crs import apply_helmert_3d, apply_affine_3d

        tile_ids = self._tile_list_widget.get_selected_tile_ids()
        if not tile_ids:
            QMessageBox.information(self, "No Tiles Selected",
                                    "Select tiles in the tile list to transform.")
            return

        label = "Helmert 7-param" if method == "helmert" else "Affine 12-param"
        reply = QMessageBox.question(
            self, f"Apply {label} Transform",
            f"Apply the estimated {label} transformation to "
            f"{len(tile_ids)} tile(s)?\n\n"
            f"RMSE: {params.get('rmse', '?'):.4f} m\n\n"
            "This will modify X, Y, Z of all points.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.set_status(f"Applying {label} to {len(tile_ids)} tile(s)…", timeout=0)
        try:
            apply_fn = apply_helmert_3d if method == "helmert" else apply_affine_3d
            for tid in tile_ids:
                data = self._tm.load_tile_points_full(tid)
                if data is None:
                    continue
                new_x, new_y, new_z = apply_fn(
                    data["x"], data["y"], data["z"], params,
                )
                data["x"], data["y"], data["z"] = new_x, new_y, new_z
                if self._write_tile_data_to_las(tid, data):
                    self._editor.open_tile(tid)
                    self._multi_load_for_edit(data)
                    self._tile_list_widget.update_tile_status(tid, TileStatus.EDITED)
            self._mark_project_dirty()
            self._regenerate_dtm()
            self.set_status(
                f"Applied {label} to {len(tile_ids)} tile(s) "
                f"(RMSE={params.get('rmse', 0):.4f} m)",
                timeout=8000,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Transform Failed", str(exc))
            self.set_status("Match transform failed", timeout=5000)

    def _on_point_qc(self) -> None:
        """Open the Point QC & Map Viewer window."""
        if not self._tm or not self._db:
            QMessageBox.information(
                self, "No Project",
                "Please open or create a project first before opening Point QC.",
            )
            return

        from .point_qc_window import PointQCWindow
        proj_dir = str(self._pm.project_root) if self._pm and self._pm.project_root else "."
        selected_tids = self._tile_list_widget.get_selected_tile_ids()

        if getattr(self, "_point_qc_window", None) is None:
            self._point_qc_window = PointQCWindow(
                tile_manager=self._tm,
                database=self._db,
                project_dir=proj_dir,
                selected_tile_ids=selected_tids if selected_tids else None,
                parent=None,
            )
            self._point_qc_window.jump_to_tile.connect(self._on_tile_open)
            self._point_qc_window.bulk_load_tiles.connect(self._on_point_qc_bulk_load)
        else:
            self._point_qc_window.selected_tile_ids = selected_tids if selected_tids else []

        self._point_qc_window.show()
        self._point_qc_window.raise_()
        self._point_qc_window.activateWindow()

    def _on_point_qc_bulk_load(self, tile_ids: List[str], max_points: int = 5_000_000) -> None:
        """Bulk load multiple tiles into the 3D viewer."""
        if not tile_ids or not self._tm:
            return

        self.set_status(f"Bulk loading {len(tile_ids)} tiles into 3D viewer…", timeout=0)
        logger.info("Bulk loading tiles: %s", tile_ids)

        all_x, all_y, all_z = [], [], []
        all_cls, all_int, all_ret, all_fl = [], [], [], []
        total_pts = 0

        for tid in tile_ids:
            data = self._tm.load_tile_points_full(tid)
            if data is None or "x" not in data or len(data["x"]) == 0:
                continue
            all_x.append(data["x"])
            all_y.append(data["y"])
            all_z.append(data["z"])
            if "classification" in data:
                all_cls.append(data["classification"])
            if "intensity" in data:
                all_int.append(data["intensity"])
            if "return_number" in data:
                all_ret.append(data["return_number"])
            if "point_source_id" in data:
                all_fl.append(data["point_source_id"])
            total_pts += len(data["x"])

        if not all_x:
            QMessageBox.warning(self, "No Points", "None of the selected tiles contained point data.")
            self.set_status("Bulk load failed: no point data found", timeout=4000)
            return

        merged_x = np.concatenate(all_x)
        merged_y = np.concatenate(all_y)
        merged_z = np.concatenate(all_z)
        merged_cls = np.concatenate(all_cls) if len(all_cls) == len(all_x) else None
        merged_int = np.concatenate(all_int) if len(all_int) == len(all_x) else None
        merged_ret = np.concatenate(all_ret) if len(all_ret) == len(all_x) else None
        merged_fl = np.concatenate(all_fl) if len(all_fl) == len(all_x) else None

        # Downsample if total points exceed max_points for fluid 3D rendering
        n_total = len(merged_x)
        if n_total > max_points:
            step = int(np.ceil(n_total / max_points))
            merged_x = merged_x[::step]
            merged_y = merged_y[::step]
            merged_z = merged_z[::step]
            if merged_cls is not None:
                merged_cls = merged_cls[::step]
            if merged_int is not None:
                merged_int = merged_int[::step]
            if merged_ret is not None:
                merged_ret = merged_ret[::step]
            if merged_fl is not None:
                merged_fl = merged_fl[::step]
            logger.info("Downsampled bulk cloud from %d to %d points (1:%d)", n_total, len(merged_x), step)

        bulk_data = {
            "x": merged_x,
            "y": merged_y,
            "z": merged_z,
            "classification": merged_cls,
            "intensity": merged_int,
            "return_number": merged_ret,
            "point_source_id": merged_fl,
        }

        # Load into multi_view
        self._multi_view.load_tile(f"bulk_{len(tile_ids)}_tiles", bulk_data)
        self._properties_panel.set_tile_data(bulk_data)
        self.set_status(f"Loaded {len(tile_ids)} tiles ({len(merged_x):,} pts displayed) in 3D view", timeout=6000)

    def _on_export_raster(self, tile_ids: Optional[List[str]] = None) -> None:
        """Open the DTM / DSM export dialog.

        Only bboxes are gathered up front; point data is loaded one tile
        at a time inside the export worker so large projects never hold all
        tiles in memory.
        """
        if tile_ids is None:
            tile_ids = self._tile_list_widget.get_selected_tile_ids()
        if not tile_ids:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        selected = list(tile_ids)

        # Gather per-tile metadata only — no point data is loaded here.
        # Use the LAS header as the authoritative bbox and heal the DB in
        # the process (DB bboxes go stale after coordinate transforms / LAS
        # replacement).
        jobs: list = []
        tile_bboxes: dict = {}
        missing: list = []
        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            QMessageBox.warning(self, "Load Error", "Project tiles directory is unavailable.")
            return

        for tile_id in selected:
            tile_info = self._db.get_tile(tile_id)
            if tile_info is None:
                missing.append(tile_id)
                continue
            las_path = tiles_dir / tile_info["filename"]
            if not las_path.is_file():
                logger.warning("Skipping %s — LAS file missing: %s", tile_id, las_path)
                missing.append(tile_id)
                continue
            bbox = self._tm.sync_tile_bbox_from_las(tile_id)
            if bbox is None:
                bbox = self._tm.get_tile_bbox(tile_id)
            if bbox is None:
                missing.append(tile_id)
                continue
            jobs.append({"tile_id": tile_id, "las_path": str(las_path), "bbox": bbox})
            tile_bboxes[tile_id] = bbox

        if not jobs:
            QMessageBox.warning(self, "Load Error", "Failed to read tile metadata.")
            self.set_status("Export cancelled — failed to read tiles", timeout=5000)
            return

        if missing:
            logger.warning("Skipping tiles without LAS/bbox: %s", missing)

        global_bbox = (
            min(b[0] for b in tile_bboxes.values()),
            max(b[2] for b in tile_bboxes.values()),
            min(b[1] for b in tile_bboxes.values()),
            max(b[3] for b in tile_bboxes.values()),
        )

        from .settings_dialog import load_general_settings
        settings = load_general_settings()
        workers = int(settings.get("raster_export_workers", settings.get("ground_workers", 4)))

        output_dir = str(self._pm.dtm_dir) if self._pm.dtm_dir else "."

        crs_info = self._db.get_project_crs() if self._db else None
        crs_epsg = crs_info.get("epsg") if crs_info else None
        crs_wkt = crs_info.get("wkt") if crs_info else None
        if not crs_epsg and self._pm.is_open:
            meta_cs = self._pm.metadata.get("coordinate_system")
            if isinstance(meta_cs, dict):
                crs_epsg = meta_cs.get("epsg")
                crs_wkt = crs_wkt or meta_cs.get("wkt")
            elif isinstance(meta_cs, int):
                crs_epsg = meta_cs

        overlap_m = float(self._pm.metadata.get("tile_overlap_m", 0.0) or 0.0)
        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)

        dialog = ExportDialog(
            jobs,
            global_bbox,
            output_dir,
            workers=workers,
            crs_epsg=crs_epsg,
            crs_wkt=crs_wkt,
            overlap_m=overlap_m,
            tile_size_m=tile_size_m,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self.set_status(
                f"Exported {len(dialog.written_files)} file(s) to {output_dir}",
                timeout=8000,
            )
        else:
            self.set_status("Export cancelled", timeout=3000)

    def _on_tiles_export_footprints(self, tile_ids: List[str]) -> None:
        """Handler for 'Export Tile Footprints…' requested from tile list context menu."""
        self._on_export_tile_footprints(tile_ids=tile_ids)

    def _on_export_tile_footprints(self, tile_ids: Optional[List[str]] = None) -> None:
        """Export non-overlapping tile footprint polygons as Shapefile / GeoPackage / GeoJSON."""
        if tile_ids is not None:
            selected = list(tile_ids)
        else:
            selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            selected = self._db.get_all_tile_ids() if self._db else []
        if not selected:
            QMessageBox.information(
                self, "No Tiles Available",
                "No tiles found in project."
            )
            return

        jobs: list = []
        tile_bboxes: dict = {}
        tiles_dir = self._pm.tiles_dir

        for tile_id in selected:
            tile_info = self._db.get_tile(tile_id)
            if tile_info is None:
                continue
            las_path = tiles_dir / tile_info["filename"] if tiles_dir else Path("")
            bbox = self._tm.sync_tile_bbox_from_las(tile_id)
            if bbox is None:
                bbox = self._tm.get_tile_bbox(tile_id)
            if bbox is None:
                continue
            jobs.append({"tile_id": tile_id, "las_path": str(las_path), "bbox": bbox})
            tile_bboxes[tile_id] = bbox

        if not jobs:
            QMessageBox.warning(self, "Load Error", "Failed to read tile metadata.")
            return

        global_bbox = (
            min(b[0] for b in tile_bboxes.values()),
            min(b[1] for b in tile_bboxes.values()),
            max(b[2] for b in tile_bboxes.values()),
            max(b[3] for b in tile_bboxes.values()),
        )
        overlap_m = float(self._pm.metadata.get("tile_overlap_m", 0.0) or 0.0)
        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)

        default_dir = str(self._pm.project_root) if self._pm.project_root else "."

        crs_info = self._db.get_project_crs() if self._db else None
        crs_epsg = crs_info.get("epsg") if crs_info else None
        crs_wkt = crs_info.get("wkt") if crs_info else None
        if not crs_epsg and self._pm.is_open:
            meta_cs = self._pm.metadata.get("coordinate_system")
            if isinstance(meta_cs, dict):
                crs_epsg = meta_cs.get("epsg")
                crs_wkt = crs_wkt or meta_cs.get("wkt")
            elif isinstance(meta_cs, int):
                crs_epsg = meta_cs

        dialog = ExportTileFootprintsDialog(
            jobs,
            global_bbox,
            default_dir,
            overlap_m=overlap_m,
            tile_size_m=tile_size_m,
            crs_epsg=crs_epsg,
            crs_wkt=crs_wkt,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self.set_status(f"Exported {len(dialog.written_files)} footprint file(s)", timeout=8000)

    def _on_tiles_export_las(self, tile_ids: List[str]) -> None:
        """Handler for 'Export LAS…' requested from tile list context menu."""
        self._on_export_las(tile_ids=tile_ids)

    def _on_export_las(self, tile_ids: Optional[List[str]] = None) -> None:
        """Export selected tiles as LAS files cut to their non-overlapping core."""
        if tile_ids is not None:
            selected = list(tile_ids)
        else:
            selected = self._tile_list_widget.get_selected_tile_ids()
        if not selected:
            QMessageBox.information(
                self, "No Tiles Selected",
                "Select one or more tiles in the tile list first."
            )
            return

        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return

        jobs: list = []
        tile_bboxes: dict = {}
        for tid in selected:
            tile_info = self._db.get_tile(tid)
            if tile_info is None:
                continue
            las_path = tiles_dir / tile_info["filename"]
            if not las_path.is_file():
                logger.warning("Skipping %s — LAS file missing: %s", tid, las_path)
                continue
            bbox = self._tm.sync_tile_bbox_from_las(tid)
            if bbox is None:
                bbox = self._tm.get_tile_bbox(tid)
            if bbox is None:
                logger.warning("Skipping %s — no bbox", tid)
                continue
            jobs.append({"tile_id": tid, "las_path": str(las_path), "bbox": bbox})
            tile_bboxes[tid] = bbox

        if not jobs:
            QMessageBox.information(
                self, "No Tiles",
                "No readable LAS files found for the selected tiles."
            )
            return

        global_bbox = (
            min(b[0] for b in tile_bboxes.values()),
            min(b[1] for b in tile_bboxes.values()),
            max(b[2] for b in tile_bboxes.values()),
            max(b[3] for b in tile_bboxes.values()),
        )
        overlap_m = float(self._pm.metadata.get("tile_overlap_m", 0.0) or 0.0)
        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)

        default_dir = str(self._pm.project_root / "tiles_core") if self._pm.project_root else "."

        from .settings_dialog import load_general_settings
        settings = load_general_settings()
        workers = int(settings.get("las_export_workers", settings.get("ground_workers", 4)))

        dialog = ExportLasDialog(
            jobs,
            global_bbox,
            default_dir,
            overlap_m=overlap_m,
            tile_size_m=tile_size_m,
            workers=workers,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self.set_status(f"Exported {dialog.exported_count} LAS tile(s)", timeout=8000)
        else:
            self.set_status("LAS export cancelled", timeout=3000)

    def _on_export_sparse_ground(self) -> None:
        """Export a terrain-adaptive sparse ground LAS/LAZ (sparse on flat, dense on hills/banks)."""
        if not self._pm.is_open or self._db is None or self._pm.tiles_dir is None:
            QMessageBox.information(self, "No Project", "Please open a project first.")
            return

        selected = [
            tid for tid in self._tile_list_widget.get_selected_tile_ids()
            if "_noise" not in tid.lower()
        ]
        all_tiles = [
            t for t in self._db.get_all_tiles()
            if "_noise" not in t["id"].lower() and t.get("status") != "NOISE"
        ]
        target_tids = selected if selected else [t["id"] for t in all_tiles]
        if not target_tids:
            QMessageBox.information(self, "No Tiles", "No project tiles found.")
            return

        tiles_dir = self._pm.tiles_dir
        tile_map = {t["id"]: t for t in all_tiles}
        jobs = []
        bboxes = {}
        for tid in target_tids:
            t_info = tile_map.get(tid) or self._db.get_tile(tid)
            if not t_info:
                continue
            las_path = tiles_dir / t_info["filename"]
            if not las_path.is_file():
                continue
            bbox = self._tm.get_tile_bbox(tid)
            if bbox is None:
                bbox = self._tm.sync_tile_bbox_from_las(tid)
            jobs.append({"tile_id": tid, "las_path": str(las_path), "bbox": bbox})
            if bbox is not None:
                bboxes[tid] = bbox

        if not jobs:
            QMessageBox.information(self, "No Tiles", "No readable LAS files found.")
            return

        overlap_m = float(self._pm.metadata.get("tile_overlap_m", 0.0) or 0.0)
        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)
        if bboxes and overlap_m > 0.0:
            from ..export_manager import compute_core_bbox
            global_bbox = (
                min(b[0] for b in bboxes.values()),
                min(b[1] for b in bboxes.values()),
                max(b[2] for b in bboxes.values()),
                max(b[3] for b in bboxes.values()),
            )
            for j in jobs:
                if j["bbox"] is not None:
                    j["core_bbox"] = compute_core_bbox(j["bbox"], global_bbox, overlap_m, tile_size_m=tile_size_m)

        proj_name = self._pm.project_root.name if self._pm.project_root else "project"
        out_dir = (self._pm.project_root / "exports") if self._pm.project_root else Path(".")
        default_out = str(out_dir / f"{proj_name}_sparse_ground.las")
        crs_epsg = self._pm.metadata.get("crs_epsg")
        crs_wkt = self._pm.metadata.get("crs_wkt")

        dialog = ExportSparseGroundDialog(
            jobs,
            default_output_path=default_out,
            crs_epsg=crs_epsg,
            crs_wkt=crs_wkt,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted and dialog.export_result:
            self.set_status(
                f"Exported {dialog.export_result['point_count']:,} sparse ground points",
                timeout=8000,
            )

    def _on_settings(self) -> None:
        dialog = SettingsDialog(self)
        dialog.shortcuts_changed.connect(self._apply_shortcuts)
        dialog.exec()
        # Re-apply tool sizes from saved settings
        from .settings_dialog import load_general_settings
        settings = load_general_settings()
        self._multi_view._view_profile.set_brush_radius(settings.get("brush_radius", 2.0))
        self._multi_view._view_profile.set_rect_size(
            settings.get("rect_width", 4.0), settings.get("rect_height", 2.0))

    def _apply_shortcuts(self, shortcuts: dict) -> None:
        """Update menu shortcuts and re-register global shortcuts."""
        # Update menu actions
        menu_bar = self.menuBar()
        for action in menu_bar.findChildren(QAction):
            name = action.objectName()
            if name in shortcuts:
                action.setShortcut(QKeySequence(shortcuts[name]))
        # Re-register global shortcuts
        self._register_shortcuts()

    def _on_website(self) -> None:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(APP_WEBSITE))

    def _on_cloud_publish(self) -> None:
        if not self._pm.is_open:
            QMessageBox.warning(self, "No Project", "Please open or create a project before publishing to cloud.")
            return
        selected = self._tile_list_widget.get_selected_tile_ids()
        from .cloud_publish_dialog import CloudPublishDialog
        dlg = CloudPublishDialog(self._pm, self, selected_tile_ids=selected)
        dlg.exec()

    def _on_company_nodes(self) -> None:
        dlg = CompanyNodesDialog(self, worker=getattr(self, "_node_worker", None))
        dlg.exec()

    def _send_node_heartbeat(self) -> None:
        import threading
        def _bg():
            try:
                lic = get_license_manager()
                if lic.is_logged_in:
                    lic.send_node_heartbeat()
            except Exception as e:
                logger.debug("Failed sending heartbeat: %s", e)
        threading.Thread(target=_bg, daemon=True).start()

    def _sync_project_cloud(self, silent: bool = False) -> None:
        """Synchronize tile states, processing pipeline steps, and QC reviews with company cloud in a background thread."""
        if not self._pm.is_open:
            if not silent:
                QMessageBox.warning(self, "No Project", "Please open a project first before syncing.")
            return

        lic = get_license_manager()
        if not lic.is_logged_in:
            if not silent:
                QMessageBox.information(
                    self,
                    "Sign In Required",
                    "Please sign into your company account under Help → License & Plan to sync projects with your team.",
                )
            return

        # Prevent overlapping background syncs
        if getattr(self, "_sync_in_flight", False):
            return
        self._sync_in_flight = True

        proj_name = getattr(self._pm, "name", None)
        if not proj_name and hasattr(self._pm, "metadata") and self._pm.metadata:
            proj_name = self._pm.metadata.get("name")
        if not proj_name and getattr(self._pm, "project_root", None):
            proj_name = self._pm.project_root.name
        if not proj_name:
            proj_name = "LiDAR_Project"

        db_ref = self._db
        if db_ref is None:
            self._sync_in_flight = False
            return

        import threading

        def _bg_sync() -> None:
            try:
                tiles_data = []
                tile_steps = defaultdict(set)
                tile_history_map = {}
                try:
                    tile_history_map = db_ref.get_tile_history_map()
                    for pt_tid, hist_list in tile_history_map.items():
                        for h_item in hist_list:
                            if h_item.get("step"):
                                tile_steps[pt_tid].add(h_item["step"])
                except Exception:
                    try:
                        with db_ref.connect() as conn:
                            pt_rows = conn.execute("SELECT tile_id, step FROM processing_times").fetchall()
                            for pt_tid, pt_step in pt_rows:
                                tile_steps[pt_tid].add(pt_step)
                    except Exception:
                        pass

                tiles = db_ref.get_all_tiles()
                node_label = platform.node()
                for t in tiles:
                    tid = t["id"]
                    status = t.get("status", "IMPORTED")
                    if tid.endswith("_noise") or status == "NOISE" or "_noise" in tid:
                        continue
                    point_count = t.get("point_count", 0)
                    qc_status = t.get("qc_status")
                    qc_comment = t.get("qc_comment")
                    fn = str(t.get("filename", ""))

                    actual = tile_steps.get(tid, set())
                    steps = ["import"]
                    if "filter" in actual or status in ("FILTERED", "GROUND", "CLASSIFIED", "BATHY", "EDITED"):
                        steps.append("filter")
                    if "stripadj" in actual:
                        steps.append("stripadj")
                    if "ground" in actual or status == "GROUND":
                        steps.append("ground")
                    if "pointcept" in actual or status == "CLASSIFIED":
                        steps.append("pointcept")
                    if "bathy" in actual or status == "BATHY" or "bathy/" in fn:
                        steps.append("bathy")
                    if "edited" in actual or status == "EDITED":
                        steps.append("edited")

                    hist_items = tile_history_map.get(tid, [])
                    # Keep up to the 50 most recent history entries per tile with node info
                    hist_payload = [
                        {**item, "node": item.get("node") or node_label}
                        for item in hist_items[-50:]
                    ]
                    total_dur = round(sum(float(it.get("duration_s") or 0.0) for it in hist_items), 2)
                    last_mod = t.get("last_modified") or (hist_items[-1].get("timestamp") if hist_items else None)

                    tiles_data.append({
                        "tile_id": tid,
                        "status": status,
                        "point_count": point_count or 0,
                        "qc_status": qc_status,
                        "qc_comment": qc_comment,
                        "processing_steps": steps,
                        "processing_history": hist_payload,
                        "total_processing_seconds": total_dur,
                        "last_modified": str(last_mod) if last_mod else None,
                    })

                res = lic.sync_project(
                    project_name=proj_name,
                    tiles_data=tiles_data,
                    activity_action="SYNC",
                    activity_details=f"Synchronized {len(tiles_data)} tiles from workstation [{platform.node()}].",
                )
                if not res.get("success"):
                    err_msg = res.get("error", "Could not sync with cloud.")
                    if not silent:
                        QTimer.singleShot(0, lambda m=err_msg: QMessageBox.warning(self, "Sync Failed", m))
                    return

                # Apply remote colleague QC updates in DB (background), then update Qt widget on main thread
                remote_qc = res.get("remote_qc", {})
                ui_qc_updates = []
                if remote_qc:
                    try:
                        with db_ref.connect() as conn:
                            for tid, qdata in remote_qc.items():
                                remote_status = qdata.get("qc_status")
                                remote_comment = qdata.get("qc_comment")
                                local_tile = db_ref.get_tile(tid)
                                if local_tile and local_tile.get("qc_status") != remote_status:
                                    db_ref.set_qc_status(conn, tid, remote_status, remote_comment)
                                    ui_qc_updates.append((tid, remote_status, remote_comment))
                    except Exception as e:
                        logger.debug("Failed applying remote QC updates: %s", e)

                n_tiles_synced = len(tiles_data)

                def _finish_on_ui() -> None:
                    for tid, rs, rc in ui_qc_updates:
                        self._tile_list_widget.update_tile_qc_status(tid, rs, rc)
                    msg = f"Project synchronized with cloud ({n_tiles_synced} tiles)"
                    if ui_qc_updates:
                        msg += f" — updated {len(ui_qc_updates)} remote review(s)"
                    self.set_status(msg, timeout=5000)
                    if not silent:
                        QMessageBox.information(self, "Cloud Sync Complete", msg)

                QTimer.singleShot(0, _finish_on_ui)
            except Exception as exc:
                logger.debug("Background cloud sync error: %s", exc)
                if not silent:
                    QTimer.singleShot(0, lambda e=str(exc): QMessageBox.warning(self, "Sync Failed", f"Network connection error: {e}"))
            finally:
                self._sync_in_flight = False

        threading.Thread(target=_bg_sync, daemon=True).start()

    def _on_license(self) -> None:
        from .license_dialog import LicenseDialog
        dlg = LicenseDialog(self)
        dlg.exec()
        lic = get_license_manager()
        if lic.is_logged_in:
            self._send_node_heartbeat()
            if hasattr(self, "_node_worker"):
                if getattr(self._node_worker, "is_paused", False):
                    self._node_worker.resume()
                elif not self._node_worker.isRunning():
                    self._node_worker.start()

    def _on_about(self) -> None:
        from pathlib import Path
        logo_path = Path(__file__).parent / "assets" / "logo.png"

        dlg = QDialog(self)
        dlg.setWindowTitle(f"About {APP_NAME}")
        dlg.setMinimumWidth(480)

        layout = QVBoxLayout(dlg)
        layout.setSpacing(12)

        # Logo
        if logo_path.is_file():
            logo_lbl = QLabel()
            pix = QPixmap(str(logo_path))
            pix = pix.scaledToWidth(360, Qt.SmoothTransformation)
            logo_lbl.setPixmap(pix)
            logo_lbl.setAlignment(Qt.AlignCenter)
            layout.addWidget(logo_lbl)

        # Title
        title = QLabel(f"<h2>{APP_NAME} v{APP_VERSION}</h2>")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Description
        desc = QLabel(f"<p>{APP_DESCRIPTION}</p>")
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignCenter)
        layout.addWidget(desc)

        # Organisation + website
        org = QLabel(
            f"<p><b>{APP_ORG}</b><br>"
            f"<a href='{APP_WEBSITE}'>{APP_WEBSITE}</a></p>"
        )
        org.setAlignment(Qt.AlignCenter)
        org.setOpenExternalLinks(True)
        layout.addWidget(org)

        # Tech stack
        tech = QLabel(
            "<p><small>Built with PySide6, Open3D, laspy, "
            "Pointcept, NumPy, SciPy<br>"
            "Licensed under GPLv3</small></p>"
        )
        tech.setAlignment(Qt.AlignCenter)
        layout.addWidget(tech)

        # Close button
        btn = QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        layout.addWidget(btn, alignment=Qt.AlignCenter)

        dlg.exec()

    def _on_documentation(self) -> None:
        self._show_help_dialog()

    def _on_check_updates(self, manual: bool = False) -> None:
        """Check lidar.kabelik.at for a newer Windows installer by Last-Modified date."""
        from ..updater import UpdateCheckWorker
        self._update_manual = manual
        if manual:
            self.set_status("Checking for updates…", timeout=4000)
        self._upd_chk_worker = UpdateCheckWorker(parent=self)
        self._upd_chk_worker.finished_check.connect(self._on_update_check_done)
        self._upd_chk_worker.start()

    def _on_update_check_done(self, res: dict) -> None:
        manual = getattr(self, "_update_manual", False)
        if res.get("error"):
            if manual:
                QMessageBox.warning(self, "Update Check Failed", f"Could not check for updates:\n{res['error']}")
            return
        if not res.get("available"):
            if manual:
                QMessageBox.information(
                    self,
                    "Up to Date",
                    f"You already have the latest version.\n\n"
                    f"Installed date: {res.get('local_date', 'Unknown')}\n"
                    f"Server date:    {res.get('remote_date', 'Unknown')}",
                )
            return

        size_mb = res.get("size_mb", 0.0)
        size_str = f"{size_mb / 1024.0:.2f} GB" if size_mb >= 1024 else f"{size_mb:.1f} MB"
        ans = QMessageBox.question(
            self,
            "Update Available",
            f"A newer version of {APP_NAME} is available!\n\n"
            f"Your version:  {res.get('local_date')}\n"
            f"Server build:  {res.get('remote_date')}\n"
            f"Download size: {size_str}\n\n"
            f"Download and install now?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ans == QMessageBox.Yes:
            self._download_and_install_update(res.get("url"), float(res.get("remote_ts") or 0.0))

    def _download_and_install_update(self, url: str, remote_ts: float) -> None:
        from PySide6.QtWidgets import QApplication, QProgressDialog
        from ..updater import UpdateDownloadWorker, launch_installer_and_exit

        prog = QProgressDialog("Downloading LiDAR Workbench update…", "Cancel", 0, 100, self)
        prog.setWindowTitle("Downloading Update")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)

        dl = UpdateDownloadWorker(url=url, parent=self)
        self._upd_dl_worker = dl
        prog.canceled.connect(dl.cancel)

        def _on_prog(rec: float, tot: float, mbps: float) -> None:
            rec_mb = rec / (1024.0 * 1024.0)
            if tot > 0:
                tot_mb = tot / (1024.0 * 1024.0)
                prog.setValue(min(100, int(rec * 100.0 / tot)))
                prog.setLabelText(f"Downloading update: {rec_mb:.1f} / {tot_mb:.1f} MB ({mbps:.1f} Mbps)")
            else:
                prog.setLabelText(f"Downloading update: {rec_mb:.1f} MB ({mbps:.1f} Mbps)")

        def _on_done(path_str: str) -> None:
            prog.setValue(100)
            prog.close()
            launch_installer_and_exit(path_str, remote_ts=remote_ts)
            QApplication.quit()

        def _on_err(msg: str) -> None:
            prog.close()
            QMessageBox.critical(self, "Download Failed", f"Could not download update:\n{msg}")

        dl.progress.connect(_on_prog)
        dl.completed.connect(_on_done)
        dl.error.connect(_on_err)
        dl.start()

    def _show_help_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{APP_NAME} — Documentation")
        dlg.resize(700, 550)
        dlg.setMinimumWidth(500)

        layout = QVBoxLayout(dlg)

        from PySide6.QtWidgets import QTabWidget, QTextEdit, QVBoxLayout as VBox
        tabs = QTabWidget()

        def _add_tab(title: str, text: str) -> None:
            te = QTextEdit()
            te.setReadOnly(True)
            te.setHtml(text)
            tabs.addTab(te, title)

        # ── Overview ────────────────────────────────────────────────
        _add_tab("Overview", f"""
<h2>{APP_NAME} v{APP_VERSION}</h2>
<p>{APP_DESCRIPTION}</p>
<p>Developed by <a href='{APP_WEBSITE}'>{APP_ORG}</a> — Remote Sensing,
Geomatics &amp; IT Services.</p>

<h3>Quick Start</h3>
<ol>
<li><b>New Project</b> (Ctrl+N) — create or open a project folder.</li>
<li><b>Import LAS/LAZ</b> (Ctrl+I) — add point cloud tiles to the project.
   Files are copied into <code>tiles/</code>, indexed in the database,
   and auto-classified by sensor type (topo / bathy).</li>
<li><b>Noise Filter</b> (Ctrl+F) — apply SOR, isolated-point removal,
   DBSCAN, bilateral smoothing, and more.  Build multi-step filter
   pipelines and preview results in 3D before batch-applying.</li>
<li><b>Manual Edit</b> — use selection tools (brush, rectangle, line)
   and quick-classify buttons to manually correct points.</li>
<li><b>Classify (Pointcept)</b> — run the Pointcept deep-learning model
   for automatic ASPRS classification on GPU.</li>
<li><b>Bathymetry Processing</b> — Snell's-law refraction correction,
   water-surface ghost removal, river-corridor cropping, and benthic
   continuity filtering for bathymetric LiDAR.</li>
<li><b>Export Raster</b> — generate DTM and DSM GeoTIFF rasters.</li>
</ol>

<h3>Keyboard Shortcuts</h3>
<p>See <b>Settings → Keyboard Shortcuts</b> for the full list (F1).</p>
""")

        # ── Filter Pipeline ─────────────────────────────────────────
        _add_tab("Noise Filters", """
<h2>Noise Filter Pipeline</h2>
<p>Open via <b>Tools → Noise Filter…</b> (Ctrl+F).  Build a multi-step
pipeline by adding filter stages.  Preview results in 3D on a single tile
before batch-applying to many tiles.</p>

<h3>Filter Types</h3>
<table border='1' cellpadding='4' cellspacing='0'>
<tr><th>Filter</th><th>Description</th><th>Key Parameters</th></tr>
<tr><td><b>SOR</b></td><td>Statistical Outlier Removal — removes points
whose mean KNN distance exceeds the global mean + std_ratio × std.</td>
<td>Neighbors (6–100), Std Ratio (0.5–5.0)</td></tr>
<tr><td><b>ROR</b></td><td>Radius Outlier Removal — removes points with
too few neighbours within a search radius.</td>
<td>Radius (m), Min Points</td></tr>
<tr><td><b>Isolated</b></td><td>Isolated-point filter — same as Terrascan
"Isolated Points". Counts neighbours within search_radius; removes those
below min_neighbors.</td>
<td>Search Radius (m), Min Neighbors (incl. self)</td></tr>
<tr><td><b>DBSCAN Above</b></td><td>Clusters points above the local surface
(aerial noise: birds, dust). Removes small clusters.</td>
<td>Epsilon (m), Min Samples, Min Cluster Size</td></tr>
<tr><td><b>DBSCAN Below</b></td><td>Clusters points below the local surface
(sub-surface noise: multi-path, sensor artefacts).</td>
<td>Epsilon (m), Min Samples, Min Cluster Size</td></tr>
<tr><td><b>Low Points</b></td><td>Finds points that are much lower than
nearby points — classic low-point / multipath filter.</td>
<td>Search Radius (m), Max Below/Above Neighbours</td></tr>
<tr><td><b>Surface Noise</b></td><td>Removes points far from a coarse
local surface model (grid-based).</td>
<td>Grid Size (m), Tolerance (m)</td></tr>
<tr><td><b>Multipath</b></td><td>Removes ghost points caused by laser
multi-path reflections below the ground surface.</td>
<td>Depth Threshold (m)</td></tr>
<tr><td><b>Bilateral</b></td><td>Edge-preserving bilateral smoothing —
denoises point positions without blurring edges.</td>
<td>Spatial Sigma, Range Sigma, KNN</td></tr>
<tr><td><b>Thin Average</b></td><td>Grid-based point thinning by averaging
— reduces point density uniformly.</td>
<td>Grid Size (m)</td></tr>
</table>

<h3>Pipeline Features</h3>
<ul>
<li><b>Add / Remove / Reorder</b> steps with drag-and-drop.</li>
<li><b>Save / Load Presets</b> — reuse filter configurations (JSON).</li>
<li><b>Live 3D Preview</b> — toggle noise visibility in the viewer.</li>
<li><b>Tile navigation</b> — browse tiles with the arrow buttons.</li>
<li><b>Batch Apply</b> — run the pipeline on all selected tiles using
configurable parallel workers (Settings → General).</li>
</ul>
""")

        # ── Bathymetry ──────────────────────────────────────────────
        _add_tab("Bathymetry", """
<h2>Bathymetry Processing Pipeline</h2>
<p>Open via <b>Tools → Bathymetry Processing…</b>.  A dedicated pipeline
for bathymetric (green-wavelength) LiDAR data.</p>

<h3>Pipeline Steps (in order)</h3>
<ol>
<li><b>Water Surface Crop (WSM)</b> — crop points to a water-surface
model GeoTIFF.  Points outside the model or above the water surface
plus tolerance are removed.
<br><i>Parameters:</i> GeoTIFF path, tolerance above surface (cm),
extrapolation distance (m).</li>

<li><b>Snell's Law Refraction Correction</b> — corrects the apparent
3-D position of submerged points for the bending and slowing of the
laser beam at the air-water interface.
<br><i>Water surface:</i> scalar Z, per-point array, or GeoTIFF.
<br><i>Refractive index:</i> n_water (default 1.3333).
<br><i>Trajectory:</i> optional ASCII file with per-pulse sensor
positions (GPS time, X, Y, Z).</li>

<li><b>Water Surface Ghost Removal</b> — detects the water surface
plane via RANSAC and removes points in a narrow band around it
(mirror ghosts / surface reflections).
<br><i>Parameters:</i> along-track tile length (m).</li>

<li><b>River Corridor Crop</b> — uses local roughness and intensity
characteristics to distinguish river-bed points from land points.</li>

<li><b>Benthic Continuity Filter</b> — region-growing flood-fill from
high-confidence bed points to classify connected benthic surfaces.
<br><i>Parameters:</i> search radius (m), max slope.</li>
</ol>

<h3>Parallelism</h3>
<p>Configure workers in <b>Settings → General → Bathy parallel workers</b>.
Each worker processes one tile at a time from disk.</p>
""")

        # ── Classification ──────────────────────────────────────────
        _add_tab("Classification", """
<h2>Pointcept Deep-Learning Classification</h2>
<p>Open via <b>Tools → Classify (Pointcept)…</b>.  Runs the Pointcept
semantic segmentation model on GPU to assign ASPRS classes.</p>

<h3>Configuration</h3>
<ul>
<li><b>Pointcept Root</b> — path to the bundled Pointcept directory.</li>
<li><b>Model Path</b> — trained checkpoint (.pth).</li>
<li><b>Config File</b> — model configuration (.py).</li>
<li><b>Voxel Size</b> — density normalisation voxel size (default 0.15 m).</li>
<li><b>Smoothing</b> — k-NN label smoothing (yes/no).</li>
</ul>

<h3>How It Works</h3>
<p>Each tile is processed in a separate subprocess.  The model is
loaded from disk to GPU, the LAS file is voxelised, inference runs on
overlapping 50 m blocks with 25 m stride, and output labels are remapped
to ASPRS classes.  Results replace the original LAS file.</p>

<h3>Parallelism</h3>
<p>Configure workers in <b>Settings → General → Classify parallel workers</b>.
<em>Note:</em> on a single GPU, set workers to 1 — each subprocess loads
its own model copy, so parallel workers compete for GPU memory.</p>
""")

        # ── Selection & Edit Tools ──────────────────────────────────
        _add_tab("Selection &amp; Edit", """
<h2>Selection &amp; Manual Edit Tools</h2>

<h3>Selection Modes</h3>
<table border='1' cellpadding='4' cellspacing='0'>
<tr><th>Tool</th><th>Shortcut</th><th>How to Use</th></tr>
<tr><td><b>Select Above</b></td><td>A</td><td>Draw a line; points above
the line are selected.</td></tr>
<tr><td><b>Select Below</b></td><td>L</td><td>Draw a line; points below
the line are selected.</td></tr>
<tr><td><b>Select Rectangle</b></td><td>R</td><td>Drag a rectangle;
points inside are selected.</td></tr>
<tr><td><b>Brush</b></td><td>B</td><td>Circular brush; drag to select
points within the brush radius.</td></tr>
<tr><td><b>Rect Brush</b></td><td>Shift+R</td><td>Rectangular brush with
configurable width/height.</td></tr>
<tr><td><b>Point Info</b></td><td>—</td><td>Click a point to see its
coordinates, classification, and attributes in the properties panel.</td></tr>
</table>

<h3>Quick-Classify Buttons</h3>
<p>Assign the selected points to an ASPRS class using the buttons
in the <b>Properties Panel</b> (right sidebar).  Hotkeys Ctrl+0 through
Ctrl+9, Ctrl+Shift+0–5.  All edits are undoable (Ctrl+Z) via the
SQLite-backed command history.</p>

<h3>Tile Navigation</h3>
<ul>
<li><b>Next Tile:</b> Tab</li>
<li><b>Previous Tile:</b> Shift+Tab</li>
</ul>
""")

        # ── Settings ────────────────────────────────────────────────
        _add_tab("Settings", """
<h2>Settings Dialog</h2>
<p>Open via <b>Tools → Settings…</b></p>

<h3>Keyboard Shortcuts</h3>
<p>27 configurable shortcuts for file operations, tool activation,
selection modes, and quick-classify actions.  Double-click a shortcut
to reassign it.</p>

<h3>General</h3>
<table border='1' cellpadding='4' cellspacing='0'>
<tr><th>Setting</th><th>Range</th><th>Default</th><th>Description</th></tr>
<tr><td><b>Filter parallel workers</b></td><td>1–16</td><td>4</td>
<td>Number of tiles to filter in parallel via ThreadPoolExecutor.</td></tr>
<tr><td><b>Classify parallel workers</b></td><td>1–8</td><td>1</td>
<td>Number of Pointcept subprocesses.  Set to 1 for single GPU.</td></tr>
<tr><td><b>Bathy parallel workers</b></td><td>1–16</td><td>4</td>
<td>Number of tiles to process in parallel for bathymetry.</td></tr>
<tr><td><b>Ground parallel workers</b></td><td>1–16</td><td>4</td>
<td>Number of tiles to classify ground in parallel.</td></tr>
</table>

<h3>Manual Edit Tools</h3>
<table border='1' cellpadding='4' cellspacing='0'>
<tr><th>Setting</th><th>Range</th><th>Default</th></tr>
<tr><td><b>Brush Radius</b></td><td>0.1–50 m</td><td>2.0 m</td></tr>
<tr><td><b>Rectangle Width</b></td><td>0.1–100 m</td><td>5.0 m</td></tr>
<tr><td><b>Rectangle Height</b></td><td>0.1–100 m</td><td>3.0 m</td></tr>
</table>
""")

        # ── Other Tools ─────────────────────────────────────────────
        _add_tab("Other Tools", """
<h2>Other Tools &amp; Dialogs</h2>

<h3>Ground Classification</h3>
<p><b>Tools → Ground Classification…</b> — classify ground points using one of
several algorithms: <b>SMRF</b> (Simple Morphological Filter), <b>EP-PTD</b>
(Edge-Preserving Progressive TIN Densification, Axelsson), <b>APTD</b>
(Adaptive Grid PTD, AGPTD), <b>H-PTD</b> (Fast PTD using adjacent-surface
information), or <b>DL-Hybrid PTD</b> (Pointcept deep-learning prior +
geometric densification).  Select one or more tiles in the tile list to run
the classification on all of them in parallel.</p>

<h3>Ground Classification Parallelism</h3>
<p>Configure workers in <b>Settings → General → Ground parallel workers</b>.
Each worker is a separate Python process, so TIN/SMRF densification scales
across multiple CPU cores.</p>

<h3>Ground Control</h3>
<p><b>Tools → Ground Control…</b> — import ground control points (GCPs)
for accuracy assessment and georeferencing validation.</p>

<h3>Export Raster (DTM / DSM)</h3>
<p><b>Tools → Export Raster…</b> — generate Digital Terrain Model and
Digital Surface Model GeoTIFF rasters from the classified point cloud.
Choose resolution, interpolation method, and output CRS.</p>

<h3>CRS / Projection</h3>
<p><b>Tools → CRS / Projection…</b> — view and change the coordinate
reference system of the project.</p>

<h3>Processing Time Analysis</h3>
<p><b>Tools → Processing Time Analysis…</b> — review per-tile processing
durations for filter, classify, and bathy operations, grouped by batch.</p>

<h3>Preview LAS/LAZ</h3>
<p><b>File → Preview LAS/LAZ</b> — quick-look at LAS/LAZ files before
importing.  Shows point count, extent, CRS, and attribute summary.</p>
""")

        layout.addWidget(tabs)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignRight)

        dlg.exec()

    # ── slot: tile list signals ────────────────────────────────────

    def _on_tile_selected(self, tile_id: str) -> None:
        self.set_status(f"Selected: {tile_id}", timeout=0)
        # Show tile info in properties panel
        tile_info = self._db.get_tile(tile_id)
        if tile_info:
            all_scanners_raw = tile_info.get("all_scanners", "[]")
            try:
                all_scanners = json.loads(all_scanners_raw) if isinstance(all_scanners_raw, str) else all_scanners_raw
            except Exception:
                all_scanners = []
            self._properties_panel.set_selection_count(tile_info.get("point_count", 0))
            # Fetch CRS from DB
            crs_db = ""
            crs_epsg = tile_info.get("crs_epsg")
            if crs_epsg:
                crs_db = f"EPSG:{crs_epsg}"
            fl_sensor_raw = tile_info.get("flightline_sensor_types", "{}")
            try:
                fl_sensor_types = json.loads(fl_sensor_raw) if isinstance(fl_sensor_raw, str) else fl_sensor_raw
            except Exception:
                fl_sensor_types = {}
            self._properties_panel.set_tile_metadata(
                scanner=tile_info.get("scanner", ''),
                all_scanners=all_scanners,
                sensor_type=tile_info.get("sensor_type", ''),
                flight_line=tile_info.get("flight_line", 0),
                flightline_sensor_types=fl_sensor_types,
                point_count=tile_info.get("point_count", 0),
                crs=crs_db,
                filename=tile_info.get("filename", ""),
                modified=self._file_modified(tile_info),
            )
            # Read LAS header for version
            self._populate_las_header(tile_id)

    def _file_modified(self, tile_info: dict) -> str:
        """Return a human-readable modification time for a tile's LAS file."""
        try:
            tiles_dir = self._pm.tiles_dir
            if tiles_dir is None:
                return ""
            las_path = tiles_dir / tile_info["filename"]
            if las_path.is_file():
                from datetime import datetime
                ts = las_path.stat().st_mtime
                return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
        return ""

    def _on_tile_open(self, tile_id: str) -> None:
        """Open a tile in the multi-view for inspection and editing."""
        prev_tile = getattr(self, "_editor", None).tile_id if hasattr(self, "_editor") else None
        prev_was_edited = bool(
            hasattr(self, "_editor") and self._editor.tile_id and self._editor.tile_id != tile_id and self._editor.is_dirty
        )
        if prev_was_edited:
            self.set_status(f"Saving changes to tile {self._editor.tile_id}…", timeout=0)
            self._editor.save_tile()

        # Release lock on previous tile & acquire lock on new tile in background (never block UI thread)
        if self._pm.is_open:
            import threading
            proj_name_bg = self._pm.name or "LiDAR_Project"
            def _bg_lock_ops():
                try:
                    lic = get_license_manager()
                    if not lic.is_logged_in:
                        return
                    if prev_tile and prev_tile != tile_id:
                        try:
                            lic.unlock_tile(proj_name_bg, prev_tile, was_edited=prev_was_edited)
                        except Exception:
                            pass
                    lock_res = lic.lock_tile(proj_name_bg, tile_id)
                    if lock_res.get("locked") and not lock_res.get("acquired"):
                        locked_by = lock_res.get("locked_by", "another team member")
                        QTimer.singleShot(
                            0,
                            lambda lb=locked_by, tid=tile_id: QMessageBox.warning(
                                self,
                                "Tile Locked by Colleague",
                                f"⚠️ Notice: Tile '{tid}' is currently being edited by {lb}.\n\n"
                                "You can inspect points and profile, but please coordinate with your colleague before saving edits.",
                            ),
                        )
                except Exception as exc:
                    logger.debug("Tile lock check failed: %s", exc)
            threading.Thread(target=_bg_lock_ops, daemon=True).start()

        self.set_status(f"Opening {tile_id}…", timeout=0)
        logger.info("Open requested for tile: %s", tile_id)

        # Load full point data once and pass directly into editor (avoids double LAS decompression)
        data = self._tm.load_tile_points_full(tile_id)
        if data is None:
            QMessageBox.warning(self, "Load Error", f"Failed to load tile {tile_id}.")
            return

        # Open in editor reusing already-loaded point arrays
        if not self._editor.open_tile(tile_id, point_data=data):
            QMessageBox.warning(self, "Edit Error", f"Failed to open tile {tile_id} for editing.")
            return

        # Load into multi-view (each viewer filters classes independently)
        self._multi_view.load_tile(tile_id, data)
        self._properties_panel.set_tile_data(data)
        self._properties_panel.set_undo_info(*self._editor.undo_stack_info)

        # Auto-generate DTM if tile has ground-classified points
        tile_info = self._db.get_tile(tile_id)
        if tile_info and tile_info.get("status") in (TileStatus.CLASSIFIED, TileStatus.GROUND, TileStatus.BATHY, TileStatus.EDITED):
            self._multi_view._view_dtm.generate_dtm()

        # Populate metadata panel
        if tile_info:
            all_scanners_raw = tile_info.get("all_scanners", "[]")
            try:
                all_scanners = json.loads(all_scanners_raw) if isinstance(all_scanners_raw, str) else all_scanners_raw
            except Exception:
                all_scanners = []
            fl_sensor_raw = tile_info.get("flightline_sensor_types", "{}")
            try:
                fl_sensor_types = json.loads(fl_sensor_raw) if isinstance(fl_sensor_raw, str) else fl_sensor_raw
            except Exception:
                fl_sensor_types = {}
            # Fetch CRS from DB (may not be in LAS file VLR)
            crs_db = ""
            crs_epsg = tile_info.get("crs_epsg")
            if crs_epsg:
                crs_db = f"EPSG:{crs_epsg}"
            self._properties_panel.set_tile_metadata(
                scanner=tile_info.get("scanner", ''),
                all_scanners=all_scanners,
                sensor_type=tile_info.get("sensor_type", ''),
                flight_line=tile_info.get("flight_line", 0),
                flightline_sensor_types=fl_sensor_types,
                point_count=tile_info.get("point_count", 0),
                crs=crs_db,
                filename=tile_info.get("filename", ""),
                modified=self._file_modified(tile_info),
            )
            self._properties_panel.set_tile_qc_info(
                tile_info.get("qc_status"),
                tile_info.get("qc_comment"),
            )
            self._populate_las_header(tile_id)

        self.set_status(f"Opened: {tile_id} ({data['x'].size:,} points)", timeout=5000)

    # ── slot: profile line ────────────────────────────────────

    def _on_profile_line_defined(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> None:
        """Handle a newly-drawn profile line from the DTM view."""
        logger.info("Profile line: %s → %s", start_xy, end_xy)

        if self._editor.tile_id is None:
            return

        self._profile_start = start_xy
        self._profile_end = end_xy

        # Set corridor display in DTM view
        self._multi_view._view_dtm.set_profile_corridor(
            start_xy, end_xy, self._profile_width,
        )

        # Tell profile view the current width
        self._multi_view._view_profile.set_profile_width(self._profile_width)

        profile = self._editor.extract_profile(start_xy, end_xy, self._profile_width)
        if profile is None:
            return

        # Update profile view
        self._multi_view._view_profile.set_profile_data(
            profile.distances,
            profile.elevations,
            profile.classifications,
            intensities=profile.intensities,
            indices=profile.indices,
            xs=profile.xs,
            ys=profile.ys,
            zs=profile.elevations,  # elevations ARE the Z values
            return_numbers=profile.return_numbers,
            point_source_ids=profile.point_source_ids,
        )

        # Extract DTM profile for reference line
        if self._multi_view._view_dtm._dtm_grid_x is not None:
            from ..dtm_generator import extract_dtm_profile
            view_dtm = self._multi_view._view_dtm
            dtm_d, dtm_z = extract_dtm_profile(
                view_dtm._dtm_grid_x,
                view_dtm._dtm_grid_y,
                view_dtm._dtm_grid_z,
                start_xy,
                end_xy,
            )
            self._dtm_ref_distances = dtm_d
            self._dtm_ref_elevations = dtm_z
            self._multi_view._view_profile.set_dtm_reference(dtm_d, dtm_z)

        if len(profile.distances) > 0:
            self.set_status(
                f"Profile: {len(profile.distances)} pts / {profile.distances[-1]:.1f} m "
                f"(width={self._profile_width:.1f} m, Ctrl+Scroll to adjust)",
                timeout=8000,
            )
        else:
            self.set_status(
                f"Profile: 0 points in corridor (width={self._profile_width:.1f} m)",
                timeout=5000,
            )

    def _on_profile_selection(self, mask: np.ndarray) -> None:
        """Called when the user makes a selection in the profile view."""
        # Store selection in the editor so classify buttons can use it
        self._editor.set_selection(mask)
        count = self._editor.selected_count
        self._properties_panel.set_selection_count(count)

    def _on_point_hovered(self, idx: int, x: float, y: float, z: float,
                          classification: int, intensity: int) -> None:
        """Update the properties panel when hovering over or clicking a point.
        Only updates when the Point Info tool is active."""
        if not self._properties_panel.point_info_active:
            return
        self._properties_panel.set_point_info(
            x=x, y=y, z=z,
            classification=classification,
            intensity=intensity,
            point_index=idx,
        )

    def _on_point_info_toggled(self, active: bool) -> None:
        """Propagate Point Info toggle state to both views."""
        self._multi_view._view_3d.point_info_active = active
        self._multi_view._view_profile.point_info_active = active

    def _on_profile_width_changed(self, new_width: float) -> None:
        """Called when the user scrolls to change the profile corridor width (debounced extraction)."""
        if self._editor.tile_id is None or self._profile_start is None:
            return
        self._profile_width = new_width
        # Update lightweight DTM corridor visual immediately
        self._multi_view._view_dtm.set_profile_corridor(
            self._profile_start, self._profile_end, new_width,
        )
        # Debounce heavy profile extraction so rapid Ctrl+Scroll never freezes the UI
        if not hasattr(self, "_profile_width_timer"):
            self._profile_width_timer = QTimer(self)
            self._profile_width_timer.setSingleShot(True)
            self._profile_width_timer.setInterval(120)
            self._profile_width_timer.timeout.connect(self._apply_debounced_profile_width)
        self._profile_width_timer.start()

    def _apply_debounced_profile_width(self) -> None:
        if self._editor.tile_id is None or self._profile_start is None:
            return
        profile = self._editor.extract_profile(
            self._profile_start, self._profile_end, self._profile_width
        )
        if profile is None:
            return
        self._multi_view._view_profile.set_profile_data(
            profile.distances, profile.elevations, profile.classifications,
            intensities=profile.intensities,
            indices=profile.indices,
            xs=profile.xs,
            ys=profile.ys,
            zs=profile.elevations,
            return_numbers=profile.return_numbers,
            point_source_ids=profile.point_source_ids,
        )
        # Restore DTM reference line
        if self._dtm_ref_distances is not None:
            self._multi_view._view_profile.set_dtm_reference(
                self._dtm_ref_distances, self._dtm_ref_elevations,
            )
        self.set_status(
            f"Profile width: {self._profile_width:.1f} m — "
            f"{len(profile.distances)} pts (Ctrl+Scroll to adjust)",
            timeout=3000,
        )

    # ── slot: classification from properties panel ─────────────

    def _on_classify_selected(self, new_class: int) -> None:
        """Assign a new class to currently selected profile points."""
        if self._editor.selected_count == 0:
            self.set_status("No points selected — select points in the profile view first", timeout=3000)
            return

        ok = self._editor.assign_class(new_class)
        if ok:
            self._properties_panel.set_selection_count(0)
            self._properties_panel.set_undo_info(*self._editor.undo_stack_info)

            # Update Profile View in RAM (instant repaint, preserves zoom/pan)
            profile = self._editor.profile
            if profile is not None:
                self._multi_view._view_profile.update_classifications(profile.classifications)
                self._multi_view._apply_class_visibility("profile")

            # Update 3D View in RAM (fast color recomputation, preserves camera)
            v3d = self._multi_view._view_3d
            if self._editor.point_data is not None and "classification" in self._editor.point_data:
                v3d.update_point_classifications(self._editor.point_data["classification"])

            # Mark tile and project dirty
            if self._editor.tile_id:
                self._tile_list_widget.update_tile_status(
                    self._editor.tile_id, TileStatus.EDITED
                )
                self._mark_project_dirty()

            # Debounce DTM regeneration so rapid editing remains fluid
            self._dtm_update_timer.start(1500)

            self.set_status(
                f"Reclassified points to class {new_class} (in RAM)",
                timeout=1500,
            )

    # ── slot: undo / redo ─────────────────────────────────────

    def _on_undo(self) -> None:
        desc = self._editor.undo()
        if desc:
            self._properties_panel.set_undo_info(*self._editor.undo_stack_info)
            profile = self._editor.profile
            if profile is not None:
                self._multi_view._view_profile.update_classifications(profile.classifications)
                self._multi_view._apply_class_visibility("profile")
            v3d = self._multi_view._view_3d
            if self._editor.point_data is not None and "classification" in self._editor.point_data:
                v3d.update_point_classifications(self._editor.point_data["classification"])
            if self._editor.tile_id:
                self._tile_list_widget.update_tile_status(
                    self._editor.tile_id, TileStatus.EDITED
                )
                self._mark_project_dirty()
            self._dtm_update_timer.start(1500)
            self.set_status(f"Undo: {desc} (in RAM)", timeout=2000)

    def _on_redo(self) -> None:
        desc = self._editor.redo()
        if desc:
            self._properties_panel.set_undo_info(*self._editor.undo_stack_info)
            profile = self._editor.profile
            if profile is not None:
                self._multi_view._view_profile.update_classifications(profile.classifications)
                self._multi_view._apply_class_visibility("profile")
            v3d = self._multi_view._view_3d
            if self._editor.point_data is not None and "classification" in self._editor.point_data:
                v3d.update_point_classifications(self._editor.point_data["classification"])
            if self._editor.tile_id:
                self._tile_list_widget.update_tile_status(
                    self._editor.tile_id, TileStatus.EDITED
                )
                self._mark_project_dirty()
            self._dtm_update_timer.start(1500)
            self.set_status(f"Redo: {desc} (in RAM)", timeout=2000)

    def _regenerate_dtm(self) -> None:
        """Regenerate DTM from the current editor tile data after an edit."""
        if self._editor.tile_id and self._editor.point_data is not None:
            self._multi_view._view_dtm.load_points(self._editor.point_data)
            self._multi_view._view_dtm.generate_dtm()

    def _on_tiles_filter(self, tile_ids: List[str]) -> None:
        self._on_filter()

    def _on_tiles_classify(self, tile_ids: List[str]) -> None:
        self._on_classify()

    def _on_tiles_export(self, tile_ids: List[str]) -> None:
        self._on_export_raster(tile_ids)

    def _on_tiles_delete(self, tile_ids: List[str]) -> None:
        reply = QMessageBox.question(
            self,
            "Delete Tiles",
            f"Are you sure you want to delete {len(tile_ids)} tile(s)?\n\n"
            f"This will remove the tile files from disk and cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return

        for tid in tile_ids:
            tile_info = self._db.get_tile(tid)
            if tile_info is None:
                continue
            las_path = tiles_dir / tile_info["filename"]
            if las_path.exists():
                las_path.unlink()
            # Also remove backup if present
            backup = las_path.with_suffix(las_path.suffix + ".bak")
            if backup.exists():
                backup.unlink()
            with self._db.connect() as conn:
                self._db.delete_tile(conn, tid)

        self._refresh_tile_list()
        self._mark_project_dirty()
        self.set_status(f"Deleted {len(tile_ids)} tile(s)", timeout=5000)

    # ── helpers ────────────────────────────────────────────────────

    def _multi_load_for_edit(self, point_data: dict) -> None:
        """
        Refresh 3D + DTM views after an edit, preserving the profile view
        if a profile is already loaded in the editor.
        """
        # Keep tile data in sync for the info button
        self._properties_panel.set_tile_data(point_data)

        # Update 3D (full data — class visibility is applied inside the view)
        self._multi_view._view_3d.load_point_cloud(
            point_data["x"], point_data["y"], point_data["z"],
            point_data.get("classification"),
            point_data.get("intensity"),
            point_data.get("return_number"),
            point_data.get("point_source_id"),
        )
        # Update DTM (full data — DTM is generated from ground class only)
        self._multi_view._view_dtm.load_points(point_data)

        # Re-apply per-viewer class visibility after reloading
        self._multi_view._apply_all_class_visibility()

        # Refresh profile view if a profile exists in the editor
        profile = self._editor.profile
        if profile is not None and len(profile.distances) > 0:
            profile_indices = np.asarray(profile.indices)
            n_class = len(point_data["classification"])
            if (
                profile_indices.size == len(profile.distances)
                and profile_indices.size > 0
                and int(profile_indices.max()) < n_class
            ):
                new_cls = point_data["classification"][profile_indices]
                self._multi_view._view_profile.set_profile_data(
                    profile.distances,
                    profile.elevations,
                    new_cls,
                    intensities=profile.intensities,
                    indices=profile_indices,
                    xs=profile.xs,
                    ys=profile.ys,
                    zs=profile.elevations,
                    return_numbers=profile.return_numbers,
                    point_source_ids=profile.point_source_ids,
                )
                self._multi_view._apply_class_visibility("profile")
                if self._dtm_ref_distances is not None:
                    self._multi_view._view_profile.set_dtm_reference(
                        self._dtm_ref_distances, self._dtm_ref_elevations
                    )
            else:
                logger.warning(
                    "Profile indices are stale after edit (max=%s, data has %d) — keeping previous profile view",
                    int(profile_indices.max()) if profile_indices.size else 0,
                    n_class,
                )

    def _start_import(self, directory: str) -> None:
        """Launch the import wizard with a pre-selected directory."""
        if not self._pm.is_open:
            QMessageBox.information(
                self, "No Project Open",
                "Please create or open a project before importing data."
            )
            return
        wizard = ImportWizard(self._tm, parent=self, preselected_dir=directory)
        if wizard.exec() == ImportWizard.Accepted:
            self._refresh_tile_list()
            self.set_status(
                f"Imported {len(wizard.imported_tile_ids)} tile(s)", timeout=5000
            )

    def _sync_db(self) -> None:
        """Sync MainWindow and TileManager DB to match ProjectManager's DB.

        After :meth:`ProjectManager.create` or :meth:`ProjectManager.open`,
        the project manager holds a new on-disk database — but MainWindow
        and TileManager still reference the old (often ``:memory:``) one.
        This method rebinds both to the live project database.
        """
        if self._pm.db is not None:
            self._db = self._pm.db
            self._tm._db = self._pm.db
            logger.debug("DB synced to project database")

    def _refresh_tile_list(self) -> None:
        """Reload tiles from the database into the tile list widget."""
        if self._pm.is_open and self._db is not None:
            tiles = self._db.get_all_tiles()
            self._tile_list_widget.set_tiles(tiles)
            self.set_status(f"Loaded {len(tiles)} tile(s)", timeout=3000)
        else:
            self._tile_list_widget.set_tiles([])

    def _populate_las_header(self, tile_id: str) -> None:
        """Read the LAS file header for version/CRS info and update metadata panel."""
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return
        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return
        try:
            import laspy

            # Parse all_scanners and flightline_sensor_types from DB
            all_scanners_raw = tile_info.get("all_scanners", "[]")
            try:
                all_scanners = json.loads(all_scanners_raw) if isinstance(all_scanners_raw, str) else all_scanners_raw
            except Exception:
                all_scanners = []
            fl_sensor_raw = tile_info.get("flightline_sensor_types", "{}")
            try:
                fl_sensor_types = json.loads(fl_sensor_raw) if isinstance(fl_sensor_raw, str) else fl_sensor_raw
            except Exception:
                fl_sensor_types = {}

            with laspy.open(las_path) as reader:
                hdr = reader.header
                las_ver = f"{hdr.version.major}.{hdr.version.minor}"
                # Try to extract CRS from VLRs (WKT or GeoTIFF)
                crs_str = ""
                try:
                    for vlr in getattr(hdr, 'vlrs', []):
                        rec_id = getattr(vlr, 'record_id', None)
                        if rec_id == 2112:  # WKT OGC CS
                            crs_str = str(vlr.record_data.decode('utf-8', errors='replace'))[:80]
                            break
                except Exception:
                    pass
                # Fall back to DB CRS if LAS file has no CRS VLR
                if not crs_str:
                    crs_epsg = tile_info.get("crs_epsg")
                    if crs_epsg:
                        crs_str = f"EPSG:{crs_epsg} (assigned)"
                self._properties_panel.set_tile_metadata(
                    scanner=tile_info.get("scanner", ''),
                    all_scanners=all_scanners,
                    sensor_type=tile_info.get("sensor_type", ''),
                    flight_line=tile_info.get("flight_line", 0),
                    flightline_sensor_types=fl_sensor_types,
                    las_version=las_ver,
                    point_count=tile_info.get("point_count", 0),
                    crs=crs_str,
                    filename=tile_info.get("filename", ""),
                    modified=self._file_modified(tile_info),
                )
        except Exception:
            pass

    # ── recent projects ─────────────────────────────────────────

    _RECENT_FILE = ".recent_projects.json"
    _MAX_RECENT = 8

    @classmethod
    def _load_recent_projects(cls) -> list[str]:
        try:
            with open(cls._RECENT_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return [p for p in data if Path(p).is_dir()]
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return []

    @classmethod
    def _save_recent_projects(cls, paths: list[str]) -> None:
        try:
            with open(cls._RECENT_FILE, "w") as f:
                json.dump(paths[: cls._MAX_RECENT], f)
        except Exception:
            pass

    def _add_recent_project(self, path: str) -> None:
        recent = self._load_recent_projects()
        if path in recent:
            recent.remove(path)
        recent.insert(0, path)
        self._save_recent_projects(recent)
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        self._recent_menu.clear()
        recent = self._load_recent_projects()
        if not recent:
            noop = QAction("(No recent projects)", self)
            noop.setEnabled(False)
            self._recent_menu.addAction(noop)
            return
        for p in recent:
            action = QAction(Path(p).name, self)
            action.setToolTip(p)
            action.triggered.connect(lambda checked, path=p: self._open_recent(path))
            self._recent_menu.addAction(action)

    def _open_recent(self, path: str) -> None:
        if not self._confirm_save_if_needed():
            return
        try:
            self._pm.open(path)
            self._sync_db()
            self._clear_project_dirty()
            self._refresh_tile_list()
            self._add_recent_project(path)
            self.set_status(f"Opened: {self._pm.metadata.get('name', path)}")
        except Exception as exc:
            logger.error("Failed to open recent project: %s", exc)
            QMessageBox.critical(self, "Error", f"Failed to open project:\n{exc}")
