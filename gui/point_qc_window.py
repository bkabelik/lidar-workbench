"""
point_qc_window.py - LiDAR Quality Control & High-Performance Raster/Vector Map Viewer.

Features:
- High-performance 2D GIS visualization using PyQtGraph with 1:1 spatial aspect ratio.
- Decimated & windowed streaming of massive project GeoTIFFs (60 FPS pan/zoom).
- Native LiDAR QC generation: Point Density (pts/m²), Point Spacing (m), and Strip Differences (dZ).
- Automatic vector tile grid generation with dynamic text label scaling.
- Layer management with hierarchical folder grouping, open/close file lifecycle, and SSD workspace persistence.
- Interactive crosshairs displaying coordinate (X, Y) and pixel value at cursor.
- Click-to-jump to 3D LiDAR view and box-selection for multi-tile bulk loading.
"""

from __future__ import annotations

import os
# Ensure PyQtGraph binds to PySide6
os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import numpy as np
import pyproj
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..point_qc import (
    _get_tile_bbox,
    batch_export_all_strip_differences,
    generate_density_raster,
    generate_max_strip_difference_raster,
    generate_spacing_raster,
    generate_strip_difference_raster,
    generate_tile_grid_vector,
)
from .point_qc_layers import (
    LayerGroup,
    OSMBasemapLayer,
    RasterLayer,
    VectorFeature,
    VectorLayer,
    load_layer_workspace,
    save_layer_workspace,
)
from .osm_basemap import BASEMAP_PROVIDERS, OSMBasemapWorker

logger = logging.getLogger(__name__)


# ── QC Worker Thread ────────────────────────────────────────────────────────

class _QCWorker(QThread):
    """Background worker for computing QC rasters without blocking GUI."""
    progress = Signal(int, int, str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        task_type: str,  # "density", "spacing", "strip_diff", "tile_grid"
        tile_manager: Any,
        database: Any,
        params: dict,
    ):
        super().__init__()
        self.task_type = task_type
        self.tile_manager = tile_manager
        self.database = database
        self.params = params

    def run(self) -> None:
        try:
            if self.task_type == "density":
                res = generate_density_raster(
                    tile_manager=self.tile_manager,
                    database=self.database,
                    tile_ids=self.params.get("tile_ids"),
                    cell_size=self.params.get("cell_size", 1.0),
                    output_path=self.params.get("output_path"),
                    return_filter=self.params.get("return_filter", "all"),
                    progress_callback=self._on_progress,
                )
                self.finished.emit(res)
            elif self.task_type == "spacing":
                res = generate_spacing_raster(
                    density_raster_path=self.params.get("density_path"),
                    output_path=self.params.get("output_path"),
                )
                self.finished.emit(res)
            elif self.task_type == "strip_diff":
                diff_mode = self.params.get("diff_mode", "pairwise")
                if diff_mode == "max_all":
                    res = generate_max_strip_difference_raster(
                        tile_manager=self.tile_manager,
                        database=self.database,
                        tile_ids=self.params.get("tile_ids"),
                        cell_size=self.params.get("cell_size", 1.0),
                        output_path=self.params.get("output_path"),
                        progress_callback=self._on_progress,
                    )
                elif diff_mode == "batch":
                    res = batch_export_all_strip_differences(
                        tile_manager=self.tile_manager,
                        database=self.database,
                        cell_size=self.params.get("cell_size", 1.0),
                        output_dir=self.params.get("output_dir"),
                        progress_callback=self._on_progress,
                    )
                else:
                    res = generate_strip_difference_raster(
                        tile_manager=self.tile_manager,
                        database=self.database,
                        tile_ids=self.params.get("tile_ids"),
                        strip_a=self.params.get("strip_a"),
                        strip_b=self.params.get("strip_b"),
                        cell_size=self.params.get("cell_size", 1.0),
                        output_path=self.params.get("output_path"),
                        progress_callback=self._on_progress,
                    )
                self.finished.emit(res)
            elif self.task_type == "tile_grid":
                res = generate_tile_grid_vector(
                    database=self.database,
                    output_path=self.params.get("output_path"),
                )
                self.finished.emit(res)
        except Exception as exc:
            logger.exception("Error running QC task %s", self.task_type)
            self.error.emit(str(exc))

    def _on_progress(self, curr: int, total: int, msg: str) -> None:
        self.progress.emit(curr, total, msg)


# ── Interactive Colorbar Legend Widget ──────────────────────────────────────

class QCLegendWidget(QWidget):
    """
    Renders an interactive, high-contrast horizontal color legend bar
    with tick marks, numerical values, and physical units.
    Supports dynamic scaling for HD, 2K, and 4K displays, drag-and-drop repositioning,
    and interactive zoom (Ctrl + mouse wheel or right-click menu).
    """

    scale_changed = Signal(float)
    position_reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, is_overlay: bool = False, scale: float = 1.0):
        super().__init__(parent)
        self.is_overlay = is_overlay
        self.scale_factor: float = scale
        self.cmap_name: str = "viridis"
        self.vmin: float = 0.0
        self.vmax: float = 50.0
        self.unit: str = "pts/m²"
        self.title: str = "Point Density"
        self._pixmap_cache: Optional[QPixmap] = None
        self._cached_key: Tuple[str, int, int] = ("", 0, 0)
        self._drag_pos: Optional[QPointF] = None
        self._custom_pos: bool = False

        if is_overlay:
            self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
            self.setCursor(Qt.OpenHandCursor)
        self.set_scale_factor(scale)

    def set_scale_factor(self, scale: float) -> None:
        self.scale_factor = max(0.75, min(3.5, float(scale)))
        self._pixmap_cache = None
        s = self.scale_factor
        if self.is_overlay:
            w = int(round(300 * s))
            h = int(round(70 * s))
            self.setFixedSize(w, h)
        else:
            self.setMinimumSize(int(round(220 * min(1.5, s))), int(round(65 * min(1.5, s))))
            self.setMaximumHeight(int(round(90 * min(1.5, s))))
        self.update()

    def set_layer(self, layer: Optional[Any]) -> None:
        if layer is None or not getattr(layer, "visible", True):
            self.hide()
            return

        self.cmap_name = getattr(layer, "colormap_name", "viridis") or "viridis"
        self.vmin = layer.vmin if getattr(layer, "vmin", None) is not None else 0.0
        self.vmax = layer.vmax if getattr(layer, "vmax", None) is not None else 1.0
        self.unit = getattr(layer, "unit", "")
        self.title = getattr(layer, "display_title", getattr(layer, "name", "Raster"))
        self._pixmap_cache = None
        self.show()
        self.update()

    def set_style(
        self, cmap_name: str, vmin: float, vmax: float, unit: str = "", title: str = ""
    ) -> None:
        self.cmap_name = cmap_name
        self.vmin = vmin
        self.vmax = vmax
        if unit:
            self.unit = unit
        if title:
            self.title = title
        self._pixmap_cache = None
        self.update()

    def _format_tick_value(self, val: float, span: float) -> str:
        if self.unit == "pts/m²":
            if span < 5:
                return f"{val:.1f}"
            return f"{round(val):.0f}"
        elif self.unit == "m":
            if abs(span) <= 2.0 and max(abs(self.vmin), abs(self.vmax)) <= 5.0:
                cm_val = val * 100.0
                if abs(cm_val) < 0.05:
                    return "0 cm"
                if abs(cm_val - round(cm_val)) < 0.05:
                    return f"{int(round(cm_val)):+d} cm" if self.vmin < 0 else f"{int(round(cm_val))} cm"
                else:
                    return f"{cm_val:+.1f} cm" if self.vmin < 0 else f"{cm_val:.1f} cm"
            else:
                if span < 10:
                    return f"{val:.2f} m"
                return f"{val:.1f} m"
        else:
            if abs(val) < 10:
                return f"{val:.2f}"
            return f"{val:.1f}"

    def mousePressEvent(self, ev):
        if self.is_overlay and ev.button() == Qt.LeftButton:
            self._drag_pos = ev.pos()
            self.setCursor(Qt.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self.is_overlay and self._drag_pos is not None:
            self._custom_pos = True
            delta = ev.pos() - self._drag_pos
            new_pos = self.pos() + delta
            if self.parentWidget():
                pw = self.parentWidget().width()
                ph = self.parentWidget().height()
                nx = max(0, min(new_pos.x(), pw - self.width()))
                ny = max(0, min(new_pos.y(), ph - self.height()))
                self.move(nx, ny)
            else:
                self.move(new_pos)
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self.is_overlay and ev.button() == Qt.LeftButton:
            self._drag_pos = None
            self.setCursor(Qt.OpenHandCursor)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def wheelEvent(self, ev):
        if self.is_overlay and ev.modifiers() & Qt.ControlModifier:
            delta = ev.angleDelta().y()
            if delta > 0:
                new_scale = min(3.5, round((self.scale_factor + 0.25) * 4) / 4)
            else:
                new_scale = max(0.75, round((self.scale_factor - 0.25) * 4) / 4)
            self.scale_changed.emit(new_scale)
            ev.accept()
            return
        super().wheelEvent(ev)

    def contextMenuEvent(self, ev):
        menu = QMenu(self)
        menu.setTitle("Color Legend")

        scale_menu = menu.addMenu("🔍 Legend Size (HD / 4K)")
        scale_presets = [
            ("100% (Standard HD)", 1.0),
            ("125%", 1.25),
            ("150% (Medium)", 1.5),
            ("175%", 1.75),
            ("200% (4K UHD)", 2.0),
            ("250% (Large 4K)", 2.5),
            ("300% (Huge 4K)", 3.0),
        ]
        for name, val in scale_presets:
            act = scale_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(abs(self.scale_factor - val) < 0.05)
            act.triggered.connect(lambda checked=False, s=val: self.scale_changed.emit(s))

        menu.addSeparator()
        if self.is_overlay:
            if self._custom_pos:
                reset_act = menu.addAction("↺ Reset to Bottom-Right")
                reset_act.triggered.connect(self._reset_position)
            hide_act = menu.addAction("✕ Hide Legend")
            hide_act.triggered.connect(self.hide)

        menu.exec_(ev.globalPos())

    def _reset_position(self) -> None:
        self._custom_pos = False
        self.position_reset_requested.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect()
        w = rect.width()
        h = rect.height()
        s = self.scale_factor

        # Background
        if self.is_overlay:
            bg_brush = QColor(24, 24, 24, 220)
            border_pen = QPen(QColor(80, 80, 80, 200), max(1.0, 1.0 * s))
            painter.setBrush(bg_brush)
            painter.setPen(border_pen)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 6 * s, 6 * s)
        else:
            bg_brush = QColor(30, 30, 30, 255)
            border_pen = QPen(QColor(60, 60, 60, 200), 1.0)
            painter.setBrush(bg_brush)
            painter.setPen(border_pen)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 4 * s, 4 * s)

        margin_x = int(round(12 * s))
        margin_y = int(round(6 * s))
        title_h = int(round(18 * s))

        # Title text at top
        title_font = QFont("SansSerif", max(8, int(round(8.5 * s))), QFont.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(220, 220, 220))
        unit_str = f" ({self.unit})" if self.unit else ""
        header_text = f"{self.title}{unit_str}"
        painter.drawText(QRectF(margin_x, margin_y, w - 2 * margin_x, title_h), Qt.AlignLeft | Qt.AlignVCenter, header_text)

        # Color bar rect
        bar_y = margin_y + title_h + int(round(2 * s))
        bar_h = int(round(14 * s))
        bar_w = max(20, w - 2 * margin_x)

        # Generate / draw pixmap gradient
        cache_key = (self.cmap_name, bar_w, bar_h)
        if self._pixmap_cache is None or self._cached_key != cache_key:
            try:
                cmap = matplotlib.colormaps.get_cmap(self.cmap_name)
                samples = np.linspace(0.0, 1.0, 256)
                rgba = (cmap(samples) * 255).astype(np.uint8)
                img_data = np.tile(rgba[np.newaxis, :, :], (bar_h, 1, 1)).copy()
                qimg = QImage(img_data.data, 256, bar_h, 256 * 4, QImage.Format_RGBA8888)
                self._pixmap_cache = QPixmap.fromImage(qimg).scaled(
                    bar_w, bar_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
                )
                self._cached_key = cache_key
            except Exception:
                self._pixmap_cache = None

        if self._pixmap_cache is not None:
            painter.drawPixmap(margin_x, bar_y, self._pixmap_cache)
        else:
            painter.fillRect(margin_x, bar_y, bar_w, bar_h, QColor(100, 100, 100))

        # Bar outline
        painter.setPen(QPen(QColor(200, 200, 200, 120), max(1.0, 1.0 * s)))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(margin_x, bar_y, bar_w, bar_h)

        # Tick marks & labels (5 ticks)
        tick_font = QFont("SansSerif", max(7, int(round(7.5 * s))))
        painter.setFont(tick_font)
        painter.setPen(QColor(200, 200, 200))

        tick_len = int(round(4 * s))
        lbl_h = int(round(18 * s))
        lbl_w = int(round(68 * s))
        lbl_y = bar_y + bar_h + tick_len + 2

        fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
        span = self.vmax - self.vmin

        for i, frac in enumerate(fractions):
            val = self.vmin + frac * span
            tx = margin_x + frac * bar_w
            painter.drawLine(int(round(tx)), bar_y + bar_h, int(round(tx)), bar_y + bar_h + tick_len)

            lbl = self._format_tick_value(val, span)
            if i == 0:
                align = Qt.AlignLeft | Qt.AlignTop
                rect_text = QRectF(tx, lbl_y, lbl_w, lbl_h)
            elif i == len(fractions) - 1:
                align = Qt.AlignRight | Qt.AlignTop
                rect_text = QRectF(tx - lbl_w, lbl_y, lbl_w, lbl_h)
            else:
                align = Qt.AlignHCenter | Qt.AlignTop
                rect_text = QRectF(tx - lbl_w / 2.0, lbl_y, lbl_w, lbl_h)

            painter.drawText(rect_text, align, lbl)


# ── Custom ViewBox for Navigation & Selection ───────────────────────────────

class QCViewBox(pg.ViewBox):
    """Custom ViewBox with modes: Pan, Click-Jump, and Rubberband Box Select."""
    tile_clicked = Signal(float, float)
    box_selected = Signal(float, float, float, float)
    mouse_moved = Signal(float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = "pan"  # "pan", "click_jump", "box_select"
        self._selection_rect_item = None
        self._drag_start_pos = None

    def mousePressEvent(self, ev):
        if self.mode == "click_jump" and ev.button() == Qt.LeftButton:
            pt = self.mapSceneToView(ev.scenePos())
            self.tile_clicked.emit(pt.x(), pt.y())
            ev.accept()
            return
        elif self.mode == "box_select" and ev.button() == Qt.LeftButton:
            self._drag_start_pos = self.mapSceneToView(ev.scenePos())
            if self._selection_rect_item is None:
                self._selection_rect_item = QGraphicsRectItem()
                pen = QPen(QColor(0, 220, 255, 230), 1.5, Qt.DashLine)
                self._selection_rect_item.setPen(pen)
                self._selection_rect_item.setBrush(QColor(0, 220, 255, 40))
                self.addItem(self._selection_rect_item)
            self._selection_rect_item.setRect(
                QRectF(self._drag_start_pos.x(), self._drag_start_pos.y(), 0, 0)
            )
            self._selection_rect_item.show()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pt = self.mapSceneToView(ev.scenePos())
        self.mouse_moved.emit(pt.x(), pt.y())
        if self.mode == "box_select" and self._drag_start_pos is not None:
            x0 = min(self._drag_start_pos.x(), pt.x())
            y0 = min(self._drag_start_pos.y(), pt.y())
            w = abs(pt.x() - self._drag_start_pos.x())
            h = abs(pt.y() - self._drag_start_pos.y())
            if self._selection_rect_item:
                self._selection_rect_item.setRect(QRectF(x0, y0, w, h))
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self.mode == "box_select" and self._drag_start_pos is not None and ev.button() == Qt.LeftButton:
            pt = self.mapSceneToView(ev.scenePos())
            x0 = min(self._drag_start_pos.x(), pt.x())
            x1 = max(self._drag_start_pos.x(), pt.x())
            y0 = min(self._drag_start_pos.y(), pt.y())
            y1 = max(self._drag_start_pos.y(), pt.y())
            self._drag_start_pos = None
            self.box_selected.emit(x0, y0, x1, y1)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)


# ── Main Point QC Window ───────────────────────────────────────────────────

class PointQCWindow(QMainWindow):
    """
    High-performance 2D GIS raster and vector viewer with built-in LiDAR QC tools.
    """
    jump_to_tile = Signal(str)
    bulk_load_tiles = Signal(list)

    def __init__(
        self,
        tile_manager: Any = None,
        database: Any = None,
        project_dir: Optional[str] = None,
        selected_tile_ids: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.tile_manager = tile_manager
        self.database = database
        self.project_dir = Path(project_dir) if project_dir else Path(".")
        self.selected_tile_ids = selected_tile_ids or []

        self.setWindowTitle("Point QC & Map Viewer — LiDAR Workbench")
        self.resize(1350, 850)

        # Layer storage
        self.groups: List[LayerGroup] = [
            LayerGroup("QC Rasters"),
            LayerGroup("Vector Grids"),
            LayerGroup("Products"),
            LayerGroup("Basemaps"),
        ]
        self._tile_grid_layer: Optional[VectorLayer] = None
        self._active_raster_layer: Optional[RasterLayer] = None
        self._3d_synced_keys: set = set()

        # Web Basemap worker & individual selectable layers (Google Satellite, Austria basemap.at Ortho, Hybrid, ESRI, OSM)
        self._basemap_provider: str = "google_satellite"
        self._osm_worker = OSMBasemapWorker(self)
        self._osm_worker.mosaic_ready.connect(self._on_osm_mosaic_ready)
        self._basemap_layers: Dict[str, OSMBasemapLayer] = {}
        init_crs = self._detect_project_crs()
        for pid, spec in BASEMAP_PROVIDERS.items():
            bl = OSMBasemapLayer(spec["label"], crs=init_crs, visible=False)
            bl._provider_id = pid  # type: ignore[attr-defined]
            self._basemap_layers[pid] = bl
            self.groups[-1].add_layer(bl)
        self._osm_layer = self._basemap_layers[self._basemap_provider]

        # Graphics item caches
        self._raster_items: Dict[str, pg.ImageItem] = {}
        self._vector_path_items: Dict[str, QGraphicsPathItem] = {}
        self._vector_text_items: Dict[str, List[pg.TextItem]] = {}
        self._highlight_items: List[QGraphicsRectItem] = []

        self._active_selected_tids: List[str] = []
        self._qc_worker: Optional[_QCWorker] = None
        self._initial_legend_scale: float = self._detect_initial_legend_scale()

        self._view_debounce_timer = QTimer(self)
        self._view_debounce_timer.setSingleShot(True)
        self._view_debounce_timer.timeout.connect(self._do_view_range_update)
        self._last_osm_raw_rgba: Optional[np.ndarray] = None
        self._last_osm_bounds: Optional[Tuple[float, float, float, float]] = None

        # Build UI
        self._setup_toolbar()
        self._setup_central_canvas()
        self._setup_left_dock()
        self._setup_status_bar()

        # Check for existing tile grid or QC files in project
        self._scan_and_load_default_layers()

        # Drag and Drop support (handles dropped rasters, vectors, workspaces)
        self.setAcceptDrops(True)
        self._plot_widget.setAcceptDrops(True)
        self._plot_widget.viewport().setAcceptDrops(True)
        self._plot_widget.installEventFilter(self)
        self._plot_widget.viewport().installEventFilter(self)
        self._tree.setAcceptDrops(True)
        self._tree.installEventFilter(self)

    # ── UI Construction ─────────────────────────────────────────────────────

    def _setup_toolbar(self) -> None:
        tb = self.addToolBar("Navigation")
        tb.setMovable(False)

        # Mode group
        self._pan_action = QAction("✋ Pan / Zoom", self)
        self._pan_action.setCheckable(True)
        self._pan_action.setChecked(True)
        self._pan_action.triggered.connect(lambda: self._set_mode("pan"))
        tb.addAction(self._pan_action)

        self._jump_action = QAction("🎯 Click to Jump", self)
        self._jump_action.setCheckable(True)
        self._jump_action.setToolTip("Click a tile to identify and inspect in 3D")
        self._jump_action.triggered.connect(lambda: self._set_mode("click_jump"))
        tb.addAction(self._jump_action)

        self._box_action = QAction("⛶ Box Select", self)
        self._box_action.setCheckable(True)
        self._box_action.setToolTip("Drag a box across multiple tiles for bulk 3D loading")
        self._box_action.triggered.connect(lambda: self._set_mode("box_select"))
        tb.addAction(self._box_action)

        tb.addSeparator()

        zoom_all_action = QAction("🔍 Zoom to Extent", self)
        zoom_all_action.setToolTip("Zoom canvas to full project bounds")
        zoom_all_action.triggered.connect(self._on_zoom_to_extent)
        tb.addAction(zoom_all_action)

        refresh_action = QAction("Refresh View", self)
        refresh_action.setToolTip("Reload and refresh visible layers")
        refresh_action.triggered.connect(self._render_all_layers)
        tb.addAction(refresh_action)

        tb.addSeparator()

        grid_action = QAction("▦ Generate Tile Grid", self)
        grid_action.setToolTip("Create a vector grid of all project tiles from the database")
        grid_action.triggered.connect(self._on_generate_tile_grid)
        tb.addAction(grid_action)

        tb.addSeparator()

        self._osm_action = QAction("🗺 Basemap", self)
        self._osm_action.setCheckable(True)
        self._osm_action.setToolTip("Toggle Satellite / Orthophoto / OSM basemap behind project layers")
        self._osm_action.triggered.connect(self._on_toggle_osm_action)
        tb.addAction(self._osm_action)

        self._basemap_combo = QComboBox()
        self._basemap_combo.setToolTip("Select Basemap / Orthophoto Provider")
        self._basemap_combo.setFixedWidth(185)
        for pid, spec in BASEMAP_PROVIDERS.items():
            self._basemap_combo.addItem(spec["label"], pid)
        self._basemap_combo.currentIndexChanged.connect(self._on_basemap_provider_changed)
        tb.addWidget(self._basemap_combo)

        tb.addSeparator()

        self._legend_action = QAction("Color Legend", self)
        self._legend_action.setCheckable(True)
        self._legend_action.setChecked(True)
        self._legend_action.setToolTip("Toggle on-canvas color legend bar")
        self._legend_action.triggered.connect(self._on_toggle_canvas_legend)
        tb.addAction(self._legend_action)

        self._legend_scale_btn = QToolButton(self)
        btn_label = f"🔍 Size: {int(self._initial_legend_scale * 100)}%"
        if abs(self._initial_legend_scale - 2.0) < 0.05:
            btn_label += " (4K)"
        self._legend_scale_btn.setText(btn_label)
        self._legend_scale_btn.setToolTip("Adjust color legend display size (HD, 2K, 4K UHD)")
        self._legend_scale_btn.setPopupMode(QToolButton.InstantPopup)
        scale_menu = QMenu(self)
        scale_presets = [
            ("100% (Standard HD)", 1.0),
            ("125%", 1.25),
            ("150% (Medium)", 1.5),
            ("175%", 1.75),
            ("200% (4K UHD)", 2.0),
            ("250% (Large 4K)", 2.5),
            ("300% (Huge 4K)", 3.0),
        ]
        self._legend_scale_actions = []
        for text, sc in scale_presets:
            act = scale_menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(abs(sc - self._initial_legend_scale) < 0.05)
            act.triggered.connect(lambda checked=False, s=sc: self._on_legend_scale_changed(s))
            self._legend_scale_actions.append((act, sc))
        self._legend_scale_btn.setMenu(scale_menu)
        tb.addWidget(self._legend_scale_btn)

        tb.addSeparator()

        # 2D / Split / 3D View Switcher
        self._btn_mode_2d = QAction("2D Map", self)
        self._btn_mode_2d.setCheckable(True)
        self._btn_mode_2d.setChecked(True)
        self._btn_mode_2d.triggered.connect(lambda: self._set_qc_view_mode("2d"))

        self._btn_mode_split = QAction("Split 2D+3D", self)
        self._btn_mode_split.setCheckable(True)
        self._btn_mode_split.triggered.connect(lambda: self._set_qc_view_mode("split"))

        self._btn_mode_3d = QAction("3D View", self)
        self._btn_mode_3d.setCheckable(True)
        self._btn_mode_3d.triggered.connect(lambda: self._set_qc_view_mode("3d"))

        tb.addAction(self._btn_mode_2d)
        tb.addAction(self._btn_mode_split)
        tb.addAction(self._btn_mode_3d)

    def _setup_central_canvas(self) -> None:
        self._view_box = QCViewBox()
        self._view_box.setAspectLocked(True)

        self._plot_widget = pg.PlotWidget(viewBox=self._view_box)
        self._plot_widget.setBackground("#181818")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self._plot_widget.setLabel("bottom", "Easting (m)")
        self._plot_widget.setLabel("left", "Northing (m)")

        # Background OSM Basemap image item
        self._osm_item = pg.ImageItem()
        self._osm_item.setZValue(-50)
        self._view_box.addItem(self._osm_item)

        # Floating canvas overlay colorbar legend
        self._canvas_legend = QCLegendWidget(
            parent=self._plot_widget, is_overlay=True, scale=self._initial_legend_scale
        )
        self._canvas_legend.scale_changed.connect(self._on_legend_scale_changed)
        self._canvas_legend.position_reset_requested.connect(self._reposition_overlay_legend)
        self._canvas_legend.hide()

        self._view_box.tile_clicked.connect(self._on_canvas_tile_clicked)
        self._view_box.box_selected.connect(self._on_canvas_box_selected)
        self._view_box.mouse_moved.connect(self._on_canvas_mouse_moved)
        self._view_box.sigRangeChanged.connect(self._on_view_range_changed)

        # Build central splitter: 2D Map (left) + optional 3D QC View (right)
        self._qc_splitter = QSplitter(Qt.Horizontal, self)
        self._qc_splitter.addWidget(self._plot_widget)

        self._qc_3d_container = QWidget()
        v3_lay = QVBoxLayout(self._qc_3d_container)
        v3_lay.setContentsMargins(0, 0, 0, 0)
        v3_lay.setSpacing(2)

        bar3d = QHBoxLayout()
        bar3d.setContentsMargins(6, 4, 6, 2)
        bar3d.addWidget(QLabel("<b>3D QC Inspector</b>"))
        btn_load_pts = QPushButton("Load Tiles")
        btn_load_pts.setToolTip("Load visible/selected tiles into the 3D QC view")
        btn_load_pts.clicked.connect(self._load_3d_qc_scene)
        bar3d.addWidget(btn_load_pts)

        btn_load_prod = QPushButton("Load Products (LOD/Lines)")
        btn_load_prod.setToolTip("Overlay generated Contours, Breaklines, Powerlines, Clearance, Forestry, Surface Runoff, Road Markings, and LOD1/LOD2 Buildings in 3D")
        btn_load_prod.clicked.connect(self._load_3d_qc_products)
        bar3d.addWidget(btn_load_prod)

        btn_open_las = QPushButton("Open LAS/DXF…")
        btn_open_las.setToolTip("Load any .las/.laz point cloud or .dxf/.geojson/.obj product file into 3D & 2D QC view")
        btn_open_las.clicked.connect(self._on_open_las_or_dxf_dialog)
        bar3d.addWidget(btn_open_las)

        btn_zoom_3d = QPushButton("Zoom 3D")
        btn_zoom_3d.setToolTip("Frame the 3D camera onto all visible tiles & product overlays")
        btn_zoom_3d.clicked.connect(self._zoom_3d_qc)
        bar3d.addWidget(btn_zoom_3d)

        self._chk_3d_tree_models = QCheckBox("3D Tree Models")
        self._chk_3d_tree_models.setChecked(True)
        self._chk_3d_tree_models.setToolTip("Render Forestry / CHM trees as scaled 3D trunk+crown models (uncheck for 3D crown outlines)")
        self._chk_3d_tree_models.toggled.connect(self._on_toggle_3d_tree_models)
        bar3d.addWidget(self._chk_3d_tree_models)

        btn_clear_3d = QPushButton("Clear Overlays")
        btn_clear_3d.clicked.connect(self._clear_3d_qc_overlays)
        bar3d.addWidget(btn_clear_3d)
        bar3d.addStretch()
        v3_lay.addLayout(bar3d)

        self._qc_view_3d = None  # Lazily created when 3D/Split mode is first opened
        self._qc_3d_placeholder = QLabel("Click 'Load Tiles' or switch to 3D/Split to inspect point clouds & products.")
        self._qc_3d_placeholder.setAlignment(Qt.AlignCenter)
        v3_lay.addWidget(self._qc_3d_placeholder, 1)

        self._qc_3d_container.setVisible(False)
        self._qc_splitter.addWidget(self._qc_3d_container)
        self._qc_splitter.setStretchFactor(0, 1)
        self._qc_splitter.setStretchFactor(1, 1)

        self.setCentralWidget(self._qc_splitter)

    def _ensure_qc_view_3d(self):
        if self._qc_view_3d is None:
            from .view_3d import View3D
            self._qc_view_3d = View3D(self._qc_3d_container, dedicated_renderer=True)
            lay = self._qc_3d_container.layout()
            if self._qc_3d_placeholder is not None:
                self._qc_3d_placeholder.hide()
            lay.addWidget(self._qc_view_3d, 1)
        return self._qc_view_3d

    def _set_qc_view_mode(self, mode: str) -> None:
        self._btn_mode_2d.setChecked(mode == "2d")
        self._btn_mode_split.setChecked(mode == "split")
        self._btn_mode_3d.setChecked(mode == "3d")
        if mode == "2d":
            self._plot_widget.setVisible(True)
            self._qc_3d_container.setVisible(False)
        elif mode == "split":
            self._plot_widget.setVisible(True)
            self._qc_3d_container.setVisible(True)
            self._ensure_qc_view_3d()
            self._sync_3d_layers()
        elif mode == "3d":
            self._plot_widget.setVisible(False)
            self._qc_3d_container.setVisible(True)
            self._ensure_qc_view_3d()
            self._sync_3d_layers()

    def _load_3d_qc_scene(self) -> None:
        """Load up to 6 tiles (selected, visible in 2D viewport, or first project tiles) into 3D QC view."""
        v3 = self._ensure_qc_view_3d()
        if not self.tile_manager or not self.database:
            self.statusBar().showMessage("No project tile manager available for 3D loading.", 4000)
            return
        tiles = [
            t for t in self.database.get_all_tiles()
            if str(t.get("status", "")).upper() != "NOISE" and "_noise" not in str(t.get("id", "")).lower()
        ]
        if not tiles:
            self.statusBar().showMessage("No tiles found in project.", 4000)
            return

        # 1. Prefer explicitly selected tiles in QC window, 2. tiles in current 2D viewport, 3. first tiles
        target_ids: List[str] = []
        valid_ids = {t["id"] for t in tiles}
        for tid in (self._active_selected_tids or self.selected_tile_ids or []):
            if tid in valid_ids and tid not in target_ids:
                target_ids.append(tid)
        if not target_ids:
            vr = self._view_box.viewRange()
            vx0, vx1 = vr[0]
            vy0, vy1 = vr[1]
            for t in tiles:
                b = _get_tile_bbox(t)
                if b and b[2] >= vx0 and b[0] <= vx1 and b[3] >= vy0 and b[1] <= vy1:
                    target_ids.append(t["id"])
        target_ids = (target_ids or [t["id"] for t in tiles])[:6]

        xs_l, ys_l, zs_l, cls_l = [], [], [], []
        for tid in target_ids:
            d = self.tile_manager.load_tile_points_full(tid)
            if d and len(d.get("x", [])) > 0:
                xs_l.append(d["x"])
                ys_l.append(d["y"])
                zs_l.append(d["z"])
                cls_l.append(d.get("classification", np.zeros(len(d["x"]), dtype=np.uint8)))
        if xs_l:
            xs_all = np.concatenate(xs_l)
            v3.load_point_cloud(
                xs_all, np.concatenate(ys_l), np.concatenate(zs_l),
                classifications=np.concatenate(cls_l),
            )
            # Re-align any already-checked product overlays to the new point cloud world offset
            v3.clear_product_overlays()
            self._3d_synced_keys.clear()
            self._sync_3d_layers()
            self.statusBar().showMessage(f"Loaded {len(target_ids)} tile(s) ({len(xs_all):,} pts) into 3D QC view.", 5000)

    def _load_las_files_into_qc(self, las_paths: List[Path]) -> int:
        """Load one or more external/project .las/.laz files directly into 3D QC view (+ 2D footprint)."""
        import laspy

        if not las_paths:
            return 0
        # Ensure 3D view is visible
        if not self._qc_3d_container.isVisible():
            self._set_qc_view_mode("split")
        v3 = self._ensure_qc_view_3d()
        xs_l, ys_l, zs_l, cls_l = [], [], [], []
        for lp in las_paths:
            try:
                with open(lp, "rb", buffering=8 * 1024 * 1024) as fin:
                    with laspy.open(fin) as reader:
                        las = reader.read()
                if len(las.points) == 0:
                    continue
                xs_l.append(np.asarray(las.x, dtype=np.float64))
                ys_l.append(np.asarray(las.y, dtype=np.float64))
                zs_l.append(np.asarray(las.z, dtype=np.float64))
                cls_l.append(
                    np.asarray(las.classification, dtype=np.uint8)
                    if hasattr(las, "classification")
                    else np.zeros(len(las.points), dtype=np.uint8)
                )
            except Exception as exc:
                logger.warning("Failed to load LAS %s into QC: %s", lp, exc)
        if not xs_l:
            return 0
        xs_all = np.concatenate(xs_l)
        v3.load_point_cloud(
            xs_all, np.concatenate(ys_l), np.concatenate(zs_l),
            classifications=np.concatenate(cls_l),
        )
        v3.clear_product_overlays()
        self._3d_synced_keys.clear()
        self._sync_3d_layers()
        self.statusBar().showMessage(f"Loaded {len(xs_l)} LAS file(s) ({len(xs_all):,} pts) into 3D QC view.", 5000)
        return len(xs_l)

    def _zoom_3d_qc(self) -> None:
        if self._qc_view_3d is not None:
            self._qc_view_3d.fit_scene_bounds()

    def _on_toggle_3d_tree_models(self, _checked: bool) -> None:
        """Re-render Forestry / CHM layer in 3D when toggling between 3D tree models and crown outlines."""
        if self._qc_view_3d is None:
            return
        for grp in self.groups:
            for l in grp.get_all_layers():
                if isinstance(l, VectorLayer) and "forestry" in l.name.lower():
                    key = f"vl_{l.file_path.as_posix()}"
                    if key in self._3d_synced_keys:
                        self._qc_view_3d.remove_overlay(key)
                        self._3d_synced_keys.discard(key)
        self._sync_3d_layers()

    def _overlay_vector_file_in_3d(self, fp: Path, color=(0.2, 0.9, 1.0)) -> int:
        """Overlay a GeoJSON or DXF file's 3D polylines/polygons onto the 3D QC view."""
        v3 = self._ensure_qc_view_3d()
        vl = VectorLayer(fp)
        pls = []
        for feat in vl.features:
            gt = feat.geom_type
            coords = feat.coordinates
            if gt == "LineString" and coords:
                pls.append(coords)
            elif gt == "MultiLineString" and coords:
                pls.extend(coords)
            elif gt == "Polygon" and coords and coords[0]:
                pls.append(coords[0])
            elif gt == "MultiPolygon" and coords:
                for poly_rings in coords:
                    if poly_rings and poly_rings[0]:
                        pls.append(poly_rings[0])
        if pls:
            v3.add_overlay_polylines(fp.stem, pls, color=color)
        return len(pls)

    def _on_open_las_or_dxf_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open LAS / DXF / GeoJSON / OBJ for QC",
            str(self.project_dir),
            "LiDAR & Products (*.las *.laz *.dxf *.geojson *.shp *.obj);;All Files (*)",
        )
        if paths:
            self.load_dropped_files([Path(p) for p in paths])

    def _sync_3d_layers(self) -> None:
        """
        Keep the 3D QC view strictly synchronized with the checked Vector/Product layers
        in the left Layers panel so 2D and 3D always display the exact same enabled layers.
        """
        if self._qc_view_3d is None or not self._qc_3d_container.isVisible():
            return
        v3 = self._qc_view_3d
        desired_keys: set = set()

        for grp in self.groups:
            for l in grp.get_all_layers():
                if not isinstance(l, VectorLayer):
                    continue
                if "tile_grid" in l.name.lower():
                    continue
                key = f"vl_{l.file_path.as_posix()}"
                if l.visible and grp.visible:
                    desired_keys.add(key)
                    if key not in self._3d_synced_keys:
                        # Handle 3D Building LOD OBJ mesh layers as a single merged draw call
                        if getattr(l, "_is_obj_mesh_layer", False):
                            obj_paths = [l.file_path] + list(getattr(l, "extra_paths", []))
                            c = tuple(ch / 255.0 for ch in l.line_color)
                            if v3.add_overlay_meshes_obj(key, obj_paths, color=c):
                                self._3d_synced_keys.add(key)
                            continue
                        l.ensure_loaded()
                        # Render scaled 3D procedural tree models when Forestry/CHM is enabled & toggle is ON
                        use_tree_models = (
                            hasattr(self, "_chk_3d_tree_models")
                            and self._chk_3d_tree_models.isChecked()
                            and ("forestry" in l.name.lower() or "trees" in l.file_path.stem.lower())
                        )
                        if use_tree_models:
                            _type_map = {"conifer": 0, "deciduous": 1, "broadleaf": 1, "shrub": 2}
                            tree_tuples = []
                            for feat in l.features:
                                p = feat.properties or {}
                                if "height_m" in p and "top_x" in p and "top_y" in p:
                                    hm = float(p["height_m"])
                                    cd = float(p.get("crown_diameter_m", max(1.5, hm * 0.25)))
                                    tt_str = str(p.get("tree_type", "")).lower().strip()
                                    if tt_str in _type_map:
                                        tcode = _type_map[tt_str]
                                    else:
                                        # Infer species group from height & crown slenderness for older exports
                                        tcode = 2 if hm < 4.5 else (1 if ((cd / max(hm, 0.5)) >= 0.36 or cd >= 7.0) else 0)
                                    tree_tuples.append((
                                        float(p["top_x"]),
                                        float(p["top_y"]),
                                        float(p.get("ground_z", 0.0)),
                                        hm,
                                        cd,
                                        tcode,
                                    ))
                            if tree_tuples and v3.add_overlay_trees(key, tree_tuples):
                                self._3d_synced_keys.add(key)
                                continue
                        pls = []
                        pole_tuples = []
                        for feat in l.features:
                            gt = feat.geom_type
                            coords = feat.coordinates
                            p = feat.properties or {}
                            if gt == "Point" and coords and len(coords) >= 2:
                                if p.get("feature_type") == "pole" or ("z_base" in p and "z_top" in p):
                                    z_top = float(p.get("z_top", coords[2] if len(coords) >= 3 else 0.0))
                                    z_base = float(p.get("z_base", z_top - float(p.get("height_m", 10.0))))
                                    pole_tuples.append((float(coords[0]), float(coords[1]), z_base, z_top))
                            elif gt == "LineString" and coords:
                                pls.append(coords)
                            elif gt == "MultiLineString" and coords:
                                pls.extend(coords)
                            elif gt == "Polygon" and coords and coords[0]:
                                pls.append(coords[0])
                            elif gt == "MultiPolygon" and coords:
                                for pr in coords:
                                    if pr and pr[0]:
                                        pls.append(pr[0])
                        synced_any = False
                        if pls:
                            c = tuple(ch / 255.0 for ch in l.line_color)
                            v3.add_overlay_polylines(key, pls, color=c)
                            synced_any = True
                        if pole_tuples:
                            pole_key = f"{key}_poles"
                            desired_keys.add(pole_key)
                            if v3.add_overlay_poles(pole_key, pole_tuples):
                                self._3d_synced_keys.add(pole_key)
                                synced_any = True
                        if synced_any:
                            self._3d_synced_keys.add(key)
                else:
                    if key in self._3d_synced_keys:
                        v3.remove_overlay(key)
                        self._3d_synced_keys.discard(key)
                    pole_key = f"{key}_poles"
                    if pole_key in self._3d_synced_keys:
                        v3.remove_overlay(pole_key)
                        self._3d_synced_keys.discard(pole_key)

        # Sync 3D Basemap (Satellite / Orthophoto / OSM) alongside vector/mesh layers
        self._sync_3d_basemap()

        for old_k in list(self._3d_synced_keys - desired_keys):
            v3.remove_overlay(old_k)
            self._3d_synced_keys.discard(old_k)

    def _sync_3d_basemap(self) -> None:
        """Keep the 3D QC view's textured ground basemap in sync with the active 2D basemap."""
        if self._qc_view_3d is None or not self._qc_3d_container.isVisible():
            return
        v3 = self._qc_view_3d
        basemap_grp = self._get_osm_group()
        visible = (
            hasattr(self, "_osm_layer")
            and self._osm_layer.visible
            and (basemap_grp is None or basemap_grp.visible)
        )
        if not visible:
            v3.remove_overlay("_basemap_3d")
            return
        rgba = getattr(self, "_last_osm_raw_rgba", None)
        bounds = getattr(self, "_last_osm_bounds", None)
        if rgba is not None and bounds is not None:
            v3.add_overlay_basemap("_basemap_3d", rgba, bounds)

    def _discover_product_layers(self, populate_tree: bool = True) -> int:
        """
        Scan ``exports/products/`` and register each generated product as a
        switchable, lazy-loaded layer in the ``Products`` group (unchecked by default
        so startup stays instant and 2D/3D stay strictly synchronized).
        """
        prod_dir = self.project_dir / "exports" / "products"
        if not prod_dir.is_dir():
            alt = self.project_dir / "products"
            if alt.is_dir():
                prod_dir = alt
            else:
                return 0

        prod_grp = next((g for g in self.groups if g.name == "Products"), None)
        if prod_grp is None:
            prod_grp = LayerGroup("Products")
            self.groups.insert(2, prod_grp)

        existing_paths = {l.file_path.as_posix() for l in prod_grp.get_all_layers() if isinstance(l, VectorLayer)}

        specs = [
            ("Contours", "contours", "all_contours.geojson", "*_contours.geojson", (217, 119, 6)),
            ("Breaklines", "breaklines", "all_breaklines.geojson", "*_breaklines.geojson", (239, 68, 68)),
            ("Powerlines", "powerlines", "all_powerlines.geojson", "*_powerlines.geojson", (250, 204, 21)),
            ("Powerline Clearance", "powerline_clearance", "all_clearance.geojson", "*_clearance.geojson", (249, 115, 22)),
            ("Building Footprints", "buildings", "all_building_footprints.geojson", "*_building_footprints.geojson", (244, 63, 94)),
            ("Road Markings", "road_markings", "all_road_markings.geojson", "*_road_markings.geojson", (255, 255, 255)),
            ("Forestry / CHM", "forestry", "all_trees.geojson", "*_trees.geojson", (34, 197, 94)),
            ("Surface Runoff & Drainage", "hydrology", "all_hydrology.geojson", "*_hydrology.geojson", (14, 165, 233)),
        ]

        added = 0
        for label, subdir, merged_name, tile_glob, rgb in specs:
            sub = prod_dir / subdir
            merged_fp = sub / merged_name if sub.is_dir() else prod_dir / merged_name
            primary_fp: Optional[Path] = None
            extra_fps: List[Path] = []
            if merged_fp.is_file():
                primary_fp = merged_fp
            else:
                cands = []
                if sub.is_dir():
                    cands = sorted(p for p in sub.glob(tile_glob) if p.is_file() and not p.name.startswith("all_"))
                if not cands:
                    legacy = prod_dir / tile_glob.replace("*_", "")
                    if legacy.is_file():
                        cands = [legacy]
                if cands:
                    primary_fp = cands[0]
                    extra_fps = cands[1:]

            if primary_fp is None or primary_fp.resolve().as_posix() in existing_paths:
                continue

            vl = VectorLayer(primary_fp, name=label, defer_load=True)
            vl.extra_paths = extra_fps
            vl.visible = False        # Disabled by default on startup for instant load!
            vl.show_labels = False
            vl.line_color = rgb
            vl.line_width = 1.5
            prod_grp.add_layer(vl)
            existing_paths.add(vl.file_path.as_posix())
            added += 1

        # Also register 3D Building LOD2/LOD1 .obj meshes as a switchable layer in Products
        bld_sub = prod_dir / "buildings"
        lod_objs = []
        if bld_sub.is_dir():
            lod_objs = sorted(bld_sub.glob("*_buildings_lod2.obj")) or sorted(bld_sub.glob("*_buildings_lod1.obj"))
        if not lod_objs:
            lod_objs = sorted(prod_dir.glob("*buildings_lod2.obj")) or sorted(prod_dir.glob("*buildings_lod1.obj"))
        if lod_objs and lod_objs[0].resolve().as_posix() not in existing_paths:
            vl_obj = VectorLayer(lod_objs[0], name="3D Buildings (LOD2/LOD1)", defer_load=True)
            vl_obj._is_obj_mesh_layer = True
            vl_obj._loaded = True
            vl_obj.extra_paths = lod_objs[1:]
            vl_obj.visible = False
            vl_obj.show_labels = False
            vl_obj.line_color = (224, 90, 64)
            prod_grp.add_layer(vl_obj)
            existing_paths.add(vl_obj.file_path.as_posix())
            added += 1

        if added and populate_tree:
            self._populate_tree()
        return added

    def _load_3d_qc_products(self) -> None:
        """Refresh discovered product layers in the Layers panel and load 3D LOD OBJ meshes if present."""
        added = self._discover_product_layers(populate_tree=True)
        v3 = self._ensure_qc_view_3d()
        self._sync_3d_layers()

        prod_dir = self.project_dir / "exports" / "products"
        if not prod_dir.is_dir():
            prod_dir = self.project_dir / "products"
        obj_count = 0
        if prod_dir.is_dir():
            bld_sub = prod_dir / "buildings"
            lod2 = sorted(bld_sub.glob("*_buildings_lod2.obj")) if bld_sub.is_dir() else []
            lod1 = sorted(bld_sub.glob("*_buildings_lod1.obj")) if bld_sub.is_dir() else []
            for obj_p in (lod2 or lod1):
                v3.add_overlay_mesh_obj(obj_p.stem, obj_p, color=(0.88, 0.35, 0.25))
                obj_count += 1

        self.statusBar().showMessage(
            f"Products refreshed ({added} new layer(s) in Layers panel — check any layer to show in 2D & 3D"
            + (f", {obj_count} 3D building mesh(es) loaded" if obj_count else "")
            + ").",
            6000,
        )

    def _clear_3d_qc_overlays(self) -> None:
        if self._qc_view_3d is not None:
            self._qc_view_3d.clear_product_overlays()
        self._3d_synced_keys.clear()

    def _setup_left_dock(self) -> None:
        dock = QDockWidget("Point QC & Layers", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self._tab_widget = QTabWidget()

        # Tab 1: Layers
        layer_tab = QWidget()
        layer_layout = QVBoxLayout(layer_tab)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Layer / Group", "Type"])
        self._tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tree.itemChanged.connect(self._on_tree_item_changed)
        self._tree.itemSelectionChanged.connect(self._on_layer_selection_changed)
        self._tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        layer_layout.addWidget(self._tree)

        # Layer action buttons
        btn_box1 = QHBoxLayout()
        add_raster_btn = QPushButton("+ Raster…")
        add_raster_btn.clicked.connect(self._on_add_raster_dialog)
        add_vec_btn = QPushButton("+ Vector…")
        add_vec_btn.clicked.connect(self._on_add_vector_dialog)
        new_grp_btn = QPushButton("+ Folder")
        new_grp_btn.clicked.connect(self._on_add_group_dialog)
        btn_box1.addWidget(add_raster_btn)
        btn_box1.addWidget(add_vec_btn)
        btn_box1.addWidget(new_grp_btn)
        layer_layout.addLayout(btn_box1)

        btn_box2 = QHBoxLayout()
        del_layer_btn = QPushButton("✕ Close / Remove")
        del_layer_btn.clicked.connect(self._on_remove_selected_layer)
        save_ws_btn = QPushButton("💾 Save State")
        save_ws_btn.clicked.connect(self._on_save_workspace)
        open_ws_btn = QPushButton("📂 Open State")
        open_ws_btn.clicked.connect(self._on_open_workspace)
        btn_box2.addWidget(del_layer_btn)
        btn_box2.addWidget(save_ws_btn)
        btn_box2.addWidget(open_ws_btn)
        layer_layout.addLayout(btn_box2)

        # Layer Properties Group
        prop_group = QGroupBox("Selected Layer Style")
        prop_layout = QFormLayout(prop_group)

        self._opacity_slider = QSlider(Qt.Horizontal)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(100)
        self._opacity_slider.valueChanged.connect(self._on_opacity_slider_changed)
        prop_layout.addRow("Opacity:", self._opacity_slider)

        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(["viridis", "turbo", "coolwarm", "plasma", "inferno", "gray", "terrain"])
        self._cmap_combo.currentTextChanged.connect(self._on_colormap_changed)
        prop_layout.addRow("Colormap:", self._cmap_combo)

        # Min / Max color value controls
        self._vmin_lbl = QLabel("Min Value (m):")
        self._vmin_spin = QDoubleSpinBox()
        self._vmin_spin.setRange(-10000.0, 10000.0)
        self._vmin_spin.setDecimals(3)
        self._vmin_spin.setSingleStep(0.05)
        self._vmin_spin.valueChanged.connect(self._on_color_range_changed)

        self._vmax_lbl = QLabel("Max Value (m):")
        self._vmax_spin = QDoubleSpinBox()
        self._vmax_spin.setRange(-10000.0, 10000.0)
        self._vmax_spin.setDecimals(3)
        self._vmax_spin.setSingleStep(0.05)
        self._vmax_spin.valueChanged.connect(self._on_color_range_changed)

        prop_layout.addRow(self._vmin_lbl, self._vmin_spin)
        prop_layout.addRow(self._vmax_lbl, self._vmax_spin)

        # Preset range dropdown & Auto stretch button
        range_btn_layout = QHBoxLayout()
        self._preset_combo = QComboBox()
        self._preset_combo.addItem("Presets…", None)
        self._preset_combo.addItem("0.0 m to 0.3 m", (0.0, 0.3))
        self._preset_combo.addItem("0.0 m to 0.5 m", (0.0, 0.5))
        self._preset_combo.addItem("0.0 m to 1.0 m", (0.0, 1.0))
        self._preset_combo.addItem("-0.3 m to +0.3 m", (-0.3, 0.3))
        self._preset_combo.addItem("-0.5 m to +0.5 m", (-0.5, 0.5))
        self._preset_combo.addItem("-1.0 m to +1.0 m", (-1.0, 1.0))
        self._preset_combo.currentIndexChanged.connect(self._on_preset_range_changed)
        range_btn_layout.addWidget(self._preset_combo)

        self._auto_range_btn = QPushButton("↺ Auto")
        self._auto_range_btn.setToolTip("Reset to automatic thumbnail data percentiles")
        self._auto_range_btn.clicked.connect(self._on_auto_range_clicked)
        range_btn_layout.addWidget(self._auto_range_btn)
        prop_layout.addRow("Quick Stretch:", range_btn_layout)

        # Legend Scale dropdown in dock
        self._legend_scale_combo = QComboBox()
        self._legend_scale_combo.addItem("100% (Standard HD)", 1.0)
        self._legend_scale_combo.addItem("125%", 1.25)
        self._legend_scale_combo.addItem("150% (Medium)", 1.5)
        self._legend_scale_combo.addItem("175%", 1.75)
        self._legend_scale_combo.addItem("200% (4K UHD)", 2.0)
        self._legend_scale_combo.addItem("250% (Large 4K)", 2.5)
        self._legend_scale_combo.addItem("300% (Huge 4K)", 3.0)
        for i in range(self._legend_scale_combo.count()):
            d = self._legend_scale_combo.itemData(i)
            if d is not None and abs(d - self._initial_legend_scale) < 0.05:
                self._legend_scale_combo.setCurrentIndex(i)
                break
        self._legend_scale_combo.currentIndexChanged.connect(self._on_legend_scale_combo_changed)
        prop_layout.addRow("Legend Scale:", self._legend_scale_combo)

        # Colorbar Legend in Dock
        self._dock_legend = QCLegendWidget(is_overlay=False, scale=min(1.5, self._initial_legend_scale))
        self._dock_legend.hide()
        prop_layout.addRow("Color Legend:", self._dock_legend)

        self._val_range_lbl = QLabel("Range: N/A")
        prop_layout.addRow("Data Range:", self._val_range_lbl)
        layer_layout.addWidget(prop_group)

        self._tab_widget.addTab(layer_tab, "Layers")

        # Tab 2: QC Generator
        qc_tab = QWidget()
        qc_layout = QVBoxLayout(qc_tab)

        qc_form = QFormLayout()
        self._qc_type_combo = QComboBox()
        self._qc_type_combo.addItems([
            "Point Density (pts/m²)",
            "Nominal Point Spacing (m)",
            "Strip Differences (dZ raster)",
        ])
        self._qc_type_combo.currentIndexChanged.connect(self._on_qc_type_changed)
        qc_form.addRow("QC Product:", self._qc_type_combo)

        self._cell_size_spin = QDoubleSpinBox()
        self._cell_size_spin.setRange(0.1, 10.0)
        self._cell_size_spin.setSingleStep(0.25)
        self._cell_size_spin.setValue(1.0)
        self._cell_size_spin.setSuffix(" m")
        qc_form.addRow("Grid Resolution:", self._cell_size_spin)

        # Processing Scope
        scope_box = QHBoxLayout()
        self._scope_all_radio = QRadioButton("All Project Tiles")
        self._scope_sel_radio = QRadioButton("Selected Tiles")
        self._scope_all_radio.setChecked(True)
        scope_box.addWidget(self._scope_all_radio)
        scope_box.addWidget(self._scope_sel_radio)
        qc_form.addRow("Scope:", scope_box)

        self._filter_combo = QComboBox()
        self._filter_combo.addItem("All Returns / Pulses", "all")
        self._filter_combo.addItem("First Returns Only", "first")
        self._filter_combo.addItem("Last & Only Returns", "last_only")
        self._filter_combo.addItem("Ground Returns Only", "ground")
        qc_form.addRow("Return Filter:", self._filter_combo)

        # Strip diff options
        self._strip_mode_lbl = QLabel("Diff Mode:")
        self._strip_mode_combo = QComboBox()
        self._strip_mode_combo.addItem("Pairwise (Strip A vs Strip B)", "pairwise")
        self._strip_mode_combo.addItem("Max Distance Across All Strips (All-in-One)", "max_all")
        self._strip_mode_combo.addItem("Batch Export All Overlapping Pairs", "batch")
        self._strip_mode_combo.currentIndexChanged.connect(self._on_strip_diff_mode_changed)

        self._strip_a_combo = QComboBox()
        self._strip_b_combo = QComboBox()
        self._strip_a_lbl = QLabel("Strip A (Ref):")
        self._strip_b_lbl = QLabel("Strip B (Compare):")
        qc_form.addRow(self._strip_mode_lbl, self._strip_mode_combo)
        qc_form.addRow(self._strip_a_lbl, self._strip_a_combo)
        qc_form.addRow(self._strip_b_lbl, self._strip_b_combo)
        self._strip_mode_lbl.hide()
        self._strip_mode_combo.hide()
        self._strip_a_lbl.hide()
        self._strip_a_combo.hide()
        self._strip_b_lbl.hide()
        self._strip_b_combo.hide()

        qc_layout.addLayout(qc_form)

        # Progress bar & Generate button
        self._qc_prog = QProgressBar()
        self._qc_prog.setTextVisible(True)
        self._qc_prog.hide()
        qc_layout.addWidget(self._qc_prog)

        self._qc_status_lbl = QLabel("")
        self._qc_status_lbl.setWordWrap(True)
        qc_layout.addWidget(self._qc_status_lbl)

        self._generate_qc_btn = QPushButton("⚡ Generate QC Raster")
        self._generate_qc_btn.setStyleSheet("QPushButton { font-weight: bold; padding: 6px; }")
        self._generate_qc_btn.clicked.connect(self._on_start_qc_generation)
        qc_layout.addWidget(self._generate_qc_btn)

        qc_layout.addStretch()
        self._tab_widget.addTab(qc_tab, "QC Tools")

        # Tab 3: Tile Grid & 3D Jump
        jump_tab = QWidget()
        jump_layout = QVBoxLayout(jump_tab)

        grid_group = QGroupBox("Tile Grid Vector & Overlap")
        grid_form = QFormLayout(grid_group)

        grid_mode_box = QHBoxLayout()
        self._grid_full_radio = QRadioButton("Full Grid (All together)")
        self._grid_loaded_radio = QRadioButton("Loaded Tiles Only")
        self._grid_full_radio.setChecked(True)
        self._grid_full_radio.toggled.connect(lambda: self._on_generate_tile_grid())
        grid_mode_box.addWidget(self._grid_full_radio)
        grid_mode_box.addWidget(self._grid_loaded_radio)
        grid_form.addRow("Grid Mode:", grid_mode_box)

        self._show_labels_chk = QCheckBox("Show Tile ID Labels")
        self._show_labels_chk.setChecked(True)
        self._show_labels_chk.toggled.connect(self._on_toggle_tile_labels)
        grid_form.addRow(self._show_labels_chk)

        self._font_size_spin = QSpinBox()
        self._font_size_spin.setRange(6, 48)
        self._font_size_spin.setValue(10)
        self._font_size_spin.setSuffix(" pt")
        self._font_size_spin.valueChanged.connect(self._on_label_font_size_changed)
        grid_form.addRow("Label Font Size:", self._font_size_spin)

        regen_grid_btn = QPushButton("▦ Generate / Update Tile Grid")
        regen_grid_btn.clicked.connect(self._on_generate_tile_grid)
        grid_form.addRow(regen_grid_btn)
        jump_layout.addWidget(grid_group)

        # Selection info
        sel_group = QGroupBox("Active Tile Selection")
        sel_form = QFormLayout(sel_group)

        self._sel_summary_lbl = QLabel("No tiles selected.\n(Click a tile or use Box Select)")
        self._sel_summary_lbl.setWordWrap(True)
        sel_form.addRow(self._sel_summary_lbl)

        self._jump_btn = QPushButton("Open Tile in 3D View")
        self._jump_btn.setEnabled(False)
        self._jump_btn.clicked.connect(self._on_jump_to_first_selected)
        sel_form.addRow(self._jump_btn)

        self._bulk_btn = QPushButton("Bulk Load Selected Tiles in 3D")
        self._bulk_btn.setEnabled(False)
        self._bulk_btn.clicked.connect(self._on_bulk_load_selected)
        sel_form.addRow(self._bulk_btn)

        jump_layout.addWidget(sel_group)
        jump_layout.addStretch()

        self._tab_widget.addTab(jump_tab, "Tile & Jump")

        dock.setWidget(self._tab_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _setup_status_bar(self) -> None:
        sb = QStatusBar(self)
        self._coord_lbl = QLabel("E: --- | N: ---")
        self._val_lbl = QLabel("Value: ---")
        sb.addPermanentWidget(self._coord_lbl)
        sb.addPermanentWidget(self._val_lbl)
        self.setStatusBar(sb)

    # ── Modes & Tool Handling ────────────────────────────────────────────────

    def _set_mode(self, mode: str) -> None:
        self._view_box.mode = mode
        self._pan_action.setChecked(mode == "pan")
        self._jump_action.setChecked(mode == "click_jump")
        self._box_action.setChecked(mode == "box_select")

        if mode == "pan":
            self.statusBar().showMessage("Mode: Pan / Zoom (drag to pan, scroll to zoom)", 3000)
        elif mode == "click_jump":
            self.statusBar().showMessage("Mode: Click to Jump (click any tile to inspect in 3D)", 4000)
        elif mode == "box_select":
            self.statusBar().showMessage("Mode: Box Select (drag a box over multiple tiles)", 4000)

    def _on_canvas_mouse_moved(self, x: float, y: float) -> None:
        self._coord_lbl.setText(f"E: {x:.2f} m | N: {y:.2f} m")
        # Query active raster value
        if self._active_raster_layer and self._active_raster_layer.visible:
            val = self._active_raster_layer.get_value_at(x, y)
            if val is not None:
                if self._active_raster_layer.unit == "pts/m²":
                    self._val_lbl.setText(f"Density: {val:.1f} pts/m²")
                elif self._active_raster_layer.unit == "m":
                    if abs(val) <= 2.0:
                        self._val_lbl.setText(f"Value: {val:.3f} m ({val * 100:+.1f} cm)")
                    else:
                        self._val_lbl.setText(f"Value: {val:.3f} m")
                else:
                    self._val_lbl.setText(f"Value: {val:.3f}")
            else:
                self._val_lbl.setText("Value: NoData")
        else:
            self._val_lbl.setText("Value: ---")

    def _on_canvas_tile_clicked(self, x: float, y: float) -> None:
        """Find tile at (x, y) and select it."""
        if not self._tile_grid_layer:
            # Fall back to database query
            if self.database:
                tiles = self.database.get_tiles_in_bbox(x, y, x, y)
                if tiles:
                    tid = str(tiles[0]["id"])
                    self._set_selected_tiles([tid])
                    return
            return

        feat = self._tile_grid_layer.find_feature_at(x, y)
        if feat:
            tid = feat.fid or feat.properties.get("tile_id", "")
            self._set_selected_tiles([tid])
            self.statusBar().showMessage(f"Selected tile: {tid}. Click 'Open Tile in 3D' to inspect.", 5000)

    def _on_canvas_box_selected(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Find all tiles intersecting the selection bounding box."""
        if self._tile_grid_layer:
            feats = self._tile_grid_layer.find_features_in_bbox(x0, y0, x1, y1)
            tids = [f.fid or f.properties.get("tile_id", "") for f in feats if f.fid or f.properties.get("tile_id")]
        elif self.database:
            tiles = self.database.get_tiles_in_bbox(x0, y0, x1, y1)
            tids = [str(t["id"]) for t in tiles]
        else:
            tids = []

        self._set_selected_tiles(tids)
        self.statusBar().showMessage(f"Box selected {len(tids)} tile(s).", 5000)

    def _set_selected_tiles(self, tids: List[str]) -> None:
        self._active_selected_tids = tids
        # Clear previous highlight rects
        for item in self._highlight_items:
            self._view_box.removeItem(item)
        self._highlight_items.clear()

        if not tids:
            self._sel_summary_lbl.setText("No tiles selected.\n(Click a tile or use Box Select)")
            self._jump_btn.setEnabled(False)
            self._bulk_btn.setEnabled(False)
            return

        total_pts = 0
        tile_dict = {}
        if self.database:
            all_t = self.database.get_all_tiles()
            tile_dict = {str(t["id"]): t for t in all_t}

        for tid in tids:
            t_info = tile_dict.get(tid)
            if t_info:
                pts = t_info.get("point_count", 0)
                total_pts += pts
                bbox = _get_tile_bbox(t_info)
                if bbox is not None:
                    min_x, min_y, max_x, max_y = bbox
                    rect_item = QGraphicsRectItem(QRectF(min_x, min_y, max_x - min_x, max_y - min_y))
                    pen = QPen(QColor(0, 255, 255, 240), 2.5)
                    rect_item.setPen(pen)
                    rect_item.setBrush(QColor(0, 255, 255, 50))
                    self._view_box.addItem(rect_item)
                    self._highlight_items.append(rect_item)

        if len(tids) == 1:
            self._sel_summary_lbl.setText(f"Tile: {tids[0]}\nPoints: {total_pts:,}")
            self._jump_btn.setEnabled(True)
            self._bulk_btn.setEnabled(False)
        else:
            self._sel_summary_lbl.setText(f"{len(tids)} Tiles Selected\nTotal Points: {total_pts:,}")
            self._jump_btn.setEnabled(True)
            self._bulk_btn.setEnabled(True)

    def _on_jump_to_first_selected(self) -> None:
        if self._active_selected_tids:
            tid = self._active_selected_tids[0]
            self.jump_to_tile.emit(tid)
            self.statusBar().showMessage(f"Opened {tid} in 3D editor.", 4000)

    def _on_bulk_load_selected(self) -> None:
        if self._active_selected_tids:
            self.bulk_load_tiles.emit(self._active_selected_tids)
            self.statusBar().showMessage(f"Bulk loading {len(self._active_selected_tids)} tiles in 3D.", 4000)

    # ── Layer Management & Rendering ────────────────────────────────────────

    def _populate_tree(self) -> None:
        self._tree.blockSignals(True)
        self._tree.clear()
        for grp in self.groups:
            grp_item = QTreeWidgetItem([grp.name, "Folder"])
            grp_item.setCheckState(0, Qt.Checked if grp.visible else Qt.Unchecked)
            grp_item.setData(0, Qt.UserRole, grp)

            for child in grp.children:
                if isinstance(child, RasterLayer):
                    c_item = QTreeWidgetItem([child.name, "Raster (GeoTIFF)"])
                    c_item.setCheckState(0, Qt.Checked if child.visible else Qt.Unchecked)
                    c_item.setData(0, Qt.UserRole, child)
                    grp_item.addChild(c_item)
                elif isinstance(child, VectorLayer):
                    c_item = QTreeWidgetItem([child.name, "Vector"])
                    c_item.setCheckState(0, Qt.Checked if child.visible else Qt.Unchecked)
                    c_item.setData(0, Qt.UserRole, child)
                    grp_item.addChild(c_item)
                elif isinstance(child, OSMBasemapLayer):
                    c_item = QTreeWidgetItem([child.name, "Basemap (OSM)"])
                    c_item.setCheckState(0, Qt.Checked if child.visible else Qt.Unchecked)
                    c_item.setData(0, Qt.UserRole, child)
                    grp_item.addChild(c_item)

            self._tree.addTopLevelItem(grp_item)
            grp_item.setExpanded(True)
        self._tree.blockSignals(False)

    def _on_tree_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        data = item.data(0, Qt.UserRole)
        is_checked = item.checkState(0) == Qt.Checked

        if isinstance(data, (RasterLayer, VectorLayer)):
            data.visible = is_checked
            self._render_all_layers()
            self._sync_3d_layers()
            if isinstance(data, RasterLayer) and data == self._active_raster_layer:
                self._update_legends(data if is_checked else None)
        elif isinstance(data, OSMBasemapLayer):
            pid = getattr(data, "_provider_id", self._basemap_provider)
            if is_checked:
                # Radio-style exclusivity across basemap providers
                for other_pid, bl in getattr(self, "_basemap_layers", {}).items():
                    bl.visible = (other_pid == pid)
                self._basemap_provider = pid
                self._osm_layer = data
                self._last_osm_raw_rgba = None
                if hasattr(self, "_basemap_combo"):
                    self._basemap_combo.blockSignals(True)
                    idx = self._basemap_combo.findData(pid)
                    if idx >= 0:
                        self._basemap_combo.setCurrentIndex(idx)
                    self._basemap_combo.blockSignals(False)
            else:
                data.visible = False
            any_vis = any(bl.visible for bl in getattr(self, "_basemap_layers", {}).values())
            self._osm_action.setChecked(any_vis)
            grp = self._get_osm_group()
            self._tree.blockSignals(True)
            if is_checked and grp and not grp.visible:
                grp.visible = True
            for i in range(self._tree.topLevelItemCount()):
                grp_item = self._tree.topLevelItem(i)
                if grp_item.data(0, Qt.UserRole) is grp:
                    if is_checked:
                        grp_item.setCheckState(0, Qt.Checked)
                    for j in range(grp_item.childCount()):
                        c_item = grp_item.child(j)
                        c_data = c_item.data(0, Qt.UserRole)
                        if isinstance(c_data, OSMBasemapLayer):
                            c_item.setCheckState(0, Qt.Checked if c_data.visible else Qt.Unchecked)
            self._tree.blockSignals(False)
            self._render_osm_basemap()
        elif isinstance(data, LayerGroup):
            data.visible = is_checked
            is_basemap_grp = hasattr(self, "_osm_layer") and data is self._get_osm_group()
            self._tree.blockSignals(True)
            for i in range(item.childCount()):
                child_item = item.child(i)
                child_data = child_item.data(0, Qt.UserRole)
                if is_basemap_grp and isinstance(child_data, OSMBasemapLayer):
                    # When toggling Basemaps folder ON, enable only the active provider
                    ch_vis = bool(is_checked and child_data is self._osm_layer)
                    child_data.visible = ch_vis
                    child_item.setCheckState(0, Qt.Checked if ch_vis else Qt.Unchecked)
                else:
                    child_item.setCheckState(0, Qt.Checked if is_checked else Qt.Unchecked)
                    if hasattr(child_data, "visible"):
                        child_data.visible = is_checked
            self._tree.blockSignals(False)
            if is_basemap_grp:
                self._osm_action.setChecked(is_checked and self._osm_layer.visible)
            self._render_all_layers()
            self._sync_3d_layers()
            self._update_legends()

    def _update_presets_for_layer(self, layer: RasterLayer) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        self._preset_combo.addItem("Presets…", None)

        if layer.unit == "pts/m²":
            self._preset_combo.addItem("0 to 10 pts/m²", (0.0, 10.0))
            self._preset_combo.addItem("0 to 25 pts/m²", (0.0, 25.0))
            self._preset_combo.addItem("0 to 50 pts/m²", (0.0, 50.0))
            self._preset_combo.addItem("0 to 100 pts/m²", (0.0, 100.0))
            self._preset_combo.addItem("0 to 200 pts/m²", (0.0, 200.0))
        elif layer.is_diverging:
            self._preset_combo.addItem("-0.3 m to +0.3 m", (-0.3, 0.3))
            self._preset_combo.addItem("-0.5 m to +0.5 m", (-0.5, 0.5))
            self._preset_combo.addItem("-1.0 m to +1.0 m", (-1.0, 1.0))
        else:
            self._preset_combo.addItem("0.0 m to 0.3 m", (0.0, 0.3))
            self._preset_combo.addItem("0.0 m to 0.5 m", (0.0, 0.5))
            self._preset_combo.addItem("0.0 m to 1.0 m", (0.0, 1.0))
            self._preset_combo.addItem("0.0 m to 2.0 m", (0.0, 2.0))

        self._preset_combo.blockSignals(False)

    def _detect_initial_legend_scale(self) -> float:
        try:
            screen = self.screen() if hasattr(self, "screen") and self.screen() else None
            if not screen:
                app = QApplication.instance()
                if app:
                    screen = app.primaryScreen()
            if screen:
                geom = screen.geometry()
                dpr = screen.devicePixelRatio()
                if dpr >= 1.5 or geom.height() >= 1800 or geom.width() >= 3000:
                    return 2.0
                elif geom.height() >= 1300:
                    return 1.5
        except Exception:
            pass
        return 1.0

    def _on_legend_scale_changed(self, scale: float) -> None:
        self._canvas_legend.set_scale_factor(scale)
        self._dock_legend.set_scale_factor(min(1.5, scale))
        self._reposition_overlay_legend()

        # Update dock scale combo if present
        if hasattr(self, "_legend_scale_combo"):
            self._legend_scale_combo.blockSignals(True)
            for i in range(self._legend_scale_combo.count()):
                d = self._legend_scale_combo.itemData(i)
                if d is not None and abs(d - scale) < 0.05:
                    self._legend_scale_combo.setCurrentIndex(i)
                    break
            self._legend_scale_combo.blockSignals(False)

        # Update toolbar button text & actions
        if hasattr(self, "_legend_scale_btn"):
            lbl = f"🔍 Size: {int(scale * 100)}%"
            if abs(scale - 2.0) < 0.05:
                lbl += " (4K)"
            self._legend_scale_btn.setText(lbl)
        if hasattr(self, "_legend_scale_actions"):
            for act, sc in self._legend_scale_actions:
                act.setChecked(abs(sc - scale) < 0.05)

    def _on_legend_scale_combo_changed(self, idx: int) -> None:
        val = self._legend_scale_combo.currentData()
        if val is not None:
            self._on_legend_scale_changed(float(val))

    def _reposition_overlay_legend(self) -> None:
        if not hasattr(self, "_canvas_legend") or not hasattr(self, "_plot_widget"):
            return
        lw = self._canvas_legend.width()
        lh = self._canvas_legend.height()
        pw = self._plot_widget.width()
        ph = self._plot_widget.height()

        if getattr(self._canvas_legend, "_custom_pos", False):
            cx = max(10, min(self._canvas_legend.x(), pw - lw - 10))
            cy = max(10, min(self._canvas_legend.y(), ph - lh - 10))
            self._canvas_legend.move(cx, cy)
        else:
            px = max(10, pw - lw - 20)
            py = max(10, ph - lh - 40)
            self._canvas_legend.move(px, py)

    def _on_toggle_canvas_legend(self, checked: bool) -> None:
        if checked and self._active_raster_layer and self._active_raster_layer.visible:
            self._canvas_legend.show()
            self._reposition_overlay_legend()
        else:
            self._canvas_legend.hide()

    def _update_legends(self, layer: Optional[RasterLayer] = None) -> None:
        if layer is None:
            layer = self._active_raster_layer

        if layer is not None and isinstance(layer, RasterLayer) and layer.visible:
            self._dock_legend.set_layer(layer)
            self._canvas_legend.set_layer(layer)
            if hasattr(self, "_legend_action") and not self._legend_action.isChecked():
                self._canvas_legend.hide()
            else:
                self._canvas_legend.show()
                self._reposition_overlay_legend()
        else:
            self._dock_legend.hide()
            self._canvas_legend.hide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reposition_overlay_legend()

    def _on_layer_selection_changed(self) -> None:
        items = self._tree.selectedItems()
        if not items:
            self._vmin_spin.setEnabled(False)
            self._vmax_spin.setEnabled(False)
            self._preset_combo.setEnabled(False)
            self._auto_range_btn.setEnabled(False)
            self._val_range_lbl.setText("Range: N/A")
            self._update_legends(None)
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, RasterLayer):
            self._active_raster_layer = obj
            self._opacity_slider.setValue(int(obj.opacity * 100))
            idx = self._cmap_combo.findText(obj.colormap_name)
            if idx >= 0:
                self._cmap_combo.setCurrentIndex(idx)
            self._vmin_spin.setEnabled(True)
            self._vmax_spin.setEnabled(True)
            self._preset_combo.setEnabled(True)
            self._auto_range_btn.setEnabled(True)

            # Adapt labels and spinbox parameters to physical unit
            if obj.unit == "pts/m²":
                self._vmin_lbl.setText("Min Density:")
                self._vmax_lbl.setText("Max Density:")
                self._vmin_spin.setSuffix(" pts/m²")
                self._vmax_spin.setSuffix(" pts/m²")
                self._vmin_spin.setSingleStep(1.0)
                self._vmax_spin.setSingleStep(1.0)
                self._vmin_spin.setDecimals(1)
                self._vmax_spin.setDecimals(1)
            else:
                self._vmin_lbl.setText("Min Value:")
                self._vmax_lbl.setText("Max Value:")
                self._vmin_spin.setSuffix(" m")
                self._vmax_spin.setSuffix(" m")
                self._vmin_spin.setSingleStep(0.05)
                self._vmax_spin.setSingleStep(0.05)
                self._vmin_spin.setDecimals(3)
                self._vmax_spin.setDecimals(3)

            self._update_presets_for_layer(obj)

            self._vmin_spin.blockSignals(True)
            self._vmax_spin.blockSignals(True)
            if obj.vmin is not None:
                self._vmin_spin.setValue(obj.vmin)
            if obj.vmax is not None:
                self._vmax_spin.setValue(obj.vmax)
            self._vmin_spin.blockSignals(False)
            self._vmax_spin.blockSignals(False)
            if obj.vmin is not None and obj.vmax is not None:
                self._val_range_lbl.setText(f"Min: {obj.vmin:.3f} | Max: {obj.vmax:.3f} {obj.unit}")

            self._update_legends(obj)
        elif isinstance(obj, VectorLayer):
            self._opacity_slider.setValue(int(obj.opacity * 100))
            self._vmin_spin.setEnabled(False)
            self._vmax_spin.setEnabled(False)
            self._preset_combo.setEnabled(False)
            self._auto_range_btn.setEnabled(False)
            self._val_range_lbl.setText(f"Features: {len(obj.features)}")
            self._update_legends(None)
        elif isinstance(obj, OSMBasemapLayer):
            self._opacity_slider.setValue(int(obj.opacity * 100))
            self._vmin_spin.setEnabled(False)
            self._vmax_spin.setEnabled(False)
            self._preset_combo.setEnabled(False)
            self._auto_range_btn.setEnabled(False)
            self._val_range_lbl.setText(f"Basemap CRS: {obj.crs}")
            self._update_legends(None)
        else:
            self._vmin_spin.setEnabled(False)
            self._vmax_spin.setEnabled(False)
            self._preset_combo.setEnabled(False)
            self._auto_range_btn.setEnabled(False)
            self._val_range_lbl.setText("Range: N/A")
            self._update_legends(None)

    def _on_opacity_slider_changed(self, val: int) -> None:
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, (RasterLayer, VectorLayer)):
            obj.opacity = val / 100.0
            self._render_all_layers()
        elif isinstance(obj, OSMBasemapLayer):
            obj.opacity = val / 100.0
            if hasattr(self, "_last_osm_raw_rgba") and self._last_osm_raw_rgba is not None:
                self._update_osm_item_display()
            else:
                self._render_osm_basemap()

    def _on_colormap_changed(self, cmap_name: str) -> None:
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, RasterLayer):
            obj.colormap_name = cmap_name
            self._update_legends(obj)
            self._render_all_layers()

    def _on_color_range_changed(self) -> None:
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, RasterLayer):
            vmin = self._vmin_spin.value()
            vmax = self._vmax_spin.value()
            if vmin < vmax:
                obj.vmin = vmin
                obj.vmax = vmax
                self._val_range_lbl.setText(f"Min: {obj.vmin:.3f} | Max: {obj.vmax:.3f} {obj.unit}")
                self._update_legends(obj)
                self._render_raster_layers()

    def _on_preset_range_changed(self, idx: int) -> None:
        data = self._preset_combo.currentData()
        if not data:
            return
        vmin, vmax = data
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, RasterLayer):
            self._vmin_spin.blockSignals(True)
            self._vmax_spin.blockSignals(True)
            self._vmin_spin.setValue(vmin)
            self._vmax_spin.setValue(vmax)
            self._vmin_spin.blockSignals(False)
            self._vmax_spin.blockSignals(False)
            obj.vmin = vmin
            obj.vmax = vmax
            self._val_range_lbl.setText(f"Min: {obj.vmin:.3f} | Max: {obj.vmax:.3f} {obj.unit}")
            self._update_legends(obj)
            self._render_raster_layers()

    def _on_auto_range_clicked(self) -> None:
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        if isinstance(obj, RasterLayer):
            obj.reset_auto_range()
            self._vmin_spin.blockSignals(True)
            self._vmax_spin.blockSignals(True)
            if obj.vmin is not None:
                self._vmin_spin.setValue(obj.vmin)
            if obj.vmax is not None:
                self._vmax_spin.setValue(obj.vmax)
            self._vmin_spin.blockSignals(False)
            self._vmax_spin.blockSignals(False)
            if obj.vmin is not None and obj.vmax is not None:
                self._val_range_lbl.setText(f"Min: {obj.vmin:.3f} | Max: {obj.vmax:.3f} {obj.unit}")
            self._preset_combo.blockSignals(True)
            self._preset_combo.setCurrentIndex(0)
            self._preset_combo.blockSignals(False)
            self._update_legends(obj)
            self._render_raster_layers()

    def _on_tree_context_menu(self, pos) -> None:
        item = self._tree.itemAt(pos)
        if not item:
            return
        obj = item.data(0, Qt.UserRole)
        menu = QMenu(self)

        zoom_act = menu.addAction("Zoom to Layer")
        zoom_act.triggered.connect(lambda: self._zoom_to_layer(obj))

        menu.addSeparator()
        remove_act = menu.addAction("Close / Remove Layer")
        remove_act.triggered.connect(self._on_remove_selected_layer)

        menu.exec_(self._tree.viewport().mapToGlobal(pos))

    def _zoom_to_layer(self, layer: Any) -> None:
        if hasattr(layer, "bounds") and layer.bounds:
            x0, y0, x1, y1 = layer.bounds
            self._view_box.setRange(QRectF(x0, y0, x1 - x0, y1 - y0), padding=0.05)

    def _on_zoom_to_extent(self) -> None:
        # Determine global bounding box across all loaded layers
        all_bounds = []
        for grp in self.groups:
            for l in grp.get_all_layers():
                if l.bounds:
                    all_bounds.append(l.bounds)

        if not all_bounds and self.database:
            tiles = self.database.get_all_tiles()
            t_bboxes = [_get_tile_bbox(t) for t in tiles]
            t_bboxes = [b for b in t_bboxes if b is not None]
            if t_bboxes:
                minx = min(b[0] for b in t_bboxes)
                miny = min(b[1] for b in t_bboxes)
                maxx = max(b[2] for b in t_bboxes)
                maxy = max(b[3] for b in t_bboxes)
                all_bounds.append((minx, miny, maxx, maxy))

        if all_bounds:
            minx = min(b[0] for b in all_bounds)
            miny = min(b[1] for b in all_bounds)
            maxx = max(b[2] for b in all_bounds)
            maxy = max(b[3] for b in all_bounds)
            self._view_box.setRange(QRectF(minx, miny, maxx - minx, maxy - miny), padding=0.05)

    def _get_osm_group(self) -> Optional[LayerGroup]:
        for grp in self.groups:
            if hasattr(self, "_osm_layer") and self._osm_layer in grp.children:
                return grp
        return None

    def _on_toggle_osm_action(self, checked: bool) -> None:
        self._osm_layer.visible = checked
        grp = self._get_osm_group()
        if checked and grp:
            grp.visible = True

        self._tree.blockSignals(True)
        for i in range(self._tree.topLevelItemCount()):
            grp_item = self._tree.topLevelItem(i)
            if checked and grp and grp_item.data(0, Qt.UserRole) is grp:
                grp_item.setCheckState(0, Qt.Checked)
            for j in range(grp_item.childCount()):
                c_item = grp_item.child(j)
                if c_item.data(0, Qt.UserRole) is self._osm_layer:
                    c_item.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
        self._tree.blockSignals(False)

        if checked:
            # If canvas has not been zoomed to data yet, auto-zoom to project bounds
            view_rect = self._view_box.viewRect()
            if abs(view_rect.width()) <= 1.0 and abs(view_rect.height()) <= 1.0:
                self._on_zoom_to_extent()

        self._render_osm_basemap()

    def _detect_project_crs(self) -> str:
        if self.database:
            try:
                crs_info = self.database.get_project_crs()
                if crs_info:
                    if crs_info.get("epsg"):
                        return f"EPSG:{crs_info['epsg']}"
                    if crs_info.get("wkt"):
                        try:
                            c = pyproj.CRS.from_user_input(crs_info["wkt"]).to_2d()
                            if c.to_epsg():
                                return f"EPSG:{c.to_epsg()}"
                            return c.to_wkt()
                        except Exception:
                            pass
            except Exception:
                pass
        for grp in self.groups:
            for l in grp.get_all_layers():
                if isinstance(l, RasterLayer) and l.crs:
                    return l.crs
        return "EPSG:25833"

    def _render_osm_basemap(self) -> None:
        if not hasattr(self, "_plot_widget") or self._plot_widget is None:
            return
        basemap_grp = self._get_osm_group()
        if not self._osm_layer.visible or (basemap_grp and not basemap_grp.visible):
            if hasattr(self, "_osm_item") and self._osm_item is not None:
                self._osm_item.hide()
            self._sync_3d_basemap()
            return

        view_rect = self._view_box.viewRect()
        vx0 = min(view_rect.left(), view_rect.right())
        vx1 = max(view_rect.left(), view_rect.right())
        vy0 = min(view_rect.top(), view_rect.bottom())
        vy1 = max(view_rect.top(), view_rect.bottom())

        # If canvas is uninitialized default (0, 0, 1, 1), zoom to extent first
        if abs(vx1 - vx0) <= 1.0 and abs(vy1 - vy0) <= 1.0:
            self._on_zoom_to_extent()
            view_rect = self._view_box.viewRect()
            vx0 = min(view_rect.left(), view_rect.right())
            vx1 = max(view_rect.left(), view_rect.right())
            vy0 = min(view_rect.top(), view_rect.bottom())
            vy1 = max(view_rect.top(), view_rect.bottom())

        if abs(vx1 - vx0) < 1.0 or abs(vy1 - vy0) < 1.0:
            return

        target_size = (
            max(256, int(self._plot_widget.width())),
            max(256, int(self._plot_widget.height())),
        )
        crs = self._detect_project_crs()
        self._osm_layer.crs = crs
        self._osm_worker.request_mosaic(
            (vx0, vy0, vx1, vy1), crs, target_size=target_size, provider=self._basemap_provider
        )

    def _on_basemap_provider_changed(self, _idx: int) -> None:
        pid = self._basemap_combo.currentData()
        if not pid or pid not in getattr(self, "_basemap_layers", {}):
            return
        self._basemap_provider = str(pid)
        for other_pid, bl in self._basemap_layers.items():
            bl.visible = (other_pid == self._basemap_provider)
        self._osm_layer = self._basemap_layers[self._basemap_provider]
        self._last_osm_raw_rgba = None
        self._osm_action.setChecked(True)
        grp = self._get_osm_group()
        if grp:
            grp.visible = True
        self._populate_tree()
        self._render_osm_basemap()

    def _on_osm_mosaic_ready(self, rgba: np.ndarray, bounds: Tuple[float, float, float, float]) -> None:
        if not hasattr(self, "_osm_item") or self._osm_item is None:
            return
        self._last_osm_raw_rgba = rgba
        self._last_osm_bounds = bounds
        self._update_osm_item_display()
        self._sync_3d_basemap()

    def _update_osm_item_display(self) -> None:
        if not hasattr(self, "_osm_item") or self._osm_item is None:
            return
        if not hasattr(self, "_last_osm_raw_rgba") or self._last_osm_raw_rgba is None:
            return
        basemap_grp = self._get_osm_group()
        if not self._osm_layer.visible or (basemap_grp and not basemap_grp.visible):
            self._osm_item.hide()
            return

        minx, miny, maxx, maxy = self._last_osm_bounds
        rgba = self._last_osm_raw_rgba
        if self._osm_layer.opacity < 1.0:
            rgba = rgba.copy()
            rgba[..., 3] = (rgba[..., 3].astype(float) * max(0.0, min(1.0, self._osm_layer.opacity))).astype(np.uint8)

        rgba_flipped = np.flipud(rgba)
        self._osm_item.setImage(rgba_flipped.transpose(1, 0, 2), autoLevels=False)
        self._osm_item.setRect(QRectF(minx, miny, maxx - minx, maxy - miny))
        self._osm_item.show()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if hasattr(self, "_osm_worker") and self._osm_worker is not None:
            self._osm_worker._is_running = True
        if hasattr(self, "_osm_layer") and self._osm_layer.visible:
            self._render_osm_basemap()

    def closeEvent(self, event) -> None:
        if hasattr(self, "_osm_worker") and self._osm_worker is not None:
            self._osm_worker.stop()
        super().closeEvent(event)

    def _on_view_range_changed(self) -> None:
        """Called dynamically on pan/zoom to fetch decimated raster and basemap viewports."""
        self._view_debounce_timer.start(100)

    def _do_view_range_update(self) -> None:
        self._render_osm_basemap()
        self._render_raster_layers()

    def _render_all_layers(self) -> None:
        self._render_osm_basemap()
        self._render_raster_layers()
        self._render_vector_layers()

    def _render_raster_layers(self) -> None:
        if not hasattr(self, "_plot_widget") or self._plot_widget is None:
            return
        # Get current viewport bounds
        view_rect = self._view_box.viewRect()
        vx0 = min(view_rect.left(), view_rect.right())
        vx1 = max(view_rect.left(), view_rect.right())
        vy0 = min(view_rect.top(), view_rect.bottom())
        vy1 = max(view_rect.top(), view_rect.bottom())
        target_size = (max(200, int(self._plot_widget.width())), max(200, int(self._plot_widget.height())))

        for grp in self.groups:
            for l in grp.get_all_layers():
                if isinstance(l, RasterLayer):
                    img_item = self._raster_items.get(l.file_path.as_posix())
                    if not l.visible or not grp.visible:
                        if img_item:
                            img_item.hide()
                        continue

                    # Render decimated viewport
                    res = l.render_viewport((vx0, vy0, vx1, vy1), target_size=target_size)
                    if res is None:
                        if img_item:
                            img_item.hide()
                        continue

                    rgba, bounds = res
                    rx0, ry0, rx1, ry1 = bounds

                    if img_item is None:
                        img_item = pg.ImageItem()
                        img_item.setZValue(10)
                        self._view_box.addItem(img_item)
                        self._raster_items[l.file_path.as_posix()] = img_item
                    else:
                        img_item.setZValue(10)

                    # Row 0 of rgba is top (ry1). To map to Y upward in Cartesian coords:
                    rgba_flipped = np.flipud(rgba)
                    # PyQtGraph ImageItem with shape (H, W, 4) requires transpose for standard (X, Y) display
                    # or axisOrder='row-major'
                    img_item.setImage(rgba_flipped.transpose(1, 0, 2), autoLevels=False)
                    img_item.setRect(QRectF(rx0, ry0, rx1 - rx0, ry1 - ry0))
                    img_item.show()

    def _render_vector_layers(self) -> None:
        for grp in self.groups:
            for l in grp.get_all_layers():
                if isinstance(l, VectorLayer):
                    path_item = self._vector_path_items.get(l.file_path.as_posix())
                    point_key = l.file_path.as_posix() + "_points"
                    point_item = self._vector_path_items.get(point_key)
                    text_items = self._vector_text_items.get(l.file_path.as_posix(), [])

                    if not l.visible or not grp.visible:
                        if path_item:
                            path_item.hide()
                        if point_item:
                            point_item.hide()
                        for t in text_items:
                            t.hide()
                        continue

                    # Skip 3D-only OBJ mesh layers in 2D canvas
                    if getattr(l, "_is_obj_mesh_layer", False):
                        continue

                    # Lazily load features on first enable
                    l.ensure_loaded()

                    # Create path item if not existing
                    empty_key = l.file_path.as_posix() + "_empty"
                    if path_item is None:
                        painter_path_loaded = QPainterPath()
                        painter_path_empty = QPainterPath()
                        has_empty = False
                        pole_xs, pole_ys = [], []
                        pt_xs, pt_ys = [], []

                        for f in l.features:
                            pts = f._extract_points(f.coordinates)
                            if f.geom_type == "Point" and len(pts) >= 1:
                                if (f.properties or {}).get("feature_type") == "pole":
                                    pole_xs.append(pts[0][0])
                                    pole_ys.append(pts[0][1])
                                else:
                                    pt_xs.append(pts[0][0])
                                    pt_ys.append(pts[0][1])
                            elif len(pts) >= 2:
                                is_empty = f.properties.get("has_data") is False
                                target_p = painter_path_empty if is_empty else painter_path_loaded
                                if is_empty:
                                    has_empty = True
                                target_p.moveTo(pts[0][0], pts[0][1])
                                for pt in pts[1:]:
                                    target_p.lineTo(pt[0], pt[1])
                                if f.geom_type in ("Polygon", "MultiPolygon"):
                                    target_p.closeSubpath()

                        # Loaded tiles item
                        path_item = QGraphicsPathItem(painter_path_loaded)
                        path_item.setZValue(20)
                        pen = QPen(QColor(*l.line_color), l.line_width)
                        path_item.setPen(pen)
                        self._view_box.addItem(path_item)
                        self._vector_path_items[l.file_path.as_posix()] = path_item

                        # Point / Pole markers (2D ScatterPlotItem)
                        if pole_xs or pt_xs:
                            spots = []
                            for px_v, py_v in zip(pole_xs, pole_ys):
                                spots.append({
                                    "pos": (px_v, py_v), "symbol": "s", "size": 11,
                                    "brush": pg.mkBrush("#F97316"), "pen": pg.mkPen("#FFFFFF", width=1.4),
                                })
                            for px_v, py_v in zip(pt_xs, pt_ys):
                                spots.append({
                                    "pos": (px_v, py_v), "symbol": "o", "size": 9,
                                    "brush": pg.mkBrush(*l.line_color), "pen": pg.mkPen("#FFFFFF", width=1.0),
                                })
                            point_item = pg.ScatterPlotItem(spots=spots)
                            point_item.setZValue(25)
                            self._view_box.addItem(point_item)
                            self._vector_path_items[point_key] = point_item

                        # Empty tiles item (if present)
                        if has_empty:
                            empty_item = QGraphicsPathItem(painter_path_empty)
                            empty_item.setZValue(20)
                            empty_pen = QPen(QColor(130, 130, 130, 120), 1.0, Qt.DashLine)
                            empty_item.setPen(empty_pen)
                            self._view_box.addItem(empty_item)
                            self._vector_path_items[empty_key] = empty_item

                    path_item.show()
                    if point_key in self._vector_path_items:
                        self._vector_path_items[point_key].show()
                    if empty_key in self._vector_path_items:
                        self._vector_path_items[empty_key].show()

                    # Render or update text labels
                    if not text_items:
                        font = QFont("SansSerif", l.label_font_size)
                        for f in l.features:
                            # Only render text label for loaded tiles
                            if f.properties.get("has_data") is False:
                                continue
                            tid = f.fid or f.properties.get(l.label_field, "")
                            if tid:
                                t_item = pg.TextItem(str(tid), color=l.label_color, anchor=(0.5, 0.5))
                                t_item.setZValue(30)
                                t_item.setFont(font)
                                t_item.setPos(f.centroid[0], f.centroid[1])
                                self._view_box.addItem(t_item)
                                text_items.append(t_item)
                        self._vector_text_items[l.file_path.as_posix()] = text_items

                    for t in text_items:
                        t.setVisible(l.show_labels)

    def _on_toggle_tile_labels(self, show: bool) -> None:
        if self._tile_grid_layer:
            self._tile_grid_layer.show_labels = show
            text_items = self._vector_text_items.get(self._tile_grid_layer.file_path.as_posix(), [])
            for t in text_items:
                t.setVisible(show)

    def _on_label_font_size_changed(self, size: int) -> None:
        if self._tile_grid_layer:
            self._tile_grid_layer.label_font_size = size
            font = QFont("SansSerif", size)
            text_items = self._vector_text_items.get(self._tile_grid_layer.file_path.as_posix(), [])
            for t in text_items:
                t.setFont(font)

    # ── File I/O & Layer Actions ─────────────────────────────────────────────

    def _on_add_raster_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open GeoTIFF Raster", str(self.project_dir), "GeoTIFF (*.tif *.tiff)"
        )
        if path:
            self.add_raster_layer(path)

    def add_raster_layer(
        self, path: Path | str, group_name: str = "QC Rasters", render: bool = True, zoom: bool = True
    ) -> Optional[RasterLayer]:
        rl = RasterLayer(path)
        if not rl.is_open:
            QMessageBox.warning(self, "Failed to Open Raster", f"Could not load raster from {path}")
            return None

        # Find target group
        grp = next((g for g in self.groups if g.name == group_name), self.groups[0])
        grp.add_layer(rl)
        self._active_raster_layer = rl

        # If OSM basemap is enabled, initialize the raster with 70% opacity so the
        # basemap streets/terrain remain visible beneath it rather than fully occluded.
        if hasattr(self, "_osm_layer") and self._osm_layer.visible:
            rl.opacity = 0.70

        if render:
            self._populate_tree()
            self._render_all_layers()
            if zoom:
                self._zoom_to_layer(rl)
            self._update_legends(rl)
            # Select the newly added raster item in the tree
            for i in range(self._tree.topLevelItemCount()):
                grp_item = self._tree.topLevelItem(i)
                for j in range(grp_item.childCount()):
                    c_item = grp_item.child(j)
                    if c_item.data(0, Qt.UserRole) is rl:
                        self._tree.setCurrentItem(c_item)
                        break
        return rl

    def _on_add_vector_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open Vector / DXF File", str(self.project_dir), "Geospatial Vector & CAD (*.geojson *.json *.shp *.dxf)"
        )
        if paths:
            self.load_dropped_files([Path(p) for p in paths])

    def add_vector_layer(
        self, path: Path | str, group_name: str = "Vector Grids", render: bool = True, zoom: bool = False
    ) -> Optional[VectorLayer]:
        vl = VectorLayer(path)
        grp = next((g for g in self.groups if g.name == group_name), self.groups[1])
        grp.add_layer(vl)
        if "tile_grid" in vl.name.lower():
            self._tile_grid_layer = vl
        if render:
            self._populate_tree()
            self._render_all_layers()
            if zoom:
                self._zoom_to_layer(vl)
        return vl

    # ── Drag and Drop Event Handlers ────────────────────────────────────────

    def _is_valid_drop(self, mime_data) -> bool:
        """Check if drag event contains supported geospatial raster or vector files."""
        if not mime_data or not mime_data.hasUrls():
            return False
        valid_exts = {
            ".tif", ".tiff", ".geotiff", ".vrt", ".asc", ".img",
            ".geojson", ".shp", ".dxf", ".json", ".las", ".laz", ".obj",
        }
        for url in mime_data.urls():
            if url.isLocalFile():
                ext = Path(url.toLocalFile()).suffix.lower()
                if ext in valid_exts:
                    return True
        return False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._is_valid_drop(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._is_valid_drop(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if not mime.hasUrls():
            return

        paths: List[Path] = []
        for url in mime.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file():
                    paths.append(p)

        if not paths:
            return

        event.acceptProposedAction()
        self.load_dropped_files(paths)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Resize and (watched is getattr(self, "_plot_widget", None) or watched is getattr(self._plot_widget, "viewport", lambda: None)()):
            self._reposition_overlay_legend()
        elif etype == QEvent.DragEnter:
            if self._is_valid_drop(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif etype == QEvent.DragMove:
            if self._is_valid_drop(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif etype == QEvent.Drop:
            self.dropEvent(event)
            return True
        return super().eventFilter(watched, event)

    def load_dropped_files(self, paths: List[Path]) -> int:
        """
        Load dropped raster and vector files efficiently in a single batch pass,
        avoiding multiple redundant redraws to preserve high viewport FPS.
        """
        raster_exts = {".tif", ".tiff", ".geotiff", ".vrt", ".asc", ".img"}
        vector_exts = {".geojson", ".shp", ".dxf"}
        las_exts = {".las", ".laz"}

        loaded = 0
        las_batch: List[Path] = []
        for p in paths:
            ext = p.suffix.lower()
            if ext in raster_exts:
                rl = self.add_raster_layer(p, group_name="QC Rasters", render=False)
                if rl:
                    loaded += 1
            elif ext in vector_exts:
                vl = self.add_vector_layer(p, group_name="Vector Grids", render=False)
                if vl:
                    loaded += 1
                    if self._qc_3d_container.isVisible() or self._qc_view_3d is not None:
                        self._overlay_vector_file_in_3d(p)
            elif ext in las_exts:
                las_batch.append(p)
            elif ext == ".obj":
                if not self._qc_3d_container.isVisible():
                    self._set_qc_view_mode("split")
                v3 = self._ensure_qc_view_3d()
                v3.add_overlay_mesh_obj(p.stem, p, color=(0.88, 0.35, 0.25))
                loaded += 1
            elif ext == ".json":
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        snippet = f.read(500)
                    if "FeatureCollection" in snippet or "Feature" in snippet:
                        vl = self.add_vector_layer(p, group_name="Vector Grids", render=False)
                        if vl:
                            loaded += 1
                            if self._qc_3d_container.isVisible() or self._qc_view_3d is not None:
                                self._overlay_vector_file_in_3d(p)
                    elif "layers" in snippet:
                        grps = load_layer_workspace(p)
                        if grps:
                            self.groups = grps
                            loaded += 1
                except Exception as exc:
                    logger.warning("Failed to inspect dropped JSON file %s: %s", p, exc)

        if las_batch:
            loaded += self._load_las_files_into_qc(las_batch)

        if loaded > 0:
            self._populate_tree()
            self._render_all_layers()
            self._on_zoom_to_extent()
            msg = f"✓ Loaded {loaded} dropped layer(s)."
            self.statusBar().showMessage(msg, 5000)
            self._qc_status_lbl.setText(msg)

        return loaded

    def _on_add_group_dialog(self) -> None:
        grp = LayerGroup("New Folder")
        self.groups.append(grp)
        self._populate_tree()

    def _on_remove_selected_layer(self) -> None:
        items = self._tree.selectedItems()
        if not items:
            return
        obj = items[0].data(0, Qt.UserRole)
        for grp in self.groups:
            if grp.remove_layer(obj):
                break

        # Clean graphics items
        if isinstance(obj, (RasterLayer, VectorLayer)):
            key = obj.file_path.as_posix()
            if key in self._raster_items:
                self._view_box.removeItem(self._raster_items[key])
                del self._raster_items[key]
            if key in self._vector_path_items:
                self._view_box.removeItem(self._vector_path_items[key])
                del self._vector_path_items[key]
            if key in self._vector_text_items:
                for t in self._vector_text_items[key]:
                    self._view_box.removeItem(t)
                del self._vector_text_items[key]
            if obj == self._active_raster_layer:
                self._active_raster_layer = None
            if obj == self._tile_grid_layer:
                self._tile_grid_layer = None

        self._populate_tree()
        self._render_all_layers()

    def _on_save_workspace(self) -> None:
        ws_dir = self.project_dir / "qc"
        ws_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save QC Workspace", str(ws_dir / "workspace.json"), "JSON (*.json)"
        )
        if path:
            save_layer_workspace(self.groups, path)
            QMessageBox.information(self, "Workspace Saved", f"Layer workspace saved to:\n{path}")

    def _on_open_workspace(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open QC Workspace", str(self.project_dir / "qc"), "JSON (*.json)"
        )
        if path:
            grps = load_layer_workspace(path)
            if grps:
                self.groups = grps
                self._populate_tree()
                self._render_all_layers()
                self._on_zoom_to_extent()

    def _scan_and_load_default_layers(self) -> None:
        """Scan project for pre-existing tile_grid or QC rasters."""
        qc_dir = self.project_dir / "qc"
        grid_file = qc_dir / "vectors" / "tile_grid.geojson"
        if grid_file.exists():
            self.add_vector_layer(grid_file, group_name="Vector Grids")

        # Register generated products in the Products group (unchecked & lazy-loaded for instant startup)
        self._discover_product_layers(populate_tree=True)

        # Discover strips for strip diff combo
        if self.database:
            try:
                tiles = self.database.get_all_tiles()
                sids = set()
                for t in tiles:
                    fl_json = t.get("flightline_sensor_types")
                    if fl_json:
                        try:
                            d = json.loads(fl_json) if isinstance(fl_json, str) else fl_json
                            for k in d.keys():
                                sids.add(int(k))
                        except Exception:
                            pass
                    fl = t.get("flight_line")
                    if fl:
                        try:
                            sids.add(int(fl))
                        except Exception:
                            pass
                if sids:
                    self._strip_a_combo.clear()
                    self._strip_b_combo.clear()
                    for sid in sorted(sids):
                        self._strip_a_combo.addItem(f"Strip {sid}", sid)
                        self._strip_b_combo.addItem(f"Strip {sid}", sid)
                    if len(sids) >= 2:
                        self._strip_b_combo.setCurrentIndex(1)
            except Exception:
                pass

        self._populate_tree()
        self._on_zoom_to_extent()

    # ── QC Generation Workflows ──────────────────────────────────────────────

    def _on_qc_type_changed(self, idx: int) -> None:
        is_diff = idx == 2
        self._strip_mode_lbl.setVisible(is_diff)
        self._strip_mode_combo.setVisible(is_diff)
        self._update_strip_diff_visibility()

    def _on_strip_diff_mode_changed(self, idx: int) -> None:
        self._update_strip_diff_visibility()

    def _update_strip_diff_visibility(self) -> None:
        is_diff = self._qc_type_combo.currentIndex() == 2
        mode = self._strip_mode_combo.currentData() if hasattr(self, "_strip_mode_combo") else "pairwise"
        show_pairs = is_diff and (mode == "pairwise")
        self._strip_a_lbl.setVisible(show_pairs)
        self._strip_a_combo.setVisible(show_pairs)
        self._strip_b_lbl.setVisible(show_pairs)
        self._strip_b_combo.setVisible(show_pairs)

    def _on_generate_tile_grid(self) -> None:
        if not self.database:
            QMessageBox.warning(self, "No Database", "Project database is required to build tile grid.")
            return

        grid_mode = "all_together" if (hasattr(self, "_grid_full_radio") and self._grid_full_radio.isChecked()) else "loaded_only"
        mode_label = "all together" if grid_mode == "all_together" else "loaded tiles"
        self._qc_status_lbl.setText(f"Generating vector tile grid ({mode_label}) from project database…")
        try:
            res = generate_tile_grid_vector(self.database, grid_mode=grid_mode)
            path = Path(res["output_path"])

            # Clean existing tile grid graphics items before re-adding
            key = path.as_posix()
            empty_key = key + "_empty"
            if key in self._vector_path_items:
                self._view_box.removeItem(self._vector_path_items[key])
                del self._vector_path_items[key]
            if empty_key in self._vector_path_items:
                self._view_box.removeItem(self._vector_path_items[empty_key])
                del self._vector_path_items[empty_key]
            if key in self._vector_text_items:
                for t in self._vector_text_items[key]:
                    self._view_box.removeItem(t)
                del self._vector_text_items[key]

            # Remove existing layer object with matching path or name from groups
            for grp in self.groups:
                for lay in list(grp.layers):
                    if isinstance(lay, VectorLayer) and (lay.file_path.resolve() == path.resolve() or "tile_grid" in lay.name.lower()):
                        grp.remove_layer(lay)

            self.add_vector_layer(path, group_name="Vector Grids")
            self._on_zoom_to_extent()
            self._qc_status_lbl.setText(f"✓ Tile grid created: {res['tile_count']} tiles ({mode_label}).")
            self.statusBar().showMessage(f"Tile grid generated with {res['tile_count']} tiles ({mode_label}).", 4000)
        except Exception as exc:
            logger.exception("Failed to generate tile grid")
            QMessageBox.critical(self, "Tile Grid Error", str(exc))

    def _on_start_qc_generation(self) -> None:
        if not self.database or not self.tile_manager:
            QMessageBox.warning(self, "No Project", "Project database and tile manager are required.")
            return

        qc_idx = self._qc_type_combo.currentIndex()
        cell_size = self._cell_size_spin.value()
        target_tids = self.selected_tile_ids if self._scope_sel_radio.isChecked() and self.selected_tile_ids else None

        params: Dict[str, Any] = {
            "cell_size": cell_size,
            "tile_ids": target_tids,
        }

        ret_filter = self._filter_combo.currentData() or "all"
        params["return_filter"] = ret_filter

        if qc_idx == 0:
            task_type = "density"
        elif qc_idx == 1:
            # Spacing requires density first; we generate density if not present
            task_type = "density"
            params["generate_spacing_after"] = True
        elif qc_idx == 2:
            task_type = "strip_diff"
            diff_mode = self._strip_mode_combo.currentData() if hasattr(self, "_strip_mode_combo") else "pairwise"
            params["diff_mode"] = diff_mode
            if diff_mode == "pairwise":
                params["strip_a"] = self._strip_a_combo.currentData()
                params["strip_b"] = self._strip_b_combo.currentData()
                if params["strip_a"] is not None and params["strip_b"] is not None and params["strip_a"] == params["strip_b"]:
                    QMessageBox.warning(self, "Invalid Strips", "Please select two different strips to compare.")
                    return

        self._generate_qc_btn.setEnabled(False)
        self._qc_prog.setValue(0)
        self._qc_prog.show()
        self._qc_status_lbl.setText("Starting QC calculation…")

        self._qc_worker = _QCWorker(task_type, self.tile_manager, self.database, params)
        self._qc_worker.progress.connect(self._on_qc_progress)
        self._qc_worker.finished.connect(self._on_qc_finished)
        self._qc_worker.error.connect(self._on_qc_error)
        self._qc_worker.start()

    def _on_qc_progress(self, curr: int, total: int, msg: str) -> None:
        if total > 0:
            pct = int((curr / total) * 100)
            self._qc_prog.setValue(pct)
        self._qc_status_lbl.setText(msg)

    def _on_qc_finished(self, results: dict) -> None:
        self._generate_qc_btn.setEnabled(True)
        self._qc_prog.hide()
        out_path = results.get("output_path")

        if self._qc_worker and self._qc_worker.params.get("generate_spacing_after"):
            # Second step: derive spacing raster
            self._qc_status_lbl.setText("Deriving nominal point spacing…")
            try:
                sp_res = generate_spacing_raster(out_path)
                sp_path = sp_res["output_path"]
                self.add_raster_layer(sp_path, group_name="QC Rasters")
                self._qc_status_lbl.setText(f"✓ Point spacing raster complete: {Path(sp_path).name}")
                self.statusBar().showMessage(f"Generated spacing raster (Mean: {sp_res['mean_spacing']:.2f} m)", 5000)
            except Exception as exc:
                self._qc_status_lbl.setText(f"Spacing derivation error: {exc}")
            return

        # Check if batch export
        output_paths = results.get("output_paths")
        if output_paths:
            for p in output_paths:
                self.add_raster_layer(p, group_name="QC Rasters")
            count = len(output_paths)
            self._qc_status_lbl.setText(
                f"✓ Batch export complete:\nExported {count} strip difference rasters to qc/rasters/"
            )
            self.statusBar().showMessage(f"Exported {count} strip difference rasters", 6000)
            self._on_zoom_to_extent()
            return

        if out_path:
            rl = self.add_raster_layer(out_path, group_name="QC Rasters")
            if "max_dz" in results and "p95_dz" in results:
                self._qc_status_lbl.setText(
                    f"✓ Max Strip Difference complete:\nMax dZ: {results['max_dz']:.3f} m\nMean dZ: {results['mean_dz']:.3f} m\nP95: {results['p95_dz']:.3f} m"
                )
                self.statusBar().showMessage(f"Generated Max Strip Difference raster: Max {results['max_dz']:.3f} m", 6000)
            elif "rmse_dz" in results:
                self._qc_status_lbl.setText(
                    f"✓ Strip Difference complete:\nRMSE dZ: {results['rmse_dz']:.3f} m\nMean dZ: {results['mean_dz']:.3f} m"
                )
                self.statusBar().showMessage(f"Generated Strip Difference raster: RMSE {results['rmse_dz']:.3f} m", 6000)
            elif "mean_density" in results:
                self._qc_status_lbl.setText(
                    f"✓ Point Density complete:\nMean: {results['mean_density']:.1f} pts/m²\nMax: {results['max_density']:.1f} pts/m²"
                )
                self.statusBar().showMessage(f"Generated Density raster: {results['mean_density']:.1f} pts/m²", 6000)

    def _on_qc_error(self, err_msg: str) -> None:
        self._generate_qc_btn.setEnabled(True)
        self._qc_prog.hide()
        self._qc_status_lbl.setText(f"Error: {err_msg}")
        QMessageBox.critical(self, "QC Generation Error", err_msg)
