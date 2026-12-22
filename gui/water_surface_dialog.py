"""
LiDAR Workbench — River Water Surface Model (WSM) Generator Dialog.

Provides a semi-automatic, human-in-the-loop workflow:
  1. Load or draw a 2D river centerline polyline
  2. Automatically cut orthogonal cross-sections every N metres
  3. Detect water levels from NIR shoreline voids and green bathy returns
  4. Interactively review sections (step, jump every 10th section, drag water line)
  5. Lock key anchors and smoothly interpolate intermediate sections
  6. Export a 3D horizontal water surface model as a GeoTIFF
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from .osm_basemap import OSMBasemapWorker
from ..centerline_wsm import (
    RiverCenterline,
    clip_polyline_to_bbox,
    detect_embankment_extents,
    detect_section_water_level,
    drape_centerline_water_surface,
    enforce_downstream_monotonicity,
    interpolate_anchor_sections,
    load_centerline_from_file,
    load_water_surface_sections,
    polyline_length_in_bbox,
    rasterize_water_surface_model,
    save_water_surface_sections,
    slice_cross_section_points,
)

logger = logging.getLogger("lidar_workbench.gui.water_surface_dialog")


class _CrossSectionCanvas(QWidget):
    """
    2D interactive side-view canvas for a single river cross-section.

    Plots transverse offset [-W/2, +W/2] vs Elevation (Z).
    Draws a horizontal water surface line that can be dragged up/down with the mouse.
    """

    water_level_changed = Signal(float)  # emitted when user drags or edits the water line
    water_section_changed = Signal(float, float, float, float, float)  # z_mid, z_left, z_right, off_left, off_right

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(400, 260)
        self.setMouseTracking(True)

        self._offsets: Optional[np.ndarray] = None
        self._elevations: Optional[np.ndarray] = None
        self._sensor_types: Optional[np.ndarray] = None
        self._classes: Optional[np.ndarray] = None

        self._corridor_width: float = 40.0
        self._water_z: float = 100.0
        self._water_z_left: float = 100.0
        self._water_z_right: float = 100.0
        self._left_off: float = -20.0
        self._right_off: float = 20.0
        self._is_locked: bool = False
        self._tilt_mode: bool = False

        # View transform
        self._offset_x: float = 0.0
        self._offset_z: float = 0.0
        self._scale_x: float = 8.0  # pixels per metre
        self._scale_z: float = 25.0

        # Interaction
        self._drag_target: Optional[str] = None  # None, 'left', 'right', 'center', 'line'
        self._hover_target: Optional[str] = None
        self._panning: bool = False
        self._pan_start: Optional[QPointF] = None

    def set_data(
        self,
        offsets: np.ndarray,
        elevations: np.ndarray,
        sensor_types: Optional[np.ndarray],
        classes: Optional[np.ndarray],
        corridor_width: float,
        water_z: float,
        is_locked: bool = False,
        left_off: Optional[float] = None,
        right_off: Optional[float] = None,
        water_z_left: Optional[float] = None,
        water_z_right: Optional[float] = None,
        tilt_mode: bool = False,
    ):
        self._offsets = offsets
        self._elevations = elevations
        self._sensor_types = sensor_types
        self._classes = classes
        self._corridor_width = max(5.0, float(corridor_width))
        self._water_z = float(water_z)
        self._is_locked = bool(is_locked)
        self._tilt_mode = bool(tilt_mode)

        half_w = self._corridor_width * 0.5
        self._left_off = float(left_off) if left_off is not None else -half_w
        self._right_off = float(right_off) if right_off is not None else half_w
        self._water_z_left = float(water_z_left) if water_z_left is not None else self._water_z
        self._water_z_right = float(water_z_right) if water_z_right is not None else self._water_z

        self.fit_view()
        self.update()

    def set_water_level(self, z: float, is_locked: Optional[bool] = None):
        dz = float(z) - self._water_z
        self._water_z = float(z)
        self._water_z_left = float(self._water_z_left + dz)
        self._water_z_right = float(self._water_z_right + dz)
        if is_locked is not None:
            self._is_locked = is_locked
        self.update()

    def set_water_geometry(
        self,
        z_center: float,
        z_left: Optional[float] = None,
        z_right: Optional[float] = None,
        left_off: Optional[float] = None,
        right_off: Optional[float] = None,
        is_locked: Optional[bool] = None,
    ):
        self._water_z = float(z_center)
        self._water_z_left = float(z_left) if z_left is not None else self._water_z
        self._water_z_right = float(z_right) if z_right is not None else self._water_z
        if left_off is not None:
            self._left_off = float(left_off)
        if right_off is not None:
            self._right_off = float(right_off)
        if is_locked is not None:
            self._is_locked = is_locked
        self.update()

    def set_tilt_mode(self, enabled: bool):
        self._tilt_mode = bool(enabled)
        self.update()

    def fit_view(self):
        w = max(100, self.width())
        h = max(100, self.height())

        margin_x = 40.0
        margin_y = 30.0

        range_x = self._corridor_width * 1.1

        if self._elevations is not None and len(self._elevations) > 0:
            min_z = float(np.min(self._elevations))
            max_z = float(np.max(self._elevations))
            for wz in (self._water_z, self._water_z_left, self._water_z_right):
                if not np.isnan(wz):
                    min_z = min(min_z, wz - 1.0)
                    max_z = max(max_z, wz + 1.0)
        else:
            w_ref = self._water_z if not np.isnan(self._water_z) else 100.0
            min_z = w_ref - 3.0
            max_z = w_ref + 3.0

        range_z = max(1.5, max_z - min_z) * 1.2
        mid_z = (min_z + max_z) * 0.5

        self._scale_x = (w - margin_x * 2.0) / max(1.0, range_x)
        self._scale_z = (h - margin_y * 2.0) / max(1.0, range_z)

        # Center in widget
        self._offset_x = (w * 0.5)
        self._offset_z = (h * 0.5) + mid_z * self._scale_z

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_view()

    def _world_to_widget(self, off: float, z: float) -> Tuple[float, float]:
        px = self._offset_x + off * self._scale_x
        py = self._offset_z - z * self._scale_z
        return px, py

    def _widget_to_world(self, px: float, py: float) -> Tuple[float, float]:
        off = (px - self._offset_x) / self._scale_x
        z = (self._offset_z - py) / self._scale_z
        return off, z

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            w, h = self.width(), self.height()

            # Background
            painter.fillRect(0, 0, w, h, QColor("#161a22"))

            # Grid lines & centerline marker
            painter.setPen(QPen(QColor("#2d333b"), 1, Qt.DashLine))
            cx, _ = self._world_to_widget(0.0, 0.0)
            painter.drawLine(int(cx), 0, int(cx), h)

            # Labels font
            f_norm = painter.font()
            f_norm.setPointSize(9)
            painter.setFont(f_norm)
            painter.setPen(QColor("#768390"))
            painter.drawText(int(cx) + 5, 20, "Centerline (0.0 m)")

            # Corridor limits
            half_w = self._corridor_width * 0.5
            lx, _ = self._world_to_widget(-half_w, 0.0)
            rx, _ = self._world_to_widget(half_w, 0.0)
            painter.setPen(QPen(QColor("#3d444d"), 1, Qt.DotLine))
            painter.drawLine(int(lx), 0, int(lx), h)
            painter.drawLine(int(rx), 0, int(rx), h)
            painter.drawText(int(lx) + 5, h - 10, f"-{half_w:.1f} m (Left)")
            painter.drawText(int(rx) - 75, h - 10, f"+{half_w:.1f} m (Right)")

            # Render LiDAR points
            if self._offsets is not None and len(self._offsets) > 0:
                is_bathy = (self._sensor_types == 2) if self._sensor_types is not None else np.zeros(len(self._offsets), dtype=bool)

                for i in range(len(self._offsets)):
                    off = self._offsets[i]
                    z = self._elevations[i]
                    px, py = self._world_to_widget(off, z)

                    if is_bathy[i]:
                        painter.setPen(QColor("#26e6e6"))  # Cyan for bathy
                        painter.setBrush(QColor("#26e6e6"))
                        pt_size = 3
                    else:
                        painter.setPen(QColor("#d29922"))  # Amber for NIR / topo
                        painter.setBrush(QColor("#d29922"))
                        pt_size = 3

                    painter.drawEllipse(QPointF(px, py), pt_size, pt_size)
            else:
                f_italic = painter.font()
                f_italic.setPointSize(11)
                f_italic.setItalic(True)
                painter.setFont(f_italic)
                painter.setPen(QColor("#8b949e"))
                painter.drawText(
                    self.rect(),
                    Qt.AlignCenter,
                    "No LiDAR points at this station\n(Widen corridor or check if station is within survey extent)",
                )

            # Draw Water Surface Line (ending at embankments)
            if not np.isnan(self._water_z):
                plx, ply = self._world_to_widget(self._left_off, self._water_z_left)
                prx, pry = self._world_to_widget(self._right_off, self._water_z_right)
                pcx, pcy = self._world_to_widget(0.0, self._water_z)

                line_color = QColor("#d29922") if self._is_locked else QColor("#58a6ff")
                pen_width = 3 if self._drag_target or self._hover_target else 2
                painter.setPen(QPen(line_color, pen_width, Qt.SolidLine))

                # Water surface line within embankment bounds
                painter.drawLine(int(round(plx)), int(round(ply)), int(round(prx)), int(round(pry)))

                # Faded dotted extension to corridor edges if water section is narrower than corridor
                painter.setPen(QPen(QColor("#484f58"), 1, Qt.DashLine))
                if plx > lx + 4:
                    painter.drawLine(int(round(lx)), int(round(ply)), int(round(plx)), int(round(ply)))
                if prx < rx - 4:
                    painter.drawLine(int(round(prx)), int(round(pry)), int(round(rx)), int(round(pry)))

                # Embankment vertical markers
                painter.setPen(QPen(QColor("#3fb950"), 2, Qt.SolidLine))
                painter.drawLine(int(round(plx)), int(round(ply)) - 8, int(round(plx)), int(round(ply)) + 8)
                painter.drawLine(int(round(prx)), int(round(pry)) - 8, int(round(prx)), int(round(pry)) + 8)

                # Center handle
                painter.setPen(QPen(Qt.white, 1.5))
                painter.setBrush(line_color)
                c_rad = 6 if self._hover_target == "center" or self._drag_target == "center" else 5
                painter.drawEllipse(QPointF(pcx, pcy), c_rad, c_rad)

                # Endpoint handles (always interactive, highlighted in tilt mode)
                l_rad = 7 if (self._hover_target == "left" or self._drag_target == "left") else (6 if self._tilt_mode else 4)
                r_rad = 7 if (self._hover_target == "right" or self._drag_target == "right") else (6 if self._tilt_mode else 4)

                l_col = QColor("#f778ba") if self._tilt_mode else line_color
                r_col = QColor("#f778ba") if self._tilt_mode else line_color
                if self._drag_target == "left":
                    l_col = QColor("#ff7b72")
                if self._drag_target == "right":
                    r_col = QColor("#ff7b72")

                painter.setBrush(l_col)
                painter.drawEllipse(QPointF(plx, ply), l_rad, l_rad)

                painter.setBrush(r_col)
                painter.drawEllipse(QPointF(prx, pry), r_rad, r_rad)

                # Info Tag
                status_tag = " [LOCKED ANCHOR]" if self._is_locked else " [Auto]"
                diff_z = self._water_z_right - self._water_z_left
                span_w = max(0.1, self._right_off - self._left_off)
                if abs(diff_z) > 0.005:
                    slope_pct = (diff_z / span_w) * 100.0
                    tilt_info = f" | Tilt: L {self._water_z_left:.2f}m / R {self._water_z_right:.2f}m ({slope_pct:+.1f}%)"
                else:
                    tilt_info = " [Horizontal]"
                tag_text = f"Water Z: {self._water_z:.3f} m (Width: {span_w:.1f} m: [{self._left_off:.1f}, +{self._right_off:.1f}]){tilt_info}{status_tag}"

                f_bold = painter.font()
                f_bold.setPointSize(10)
                f_bold.setBold(True)
                painter.setFont(f_bold)
                painter.setPen(line_color)
                tag_y = int(min(ply, pry)) - 10
                painter.drawText(max(10, int(plx)), max(35, tag_y), tag_text)
        finally:
            painter.end()

    def _hit_test(self, px: float, py: float) -> Optional[str]:
        if np.isnan(self._water_z):
            return None

        plx, ply = self._world_to_widget(self._left_off, self._water_z_left)
        prx, pry = self._world_to_widget(self._right_off, self._water_z_right)
        pcx, pcy = self._world_to_widget(0.0, self._water_z)

        # 1. Left endpoint handle
        if np.hypot(px - plx, py - ply) <= 12:
            return "left"

        # 2. Right endpoint handle
        if np.hypot(px - prx, py - pry) <= 12:
            return "right"

        # 3. Center handle
        if np.hypot(px - pcx, py - pcy) <= 12:
            return "center"

        # 4. Line segment between endpoints
        dx = prx - plx
        dy = pry - ply
        l2 = dx * dx + dy * dy
        if l2 > 1e-6:
            t = max(0.0, min(1.0, ((px - plx) * dx + (py - ply) * dy) / l2))
            proj_x = plx + t * dx
            proj_y = ply + t * dy
            if np.hypot(px - proj_x, py - proj_y) <= 10:
                return "line"

        return None

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            target = self._hit_test(event.position().x(), event.position().y())
            if target is not None:
                self._drag_target = target
                if target in ("left", "right"):
                    self.setCursor(Qt.SizeAllCursor if self._tilt_mode else Qt.SizeHorCursor)
                else:
                    self.setCursor(Qt.SizeVerCursor)
                self.update()
                return
            else:
                # Direct click anywhere on section: place horizontal water line at that elevation
                _, new_z = self._widget_to_world(event.position().x(), event.position().y())
                self._water_z = round(new_z, 3)
                self._water_z_left = self._water_z
                self._water_z_right = self._water_z
                self._is_locked = True
                self._drag_target = "center"
                self.setCursor(Qt.SizeVerCursor)
                self._emit_change()
                self.update()
                return
        elif event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        mx, my = event.position().x(), event.position().y()

        if self._drag_target is not None:
            world_off, world_z = self._widget_to_world(mx, my)
            half_w = self._corridor_width * 0.5

            if self._drag_target == "left":
                self._left_off = round(max(-half_w, min(-0.5, world_off)), 2)
                if self._tilt_mode:
                    self._water_z_left = round(world_z, 3)
                    self._water_z = round(0.5 * (self._water_z_left + self._water_z_right), 3)

            elif self._drag_target == "right":
                self._right_off = round(min(half_w, max(0.5, world_off)), 2)
                if self._tilt_mode:
                    self._water_z_right = round(world_z, 3)
                    self._water_z = round(0.5 * (self._water_z_left + self._water_z_right), 3)

            elif self._drag_target in ("center", "line"):
                dz = round(world_z, 3) - self._water_z
                self._water_z = round(world_z, 3)
                self._water_z_left = round(self._water_z_left + dz, 3)
                self._water_z_right = round(self._water_z_right + dz, 3)

            self._is_locked = True
            self._emit_change()
            self.update()
            return

        elif self._panning and self._pan_start is not None:
            dx = event.position().x() - self._pan_start.x()
            dy = event.position().y() - self._pan_start.y()
            self._offset_x += dx
            self._offset_z += dy
            self._pan_start = event.position()
            self.update()
            return

        # Hover test
        target = self._hit_test(mx, my)
        if target != self._hover_target:
            self._hover_target = target
            if target in ("left", "right"):
                self.setCursor(Qt.SizeAllCursor if self._tilt_mode else Qt.SizeHorCursor)
            elif target in ("center", "line"):
                self.setCursor(Qt.SizeVerCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            self.update()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._drag_target is not None:
            self._drag_target = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
        elif event.button() in (Qt.MiddleButton, Qt.RightButton) and self._panning:
            self._panning = False
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)

    def _emit_change(self):
        self.water_level_changed.emit(self._water_z)
        self.water_section_changed.emit(
            self._water_z, self._water_z_left, self._water_z_right, self._left_off, self._right_off
        )

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        # Double click to reset view
        self.fit_view()
        self.update()

    def wheelEvent(self, event: QWheelEvent):
        # Zoom centered at the mouse cursor
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        pos = event.position()
        mx, my = pos.x(), pos.y()
        world_off, world_z = self._widget_to_world(mx, my)

        new_scale_x = max(0.1, min(500.0, self._scale_x * factor))
        new_scale_z = max(0.1, min(500.0, self._scale_z * factor))

        self._scale_x = new_scale_x
        self._scale_z = new_scale_z
        self._offset_x = mx - world_off * self._scale_x
        self._offset_z = my + world_z * self._scale_z
        self.update()


class _StationRibbon(QWidget):
    """Horizontal colored ribbon displaying all cross-section stations."""

    station_clicked = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(30)
        self.setMouseTracking(True)
        self._n_stations: int = 0
        self._current_station: int = 0
        self._locked_mask: Optional[np.ndarray] = None

    def set_data(self, n_stations: int, current_station: int, locked_mask: np.ndarray):
        self._n_stations = max(0, n_stations)
        self._current_station = current_station
        self._locked_mask = locked_mask
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            w, h = self.width(), self.height()
            painter.fillRect(0, 0, w, h, QColor("#1c2128"))

            if self._n_stations <= 0:
                return

            tick_w = w / self._n_stations

            for i in range(self._n_stations):
                x = i * tick_w
                is_cur = (i == self._current_station)
                is_locked = bool(self._locked_mask[i]) if self._locked_mask is not None else False

                if is_cur:
                    col = QColor("#ffffff")
                elif is_locked:
                    col = QColor("#d29922")  # Gold for user-approved anchor
                else:
                    col = QColor("#58a6ff")  # Cyan for auto

                rect = QRectF(x, 4, max(2.0, tick_w - 1.0), h - 8)
                painter.fillRect(rect, col)
        finally:
            painter.end()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._n_stations > 0:
            idx = int(event.position().x() / (self.width() / self._n_stations))
            idx = max(0, min(self._n_stations - 1, idx))
            self.station_clicked.emit(idx)


class _WSM2DMapView(QWidget):
    """
    2D Plan View map showing:
    - High-contrast channel intensity raster (0.5m / 0.25m) using NumPy bincount and percentile stretch,
      clearly revealing water surface voids, water edges, and riverbanks for complete channel coverage
    - Elevation raster option (0.5m) and decimated point cloud scatter fallback
    - Streamed OpenStreetMap (OSM) background tiles (optional toggle with reprojection)
    - River centerline polyline
    - Cross-section cut lines (cyan = auto, green = locked anchor, orange = current section)
    - Interactive cross-section selection: click on any cut line to jump directly to it
    - Interactive manual profile creation: click and drag a line across the channel to insert a new cross-section
    """

    section_clicked = Signal(int)
    section_line_drawn = Signal(tuple, tuple)  # ((start_x, start_y), (end_x, end_y))

    def __init__(
        self,
        data_epsg: Optional[int] = None,
        parent: Optional[QWidget] = None,
        centerline: Optional[RiverCenterline] = None,
        crs_epsg: Optional[int] = None,
    ):
        super().__init__(parent)
        self._data_epsg = data_epsg if data_epsg is not None else crs_epsg
        self._centerline: Optional[RiverCenterline] = centerline
        self._stations: np.ndarray = np.array([])
        self._locked_mask: np.ndarray = np.array([])
        self._corridor_width: float = 40.0
        self._curr_idx: int = 0
        self._section_endpoints: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

        self._raw_xs: Optional[np.ndarray] = None
        self._raw_ys: Optional[np.ndarray] = None
        self._raw_zs: Optional[np.ndarray] = None
        self._raw_st: Optional[np.ndarray] = None
        self._raw_cls: Optional[np.ndarray] = None
        self._raw_intensities: Optional[np.ndarray] = None

        self._is_drawing: bool = False
        self._drag_start_world: Optional[Tuple[float, float]] = None
        self._click_start_pos: Optional[QPointF] = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Toolbar row
        tb_layout = QHBoxLayout()
        self._mode_select_btn = QRadioButton("🎯 Select")
        self._mode_select_btn.setChecked(True)
        self._mode_select_btn.setToolTip("Click on any cross-section line on the map to jump directly to it")
        tb_layout.addWidget(self._mode_select_btn)

        self._mode_draw_btn = QRadioButton("✏ Draw Section")
        self._mode_draw_btn.setToolTip("Click and drag a line across the river channel to insert a new cross-section at that location")
        tb_layout.addWidget(self._mode_draw_btn)

        self._raster_combo = QComboBox()
        self._raster_combo.addItem("📷 Intensity (0.5m)", "intensity_0.5")
        self._raster_combo.addItem("📷 Intensity (0.25m)", "intensity_0.25")
        self._raster_combo.addItem("🏔 Elevation (0.5m)", "elevation_0.5")
        self._raster_combo.addItem("✦ Points Only", "points")
        self._raster_combo.addItem("🚫 None", "none")
        self._raster_combo.setToolTip(
            "Channel map display layer:\n"
            "• Intensity (0.5m / 0.25m): high-contrast shoreline raster clearly showing channel extent\n"
            "• Elevation: terrain color relief map\n"
            "• Points: decimated raw point scatter"
        )
        self._raster_combo.currentIndexChanged.connect(self._on_raster_mode_changed)
        tb_layout.addWidget(QLabel("Layer:"))
        tb_layout.addWidget(self._raster_combo)

        self._osm_cb = QCheckBox("🗺 OSM Map")
        self._osm_cb.setChecked(self._data_epsg is not None)
        self._osm_cb.setToolTip("Toggle OpenStreetMap tiles background in project CRS")
        self._osm_cb.toggled.connect(self._on_osm_toggled)
        tb_layout.addWidget(self._osm_cb)

        self._fit_btn = QPushButton("↺ Fit")
        self._fit_btn.setToolTip("Reset 2D map view to channel extents")
        self._fit_btn.clicked.connect(self._fit_extent)
        tb_layout.addWidget(self._fit_btn)

        tb_layout.addStretch()
        layout.addLayout(tb_layout)

        # 2D Plot Widget
        self._plot = pg.PlotWidget()
        self._plot.setAspectLocked(True)
        self._plot.setBackground("#14181f")
        self._plot.showGrid(x=True, y=True, alpha=0.2)
        self._plot.setLabel("bottom", "Easting (m)")
        self._plot.setLabel("left", "Northing (m)")

        # Graphics items hierarchy
        self._osm_item = pg.ImageItem()
        self._osm_item.setZValue(-10)
        self._plot.addItem(self._osm_item)

        self._raster_item = pg.ImageItem()
        self._raster_item.setZValue(-5)
        self._plot.addItem(self._raster_item)

        self._scatter = pg.ScatterPlotItem(size=3, pen=None)
        self._scatter.setZValue(0)
        self._plot.addItem(self._scatter)

        self._centerline_curve = pg.PlotCurveItem(pen=pg.mkPen('#388bfd', width=2.5))
        self._centerline_curve.setZValue(10)
        self._plot.addItem(self._centerline_curve)

        self._sections_curve_normal = pg.PlotCurveItem(pen=pg.mkPen('#58a6ff', width=1.0), connect='pairs')
        self._sections_curve_normal.setZValue(20)
        self._plot.addItem(self._sections_curve_normal)

        self._sections_curve_locked = pg.PlotCurveItem(pen=pg.mkPen('#3fb950', width=2.2), connect='pairs')
        self._sections_curve_locked.setZValue(21)
        self._plot.addItem(self._sections_curve_locked)

        self._current_curve = pg.PlotCurveItem(pen=pg.mkPen('#f0883e', width=3.5))
        self._current_curve.setZValue(30)
        self._plot.addItem(self._current_curve)

        self._drag_preview = pg.PlotCurveItem(pen=pg.mkPen('#f1e05a', width=2.0, style=Qt.DashLine))
        self._drag_preview.setZValue(40)
        self._plot.addItem(self._drag_preview)

        layout.addWidget(self._plot)

        # OSM Worker
        self._osm_worker = OSMBasemapWorker(self)
        self._osm_worker.mosaic_ready.connect(self._on_osm_mosaic_ready)
        self._plot.plotItem.vb.sigRangeChanged.connect(self._on_view_range_changed)

        self._plot.viewport().installEventFilter(self)

    def closeEvent(self, event):
        if hasattr(self, "_osm_worker") and self._osm_worker is not None:
            self._osm_worker.stop()
        super().closeEvent(event)

    def close(self):
        if hasattr(self, "_osm_worker") and self._osm_worker is not None:
            self._osm_worker.stop()
        return super().close()

    def set_data_epsg(self, epsg: int) -> None:
        self._data_epsg = epsg
        if self._osm_cb.isChecked():
            self._on_view_range_changed()

    def _on_raster_mode_changed(self) -> None:
        self._rebuild_channel_raster()

    def _rebuild_channel_raster(self) -> None:
        """Compute high-contrast 2D raster (intensity or elevation) across the channel corridor."""
        if self._raw_xs is None or len(self._raw_xs) == 0:
            self._raster_item.hide()
            return

        mode = self._raster_combo.currentData()
        if mode in ("none", "points"):
            self._raster_item.hide()
            if mode == "points":
                self._scatter.show()
                self._scatter.setSize(3)
            else:
                self._scatter.hide()
            return

        if mode == "intensity_0.25":
            res = 0.25
            attr = "intensity"
        elif mode == "elevation_0.5":
            res = 0.5
            attr = "elevation"
        else:  # intensity_0.5 (default)
            res = 0.5
            attr = "intensity"

        xs = self._raw_xs
        ys = self._raw_ys
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))

        if (max_x - min_x) < 1.0 or (max_y - min_y) < 1.0:
            self._raster_item.hide()
            return

        cols = max(2, int(np.ceil((max_x - min_x) / res)) + 1)
        rows = max(2, int(np.ceil((max_y - min_y) / res)) + 1)

        # Clamp memory if bounds are abnormally large
        if cols * rows > 36_000_000:
            res = max(res, float(np.sqrt((max_x - min_x) * (max_y - min_y) / 18_000_000)))
            cols = max(2, int(np.ceil((max_x - min_x) / res)) + 1)
            rows = max(2, int(np.ceil((max_y - min_y) / res)) + 1)

        has_intens = self._raw_intensities is not None and len(self._raw_intensities) > 0
        if attr == "intensity" and has_intens:
            vals = self._raw_intensities.astype(np.float32)
        else:
            vals = self._raw_zs.astype(np.float32)
            attr = "elevation"

        col_idx = np.clip(((xs - min_x) / res).astype(np.int32), 0, cols - 1)
        row_idx = np.clip(((ys - min_y) / res).astype(np.int32), 0, rows - 1)
        flat_idx = row_idx * cols + col_idx

        counts = np.bincount(flat_idx, minlength=rows * cols)
        sums = np.bincount(flat_idx, weights=vals, minlength=rows * cols)

        valid = counts > 0
        grid = np.zeros(rows * cols, dtype=np.float32)
        grid[valid] = sums[valid] / counts[valid]
        grid = grid.reshape((rows, cols))
        valid_mask = valid.reshape((rows, cols))

        if not np.any(valid_mask):
            self._raster_item.hide()
            return

        valid_vals = grid[valid_mask]
        p1, p99 = np.percentile(valid_vals, [1, 99])
        if p99 <= p1:
            p99 = p1 + 1.0

        norm = np.clip((grid - p1) / (p99 - p1), 0.0, 1.0)
        rgba = np.zeros((rows, cols, 4), dtype=np.uint8)

        if attr == "intensity":
            gray = (norm * 255).astype(np.uint8)
            rgba[:, :, 0] = gray
            rgba[:, :, 1] = gray
            rgba[:, :, 2] = gray
            rgba[valid_mask, 3] = 245
        else:
            t = norm
            cr = np.clip((t - 0.5) * 4, 0, 1) + np.clip((t - 0.75) * 4, 0, 1)
            cg = np.clip(t * 4, 0, 1) * (t <= 0.5) + np.clip((1 - t) * 4, 0, 1) * (t > 0.5)
            cb = np.clip((0.5 - t) * 4, 0, 1)
            rgba[:, :, 0] = (cr * 255).astype(np.uint8)
            rgba[:, :, 1] = (cg * 255).astype(np.uint8)
            rgba[:, :, 2] = (cb * 255).astype(np.uint8)
            rgba[valid_mask, 3] = 240

        self._raster_item.setImage(rgba.transpose(1, 0, 2), autoLevels=False)
        self._raster_item.setRect(QRectF(min_x, min_y, cols * res, rows * res))
        self._raster_item.show()

        # Hide point scatter to avoid obscuring the sharp raster
        self._scatter.hide()

    def set_channel_points(
        self,
        xs: np.ndarray,
        ys: Optional[np.ndarray] = None,
        zs: Optional[np.ndarray] = None,
        sensor_types: Optional[np.ndarray] = None,
        classes: Optional[np.ndarray] = None,
        intensities: Optional[np.ndarray] = None,
    ) -> None:
        if ys is None and isinstance(xs, np.ndarray) and xs.ndim == 2 and xs.shape[1] >= 3:
            pts = xs
            xs = pts[:, 0]
            ys = pts[:, 1]
            zs = pts[:, 2]

        self._raw_xs = np.asarray(xs, dtype=np.float64) if xs is not None else None
        self._raw_ys = np.asarray(ys, dtype=np.float64) if ys is not None else None
        self._raw_zs = np.asarray(zs, dtype=np.float64) if zs is not None else None
        self._raw_st = sensor_types
        self._raw_cls = classes
        self._raw_intensities = intensities

        n = len(xs) if xs is not None else 0
        if n == 0:
            self._scatter.setData([], [])
            self._raster_item.hide()
            return

        # Prepare subsampled scatter points for "Points Only" mode
        stride = max(1, n // 25000)
        x_sub = xs[::stride]
        y_sub = ys[::stride]
        z_sub = zs[::stride]
        st_sub = sensor_types[::stride] if sensor_types is not None else None
        cls_sub = classes[::stride] if classes is not None else None

        n_sub = len(x_sub)
        z_min, z_max = float(np.min(z_sub)), float(np.max(z_sub))
        z_range = max(0.1, z_max - z_min)

        brushes = []
        has_bathy = st_sub is not None and np.any(st_sub == 2)
        if has_bathy:
            for i in range(n_sub):
                st = st_sub[i] if st_sub is not None else 0
                c = cls_sub[i] if cls_sub is not None else 0
                if st == 2:
                    brushes.append(pg.mkBrush(0, 220, 255, 200))
                elif c == 9:
                    brushes.append(pg.mkBrush(30, 144, 255, 200))
                elif st == 1:
                    brushes.append(pg.mkBrush(110, 180, 100, 140))
                else:
                    norm = (z_sub[i] - z_min) / z_range
                    brushes.append(pg.mkBrush(int(80 + 120 * norm), int(120 + 80 * norm), 180, 150))
        else:
            for i in range(n_sub):
                norm = np.clip((z_sub[i] - z_min) / z_range, 0.0, 1.0)
                r = int(255 * (0.2 + 0.8 * norm))
                g = int(255 * (0.3 + 0.6 * (1.0 - abs(norm - 0.5) * 2)))
                b = int(255 * (0.8 - 0.6 * norm))
                brushes.append(pg.mkBrush(r, g, b, 160))

        self._scatter.setData(x=x_sub, y=y_sub, brush=brushes, size=3)

        # Build high-contrast 2D channel raster
        self._rebuild_channel_raster()
        self._fit_extent()

    def set_centerline(
        self,
        centerline: Optional[RiverCenterline],
        extra_centerlines: Optional[List[RiverCenterline]] = None,
    ) -> None:
        self._centerline = centerline
        self._extra_centerlines = list(extra_centerlines) if extra_centerlines else []
        all_cls = []
        if centerline is not None and len(centerline.vertices) >= 2:
            all_cls.append(centerline)
        for ecl in self._extra_centerlines:
            if ecl is not None and len(ecl.vertices) >= 2:
                all_cls.append(ecl)
        if all_cls:
            xs, ys = [], []
            for idx_c, cl in enumerate(all_cls):
                if idx_c > 0:
                    xs.append(np.nan)
                    ys.append(np.nan)
                total_len = cl.total_length
                num_pts = max(25, int(total_len / 5.0))
                s_samples = np.linspace(0.0, total_len, num_pts)
                pts = [cl.evaluate(s)[0] for s in s_samples]
                xs.extend(p[0] for p in pts)
                ys.extend(p[1] for p in pts)
            self._centerline_curve.setData(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), connect="finite")
            self._fit_extent()
        else:
            self._centerline_curve.setData([], [])

    def set_sections(
        self,
        centerline: Optional[RiverCenterline],
        stations: np.ndarray,
        locked_mask: np.ndarray,
        corridor_width: float,
        centerlines: Optional[List[RiverCenterline]] = None,
        section_way_idx: Optional[np.ndarray] = None,
    ) -> None:
        self._centerline = centerline
        self._stations = stations
        self._locked_mask = locked_mask
        self._corridor_width = corridor_width
        self._section_endpoints = []

        if (centerline is None and not centerlines) or len(stations) == 0:
            self._sections_curve_normal.setData([], [])
            self._sections_curve_locked.setData([], [])
            self._current_curve.setData([], [])
            return

        half_w = corridor_width * 0.5
        x_norm, y_norm = [], []
        x_lock, y_lock = [], []

        for idx, s in enumerate(stations):
            cl = centerline
            if centerlines is not None and section_way_idx is not None and idx < len(section_way_idx):
                w_i = int(section_way_idx[idx])
                if 0 <= w_i < len(centerlines):
                    cl = centerlines[w_i]
            if cl is None:
                continue
            pos, tangent, normal = cl.evaluate(float(s))
            p_left = (pos[0] - normal[0] * half_w, pos[1] - normal[1] * half_w)
            p_right = (pos[0] + normal[0] * half_w, pos[1] + normal[1] * half_w)
            self._section_endpoints.append((p_left, p_right))

            if idx < len(locked_mask) and locked_mask[idx]:
                x_lock.extend([p_left[0], p_right[0]])
                y_lock.extend([p_left[1], p_right[1]])
            else:
                x_norm.extend([p_left[0], p_right[0]])
                y_norm.extend([p_left[1], p_right[1]])

        self._sections_curve_normal.setData(np.array(x_norm), np.array(y_norm))
        self._sections_curve_locked.setData(np.array(x_lock), np.array(y_lock))
        self.set_current_section(self._curr_idx)

    def set_current_section(self, curr_idx: int) -> None:
        self._curr_idx = curr_idx
        if 0 <= curr_idx < len(self._section_endpoints):
            p1, p2 = self._section_endpoints[curr_idx]
            self._current_curve.setData([p1[0], p2[0]], [p1[1], p2[1]])
        else:
            self._current_curve.setData([], [])

    def _fit_extent(self) -> None:
        if self._centerline is not None and len(self._centerline.vertices) >= 2:
            vx = [v[0] for v in self._centerline.vertices]
            vy = [v[1] for v in self._centerline.vertices]
            minx, maxx = min(vx), max(vx)
            miny, maxy = min(vy), max(vy)
            pad = max(25.0, self._corridor_width)
            self._plot.setRange(QRectF(minx - pad, miny - pad, (maxx - minx) + 2 * pad, (maxy - miny) + 2 * pad), padding=0.05)
        elif self._scatter.data is not None and len(self._scatter.data) > 0:
            x_data = self._scatter.data['x']
            y_data = self._scatter.data['y']
            if len(x_data) > 0:
                minx, maxx = float(np.min(x_data)), float(np.max(x_data))
                miny, maxy = float(np.min(y_data)), float(np.max(y_data))
                self._plot.setRange(QRectF(minx, miny, maxx - minx, maxy - miny), padding=0.05)

    def _on_view_range_changed(self) -> None:
        if not self._osm_cb.isChecked() or not self._data_epsg:
            return
        rect = self._plot.plotItem.vb.viewRect()
        vx0, vx1 = min(rect.left(), rect.right()), max(rect.left(), rect.right())
        vy0, vy1 = min(rect.top(), rect.bottom()), max(rect.top(), rect.bottom())
        if abs(vx1 - vx0) < 1.0 or abs(vy1 - vy0) < 1.0:
            return
        w = max(256, int(self._plot.width()))
        h = max(256, int(self._plot.height()))
        self._osm_worker.request_mosaic((vx0, vy0, vx1, vy1), self._data_epsg, target_size=(w, h))

    def _on_osm_mosaic_ready(self, rgba: np.ndarray, bounds: Tuple[float, float, float, float]) -> None:
        if not self._osm_cb.isChecked():
            self._osm_item.hide()
            return
        minx, miny, maxx, maxy = bounds
        rgba = rgba.copy()
        rgba[..., 3] = (rgba[..., 3].astype(float) * 0.75).astype(np.uint8)
        rgba_flipped = np.flipud(rgba)
        self._osm_item.setImage(rgba_flipped.transpose(1, 0, 2), autoLevels=False)
        self._osm_item.setRect(QRectF(minx, miny, maxx - minx, maxy - miny))
        self._osm_item.show()

    def _on_osm_toggled(self, checked: bool) -> None:
        if not checked:
            self._osm_item.hide()
        else:
            self._on_view_range_changed()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._plot.viewport():
            if event.type() == QEvent.MouseButtonPress:
                if event.button() == Qt.LeftButton:
                    vb = self._plot.plotItem.vb
                    scene_pos = vb.mapSceneToView(event.position())
                    wx, wy = scene_pos.x(), scene_pos.y()
                    if self._mode_draw_btn.isChecked():
                        self._is_drawing = True
                        self._drag_start_world = (wx, wy)
                        self._drag_preview.setData([wx], [wy])
                        self._drag_preview.show()
                        return True
                    else:
                        self._click_start_pos = event.pos()

            elif event.type() == QEvent.MouseMove:
                if self._is_drawing and self._drag_start_world:
                    vb = self._plot.plotItem.vb
                    scene_pos = vb.mapSceneToView(event.position())
                    wx, wy = scene_pos.x(), scene_pos.y()
                    sx, sy = self._drag_start_world
                    self._drag_preview.setData([sx, wx], [sy, wy])
                    return True

            elif event.type() == QEvent.MouseButtonRelease:
                if event.button() == Qt.LeftButton:
                    if self._is_drawing and self._drag_start_world:
                        self._is_drawing = False
                        self._drag_preview.setData([], [])
                        vb = self._plot.plotItem.vb
                        scene_pos = vb.mapSceneToView(event.position())
                        wx, wy = scene_pos.x(), scene_pos.y()
                        sx, sy = self._drag_start_world
                        dist = np.hypot(wx - sx, wy - sy)
                        if dist > 2.0:
                            self.section_line_drawn.emit((sx, sy), (wx, wy))
                        return True
                    elif self._mode_select_btn.isChecked() and self._click_start_pos:
                        delta = event.pos() - self._click_start_pos
                        if delta.manhattanLength() < 6:
                            vb = self._plot.plotItem.vb
                            scene_pos = vb.mapSceneToView(event.position())
                            self._handle_click_select(scene_pos.x(), scene_pos.y())
                        self._click_start_pos = None

        return super().eventFilter(watched, event)

    def _handle_click_select(self, x: float, y: float) -> None:
        if not self._section_endpoints:
            return
        min_d = float("inf")
        best_idx = -1
        p = np.array([x, y])
        for idx, (p1, p2) in enumerate(self._section_endpoints):
            a = np.array(p1)
            b = np.array(p2)
            ab = b - a
            ab_sq = np.dot(ab, ab)
            if ab_sq < 1e-6:
                d = np.linalg.norm(p - a)
            else:
                t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
                proj = a + t * ab
                d = np.linalg.norm(p - proj)
            if d < min_d:
                min_d = d
                best_idx = idx

        tol = max(25.0, self._corridor_width * 0.6)
        if min_d <= tol and best_idx >= 0:
            self.section_clicked.emit(best_idx)


class WaterSurfaceDialog(QDialog):
    """
    Interactive River Centerline Water Surface Model Generator.
    """

    wsm_generated = Signal(str)  # emitted when GeoTIFF is saved, passes file path

    def __init__(
        self,
        project_dir: str | Path,
        load_points_func,
        data_epsg: Optional[int] = None,
        project_bbox: Optional[Tuple[float, float, float, float]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._project_dir = Path(project_dir)
        self._load_points_func = load_points_func
        self._data_epsg = data_epsg
        self._project_bbox = project_bbox

        crs_tag = f"EPSG:{data_epsg}" if data_epsg else "CRS: Not set"
        self.setWindowTitle(f"River Water Surface Model Generator (Centerline) — [{crs_tag}]")
        self.setMinimumSize(880, 680)

        # Centerline and cross-section state
        self._full_centerline: Optional[RiverCenterline] = None
        self._centerline: Optional[RiverCenterline] = None
        self._multi_centerlines: List[Tuple[str, RiverCenterline]] = []  # [(name, centerline), ...]
        self._section_way_idx: np.ndarray = np.array([], dtype=np.int32)
        self._bathy_s_range: Optional[Tuple[float, float]] = None
        self._stations: np.ndarray = np.array([])
        self._water_levels: np.ndarray = np.array([])
        self._water_z_left: np.ndarray = np.array([])
        self._water_z_right: np.ndarray = np.array([])
        self._left_offsets: np.ndarray = np.array([])
        self._right_offsets: np.ndarray = np.array([])
        self._locked_mask: np.ndarray = np.array([], dtype=bool)
        self._cached_sections: List[Optional[dict]] = []

        self._curr_idx: int = 0
        self._corridor_width: float = 40.0
        self._section_spacing: float = 10.0

        # Point cloud cache
        self._all_xs: Optional[np.ndarray] = None
        self._all_ys: Optional[np.ndarray] = None
        self._all_zs: Optional[np.ndarray] = None
        self._all_st: Optional[np.ndarray] = None
        self._all_cls: Optional[np.ndarray] = None

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # ── 1. Setup Header ──
        crs_tag = f"EPSG:{self._data_epsg}" if self._data_epsg else "Unknown CRS"
        setup_group = QGroupBox(f"1. River Centerline & Corridor Setup ({crs_tag})")
        self._setup_group = setup_group
        sf = QFormLayout(setup_group)

        centerline_row = QHBoxLayout()
        self._centerline_path_edit = QLineEdit()
        self._centerline_path_edit.setPlaceholderText("Select centerline polyline (Shapefile, GeoJSON, CSV)...")
        self._centerline_path_edit.setReadOnly(True)
        centerline_row.addWidget(self._centerline_path_edit)

        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse_centerline)
        centerline_row.addWidget(browse_btn)

        self._osm_btn = QPushButton("🌐 Fetch River from OSM…")
        self._osm_btn.setToolTip("Automatically query OpenStreetMap / WaterwayMap for rivers in this tile's bounding box")
        self._osm_btn.setStyleSheet("font-weight: bold; background-color: #1f6feb; color: white;")
        self._osm_btn.clicked.connect(self._on_fetch_osm_waterways)
        centerline_row.addWidget(self._osm_btn)

        sf.addRow("Centerline:", centerline_row)

        self._river_combo = QComboBox()
        self._river_combo.setVisible(False)
        self._river_combo.currentIndexChanged.connect(self._on_river_combo_selected)
        sf.addRow("OSM Rivers:", self._river_combo)

        bathy_reach_row = QHBoxLayout()
        self._limit_bathy_cb = QCheckBox("Limit cross-sections to bathymetry reach")
        self._limit_bathy_cb.setChecked(True)
        self._limit_bathy_cb.setToolTip(
            "Automatically restrict cross-sections to the survey reach where bathymetric points exist,\n"
            "skipping upstream/downstream areas that only contain topo LiDAR."
        )
        self._limit_bathy_cb.toggled.connect(self._on_limit_bathy_toggled)
        bathy_reach_row.addWidget(self._limit_bathy_cb)

        self._bathy_reach_label = QLabel("")
        self._bathy_reach_label.setStyleSheet("color: #58a6ff; font-weight: bold;")
        bathy_reach_row.addWidget(self._bathy_reach_label)
        bathy_reach_row.addStretch()
        sf.addRow("Survey Extent:", bathy_reach_row)

        params_row = QHBoxLayout()
        self._width_spin = QDoubleSpinBox()
        self._width_spin.setRange(5.0, 500.0)
        self._width_spin.setValue(40.0)
        self._width_spin.setSuffix(" m")
        self._width_spin.setToolTip("Full slicing corridor width. Set wide enough to capture whole channel and bends.")
        params_row.addWidget(QLabel("Corridor Width:"))
        params_row.addWidget(self._width_spin)

        self._spacing_spin = QDoubleSpinBox()
        self._spacing_spin.setRange(2.0, 200.0)
        self._spacing_spin.setValue(10.0)
        self._spacing_spin.setSuffix(" m")
        params_row.addWidget(QLabel("Section Spacing:"))
        params_row.addWidget(self._spacing_spin)

        self._embank_spin = QDoubleSpinBox()
        self._embank_spin.setRange(0.0, 50.0)
        self._embank_spin.setValue(2.5)
        self._embank_spin.setSuffix(" m")
        self._embank_spin.setToolTip("Buffer distance past the embankment touch-point where the water surface terminates")
        params_row.addWidget(QLabel("Bank Margin:"))
        params_row.addWidget(self._embank_spin)

        self._gen_btn = QPushButton("▶ Generate Cross-Sections")
        self._gen_btn.setStyleSheet("font-weight: bold; background-color: #238636; color: white; padding: 4px 12px;")
        self._gen_btn.clicked.connect(self._on_generate_sections)
        params_row.addWidget(self._gen_btn)

        sf.addRow(params_row)
        layout.addWidget(setup_group)

        # ── 2. Interactive Cross-Section Reviewer & 2D Plan Map ──
        review_group = QGroupBox("2. Cross-Section Review & 2D Channel Plan Map")
        rf = QVBoxLayout(review_group)

        # Ribbon showing all stations
        self._ribbon = _StationRibbon()
        self._ribbon.station_clicked.connect(self._go_to_station)
        rf.addWidget(self._ribbon)

        # Canvas
        self._canvas = _CrossSectionCanvas()
        self._canvas.water_level_changed.connect(self._on_canvas_water_level_changed)
        self._canvas.water_section_changed.connect(self._on_canvas_water_section_changed)

        # Controls under canvas
        ctrl_layout = QHBoxLayout()

        self._btn_prev10 = QPushButton("<< -10")
        self._btn_prev10.setToolTip("Jump back 10 cross-sections")
        self._btn_prev10.clicked.connect(lambda: self._step_station(-10))
        ctrl_layout.addWidget(self._btn_prev10)

        self._btn_prev5 = QPushButton("< -5")
        self._btn_prev5.setToolTip("Jump back 5 cross-sections")
        self._btn_prev5.clicked.connect(lambda: self._step_station(-5))
        ctrl_layout.addWidget(self._btn_prev5)

        self._btn_prev = QPushButton("< Prev (A)")
        self._btn_prev.clicked.connect(lambda: self._step_station(-1))
        ctrl_layout.addWidget(self._btn_prev)

        self._station_label = QLabel("Station: 0.0 m (Section 0 of 0)")
        self._station_label.setAlignment(Qt.AlignCenter)
        self._station_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        ctrl_layout.addWidget(self._station_label)

        self._btn_next = QPushButton("Next > (D)")
        self._btn_next.clicked.connect(lambda: self._step_station(1))
        ctrl_layout.addWidget(self._btn_next)

        self._btn_next5 = QPushButton("+5 >")
        self._btn_next5.setToolTip("Jump forward 5 cross-sections")
        self._btn_next5.clicked.connect(lambda: self._step_station(5))
        ctrl_layout.addWidget(self._btn_next5)

        self._btn_next10 = QPushButton("+10 >>")
        self._btn_next10.setToolTip("Jump forward 10 cross-sections")
        self._btn_next10.clicked.connect(lambda: self._step_station(10))
        ctrl_layout.addWidget(self._btn_next10)

        # Elevation edit, tilt, & lock anchor row
        edit_layout = QHBoxLayout()
        edit_layout.addWidget(QLabel("Water Elevation:"))

        self._z_spin = QDoubleSpinBox()
        self._z_spin.setRange(-1000.0, 9000.0)
        self._z_spin.setDecimals(3)
        self._z_spin.setValue(100.0)
        self._z_spin.setSuffix(" m")
        self._z_spin.valueChanged.connect(self._on_spin_z_changed)
        edit_layout.addWidget(self._z_spin)

        self._tilt_btn = QPushButton("📐 Tilt / Modify Endpoints")
        self._tilt_btn.setCheckable(True)
        self._tilt_btn.setToolTip("Enable interactive tilt and endpoint adjustment (drag pink handles on canvas)")
        self._tilt_btn.toggled.connect(self._on_toggle_tilt_mode)
        edit_layout.addWidget(self._tilt_btn)

        self._level_btn = QPushButton("➡ Level (Horizontal)")
        self._level_btn.setToolTip("Reset this section back to a level horizontal water surface")
        self._level_btn.clicked.connect(self._on_level_horizontal)
        edit_layout.addWidget(self._level_btn)

        self._lock_btn = QPushButton("★ Lock as Approved Anchor (Space)")
        self._lock_btn.setCheckable(True)
        self._lock_btn.clicked.connect(self._on_toggle_lock)
        edit_layout.addWidget(self._lock_btn)

        self._interp_btn = QPushButton("↺ Interpolate Intermediate Sections")
        self._interp_btn.setToolTip("Smoothly re-interpolates all auto sections between your approved anchors.")
        self._interp_btn.clicked.connect(self._on_interpolate_anchors)
        edit_layout.addWidget(self._interp_btn)

        # Custom section insertion & removal row
        sec_mgmt_layout = QHBoxLayout()
        self._btn_add_station = QPushButton("➕ Add Section at Station…")
        self._btn_add_station.setToolTip("Insert a new cross-section at an exact station distance (e.g. at a weir, power plant, or rapid)")
        self._btn_add_station.clicked.connect(self._on_add_station_dialog)
        sec_mgmt_layout.addWidget(self._btn_add_station)

        self._btn_import_drawn = QPushButton("✏ Insert Section from Map Profile Line")
        self._btn_import_drawn.setToolTip("Drag a profile line across the river on the 2D map, then click here to add it as an anchor!")
        self._btn_import_drawn.clicked.connect(self._on_import_drawn_profile_section)
        sec_mgmt_layout.addWidget(self._btn_import_drawn)

        self._btn_remove_sec = QPushButton("🗑 Remove Current Section (Del)")
        self._btn_remove_sec.setToolTip(
            "Remove the currently selected section (e.g. under bridges, power lines, or where no water data exists).\n"
            "Surrounding sections will be smoothly bridged during interpolation and export."
        )
        self._btn_remove_sec.setStyleSheet("color: #f85149; font-weight: bold;")
        self._btn_remove_sec.clicked.connect(self._on_remove_current_section)
        sec_mgmt_layout.addWidget(self._btn_remove_sec)

        # Vertical splitter: Top = 2D Plan Map, Bottom = 1D Cross-Section Reviewer
        splitter = QSplitter(Qt.Vertical)

        self._map_2d = _WSM2DMapView(data_epsg=self._data_epsg)
        self._map_2d.section_clicked.connect(self._go_to_station)
        self._map_2d.section_line_drawn.connect(self._on_2d_map_section_drawn)
        splitter.addWidget(self._map_2d)

        bottom_panel = QWidget()
        bottom_layout = QVBoxLayout(bottom_panel)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(self._canvas)
        bottom_layout.addLayout(ctrl_layout)
        bottom_layout.addLayout(edit_layout)
        bottom_layout.addLayout(sec_mgmt_layout)
        splitter.addWidget(bottom_panel)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 360])
        rf.addWidget(splitter)
        layout.addWidget(review_group)

        # ── 3. Bottom Actions ──
        bottom_layout = QHBoxLayout()
        self._status_label = QLabel("Ready. Load or draw a centerline to begin.")
        bottom_layout.addWidget(self._status_label)

        self._load_btn = QPushButton("📂 Load All Profiles…")
        self._load_btn.setToolTip("Load all saved water surface cross-sections, anchors, and centerline from JSON")
        self._load_btn.clicked.connect(self._on_load_sections)
        bottom_layout.addWidget(self._load_btn)

        self._save_btn = QPushButton("💾 Save All Profiles…")
        self._save_btn.setToolTip("Save all cross-sections, anchors, and tilt adjustments to JSON")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save_sections)
        bottom_layout.addWidget(self._save_btn)

        self._export_btn = QPushButton("💾 Export WSM GeoTIFF & Apply to Bathymetry")
        self._export_btn.setEnabled(False)
        self._export_btn.setStyleSheet("font-weight: bold; background-color: #1f6feb; color: white; padding: 6px 16px;")
        self._export_btn.clicked.connect(self._on_export_geotiff)
        bottom_layout.addWidget(self._export_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        bottom_layout.addWidget(close_btn)

        layout.addLayout(bottom_layout)

    @property
    def _wsm_map(self) -> _WSM2DMapView:
        """Alias to 2D Plan View map."""
        return self._map_2d

    def set_centerline_polyline(self, vertices: np.ndarray):
        """Set centerline directly from polyline vertices (e.g. drawn on DTM)."""
        try:
            self._full_centerline = RiverCenterline(vertices)
            self._centerline = self._full_centerline
            self._centerline_path_edit.setText(f"[Drawn Polyline: {len(vertices)} vertices, {self._centerline.total_length:.1f} m]")
            self._status_label.setText(f"Centerline loaded: {self._centerline.total_length:.1f} m. Click 'Generate Cross-Sections'.")
            self._update_bathy_reach()
            if hasattr(self, "_map_2d") and self._map_2d is not None:
                self._map_2d.set_centerline(self._centerline)
        except Exception as e:
            QMessageBox.critical(self, "Centerline Error", str(e))

    def _on_browse_centerline(self):
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "Select River Centerline File",
            str(self._project_dir),
            "Polyline Files (*.shp *.geojson *.json *.csv *.txt);;All Files (*)",
        )
        if not fn:
            return
        try:
            verts = load_centerline_from_file(fn)
            self._full_centerline = RiverCenterline(verts)
            self._centerline = self._full_centerline
            self._centerline_path_edit.setText(fn)
            self._status_label.setText(f"Loaded {len(verts)} vertices ({self._centerline.total_length:.1f} m).")
            self._update_bathy_reach()
            if hasattr(self, "_map_2d") and self._map_2d is not None:
                self._map_2d.set_centerline(self._centerline)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Could not load centerline: {e}")

    def _on_fetch_osm_waterways(self):
        # Determine bbox: prefer project_bbox, otherwise load points to get extent
        if self._project_bbox is not None:
            bbox = self._project_bbox
            min_x, min_y, max_x, max_y = bbox
        else:
            if not self._ensure_points_loaded():
                return
            min_x = float(np.min(self._all_xs))
            max_x = float(np.max(self._all_xs))
            min_y = float(np.min(self._all_ys))
            max_y = float(np.max(self._all_ys))
            bbox = (min_x, min_y, max_x, max_y)

        if not self._data_epsg:
            from PySide6.QtWidgets import QInputDialog
            epsg, ok = QInputDialog.getInt(
                self, "Project EPSG",
                "Enter project EPSG code for reprojection (e.g. 25832, 25833, 31256):",
                25833, 1000, 99999
            )
            if not ok:
                return
            self._data_epsg = epsg
            self.setWindowTitle(f"River Water Surface Model Generator (Centerline) — [EPSG:{self._data_epsg}]")
            if hasattr(self, "_setup_group"):
                self._setup_group.setTitle(f"1. River Centerline & Corridor Setup (EPSG:{self._data_epsg})")

        self._status_label.setText("Querying OpenStreetMap / Overpass API for rivers in bounding box...")
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from ..centerline_wsm import fetch_osm_waterways
            ways = fetch_osm_waterways(bbox, data_epsg=self._data_epsg)
            if not ways:
                QMessageBox.information(
                    self, "No Waterways Found",
                    f"No river or stream centerlines found in OpenStreetMap for this bounding box.\n\n"
                    f"Extent: X[{min_x:.0f}, {max_x:.0f}], Y[{min_y:.0f}, {max_y:.0f}] (EPSG:{self._data_epsg})."
                )
                self._status_label.setText("No waterways found in OSM.")
                return

            self._osm_ways = ways
            self._river_combo.blockSignals(True)
            self._river_combo.clear()
            if len(ways) >= 2:
                tot_in = sum(w.get("length_inside_m", 0.0) or w.get("length_m", 0.0) for w in ways)
                self._river_combo.addItem(
                    f"🌊 All Waterways ({len(ways)} found — {tot_in:.0f} m total)",
                    -1,
                )
            for idx_w, w in enumerate(ways):
                l_in = w.get("length_inside_m", 0.0)
                l_tot = w.get("length_m", 0.0)
                if l_in > 0:
                    label = f"{w['name']} ({w['waterway'].capitalize()} — {l_in:.0f} m in project, {l_tot:.0f} m total)"
                else:
                    label = f"{w['name']} ({w['waterway'].capitalize()} — {l_tot:.0f} m total)"
                self._river_combo.addItem(label, idx_w)
            # Default to the top-ranked primary waterway (index 1 if "All Waterways" is at 0)
            default_idx = 1 if len(ways) >= 2 else 0
            self._river_combo.setCurrentIndex(default_idx)
            self._river_combo.blockSignals(False)
            self._river_combo.setVisible(True)

            self._on_river_combo_selected(default_idx)
            top_name = ways[0]["name"]
            top_len = ways[0].get("length_inside_m", ways[0]["length_m"])
            self._status_label.setText(
                f"Found {len(ways)} waterway(s) in OpenStreetMap. Auto-selected '{top_name}' ({top_len:.0f} m) — or pick 'All Waterways' from the dropdown."
            )
        except Exception as exc:
            logger.exception("OSM fetch failed")
            QMessageBox.critical(self, "OSM Query Failed", f"Could not fetch rivers from OpenStreetMap:\n{exc}")
            self._status_label.setText(f"OSM query failed: {exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _on_river_combo_selected(self, index: int):
        if not hasattr(self, "_osm_ways") or index < 0:
            return
        way_idx = self._river_combo.itemData(index)
        if way_idx is None:
            way_idx = index

        bbox = self._project_bbox
        if bbox is None and self._all_xs is not None and len(self._all_xs) > 0:
            bbox = (
                float(np.min(self._all_xs)),
                float(np.min(self._all_ys)),
                float(np.max(self._all_xs)),
                float(np.max(self._all_ys)),
            )

        # Clear cached points & sections when switching waterway selection
        self._all_xs = None
        self._cached_sections = []
        self._stations = np.array([])
        self._water_levels = np.array([])
        self._section_way_idx = np.array([], dtype=np.int32)
        self._bathy_s_range = None

        if int(way_idx) == -1:
            # All Waterways mode: clip every OSM waterway to survey bbox
            multi_cls: List[Tuple[str, RiverCenterline]] = []
            for w in self._osm_ways:
                verts = w["vertices"]
                if bbox is not None and len(verts) >= 2:
                    chains = clip_polyline_to_bbox(verts, bbox, buffer_m=30.0)
                    for ci, ch in enumerate(chains):
                        if len(ch) >= 2:
                            cl = RiverCenterline(ch)
                            if cl.total_length >= 5.0:
                                w_label = w["name"] if len(chains) == 1 else f"{w['name']} #{ci + 1}"
                                multi_cls.append((w_label, cl))
                elif len(verts) >= 2:
                    cl = RiverCenterline(verts)
                    if cl.total_length >= 5.0:
                        multi_cls.append((w["name"], cl))

            if not multi_cls:
                return
            self._multi_centerlines = multi_cls
            self._full_centerline = multi_cls[0][1]
            self._centerline = multi_cls[0][1]
            tot_len = sum(cl.total_length for _, cl in multi_cls)
            self._centerline_path_edit.setText(
                f"[OSM: All {len(multi_cls)} Waterways, {tot_len:.1f} m total in survey]"
            )
            self._status_label.setText(
                f"Active: All {len(multi_cls)} waterways ({tot_len:.1f} m total). Click '▶ Generate Cross-Sections'."
            )
            self._limit_bathy_cb.setEnabled(False)
            self._bathy_reach_label.setText(f"(All {len(multi_cls)} waterways active)")
            if hasattr(self, "_map_2d") and self._map_2d is not None:
                self._map_2d.set_centerline(multi_cls[0][1], extra_centerlines=[cl for _, cl in multi_cls[1:]])
            return

        if not (0 <= int(way_idx) < len(self._osm_ways)):
            return
        selected_way = self._osm_ways[int(way_idx)]
        verts = selected_way["vertices"]

        if bbox is not None and len(verts) >= 2:
            chains = clip_polyline_to_bbox(verts, bbox, buffer_m=30.0)
            if chains:
                # Pick longest continuous sub-polyline inside the survey
                chains.sort(key=lambda c: np.sum(np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1]))), reverse=True)
                verts = chains[0]

        self._full_centerline = RiverCenterline(verts)
        self._centerline = self._full_centerline
        self._multi_centerlines = [(selected_way["name"], self._centerline)]
        self._centerline_path_edit.setText(
            f"[OSM: {selected_way['name']} ({selected_way['waterway']}), {self._centerline.total_length:.1f} m clipped to survey]"
        )
        self._status_label.setText(
            f"Active centerline: {selected_way['name']} ({self._centerline.total_length:.1f} m in project). Click '▶ Generate Cross-Sections'."
        )
        self._update_bathy_reach()
        if hasattr(self, "_map_2d") and self._map_2d is not None:
            self._map_2d.set_centerline(self._centerline)

    def _update_bathy_reach(self):
        """Detect bathymetric points range along centerline and configure reach trimming."""
        if self._full_centerline is None:
            self._bathy_s_range = None
            self._bathy_reach_label.setText("")
            return

        if self._all_xs is None or len(self._all_xs) == 0:
            return

        if self._all_st is None or not (self._all_st == 2).any():
            self._bathy_s_range = None
            self._bathy_reach_label.setText("(No bathymetry points in corridor)")
            self._limit_bathy_cb.setEnabled(False)
            self._centerline = self._full_centerline
            return

        # Subsample bathy points up to 20,000 for fast projection
        bathy_mask = (self._all_st == 2)
        b_xs = self._all_xs[bathy_mask]
        b_ys = self._all_ys[bathy_mask]
        n_b = len(b_xs)
        if n_b > 20000:
            step = n_b // 20000
            b_xs = b_xs[::step]
            b_ys = b_ys[::step]

        from ..centerline_wsm import project_points_to_centerline
        b_s = project_points_to_centerline(self._full_centerline, b_xs, b_ys)
        if len(b_s) == 0:
            self._bathy_s_range = None
            self._bathy_reach_label.setText("")
            return

        # 0.5% and 99.5% quantiles with 15m margin to capture the full bathy survey
        s_min = max(0.0, float(np.percentile(b_s, 0.5)) - 15.0)
        s_max = min(self._full_centerline.total_length, float(np.percentile(b_s, 99.5)) + 15.0)

        if s_max - s_min >= 5.0:
            self._bathy_s_range = (s_min, s_max)
            self._limit_bathy_cb.setEnabled(True)
            reach_len = s_max - s_min
            total_len = self._full_centerline.total_length
            self._bathy_reach_label.setText(
                f"Bathy reach: {s_min:.0f} m – {s_max:.0f} m ({reach_len:.0f} m of {total_len:.0f} m)"
            )
            if self._limit_bathy_cb.isChecked():
                self._centerline = self._full_centerline.trim(s_min, s_max)
            else:
                self._centerline = self._full_centerline
        else:
            self._bathy_s_range = None
            self._centerline = self._full_centerline

    def _on_limit_bathy_toggled(self, checked: bool):
        if self._full_centerline is None:
            return
        if checked and self._bathy_s_range is not None:
            s_min, s_max = self._bathy_s_range
            self._centerline = self._full_centerline.trim(s_min, s_max)
            self._status_label.setText(f"Trimmed centerline to bathy reach: {self._centerline.total_length:.1f} m.")
        else:
            self._centerline = self._full_centerline
            self._status_label.setText(f"Full centerline active: {self._centerline.total_length:.1f} m.")

    def _ensure_points_loaded(self, force_reload: bool = False) -> bool:
        if not force_reload and self._all_xs is not None and len(self._all_xs) > 0:
            return True

        self._status_label.setText("Loading point cloud points along river corridor...")
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            import inspect
            sig = inspect.signature(self._load_points_func)
            if "centerline_verts" in sig.parameters:
                if len(self._multi_centerlines) > 1:
                    verts = np.vstack([cl.vertices for _, cl in self._multi_centerlines])
                else:
                    verts = (self._full_centerline.vertices if self._full_centerline is not None
                             else (self._centerline.vertices if self._centerline else None))
                data = self._load_points_func(centerline_verts=verts)
            else:
                data = self._load_points_func()
        finally:
            QApplication.restoreOverrideCursor()

        if data is None or "x" not in data or len(data["x"]) == 0:
            QMessageBox.warning(
                self, "No Points",
                "No point cloud points available for this corridor.\n"
                f"Please verify project CRS (EPSG:{self._data_epsg}) matches your data."
            )
            return False

        self._all_xs = data["x"]
        self._all_ys = data["y"]
        self._all_zs = data["z"]
        self._all_st = data.get("sensor_type")
        self._all_cls = data.get("classification")
        self._all_intens = data.get("intensity")

        if len(self._all_xs) > 100:
            order = np.argsort(self._all_xs)
            self._all_xs = self._all_xs[order]
            self._all_ys = self._all_ys[order]
            self._all_zs = self._all_zs[order]
            if self._all_st is not None:
                self._all_st = self._all_st[order]
            if self._all_cls is not None:
                self._all_cls = self._all_cls[order]
            if self._all_intens is not None:
                self._all_intens = self._all_intens[order]
            self._points_sorted_x = True
        else:
            self._points_sorted_x = False

        self._status_label.setText(f"Loaded {len(self._all_xs):,} points along corridor.")
        self._update_bathy_reach()
        if hasattr(self, "_map_2d") and self._map_2d is not None:
            self._map_2d.set_channel_points(
                self._all_xs, self._all_ys, self._all_zs, self._all_st, self._all_cls,
                intensities=self._all_intens
            )
        return True

    def _refresh_map_sections(self) -> None:
        if hasattr(self, "_map_2d") and self._map_2d is not None:
            cls_list = [cl for _, cl in self._multi_centerlines] if len(self._multi_centerlines) > 1 else None
            way_idx = self._section_way_idx if (cls_list is not None and len(self._section_way_idx) == len(self._stations)) else None
            self._map_2d.set_sections(
                self._centerline, self._stations, self._locked_mask, self._corridor_width,
                centerlines=cls_list, section_way_idx=way_idx,
            )

    def _on_generate_sections(self):
        if self._centerline is None and not self._multi_centerlines:
            QMessageBox.warning(self, "Missing Centerline", "Please select or draw a river centerline first.")
            return

        if not self._ensure_points_loaded():
            return

        is_multi = len(self._multi_centerlines) > 1
        # If single waterway and limiting to bathymetry reach, ensure centerline is trimmed
        if not is_multi and self._limit_bathy_cb.isChecked() and self._bathy_s_range is not None and self._full_centerline is not None:
            s_min, s_max = self._bathy_s_range
            self._centerline = self._full_centerline.trim(s_min, s_max)

        active_ways: List[Tuple[str, RiverCenterline]] = (
            self._multi_centerlines if is_multi else [("Active River", self._centerline)]
        )

        self._corridor_width = self._width_spin.value()
        self._section_spacing = self._spacing_spin.value()
        bank_margin = self._embank_spin.value()
        sorted_x = getattr(self, "_points_sorted_x", False)

        from ..centerline_wsm import detect_embankment_extents

        all_stations = []
        all_water_levels = []
        all_z_left = []
        all_z_right = []
        all_l_off = []
        all_r_off = []
        all_locked = []
        all_cached = []
        all_way_idx = []
        sections_with_points = 0

        for w_i, (w_name, cl) in enumerate(active_ways):
            sts = cl.sample_stations(self._section_spacing)
            n_w = len(sts)
            if n_w == 0:
                continue
            self._status_label.setText(
                f"Slicing {n_w} cross-sections along '{w_name}' ({w_i + 1}/{len(active_ways)})..."
            )
            pos, tangent, normal = cl.evaluate(sts)
            w_cached = [None] * n_w
            for i in range(n_w):
                sec = slice_cross_section_points(
                    self._all_xs, self._all_ys, self._all_zs,
                    center_pos=pos[i],
                    normal=normal[i],
                    tangent=tangent[i],
                    corridor_width=self._corridor_width,
                    slice_thickness=2.0,
                    sensor_types=self._all_st,
                    classes=self._all_cls,
                    sorted_x=sorted_x,
                )
                w_cached[i] = sec
                if len(sec["offset"]) > 0:
                    sections_with_points += 1

            w_levels = drape_centerline_water_surface(
                centerline=cl,
                stations=sts,
                corridor_width=self._corridor_width,
                cached_sections=w_cached,
                center_strip_width=1.5,
                max_water_depth=3.5,
                outlier_threshold_m=0.60,
                median_window=5,
            )
            w_l_off = np.zeros(n_w, dtype=np.float64)
            w_r_off = np.zeros(n_w, dtype=np.float64)
            for i in range(n_w):
                sec = w_cached[i]
                if sec is not None and len(sec["offset"]) > 0:
                    l_off, r_off = detect_embankment_extents(
                        sec["offset"], sec["z"], w_levels[i],
                        corridor_width=self._corridor_width, margin=bank_margin,
                    )
                else:
                    half_w = self._corridor_width * 0.5
                    l_off, r_off = -half_w, half_w
                w_l_off[i] = l_off
                w_r_off[i] = r_off

            w_locked = np.zeros(n_w, dtype=bool)
            w_locked[0] = True
            w_locked[-1] = True

            all_stations.append(sts)
            all_water_levels.append(w_levels)
            all_z_left.append(w_levels.copy())
            all_z_right.append(w_levels.copy())
            all_l_off.append(w_l_off)
            all_r_off.append(w_r_off)
            all_locked.append(w_locked)
            all_cached.extend(w_cached)
            all_way_idx.append(np.full(n_w, w_i, dtype=np.int32))

        if not all_stations:
            return

        self._stations = np.concatenate(all_stations)
        self._water_levels = np.concatenate(all_water_levels)
        self._water_z_left = np.concatenate(all_z_left)
        self._water_z_right = np.concatenate(all_z_right)
        self._left_offsets = np.concatenate(all_l_off)
        self._right_offsets = np.concatenate(all_r_off)
        self._locked_mask = np.concatenate(all_locked)
        self._cached_sections = all_cached
        self._section_way_idx = np.concatenate(all_way_idx)
        n_sec = len(self._stations)

        if sections_with_points == 0:
            QMessageBox.warning(
                self, "No Points Along Centerline",
                "None of the cross-sections intersected point cloud points!\n\n"
                f"Points extent: X[{self._all_xs.min():.0f}, {self._all_xs.max():.0f}], "
                f"Y[{self._all_ys.min():.0f}, {self._all_ys.max():.0f}]\n\n"
                f"Please verify that project CRS (EPSG:{self._data_epsg}) matches your data coordinates."
            )

        self._curr_idx = 0
        if hasattr(self, "_map_2d") and self._map_2d is not None:
            if is_multi:
                self._map_2d.set_centerline(active_ways[0][1], extra_centerlines=[cl for _, cl in active_ways[1:]])
            else:
                self._map_2d.set_centerline(self._centerline)
            self._refresh_map_sections()
        self._update_current_view()
        self._save_btn.setEnabled(True)
        self._export_btn.setEnabled(True)
        way_msg = f" across {len(active_ways)} waterways" if is_multi else ""
        self._status_label.setText(
            f"Generated {n_sec} cross-sections{way_msg} ({sections_with_points} with LiDAR points). Review sections and adjust anchors."
        )

    def _get_section_data(self, idx: int) -> dict:
        if self._cached_sections[idx] is None:
            if not self._ensure_points_loaded():
                return {"offset": np.array([]), "z": np.array([])}
            cl = self._centerline
            if len(self._multi_centerlines) > 1 and idx < len(self._section_way_idx):
                w_i = int(self._section_way_idx[idx])
                if 0 <= w_i < len(self._multi_centerlines):
                    cl = self._multi_centerlines[w_i][1]
            pos, tangent, normal = cl.evaluate(self._stations[idx])
            sec = slice_cross_section_points(
                self._all_xs, self._all_ys, self._all_zs,
                center_pos=pos,
                normal=normal,
                tangent=tangent,
                corridor_width=self._corridor_width,
                slice_thickness=2.0,
                sensor_types=self._all_st,
                classes=self._all_cls,
                sorted_x=getattr(self, "_points_sorted_x", False),
            )
            self._cached_sections[idx] = sec
        return self._cached_sections[idx]

    def _update_current_view(self):
        if len(self._stations) == 0:
            return

        idx = self._curr_idx
        sec = self._get_section_data(idx)
        w_z = self._water_levels[idx]
        is_locked = bool(self._locked_mask[idx])
        n_pts = len(sec["offset"]) if sec and "offset" in sec else 0

        way_prefix = ""
        if len(self._multi_centerlines) > 1 and idx < len(self._section_way_idx):
            w_i = int(self._section_way_idx[idx])
            if 0 <= w_i < len(self._multi_centerlines):
                way_prefix = f"[{self._multi_centerlines[w_i][0]}]  "

        self._station_label.setText(
            f"{way_prefix}Station: {self._stations[idx]:.1f} m  (Section {idx + 1} of {len(self._stations)}) — {n_pts} pts"
        )
        self._z_spin.blockSignals(True)
        self._z_spin.setValue(w_z)
        self._z_spin.blockSignals(False)

        self._lock_btn.blockSignals(True)
        self._lock_btn.setChecked(is_locked)
        self._lock_btn.setText("★ Approved Anchor (Locked)" if is_locked else "☆ Lock as Approved Anchor")
        self._lock_btn.setStyleSheet(
            "font-weight: bold; background-color: #d29922; color: black;"
            if is_locked else ""
        )
        self._lock_btn.blockSignals(False)

        half_w = self._corridor_width * 0.5
        l_off = float(self._left_offsets[idx]) if len(self._left_offsets) > idx else -half_w
        r_off = float(self._right_offsets[idx]) if len(self._right_offsets) > idx else half_w
        z_l = float(self._water_z_left[idx]) if len(self._water_z_left) > idx else w_z
        z_r = float(self._water_z_right[idx]) if len(self._water_z_right) > idx else w_z

        self._canvas.set_data(
            sec["offset"], sec["z"], sec["sensor_type"], sec["classification"],
            corridor_width=self._corridor_width,
            water_z=w_z,
            is_locked=is_locked,
            left_off=l_off,
            right_off=r_off,
            water_z_left=z_l,
            water_z_right=z_r,
            tilt_mode=self._tilt_btn.isChecked(),
        )

        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        if hasattr(self, "_map_2d") and self._map_2d is not None:
            self._map_2d.set_current_section(self._curr_idx)

    def _go_to_station(self, idx: int):
        if 0 <= idx < len(self._stations):
            self._curr_idx = idx
            self._update_current_view()

    def _step_station(self, delta: int):
        if len(self._stations) == 0:
            return
        new_idx = max(0, min(len(self._stations) - 1, self._curr_idx + delta))
        self._go_to_station(new_idx)

    def _on_toggle_tilt_mode(self, checked: bool):
        self._canvas.set_tilt_mode(checked)
        if checked:
            self._tilt_btn.setText("📐 Tilting Mode (Active)")
            self._tilt_btn.setStyleSheet("font-weight: bold; background-color: #f0883e; color: black;")
            self._status_label.setText(
                "Tilt mode active: Drag left/right handles on canvas to adjust bank endpoints and tilt."
            )
        else:
            self._tilt_btn.setText("📐 Tilt / Modify Endpoints")
            self._tilt_btn.setStyleSheet("")
            self._status_label.setText("Tilt mode inactive. Endpoints adjust horizontally.")

    def _on_level_horizontal(self):
        if len(self._stations) == 0:
            return
        idx = self._curr_idx
        w_z = float(self._water_levels[idx])
        self._water_z_left[idx] = w_z
        self._water_z_right[idx] = w_z
        self._locked_mask[idx] = True
        self._canvas.set_water_geometry(
            z_center=w_z,
            z_left=w_z,
            z_right=w_z,
            left_off=self._left_offsets[idx],
            right_off=self._right_offsets[idx],
            is_locked=True,
        )
        self._lock_btn.setChecked(True)
        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        self._refresh_map_sections()
        self._status_label.setText(f"Reset section at {self._stations[idx]:.1f} m to level horizontal ({w_z:.3f} m).")

    def _on_canvas_water_level_changed(self, new_z: float):
        if len(self._stations) == 0:
            return
        idx = self._curr_idx
        dz = new_z - self._water_levels[idx]
        self._water_levels[idx] = new_z
        self._water_z_left[idx] += dz
        self._water_z_right[idx] += dz
        self._locked_mask[idx] = True
        self._z_spin.blockSignals(True)
        self._z_spin.setValue(new_z)
        self._z_spin.blockSignals(False)
        self._lock_btn.setChecked(True)
        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        self._refresh_map_sections()

    def _on_canvas_water_section_changed(
        self, z_center: float, z_left: float, z_right: float, left_off: float, right_off: float
    ):
        if len(self._stations) == 0:
            return
        idx = self._curr_idx
        self._water_levels[idx] = z_center
        self._water_z_left[idx] = z_left
        self._water_z_right[idx] = z_right
        self._left_offsets[idx] = left_off
        self._right_offsets[idx] = right_off
        self._locked_mask[idx] = True

        self._z_spin.blockSignals(True)
        self._z_spin.setValue(z_center)
        self._z_spin.blockSignals(False)

        self._lock_btn.blockSignals(True)
        self._lock_btn.setChecked(True)
        self._lock_btn.setText("★ Approved Anchor (Locked)")
        self._lock_btn.setStyleSheet("font-weight: bold; background-color: #d29922; color: black;")
        self._lock_btn.blockSignals(False)

        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        self._refresh_map_sections()

    def _on_spin_z_changed(self, val: float):
        if len(self._stations) == 0:
            return
        idx = self._curr_idx
        dz = val - self._water_levels[idx]
        self._water_levels[idx] = val
        self._water_z_left[idx] += dz
        self._water_z_right[idx] += dz
        self._locked_mask[idx] = True
        self._canvas.set_water_geometry(
            z_center=val,
            z_left=self._water_z_left[idx],
            z_right=self._water_z_right[idx],
            left_off=self._left_offsets[idx],
            right_off=self._right_offsets[idx],
            is_locked=True,
        )
        self._lock_btn.setChecked(True)
        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        self._refresh_map_sections()

    def _on_toggle_lock(self, checked: bool):
        if len(self._stations) == 0:
            return
        idx = self._curr_idx
        self._locked_mask[idx] = checked
        self._canvas.set_water_geometry(
            z_center=self._water_levels[idx],
            z_left=self._water_z_left[idx],
            z_right=self._water_z_right[idx],
            left_off=self._left_offsets[idx],
            right_off=self._right_offsets[idx],
            is_locked=checked,
        )
        self._lock_btn.setText("★ Approved Anchor (Locked)" if checked else "☆ Lock as Approved Anchor")
        self._lock_btn.setStyleSheet(
            "font-weight: bold; background-color: #d29922; color: black;"
            if checked else ""
        )
        self._ribbon.set_data(len(self._stations), self._curr_idx, self._locked_mask)
        self._refresh_map_sections()

    def _apply_interpolation(self):
        if len(self._stations) < 2:
            return
        old_levels = self._water_levels.copy()
        if len(self._multi_centerlines) > 1 and len(self._section_way_idx) == len(self._stations):
            # Interpolate anchors independently per waterway so tributaries never mix with the main channel
            new_levels = self._water_levels.copy()
            for w_i in np.unique(self._section_way_idx):
                idxs = np.flatnonzero(self._section_way_idx == w_i)
                if len(idxs) < 2:
                    continue
                sub_cached = [self._cached_sections[int(j)] for j in idxs]
                new_levels[idxs] = interpolate_anchor_sections(
                    self._stations[idxs], self._water_levels[idxs], self._locked_mask[idxs],
                    cached_sections=sub_cached, z_search_window=1.5,
                )
            self._water_levels = new_levels
        else:
            self._water_levels = interpolate_anchor_sections(
                self._stations, self._water_levels, self._locked_mask,
                cached_sections=self._cached_sections, z_search_window=1.5,
            )
        from ..centerline_wsm import detect_embankment_extents
        bank_margin = self._embank_spin.value()
        for i in range(len(self._stations)):
            if not self._locked_mask[i]:
                self._water_z_left[i] = self._water_levels[i]
                self._water_z_right[i] = self._water_levels[i]
                sec = self._cached_sections[i]
                if sec is not None and len(sec.get("offset", [])) > 0:
                    l_off, r_off = detect_embankment_extents(
                        sec["offset"], sec["z"], self._water_levels[i],
                        corridor_width=self._corridor_width, margin=bank_margin,
                    )
                    self._left_offsets[i] = l_off
                    self._right_offsets[i] = r_off
            else:
                # Preserve intentional cross-stream tilt
                if i < len(old_levels) and not np.isnan(old_levels[i]):
                    dz = self._water_levels[i] - old_levels[i]
                    self._water_z_left[i] += dz
                    self._water_z_right[i] += dz

    def _on_interpolate_anchors(self):
        if len(self._stations) < 2:
            return
        self._status_label.setText("Re-visiting in-between sections and fitting to real point cloud data...")
        self._apply_interpolation()
        self._update_current_view()
        self._status_label.setText("Re-evaluated intermediate sections against point cloud data between approved anchors.")

    def _insert_station_state(self, s_val: float, w_z: float, sec: dict) -> int:
        from ..centerline_wsm import insert_custom_station, detect_embankment_extents
        bank_margin = self._embank_spin.value()
        if sec is not None and len(sec.get("offset", [])) > 0:
            l_off, r_off = detect_embankment_extents(
                sec["offset"], sec["z"], w_z,
                corridor_width=self._corridor_width, margin=bank_margin,
            )
        else:
            half_w = self._corridor_width * 0.5
            l_off, r_off = -half_w, half_w

        n_prev = len(self._stations)
        self._stations, self._water_levels, self._locked_mask, self._cached_sections, new_idx = insert_custom_station(
            self._stations, self._water_levels, self._locked_mask, self._cached_sections,
            new_s=s_val, new_z=w_z, new_sec_data=sec,
        )

        if len(self._stations) == n_prev:
            self._water_z_left[new_idx] = w_z
            self._water_z_right[new_idx] = w_z
            self._left_offsets[new_idx] = l_off
            self._right_offsets[new_idx] = r_off
        else:
            self._water_z_left = np.insert(self._water_z_left, new_idx, w_z)
            self._water_z_right = np.insert(self._water_z_right, new_idx, w_z)
            self._left_offsets = np.insert(self._left_offsets, new_idx, l_off)
            self._right_offsets = np.insert(self._right_offsets, new_idx, r_off)

        self._refresh_map_sections()
        return new_idx

    def _on_add_station_dialog(self):
        if self._centerline is None or len(self._stations) == 0:
            QMessageBox.information(self, "No Centerline", "Please generate initial cross-sections first.")
            return

        from PySide6.QtWidgets import QInputDialog
        curr_s = float(self._stations[self._curr_idx]) if len(self._stations) > 0 else 0.0
        s_val, ok = QInputDialog.getDouble(
            self, "Add Cross-Section Station",
            f"Enter station distance along river (0 to {self._centerline.total_length:.1f} m):",
            curr_s, 0.0, float(self._centerline.total_length), 2
        )
        if not ok:
            return

        pos, tangent, normal = self._centerline.evaluate(s_val)
        sec = slice_cross_section_points(
            self._all_xs, self._all_ys, self._all_zs,
            center_pos=pos, normal=normal, tangent=tangent,
            corridor_width=self._corridor_width, slice_thickness=2.0,
            sensor_types=self._all_st, classes=self._all_cls,
        )
        w_z, _, _ = detect_section_water_level(sec["offset"], sec["z"], sec["sensor_type"], sec["classification"])
        if np.isnan(w_z):
            w_z = float(self._water_levels[self._curr_idx])

        new_idx = self._insert_station_state(s_val, w_z, sec)
        self._go_to_station(new_idx)
        self._status_label.setText(f"Inserted custom section at station {s_val:.1f} m as a Locked Anchor.")

    def _on_import_drawn_profile_section(self):
        if self._centerline is None or len(self._stations) == 0:
            QMessageBox.information(self, "No Centerline", "Please generate initial cross-sections first.")
            return

        parent = self.parent()
        start_xy = getattr(parent, "_profile_start", None)
        end_xy = getattr(parent, "_profile_end", None)

        if start_xy is None or end_xy is None:
            QMessageBox.information(
                self, "No Profile Line",
                "No profile line has been drawn on the map yet.\n\n"
                "To use this feature:\n"
                "1. Click and drag a line across the river on the 2D map view\n"
                "2. Click this button to insert that cross-section as an anchor!"
            )
            return

        mx = (start_xy[0] + end_xy[0]) * 0.5
        my = (start_xy[1] + end_xy[1]) * 0.5
        s_val = float(self._centerline.project_point_to_station(mx, my))

        pos, tangent, normal = self._centerline.evaluate(s_val)
        sec = slice_cross_section_points(
            self._all_xs, self._all_ys, self._all_zs,
            center_pos=pos, normal=normal, tangent=tangent,
            corridor_width=self._corridor_width, slice_thickness=2.0,
            sensor_types=self._all_st, classes=self._all_cls,
        )
        w_z, _, _ = detect_section_water_level(sec["offset"], sec["z"], sec["sensor_type"], sec["classification"])
        if np.isnan(w_z):
            w_z = float(self._water_levels[self._curr_idx])

        new_idx = self._insert_station_state(s_val, w_z, sec)
        self._go_to_station(new_idx)
        self._status_label.setText(
            f"Inserted custom section from drawn map line at station {s_val:.1f} m as a Locked Anchor."
        )

    def _on_2d_map_section_drawn(self, start_xy: Tuple[float, float], end_xy: Tuple[float, float]):
        """Callback when user draws a cross-section line directly on the 2D channel map."""
        if self._centerline is None or len(self._stations) == 0:
            QMessageBox.information(self, "No Centerline", "Please generate initial cross-sections first.")
            return

        mx = (start_xy[0] + end_xy[0]) * 0.5
        my = (start_xy[1] + end_xy[1]) * 0.5
        s_val = float(self._centerline.project_point_to_station(mx, my))

        pos, tangent, normal = self._centerline.evaluate(s_val)
        sec = slice_cross_section_points(
            self._all_xs, self._all_ys, self._all_zs,
            center_pos=pos, normal=normal, tangent=tangent,
            corridor_width=self._corridor_width, slice_thickness=2.0,
            sensor_types=self._all_st, classes=self._all_cls,
        )
        w_z, _, _ = detect_section_water_level(sec["offset"], sec["z"], sec["sensor_type"], sec["classification"])
        if np.isnan(w_z):
            w_z = float(self._water_levels[self._curr_idx])

        new_idx = self._insert_station_state(s_val, w_z, sec)
        self._go_to_station(new_idx)
        self._status_label.setText(
            f"Inserted custom section from 2D map at station {s_val:.1f} m as a Locked Anchor."
        )

    def _on_remove_current_section(self):
        if len(self._stations) <= 1:
            QMessageBox.warning(self, "Cannot Remove", "Cannot remove the only remaining section.")
            return

        idx = self._curr_idx
        s_val = float(self._stations[idx])

        from ..centerline_wsm import remove_station
        self._stations, self._water_levels, self._locked_mask, self._cached_sections, new_idx = remove_station(
            self._stations, self._water_levels, self._locked_mask, self._cached_sections, idx
        )
        if idx < len(self._water_z_left):
            self._water_z_left = np.delete(self._water_z_left, idx)
            self._water_z_right = np.delete(self._water_z_right, idx)
            self._left_offsets = np.delete(self._left_offsets, idx)
            self._right_offsets = np.delete(self._right_offsets, idx)
        if idx < len(self._section_way_idx):
            self._section_way_idx = np.delete(self._section_way_idx, idx)

        # If removing the first or last section, ensure the new boundary stays locked
        if len(self._stations) >= 2:
            if idx == 0 and not self._locked_mask[0]:
                self._locked_mask[0] = True
            elif idx >= len(self._stations) and not self._locked_mask[-1]:
                self._locked_mask[-1] = True

        # Re-interpolate intermediate sections immediately to smoothly bridge the gap
        self._apply_interpolation()

        self._curr_idx = new_idx
        self._refresh_map_sections()
        self._update_current_view()
        self._status_label.setText(
            f"Removed section at station {s_val:.1f} m. {len(self._stations)} sections remaining."
        )

    def close(self):
        if hasattr(self, "_map_2d") and hasattr(self._map_2d, "_osm_worker"):
            self._map_2d._osm_worker.stop()
        return super().close()

    def closeEvent(self, event):
        if hasattr(self, "_map_2d") and hasattr(self._map_2d, "_osm_worker"):
            self._map_2d._osm_worker.stop()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_A, Qt.Key_Left):
            self._step_station(-1)
        elif key in (Qt.Key_D, Qt.Key_Right):
            self._step_station(1)
        elif key == Qt.Key_W:
            self._z_spin.setValue(self._z_spin.value() + 0.05)
        elif key == Qt.Key_S:
            self._z_spin.setValue(self._z_spin.value() - 0.05)
        elif key == Qt.Key_Space:
            if len(self._stations) > 0 and 0 <= self._curr_idx < len(self._locked_mask):
                self._on_toggle_lock(not self._locked_mask[self._curr_idx])
        elif key in (Qt.Key_Delete, Qt.Key_Backspace):
            self._on_remove_current_section()
        else:
            super().keyPressEvent(event)

    def _on_export_geotiff(self):
        if len(self._stations) < 2 or self._centerline is None:
            return

        default_fn = str(self._project_dir / "water_surface_model.tif")
        fn, _ = QFileDialog.getSaveFileName(
            self,
            "Save Water Surface Model GeoTIFF",
            default_fn,
            "GeoTIFF Files (*.tif *.tiff)",
        )
        if not fn:
            return

        try:
            self._status_label.setText("Rasterizing 3D Water Surface Model...")
            # Make sure interpolation and all bank/tilt arrays are synchronized before rasterizing
            self._apply_interpolation()

            if len(self._multi_centerlines) > 1 and len(self._section_way_idx) == len(self._stations):
                import tempfile
                import rasterio
                from rasterio.merge import merge as rio_merge

                tmp_tifs = []
                with tempfile.TemporaryDirectory(prefix="lw_wsm_multi_") as tmpd:
                    for w_i, (w_name, cl) in enumerate(self._multi_centerlines):
                        idxs = np.flatnonzero(self._section_way_idx == w_i)
                        if len(idxs) < 2:
                            continue
                        sub_fn = str(Path(tmpd) / f"wsm_{w_i}.tif")
                        rasterize_water_surface_model(
                            centerline=cl,
                            stations=self._stations[idxs],
                            water_levels=self._water_levels[idxs],
                            corridor_width=self._corridor_width,
                            output_path=sub_fn,
                            resolution=1.0,
                            data_epsg=self._data_epsg,
                            left_offsets=self._left_offsets[idxs] if len(self._left_offsets) == len(self._stations) else None,
                            right_offsets=self._right_offsets[idxs] if len(self._right_offsets) == len(self._stations) else None,
                            water_levels_left=self._water_z_left[idxs] if len(self._water_z_left) == len(self._stations) else None,
                            water_levels_right=self._water_z_right[idxs] if len(self._water_z_right) == len(self._stations) else None,
                        )
                        if Path(sub_fn).is_file():
                            tmp_tifs.append(sub_fn)
                    if not tmp_tifs:
                        raise RuntimeError("No valid waterways with >= 2 sections to rasterize.")
                    srcs = [rasterio.open(p) for p in tmp_tifs]
                    try:
                        mosaic, out_transform = rio_merge(srcs, method="first")
                        out_meta = srcs[0].meta.copy()
                        out_meta.update({
                            "height": mosaic.shape[1],
                            "width": mosaic.shape[2],
                            "transform": out_transform,
                            "compress": "lzw",
                        })
                        with rasterio.open(fn, "w", **out_meta) as dst:
                            dst.write(mosaic)
                        georef = {"width": int(mosaic.shape[2]), "height": int(mosaic.shape[1])}
                    finally:
                        for s in srcs:
                            s.close()
            else:
                surf, georef = rasterize_water_surface_model(
                    centerline=self._centerline,
                    stations=self._stations,
                    water_levels=self._water_levels,
                    corridor_width=self._corridor_width,
                    output_path=fn,
                    resolution=1.0,
                    data_epsg=self._data_epsg,
                    left_offsets=self._left_offsets if len(self._left_offsets) == len(self._stations) else None,
                    right_offsets=self._right_offsets if len(self._right_offsets) == len(self._stations) else None,
                    water_levels_left=self._water_z_left if len(self._water_z_left) == len(self._stations) else None,
                    water_levels_right=self._water_z_right if len(self._water_z_right) == len(self._stations) else None,
                )
            self._status_label.setText(f"WSM GeoTIFF saved successfully: {Path(fn).name}")
            self.wsm_generated.emit(fn)
            QMessageBox.information(
                self,
                "WSM Generated",
                f"Water Surface Model saved successfully:\n{fn}\n\n"
                f"Resolution: 1.0 m\nDimensions: {georef['width']} x {georef['height']}\n"
                f"This surface is ready for Snell's Law refraction and river corridor cropping.",
            )
        except Exception as e:
            logger.exception("WSM export failed")
            QMessageBox.critical(self, "Export Error", f"Failed to export GeoTIFF: {e}")

    def _on_save_sections(self):
        if len(self._stations) == 0:
            QMessageBox.warning(self, "No Sections", "No cross-sections to save.")
            return

        default_fn = str(self._project_dir / "water_surface_profile.json")
        fn, _ = QFileDialog.getSaveFileName(
            self,
            "Save All Water Surface Profile Sections",
            default_fn,
            "JSON Profile Files (*.json *.wsp.json);;All Files (*)",
        )
        if not fn:
            return

        try:
            save_water_surface_sections(
                file_path=fn,
                stations=self._stations,
                water_levels=self._water_levels,
                locked_mask=self._locked_mask,
                water_levels_left=self._water_z_left,
                water_levels_right=self._water_z_right,
                left_offsets=self._left_offsets,
                right_offsets=self._right_offsets,
                corridor_width=self._corridor_width,
                section_spacing=self._section_spacing,
                bank_margin=self._embank_spin.value(),
                data_epsg=self._data_epsg,
                centerline=self._centerline,
            )
            self._status_label.setText(f"Saved {len(self._stations)} sections to {Path(fn).name}.")
            QMessageBox.information(
                self, "All Profiles Saved",
                f"All water surface profile cross-sections saved successfully:\n{fn}\n\n"
                f"Contains {len(self._stations)} cross-sections with water levels, anchors, tilt, and embankment offsets."
            )
        except Exception as e:
            logger.exception("Failed to save water surface profile")
            QMessageBox.critical(self, "Save Error", f"Could not save profile: {e}")

    def _on_load_sections(self):
        default_fn = str(self._project_dir / "water_surface_profile.json")
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "Load All Water Surface Profile Sections",
            default_fn,
            "JSON Profile Files (*.json *.wsp.json);;All Files (*)",
        )
        if not fn:
            return

        try:
            data = load_water_surface_sections(fn)

            # Restore centerline if present in profile file
            if data.get("centerline_vertices") is not None and len(data["centerline_vertices"]) >= 2:
                verts = data["centerline_vertices"]
                self._full_centerline = RiverCenterline(verts)
                self._centerline = self._full_centerline
                self._centerline_path_edit.setText(f"[Loaded Profile: {len(verts)} vertices, {self._centerline.total_length:.1f} m]")

            # Restore parameters
            self._corridor_width = data["corridor_width"]
            self._section_spacing = data["section_spacing"]
            self._width_spin.blockSignals(True)
            self._width_spin.setValue(self._corridor_width)
            self._width_spin.blockSignals(False)
            self._spacing_spin.blockSignals(True)
            self._spacing_spin.setValue(self._section_spacing)
            self._spacing_spin.blockSignals(False)
            self._embank_spin.blockSignals(True)
            self._embank_spin.setValue(data["bank_margin"])
            self._embank_spin.blockSignals(False)

            if data.get("data_epsg") and not self._data_epsg:
                self._data_epsg = data["data_epsg"]

            # Restore section arrays
            self._stations = data["stations"]
            self._water_levels = data["water_levels"]
            self._water_z_left = data["water_levels_left"]
            self._water_z_right = data["water_levels_right"]
            self._left_offsets = data["left_offsets"]
            self._right_offsets = data["right_offsets"]
            self._locked_mask = data["locked_mask"]
            self._cached_sections = [None] * len(self._stations)

            self._curr_idx = 0
            self._save_btn.setEnabled(True)
            self._export_btn.setEnabled(True)
            if hasattr(self, "_map_2d") and self._map_2d is not None:
                self._map_2d.set_data_epsg(self._data_epsg)
                self._map_2d.set_centerline(self._centerline)
                self._map_2d.set_sections(self._centerline, self._stations, self._locked_mask, self._corridor_width)
            self._update_current_view()
            self._status_label.setText(f"Loaded {len(self._stations)} sections from {Path(fn).name}.")
            QMessageBox.information(
                self, "All Profiles Loaded",
                f"Loaded {len(self._stations)} cross-sections from:\n{fn}\n\n"
                f"Corridor width: {self._corridor_width:.1f} m, Bank margin: {data['bank_margin']:.1f} m\n"
                f"Anchors locked: {int(np.sum(self._locked_mask))} of {len(self._stations)}."
            )
        except Exception as e:
            logger.exception("Failed to load water surface profile")
            QMessageBox.critical(self, "Load Error", f"Could not load profile: {e}")

