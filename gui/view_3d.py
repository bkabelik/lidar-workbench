"""
LiDAR Workbench — 3D Point Cloud View.

GPU-accelerated point cloud rendering via Open3D ``OffscreenRenderer``,
displayed through a custom ``_PreviewView`` QWidget.  Identical approach
to the preview dialog — no software QPainter per-point loops.

Colour modes:
    - ``"class"`` — by ASPRS classification code
    - ``"height"`` — rainbow ramp by elevation
    - ``"intensity"`` — greyscale by LiDAR intensity
    - ``"return_number"`` — coloured by return number
    - ``"flightline"`` — coloured by point_source_id / flight line
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QVBoxLayout,
    QWidget,
)

from ..config import ASPRS_CLASS_COLORS, FALLBACK_CLASS_COLOR

logger = logging.getLogger("lidar_workbench.gui.view_3d")

import os
if "__EGL_VENDOR_LIBRARY_DIRS" not in os.environ and "EGL_VENDOR_LIBRARY_DIRS" not in os.environ:
    for _egl_dir in ("/usr/lib/x86_64-linux-gnu/GL/glvnd/egl_vendor.d", "/usr/share/glvnd/egl_vendor.d"):
        if os.path.isdir(_egl_dir):
            os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = _egl_dir
            break

try:
    import open3d as o3d
    import open3d.visualization.rendering as o3d_render
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    o3d = None
    o3d_render = None


MAX_VIEW_3D_POINTS = 500_000  # Safe point limit for Filament OffscreenRenderer


# ── _PreviewView (shared with preview_dialog — keep in sync) ───────

class _PreviewView(QWidget):
    """QWidget that paints a stored QPixmap, with Google Earth style mouse/keyboard navigation."""

    def __init__(self, parent=None, orbit_callback=None, pan_callback=None,
                 click_callback=None, dblclick_callback=None,
                 zoom_callback=None, key_callback=None):
        super().__init__(parent)
        self._pixmap = None
        self._orbit_cb = orbit_callback
        self._pan_cb = pan_callback
        self._click_cb = click_callback
        self._dblclick_cb = dblclick_callback
        self._zoom_cb = zoom_callback
        self._key_cb = key_callback
        self._mouse_last = None
        self._mouse_button = None
        self._mouse_modifiers = Qt.NoModifier
        self._click_start = None  # for distinguishing click vs drag
        self._pick_mode = False
        self.setMinimumSize(160, 120)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setCursor(Qt.OpenHandCursor)

    def set_pick_mode(self, active: bool) -> None:
        self._pick_mode = active
        if self._mouse_button is None:
            self.setCursor(Qt.CrossCursor if active else Qt.OpenHandCursor)

    def set_pixmap(self, pm: QPixmap):
        self._pixmap = pm
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap is None or self._pixmap.isNull():
            return
        from PySide6.QtGui import QPainter
        from PySide6.QtCore import QRectF
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            src = QRectF(0, 0, self._pixmap.width(), self._pixmap.height())
            dst = QRectF(0, 0, self.width(), self.height())
            p.drawPixmap(dst, self._pixmap, src)
        finally:
            if p.isActive():
                p.end()

    def mousePressEvent(self, event):
        self.setFocus()
        self._mouse_last = (event.position().x(), event.position().y())
        self._mouse_button = event.button()
        self._mouse_modifiers = event.modifiers()
        self._click_start = self._mouse_last
        if event.button() == Qt.LeftButton and not (event.modifiers() & Qt.ShiftModifier):
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and (event.modifiers() & Qt.ShiftModifier)
        ):
            self.setCursor(Qt.SizeAllCursor)
            if self._orbit_cb:
                self._orbit_cb("orbit_start", self._mouse_last[0], self._mouse_last[1])
        elif event.button() == Qt.RightButton:
            self.setCursor(Qt.SizeVerCursor)

    def mouseMoveEvent(self, event):
        if self._mouse_last is None:
            return
        x, y = event.position().x(), event.position().y()
        dx = x - self._mouse_last[0]
        dy = y - self._mouse_last[1]
        self._mouse_last = (x, y)
        mods = event.modifiers()

        # Google Earth style controls:
        # - Left-Drag: Pan horizontally on ground plane (Ctrl+Left-Drag: screen-space pan)
        # - Shift+Left-Drag or Middle-Drag: Orbit / Tilt
        # - Right-Drag (vertical): Smooth continuous zoom
        if self._mouse_button == Qt.LeftButton:
            if mods & Qt.ShiftModifier:
                if self._orbit_cb:
                    self._orbit_cb("orbit", dx, dy)
            elif mods & Qt.ControlModifier:
                if self._pan_cb:
                    self._pan_cb("pan_screen", dx, dy)
            else:
                if self._pan_cb:
                    self._pan_cb("pan", dx, dy)
        elif self._mouse_button == Qt.MiddleButton:
            if self._orbit_cb:
                self._orbit_cb("orbit", dx, dy)
        elif self._mouse_button == Qt.RightButton:
            if self._zoom_cb:
                # Drag down = zoom in, drag up = zoom out (Google Earth Pro)
                self._zoom_cb(dy * 0.015, None, None)
            elif self._orbit_cb:
                self._orbit_cb("zoom", dy * 0.05, 0.0)

    def mouseReleaseEvent(self, event):
        if event.button() == self._mouse_button:
            # Distinguish click (small movement) from drag
            if (
                event.button() == Qt.LeftButton
                and self._click_start is not None
                and self._click_cb is not None
            ):
                ex, ey = event.position().x(), event.position().y()
                dist = ((ex - self._click_start[0])**2 + (ey - self._click_start[1])**2)**0.5
                if dist < 4:  # < 4 pixels = click, not drag
                    self._click_cb(ex, ey)
            if self._orbit_cb and (
                event.button() == Qt.MiddleButton
                or (event.button() == Qt.LeftButton and (self._mouse_modifiers & Qt.ShiftModifier))
            ):
                self._orbit_cb("orbit_end", 0.0, 0.0)
            self._mouse_last = None
            self._mouse_button = None
            self._mouse_modifiers = Qt.NoModifier
            self._click_start = None
            self.setCursor(Qt.CrossCursor if self._pick_mode else Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._dblclick_cb is not None:
            self._dblclick_cb(event.position().x(), event.position().y(), "in")
        elif event.button() == Qt.RightButton and self._dblclick_cb is not None:
            self._dblclick_cb(event.position().x(), event.position().y(), "out")

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        if self._zoom_cb is not None:
            self._zoom_cb(steps, event.position().x(), event.position().y())
        elif self._orbit_cb is not None:
            self._orbit_cb("zoom", steps, 0.0)

    def keyPressEvent(self, event):
        if self._key_cb is not None and self._key_cb(event.key()):
            event.accept()
            return
        super().keyPressEvent(event)


# ── Flightline palette (20 distinct colours) ───────────────────────

_FL_PALETTE = np.array([
    [0.90, 0.10, 0.10],  # red
    [0.10, 0.50, 0.90],  # blue
    [0.10, 0.80, 0.10],  # green
    [0.90, 0.60, 0.10],  # orange
    [0.70, 0.10, 0.90],  # purple
    [0.10, 0.80, 0.80],  # cyan
    [0.90, 0.10, 0.70],  # magenta
    [0.60, 0.60, 0.10],  # olive
    [0.90, 0.50, 0.50],  # salmon
    [0.20, 0.60, 0.20],  # forest
    [0.20, 0.20, 0.80],  # navy
    [0.80, 0.30, 0.10],  # rust
    [0.10, 0.70, 0.70],  # teal
    [0.70, 0.70, 0.10],  # gold
    [0.60, 0.10, 0.60],  # plum
    [0.10, 0.50, 0.50],  # dark cyan
    [0.80, 0.80, 0.10],  # yellow
    [0.50, 0.10, 0.50],  # indigo
    [0.10, 0.40, 0.10],  # dark green
    [0.50, 0.50, 0.50],  # grey
], dtype=np.float64)


# ── View3D ─────────────────────────────────────────────────────────

class View3D(QWidget):
    """GPU-accelerated 3D view using Open3D OffscreenRenderer."""

    COLOUR_MODES = ("class", "height", "intensity", "return_number", "flightline")

    # emitted when user clicks a point in the 3D view
    point_picked = Signal(int, float, float, float, int, int)
    # (index, x, y, z, classification, intensity)

    def __init__(self, parent=None, dedicated_renderer: bool = False):
        super().__init__(parent)
        self._dedicated_renderer = bool(dedicated_renderer)
        self._point_data = None
        self._colour_mode = "class"
        self._has_geometry = False

        # World offset: UTMs are large (394000, 5216000) — subtracting the
        # centroid before Open3D rendering avoids float32 precision issues.
        self._world_offset: Optional[np.ndarray] = None  # (3,) xyz offset

        # Open3D
        self._renderer = None   # OffscreenRenderer
        self._scene = None      # Open3DScene

        # Camera
        self._cam_center = np.array([0.0, 0.0, 0.0])
        self._cam_eye = np.array([0.0, -100.0, 50.0])
        self._cam_up = np.array([0.0, 0.0, 1.0])
        self._cam_fov = 45.0

        # Highlight overlay geometry name → colour
        self._highlight_geom: Optional[str] = None

        # Picked point marker
        self._picked_pt: Optional[np.ndarray] = None  # (3,) xyz
        self._picked_geom: Optional[str] = None

        # Focus/GCP marker (placed by focus_on_point, distinct from pick marker)
        self._marker_pt: Optional[np.ndarray] = None  # (3,) local xyz
        self._marker_cloud_pt: Optional[np.ndarray] = None  # (3,) local xyz of cloud surface
        self._marker_geom: Optional[str] = None

        # Point Info tool state (controlled externally)
        self._point_info_active: bool = False

        # Flightline visibility: None = all visible
        self._hidden_flightlines: set = set()

        # Class visibility: None = all visible (bool array indexed by class code)
        self._class_visibility: Optional[np.ndarray] = None
        self._subsample_step: int = 1
        self._persistent_pcd = None
        self._persistent_pts_count: int = 0
        self._class_lut = np.array(
            [ASPRS_CLASS_COLORS.get(i, FALLBACK_CLASS_COLOR) for i in range(256)],
            dtype=np.float64,
        )

        # Coalesce high-frequency mouseMove/wheel events to <= 60 Hz (huge Windows speedup)
        from PySide6.QtCore import QTimer
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(self._render)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._view = _PreviewView(
            self,
            orbit_callback=self._on_orbit,
            pan_callback=self._on_pan,
            click_callback=self._on_click,
            dblclick_callback=self._on_dblclick,
            zoom_callback=self._on_zoom,
            key_callback=self._on_key,
        )
        self._view.setToolTip(
            "3D Navigation (Google Earth style):\n"
            "• Left-Drag: Pan across terrain (Ctrl+Left-Drag: vertical pan)\n"
            "• Middle-Drag or Shift+Left-Drag: Tilt / Orbit\n"
            "• Scroll Wheel: Zoom toward cursor\n"
            "• Right-Drag Up/Down: Smooth zoom\n"
            "• Double-Click Left/Right: Zoom in/out\n"
            "• Keys: N = North up, R = Reset view, Arrows = Pan"
        )
        layout.addWidget(self._view, 1)

        if HAS_OPEN3D:
            self._init_renderer()
        # Don't connect destroyed → _cleanup_renderer here.
        # Open3D's C++ destructor can crash during Python shutdown
        # when Filament resources are already freed by other destructors.
        # Cleanup is done explicitly via MultiViewWidget.cleanup().

    def _cleanup_renderer(self):
        """Safely release geometries (and close renderer if dedicated to this widget)."""
        self._safe_clear_scene()
        self._picked_geom = None
        self._highlight_geom = None
        self._marker_geom = None
        if self._dedicated_renderer and self._renderer is not None and hasattr(self._renderer, "close"):
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._scene = None

    # ── public API ─────────────────────────────────────────────────

    def load_point_cloud(
        self, xs, ys, zs,
        classifications=None, intensities=None, return_numbers=None,
        point_source_ids=None,
    ):
        n = len(xs)
        if n == 0:
            return

        # Subsample for GPU budget (capped at MAX_VIEW_3D_POINTS for Filament buffer safety)
        step = 1
        if n > MAX_VIEW_3D_POINTS:
            step = int(math.ceil(n / MAX_VIEW_3D_POINTS))
            xs = xs[::step]
            ys = ys[::step]
            zs = zs[::step]
            if classifications is not None:
                classifications = classifications[::step]
            if intensities is not None:
                intensities = intensities[::step]
            if return_numbers is not None:
                return_numbers = return_numbers[::step]
            if point_source_ids is not None:
                point_source_ids = point_source_ids[::step]
        self._subsample_step = step

        self._point_data = {
            "x": xs, "y": ys, "z": zs,
            "classification": classifications,
            "intensity": intensities,
            "return_number": return_numbers,
            "point_source_id": point_source_ids,
        }
        self._has_geometry = True
        self._hidden_flightlines.clear()

        # Center large UTM coordinates for GPU float32 precision
        self._world_offset = np.array([float(xs.mean()), float(ys.mean()), float(zs.mean())])
        xs_local = xs - self._world_offset[0]
        ys_local = ys - self._world_offset[1]
        zs_local = zs - self._world_offset[2]
        self._point_data["x"] = xs_local
        self._point_data["y"] = ys_local
        self._point_data["z"] = zs_local

        self._fit_camera(xs_local, ys_local, zs_local)
        self._rebuild_scene()

    def update_point_classifications(self, classifications: np.ndarray) -> None:
        """
        Fast in-memory update of point classifications in 3D viewer without camera refit.
        """
        if self._point_data is None or "x" not in self._point_data:
            return
        n = len(self._point_data["x"])
        step = getattr(self, "_subsample_step", 1)
        if step > 1 and len(classifications) > n:
            sub = classifications[::step][:n]
            self._point_data["classification"] = sub.copy()
        elif len(classifications) >= n:
            self._point_data["classification"] = classifications[:n].copy()
        elif len(classifications) == len(self._point_data.get("classification", [])):
            self._point_data["classification"] = classifications.copy()

        # Fast path: in-place color update on persistent Open3D PointCloud when all points visible
        if (
            self._persistent_pcd is not None
            and self._persistent_pts_count == n
            and not self._hidden_flightlines
            and (self._class_visibility is None or bool(self._class_visibility.all()))
            and hasattr(self._renderer, "_vis")
        ):
            try:
                colors = self._compute_colours(self._point_data)
                self._persistent_pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
                self._renderer._vis.update_geometry(self._persistent_pcd)
                self._schedule_render()
                return
            except Exception:
                pass
        self._rebuild_scene()

    def load_point_cloud_colored(self, xs, ys, zs, colors):
        n = len(xs)
        if n == 0:
            return
        if not isinstance(colors, np.ndarray):
            colors = np.asarray(colors, dtype=np.float64)
        if n > MAX_VIEW_3D_POINTS:
            step = int(math.ceil(n / MAX_VIEW_3D_POINTS))
            xs = xs[::step]
            ys = ys[::step]
            zs = zs[::step]
            colors = colors[::step]
        self._point_data = {
            "x": xs, "y": ys, "z": zs,
            "classification": None, "intensity": None,
            "return_number": None, "point_source_id": None,
        }
        self._colour_mode = "_custom"
        self._has_geometry = True
        self._hidden_flightlines.clear()

        # Center for GPU float32 precision
        self._world_offset = np.array([float(xs.mean()), float(ys.mean()), float(zs.mean())])
        xs_local = xs - self._world_offset[0]
        ys_local = ys - self._world_offset[1]
        zs_local = zs - self._world_offset[2]
        self._point_data["x"] = xs_local
        self._point_data["y"] = ys_local
        self._point_data["z"] = zs_local

        self._fit_camera(xs_local, ys_local, zs_local)
        self._build_and_render(xs_local, ys_local, zs_local, np.asarray(colors, dtype=np.float64))

    def focus_on_point(self, world_x: float, world_y: float, world_z: float,
                       cloud_z: Optional[float] = None, label: str = "") -> None:
        """
        Centre the camera on a world-space point and mark it with a precision target.

        If cloud_z is provided, also marks the corresponding LiDAR cloud surface point
        and connects them with a vertical error needle indicating the delta-Z discrepancy.
        The point is converted to the local (offset) frame of the currently
        loaded cloud, so it must be called after the cloud containing the
        point has been loaded. A no-op when no scene/geometry is present.
        """
        if self._point_data is None or self._scene is None:
            return
        if self._world_offset is not None:
            local = np.array([
                world_x - self._world_offset[0],
                world_y - self._world_offset[1],
                world_z - self._world_offset[2],
            ])
            cloud_local = np.array([
                world_x - self._world_offset[0],
                world_y - self._world_offset[1],
                cloud_z - self._world_offset[2],
            ]) if cloud_z is not None else None
        else:
            local = np.array([world_x, world_y, world_z])
            cloud_local = np.array([world_x, world_y, cloud_z]) if cloud_z is not None else None

        # Guard against wildly out-of-bounds coordinates (e.g. wrong CRS / swapped coordinates)
        bounds = self.world_bounds()
        if bounds is not None:
            min_x, min_y, _min_z, max_x, max_y, _max_z = bounds
            span = max(max_x - min_x, max_y - min_y, 100.0)
            margin = max(500.0, span * 2.0)
            if not (min_x - margin <= world_x <= max_x + margin and
                    min_y - margin <= world_y <= max_y + margin):
                logger.warning(
                    "focus_on_point: point (%.2f, %.2f) is far outside loaded cloud bounds [%.2f..%.2f, %.2f..%.2f]",
                    world_x, world_y, min_x, max_x, min_y, max_y,
                )
                return

        # Move the orbit centre onto the point (or midpoint between GCP and surface)
        self._cam_center = local if cloud_local is None else (local + cloud_local) / 2.0

        # Keep current viewing angle, but adjust distance for close inspection (5 - 16m)
        offset = self._cam_eye - self._cam_center
        dist = float(np.linalg.norm(offset))
        if dist > 1e-3:
            dir_vec = offset / dist
        else:
            dir_vec = np.array([0.0, -1.0, 0.7])
            dir_vec /= np.linalg.norm(dir_vec)

        inspect_dist = min(dist, 16.0)
        inspect_dist = max(inspect_dist, 5.0)
        self._cam_eye = self._cam_center + dir_vec * inspect_dist

        self._marker_pt = local
        self._marker_cloud_pt = cloud_local
        self._show_focus_marker()
        self._render()

    def set_colour_mode(self, mode: str):
        if mode not in self.COLOUR_MODES and mode != "_custom":
            return
        self._colour_mode = mode
        if self._point_data is not None:
            self._rebuild_scene()

    def highlight_points(self, indices, colour=(1.0, 0.2, 0.2)):
        """Add a highlighted overlay on top of the main point cloud."""
        if self._point_data is None or self._scene is None:
            return
        # Remove previous highlight
        if self._highlight_geom is not None:
            self._scene.remove_geometry(self._highlight_geom)
            self._highlight_geom = None
        if len(indices) == 0:
            self._render()
            return
        d = self._point_data
        mask = np.zeros(len(d["x"]), dtype=bool)
        mask[indices] = True
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.column_stack((
            d["x"][mask], d["y"][mask], d["z"][mask]
        )))
        c = np.tile(np.array(colour, dtype=np.float64), (mask.sum(), 1))
        pcd.colors = o3d.utility.Vector3dVector(c)
        mat = o3d_render.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 4.0
        self._highlight_geom = "_highlight"
        self._scene.add_geometry(self._highlight_geom, pcd, mat)
        self._render()

    def toggle_flightline(self, flightline: int, visible: bool) -> None:
        """Show or hide a flightline in the 3D view."""
        if not visible:
            self._hidden_flightlines.add(flightline)
        else:
            self._hidden_flightlines.discard(flightline)
        if self._point_data is not None:
            self._rebuild_scene()

    def set_all_flightlines_visible(self) -> None:
        """Show all flightlines."""
        self._hidden_flightlines.clear()
        if self._point_data is not None:
            self._rebuild_scene()

    def set_class_visibility(self, visibility: np.ndarray) -> None:
        """Set which ASPRS classes are visible (bool array indexed by class code).
        Triggers an immediate scene rebuild."""
        vis_copy = np.array(visibility, dtype=bool, copy=True)
        if self._class_visibility is not None and np.array_equal(self._class_visibility, vis_copy):
            return
        self._class_visibility = vis_copy
        if self._point_data is not None:
            self._rebuild_scene()

    @property
    def flightlines(self) -> list[int]:
        """Return sorted list of flightline numbers in the current data."""
        d = self._point_data
        if d is None or d.get("point_source_id") is None:
            return []
        ids = np.unique(d["point_source_id"])
        return sorted(int(x) for x in ids if x > 0)

    @property
    def point_info_active(self) -> bool:
        """Whether the Point Info tool is active."""
        return self._point_info_active

    @point_info_active.setter
    def point_info_active(self, value: bool) -> None:
        """Enable/disable Point Info tool. When disabled, clears the pick marker."""
        self._point_info_active = value
        self._view.set_pick_mode(bool(value))
        if not value:
            # Clear pick marker when tool is deactivated
            self._picked_pt = None
            if self._scene is not None and self._picked_geom is not None:
                self._scene.remove_geometry(self._picked_geom)
                self._picked_geom = None
            self._render()

    def clear(self):
        self._point_data = None
        self._has_geometry = False
        self._hidden_flightlines.clear()
        self._picked_pt = None
        self._picked_geom = None
        self._highlight_geom = None
        self._marker_pt = None
        self._marker_cloud_pt = None
        self._marker_geom = None
        self._world_offset = None
        self._safe_clear_scene()
        self._view.set_pixmap(QPixmap())
        self._view.update()

    @property
    def has_geometry(self) -> bool:
        return self._has_geometry

    def world_bounds(self) -> Optional[Tuple[float, float, float, float, float, float]]:
        """Return ``(min_x, min_y, min_z, max_x, max_y, max_z)`` in world
        coordinates, or ``None`` when no point cloud is loaded."""
        if self._point_data is None or self._world_offset is None:
            return None
        d = self._point_data
        ox, oy, oz = self._world_offset
        return (
            float(d["x"].min()) + ox,
            float(d["y"].min()) + oy,
            float(d["z"].min()) + oz,
            float(d["x"].max()) + ox,
            float(d["y"].max()) + oy,
            float(d["z"].max()) + oz,
        )

    def contains_world_xy(self, world_x: float, world_y: float,
                          margin: float = 0.0) -> bool:
        """Whether ``(world_x, world_y)`` lies inside the loaded cloud's
        horizontal bounds (optionally expanded by *margin* metres)."""
        b = self.world_bounds()
        if b is None:
            return False
        min_x, min_y, _min_z, max_x, max_y, _max_z = b
        return (min_x - margin) <= world_x <= (max_x + margin) and \
               (min_y - margin) <= world_y <= (max_y + margin)

    # ── internals ──────────────────────────────────────────────────

    def _safe_clear_scene(self) -> None:
        """Safely clear geometries from the Open3D scene without destroying engine state."""
        if self._scene is None:
            return
        names = ["_points", "_highlight", "_picked_marker", "_focus_marker"]
        names.extend(list(getattr(self, "_product_geoms", [])))
        for name in names:
            try:
                if self._scene.has_geometry(name):
                    self._scene.remove_geometry(name)
            except Exception:
                pass
        if hasattr(self, "_product_geoms"):
            self._product_geoms.clear()

    def remove_overlay(self, name: str) -> None:
        """Remove a single named 3D product overlay without affecting other overlays or point cloud."""
        if self._scene is None:
            return
        gname = name if str(name).startswith("_prod_") else f"_prod_{name}"
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)
        except Exception:
            pass
        if hasattr(self, "_product_geoms") and gname in self._product_geoms:
            self._product_geoms.remove(gname)
        if hasattr(self, "_tree_lod_sources"):
            raw_name = str(name)[6:] if str(name).startswith("_prod_") else str(name)
            self._tree_lod_sources.pop(raw_name, None)
        self._render()

    def clear_product_overlays(self) -> None:
        """Remove all 3D product overlays (breaklines, contours, powerlines, LOD meshes)."""
        if self._scene is None:
            return
        for name in list(getattr(self, "_product_geoms", [])):
            try:
                if self._scene.has_geometry(name):
                    self._scene.remove_geometry(name)
            except Exception:
                pass
        self._product_geoms = []
        if hasattr(self, "_tree_lod_sources"):
            self._tree_lod_sources.clear()
        self._render()

    def add_overlay_polylines(self, name: str, polylines: list, color=(1.0, 0.85, 0.1)) -> bool:
        """Overlay 3D world-coordinate polylines (contours, breaklines, powerlines) onto the 3D view."""
        if self._scene is None or not HAS_OPEN3D or not polylines:
            return False
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)
        except Exception:
            pass

        raw_arrays = []
        for pl in polylines:
            arr = np.asarray(pl, dtype=np.float64)
            if arr.ndim == 2 and len(arr) >= 2 and arr.shape[1] >= 3:
                raw_arrays.append(arr[:, :3])
        if not raw_arrays:
            return False

        all_world = np.vstack(raw_arrays)
        auto_fit = False
        if self._world_offset is None:
            self._world_offset = np.array([
                float(all_world[:, 0].mean()),
                float(all_world[:, 1].mean()),
                float(all_world[:, 2].mean()),
            ])
            auto_fit = True

        offset = self._world_offset
        pts_all = []
        lines_all = []
        idx = 0
        for arr in raw_arrays:
            local = arr - offset
            pts_all.append(local)
            for k in range(len(local) - 1):
                lines_all.append([idx + k, idx + k + 1])
            idx += len(local)
        if not pts_all or not lines_all:
            return False

        stacked_local = np.vstack(pts_all)
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(stacked_local)
        ls.lines = o3d.utility.Vector2iVector(np.asarray(lines_all, dtype=np.int32))
        ls.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, dtype=np.float64), (len(lines_all), 1)))
        mat = o3d_render.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = 2.0
        self._scene.add_geometry(gname, ls, mat)
        if gname not in self._product_geoms:
            self._product_geoms.append(gname)
        if auto_fit:
            self._fit_camera(stacked_local[:, 0], stacked_local[:, 1], stacked_local[:, 2])
        self._render()
        return True

    @staticmethod
    def _load_glb_tree_template(path) -> Optional[tuple]:
        """
        Pure-Python GLB (glTF 2.0 binary) loader for artist-sculpted CC0 tree models.
        Applies full node transform hierarchy, converts glTF Y-up -> LiDAR Z-up,
        extracts per-primitive PBR baseColorFactor (sRGB) + foliage mask, and normalizes
        to height=1.0, crown_radius=1.0, base at z=0.0.
        """
        import json
        import struct
        from pathlib import Path

        p = Path(path)
        if not p.is_file():
            return None
        raw = p.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            return None

        off = 12
        jlen, _ = struct.unpack_from("<II", raw, off); off += 8
        gltf = json.loads(raw[off:off + jlen].decode("utf-8")); off += jlen
        blen, _ = struct.unpack_from("<II", raw, off); off += 8
        bin_buf = raw[off:off + blen]

        comp_dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        type_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

        def _read_acc(ai: int):
            acc = gltf["accessors"][ai]
            bv = gltf["bufferViews"][acc["bufferView"]]
            dt = comp_dt[acc["componentType"]]
            nc = type_n[acc["type"]]
            start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            arr = np.frombuffer(bin_buf, dtype=dt, count=acc["count"] * nc, offset=start)
            return arr.reshape((acc["count"], nc)) if nc > 1 else arr

        def _node_mat(node: dict) -> np.ndarray:
            if "matrix" in node:
                return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
            T = np.eye(4); R = np.eye(4); S = np.eye(4)
            if "translation" in node:
                T[:3, 3] = node["translation"]
            if "rotation" in node:
                x, y, z, w = node["rotation"]
                R = np.array([
                    [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w),     0.0],
                    [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w),     0.0],
                    [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y), 0.0],
                    [0.0,               0.0,               0.0,               1.0],
                ], dtype=np.float64)
            if "scale" in node:
                S[0, 0], S[1, 1], S[2, 2] = node["scale"]
            return T @ R @ S

        nodes = gltf.get("nodes", [])
        mats = gltf.get("materials", [])
        v_all, t_all, c_all, f_all = [], [], [], []
        v_off = 0

        def _visit(ni: int, parent_m: np.ndarray):
            nonlocal v_off
            node = nodes[ni]
            m_world = parent_m @ _node_mat(node)
            if "mesh" in node:
                mesh = gltf["meshes"][node["mesh"]]
                for prim in mesh.get("primitives", []):
                    pos = _read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
                    pos_h = np.hstack((pos, np.ones((len(pos), 1)))) @ m_world.T
                    # glTF Y-up -> LiDAR Z-up: (x, -z, y)
                    pos_z = np.column_stack((pos_h[:, 0], -pos_h[:, 2], pos_h[:, 1]))
                    if "indices" in prim:
                        idx = _read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3)
                    else:
                        idx = np.arange(len(pos), dtype=np.int32).reshape(-1, 3)
                    mi = prim.get("material", -1)
                    col = [0.24, 0.52, 0.20]
                    mname = ""
                    if 0 <= mi < len(mats):
                        mat = mats[mi]
                        mname = mat.get("name", "").lower()
                        bcf = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor")
                        if bcf:
                            col = [min(1.0, max(0.0, float(c) ** (1.0 / 2.2))) for c in bcf[:3]]
                    is_fol = (col[1] > col[0] * 1.05) or any(
                        w in mname for w in ("leaf", "leaves", "foliage", "green", "pine", "bush")
                    )
                    v_all.append(pos_z)
                    t_all.append(idx + v_off)
                    c_all.append(np.tile(col, (len(pos_z), 1)))
                    f_all.append(np.full(len(pos_z), is_fol, dtype=bool))
                    v_off += len(pos_z)
            for ch in node.get("children", []):
                _visit(ch, m_world)

        scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)]
        for root_n in scene.get("nodes", range(len(nodes))):
            _visit(root_n, np.eye(4))

        if not v_all:
            return None
        verts = np.vstack(v_all)
        tris = np.vstack(t_all)
        cols = np.vstack(c_all)
        fol = np.concatenate(f_all)
        zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
        h = max(zmax - zmin, 1e-4)
        verts[:, 2] = (verts[:, 2] - zmin) / h
        r_max = max(float(np.percentile(np.hypot(verts[:, 0], verts[:, 1]), 98)), 1e-4)
        verts[:, 0] /= r_max
        verts[:, 1] /= r_max

        # Decimate high-poly GLB (2k-3k tris) once at load time to ~420 tris so 350 LOD0 trees
        # stay under 150k tris total (60 FPS smooth orbit/zoom, identical silhouette)
        if HAS_OPEN3D and len(tris) > 450:
            try:
                m_tmp = o3d.geometry.TriangleMesh()
                m_tmp.vertices = o3d.utility.Vector3dVector(verts)
                m_tmp.triangles = o3d.utility.Vector3iVector(tris)
                m_tmp.vertex_colors = o3d.utility.Vector3dVector(cols)
                m_dec = m_tmp.simplify_quadric_decimation(target_number_of_triangles=420)
                if m_dec.has_vertices() and m_dec.has_triangles():
                    verts = np.asarray(m_dec.vertices, dtype=np.float64)
                    tris = np.asarray(m_dec.triangles, dtype=np.int32)
                    cols = np.asarray(m_dec.vertex_colors, dtype=np.float64)
                    fol = (cols[:, 1] > cols[:, 0] * 1.05) & (verts[:, 2] > 0.12)
            except Exception:
                pass

        # Pre-compute unit vertex normals ONCE per template so LOD rebuilds never stall on compute_vertex_normals()
        norms = None
        if HAS_OPEN3D:
            m_n = o3d.geometry.TriangleMesh()
            m_n.vertices = o3d.utility.Vector3dVector(verts)
            m_n.triangles = o3d.utility.Vector3iVector(tris)
            m_n.compute_vertex_normals()
            norms = np.asarray(m_n.vertex_normals, dtype=np.float64)
        return (verts, tris, cols, fol, norms)

    @staticmethod
    def _get_tree_templates() -> dict:
        """
        Load & cache 5 artist-sculpted CC0 Quaternius 3D tree GLB models from assets/trees/
        (falling back to procedural models only if GLB files are missing):
          0 = conifer_1.glb   (Pine / Alpine Spruce 1)
          1 = conifer_2.glb   (Pine / Alpine Spruce 2)
          2 = deciduous_1.glb (Broadleaf Oak / Beech)
          3 = deciduous_2.glb (European Silver Birch)
          4 = shrub_1.glb     (Woodland Shrub)
        """
        cached = getattr(View3D, "_tree_templates_cache_glb", None)
        if cached is not None:
            return cached

        import sys
        from pathlib import Path

        candidates = [
            Path(__file__).resolve().parent.parent / "assets" / "trees",
            Path(getattr(sys, "_MEIPASS", "")) / "assets" / "trees",
        ]
        glb_files = {
            0: "conifer_1.glb",
            1: "conifer_2.glb",
            2: "deciduous_1.glb",
            3: "deciduous_2.glb",
            4: "shrub_1.glb",
        }
        loaded = {}
        for base_dir in candidates:
            if base_dir.is_dir():
                for k, fname in glb_files.items():
                    if k not in loaded:
                        try:
                            t = View3D._load_glb_tree_template(base_dir / fname)
                            if t is not None:
                                loaded[k] = t
                        except Exception as exc:
                            logger.warning("Failed loading tree GLB %s: %s", fname, exc)
        if len(loaded) == 5:
            View3D._tree_templates_cache_glb = loaded
            return loaded

        # Fallback to procedural templates if any GLB is missing
        cached = getattr(View3D, "_tree_templates_cache_v2", None)
        if cached is not None:
            return cached

        def _append_part(v_list, t_list, c_list, f_list, v, t, c, is_fol: bool):
            off = sum(len(a) for a in v_list)
            v_list.append(v)
            t_list.append(t + off)
            c_list.append(c)
            f_list.append(np.full(len(v), is_fol, dtype=bool))

        def _make_tube(p0, p1, r0, r1, n_seg, col0, col1):
            p0 = np.asarray(p0, dtype=np.float64)
            p1 = np.asarray(p1, dtype=np.float64)
            axis = p1 - p0
            L = float(np.linalg.norm(axis))
            if L < 1e-6:
                axis = np.array([0.0, 0.0, 1.0])
            else:
                axis /= L
            ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u = np.cross(axis, ref); u /= np.linalg.norm(u)
            w = np.cross(axis, u)
            ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
            ring = np.cos(ang)[:, None] * u[None, :] + np.sin(ang)[:, None] * w[None, :]
            v = np.vstack((p0[None, :] + r0 * ring, p1[None, :] + r1 * ring))
            tris = []
            for i in range(n_seg):
                j = (i + 1) % n_seg
                tris.append([i, j, n_seg + j])
                tris.append([i, n_seg + j, n_seg + i])
            c = np.vstack((
                np.tile(np.asarray(col0, dtype=np.float64), (n_seg, 1)),
                np.tile(np.asarray(col1, dtype=np.float64), (n_seg, 1)),
            ))
            return v, np.asarray(tris, dtype=np.int32), c

        def _make_bough_spray(z_attach: float, azimuth: float, length: float, width: float,
                              droop: float, thickness: float, col_base, col_tip):
            """
            Sculpted 3D feathered conifer bough (10 verts, 12 tris) radiating from the trunk:
            arched upper needle ridge, fanned side fronds, tapered drooping tip, dark underside.
            """
            ca, sa = math.cos(azimuth), math.sin(azimuth)
            # Local coords along bough: s (outward), t (lateral), u (vertical)
            # 0: trunk attach top, 1: mid-left, 2: mid-ridge, 3: mid-right, 4: outer-left,
            # 5: outer-ridge, 6: outer-right, 7: drooping tip, 8: mid-underside, 9: outer-underside
            pts_loc = np.array([
                [0.03,           0.0,            0.015 * thickness],
                [0.36 * length, -0.46 * width,  -0.25 * droop],
                [0.38 * length,  0.0,            0.55 * thickness - 0.15 * droop],
                [0.36 * length,  0.46 * width,  -0.25 * droop],
                [0.72 * length, -0.34 * width,  -0.70 * droop],
                [0.74 * length,  0.0,            0.35 * thickness - 0.55 * droop],
                [0.72 * length,  0.34 * width,  -0.70 * droop],
                [1.00 * length,  0.0,           -1.00 * droop + 0.012],  # slight upturned tip
                [0.42 * length,  0.0,           -0.45 * thickness - 0.30 * droop],
                [0.74 * length,  0.0,           -0.30 * thickness - 0.72 * droop],
            ], dtype=np.float64)
            vx = pts_loc[:, 0] * ca - pts_loc[:, 1] * sa
            vy = pts_loc[:, 0] * sa + pts_loc[:, 1] * ca
            vz = z_attach + pts_loc[:, 2]
            v = np.column_stack((vx, vy, vz))
            tris = np.array([
                # Upper sunlit needle fan
                [0, 1, 2], [0, 2, 3],
                [1, 4, 5], [1, 5, 2],
                [2, 5, 6], [2, 6, 3],
                [4, 7, 5], [5, 7, 6],
                # Shaded underside volume
                [1, 8, 4], [3, 6, 8],
                [4, 9, 7], [6, 7, 9],
            ], dtype=np.int32)
            cb = np.asarray(col_base, dtype=np.float64)
            ct = np.asarray(col_tip, dtype=np.float64)
            c = np.array([
                cb * 0.75, cb * 0.90, ct * 0.96, cb * 0.90,
                ct * 0.98, ct * 1.08, ct * 0.98, ct * 1.15,
                cb * 0.58, cb * 0.62,
            ], dtype=np.float64)
            return v, tris, np.clip(c, 0.0, 1.0)

        def _make_leaf_tuft(center, radii, base_col, seed: float, ao_bias: float = 0.0):
            """
            Compact irregular 3D broadleaf foliage tuft (14 verts, 24 tris — perturbed octa-dome)
            with strong leafy micro-irregularity and interior-to-exterior AO shading.
            """
            cx, cy, cz = center
            rx, ry, rz = radii
            # 2-ring x 6-sector dome (14 verts, 24 tris) — crisp, organic, non-blobby
            n_lon = 6
            verts = [[0.0, 0.0, -0.85]]
            for il, phi in enumerate([-0.38, 0.42]):
                cp, sp = math.cos(phi), math.sin(phi)
                for io in range(n_lon):
                    th = 2.0 * math.pi * (io / n_lon) + 0.52 * il
                    verts.append([cp * math.cos(th), cp * math.sin(th), sp])
            verts.append([0.0, 0.0, 1.0])
            v = np.asarray(verts, dtype=np.float64)

            # Pronounced organic jaggedness so clusters read as leafy foliage, not spheres
            jit = (
                1.0
                + 0.20 * np.sin(v[:, 0] * 5.7 + seed * 2.1) * np.cos(v[:, 1] * 5.3 - seed * 1.3)
                + 0.14 * np.cos(v[:, 2] * 6.1 + v[:, 0] * 3.9 + seed * 3.7)
            )
            v_scaled = np.column_stack((
                cx + v[:, 0] * rx * jit,
                cy + v[:, 1] * ry * jit,
                cz + v[:, 2] * rz * jit,
            ))

            tris = []
            for io in range(n_lon):
                j = (io + 1) % n_lon
                tris.append([0, 1 + j, 1 + io])
                tris.append([1 + io, 1 + j, 1 + n_lon + j])
                tris.append([1 + io, 1 + n_lon + j, 1 + n_lon + io])
                tris.append([1 + n_lon + io, 1 + n_lon + j, 13])

            # Ambient occlusion: dark interior underside, vibrant sunlit outer/upper leaf tips
            sun = 0.5 * (v[:, 2] + 1.0)
            radial_out = np.hypot(v_scaled[:, 0], v_scaled[:, 1])
            shade = np.clip(0.64 + 0.44 * sun + 0.12 * radial_out + ao_bias, 0.52, 1.22)
            bc = np.asarray(base_col, dtype=np.float64)
            # Subtle per-vertex warm leaf highlight on top
            c = np.clip(bc[None, :] * shade[:, None], 0.0, 1.0)
            c[:, 0] = np.clip(c[:, 0] + 0.03 * np.maximum(0.0, v[:, 2]), 0.0, 1.0)
            c[:, 1] = np.clip(c[:, 1] + 0.04 * np.maximum(0.0, v[:, 2]), 0.0, 1.0)
            return v_scaled, np.asarray(tris, dtype=np.int32), c

        def _make_conifer_trunk(r_root: float, r_mid: float, r_top: float, z_top: float, n_seg: int, col_bot, col_top):
            """Single seamless 3-ring tapered trunk (no horizontal normal seam)."""
            ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
            ca, sa = np.cos(ang), np.sin(ang)
            rings = [(0.0, r_root, col_bot), (0.09, r_mid, col_top), (z_top, r_top, col_bot)]
            v_l, c_l = [], []
            for zr, rr, cr in rings:
                v_l.append(np.column_stack((rr * ca, rr * sa, np.full(n_seg, zr))))
                c_l.append(np.tile(np.asarray(cr, dtype=np.float64), (n_seg, 1)))
            tris = []
            for r_i in range(len(rings) - 1):
                o0, o1 = r_i * n_seg, (r_i + 1) * n_seg
                for i in range(n_seg):
                    j = (i + 1) % n_seg
                    tris.append([o0 + i, o0 + j, o1 + j])
                    tris.append([o0 + i, o1 + j, o1 + i])
            return np.vstack(v_l), np.asarray(tris, dtype=np.int32), np.vstack(c_l)

        def _build_conifer_variant(n_boughs: int, droop_scale: float, width_scale: float,
                                   base_col, tip_col, twist_offset: float):
            cv, ct, cc, cf = [], [], [], []
            bark_dark = [0.27, 0.17, 0.09]
            bark_mid = [0.36, 0.23, 0.13]
            v, t, c = _make_conifer_trunk(0.14, 0.09, 0.012, 0.94, 7, bark_dark, bark_mid)
            _append_part(cv, ct, cc, cf, v, t, c, False)

            golden_angle = 2.39996323  # 137.508 deg phyllotaxis
            for i in range(n_boughs):
                frac = i / max(1, n_boughs - 1)  # 0 at bottom -> 1 near spire
                z_att = 0.14 + 0.80 * frac + 0.010 * math.sin(i * 2.7)
                # Lush alpine spruce envelope: full lower & mid crown, smooth taper to top
                env = math.pow(max(0.06, 1.0 - 0.92 * frac), 0.72) * (0.90 + 0.18 * math.sin(min(1.0, frac * 3.5) * math.pi * 0.5))
                blen = max(0.16, env * (1.02 + 0.12 * math.sin(i * 3.9 + twist_offset)))
                bwid = blen * (0.76 * width_scale)
                bdroop = (0.045 + 0.095 * (1.0 - frac)) * droop_scale
                bthick = 0.048 + 0.045 * (1.0 - frac)
                az = i * golden_angle + twist_offset + 0.15 * math.sin(i * 1.7)
                h_lit = 0.78 + 0.36 * frac
                v, t, c = _make_bough_spray(
                    z_att, az, blen, bwid, bdroop, bthick,
                    np.asarray(base_col) * h_lit, np.asarray(tip_col) * h_lit,
                )
                _append_part(cv, ct, cc, cf, v, t, c, True)

            # Lush leader spire at top (z = 0.88 -> 1.00)
            for k in range(4):
                az = k * (0.5 * math.pi) + twist_offset
                v, t, c = _make_bough_spray(
                    0.89 + 0.022 * k, az, 0.20 - 0.035 * k, 0.14, -0.02, 0.04,
                    np.asarray(base_col) * 1.05, np.asarray(tip_col) * 1.15,
                )
                _append_part(cv, ct, cc, cf, v, t, c, True)
            v, t, c = _make_tube([0, 0, 0.88], [0, 0, 1.00], 0.065, 0.006, 5, tip_col, np.clip(np.asarray(tip_col) * 1.18, 0, 1))
            _append_part(cv, ct, cc, cf, v, t, c, True)
            return (np.vstack(cv), np.vstack(ct), np.vstack(cc), np.concatenate(cf))

        def _build_deciduous_variant(broad: bool, seed_off: float):
            dv, dt, dc, df = [], [], [], []
            hb_dark = [0.33, 0.25, 0.17]
            hb_mid = [0.44, 0.34, 0.23]
            # Seamless flared trunk (no horizontal seam)
            lean_x = 0.03 if broad else -0.02
            lean_y = -0.02 if broad else 0.025
            fork_z = 0.30 if broad else 0.36
            v, t, c = _make_conifer_trunk(0.16 if broad else 0.13, 0.10, 0.075, fork_z, 7, hb_dark, hb_mid)
            v[:, 0] += lean_x * (v[:, 2] / max(fork_z, 0.1))
            v[:, 1] += lean_y * (v[:, 2] / max(fork_z, 0.1))
            _append_part(dv, dt, dc, df, v, t, c, False)

            # Primary limbs + secondary twigs + fuller organic leaf tufts filling down to mid-crown
            if broad:
                limbs = [
                    ([0.48,  0.18, 0.54], [0.76,  0.30, 0.66], [0.62, -0.08, 0.62]),
                    ([-0.44, 0.28, 0.56], [-0.74, 0.40, 0.68], [-0.50, 0.58, 0.66]),
                    ([-0.18,-0.48, 0.52], [-0.36,-0.74, 0.64], [0.08, -0.68, 0.62]),
                    ([0.30, -0.36, 0.58], [0.54, -0.56, 0.72], [0.24, -0.26, 0.80]),
                    ([0.04,  0.08, 0.70], [-0.18, 0.22, 0.86], [0.22, -0.08, 0.88]),
                ]
                pal = [[0.20, 0.48, 0.15], [0.24, 0.54, 0.17], [0.27, 0.58, 0.19]]
            else:
                limbs = [
                    ([0.38,  0.14, 0.60], [0.64,  0.24, 0.72], [0.48, -0.14, 0.68]),
                    ([-0.36, 0.24, 0.62], [-0.62, 0.34, 0.74], [-0.38, 0.52, 0.70]),
                    ([-0.12,-0.38, 0.58], [-0.28,-0.62, 0.70], [0.16, -0.54, 0.68]),
                    ([0.05,  0.02, 0.72], [-0.20, 0.16, 0.88], [0.22, -0.10, 0.89]),
                ]
                pal = [[0.22, 0.53, 0.16], [0.26, 0.59, 0.19], [0.30, 0.63, 0.21]]

            fork_pt = [lean_x, lean_y, fork_z]
            tuft_id = 0
            for p_end, s1, s2 in limbs:
                v, t, c = _make_tube(fork_pt, p_end, 0.055, 0.028, 5, hb_mid, hb_dark)
                _append_part(dv, dt, dc, df, v, t, c, False)
                for s_end in (s1, s2):
                    v, t, c = _make_tube(p_end, s_end, 0.026, 0.012, 4, hb_dark, hb_dark)
                    _append_part(dv, dt, dc, df, v, t, c, False)
                    for sub_k, (ox, oy, oz, sc) in enumerate([(0.0, 0.0, 0.02, 1.0), (0.11, -0.09, 0.07, 0.82)]):
                        tuft_id += 1
                        r_xy = (0.37 if broad else 0.34) * sc
                        r_z = (0.18 if broad else 0.19) * sc
                        col = pal[tuft_id % len(pal)]
                        v, t, c = _make_leaf_tuft(
                            (s_end[0] + ox * (1 if tuft_id % 2 else -1), s_end[1] + oy, s_end[2] + oz),
                            (r_xy, r_xy * 0.92, r_z),
                            col,
                            seed=seed_off + tuft_id * 1.9,
                            ao_bias=0.06 * (s_end[2] - 0.62),
                        )
                        _append_part(dv, dt, dc, df, v, t, c, True)

            # Crown inner core + sunlit apex tufts
            v, t, c = _make_leaf_tuft((0.0, 0.0, 0.68), (0.46, 0.44, 0.22), pal[0], seed=seed_off + 31.0, ao_bias=-0.08)
            _append_part(dv, dt, dc, df, v, t, c, True)
            v, t, c = _make_leaf_tuft((0.02, -0.02, 0.90), (0.40, 0.38, 0.14), pal[2], seed=seed_off + 37.0, ao_bias=0.10)
            _append_part(dv, dt, dc, df, v, t, c, True)
            return (np.vstack(dv), np.vstack(dt), np.vstack(dc), np.concatenate(df))

        # 0 & 1: Conifer variants (Lush Alpine Spruce + Fuller Mountain Fir)
        tmpl_spruce = _build_conifer_variant(
            n_boughs=42, droop_scale=1.15, width_scale=1.08,
            base_col=[0.10, 0.34, 0.15], tip_col=[0.17, 0.48, 0.20], twist_offset=0.0,
        )
        tmpl_fir = _build_conifer_variant(
            n_boughs=38, droop_scale=0.68, width_scale=1.22,
            base_col=[0.13, 0.38, 0.16], tip_col=[0.21, 0.52, 0.22], twist_offset=1.1,
        )

        # 2 & 3: Deciduous variants (European Beech + Spreading Oak)
        tmpl_beech = _build_deciduous_variant(broad=False, seed_off=1.0)
        tmpl_oak = _build_deciduous_variant(broad=True, seed_off=11.0)

        # 4: Understory Shrub (3 woody stems + 8 low irregular foliage tufts)
        sv, st, sc, sf = [], [], [], []
        sb_col = [0.35, 0.26, 0.17]
        for sx, sy, sz in [(0.16, 0.08, 0.42), (-0.14, 0.12, 0.40), (-0.03, -0.16, 0.38)]:
            v, t, c = _make_tube([0, 0, 0.0], [sx, sy, sz], 0.07, 0.025, 4, sb_col, sb_col)
            _append_part(sv, st, sc, sf, v, t, c, False)
        shrub_tufts = [
            (( 0.00,  0.00, 0.62), (0.46, 0.44, 0.34), [0.25, 0.53, 0.19], 1.3),
            (( 0.44,  0.16, 0.44), (0.38, 0.36, 0.28), [0.23, 0.50, 0.18], 2.7),
            ((-0.40,  0.24, 0.46), (0.38, 0.40, 0.28), [0.27, 0.56, 0.20], 4.1),
            ((-0.14, -0.42, 0.42), (0.40, 0.36, 0.26), [0.24, 0.52, 0.18], 5.5),
            (( 0.26, -0.32, 0.52), (0.34, 0.34, 0.26), [0.28, 0.58, 0.21], 6.9),
            ((-0.24, -0.10, 0.72), (0.32, 0.30, 0.24), [0.29, 0.60, 0.22], 8.2),
            (( 0.18,  0.34, 0.54), (0.34, 0.32, 0.24), [0.26, 0.54, 0.19], 9.4),
            (( 0.04, -0.04, 0.84), (0.28, 0.28, 0.18), [0.31, 0.62, 0.23], 10.8),
        ]
        for ctr, rads, lcol, sd in shrub_tufts:
            v, t, c = _make_leaf_tuft(ctr, rads, lcol, seed=sd)
            _append_part(sv, st, sc, sf, v, t, c, True)
        tmpl_shrub = (np.vstack(sv), np.vstack(st), np.vstack(sc), np.concatenate(sf))

        cached = {0: tmpl_spruce, 1: tmpl_fir, 2: tmpl_beech, 3: tmpl_oak, 4: tmpl_shrub}
        View3D._tree_templates_cache_v2 = cached
        return cached

    @staticmethod
    def _get_tree_templates_low() -> dict:
        """
        Lightweight LOD1 templates (~18-24 tris/tree) for distant trees beyond 300 m,
        allowing 50,000+ trees to render simultaneously across large corridors at 60 FPS.
        Maps species class 0=conifer, 1=deciduous, 2=shrub.
        """
        cached = getattr(View3D, "_tree_templates_low_cache", None)
        if cached is not None:
            return cached

        # 0: Low-poly conifer matching CC0 GLB alpine palette (18 verts, 20 tris)
        k = 5
        ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        v_c = np.vstack((
            np.column_stack((0.10 * ca, 0.10 * sa, np.zeros(k))),
            np.column_stack((0.06 * ca, 0.06 * sa, np.full(k, 0.25))),
            np.column_stack((0.92 * ca, 0.92 * sa, np.full(k, 0.18))),
            np.array([[0.0, 0.0, 1.0]]),
        ))
        t_c = []
        for i in range(k):
            j = (i + 1) % k
            t_c.append([i, j, k + j]); t_c.append([i, k + j, k + i])
            t_c.append([2 * k + i, 2 * k + j, 3 * k])
        c_c = np.vstack((
            np.tile([0.385, 0.270, 0.251], (2 * k, 1)),
            np.tile([0.280, 0.365, 0.238], (k, 1)),
            np.array([[0.315, 0.402, 0.265]]),
        ))
        f_c = np.array([False] * (2 * k) + [True] * (k + 1), dtype=bool)
        low_conifer = (v_c, np.asarray(t_c, dtype=np.int32), c_c, f_c)

        # 1: Low-poly deciduous (4-sided trunk + rounded 2-ring dome matching GLB silhouette: 22 verts, 32 tris)
        k4 = 4
        a4 = np.linspace(0.0, 2.0 * math.pi, k4, endpoint=False)
        k6 = 6
        a6 = np.linspace(0.0, 2.0 * math.pi, k6, endpoint=False)
        v_d = np.vstack((
            np.column_stack((0.10 * np.cos(a4), 0.10 * np.sin(a4), np.zeros(k4))),
            np.column_stack((0.06 * np.cos(a4), 0.06 * np.sin(a4), np.full(k4, 0.50))),
            np.array([[0.0, 0.0, 0.46]]),                                                 # idx 8: bottom
            np.column_stack((0.90 * np.cos(a6), 0.90 * np.sin(a6), np.full(k6, 0.64))),   # 9..14: lower ring
            np.column_stack((0.76 * np.cos(a6), 0.76 * np.sin(a6), np.full(k6, 0.86))),   # 15..20: upper ring
            np.array([[0.0, 0.0, 1.0]]),                                                  # idx 21: crown top
        ))
        t_d = []
        for i in range(k4):
            j = (i + 1) % k4
            t_d.append([i, j, k4 + j]); t_d.append([i, k4 + j, k4 + i])
        for i in range(k6):
            j = (i + 1) % k6
            t_d.append([8, 9 + j, 9 + i])
            t_d.append([9 + i, 9 + j, 15 + j])
            t_d.append([9 + i, 15 + j, 15 + i])
            t_d.append([15 + i, 15 + j, 21])
        c_d = np.vstack((
            np.tile([0.385, 0.270, 0.251], (2 * k4, 1)),
            np.array([[0.255, 0.335, 0.215]]),
            np.tile([0.292, 0.378, 0.246], (k6, 1)),
            np.tile([0.305, 0.392, 0.258], (k6, 1)),
            np.array([[0.320, 0.410, 0.268]]),
        ))
        f_d = np.array([False] * (2 * k4) + [True] * (2 * k6 + 2), dtype=bool)
        low_deciduous = (v_d, np.asarray(t_d, dtype=np.int32), c_d, f_d)

        # 2: Low-poly shrub matching CC0 GLB palette (8 verts, 12 tris)
        v_s = np.vstack((
            np.array([[0.0, 0.0, 0.05]]),
            np.column_stack((0.88 * np.cos(a6), 0.88 * np.sin(a6), np.full(k6, 0.52))),
            np.array([[0.0, 0.0, 1.0]]),
        ))
        t_s = []
        for i in range(k6):
            j = (i + 1) % k6
            t_s.append([0, 1 + j, 1 + i])
            t_s.append([1 + i, 1 + j, 7])
        c_s = np.vstack((
            np.array([[0.260, 0.340, 0.220]]),
            np.tile([0.298, 0.384, 0.251], (k6, 1)),
            np.array([[0.315, 0.402, 0.265]]),
        ))
        f_s = np.ones(k6 + 2, dtype=bool)
        low_shrub = (v_s, np.asarray(t_s, dtype=np.int32), c_s, f_s)

        cached = {0: low_conifer, 1: low_deciduous, 2: low_shrub}
        View3D._tree_templates_low_cache = cached
        return cached

    def add_overlay_trees(self, name: str, trees: list) -> bool:
        """
        Render realistic multi-variant procedural scaled 3D tree models with automatic
        2-tier Distance-Based LOD:
          - LOD0 (High-Detail branching spruce/fir/beech/oak/shrub) within 300 m of camera (up to 2,500 nearest)
          - LOD1 (Lightweight ~20-tri silhouettes) for all distant trees (up to 60,000 trees total)
        """
        if self._scene is None or not HAS_OPEN3D or not trees:
            return False
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        if not hasattr(self, "_tree_lod_sources"):
            self._tree_lod_sources = {}
        try:
            arr = np.asarray(trees, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 5 or len(arr) == 0:
                return False

            # Support up to 60,000 trees simultaneously via 2-tier distance LOD
            if len(arr) > 60_000:
                idx = np.linspace(0, len(arr) - 1, 60_000, dtype=np.int64)
                arr = arr[idx]

            tx, ty, gz = arr[:, 0], arr[:, 1], arr[:, 2]
            h = np.clip(arr[:, 3], 1.5, 80.0)
            r = np.clip(arr[:, 4] * 0.5, 0.5, 16.0)

            if arr.shape[1] >= 6:
                types = np.clip(np.rint(arr[:, 5]).astype(np.int32), 0, 2)
            else:
                aspect = (2.0 * r) / np.maximum(h, 0.5)
                types = np.where(h < 4.5, 2, np.where((aspect >= 0.36) | (2.0 * r >= 7.0), 1, 0)).astype(np.int32)

            var_hash = np.sin(tx * 17.13 + ty * 41.89) * 19381.47
            var_bit = ((var_hash - np.floor(var_hash)) >= 0.5).astype(np.int32)
            variants = np.where(types == 2, 4, np.where(types == 1, 2 + var_bit, var_bit)).astype(np.int32)

            auto_fit = False
            if self._world_offset is None:
                self._world_offset = np.array([float(tx.mean()), float(ty.mean()), float((gz + h * 0.5).mean())])
                auto_fit = True

            self._tree_lod_sources[name] = (tx, ty, gz, h, r, types, variants)
            return self._rebuild_tree_lod_mesh(name, auto_fit=auto_fit)
        except Exception as exc:
            logger.warning("Could not build 3D tree models %s: %s", name, exc)
            return False

    def _rebuild_tree_lod_mesh(self, name: str, auto_fit: bool = False) -> bool:
        """Build 1 merged TriangleMesh combining LOD0 (near camera) + LOD1 (distant) trees."""
        if self._scene is None or not HAS_OPEN3D or name not in getattr(self, "_tree_lod_sources", {}):
            return False
        gname = f"_prod_{name}"
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)

            tx, ty, gz, h, r, types, variants = self._tree_lod_sources[name]
            ox, oy, oz = float(self._world_offset[0]), float(self._world_offset[1]), float(self._world_offset[2])
            lx = tx - ox
            ly = ty - oy
            lz = gz - oz

            if auto_fit:
                self._fit_camera(lx, ly, lz + h * 0.5)

            # Distance from camera focus target (_cam_center) determines LOD0 (CC0 GLB) vs LOD1 (low-poly)
            # Screen-frustum LOD0 selection: up to 350 closest ON-SCREEN decimated CC0 GLB trees
            # (~140k LOD0 tris + ~450k LOD1 tris = <600k tris total -> silky 60 FPS!)
            eye = self._cam_eye
            tz_mid = lz + 0.5 * h
            pts_mid = np.column_stack((lx, ly, tz_mid))
            vp_w = int(getattr(self._renderer, "_width", 800)) or 800
            vp_h = int(getattr(self._renderer, "_height", 600)) or 600
            d_eye_sq = (lx - eye[0]) ** 2 + (ly - eye[1]) ** 2 + (tz_mid - eye[2]) ** 2

            high_mask = np.zeros(len(tx), dtype=bool)
            if len(tx) <= 350:
                high_mask[:] = True
            else:
                scr = self._project_to_screen(pts_mid, vp_w, vp_h)
                if scr is not None:
                    on_scr = (
                        (scr[:, 2] > 0.5)
                        & (scr[:, 0] >= -100.0) & (scr[:, 0] <= vp_w + 100.0)
                        & (scr[:, 1] >= -100.0) & (scr[:, 1] <= vp_h + 100.0)
                    )
                    vis_idx = np.flatnonzero(on_scr)
                    if len(vis_idx) > 350:
                        sub_d = d_eye_sq[vis_idx]
                        top_k = vis_idx[np.argpartition(sub_d, 350)[:350]]
                        high_mask[top_k] = True
                    elif len(vis_idx) > 0:
                        high_mask[vis_idx] = True
                if not np.any(high_mask):
                    near_idx = np.argpartition(d_eye_sq, 350)[:350]
                    high_mask[near_idx] = True

            low_mask = ~high_mask
            high_tmpls = self._get_tree_templates()
            low_tmpls = self._get_tree_templates_low()

            all_verts, all_tris, all_cols, all_norms = [], [], [], []
            v_cursor = 0

            def _emit_batch(mask_b, tmpl, is_broadleaf: bool, add_lean: bool):
                nonlocal v_cursor
                cnt = int(np.count_nonzero(mask_b))
                if cnt == 0:
                    return
                if len(tmpl) == 5:
                    tv, tt, tc, tfol, tnorm = tmpl
                else:
                    tv, tt, tc, tfol = tmpl
                    tnorm = None
                if tnorm is None:
                    m_n = o3d.geometry.TriangleMesh()
                    m_n.vertices = o3d.utility.Vector3dVector(tv)
                    m_n.triangles = o3d.utility.Vector3iVector(tt)
                    m_n.compute_vertex_normals()
                    tnorm = np.asarray(m_n.vertex_normals, dtype=np.float64)
                v_per = len(tv)
                sx, sy, sz = lx[mask_b], ly[mask_b], lz[mask_b]
                sh, sr = h[mask_b], r[mask_b]
                seed_val = np.sin(tx[mask_b] * 12.9898 + ty[mask_b] * 78.233) * 43758.5453
                frac = seed_val - np.floor(seed_val)
                yaw = frac * (2.0 * math.pi)
                cy, sy_a = np.cos(yaw), np.sin(yaw)

                seed2 = np.sin(tx[mask_b] * 39.346 + ty[mask_b] * 11.135) * 24634.6345
                frac2 = seed2 - np.floor(seed2)

                vx0 = tv[:, 0][None, :] * sr[:, None]
                vy0 = tv[:, 1][None, :] * sr[:, None]
                vz0 = tv[:, 2][None, :] * sh[:, None]

                vx = sx[:, None] + vx0 * cy[:, None] - vy0 * sy_a[:, None]
                vy = sy[:, None] + vx0 * sy_a[:, None] + vy0 * cy[:, None]
                if add_lean:
                    vx += vz0 * ((frac - 0.5) * 0.045)[:, None]
                    vy += vz0 * ((frac2 - 0.5) * 0.045)[:, None]
                vz = sz[:, None] + vz0

                # Rotate precomputed template normals by per-tree yaw (eliminates slow compute_vertex_normals!)
                nx0 = tnorm[:, 0][None, :]
                ny0 = tnorm[:, 1][None, :]
                nz0 = np.broadcast_to(tnorm[:, 2][None, :], (cnt, v_per))
                nx = nx0 * cy[:, None] - ny0 * sy_a[:, None]
                ny = nx0 * sy_a[:, None] + ny0 * cy[:, None]
                norms_g = np.stack((nx, ny, nz0), axis=-1).reshape(-1, 3)

                verts_g = np.stack((vx, vy, vz), axis=-1).reshape(-1, 3)
                offs = (v_cursor + np.arange(cnt, dtype=np.int32) * v_per)[:, None, None]
                tris_g = (tt[None, :, :] + offs).reshape(-1, 3)

                cols_g = np.broadcast_to(tc[None, :, :], (cnt, v_per, 3)).copy()
                bright = 0.86 + 0.28 * frac
                warm = (frac2 - 0.5) * (0.11 if is_broadleaf else 0.06)
                h_shade = 1.05 - 0.14 * np.clip((sh - 4.0) / 28.0, 0.0, 1.0)
                fol_idx = np.flatnonzero(tfol)
                if len(fol_idx) > 0:
                    cols_g[:, fol_idx, 0] = np.clip(cols_g[:, fol_idx, 0] * (bright * h_shade)[:, None] + warm[:, None], 0.0, 1.0)
                    cols_g[:, fol_idx, 1] = np.clip(cols_g[:, fol_idx, 1] * (bright * h_shade)[:, None] + (warm * 0.45)[:, None], 0.0, 1.0)
                    cols_g[:, fol_idx, 2] = np.clip(cols_g[:, fol_idx, 2] * (bright * h_shade)[:, None] - (warm * 0.45)[:, None], 0.0, 1.0)

                all_verts.append(verts_g)
                all_tris.append(tris_g)
                all_cols.append(cols_g.reshape(-1, 3))
                all_norms.append(norms_g)
                v_cursor += cnt * v_per

            # Emit LOD0 (High-Detail) near camera
            for vcode in (0, 1, 2, 3, 4):
                _emit_batch(high_mask & (variants == vcode), high_tmpls[vcode], vcode in (2, 3), True)
            # Emit LOD1 (Low-Poly) for distant trees
            if np.any(low_mask):
                for tcode in (0, 1, 2):
                    _emit_batch(low_mask & (types == tcode), low_tmpls[tcode], tcode == 1, False)

            if not all_verts:
                return False

            verts_flat = np.vstack(all_verts)
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts_flat)
            mesh.triangles = o3d.utility.Vector3iVector(np.vstack(all_tris))
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack(all_cols))
            mesh.vertex_normals = o3d.utility.Vector3dVector(np.vstack(all_norms))

            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultLit"
            self._scene.add_geometry(gname, mesh, mat)
            if gname not in self._product_geoms:
                self._product_geoms.append(gname)
            self._last_tree_lod_center = self._cam_center.copy()
            self._last_tree_lod_eye = self._cam_eye.copy()
            fwd = self._cam_center - self._cam_eye
            fn = float(np.linalg.norm(fwd))
            self._last_tree_lod_fwd = (fwd / fn) if fn > 1e-6 else np.array([0.0, 1.0, 0.0])
            logger.info(
                "3D Tree LOD '%s': %d LOD0 (GLB) + %d LOD1 trees",
                name, int(np.count_nonzero(high_mask)), int(np.count_nonzero(low_mask)),
            )
            self._render()
            return True
        except Exception as exc:
            logger.warning("Could not rebuild 3D tree LOD %s: %s", name, exc)
            return False

    def _refresh_tree_lods_if_moved(self) -> None:
        sources = getattr(self, "_tree_lod_sources", None)
        if not sources:
            return
        # Never interrupt an active mouse drag
        if getattr(self._view, "_mouse_button", None) is not None:
            if hasattr(self, "_tree_lod_timer"):
                self._tree_lod_timer.start()
            return
        last_ctr = getattr(self, "_last_tree_lod_center", None)
        last_eye = getattr(self, "_last_tree_lod_eye", None)
        last_fwd = getattr(self, "_last_tree_lod_fwd", None)
        ctr_d = float(np.linalg.norm(self._cam_center - last_ctr)) if last_ctr is not None else 9999.0
        eye_d = float(np.linalg.norm(self._cam_eye - last_eye)) if last_eye is not None else 9999.0
        fwd = self._cam_center - self._cam_eye
        fn = float(np.linalg.norm(fwd))
        fwd_dot = float(np.dot(fwd / max(fn, 1e-6), last_fwd)) if last_fwd is not None else 0.0
        # Rebuild after moving >60m or rotating >15 deg
        if ctr_d < 60.0 and eye_d < 60.0 and fwd_dot > 0.965:
            return
        for name in list(sources.keys()):
            self._rebuild_tree_lod_mesh(name, auto_fit=False)

    def add_overlay_poles(self, name: str, poles: list) -> bool:
        """
        Render 3D powerline poles / transmission masts from a list of
        ``(x, y, z_base, z_top)`` tuples in ONE merged Open3D TriangleMesh draw call
        (tapered 6-sided mast + top cross-arm bar).
        """
        if self._scene is None or not HAS_OPEN3D or not poles:
            return False
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)

            arr = np.asarray(poles, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 4 or len(arr) == 0:
                return False

            px, py, zb, zt = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            h = np.maximum(2.0, zt - zb)
            zt = zb + h

            auto_fit = False
            if self._world_offset is None:
                self._world_offset = np.array([float(px.mean()), float(py.mean()), float((zb + 0.5 * h).mean())])
                auto_fit = True
            ox, oy, oz = float(self._world_offset[0]), float(self._world_offset[1]), float(self._world_offset[2])
            lx, ly, lzb, lzt = px - ox, py - oy, zb - oz, zt - oz

            n = len(arr)
            k = 6
            ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
            ca, sa = np.cos(ang), np.sin(ang)

            # Mast radii proportional to pole height (compact wood/steel pole to tall pylon)
            r_bot = np.clip(h * 0.022, 0.18, 0.75)
            r_top = r_bot * 0.52
            arm_half = np.clip(h * 0.10, 0.9, 2.8)
            arm_r = np.clip(r_top * 0.65, 0.08, 0.25)
            arm_z = lzt - 0.08 * h

            # Per-pole vertices: 12 mast verts + 8 cross-arm box verts = 20 verts
            v_per = 20
            verts = np.zeros((n, v_per, 3), dtype=np.float64)
            verts[:, 0:6, 0] = lx[:, None] + r_bot[:, None] * ca[None, :]
            verts[:, 0:6, 1] = ly[:, None] + r_bot[:, None] * sa[None, :]
            verts[:, 0:6, 2] = lzb[:, None]
            verts[:, 6:12, 0] = lx[:, None] + r_top[:, None] * ca[None, :]
            verts[:, 6:12, 1] = ly[:, None] + r_top[:, None] * sa[None, :]
            verts[:, 6:12, 2] = lzt[:, None]

            # Cross-arm horizontal bar along X axis
            dx_a = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
            dy_a = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
            dz_a = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
            verts[:, 12:20, 0] = lx[:, None] + arm_half[:, None] * dx_a[None, :]
            verts[:, 12:20, 1] = ly[:, None] + arm_r[:, None] * dy_a[None, :]
            verts[:, 12:20, 2] = arm_z[:, None] + arm_r[:, None] * dz_a[None, :]

            base_tris = []
            for i in range(k):
                j = (i + 1) % k
                base_tris.append([i, j, 6 + j])
                base_tris.append([i, 6 + j, 6 + i])
            # Box faces for cross-arm (indices 12..19)
            b = 12
            box_f = [
                [b+0, b+2, b+1], [b+0, b+3, b+2],  # bottom
                [b+4, b+5, b+6], [b+4, b+6, b+7],  # top
                [b+0, b+1, b+5], [b+0, b+5, b+4],  # front
                [b+2, b+3, b+7], [b+2, b+7, b+6],  # back
                [b+1, b+2, b+6], [b+1, b+6, b+5],  # right
                [b+3, b+0, b+4], [b+3, b+4, b+7],  # left
            ]
            base_tris.extend(box_f)
            base_tris_arr = np.asarray(base_tris, dtype=np.int32)
            offs = (np.arange(n, dtype=np.int32) * v_per)[:, None, None]
            tris = (base_tris_arr[None, :, :] + offs).reshape(-1, 3)

            # High-contrast orange-red steel mast + bright amber cross-arm
            cols = np.zeros((n, v_per, 3), dtype=np.float64)
            cols[:, 0:12, :] = np.array([0.96, 0.42, 0.12])
            cols[:, 12:20, :] = np.array([0.98, 0.65, 0.18])

            verts_flat = verts.reshape(-1, 3)
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts_flat)
            mesh.triangles = o3d.utility.Vector3iVector(tris)
            mesh.vertex_colors = o3d.utility.Vector3dVector(cols.reshape(-1, 3))
            mesh.compute_vertex_normals()

            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultLit"
            self._scene.add_geometry(gname, mesh, mat)
            if gname not in self._product_geoms:
                self._product_geoms.append(gname)
            if auto_fit:
                self._fit_camera(verts_flat[:, 0], verts_flat[:, 1], verts_flat[:, 2])
            self._render()
            return True
        except Exception as exc:
            logger.warning("Could not build 3D poles %s: %s", name, exc)
            return False

    def add_overlay_basemap(
        self,
        name: str,
        rgba: np.ndarray,
        bounds: tuple,
        z_elevation: Optional[float] = None,
    ) -> bool:
        """
        Display a georeferenced Satellite / Orthophoto / OSM basemap in the 3D view.
        When a point cloud is loaded, drapes the basemap onto a smooth terrain grid
        derived from ground points; otherwise renders a flat textured ground plane.
        """
        if self._scene is None or not HAS_OPEN3D or rgba is None or rgba.size == 0:
            return False
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)

            minx, miny, maxx, maxy = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
            dx = maxx - minx
            dy = maxy - miny
            if dx <= 0.1 or dy <= 0.1:
                return False

            rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)

            # Determine elevation surface: drape onto terrain if point cloud is loaded
            z_grid = None
            grid_n = 48
            if self._point_data is not None and len(self._point_data.get("x", [])) >= 50:
                ox_p = float(self._world_offset[0]) if self._world_offset is not None else 0.0
                oy_p = float(self._world_offset[1]) if self._world_offset is not None else 0.0
                oz_p = float(self._world_offset[2]) if self._world_offset is not None else 0.0
                px = self._point_data["x"] + ox_p
                py = self._point_data["y"] + oy_p
                pz = self._point_data["z"] + oz_p
                cls = self._point_data.get("classification")
                if cls is not None:
                    gm = (cls == 2)
                    if np.count_nonzero(gm) >= 50:
                        px, py, pz = px[gm], py[gm], pz[gm]
                in_b = (px >= minx) & (px <= maxx) & (py >= miny) & (py <= maxy)
                if np.count_nonzero(in_b) >= 30:
                    gx = px[in_b]
                    gy = py[in_b]
                    gz = pz[in_b]
                    ix = np.clip(((gx - minx) / dx * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
                    iy = np.clip(((gy - miny) / dy * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
                    z_sum = np.zeros((grid_n, grid_n), dtype=np.float64)
                    z_cnt = np.zeros((grid_n, grid_n), dtype=np.int32)
                    np.add.at(z_sum, (iy, ix), gz)
                    np.add.at(z_cnt, (iy, ix), 1)
                    valid = z_cnt > 0
                    z_raw = np.where(valid, z_sum / np.maximum(z_cnt, 1), np.nan)
                    if not np.all(valid):
                        from scipy.ndimage import distance_transform_edt
                        _, nearest = distance_transform_edt(~valid, return_indices=True)
                        z_raw = z_raw[nearest[0], nearest[1]]
                    from scipy.ndimage import gaussian_filter
                    z_grid = gaussian_filter(z_raw, sigma=1.0) - 0.20  # slight offset below ground pts

            if z_grid is not None:
                xs_1d = np.linspace(minx, maxx, grid_n)
                ys_1d = np.linspace(miny, maxy, grid_n)
                xx, yy = np.meshgrid(xs_1d, ys_1d)  # (ny, nx), iy=0 is miny (South)
                zz = z_grid
                ny, nx = grid_n, grid_n
            else:
                if z_elevation is not None:
                    z_val = float(z_elevation)
                elif self._world_offset is not None:
                    try:
                        bb = self._scene.bounding_box
                        if not bb.is_empty():
                            z_val = float(bb.min_bound[2]) + float(self._world_offset[2]) - 0.5
                        else:
                            z_val = float(self._world_offset[2])
                    except Exception:
                        z_val = float(self._world_offset[2])
                else:
                    z_val = 0.0
                xx = np.array([[minx, maxx], [minx, maxx]], dtype=np.float64)
                yy = np.array([[miny, miny], [maxy, maxy]], dtype=np.float64)
                zz = np.full((2, 2), z_val, dtype=np.float64)
                ny, nx = 2, 2

            verts_w = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
            auto_fit = False
            if self._world_offset is None:
                self._world_offset = np.array([
                    float(verts_w[:, 0].mean()), float(verts_w[:, 1].mean()), float(verts_w[:, 2].mean())
                ])
                auto_fit = True
            verts_l = verts_w - self._world_offset

            # Vectorized quad triangulation (CCW upward-facing)
            r_idx = np.arange(ny - 1, dtype=np.int32)[:, None]
            c_idx = np.arange(nx - 1, dtype=np.int32)[None, :]
            i00 = (r_idx * nx + c_idx).ravel()
            i10 = i00 + 1
            i01 = i00 + nx
            i11 = i01 + 1
            tris = np.vstack((
                np.column_stack((i00, i10, i11)),
                np.column_stack((i00, i11, i01)),
            )).astype(np.int32)

            # UV coordinates: u=0 West -> 1 East; v=0 North (row 0) -> 1 South (row H-1)
            u_vert = (verts_w[:, 0] - minx) / dx
            v_vert = (maxy - verts_w[:, 1]) / dy
            uv_vert = np.column_stack((u_vert, v_vert))
            tri_uvs = uv_vert[tris.ravel()]

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts_l)
            mesh.triangles = o3d.utility.Vector3iVector(tris)
            mesh.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs)
            mesh.triangle_material_ids = o3d.utility.IntVector(np.zeros(len(tris), dtype=np.int32))
            mesh.textures = [o3d.geometry.Image(rgb)]
            mesh.compute_vertex_normals()

            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultUnlit"
            mat.albedo_img = o3d.geometry.Image(rgb)
            self._scene.add_geometry(gname, mesh, mat)
            if gname not in self._product_geoms:
                self._product_geoms.append(gname)
            if auto_fit:
                self._fit_camera(verts_l[:, 0], verts_l[:, 1], verts_l[:, 2])
            self._render()
            return True
        except Exception as exc:
            logger.warning("Could not build 3D basemap overlay %s: %s", name, exc)
            return False

    def add_overlay_meshes_obj(self, name: str, obj_paths: list, color=(0.88, 0.35, 0.25)) -> bool:
        """
        Load and merge multiple 3D OBJ meshes (e.g. tiled LOD1/LOD2 buildings)
        into a single TriangleMesh draw call with proper world centering & camera framing.
        """
        if self._scene is None or not HAS_OPEN3D or not obj_paths:
            return False
        from pathlib import Path
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)

            all_verts = []
            all_tris = []
            v_off = 0
            for op in obj_paths:
                p = Path(op)
                if not p.is_file():
                    continue
                m = o3d.io.read_triangle_mesh(str(p))
                if not m.has_vertices() or not m.has_triangles():
                    continue
                va = np.asarray(m.vertices, dtype=np.float64)
                ta = np.asarray(m.triangles, dtype=np.int32)
                all_verts.append(va)
                all_tris.append(ta + v_off)
                v_off += len(va)
            if not all_verts:
                return False

            verts_w = np.vstack(all_verts)
            tris_all = np.vstack(all_tris)
            auto_fit = False
            if self._world_offset is None:
                self._world_offset = np.array([
                    float(verts_w[:, 0].mean()), float(verts_w[:, 1].mean()), float(verts_w[:, 2].mean())
                ])
                auto_fit = True
            verts_l = verts_w - self._world_offset

            merged = o3d.geometry.TriangleMesh()
            merged.vertices = o3d.utility.Vector3dVector(verts_l)
            merged.triangles = o3d.utility.Vector3iVector(tris_all)
            merged.compute_vertex_normals()
            merged.paint_uniform_color(list(color))

            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_color = [float(color[0]), float(color[1]), float(color[2]), 0.88]
            self._scene.add_geometry(gname, merged, mat)
            if gname not in self._product_geoms:
                self._product_geoms.append(gname)
            if auto_fit:
                self._fit_camera(verts_l[:, 0], verts_l[:, 1], verts_l[:, 2])
            self._render()
            return True
        except Exception as exc:
            logger.warning("Could not load merged 3D overlay meshes %s: %s", name, exc)
            return False

    def add_overlay_mesh_obj(self, name: str, obj_path, color=(0.88, 0.35, 0.25)) -> bool:
        """Overlay a 3D OBJ mesh (e.g. LOD1/LOD2 buildings) onto the 3D view."""
        if self._scene is None or not HAS_OPEN3D:
            return False
        from pathlib import Path
        p = Path(obj_path)
        if not p.is_file():
            return False
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)
            mesh = o3d.io.read_triangle_mesh(str(p))
            if not mesh.has_vertices() or not mesh.has_triangles():
                return False
            auto_fit = False
            if self._world_offset is None:
                v_arr = np.asarray(mesh.vertices, dtype=np.float64)
                self._world_offset = np.array([
                    float(v_arr[:, 0].mean()), float(v_arr[:, 1].mean()), float(v_arr[:, 2].mean())
                ])
                auto_fit = True
            mesh.translate(-self._world_offset)
            mesh.compute_vertex_normals()
            mesh.paint_uniform_color(list(color))
            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_color = [float(color[0]), float(color[1]), float(color[2]), 0.85]
            self._scene.add_geometry(gname, mesh, mat)
            if gname not in self._product_geoms:
                self._product_geoms.append(gname)
            if auto_fit:
                vl = np.asarray(mesh.vertices, dtype=np.float64)
                self._fit_camera(vl[:, 0], vl[:, 1], vl[:, 2])
            self._render()
            return True
        except Exception as exc:
            logger.warning("Could not load 3D overlay mesh %s: %s", p, exc)
            return False

    def _init_renderer(self):
        if self._renderer is not None:
            return
        if self._dedicated_renderer:
            from ._renderer import create_dedicated_offscreen_renderer
            self._renderer = create_dedicated_offscreen_renderer(800, 600)
        else:
            from ._renderer import get_shared_offscreen_renderer
            self._renderer = get_shared_offscreen_renderer(800, 600)
        if self._renderer is not None:
            self._scene = self._renderer.scene
        else:
            self._scene = None

    def fit_scene_bounds(self) -> None:
        """Zoom the 3D camera to fit all loaded point cloud and product overlay geometry."""
        if self._scene is None:
            return
        try:
            bb = self._scene.bounding_box
            if bb.is_empty():
                return
            mn = np.asarray(bb.min_bound, dtype=np.float64)
            mx = np.asarray(bb.max_bound, dtype=np.float64)
            self._cam_center = 0.5 * (mn + mx)
            span = max(float(np.max(mx - mn)), 10.0)
            self._cam_eye = self._cam_center + np.array([0.0, -span * 1.1, span * 0.75])
            self._cam_up = np.array([0.0, 0.0, 1.0])
            self._render()
        except Exception:
            pass

    def _fit_camera(self, xs, ys, zs):
        self._cam_center = np.array([float(xs.mean()), float(ys.mean()), float(zs.mean())])
        span_xy = max(float(np.ptp(xs)), float(np.ptp(ys)))
        span_z = float(np.ptp(zs))
        extent = max(span_xy * 0.65, span_z, 10.0)
        self._cam_eye = self._cam_center + np.array([0.0, -extent * 1.6, extent * 1.0])
        self._cam_up = np.array([0.0, 0.0, 1.0])

    def _rebuild_scene(self):
        if self._point_data is None or self._scene is None:
            return
        d = self._point_data
        n = len(d["x"])

        # Build combined mask from flightline + class visibility filters
        mask = np.ones(n, dtype=bool)

        # Flightline filter
        if self._hidden_flightlines and d.get("point_source_id") is not None:
            for fl in self._hidden_flightlines:
                mask &= (d["point_source_id"] != fl)

        # Class visibility filter
        if self._class_visibility is not None and d.get("classification") is not None:
            cls_mask = self._class_visibility[d["classification"]]
            mask &= cls_mask

        if mask.sum() == 0:
            self._safe_clear_scene()
            self._highlight_geom = None
            self._render()
            return

        if mask.all():
            # No filtering needed — fast path
            colors = self._compute_colours(d)
            self._build_and_render(d["x"], d["y"], d["z"], colors)
        else:
            xs = d["x"][mask]
            ys = d["y"][mask]
            zs = d["z"][mask]
            sub_data = {
                "x": xs, "y": ys, "z": zs,
                "classification": d["classification"][mask] if d["classification"] is not None else None,
                "intensity": d["intensity"][mask] if d["intensity"] is not None else None,
                "return_number": d["return_number"][mask] if d["return_number"] is not None else None,
                "point_source_id": d["point_source_id"][mask] if d["point_source_id"] is not None else None,
            }
            colors = self._compute_colours(sub_data)
            self._build_and_render(xs, ys, zs, colors)

    def _build_and_render(self, xs, ys, zs, colors):
        if self._scene is None:
            return
        self._safe_clear_scene()
        self._highlight_geom = None
        self._picked_geom = None
        self._marker_geom = None

        try:
            pts = np.column_stack((xs, ys, zs))
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
            mat = o3d_render.MaterialRecord()
            mat.shader = "defaultUnlit"
            mat.point_size = 2.5

            self._persistent_pcd = pcd
            self._persistent_pts_count = len(xs)
            self._scene.add_geometry("_points", pcd, mat)

            # Re-add pick marker if one exists
            self._show_pick_marker()
            # Re-add focus/GCP marker if one exists
            self._show_focus_marker()

            self._render()
        except Exception as exc:
            logger.warning("3D rendering failed: %s", exc)

    def _compute_colours(self, d=None):
        if d is None:
            d = self._point_data
        n = len(d["x"])
        mode = self._colour_mode

        if mode == "_custom":
            return np.full((n, 3), 0.5, dtype=np.float64)

        colors = np.zeros((n, 3), dtype=np.float64)

        if mode == "class":
            cls = d["classification"]
            if cls is not None:
                colors = self._class_lut[np.clip(cls.astype(np.int32), 0, 255)]
            else:
                colors[:] = 0.5
        elif mode == "height":
            z = d["z"].astype(np.float64)
            z_min, z_max = float(z.min()), float(z.max())
            if z_max > z_min:
                t = (z - z_min) / (z_max - z_min)
                colors[:, 0] = np.clip((t - 0.5) * 4, 0, 1) + np.clip((t - 0.75) * 4, 0, 1)
                colors[:, 1] = np.clip(t * 4, 0, 1) * (t <= 0.5) + np.clip((1 - t) * 4, 0, 1) * (t > 0.5)
                colors[:, 2] = np.clip((0.5 - t) * 4, 0, 1)
            else:
                colors[:] = 0.5
        elif mode == "intensity":
            intens = d["intensity"]
            if intens is not None and intens.max() > intens.min():
                t = (intens.astype(np.float64) - intens.min()) / (intens.max() - intens.min())
                colors = np.column_stack((t, t, t))
            else:
                colors[:] = 0.5
        elif mode == "return_number":
            rn = d["return_number"]
            palette = {1: (0.2, 0.7, 0.2), 2: (0.7, 0.7, 0.2),
                       3: (0.7, 0.4, 0.2), 4: (0.7, 0.2, 0.2), 5: (0.4, 0.2, 0.7)}
            if rn is not None:
                for r, col in palette.items():
                    colors[rn == r] = col
            else:
                colors[:] = 0.5
        elif mode == "flightline":
            fl = d["point_source_id"]
            if fl is not None:
                unique_fl = np.unique(fl)
                for i, fl_val in enumerate(unique_fl):
                    colors[fl == fl_val] = _FL_PALETTE[i % len(_FL_PALETTE)]
            else:
                colors[:] = 0.5
        else:
            colors[:] = 0.5

        return colors

    def _schedule_render(self):
        """Coalesce rapid interactive renders to at most 60 Hz (+ debounced 3D tree LOD refresh)."""
        if not self._render_timer.isActive():
            self._render_timer.start()
        if getattr(self, "_tree_lod_sources", None):
            if not hasattr(self, "_tree_lod_timer"):
                from PySide6.QtCore import QTimer
                self._tree_lod_timer = QTimer(self)
                self._tree_lod_timer.setSingleShot(True)
                self._tree_lod_timer.setInterval(800)
                self._tree_lod_timer.timeout.connect(self._refresh_tree_lods_if_moved)
            self._tree_lod_timer.start()

    def _render(self):
        if self._renderer is None:
            return
        self._renderer.setup_camera(self._cam_fov, self._cam_center,
                                     self._cam_eye, self._cam_up)
        try:
            if hasattr(self._renderer, "render_to_numpy"):
                arr = self._renderer.render_to_numpy()
            else:
                img = self._renderer.render_to_image()
                arr = np.ascontiguousarray(np.asarray(img))
            h, w = arr.shape[:2]
            ch = arr.shape[2] if arr.ndim == 3 else 1
            fmt = {4: QImage.Format_RGBA8888, 3: QImage.Format_RGB888}.get(
                ch, QImage.Format_Grayscale8)
            qimg = QImage(arr.data, w, h, w * ch, fmt)
            self._view.set_pixmap(QPixmap.fromImage(qimg))
        except Exception as exc:
            logger.warning("Render failed: %s", exc)

    def _camera_basis(self):
        """Return (forward, screen_right, screen_up, dist) in local scene coordinates."""
        offset = self._cam_center - self._cam_eye
        dist = float(np.linalg.norm(offset))
        if dist < 1e-6:
            return (
                np.array([0.0, 1.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                1.0,
            )
        forward = offset / dist
        world_up = self._cam_up / (np.linalg.norm(self._cam_up) + 1e-12)
        right = np.cross(forward, world_up)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            # Looking straight down/up: pick arbitrary horizontal right
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / r_norm
        screen_up = np.cross(right, forward)
        screen_up /= np.linalg.norm(screen_up) + 1e-12
        return forward, right, screen_up, dist

    def _ray_to_ground_plane(self, sx: float, sy: float) -> Optional[np.ndarray]:
        """Intersect mouse screen position (sx, sy) with the horizontal plane z = _cam_center[2]."""
        vp_w = max(self._view.width(), 1)
        vp_h = max(self._view.height(), 1)
        forward, right, screen_up, dist = self._camera_basis()
        ndc_x = (sx / vp_w - 0.5) * 2.0
        ndc_y = (0.5 - sy / vp_h) * 2.0
        half_h = math.tan(math.radians(self._cam_fov / 2.0))
        half_w = half_h * vp_w / vp_h
        ray_dir = forward + ndc_x * half_w * right + ndc_y * half_h * screen_up
        ray_dir /= np.linalg.norm(ray_dir) + 1e-12
        if abs(ray_dir[2]) < 1e-4:
            return None
        t = (self._cam_center[2] - self._cam_eye[2]) / ray_dir[2]
        if t <= 0.0 or t > dist * 12.0:
            return None
        return self._cam_eye + t * ray_dir

    def _pick_orbit_pivot(self, sx: float, sy: float) -> np.ndarray:
        """
        Resolve the 3D pivot point under mouse cursor (sx, sy) for Google Earth style
        cursor-centered orbit:
          1. Nearest front-most loaded point-cloud point within 28 px of cursor.
          2. Ray intersection with horizontal ground plane z = _cam_center[2].
          3. Fallback to _cam_center if cursor points above the horizon.
        """
        if self._point_data is not None and len(self._point_data.get("x", [])) > 0:
            d = self._point_data
            n = len(d["x"])
            step = max(1, n // 60_000)
            xs = d["x"][::step]
            ys = d["y"][::step]
            zs = d["z"][::step]
            pts = np.column_stack((xs, ys, zs))
            vp_w = max(self._view.width(), 1)
            vp_h = max(self._view.height(), 1)
            screen_pts = self._project_to_screen(pts, vp_w, vp_h)
            if screen_pts is not None:
                in_front = screen_pts[:, 2] > 0.5
                pdist = np.hypot(screen_pts[:, 0] - sx, screen_pts[:, 1] - sy)
                cand = np.flatnonzero(in_front & (pdist <= 28.0))
                if len(cand) > 0:
                    # Pick front-most point near cursor (closest to camera eye)
                    eye_d = np.linalg.norm(pts[cand] - self._cam_eye, axis=1)
                    best = cand[int(np.argmin(eye_d))]
                    return pts[best].copy()

        hit = self._ray_to_ground_plane(sx, sy)
        if hit is not None:
            return hit
        return self._cam_center.copy()

    def _on_orbit(self, action, dx, dy):
        """Google Earth style orbit/tilt around the 3D point under the mouse cursor."""
        if self._renderer is None:
            return
        if action == "orbit_start":
            self._orbit_pivot = self._pick_orbit_pivot(dx, dy)
            return
        if action == "orbit_end":
            self._orbit_pivot = None
            return
        if action == "orbit":
            pivot = getattr(self, "_orbit_pivot", None)
            if pivot is None:
                pivot = self._cam_center.copy()
                self._orbit_pivot = pivot

            vec_eye = self._cam_eye - pivot
            vec_ctr = self._cam_center - pivot
            view_vec = self._cam_eye - self._cam_center
            if float(np.linalg.norm(view_vec)) < 1e-6:
                return

            up = self._cam_up / (np.linalg.norm(self._cam_up) + 1e-12)

            def _rodrigues(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
                c, s = math.cos(ang), math.sin(ang)
                return c * v + s * np.cross(axis, v) + (1.0 - c) * float(np.dot(v, axis)) * axis

            # 1. Horizontal drag rotates azimuth around world +Z through pivot
            angle_h = -dx * 0.005
            vec_eye = _rodrigues(vec_eye, up, angle_h)
            vec_ctr = _rodrigues(vec_ctr, up, angle_h)
            view_vec = vec_eye - vec_ctr

            # 2. Vertical drag tilts pitch around camera right axis through pivot
            right = np.cross(view_vec, up)
            r_norm = float(np.linalg.norm(right))
            if r_norm > 1e-6:
                right /= r_norm
                angle_v = dy * 0.005
                new_view = _rodrigues(view_vec, right, angle_v)
                up_dot = float(np.dot(new_view / (np.linalg.norm(new_view) + 1e-12), up))
                if -0.35 < up_dot < 0.999:
                    vec_eye = _rodrigues(vec_eye, right, angle_v)
                    vec_ctr = _rodrigues(vec_ctr, right, angle_v)

            self._cam_eye = pivot + vec_eye
            self._cam_center = pivot + vec_ctr
        elif action == "zoom":
            self._on_zoom(dx, None, None)
            return
        self._schedule_render()

    def _on_zoom(self, steps: float, sx: Optional[float], sy: Optional[float]):
        """
        Smooth Google Earth style zoom that NEVER locks up against an empty mid-air
        _cam_center plane on steep terrain:
          - Above 10 m from _cam_center: exponential zoom toward cursor ray.
          - When zooming IN closer than 10 m: seamlessly dollys both _cam_eye and
            _cam_center forward along the cursor/view ray so you can fly right down
            into deep valleys or up to individual trees/buildings.
        """
        if self._renderer is None:
            return
        direction = self._cam_eye - self._cam_center
        dist = float(np.linalg.norm(direction))
        if dist < 1e-6:
            return
        fwd = -direction / dist  # unit vector from eye -> center

        # Compute cursor ray direction (for flying toward what's under the mouse)
        ray_dir = fwd
        if sx is not None and sy is not None:
            vp_w = max(self._view.width(), 1)
            vp_h = max(self._view.height(), 1)
            _, right, screen_up, _ = self._camera_basis()
            ndc_x = (sx / vp_w - 0.5) * 2.0
            ndc_y = (0.5 - sy / vp_h) * 2.0
            half_h = math.tan(math.radians(self._cam_fov / 2.0))
            half_w = half_h * vp_w / vp_h
            rd = fwd + ndc_x * half_w * right + ndc_y * half_h * screen_up
            rn = float(np.linalg.norm(rd))
            if rn > 1e-6:
                ray_dir = rd / rn

        scale = math.pow(0.85, steps)
        new_dist = dist * scale

        if steps > 0 and new_dist < 10.0:
            # Dolly forward smoothly along cursor ray instead of hitting an invisible wall
            step_m = max(dist * 0.25, 6.0) * steps
            shift = ray_dir * step_m
            self._cam_eye = self._cam_eye + shift
            self._cam_center = self._cam_center + shift
            self._schedule_render()
            return

        if new_dist > 500_000.0:
            scale = 500_000.0 / dist

        hit = self._ray_to_ground_plane(sx, sy) if (sx is not None and sy is not None) else None
        if hit is not None:
            # Keep the terrain point under the cursor stationary while zooming
            self._cam_eye = hit + (self._cam_eye - hit) * scale
            self._cam_center = hit + (self._cam_center - hit) * scale
        else:
            self._cam_eye = self._cam_center + direction * scale
        self._schedule_render()

    def _on_pan(self, action, dx, dy):
        """Google Earth style pan: horizontal ground-plane grab-and-drag (or screen-space with Ctrl)."""
        if self._renderer is None or action not in ("pan", "pan_screen"):
            return
        vp_h = max(self._view.height(), 1)
        forward, right, screen_up, dist = self._camera_basis()
        # Keep pan responsive even when flying close past _cam_center
        eff_dist = max(dist, 12.0)
        meters_per_px = eff_dist * 2.0 * math.tan(math.radians(self._cam_fov / 2.0)) / vp_h

        if action == "pan_screen":
            shift = (-dx * meters_per_px) * right + (dy * meters_per_px) * screen_up
        else:
            # Horizontal XY ground-plane pan
            fwd_xy = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
            f_norm = float(np.linalg.norm(fwd_xy))
            if f_norm > 1e-4:
                fwd_xy /= f_norm
            else:
                fwd_xy = np.array([screen_up[0], screen_up[1], 0.0], dtype=np.float64)
                f_norm = float(np.linalg.norm(fwd_xy))
                if f_norm > 1e-4:
                    fwd_xy /= f_norm
                else:
                    fwd_xy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            # Compensate foreshortening gently when tilted, clamped for grazing angles
            pitch_factor = 1.0 / max(abs(float(forward[2])), 0.25)
            shift = (-dx * meters_per_px) * right + (dy * meters_per_px * pitch_factor) * fwd_xy

        self._cam_center = self._cam_center + shift
        self._cam_eye = self._cam_eye + shift
        self._schedule_render()

    def _on_key(self, key: int) -> bool:
        """Google Earth style keyboard shortcuts: N = North up, R = Reset view, Arrows = Pan."""
        if self._renderer is None:
            return False
        if key == Qt.Key_N:
            # Align heading to North (+Y) while preserving tilt and distance
            offset = self._cam_eye - self._cam_center
            dist = float(np.linalg.norm(offset))
            if dist > 1e-6:
                horiz = math.hypot(float(offset[0]), float(offset[1]))
                self._cam_eye = self._cam_center + np.array([0.0, -horiz, float(offset[2])])
                self._schedule_render()
            return True
        if key == Qt.Key_R:
            if self._point_data is not None and len(self._point_data["x"]) > 0:
                d = self._point_data
                self._fit_camera(d["x"], d["y"], d["z"])
                self._schedule_render()
            else:
                self.fit_scene_bounds()
            return True
        pan_step = 40.0
        if key == Qt.Key_Left:
            self._on_pan("pan", pan_step, 0.0)
            return True
        if key == Qt.Key_Right:
            self._on_pan("pan", -pan_step, 0.0)
            return True
        if key == Qt.Key_Up:
            self._on_pan("pan", 0.0, pan_step)
            return True
        if key == Qt.Key_Down:
            self._on_pan("pan", 0.0, -pan_step)
            return True
        return False

    def _on_click(self, sx, sy):
        """Handle a click in the 3D view — project all points to screen
        space, find the nearest one to the click, emit point_picked,
        and show a marker sphere.

        Only active when Point Info tool is toggled on.
        """
        if not self._point_info_active:
            return
        if self._point_data is None or self._renderer is None:
            return
        d = self._point_data
        n = len(d["x"])
        if n == 0:
            return

        vp_w = max(self._view.width(), 1)
        vp_h = max(self._view.height(), 1)
        pts = np.column_stack((d["x"], d["y"], d["z"]))

        # Project all points to screen space
        screen_pts = self._project_to_screen(pts, vp_w, vp_h)
        if screen_pts is None:
            return

        # Distance in pixels from click to each projected point
        sx_arr = screen_pts[:, 0]
        sy_arr = screen_pts[:, 1]
        in_front = screen_pts[:, 2].astype(bool)  # depth (column_stack coerces bool→float)

        pixel_dist = np.sqrt((sx_arr - sx)**2 + (sy_arr - sy)**2)
        pixel_dist[~in_front] = np.inf

        # Find nearest within tolerance (20 pixels)
        nearest = int(np.argmin(pixel_dist))
        if pixel_dist[nearest] > 20:
            return  # too far from any point

        px, py, pz = float(d["x"][nearest]), float(d["y"][nearest]), float(d["z"][nearest])
        cls = int(d["classification"][nearest]) if d["classification"] is not None else 0
        intens = int(d["intensity"][nearest]) if d["intensity"] is not None else 0

        # Store picked point (local coords for marker)
        self._picked_pt = np.array([px, py, pz])
        self._show_pick_marker()
        self._render()

        # Emit world coordinates (add back the UTM offset)
        wx, wy, wz = px, py, pz
        if self._world_offset is not None:
            wx += self._world_offset[0]
            wy += self._world_offset[1]
            wz += self._world_offset[2]
        self.point_picked.emit(nearest, wx, wy, wz, cls, intens)

    def _on_dblclick(self, sx, sy, direction="in"):
        """Google Earth style double-click: Left = center & zoom in, Right = zoom out."""
        if self._point_data is None or self._renderer is None:
            return
        if direction == "out":
            self._on_zoom(-3.5, sx, sy)
            return

        d = self._point_data
        n = len(d["x"])
        if n == 0:
            return

        vp_w = max(self._view.width(), 1)
        vp_h = max(self._view.height(), 1)
        pts = np.column_stack((d["x"], d["y"], d["z"]))

        screen_pts = self._project_to_screen(pts, vp_w, vp_h)
        if screen_pts is None:
            return

        sx_arr = screen_pts[:, 0]
        sy_arr = screen_pts[:, 1]
        in_front = screen_pts[:, 2].astype(bool)
        pixel_dist = np.sqrt((sx_arr - sx)**2 + (sy_arr - sy)**2)
        pixel_dist[~in_front] = np.inf

        nearest = int(np.argmin(pixel_dist))
        if pixel_dist[nearest] <= 30:
            new_center = np.array([
                float(d["x"][nearest]), float(d["y"][nearest]), float(d["z"][nearest])
            ])
        else:
            hit = self._ray_to_ground_plane(sx, sy)
            if hit is None:
                return
            new_center = hit

        offset = self._cam_eye - self._cam_center
        dist = float(np.linalg.norm(offset))
        new_dist = max(dist * 0.55, 1.0)
        self._cam_center = new_center
        self._cam_eye = new_center + (offset / max(dist, 1e-6)) * new_dist
        self._render()

    def _project_to_screen(self, pts, vp_w, vp_h):
        """Project 3D points to screen coordinates.
        Returns (N,3) array of (sx, sy, in_front)."""
        direction = self._cam_center - self._cam_eye
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-9:
            return None
        view_dir = direction / d_norm
        up = self._cam_up / np.linalg.norm(self._cam_up)
        right = np.cross(view_dir, up)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, view_dir)
        up /= np.linalg.norm(up) + 1e-12

        half_h = math.tan(math.radians(self._cam_fov / 2.0))
        half_w = half_h * vp_w / vp_h

        eye = self._cam_eye
        to_pts = pts - eye
        t = np.dot(to_pts, view_dir)  # depth along view direction
        in_front = t > 0.01

        # Perspective divide
        px = np.divide(np.dot(to_pts, right), t, out=np.zeros_like(t), where=in_front)
        py = np.divide(np.dot(to_pts, up), t, out=np.zeros_like(t), where=in_front)

        # NDC to pixel
        sx = (px / half_w * 0.5 + 0.5) * vp_w
        sy = (0.5 - py / half_h * 0.5) * vp_h

        return np.column_stack((sx, sy, in_front))

    def _show_pick_marker(self):
        """Add a sphere at the picked point location, sized to ~1% of point-cloud extent."""
        if self._scene is None:
            return
        # Remove old marker
        if self._picked_geom is not None:
            self._scene.remove_geometry(self._picked_geom)
            self._picked_geom = None
        if self._picked_pt is None:
            return

        # Compute a visible radius — 1% of point cloud extent, min 0.1 m
        radius = 0.5  # default fallback
        if self._point_data is not None and len(self._point_data["x"]) > 0:
            d = self._point_data
            extent = max(
                float(np.ptp(d["x"])), float(np.ptp(d["y"])), float(np.ptp(d["z"]))
            )
            radius = max(extent * 0.008, 0.1)

        import open3d as o3d
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(self._picked_pt)
        sphere.paint_uniform_color([1.0, 0.15, 0.15])  # bright red
        mat = o3d_render.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.base_color = [1.0, 0.15, 0.15, 1.0]
        self._picked_geom = "_picked_marker"
        self._scene.add_geometry(self._picked_geom, sphere, mat)

    def _show_focus_marker(self):
        """Add a precision survey target and error needle at the GCP / focus point."""
        if self._scene is None:
            return
        # Remove old focus marker
        if self._marker_geom is not None:
            self._scene.remove_geometry(self._marker_geom)
            self._marker_geom = None
        if self._marker_pt is None:
            return

        geoms = []

        # 1. Precision GCP marker sphere (radius 0.06m = 12cm diameter)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.06)
        sphere.translate(self._marker_pt)
        sphere.paint_uniform_color([1.0, 0.82, 0.0])  # bright gold/yellow
        geoms.append(sphere)

        # 2. Horizontal survey target ring (radius 0.12m, thickness 0.01m)
        ring = o3d.geometry.TriangleMesh.create_cylinder(radius=0.12, height=0.01)
        ring.translate(self._marker_pt)
        ring.paint_uniform_color([1.0, 0.82, 0.0])
        geoms.append(ring)

        # 3. If cloud surface point is provided, add surface disc and vertical error needle
        if self._marker_cloud_pt is not None:
            # Flat target disc at the LiDAR surface
            surf_disc = o3d.geometry.TriangleMesh.create_cylinder(radius=0.12, height=0.01)
            surf_disc.translate(self._marker_cloud_pt)
            surf_disc.paint_uniform_color([0.2, 0.85, 1.0])  # cyan
            geoms.append(surf_disc)

            # Vertical connecting needle / column showing exact ΔZ
            dz = float(self._marker_pt[2] - self._marker_cloud_pt[2])
            height = max(abs(dz), 0.005)
            needle = o3d.geometry.TriangleMesh.create_cylinder(radius=0.012, height=height)
            mid_pt = (self._marker_pt + self._marker_cloud_pt) / 2.0
            needle.translate(mid_pt)

            abs_dz = abs(dz)
            if abs_dz <= 0.05:
                needle_col = [0.1, 0.9, 0.2]   # green (within 5cm tolerance)
            elif abs_dz <= 0.15:
                needle_col = [1.0, 0.75, 0.0]  # amber (moderate error 5-15cm)
            else:
                needle_col = [0.95, 0.15, 0.15]  # red (large error > 15cm)
            needle.paint_uniform_color(needle_col)
            geoms.append(needle)

        # Combine all parts into single mesh
        combined = geoms[0]
        for g in geoms[1:]:
            combined += g

        mat = o3d_render.MaterialRecord()
        mat.shader = "defaultUnlit"
        self._marker_geom = "_focus_marker"
        self._scene.add_geometry(self._marker_geom, combined, mat)
