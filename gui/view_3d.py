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

    def add_overlay_trees(self, name: str, trees: list) -> bool:
        """
        Render procedural scaled 3D tree models (brown trunk + 2-tier alpine conifer crown)
        from a list of ``(x, y, ground_z, height_m, crown_diameter_m)`` tuples in ONE
        merged Open3D TriangleMesh draw call (vectorized NumPy, <50 ms for 10k trees).
        """
        if self._scene is None or not HAS_OPEN3D or not trees:
            return False
        gname = f"_prod_{name}"
        if not hasattr(self, "_product_geoms"):
            self._product_geoms = []
        try:
            if self._scene.has_geometry(gname):
                self._scene.remove_geometry(gname)

            arr = np.asarray(trees, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 5 or len(arr) == 0:
                return False

            # Cap extreme counts for smooth GPU interactivity (>25k trees -> keep tallest 25k)
            if len(arr) > 25_000:
                top_idx = np.argpartition(arr[:, 3], -25_000)[-25_000:]
                arr = arr[top_idx]

            n = len(arr)
            tx, ty, gz = arr[:, 0], arr[:, 1], arr[:, 2]
            h = np.clip(arr[:, 3], 1.5, 80.0)
            r = np.clip(arr[:, 4] * 0.5, 0.5, 15.0)
            r_tr = np.clip(r * 0.14, 0.10, 0.55)

            auto_fit = False
            if self._world_offset is None:
                self._world_offset = np.array([float(tx.mean()), float(ty.mean()), float((gz + h * 0.5).mean())])
                auto_fit = True
            ox, oy, oz = float(self._world_offset[0]), float(self._world_offset[1]), float(self._world_offset[2])
            lx = tx - ox
            ly = ty - oy
            lz = gz - oz

            # 6-sided unit ring
            k = 6
            ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
            ca, sa = np.cos(ang), np.sin(ang)  # (k,)

            # Per-tree vertices (26 verts/tree):
            #  0..5:   trunk bottom ring (z = lz, rad = r_tr)
            #  6..11:  trunk top ring    (z = lz + 0.35*h, rad = 0.65*r_tr)
            #  12..17: lower crown base  (z = lz + 0.25*h, rad = r)
            #  18:     lower crown apex  (z = lz + 0.78*h)
            #  19..24: upper crown base  (z = lz + 0.55*h, rad = 0.68*r)
            #  25:     tree top apex     (z = lz + h)
            v_per = 26
            verts = np.zeros((n, v_per, 3), dtype=np.float64)
            # Trunk bottom & top
            verts[:, 0:6, 0] = lx[:, None] + r_tr[:, None] * ca[None, :]
            verts[:, 0:6, 1] = ly[:, None] + r_tr[:, None] * sa[None, :]
            verts[:, 0:6, 2] = lz[:, None]
            verts[:, 6:12, 0] = lx[:, None] + (0.65 * r_tr)[:, None] * ca[None, :]
            verts[:, 6:12, 1] = ly[:, None] + (0.65 * r_tr)[:, None] * sa[None, :]
            verts[:, 6:12, 2] = (lz + 0.35 * h)[:, None]
            # Lower crown
            verts[:, 12:18, 0] = lx[:, None] + r[:, None] * ca[None, :]
            verts[:, 12:18, 1] = ly[:, None] + r[:, None] * sa[None, :]
            verts[:, 12:18, 2] = (lz + 0.25 * h)[:, None]
            verts[:, 18, 0] = lx; verts[:, 18, 1] = ly; verts[:, 18, 2] = lz + 0.78 * h
            # Upper crown
            verts[:, 19:25, 0] = lx[:, None] + (0.68 * r)[:, None] * ca[None, :]
            verts[:, 19:25, 1] = ly[:, None] + (0.68 * r)[:, None] * sa[None, :]
            verts[:, 19:25, 2] = (lz + 0.55 * h)[:, None]
            verts[:, 25, 0] = lx; verts[:, 25, 1] = ly; verts[:, 25, 2] = lz + h

            # Per-tree triangle indices (24 tris/tree: 12 trunk + 6 lower crown + 6 upper crown)
            base_tris = []
            for i in range(k):
                j = (i + 1) % k
                base_tris.append([i, j, 6 + j])
                base_tris.append([i, 6 + j, 6 + i])
                base_tris.append([12 + i, 12 + j, 18])
                base_tris.append([19 + i, 19 + j, 25])
            base_tris_arr = np.asarray(base_tris, dtype=np.int32)  # (24, 3)
            offsets = (np.arange(n, dtype=np.int32) * v_per)[:, None, None]
            tris = (base_tris_arr[None, :, :] + offsets).reshape(-1, 3)

            # Per-vertex colors: bark brown for trunk, height-shaded spruce green for crowns
            colors = np.zeros((n, v_per, 3), dtype=np.float64)
            colors[:, 0:12, :] = np.array([0.42, 0.26, 0.12])
            h_norm = np.clip((h - 4.0) / 26.0, 0.0, 1.0)  # 0=young bright green, 1=tall deep spruce green
            cr_r = 0.28 - 0.20 * h_norm
            cr_g = 0.68 - 0.24 * h_norm
            cr_b = 0.24 - 0.10 * h_norm
            colors[:, 12:19, 0] = cr_r[:, None] * 0.90
            colors[:, 12:19, 1] = cr_g[:, None] * 0.90
            colors[:, 12:19, 2] = cr_b[:, None] * 0.90
            colors[:, 19:26, 0] = cr_r[:, None] * 1.05
            colors[:, 19:26, 1] = np.clip(cr_g[:, None] * 1.08, 0.0, 1.0)
            colors[:, 19:26, 2] = cr_b[:, None] * 1.05

            verts_flat = verts.reshape(-1, 3)
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts_flat)
            mesh.triangles = o3d.utility.Vector3iVector(tris)
            mesh.vertex_colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))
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
            logger.warning("Could not build 3D tree models %s: %s", name, exc)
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
        """Coalesce rapid interactive renders to at most 60 Hz."""
        if not self._render_timer.isActive():
            self._render_timer.start()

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

    def _on_orbit(self, action, dx, dy):
        """Google Earth style orbit/tilt around _cam_center (Middle-Drag or Shift+Left-Drag)."""
        if self._renderer is None:
            return
        if action == "orbit":
            direction = self._cam_eye - self._cam_center
            dist = float(np.linalg.norm(direction))
            if dist < 1e-6:
                return
            up = self._cam_up / (np.linalg.norm(self._cam_up) + 1e-12)
            # Horizontal drag rotates azimuth around Z
            angle_h = -dx * 0.005
            cos_h, sin_h = math.cos(angle_h), math.sin(angle_h)
            direction = (
                cos_h * direction
                + sin_h * np.cross(up, direction)
                + (1.0 - cos_h) * np.dot(direction, up) * up
            )
            # Vertical drag tilts pitch (drag up -> tilt toward horizon, drag down -> toward top-down)
            right = np.cross(direction, up)
            r_norm = float(np.linalg.norm(right))
            if r_norm > 1e-6:
                right /= r_norm
                angle_v = dy * 0.005
                cos_v, sin_v = math.cos(angle_v), math.sin(angle_v)
                new_dir = cos_v * direction + sin_v * np.cross(right, direction)
                # Clamp pitch cleanly so camera never flips over nadir or underground pole
                up_dot = float(np.dot(new_dir / (np.linalg.norm(new_dir) + 1e-12), up))
                if -0.35 < up_dot < 0.999:
                    direction = new_dir
            self._cam_eye = self._cam_center + direction
        elif action == "zoom":
            self._on_zoom(dx, None, None)
            return
        self._schedule_render()

    def _on_zoom(self, steps: float, sx: Optional[float], sy: Optional[float]):
        """Smooth exponential zoom; zooms toward the cursor ground-plane hit when (sx, sy) is given."""
        if self._renderer is None:
            return
        direction = self._cam_eye - self._cam_center
        dist = float(np.linalg.norm(direction))
        if dist < 1e-6:
            return
        scale = math.pow(0.85, steps)
        new_dist = dist * scale
        if new_dist < 0.5:
            scale = 0.5 / dist
        elif new_dist > 500_000.0:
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
        # Exact meters-per-pixel at _cam_center
        meters_per_px = dist * 2.0 * math.tan(math.radians(self._cam_fov / 2.0)) / vp_h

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
        direction = self._cam_eye - self._cam_center
        view_dir = direction / np.linalg.norm(direction)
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
