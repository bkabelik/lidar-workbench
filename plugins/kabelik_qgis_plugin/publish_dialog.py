"""QGIS Publish Dialog for Kabelik GeoDataCloud."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Tuple

from qgis.PyQt.QtCore import QSettings, Qt, QUrl
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsProject,
    QgsRasterLayer,
    QgsVectorFileWriter,
    QgsVectorLayer,
)

from .cloud_uploader import (
    DEFAULT_SERVER_URL,
    GeoDataCloudClient,
    convert_raster_to_cog_gdal,
    export_raster_pmtiles_gdal,
    export_vector_pmtiles,
)


def _extract_qgis_style(layer: QgsVectorLayer) -> dict:
    """Extract basic stroke/fill/width symbology from a QGIS vector layer renderer."""
    style = {}
    try:
        rend = layer.renderer()
        if rend and hasattr(rend, "symbol") and rend.symbol():
            sym = rend.symbol()
            col = sym.color()
            hex_c = col.name()
            style["stroke"] = hex_c
            style["fill"] = hex_c
            style["fill-opacity"] = round(sym.opacity() * 0.45, 2)
            if hasattr(sym, "width"):
                style["stroke-width"] = max(1.0, round(float(sym.width()) * 2.5, 1))
    except Exception:
        pass
    return style


def _infer_raster_category(name: str) -> Tuple[str, str]:
    low = name.lower()
    if "dtm" in low:
        return "dtm", "dtm"
    if "dsm" in low or "chm" in low:
        return "dsm", "dsm"
    return "orthophoto", "orthophoto"


class KabelikPublishDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent or iface.mainWindow())
        self.iface = iface
        self.setWindowTitle("Publish to Kabelik GeoDataCloud")
        self.setMinimumWidth(620)
        self._settings = QSettings("KabelikGmbH", "GeoDataCloudQGIS")
        self._share_url = ""
        self._build_ui()
        self._populate_layers()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Connection & Project
        conn_grp = QGroupBox("Kabelik GeoDataCloud Connection")
        form = QFormLayout(conn_grp)
        self._server_edit = QLineEdit(self._settings.value("server_url", DEFAULT_SERVER_URL))
        self._email_edit = QLineEdit(self._settings.value("email", ""))
        self._pass_edit = QLineEdit()
        self._pass_edit.setEchoMode(QLineEdit.Password)
        proj_base = Path(QgsProject.instance().fileName()).stem if QgsProject.instance().fileName() else "QGIS_Survey"
        self._project_edit = QLineEdit(proj_base)
        form.addRow("Server URL:", self._server_edit)
        form.addRow("Account Email:", self._email_edit)
        form.addRow("Password:", self._pass_edit)
        form.addRow("Cloud Project Name:", self._project_edit)
        layout.addWidget(conn_grp)

        # Open QGIS Layers
        lyr_grp = QGroupBox("QGIS Project Layers to Publish")
        lyr_lay = QVBoxLayout(lyr_grp)
        self._layer_list = QListWidget()
        self._layer_list.setMinimumHeight(170)
        lyr_lay.addWidget(self._layer_list)
        layout.addWidget(lyr_grp)

        # Optional LAS/LAZ Folder
        las_row = QHBoxLayout()
        las_row.addWidget(QLabel("Extra LAS/LAZ Folder (optional):"))
        self._las_dir_edit = QLineEdit()
        self._las_dir_edit.setPlaceholderText("Select folder with .las / .laz tiles...")
        btn_las = QPushButton("Browse...")
        btn_las.clicked.connect(self._browse_las)
        las_row.addWidget(self._las_dir_edit)
        las_row.addWidget(btn_las)
        layout.addLayout(las_row)

        # Pre-Upload Optimization Options
        opt_grp = QGroupBox("Pre-Upload Web Optimization")
        opt_lay = QVBoxLayout(opt_grp)
        self._chk_cog_pm = QCheckBox("Convert Rasters to Cloud-Optimized GeoTIFF (COG) + WebP .pmtiles (60 FPS streaming)")
        self._chk_cog_pm.setChecked(True)
        self._chk_vec_pm = QCheckBox("Export Styled WGS84 GeoJSON + Vector .pmtiles for fast web rendering")
        self._chk_vec_pm.setChecked(True)
        self._chk_public = QCheckBox("Enable Public Stakeholder Share Link")
        self._chk_public.setChecked(True)
        opt_lay.addWidget(self._chk_cog_pm)
        opt_lay.addWidget(self._chk_vec_pm)
        opt_lay.addWidget(self._chk_public)
        layout.addWidget(opt_grp)

        # Progress
        self._prog = QProgressBar()
        self._prog.setRange(0, 100)
        self._prog.setVisible(False)
        layout.addWidget(self._prog)
        self._status = QLabel("")
        layout.addWidget(self._status)

        # Result Link
        link_row = QHBoxLayout()
        self._link_edit = QLineEdit()
        self._link_edit.setReadOnly(True)
        self._link_edit.setPlaceholderText("Share link will appear here after publish...")
        self._btn_open = QPushButton("Open 3D Viewer")
        self._btn_open.setEnabled(False)
        self._btn_open.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._share_url)))
        link_row.addWidget(self._link_edit)
        link_row.addWidget(self._btn_open)
        layout.addLayout(link_row)

        # Actions
        btns = QHBoxLayout()
        btns.addStretch()
        self._btn_pub = QPushButton("Optimize & Publish to Cloud")
        self._btn_pub.clicked.connect(self._on_publish)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btns.addWidget(self._btn_pub)
        btns.addWidget(btn_close)
        layout.addLayout(btns)

    def _browse_las(self):
        d = QFileDialog.getExistingDirectory(self, "Select LAS/LAZ Directory")
        if d:
            self._las_dir_edit.setText(d)

    def _populate_layers(self):
        self._layer_list.clear()
        for lyr in QgsProject.instance().mapLayers().values():
            if isinstance(lyr, QgsRasterLayer) and lyr.providerType() == "gdal":
                tag = "[Raster]"
            elif isinstance(lyr, QgsVectorLayer):
                tag = "[Vector]"
            else:
                continue
            item = QListWidgetItem(f"{tag} {lyr.name()}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, lyr.id())
            self._layer_list.addItem(item)

    def _set_status(self, msg: str, pct: int = -1):
        self._status.setText(msg)
        if pct >= 0:
            self._prog.setValue(pct)
        QApplication.processEvents()

    def _on_publish(self):
        server = self._server_edit.text().strip().rstrip("/")
        email = self._email_edit.text().strip()
        pw = self._pass_edit.text()
        proj_name = self._project_edit.text().strip()
        if not server or not proj_name:
            QMessageBox.warning(self, "Missing Info", "Please enter Server URL and Cloud Project Name.")
            return

        self._settings.setValue("server_url", server)
        self._settings.setValue("email", email)
        self._btn_pub.setEnabled(False)
        self._prog.setVisible(True)
        self._set_status("Authenticating with Kabelik GeoDataCloud...", 5)

        tmp_dir = Path(tempfile.mkdtemp(prefix="kabelik_qgis_pub_"))
        try:
            client = GeoDataCloudClient(server_url=server)
            if email and pw:
                client.login(email, pw)

            # Collect selected QGIS layers
            selected_layers = []
            for i in range(self._layer_list.count()):
                it = self._layer_list.item(i)
                if it.checkState() == Qt.Checked:
                    lyr = QgsProject.instance().mapLayer(it.data(Qt.UserRole))
                    if lyr:
                        selected_layers.append(lyr)

            upload_tasks = []
            center_lons: List[float] = []
            center_lats: List[float] = []
            wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")

            for idx, lyr in enumerate(selected_layers):
                pct = 10 + int((idx / max(1, len(selected_layers))) * 35)
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in lyr.name()).strip("_") or f"layer_{idx}"

                # Track WGS84 center for initial viewer camera
                try:
                    ext = lyr.extent()
                    tr = QgsCoordinateTransform(lyr.crs(), wgs84, QgsProject.instance())
                    c_pt = tr.transform(ext.center())
                    if -180 <= c_pt.x() <= 180 and -90 <= c_pt.y() <= 90:
                        center_lons.append(c_pt.x())
                        center_lats.append(c_pt.y())
                except Exception:
                    pass

                if isinstance(lyr, QgsRasterLayer):
                    src_file = Path(lyr.source().split("|")[0])
                    if not src_file.is_file():
                        continue
                    atype, tfolder = _infer_raster_category(lyr.name())
                    if self._chk_cog_pm.isChecked():
                        self._set_status(f"Converting {lyr.name()} -> COG + PMTiles...", pct)
                        cog_path = convert_raster_to_cog_gdal(src_file, tmp_dir / f"{safe_stem}.tif")
                        if cog_path:
                            upload_tasks.append((f"COG {safe_stem}.tif", atype, tfolder, f"{safe_stem}.tif", cog_path, "image/tiff"))
                        pm_path = export_raster_pmtiles_gdal(cog_path or src_file, tmp_dir / f"{safe_stem}.pmtiles")
                        if pm_path:
                            upload_tasks.append((f"PMTiles {safe_stem}.pmtiles", atype, tfolder, f"{safe_stem}.pmtiles", pm_path, "application/octet-stream"))
                    else:
                        upload_tasks.append((src_file.name, atype, tfolder, src_file.name, src_file, "image/tiff"))

                elif isinstance(lyr, QgsVectorLayer):
                    self._set_status(f"Exporting styled WGS84 vector: {lyr.name()}...", pct)
                    gj_path = tmp_dir / f"{safe_stem}.geojson"
                    opts = QgsVectorFileWriter.SaveVectorOptions()
                    opts.driverName = "GeoJSON"
                    opts.ct = QgsCoordinateTransform(lyr.crs(), wgs84, QgsProject.instance())
                    QgsVectorFileWriter.writeAsVectorFormatV3(lyr, str(gj_path), QgsProject.instance().transformContext(), opts)
                    if gj_path.is_file():
                        style = _extract_qgis_style(lyr)
                        fc = json.loads(gj_path.read_text(encoding="utf-8"))
                        feats = fc.get("features") or []
                        for f in feats:
                            p = f.setdefault("properties", {})
                            for sk, sv in style.items():
                                p.setdefault(sk, sv)
                            p.setdefault("_layer", lyr.name())
                        gj_bytes = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")).encode("utf-8")
                        upload_tasks.append((f"GeoJSON {safe_stem}.geojson", "vector", "vectors", f"{safe_stem}.geojson", gj_bytes, "application/geo+json"))
                        if self._chk_vec_pm.isChecked() and len(feats) > 0:
                            pm_v = export_vector_pmtiles(feats, tmp_dir / f"{safe_stem}.pmtiles", layer_name=safe_stem)
                            if pm_v:
                                upload_tasks.append((f"PMTiles {safe_stem}.pmtiles", "vector", "vectors", f"{safe_stem}.pmtiles", pm_v, "application/octet-stream"))

            # Optional LAS/LAZ folder
            las_dir_str = self._las_dir_edit.text().strip()
            has_las = False
            if las_dir_str and os.path.isdir(las_dir_str):
                for fp in sorted(Path(las_dir_str).glob("*.la[sz]")):
                    if fp.is_file():
                        has_las = True
                        upload_tasks.append((f"LAS {fp.name}", "pointcloud", "pointcloud", fp.name, fp, "application/octet-stream"))

            qc_summary = {"coordinate_system": "EPSG:4326"}
            if center_lons:
                qc_summary["center_lon"] = sum(center_lons) / len(center_lons)
                qc_summary["center_lat"] = sum(center_lats) / len(center_lats)

            self._set_status("Registering project on GeoDataCloud...", 48)
            reg = client.register_project(proj_name, make_public=self._chk_public.isChecked(), qc_summary=qc_summary)
            self._share_url = reg["full_share_url"]

            def _up_prog(done: int, total: int, msg: str):
                self._set_status(msg, 50 + int((done / max(1, total)) * 48))

            ok, failed = client.upload_batch(reg["full_upload_url"], upload_tasks, max_workers=8, progress_cb=_up_prog)
            if has_las and reg.get("project_id"):
                client.trigger_server_3dtiles(int(reg["project_id"]))

            self._link_edit.setText(self._share_url)
            self._btn_open.setEnabled(True)
            if failed:
                self._set_status(f"Published {ok}/{len(upload_tasks)} files ({len(failed)} failed).", 100)
                QMessageBox.warning(self, "Partial Upload", f"{len(failed)} file(s) failed:\n" + "\n".join(f"• {a}: {b}" for a, b in failed[:6]))
            else:
                self._set_status(f"✓ Published {ok} optimized cloud layer(s)!", 100)
        except Exception as exc:
            self._set_status(f"Publish error: {exc}", 0)
            QMessageBox.critical(self, "Publish Error", str(exc))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._btn_pub.setEnabled(True)
