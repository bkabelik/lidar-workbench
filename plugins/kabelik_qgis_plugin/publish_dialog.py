"""QGIS Bidirectional Cloud Sync & Publish Dialog for Kabelik GeoDataCloud."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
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
    diff_local_vs_manifest,
    export_raster_pmtiles_gdal,
    export_vector_pmtiles,
)

_SHP_SIDECARS = (".dbf", ".shx", ".prj", ".cpg", ".qpj", ".sbn", ".sbx")


def _extract_qgis_style(layer: QgsVectorLayer) -> dict:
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


def _local_rel_for_path(fp: Path, proj_root: Optional[Path]) -> str:
    """Compute a clean relative path for sync storage (preserving project-relative layout when inside project folder)."""
    if proj_root is not None:
        try:
            return fp.resolve().relative_to(proj_root.resolve()).as_posix()
        except Exception:
            pass
    return f"layers/{fp.name}"


class KabelikPublishDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent or iface.mainWindow())
        self.iface = iface
        self.setWindowTitle("Kabelik GeoDataCloud — Sync, Publish & Download")
        self.setMinimumWidth(680)
        self._settings = QSettings("KabelikGmbH", "GeoDataCloudQGIS")
        self._share_url = ""
        self._cloud_projects: List[dict] = []
        self._build_ui()
        self._populate_layers()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Shared Connection Header
        conn_grp = QGroupBox("Kabelik GeoDataCloud Account")
        form = QFormLayout(conn_grp)
        self._server_edit = QLineEdit(self._settings.value("server_url", DEFAULT_SERVER_URL))
        self._email_edit = QLineEdit(self._settings.value("email", ""))
        self._pass_edit = QLineEdit()
        self._pass_edit.setEchoMode(QLineEdit.Password)
        form.addRow("Server URL:", self._server_edit)
        form.addRow("Account Email:", self._email_edit)
        form.addRow("Password:", self._pass_edit)
        layout.addWidget(conn_grp)

        # Tabs: Publish/Sync vs Download & Open
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # ── Tab 1: Publish / Delta Sync ──────────────────────────────
        tab_pub = QWidget()
        pub_lay = QVBoxLayout(tab_pub)

        proj_row = QHBoxLayout()
        proj_row.addWidget(QLabel("Cloud Project Name:"))
        proj_base = Path(QgsProject.instance().fileName()).stem if QgsProject.instance().fileName() else "QGIS_Survey"
        self._project_edit = QLineEdit(proj_base)
        proj_row.addWidget(self._project_edit)
        pub_lay.addLayout(proj_row)

        lyr_grp = QGroupBox("Open QGIS Project Layers")
        lyr_lay = QVBoxLayout(lyr_grp)
        self._layer_list = QListWidget()
        self._layer_list.setMinimumHeight(135)
        lyr_lay.addWidget(self._layer_list)
        pub_lay.addWidget(lyr_grp)

        las_row = QHBoxLayout()
        las_row.addWidget(QLabel("Extra LAS/LAZ Folder:"))
        self._las_dir_edit = QLineEdit()
        self._las_dir_edit.setPlaceholderText("Optional folder with .las / .laz tiles...")
        btn_las = QPushButton("Browse...")
        btn_las.clicked.connect(self._browse_las)
        las_row.addWidget(self._las_dir_edit)
        las_row.addWidget(btn_las)
        pub_lay.addLayout(las_row)

        opt_grp = QGroupBox("Sync & Web Optimization Options")
        opt_lay = QVBoxLayout(opt_grp)
        self._chk_sync_proj = QCheckBox("Include QGIS Project File (.qgz/.qgs) + Raw Source Layers (enables Cloud Download & Delta Sync)")
        self._chk_sync_proj.setChecked(True)
        self._chk_cog_pm = QCheckBox("Build Cloud-Optimized GeoTIFF (COG) + WebP .pmtiles for new/changed rasters")
        self._chk_cog_pm.setChecked(True)
        self._chk_vec_pm = QCheckBox("Build Styled WGS84 GeoJSON + Vector .pmtiles for new/changed vectors")
        self._chk_vec_pm.setChecked(True)
        self._chk_public = QCheckBox("Enable Public Stakeholder Share Link")
        self._chk_public.setChecked(True)
        opt_lay.addWidget(self._chk_sync_proj)
        opt_lay.addWidget(self._chk_cog_pm)
        opt_lay.addWidget(self._chk_vec_pm)
        opt_lay.addWidget(self._chk_public)
        pub_lay.addWidget(opt_grp)

        # Delta Change Preview Box
        self._diff_box = QTextEdit()
        self._diff_box.setReadOnly(True)
        self._diff_box.setMaximumHeight(95)
        self._diff_box.setPlaceholderText("Click 'Check Changes' to see which layers changed since the last cloud sync...")
        pub_lay.addWidget(self._diff_box)

        pub_btns = QHBoxLayout()
        self._btn_check = QPushButton("🔍 Check Changes")
        self._btn_check.clicked.connect(self._on_check_changes)
        self._btn_pub = QPushButton("☁️ Sync / Publish Changes to Cloud")
        self._btn_pub.clicked.connect(self._on_publish)
        pub_btns.addWidget(self._btn_check)
        pub_btns.addWidget(self._btn_pub)
        pub_lay.addLayout(pub_btns)

        link_row = QHBoxLayout()
        self._link_edit = QLineEdit()
        self._link_edit.setReadOnly(True)
        self._link_edit.setPlaceholderText("Share link will appear here after sync...")
        self._btn_open = QPushButton("Open 3D Viewer")
        self._btn_open.setEnabled(False)
        self._btn_open.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._share_url)))
        link_row.addWidget(self._link_edit)
        link_row.addWidget(self._btn_open)
        pub_lay.addLayout(link_row)

        tabs.addTab(tab_pub, "☁️ Publish / Sync Changes")

        # ── Tab 2: Download & Open Cloud Project ─────────────────────
        tab_dl = QWidget()
        dl_lay = QVBoxLayout(tab_dl)

        dl_top = QHBoxLayout()
        dl_top.addWidget(QLabel("Cloud Projects on Server:"))
        dl_top.addStretch()
        self._btn_refresh_cloud = QPushButton("🔄 Refresh Cloud Projects")
        self._btn_refresh_cloud.clicked.connect(self._on_refresh_cloud_projects)
        dl_top.addWidget(self._btn_refresh_cloud)
        dl_lay.addLayout(dl_top)

        self._cloud_list = QListWidget()
        self._cloud_list.setMinimumHeight(200)
        dl_lay.addWidget(self._cloud_list)

        dest_row = QHBoxLayout()
        dest_row.addWidget(QLabel("Local Workspace Folder:"))
        default_dl = self._settings.value("download_dir", str(Path.home() / "KabelikCloudProjects"))
        self._dl_dir_edit = QLineEdit(default_dl)
        btn_dl_dir = QPushButton("Browse...")
        btn_dl_dir.clicked.connect(self._browse_dl_dir)
        dest_row.addWidget(self._dl_dir_edit)
        dest_row.addWidget(btn_dl_dir)
        dl_lay.addLayout(dest_row)

        self._chk_open_after = QCheckBox("Automatically open downloaded QGIS project (.qgz/.qgs) after sync")
        self._chk_open_after.setChecked(True)
        dl_lay.addWidget(self._chk_open_after)

        self._btn_download = QPushButton("⬇️ Download / Update Local Project & Open")
        self._btn_download.clicked.connect(self._on_download_project)
        dl_lay.addWidget(self._btn_download)

        tabs.addTab(tab_dl, "⬇️ Download & Open Cloud Project")

        # Shared Progress & Close
        self._prog = QProgressBar()
        self._prog.setRange(0, 100)
        self._prog.setVisible(False)
        layout.addWidget(self._prog)
        self._status = QLabel("")
        layout.addWidget(self._status)

        bottom = QHBoxLayout()
        bottom.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

    def _browse_las(self):
        d = QFileDialog.getExistingDirectory(self, "Select LAS/LAZ Directory")
        if d:
            self._las_dir_edit.setText(d)

    def _browse_dl_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Local Workspace Folder", self._dl_dir_edit.text())
        if d:
            self._dl_dir_edit.setText(d)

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

    def _make_client(self) -> GeoDataCloudClient:
        server = self._server_edit.text().strip().rstrip("/")
        email = self._email_edit.text().strip()
        pw = self._pass_edit.text()
        self._settings.setValue("server_url", server)
        self._settings.setValue("email", email)
        client = GeoDataCloudClient(server_url=server)
        if email and pw:
            client.login(email, pw)
        return client

    def _collect_local_project_inventory(self) -> Tuple[Optional[Path], Optional[Path], List, Dict[str, Path], Dict[str, List[str]]]:
        """
        Inspect open QGIS project file, selected layers, and optional LAS folder.
        Returns: (proj_file, proj_root, selected_layers, local_files_map, layer_to_rels)
        """
        qgs_file_str = QgsProject.instance().fileName()
        proj_file = Path(qgs_file_str) if (qgs_file_str and os.path.isfile(qgs_file_str)) else None
        proj_root = proj_file.parent if proj_file else None

        local_files: Dict[str, Path] = {}
        layer_to_rels: Dict[str, List[str]] = {}

        if proj_file and self._chk_sync_proj.isChecked():
            local_files[proj_file.name] = proj_file

        selected_layers = []
        for i in range(self._layer_list.count()):
            it = self._layer_list.item(i)
            if it.checkState() != Qt.Checked:
                continue
            lyr = QgsProject.instance().mapLayer(it.data(Qt.UserRole))
            if not lyr:
                continue
            selected_layers.append(lyr)
            src_fp = Path(lyr.source().split("|")[0])
            rels_for_lyr: List[str] = []
            if src_fp.is_file():
                rel = _local_rel_for_path(src_fp, proj_root)
                local_files[rel] = src_fp
                rels_for_lyr.append(rel)
                if src_fp.suffix.lower() == ".shp":
                    for ext in _SHP_SIDECARS:
                        sc = src_fp.with_suffix(ext)
                        if sc.is_file():
                            sc_rel = _local_rel_for_path(sc, proj_root)
                            local_files[sc_rel] = sc
                            rels_for_lyr.append(sc_rel)
            layer_to_rels[lyr.id()] = rels_for_lyr

        las_dir_str = self._las_dir_edit.text().strip()
        if las_dir_str and os.path.isdir(las_dir_str):
            for fp in sorted(Path(las_dir_str).glob("*.la[sz]")):
                if fp.is_file():
                    local_files[f"pointcloud/{fp.name}"] = fp

        return proj_file, proj_root, selected_layers, local_files, layer_to_rels

    def _on_check_changes(self):
        proj_name = self._project_edit.text().strip()
        if not proj_name:
            QMessageBox.warning(self, "Missing Name", "Enter a Cloud Project Name first.")
            return
        self._btn_check.setEnabled(False)
        self._set_status("Checking cloud sync manifest for changes...")
        try:
            client = self._make_client()
            remote_proj = client.find_project_by_name(proj_name)
            remote_manifest = client.fetch_sync_manifest(remote_proj)
            _, _, _, local_files, _ = self._collect_local_project_inventory()
            diff = diff_local_vs_manifest(local_files, remote_manifest)
            lines = [
                f"Cloud Project: {proj_name} ({'existing' if remote_proj else 'new project'})",
                f"🟢 New: {len(diff['new'])}   🟡 Modified: {len(diff['modified'])}   ⚪ Unchanged (skipped): {len(diff['unchanged'])}",
            ]
            if diff["new"]:
                lines.append("New files: " + ", ".join(diff["new"][:8]) + (" ..." if len(diff["new"]) > 8 else ""))
            if diff["modified"]:
                lines.append("Modified files: " + ", ".join(diff["modified"][:8]) + (" ..." if len(diff["modified"]) > 8 else ""))
            if not diff["new"] and not diff["modified"]:
                lines.append("✓ Everything is already up-to-date in the cloud!")
            self._diff_box.setPlainText("\n".join(lines))
            self._set_status("Change check complete.")
        except Exception as exc:
            self._diff_box.setPlainText(f"Could not check changes: {exc}")
            self._set_status(f"Check failed: {exc}")
        finally:
            self._btn_check.setEnabled(True)

    def _on_publish(self):
        proj_name = self._project_edit.text().strip()
        if not proj_name:
            QMessageBox.warning(self, "Missing Info", "Please enter a Cloud Project Name.")
            return

        # Save open QGIS project first if it has a path so the uploaded .qgz/.qgs has the latest edits
        if QgsProject.instance().fileName() and self._chk_sync_proj.isChecked():
            try:
                QgsProject.instance().write()
            except Exception:
                pass

        self._btn_pub.setEnabled(False)
        self._btn_check.setEnabled(False)
        self._prog.setVisible(True)
        self._set_status("Authenticating & comparing local files against cloud manifest...", 5)

        tmp_dir = Path(tempfile.mkdtemp(prefix="kabelik_qgis_pub_"))
        try:
            client = self._make_client()
            remote_proj = client.find_project_by_name(proj_name)
            remote_manifest = client.fetch_sync_manifest(remote_proj)

            proj_file, _, selected_layers, local_files, layer_to_rels = self._collect_local_project_inventory()
            diff = diff_local_vs_manifest(local_files, remote_manifest)
            changed_set = set(diff["new"]) | set(diff["modified"])

            self._diff_box.setPlainText(
                f"Syncing {proj_name}: 🟢 {len(diff['new'])} new, 🟡 {len(diff['modified'])} modified, "
                f"⚪ {len(diff['unchanged'])} unchanged (skipped)."
            )

            upload_tasks = []
            center_lons: List[float] = []
            center_lats: List[float] = []
            wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")

            # 1. Queue raw QGIS project file if new/modified
            if proj_file and self._chk_sync_proj.isChecked() and proj_file.name in changed_set:
                upload_tasks.append((f"QGIS Project {proj_file.name}", "qgis_project", "qgis", proj_file.name, proj_file, "application/octet-stream"))

            # 2. Process ONLY new/modified layers for COG / PMTiles / GeoJSON + raw source sync
            for idx, lyr in enumerate(selected_layers):
                pct = 12 + int((idx / max(1, len(selected_layers))) * 35)
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in lyr.name()).strip("_") or f"layer_{idx}"

                try:
                    ext = lyr.extent()
                    tr = QgsCoordinateTransform(lyr.crs(), wgs84, QgsProject.instance())
                    c_pt = tr.transform(ext.center())
                    if -180 <= c_pt.x() <= 180 and -90 <= c_pt.y() <= 90:
                        center_lons.append(c_pt.x())
                        center_lats.append(c_pt.y())
                except Exception:
                    pass

                rels = layer_to_rels.get(lyr.id(), [])
                # If layer is file-backed and none of its source files changed, skip rebuilding & uploading!
                if rels and not any(r in changed_set for r in rels):
                    continue

                # Queue raw source files for cloud download/sync
                if self._chk_sync_proj.isChecked():
                    for r in rels:
                        if r in changed_set and r in local_files:
                            fp = local_files[r]
                            sub_parent = str(Path(r).parent).replace("\\", "/")
                            tfolder = f"source_data/{sub_parent}".rstrip("/.") if sub_parent not in ("", ".") else "source_data"
                            upload_tasks.append((f"Source {r}", "other", tfolder, fp.name, fp, "application/octet-stream"))

                if isinstance(lyr, QgsRasterLayer):
                    src_file = Path(lyr.source().split("|")[0])
                    if not src_file.is_file():
                        continue
                    atype, tfolder = _infer_raster_category(lyr.name())
                    if self._chk_cog_pm.isChecked():
                        self._set_status(f"Rebuilding COG + PMTiles for changed raster: {lyr.name()}...", pct)
                        cog_path = convert_raster_to_cog_gdal(src_file, tmp_dir / f"{safe_stem}.tif")
                        if cog_path:
                            upload_tasks.append((f"COG {safe_stem}.tif", atype, tfolder, f"{safe_stem}.tif", cog_path, "image/tiff"))
                        pm_stem = safe_stem if any(k in safe_stem.lower() for k in ("dsm", "dtm", "dem", "chm", "hillshade", "_shd", "shaded", "ortho", "raster")) else f"raster_{safe_stem}"
                        pm_path = export_raster_pmtiles_gdal(cog_path or src_file, tmp_dir / f"{pm_stem}.pmtiles")
                        if pm_path:
                            upload_tasks.append((f"PMTiles {pm_stem}.pmtiles", atype, tfolder, f"{pm_stem}.pmtiles", pm_path, "application/octet-stream"))
                    else:
                        upload_tasks.append((src_file.name, atype, tfolder, src_file.name, src_file, "image/tiff"))

                elif isinstance(lyr, QgsVectorLayer):
                    self._set_status(f"Rebuilding styled GeoJSON + PMTiles for changed vector: {lyr.name()}...", pct)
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

            # 3. Only upload new/modified LAS/LAZ tiles
            las_changed = False
            for rel, fp in local_files.items():
                if rel.startswith("pointcloud/") and rel in changed_set:
                    las_changed = True
                    upload_tasks.append((f"LAS {fp.name}", "pointcloud", "pointcloud", fp.name, fp, "application/octet-stream"))

            # 4. Build updated sync/project_sync_manifest.json
            if self._chk_sync_proj.isChecked() and local_files:
                manifest_files = {}
                for rel, fp in local_files.items():
                    h_info = diff["hashes"].get(rel, {})
                    if proj_file and rel == proj_file.name:
                        cloud_rel = f"qgis/{proj_file.name}"
                    elif rel.startswith("pointcloud/"):
                        cloud_rel = rel
                    else:
                        cloud_rel = f"source_data/{rel}"
                    manifest_files[rel] = {
                        "cloud_rel": cloud_rel,
                        "size": h_info.get("size", 0),
                        "mtime": h_info.get("mtime", 0),
                        "sha256": h_info.get("sha256", ""),
                    }
                new_manifest = {
                    "version": 1,
                    "project_type": "qgis",
                    "project_file_rel": proj_file.name if proj_file else "",
                    "files": manifest_files,
                }
                if upload_tasks or not remote_proj:
                    manifest_bytes = json.dumps(new_manifest, indent=2).encode("utf-8")
                    upload_tasks.append(("Sync Manifest", "other", "sync", "project_sync_manifest.json", manifest_bytes, "application/json"))

            qc_summary = {"coordinate_system": "EPSG:4326"}
            if center_lons:
                qc_summary["center_lon"] = sum(center_lons) / len(center_lons)
                qc_summary["center_lat"] = sum(center_lats) / len(center_lats)

            self._set_status("Registering project on GeoDataCloud...", 48)
            reg = client.register_project(proj_name, make_public=self._chk_public.isChecked(), qc_summary=qc_summary)
            self._share_url = reg["full_share_url"]

            if not upload_tasks:
                self._link_edit.setText(self._share_url)
                self._btn_open.setEnabled(True)
                self._set_status("✓ No changes detected — cloud project is already up-to-date!", 100)
                return

            def _up_prog(done: int, total: int, msg: str):
                self._set_status(msg, 50 + int((done / max(1, total)) * 48))

            ok, failed = client.upload_batch(reg["full_upload_url"], upload_tasks, max_workers=8, progress_cb=_up_prog)
            if las_changed and reg.get("project_id"):
                client.trigger_server_3dtiles(int(reg["project_id"]))

            self._link_edit.setText(self._share_url)
            self._btn_open.setEnabled(True)
            if failed:
                self._set_status(f"Synced {ok}/{len(upload_tasks)} files ({len(failed)} failed).", 100)
                QMessageBox.warning(self, "Partial Sync", f"{len(failed)} file(s) failed:\n" + "\n".join(f"• {a}: {b}" for a, b in failed[:6]))
            else:
                self._set_status(f"✓ Synced {ok} changed file(s) ({len(diff['unchanged'])} unchanged skipped)!", 100)
        except Exception as exc:
            self._set_status(f"Sync error: {exc}", 0)
            QMessageBox.critical(self, "Sync Error", str(exc))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._btn_pub.setEnabled(True)
            self._btn_check.setEnabled(True)

    def _on_refresh_cloud_projects(self):
        self._btn_refresh_cloud.setEnabled(False)
        self._set_status("Loading cloud projects...")
        try:
            client = self._make_client()
            self._cloud_projects = client.list_projects()
            self._cloud_list.clear()
            for p in self._cloud_projects:
                label = f"{p.get('project_name', 'Untitled')}  (ID #{p.get('id')})"
                item = QListWidgetItem(label)
                item.setData(Qt.UserRole, p)
                self._cloud_list.addItem(item)
            self._set_status(f"Found {len(self._cloud_projects)} cloud project(s).")
        except Exception as exc:
            QMessageBox.critical(self, "Cloud List Error", str(exc))
            self._set_status(f"Failed to list projects: {exc}")
        finally:
            self._btn_refresh_cloud.setEnabled(True)

    def _on_download_project(self):
        cur = self._cloud_list.currentItem()
        if not cur:
            QMessageBox.warning(self, "Select Project", "Please refresh and select a cloud project first.")
            return
        proj = cur.data(Qt.UserRole)
        base_dl = Path(self._dl_dir_edit.text().strip() or (Path.home() / "KabelikCloudProjects"))
        self._settings.setValue("download_dir", str(base_dl))
        safe_name = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(proj.get("project_name", "project"))).strip("_") or "project"
        dest_dir = base_dl / safe_name

        self._btn_download.setEnabled(False)
        self._prog.setVisible(True)
        self._set_status(f"Downloading {proj.get('project_name')} to {dest_dir}...", 10)
        try:
            client = self._make_client()

            def _dl_prog(done: int, total: int, msg: str):
                self._set_status(msg, 10 + int((done / max(1, total)) * 88))

            res = client.download_cloud_project(proj, dest_dir, progress_cb=_dl_prog)
            if not res.get("success") and not res.get("project_file"):
                QMessageBox.warning(self, "Download Notice", res.get("error") or "Some files failed to download.")
                self._set_status("Download finished with warnings.", 100)
                return

            self._set_status(f"✓ Downloaded {res['downloaded']} file(s) ({res['skipped']} already up-to-date) to {dest_dir}", 100)
            proj_file = res.get("project_file")
            if proj_file and self._chk_open_after.isChecked():
                QgsProject.instance().read(str(proj_file))
                self._project_edit.setText(str(proj.get("project_name", "")))
                self._populate_layers()
                QMessageBox.information(
                    self,
                    "Project Opened",
                    f"Opened '{proj_file.name}' from Kabelik GeoDataCloud!\n\n"
                    "Make your edits in QGIS, then click 'Sync / Publish Changes' to upload only what changed.",
                )
        except Exception as exc:
            self._set_status(f"Download error: {exc}", 0)
            QMessageBox.critical(self, "Download Error", str(exc))
        finally:
            self._btn_download.setEnabled(True)
