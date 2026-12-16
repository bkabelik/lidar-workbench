"""
ArcGIS Pro Python Toolbox (.pyt) — Kabelik GeoDataCloud Bidirectional Sync.

Add `KabelikGeoDataCloud.pyt` in ArcGIS Pro:
  Catalog Pane -> Toolboxes -> Add Toolbox -> KabelikGeoDataCloud.pyt

Includes 3 tools:
  1. Publish / Sync Changes to Kabelik GeoDataCloud (uploads .aprx + changed layers + rebuilt COG/PMTiles)
  2. Check Cloud Sync Changes (shows which local files are New / Modified / Unchanged)
  3. Download Cloud Project (downloads .aprx + source layers to local workspace, skipping unchanged files)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "kabelik_qgis_plugin"):
    if (_cand / "cloud_uploader.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import arcpy  # type: ignore

from cloud_uploader import (
    DEFAULT_SERVER_URL,
    GeoDataCloudClient,
    convert_raster_to_cog_gdal,
    diff_local_vs_manifest,
    export_raster_pmtiles_gdal,
    export_vector_pmtiles,
)

_SHP_SIDECARS = (".dbf", ".shx", ".prj", ".cpg", ".sbn", ".sbx")


def _infer_raster_cat(name: str):
    low = name.lower()
    if "dtm" in low:
        return "dtm", "dtm"
    if "dsm" in low or "chm" in low:
        return "dsm", "dsm"
    return "orthophoto", "orthophoto"


def _get_current_aprx() -> Path | None:
    try:
        aprx = arcpy.mp.ArcGISProject("CURRENT")
        if aprx and aprx.filePath and os.path.isfile(aprx.filePath):
            return Path(aprx.filePath)
    except Exception:
        pass
    return None


def _rel_for_path(fp: Path, proj_root: Path | None) -> str:
    if proj_root is not None:
        try:
            return fp.resolve().relative_to(proj_root.resolve()).as_posix()
        except Exception:
            pass
    return f"layers/{fp.name}"


def _collect_arcgis_inventory(aprx_file: Path | None, rasters_raw, vectors_raw, las_folder: str):
    proj_root = aprx_file.parent if aprx_file else None
    local_files = {}
    item_to_rels = {}

    if aprx_file and aprx_file.is_file():
        local_files[aprx_file.name] = aprx_file

    for kind, items in (("r", rasters_raw), ("v", vectors_raw)):
        for idx, item in enumerate(items):
            desc = arcpy.Describe(item)
            src = Path(getattr(desc, "catalogPath", str(item)))
            rels = []
            if src.is_file():
                rel = _rel_for_path(src, proj_root)
                local_files[rel] = src
                rels.append(rel)
                if src.suffix.lower() == ".shp":
                    for ext in _SHP_SIDECARS:
                        sc = src.with_suffix(ext)
                        if sc.is_file():
                            sc_rel = _rel_for_path(sc, proj_root)
                            local_files[sc_rel] = sc
                            rels.append(sc_rel)
            item_to_rels[f"{kind}:{idx}"] = rels

    if las_folder and os.path.isdir(las_folder):
        for fp in sorted(Path(las_folder).glob("*.la[sz]")):
            if fp.is_file():
                local_files[f"pointcloud/{fp.name}"] = fp

    return local_files, item_to_rels


class Toolbox:
    def __init__(self):
        self.label = "Kabelik GeoDataCloud"
        self.alias = "kabelik_geodatacloud"
        self.tools = [PublishToGeoDataCloud, CheckCloudSyncChanges, DownloadCloudProject]


class PublishToGeoDataCloud:
    def __init__(self):
        self.label = "1. Publish / Sync Changes to Kabelik GeoDataCloud"
        self.description = (
            "Detects changed files against the cloud sync manifest, rebuilds COG + PMTiles / GeoJSON "
            "only for changed layers, and uploads the .aprx project + deltas to lidar.kabelik.at."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_server = arcpy.Parameter(displayName="Server URL", name="server_url", datatype="GPString", parameterType="Required", direction="Input")
        p_server.value = DEFAULT_SERVER_URL
        p_email = arcpy.Parameter(displayName="Account Email", name="email", datatype="GPString", parameterType="Optional", direction="Input")
        p_pass = arcpy.Parameter(displayName="Account Password", name="password", datatype="GPStringHidden", parameterType="Optional", direction="Input")
        p_proj = arcpy.Parameter(displayName="Cloud Project Name", name="project_name", datatype="GPString", parameterType="Required", direction="Input")
        p_rasters = arcpy.Parameter(displayName="Raster Layers (Orthophoto / DTM / DSM / Hillshade)", name="raster_layers", datatype="GPRasterLayer", parameterType="Optional", direction="Input", multiValue=True)
        p_vectors = arcpy.Parameter(displayName="Vector Feature Layers", name="vector_layers", datatype="GPFeatureLayer", parameterType="Optional", direction="Input", multiValue=True)
        p_las = arcpy.Parameter(displayName="LAS / LAZ Point Cloud Folder", name="las_folder", datatype="DEFolder", parameterType="Optional", direction="Input")
        p_sync_aprx = arcpy.Parameter(displayName="Include Active .aprx Project + Source Layers for Cloud Sync", name="sync_project_file", datatype="GPBoolean", parameterType="Optional", direction="Input")
        p_sync_aprx.value = True
        p_public = arcpy.Parameter(displayName="Enable Public Stakeholder Share Link", name="make_public", datatype="GPBoolean", parameterType="Optional", direction="Input")
        p_public.value = True
        p_out_url = arcpy.Parameter(displayName="Share URL", name="share_url", datatype="GPString", parameterType="Derived", direction="Output")
        return [p_server, p_email, p_pass, p_proj, p_rasters, p_vectors, p_las, p_sync_aprx, p_public, p_out_url]

    def isLicensed(self):
        return True

    def execute(self, parameters, messages):
        server = (parameters[0].valueAsText or DEFAULT_SERVER_URL).strip().rstrip("/")
        email = (parameters[1].valueAsText or "").strip()
        password = parameters[2].valueAsText or ""
        project_name = (parameters[3].valueAsText or "ArcGIS_Survey").strip()
        rasters_raw = parameters[4].values or []
        vectors_raw = parameters[5].values or []
        las_folder = (parameters[6].valueAsText or "").strip()
        sync_aprx = bool(parameters[7].value) if parameters[7].value is not None else True
        make_public = bool(parameters[8].value) if parameters[8].value is not None else True

        arcpy.SetProgressor("default", "Authenticating & checking cloud sync manifest...")
        client = GeoDataCloudClient(server_url=server)
        if email and password:
            client.login(email, password)
            arcpy.AddMessage(f"Signed in as {email}")

        aprx_file = _get_current_aprx() if sync_aprx else None
        if aprx_file:
            try:
                arcpy.mp.ArcGISProject("CURRENT").save()
            except Exception:
                pass

        remote_proj = client.find_project_by_name(project_name)
        remote_manifest = client.fetch_sync_manifest(remote_proj)
        local_files, item_to_rels = _collect_arcgis_inventory(aprx_file, rasters_raw, vectors_raw, las_folder)
        diff = diff_local_vs_manifest(local_files, remote_manifest)
        changed_set = set(diff["new"]) | set(diff["modified"])

        arcpy.AddMessage(
            f"Delta Sync: {len(diff['new'])} new, {len(diff['modified'])} modified, "
            f"{len(diff['unchanged'])} unchanged (skipped)."
        )

        tmp_dir = Path(tempfile.mkdtemp(prefix="kabelik_arcgis_pub_"))
        try:
            upload_tasks = []
            center_lons = []
            center_lats = []
            sr_wgs84 = arcpy.SpatialReference(4326)

            if aprx_file and aprx_file.name in changed_set:
                upload_tasks.append((f"ArcGIS Project {aprx_file.name}", "other", "arcgis", aprx_file.name, aprx_file, "application/octet-stream"))

            # 1. Rasters (only rebuild & upload changed ones)
            for idx, r_item in enumerate(rasters_raw):
                desc = arcpy.Describe(r_item)
                r_name = getattr(desc, "name", f"raster_{idx}")
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in Path(r_name).stem).strip("_") or f"raster_{idx}"
                atype, tfolder = _infer_raster_cat(r_name)
                try:
                    ext = desc.extent.projectAs(sr_wgs84)
                    center_lons.append((ext.XMin + ext.XMax) * 0.5)
                    center_lats.append((ext.YMin + ext.YMax) * 0.5)
                except Exception:
                    pass

                rels = item_to_rels.get(f"r:{idx}", [])
                if rels and not any(r in changed_set for r in rels):
                    continue

                if sync_aprx:
                    for r in rels:
                        if r in changed_set and r in local_files:
                            fp = local_files[r]
                            sub_p = str(Path(r).parent).replace("\\", "/")
                            sf = f"source_data/{sub_p}".rstrip("/.") if sub_p not in ("", ".") else "source_data"
                            upload_tasks.append((f"Source {r}", "other", sf, fp.name, fp, "application/octet-stream"))

                arcpy.SetProgressorLabel(f"Building COG + PMTiles for changed raster: {r_name}...")
                src_path = Path(getattr(desc, "catalogPath", str(r_item)))
                cog_out = tmp_dir / f"{safe_stem}.tif"
                try:
                    with arcpy.EnvManager(compression="DEFLATE", pyramid="PYRAMIDS -1 BILINEAR DEFAULT 75 NO_SKIP"):
                        arcpy.management.CopyRaster(r_item, str(cog_out), format="COG")
                except Exception:
                    if src_path.is_file():
                        converted = convert_raster_to_cog_gdal(src_path, cog_out)
                        if not converted:
                            shutil.copy2(src_path, cog_out)

                if cog_out.is_file():
                    upload_tasks.append((f"COG {safe_stem}.tif", atype, tfolder, f"{safe_stem}.tif", cog_out, "image/tiff"))
                    pm_stem = safe_stem if any(k in safe_stem.lower() for k in ("dsm", "dtm", "dem", "chm", "hillshade", "_shd", "shaded", "ortho", "raster")) else f"raster_{safe_stem}"
                    pm_r = export_raster_pmtiles_gdal(cog_out, tmp_dir / f"{pm_stem}.pmtiles")
                    if pm_r and pm_r.is_file():
                        upload_tasks.append((f"PMTiles {pm_stem}.pmtiles", atype, tfolder, f"{pm_stem}.pmtiles", pm_r, "application/octet-stream"))

            # 2. Vectors (only rebuild & upload changed ones)
            for idx, v_item in enumerate(vectors_raw):
                desc = arcpy.Describe(v_item)
                v_name = getattr(desc, "name", f"vector_{idx}")
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in Path(v_name).stem).strip("_") or f"vector_{idx}"
                try:
                    ext = desc.extent.projectAs(sr_wgs84)
                    center_lons.append((ext.XMin + ext.XMax) * 0.5)
                    center_lats.append((ext.YMin + ext.YMax) * 0.5)
                except Exception:
                    pass

                rels = item_to_rels.get(f"v:{idx}", [])
                if rels and not any(r in changed_set for r in rels):
                    continue

                if sync_aprx:
                    for r in rels:
                        if r in changed_set and r in local_files:
                            fp = local_files[r]
                            sub_p = str(Path(r).parent).replace("\\", "/")
                            sf = f"source_data/{sub_p}".rstrip("/.") if sub_p not in ("", ".") else "source_data"
                            upload_tasks.append((f"Source {r}", "other", sf, fp.name, fp, "application/octet-stream"))

                arcpy.SetProgressorLabel(f"Building GeoJSON + PMTiles for changed vector: {v_name}...")
                gj_path = tmp_dir / f"{safe_stem}.geojson"
                arcpy.conversion.FeaturesToJSON(
                    in_features=v_item,
                    out_json_file=str(gj_path),
                    format_json="NOT_FORMATTED",
                    include_z_values="Z_VALUES",
                    geoJSON="GEOJSON",
                    outputToWGS84="WGS84",
                )
                if gj_path.is_file():
                    fc = json.loads(gj_path.read_text(encoding="utf-8"))
                    feats = fc.get("features") or []
                    gj_bytes = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")).encode("utf-8")
                    upload_tasks.append((f"GeoJSON {safe_stem}.geojson", "vector", "vectors", f"{safe_stem}.geojson", gj_bytes, "application/geo+json"))
                    if feats:
                        pm_v = export_vector_pmtiles(feats, tmp_dir / f"{safe_stem}.pmtiles", layer_name=safe_stem)
                        if pm_v and pm_v.is_file():
                            upload_tasks.append((f"PMTiles {safe_stem}.pmtiles", "vector", "vectors", f"{safe_stem}.pmtiles", pm_v, "application/octet-stream"))

            # 3. LAS / LAZ deltas
            las_changed = False
            for rel, fp in local_files.items():
                if rel.startswith("pointcloud/") and rel in changed_set:
                    las_changed = True
                    upload_tasks.append((f"LAS {fp.name}", "pointcloud", "pointcloud", fp.name, fp, "application/octet-stream"))

            # 4. Updated sync manifest
            if sync_aprx and local_files and (upload_tasks or not remote_proj):
                m_files = {}
                for rel, fp in local_files.items():
                    h_info = diff["hashes"].get(rel, {})
                    if aprx_file and rel == aprx_file.name:
                        c_rel = f"arcgis/{aprx_file.name}"
                    elif rel.startswith("pointcloud/"):
                        c_rel = rel
                    else:
                        c_rel = f"source_data/{rel}"
                    m_files[rel] = {
                        "cloud_rel": c_rel,
                        "size": h_info.get("size", 0),
                        "mtime": h_info.get("mtime", 0),
                        "sha256": h_info.get("sha256", ""),
                    }
                new_manifest = {
                    "version": 1,
                    "project_type": "arcgis",
                    "project_file_rel": aprx_file.name if aprx_file else "",
                    "files": m_files,
                }
                upload_tasks.append(("Sync Manifest", "other", "sync", "project_sync_manifest.json", json.dumps(new_manifest, indent=2).encode("utf-8"), "application/json"))

            qc_summary = {"coordinate_system": "EPSG:4326"}
            if center_lons:
                qc_summary["center_lon"] = sum(center_lons) / len(center_lons)
                qc_summary["center_lat"] = sum(center_lats) / len(center_lats)

            reg = client.register_project(project_name, make_public=make_public, qc_summary=qc_summary)
            share_url = reg["full_share_url"]
            parameters[9].value = share_url

            if not upload_tasks:
                arcpy.AddMessage("No changes detected — cloud project is already up-to-date!")
                arcpy.AddMessage(f"3D GIS Share Link: {share_url}")
                return

            arcpy.SetProgressor("step", f"Uploading {len(upload_tasks)} changed file(s)...", 0, len(upload_tasks), 1)
            ok, failed = client.upload_batch(
                reg["full_upload_url"],
                upload_tasks,
                max_workers=8,
                progress_cb=lambda d, t, m: (arcpy.SetProgressorPosition(d), arcpy.SetProgressorLabel(m)),
            )
            if las_changed and reg.get("project_id"):
                client.trigger_server_3dtiles(int(reg["project_id"]))

            arcpy.AddMessage(f"Synced {ok}/{len(upload_tasks)} changed file(s) ({len(diff['unchanged'])} unchanged skipped).")
            arcpy.AddMessage(f"3D GIS Share Link: {share_url}")
            for lbl, err in failed[:10]:
                arcpy.AddWarning(f"Failed upload: {lbl} -> {err}")
        finally:
            arcpy.ResetProgressor()
            shutil.rmtree(tmp_dir, ignore_errors=True)


class CheckCloudSyncChanges:
    def __init__(self):
        self.label = "2. Check Cloud Sync Changes (Dry Run)"
        self.description = "Compares your local ArcGIS Pro project & layers against the cloud sync manifest and reports which files changed."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_server = arcpy.Parameter(displayName="Server URL", name="server_url", datatype="GPString", parameterType="Required", direction="Input")
        p_server.value = DEFAULT_SERVER_URL
        p_email = arcpy.Parameter(displayName="Account Email", name="email", datatype="GPString", parameterType="Optional", direction="Input")
        p_pass = arcpy.Parameter(displayName="Account Password", name="password", datatype="GPStringHidden", parameterType="Optional", direction="Input")
        p_proj = arcpy.Parameter(displayName="Cloud Project Name", name="project_name", datatype="GPString", parameterType="Required", direction="Input")
        p_rasters = arcpy.Parameter(displayName="Raster Layers", name="raster_layers", datatype="GPRasterLayer", parameterType="Optional", direction="Input", multiValue=True)
        p_vectors = arcpy.Parameter(displayName="Vector Feature Layers", name="vector_layers", datatype="GPFeatureLayer", parameterType="Optional", direction="Input", multiValue=True)
        p_las = arcpy.Parameter(displayName="LAS / LAZ Folder", name="las_folder", datatype="DEFolder", parameterType="Optional", direction="Input")
        return [p_server, p_email, p_pass, p_proj, p_rasters, p_vectors, p_las]

    def execute(self, parameters, messages):
        server = (parameters[0].valueAsText or DEFAULT_SERVER_URL).strip().rstrip("/")
        email = (parameters[1].valueAsText or "").strip()
        password = parameters[2].valueAsText or ""
        project_name = (parameters[3].valueAsText or "").strip()
        client = GeoDataCloudClient(server_url=server)
        if email and password:
            client.login(email, password)
        remote_proj = client.find_project_by_name(project_name)
        remote_manifest = client.fetch_sync_manifest(remote_proj)
        local_files, _ = _collect_arcgis_inventory(_get_current_aprx(), parameters[4].values or [], parameters[5].values or [], (parameters[6].valueAsText or "").strip())
        diff = diff_local_vs_manifest(local_files, remote_manifest)
        arcpy.AddMessage(f"Cloud Project: {project_name} ({'existing' if remote_proj else 'new'})")
        arcpy.AddMessage(f"New: {len(diff['new'])} | Modified: {len(diff['modified'])} | Unchanged (will skip): {len(diff['unchanged'])}")
        for f in diff["new"][:20]:
            arcpy.AddMessage(f"  [NEW] {f}")
        for f in diff["modified"][:20]:
            arcpy.AddMessage(f"  [MODIFIED] {f}")
        if not diff["new"] and not diff["modified"]:
            arcpy.AddMessage("Everything is already up-to-date in the cloud!")


class DownloadCloudProject:
    def __init__(self):
        self.label = "3. Download Cloud Project to Local Workspace"
        self.description = "Downloads a cloud project (.aprx + source layers) into a local folder, skipping files already up-to-date."
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_server = arcpy.Parameter(displayName="Server URL", name="server_url", datatype="GPString", parameterType="Required", direction="Input")
        p_server.value = DEFAULT_SERVER_URL
        p_email = arcpy.Parameter(displayName="Account Email", name="email", datatype="GPString", parameterType="Optional", direction="Input")
        p_pass = arcpy.Parameter(displayName="Account Password", name="password", datatype="GPStringHidden", parameterType="Optional", direction="Input")
        p_proj = arcpy.Parameter(displayName="Cloud Project Name", name="project_name", datatype="GPString", parameterType="Required", direction="Input")
        p_dest = arcpy.Parameter(displayName="Local Destination Folder", name="dest_folder", datatype="DEFolder", parameterType="Required", direction="Input")
        p_out_aprx = arcpy.Parameter(displayName="Downloaded Project File", name="out_project_file", datatype="DEFile", parameterType="Derived", direction="Output")
        return [p_server, p_email, p_pass, p_proj, p_dest, p_out_aprx]

    def execute(self, parameters, messages):
        server = (parameters[0].valueAsText or DEFAULT_SERVER_URL).strip().rstrip("/")
        email = (parameters[1].valueAsText or "").strip()
        password = parameters[2].valueAsText or ""
        project_name = (parameters[3].valueAsText or "").strip()
        dest_root = Path(parameters[4].valueAsText)

        client = GeoDataCloudClient(server_url=server)
        if email and password:
            client.login(email, password)
        proj = client.find_project_by_name(project_name)
        if not proj:
            raise RuntimeError(f"Cloud project '{project_name}' not found on {server}.")

        safe_name = "".join(c if (c.isalnum() or c in "._-") else "_" for c in project_name).strip("_") or "project"
        dest_dir = dest_root / safe_name
        arcpy.SetProgressor("default", f"Downloading '{project_name}' to {dest_dir}...")
        try:
            res = client.download_cloud_project(
                proj,
                dest_dir,
                progress_cb=lambda d, t, m: arcpy.SetProgressorLabel(m),
            )
            arcpy.AddMessage(f"Downloaded {res['downloaded']} file(s) ({res['skipped']} already up-to-date) to {dest_dir}")
            if res.get("project_file"):
                parameters[5].value = str(res["project_file"])
                arcpy.AddMessage(f"Open this project in ArcGIS Pro: {res['project_file']}")
            if res.get("error"):
                arcpy.AddWarning(res["error"])
        finally:
            arcpy.ResetProgressor()
