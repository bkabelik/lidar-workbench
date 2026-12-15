"""
ArcGIS Pro Python Toolbox (.pyt) — Kabelik GeoDataCloud Publisher.

Drop this folder anywhere on disk and add `KabelikGeoDataCloud.pyt` in ArcGIS Pro:
  Catalog Pane -> Toolboxes -> Add Toolbox -> KabelikGeoDataCloud.pyt

Pre-optimizes ArcGIS Pro layers locally (COG + Raster PMTiles, WGS84 GeoJSON + Vector PMTiles,
and LAS/LAZ point clouds) and publishes them with parallel resumable streaming to lidar.kabelik.at.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Allow importing sibling cloud_uploader.py (or ../kabelik_qgis_plugin/cloud_uploader.py)
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "kabelik_qgis_plugin"):
    if (_cand / "cloud_uploader.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import arcpy  # type: ignore

from cloud_uploader import (
    DEFAULT_SERVER_URL,
    GeoDataCloudClient,
    convert_raster_to_cog_gdal,
    export_raster_pmtiles_gdal,
    export_vector_pmtiles,
)


def _infer_raster_cat(name: str):
    low = name.lower()
    if "dtm" in low:
        return "dtm", "dtm"
    if "dsm" in low or "chm" in low:
        return "dsm", "dsm"
    return "orthophoto", "orthophoto"


class Toolbox:
    def __init__(self):
        self.label = "Kabelik GeoDataCloud"
        self.alias = "kabelik_geodatacloud"
        self.tools = [PublishToGeoDataCloud]


class PublishToGeoDataCloud:
    def __init__(self):
        self.label = "Publish to Kabelik GeoDataCloud"
        self.description = (
            "Pre-optimize and publish ArcGIS Pro rasters (COG + PMTiles), "
            "vector layers (WGS84 GeoJSON + Vector PMTiles), and LAS/LAZ point clouds "
            "directly to Kabelik GeoDataCloud (lidar.kabelik.at)."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_server = arcpy.Parameter(
            displayName="Server URL",
            name="server_url",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_server.value = DEFAULT_SERVER_URL

        p_email = arcpy.Parameter(
            displayName="Account Email",
            name="email",
            datatype="GPString",
            parameterType="Optional",
            direction="Input",
        )

        p_pass = arcpy.Parameter(
            displayName="Account Password",
            name="password",
            datatype="GPStringHidden",
            parameterType="Optional",
            direction="Input",
        )

        p_proj = arcpy.Parameter(
            displayName="Cloud Project Name",
            name="project_name",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )

        p_rasters = arcpy.Parameter(
            displayName="Raster Layers (Orthophoto / DTM / DSM / Hillshade)",
            name="raster_layers",
            datatype="GPRasterLayer",
            parameterType="Optional",
            direction="Input",
            multiValue=True,
        )

        p_vectors = arcpy.Parameter(
            displayName="Vector Feature Layers",
            name="vector_layers",
            datatype="GPFeatureLayer",
            parameterType="Optional",
            direction="Input",
            multiValue=True,
        )

        p_las = arcpy.Parameter(
            displayName="LAS / LAZ Point Cloud Folder",
            name="las_folder",
            datatype="DEFolder",
            parameterType="Optional",
            direction="Input",
        )

        p_public = arcpy.Parameter(
            displayName="Enable Public Stakeholder Share Link",
            name="make_public",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
        )
        p_public.value = True

        p_out_url = arcpy.Parameter(
            displayName="Share URL",
            name="share_url",
            datatype="GPString",
            parameterType="Derived",
            direction="Output",
        )

        return [p_server, p_email, p_pass, p_proj, p_rasters, p_vectors, p_las, p_public, p_out_url]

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
        make_public = bool(parameters[7].value) if parameters[7].value is not None else True

        arcpy.SetProgressor("default", "Authenticating with Kabelik GeoDataCloud...")
        client = GeoDataCloudClient(server_url=server)
        if email and password:
            client.login(email, password)
            arcpy.AddMessage(f"Signed in as {email}")

        tmp_dir = Path(tempfile.mkdtemp(prefix="kabelik_arcgis_pub_"))
        try:
            upload_tasks = []
            center_lons = []
            center_lats = []
            sr_wgs84 = arcpy.SpatialReference(4326)

            # 1. Rasters -> Cloud-Optimized GeoTIFF + Raster PMTiles
            for idx, r_item in enumerate(rasters_raw):
                desc = arcpy.Describe(r_item)
                r_name = getattr(desc, "name", f"raster_{idx}")
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in Path(r_name).stem).strip("_") or f"raster_{idx}"
                atype, tfolder = _infer_raster_cat(r_name)
                arcpy.SetProgressorLabel(f"Preparing COG + PMTiles for raster: {r_name}...")

                try:
                    ext = desc.extent.projectAs(sr_wgs84)
                    center_lons.append((ext.XMin + ext.XMax) * 0.5)
                    center_lats.append((ext.YMin + ext.YMax) * 0.5)
                except Exception:
                    pass

                src_path = Path(getattr(desc, "catalogPath", str(r_item)))
                cog_out = tmp_dir / f"{safe_stem}.tif"
                try:
                    # Native ArcGIS Pro Cloud-Optimized GeoTIFF export
                    with arcpy.EnvManager(compression="DEFLATE", pyramid="PYRAMIDS -1 BILINEAR DEFAULT 75 NO_SKIP"):
                        arcpy.management.CopyRaster(r_item, str(cog_out), format="COG")
                except Exception:
                    if src_path.is_file():
                        converted = convert_raster_to_cog_gdal(src_path, cog_out)
                        if not converted:
                            shutil.copy2(src_path, cog_out)

                if cog_out.is_file():
                    upload_tasks.append((f"COG {safe_stem}.tif", atype, tfolder, f"{safe_stem}.tif", cog_out, "image/tiff"))
                    pm_r = export_raster_pmtiles_gdal(cog_out, tmp_dir / f"{safe_stem}.pmtiles")
                    if pm_r and pm_r.is_file():
                        upload_tasks.append((f"PMTiles {safe_stem}.pmtiles", atype, tfolder, f"{safe_stem}.pmtiles", pm_r, "application/octet-stream"))

            # 2. Vectors -> WGS84 GeoJSON + Vector PMTiles
            for idx, v_item in enumerate(vectors_raw):
                desc = arcpy.Describe(v_item)
                v_name = getattr(desc, "name", f"vector_{idx}")
                safe_stem = "".join(c if (c.isalnum() or c in "._-") else "_" for c in Path(v_name).stem).strip("_") or f"vector_{idx}"
                arcpy.SetProgressorLabel(f"Exporting WGS84 GeoJSON + PMTiles for vector: {v_name}...")

                try:
                    ext = desc.extent.projectAs(sr_wgs84)
                    center_lons.append((ext.XMin + ext.XMax) * 0.5)
                    center_lats.append((ext.YMin + ext.YMax) * 0.5)
                except Exception:
                    pass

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

            # 3. Optional LAS / LAZ folder
            has_las = False
            if las_folder and os.path.isdir(las_folder):
                for fp in sorted(Path(las_folder).glob("*.la[sz]")):
                    if fp.is_file():
                        has_las = True
                        upload_tasks.append((f"LAS {fp.name}", "pointcloud", "pointcloud", fp.name, fp, "application/octet-stream"))

            qc_summary = {"coordinate_system": "EPSG:4326"}
            if center_lons:
                qc_summary["center_lon"] = sum(center_lons) / len(center_lons)
                qc_summary["center_lat"] = sum(center_lats) / len(center_lats)

            arcpy.SetProgressorLabel("Registering project on Kabelik GeoDataCloud...")
            reg = client.register_project(project_name, make_public=make_public, qc_summary=qc_summary)
            share_url = reg["full_share_url"]

            arcpy.SetProgressor("step", f"Uploading {len(upload_tasks)} optimized files...", 0, max(1, len(upload_tasks)), 1)

            def _prog(done, total, msg):
                arcpy.SetProgressorPosition(done)
                arcpy.SetProgressorLabel(msg)

            ok, failed = client.upload_batch(reg["full_upload_url"], upload_tasks, max_workers=8, progress_cb=_prog)
            if has_las and reg.get("project_id"):
                client.trigger_server_3dtiles(int(reg["project_id"]))

            parameters[8].value = share_url
            arcpy.AddMessage(f"Published {ok}/{len(upload_tasks)} files to Kabelik GeoDataCloud.")
            arcpy.AddMessage(f"3D GIS Share Link: {share_url}")
            if failed:
                for lbl, err in failed[:10]:
                    arcpy.AddWarning(f"Failed upload: {lbl} -> {err}")
        finally:
            arcpy.ResetProgressor()
            shutil.rmtree(tmp_dir, ignore_errors=True)
