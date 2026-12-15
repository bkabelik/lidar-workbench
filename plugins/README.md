# Kabelik GeoDataCloud — QGIS & ArcGIS Pro Plugins

Pre-optimize and publish GIS projects directly to **Kabelik GeoDataCloud** (`https://lidar.kabelik.at`) with zero server CPU overhead:

- **Rasters (Orthophoto / DTM / DSM / Hillshade):** Converted locally to **Cloud-Optimized GeoTIFF (COG)** + **WebP `.pmtiles`** (60 FPS HTTP Range streaming).
- **Vectors:** Exported to **WGS84 `.geojson`** (preserving QGIS symbology) + **Vector `.pmtiles`** (MVT 2.1 with zoom-level simplification).
- **Point Clouds (`.las`/`.laz`):** Uploaded in parallel (8 streams, auto-retry) and automatically indexed into Full-Res OGC 3D Tiles.

---

## 1. QGIS 3.x Plugin (`kabelik_qgis_plugin/`)

### Install
1. Zip the `kabelik_qgis_plugin/` folder into `kabelik_qgis_plugin.zip` (or copy the folder directly into `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`).
2. In QGIS: **Plugins → Manage and Install Plugins → Install from ZIP** (or enable **Kabelik GeoDataCloud Publisher** under Installed).
3. Click **Web → Kabelik GeoDataCloud → Publish to Kabelik GeoDataCloud** (or the toolbar button).

---

## 2. ArcGIS Pro Python Toolbox (`kabelik_arcgis_toolbox/`)

### Install
1. In ArcGIS Pro, open the **Catalog** pane.
2. Right-click **Toolboxes → Add Toolbox** and select `KabelikGeoDataCloud.pyt`.
3. Double-click **Publish to Kabelik GeoDataCloud**, select your open Raster/Vector layers (and optional LAS/LAZ folder), enter your account & project name, and click **Run**.
