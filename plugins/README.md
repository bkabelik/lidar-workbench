# Kabelik GeoDataCloud — QGIS & ArcGIS Pro Plugins (Bidirectional Cloud Sync)

### Direct Downloads
- **Windows Setup Installer (QGIS 3 + ArcGIS Pro, auto-detects installed GIS):** [Kabelik_GeoDataCloud_GIS_Plugins_Setup_v1.0.exe](https://lidar.kabelik.at/static/downloads/Kabelik_GeoDataCloud_GIS_Plugins_Setup_v1.0.exe)
- **QGIS 3 Plugin ZIP (Windows / Linux / macOS — *Plugins → Install from ZIP*):** [kabelik_qgis_plugin_v1.0.zip](https://lidar.kabelik.at/static/downloads/kabelik_qgis_plugin_v1.0.zip)
- **ArcGIS Pro Python Toolbox ZIP:** [kabelik_arcgis_toolbox_v1.0.zip](https://lidar.kabelik.at/static/downloads/kabelik_arcgis_toolbox_v1.0.zip)

Work on GIS projects like a true cloud workspace with **Kabelik GeoDataCloud** (`https://lidar.kabelik.at`):

- **Publish & Delta Sync**: Uploads the project file (`.qgz`/`.qgs` or `.aprx`), raw source layers (`source_data/`), and `sync/project_sync_manifest.json` alongside web-optimized streaming layers.
- **Check Changes (Diff)**: Compares local SHA-256 hashes against the cloud manifest and tells you exactly which files are **New**, **Modified**, or **Unchanged** — skipping unchanged layers and only rebuilding COG / `.pmtiles` / GeoJSON / 3D Tiles for what actually changed!
- **Download & Open Locally**: Pulls any cloud project + its source layers into a local workspace (skipping files already up-to-date) and opens it directly in QGIS or ArcGIS Pro.

---

## 1. QGIS 3.x Plugin (`kabelik_qgis_plugin/`)

### Install
- **Automatic**: Installed automatically by the LiDAR Workbench Windows Setup when QGIS 3 is detected.
- **Manual**: Zip `kabelik_qgis_plugin/` and install via **Plugins → Manage and Install Plugins → Install from ZIP** (or copy into `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`).

### Usage
Open **Web → Kabelik GeoDataCloud → Publish to Kabelik GeoDataCloud**:
- **☁️ Publish / Sync Changes tab**: Click **🔍 Check Changes** to inspect deltas, then **☁️ Sync / Publish Changes to Cloud** to upload only modified files and rebuild their web layers.
- **⬇️ Download & Open Cloud Project tab**: Click **🔄 Refresh Cloud Projects**, pick a project and local folder, and click **⬇️ Download / Update Local Project & Open**.

---

## 2. ArcGIS Pro Python Toolbox (`kabelik_arcgis_toolbox/`)

### Install
- **Automatic**: Installed automatically into `Documents\ArcGIS\Toolboxes\KabelikGeoDataCloud\` by the LiDAR Workbench Windows Setup when ArcGIS Pro is detected.
- **Manual**: In ArcGIS Pro **Catalog → Toolboxes → Add Toolbox → `KabelikGeoDataCloud.pyt`**.

### Tools Included
1. **Publish / Sync Changes to Kabelik GeoDataCloud** — delta-syncs `.aprx` + changed layers + rebuilt COG/PMTiles/GeoJSON.
2. **Check Cloud Sync Changes (Dry Run)** — lists New / Modified / Unchanged files before uploading.
3. **Download Cloud Project to Local Workspace** — downloads `.aprx` + `source_data/` (skipping unchanged files).
