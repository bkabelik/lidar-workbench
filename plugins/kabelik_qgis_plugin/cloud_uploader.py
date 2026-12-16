"""
Kabelik GeoDataCloud — Portable Pre-Upload Optimization & Resumable Upload Engine.
Shared by the QGIS 3.x Plugin and ArcGIS Pro Python Toolbox (.pyt).
Zero exotic dependencies: pure-Python PMTiles v3 (MVT 2.1 + WebP) + optional GDAL/rasterio/laspy.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote as _url_quote

import requests
from requests.adapters import HTTPAdapter

DEFAULT_SERVER_URL = "https://lidar.kabelik.at"
RETRY_DELAYS = (2, 5, 10, 20, 30)
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524}


# =============================================================================
# Pure-Python PMTiles v3 + MVT 2.1 Encoder (Zero External Dependencies)
# =============================================================================

def _varint(v: int) -> bytes:
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63)


def _pb_varint(field: int, val: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(val)


def _pb_bytes(field: int, data: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _pb_double(field: int, val: float) -> bytes:
    return _varint((field << 3) | 1) + struct.pack("<d", float(val))


def _mvt_val(val) -> bytes:
    if isinstance(val, bool):
        return _pb_varint(7, 1 if val else 0)
    if isinstance(val, int):
        return _pb_varint(4, val) if val >= 0 else _pb_varint(6, _zigzag(val))
    if isinstance(val, float):
        return _pb_double(3, val)
    return _pb_bytes(1, str(val).encode("utf-8", errors="ignore"))


def _lonlat_to_tile_xy(lon: float, lat: float, z: int) -> Tuple[int, int]:
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    lat_r = math.radians(lat_c)
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    ty = int(math.floor((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) * 0.5 * n))
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


def _lonlat_to_px(lon: float, lat: float, z: int, tx: int, ty: int, extent: int = 4096) -> Tuple[int, int]:
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    lat_r = math.radians(lat_c)
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) * 0.5 * n
    return int(round((fx - tx) * extent)), int(round((fy - ty) * extent))


def _zxy_to_pmtiles_id(z: int, x: int, y: int) -> int:
    acc = ((1 << (2 * z)) - 1) // 3
    n = 1 << z
    d = 0
    s = n >> 1
    tx, ty = x, y
    while s > 0:
        rx = 1 if (tx & s) > 0 else 0
        ry = 1 if (ty & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                tx = n - 1 - tx
                ty = n - 1 - ty
            tx, ty = ty, tx
        s >>= 1
    return acc + d


def _encode_pmtiles_dir(entries: List[Tuple[int, int, int, int]]) -> bytes:
    out = bytearray()
    out += _varint(len(entries))
    last_id = 0
    for tid, _, _, _ in entries:
        out += _varint(tid - last_id)
        last_id = tid
    for _, _, _, rlen in entries:
        out += _varint(rlen)
    for _, _, length, _ in entries:
        out += _varint(length)
    prev_end = -1
    for i, (_, offset, length, _) in enumerate(entries):
        out += _varint(0) if (i > 0 and offset == prev_end) else _varint(offset + 1)
        prev_end = offset + length
    return bytes(out)


def _write_pmtiles_archive(
    dst_path: Path,
    tiles_dict: Dict[int, bytes],
    tile_type: int,
    tile_compression: int,
    z_min: int,
    z_max: int,
    bounds: Tuple[float, float, float, float],
    meta_obj: dict,
) -> Optional[Path]:
    if not tiles_dict:
        return None
    sorted_tids = sorted(tiles_dict.keys())
    tile_data = bytearray()
    dir_entries: List[Tuple[int, int, int, int]] = []
    for tid in sorted_tids:
        blob = tiles_dict[tid]
        offset = len(tile_data)
        tile_data += blob
        dir_entries.append((tid, offset, len(blob), 1))

    root_dir_gz = gzip.compress(_encode_pmtiles_dir(dir_entries), compresslevel=6)
    meta_gz = gzip.compress(json.dumps(meta_obj, separators=(",", ":")).encode("utf-8"), compresslevel=6)

    root_off = 127
    meta_off = root_off + len(root_dir_gz)
    leaf_off = meta_off + len(meta_gz)
    lon_min, lat_min, lon_max, lat_max = bounds
    cx = (lon_min + lon_max) * 0.5
    cy = (lat_min + lat_max) * 0.5
    cz = min(z_max, max(z_min, (z_min + z_max) // 2))

    header = struct.pack(
        "<7sBQQQQQQQQQQQBBBBBBiiiiBii",
        b"PMTiles", 3,
        root_off, len(root_dir_gz),
        meta_off, len(meta_gz),
        leaf_off, 0,
        leaf_off, len(tile_data),
        len(sorted_tids), len(sorted_tids), len(sorted_tids),
        1, 2, tile_compression, tile_type,
        z_min, max(z_min, z_max),
        int(round(lon_min * 1e7)), int(round(lat_min * 1e7)),
        int(round(lon_max * 1e7)), int(round(lat_max * 1e7)),
        cz, int(round(cx * 1e7)), int(round(cy * 1e7)),
    )
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "wb") as fout:
        fout.write(header)
        fout.write(root_dir_gz)
        fout.write(meta_gz)
        fout.write(tile_data)
    return dst_path


def _mvt_commands(gtype: int, parts: List[List[Tuple[int, int]]]) -> List[int]:
    cmds: List[int] = []
    cx = cy = 0
    if gtype == 1:
        pts = [p for r in parts for p in r]
        if not pts:
            return []
        cmds.append(1 | (len(pts) << 3))
        for x, y in pts:
            cmds.append(_zigzag(x - cx))
            cmds.append(_zigzag(y - cy))
            cx, cy = x, y
        return cmds
    for ring in parts:
        simp: List[Tuple[int, int]] = []
        for pt in ring:
            if not simp or pt != simp[-1]:
                simp.append(pt)
        if gtype == 2:
            if len(simp) < 2:
                continue
            cmds.extend([1 | (1 << 3), _zigzag(simp[0][0] - cx), _zigzag(simp[0][1] - cy)])
            cx, cy = simp[0]
            cmds.append(2 | ((len(simp) - 1) << 3))
            for x, y in simp[1:]:
                cmds.extend([_zigzag(x - cx), _zigzag(y - cy)])
                cx, cy = x, y
        elif gtype == 3:
            if len(simp) >= 2 and simp[0] == simp[-1]:
                simp = simp[:-1]
            if len(simp) < 3:
                continue
            cmds.extend([1 | (1 << 3), _zigzag(simp[0][0] - cx), _zigzag(simp[0][1] - cy)])
            cx, cy = simp[0]
            cmds.append(2 | ((len(simp) - 1) << 3))
            for x, y in simp[1:]:
                cmds.extend([_zigzag(x - cx), _zigzag(y - cy)])
                cx, cy = x, y
            cmds.append(7 | (1 << 3))
    return cmds


def export_vector_pmtiles(
    features_wgs84: Sequence[dict],
    dst_pmtiles: Path,
    layer_name: str,
    min_zoom: int = 10,
    max_zoom: int = 16,
) -> Optional[Path]:
    """Encode WGS84 GeoJSON features into a PMTiles v3 MVT archive."""
    parsed = []
    g_minx = g_miny = 1e9
    g_maxx = g_maxy = -1e9
    for f in features_wgs84:
        g = f.get("geometry") or {}
        gt = g.get("type", "")
        co = g.get("coordinates")
        if not co:
            continue
        if gt == "Point":
            mt, parts = 1, [[(float(co[0]), float(co[1]))]]
        elif gt == "MultiPoint":
            mt, parts = 1, [[(float(c[0]), float(c[1])) for c in co]]
        elif gt == "LineString":
            mt, parts = 2, [[(float(c[0]), float(c[1])) for c in co]]
        elif gt == "MultiLineString":
            mt, parts = 2, [[(float(c[0]), float(c[1])) for c in ln] for ln in co if ln]
        elif gt == "Polygon":
            mt, parts = 3, [[(float(c[0]), float(c[1])) for c in r] for r in co if r]
        elif gt == "MultiPolygon":
            mt, parts = 3, [[(float(c[0]), float(c[1])) for c in r] for poly in co for r in poly if r]
        else:
            continue
        bx0 = by0 = 1e9
        bx1 = by1 = -1e9
        for part in parts:
            for x, y in part:
                if x < bx0: bx0 = x
                if x > bx1: bx1 = x
                if y < by0: by0 = y
                if y > by1: by1 = y
        if bx0 > bx1:
            continue
        parsed.append((mt, (bx0, by0, bx1, by1), parts, f.get("properties") or {}))
        g_minx, g_miny = min(g_minx, bx0), min(g_miny, by0)
        g_maxx, g_maxy = max(g_maxx, bx1), max(g_maxy, by1)

    if not parsed:
        return None

    tiles_dict: Dict[int, bytes] = {}
    for z in range(min_zoom, max_zoom + 1):
        buckets: Dict[Tuple[int, int], list] = {}
        stride = max(1, 1 << max(0, max_zoom - 2 - z))
        for mt, (bx0, by0, bx1, by1), parts, props in parsed:
            tx0, ty1 = _lonlat_to_tile_xy(bx0, by0, z)
            tx1, ty0 = _lonlat_to_tile_xy(bx1, by1, z)
            if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 256:
                continue
            for tx in range(tx0, tx1 + 1):
                for ty in range(ty0, ty1 + 1):
                    px_parts = []
                    for part in parts:
                        pts = part if (stride == 1 or mt == 1 or len(part) <= 4) else (part[::stride] + [part[-1]])
                        px_parts.append([_lonlat_to_px(lon, lat, z, tx, ty) for lon, lat in pts])
                    buckets.setdefault((tx, ty), []).append((mt, px_parts, props))

        for (tx, ty), tfeats in buckets.items():
            keys: List[str] = []
            k_idx: Dict[str, int] = {}
            vals: List[bytes] = []
            v_idx: Dict[bytes, int] = {}
            f_msgs: List[bytes] = []
            for fid, (mt, px_parts, props) in enumerate(tfeats, 1):
                cmds = _mvt_commands(mt, px_parts)
                if not cmds:
                    continue
                tags: List[int] = []
                for k, v in props.items():
                    if v is None or str(k).startswith("_"):
                        continue
                    if k not in k_idx:
                        k_idx[k] = len(keys)
                        keys.append(str(k))
                    vb = _mvt_val(v)
                    if vb not in v_idx:
                        v_idx[vb] = len(vals)
                        vals.append(vb)
                    tags.extend([k_idx[k], v_idx[vb]])
                fb = bytearray(_pb_varint(1, fid))
                if tags:
                    fb += _pb_bytes(2, b"".join(_varint(t) for t in tags))
                fb += _pb_varint(3, mt)
                fb += _pb_bytes(4, b"".join(_varint(c) for c in cmds))
                f_msgs.append(bytes(fb))
            if not f_msgs:
                continue
            lb = bytearray(_pb_varint(15, 2))
            lb += _pb_bytes(1, layer_name.encode("utf-8"))
            for fm in f_msgs:
                lb += _pb_bytes(2, fm)
            for k in keys:
                lb += _pb_bytes(3, k.encode("utf-8"))
            for vb in vals:
                lb += _pb_bytes(4, vb)
            lb += _pb_varint(5, 4096)
            raw_mvt = _pb_bytes(3, bytes(lb))
            tiles_dict[_zxy_to_pmtiles_id(z, tx, ty)] = gzip.compress(raw_mvt, compresslevel=6)

    meta_obj = {
        "name": layer_name,
        "format": "pbf",
        "vector_layers": [{"id": layer_name, "minzoom": min_zoom, "maxzoom": max_zoom, "fields": {}}],
    }
    return _write_pmtiles_archive(dst_pmtiles, tiles_dict, 1, 2, min_zoom, max_zoom, (g_minx, g_miny, g_maxx, g_maxy), meta_obj)


# =============================================================================
# COG + Raster PMTiles via GDAL (native in QGIS) or rasterio
# =============================================================================

def convert_raster_to_cog_gdal(src_path: Path, dst_cog: Path) -> Optional[Path]:
    """Convert any GDAL-readable raster to a Cloud-Optimized GeoTIFF (512x512 + overviews)."""
    dst_cog = Path(dst_cog)
    dst_cog.parent.mkdir(parents=True, exist_ok=True)
    try:
        from osgeo import gdal
        gdal.UseExceptions()
        opts = gdal.TranslateOptions(
            format="COG",
            creationOptions=[
                "BLOCKSIZE=512",
                "COMPRESS=DEFLATE",
                "OVERVIEWS=IGNORE_EXISTING",
                "OVERVIEW_RESAMPLING=AVERAGE",
                "BIGTIFF=IF_SAFER",
            ],
        )
        ds = gdal.Translate(str(dst_cog), str(src_path), options=opts)
        ds = None
        return dst_cog if dst_cog.is_file() else None
    except Exception:
        pass
    try:
        import rasterio
        from rasterio.shutil import copy as rio_copy
        with rasterio.open(src_path) as src:
            rio_copy(src, str(dst_cog), driver="COG", BLOCKSIZE=512, COMPRESS="DEFLATE", OVERVIEWS="IGNORE_EXISTING", OVERVIEW_RESAMPLING="AVERAGE")
        return dst_cog if dst_cog.is_file() else None
    except Exception:
        return None


def export_raster_pmtiles_gdal(src_path: Path, dst_pmtiles: Path, mode: str = "auto") -> Optional[Path]:
    """Build a WebP PMTiles v3 raster pyramid using GDAL/NumPy/PIL (or QImage fallback)."""
    try:
        import numpy as np
        from osgeo import gdal
        gdal.UseExceptions()
    except Exception:
        return None

    try:
        from PIL import Image
    except Exception:
        Image = None

    if Image is None:
        return None

    low = src_path.name.lower()
    if mode == "auto":
        if "hillshade" in low or "_shd" in low:
            mode = "hillshade"
        elif any(k in low for k in ("dtm", "dsm", "dem", "chm")):
            mode = "elevation"
        else:
            mode = "rgb"

    ORIGIN = 20037508.342789244

    def _m2ll(mx: float, my: float) -> Tuple[float, float]:
        lon = (mx / ORIGIN) * 180.0
        lat = (180.0 / math.pi) * (2.0 * math.atan(math.exp((my / ORIGIN) * math.pi)) - math.pi / 2.0)
        return lon, lat

    vrt = gdal.Warp("", str(src_path), format="VRT", dstSRS="EPSG:3857", resampleAlg=gdal.GRA_Bilinear)
    if vrt is None:
        return None
    gt = vrt.GetGeoTransform()
    w, h = vrt.RasterXSize, vrt.RasterYSize
    left, top = gt[0], gt[3]
    right = left + w * gt[1]
    bottom = top + h * gt[5]
    if right <= left or top <= bottom:
        return None

    lon_min, lat_min = _m2ll(left, bottom)
    lon_max, lat_max = _m2ll(right, top)
    gsd_m = max(0.05, min(abs(gt[1]), abs(gt[5])))
    z_max = max(13, min(19, int(round(math.log2(156543.03392804097 / gsd_m)))))
    z_min = max(10, z_max - 5)

    n_bands = vrt.RasterCount
    is_rgb = (n_bands >= 3 and mode == "rgb")
    nodata = vrt.GetRasterBand(1).GetNoDataValue()

    vmin, vmax = 0.0, 255.0
    if not is_rgb and mode == "elevation":
        ov = vrt.GetRasterBand(1).ReadAsArray(buf_xsize=min(512, w), buf_ysize=min(512, h)).astype(np.float32)
        m = np.isfinite(ov) & (ov > -5000.0) & (ov < 9000.0)
        if nodata is not None:
            m &= (ov != nodata)
        if np.any(m):
            vmin = float(np.percentile(ov[m], 2.0))
            vmax = float(np.percentile(ov[m], 98.0))
            if vmax <= vmin:
                vmax = vmin + 1.0

    stops = np.array([
        [0.00, 34, 120, 34], [0.22, 120, 185, 60], [0.48, 230, 215, 140],
        [0.70, 180, 110, 50], [0.86, 120, 70, 35], [0.95, 175, 180, 185], [1.00, 255, 255, 255],
    ], dtype=np.float32)

    tiles_dict: Dict[int, bytes] = {}
    for z in range(z_min, z_max + 1):
        n_t = 1 << z
        span = (2.0 * ORIGIN) / n_t
        tx0 = max(0, min(n_t - 1, int(math.floor((left + ORIGIN) / span))))
        tx1 = max(0, min(n_t - 1, int(math.floor((right + ORIGIN) / span))))
        ty0 = max(0, min(n_t - 1, int(math.floor((ORIGIN - top) / span))))
        ty1 = max(0, min(n_t - 1, int(math.floor((ORIGIN - bottom) / span))))
        if len(tiles_dict) + (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 10_000:
            z_max = z - 1
            break
        for tx in range(tx0, tx1 + 1):
            minx = -ORIGIN + tx * span
            maxx = minx + span
            for ty in range(ty0, ty1 + 1):
                maxy = ORIGIN - ty * span
                miny = maxy - span
                tile_ds = gdal.Warp(
                    "", vrt, format="MEM", width=256, height=256,
                    outputBounds=(minx, miny, maxx, maxy),
                    dstSRS="EPSG:3857", resampleAlg=gdal.GRA_Bilinear,
                )
                if tile_ds is None:
                    continue
                if is_rgb:
                    r = tile_ds.GetRasterBand(1).ReadAsArray()
                    g = tile_ds.GetRasterBand(2).ReadAsArray()
                    b = tile_ds.GetRasterBand(3).ReadAsArray()
                    if n_bands >= 4:
                        a = tile_ds.GetRasterBand(4).ReadAsArray()
                    else:
                        a = np.where((r > 0) | (g > 0) | (b > 0), 255, 0).astype(np.uint8)
                    rgba = np.dstack((r.astype(np.uint8), g.astype(np.uint8), b.astype(np.uint8), a.astype(np.uint8)))
                else:
                    b1 = tile_ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
                    valid = np.isfinite(b1)
                    if nodata is not None:
                        valid &= (b1 != nodata)
                    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                    if mode == "hillshade":
                        valid &= (b1 > 0)
                        g8 = np.clip(b1, 0, 255).astype(np.uint8)
                        rgba[valid, 0] = g8[valid]
                        rgba[valid, 1] = g8[valid]
                        rgba[valid, 2] = g8[valid]
                        rgba[valid, 3] = 255
                    else:
                        valid &= (b1 > -5000.0) & (b1 < 9000.0) & (b1 != 0)
                        if np.any(valid):
                            t = np.clip((b1[valid] - vmin) / max(1e-3, vmax - vmin), 0.0, 1.0)
                            rgba[valid, 0] = np.interp(t, stops[:, 0], stops[:, 1]).astype(np.uint8)
                            rgba[valid, 1] = np.interp(t, stops[:, 0], stops[:, 2]).astype(np.uint8)
                            rgba[valid, 2] = np.interp(t, stops[:, 0], stops[:, 3]).astype(np.uint8)
                            rgba[valid, 3] = 255
                tile_ds = None
                if not np.any(rgba[..., 3] > 0):
                    continue
                buf = io.BytesIO()
                Image.fromarray(rgba, mode="RGBA").save(buf, format="WEBP", quality=85, method=4)
                tiles_dict[_zxy_to_pmtiles_id(z, tx, ty)] = buf.getvalue()

    vrt = None
    meta_obj = {"name": dst_pmtiles.stem, "format": "webp", "type": "overlay"}
    return _write_pmtiles_archive(dst_pmtiles, tiles_dict, 4, 1, z_min, max(z_min, z_max), (lon_min, lat_min, lon_max, lat_max), meta_obj)


# =============================================================================
# GeoDataCloud API Client + Parallel Resumable Uploader
# =============================================================================

class GeoDataCloudClient:
    """Authenticates, creates/updates projects, and uploads assets in parallel with retries."""

    def __init__(self, server_url: str = DEFAULT_SERVER_URL, access_token: str = ""):
        self.server_url = server_url.strip().rstrip("/")
        self.access_token = access_token.strip()
        self.user_email = ""
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def login(self, email: str, password: str) -> str:
        resp = self.session.post(
            f"{self.server_url}/api/v1/auth/login",
            data={"username": email, "password": password},
            timeout=20,
        )
        resp.raise_for_status()
        body = resp.json()
        self.access_token = body.get("access_token", "")
        self.user_email = email
        return self.access_token

    def _auth_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.access_token}"} if self.access_token else {}

    def register_project(
        self,
        project_name: str,
        description: str = "",
        make_public: bool = True,
        qc_summary: Optional[dict] = None,
    ) -> dict:
        data = {
            "project_name": project_name,
            "description": description or f"Published from GIS ({project_name})",
            "total_tiles": 0,
            "processed_tiles": 0,
            "status": "completed",
            "qc_summary_json": json.dumps(qc_summary or {}),
            "make_public": make_public,
            "user_email": self.user_email,
        }
        resp = self.session.post(
            f"{self.server_url}/api/v1/projects/publish",
            data=data,
            headers=self._auth_headers(),
            timeout=25,
        )
        resp.raise_for_status()
        res = resp.json()
        share_path = res.get("share_url", "")
        res["full_share_url"] = share_path if share_path.startswith("http") else f"{self.server_url}{share_path}"
        up = res.get("upload_url") or f"/api/v1/projects/{res.get('project_id')}/upload-asset"
        res["full_upload_url"] = up if up.startswith("http") else f"{self.server_url}{up}"
        return res

    def trigger_server_3dtiles(self, project_id: int) -> None:
        try:
            self.session.post(
                f"{self.server_url}/api/v1/projects/{project_id}/build-3dtiles",
                headers=self._auth_headers(),
                timeout=15,
            )
        except Exception:
            pass

    def upload_batch(
        self,
        upload_url: str,
        tasks: Sequence[Tuple[str, str, str, str, object, str]],
        max_workers: int = 8,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[int, List[Tuple[str, str]]]:
        """
        Upload tasks in parallel with exponential-backoff retry.
        Each task: (label, asset_type, target_folder, filename, path_or_bytes, mime_type)
        """
        total = len(tasks)
        if total == 0:
            return 0, []

        def _upload_one(task):
            label, atype, tfolder, fname, src, mime = task
            form = {"asset_type": atype}
            if tfolder:
                form["target_folder"] = tfolder
                form["rel_path"] = f"{tfolder}/{fname}"
            headers = {} if (":9000" in upload_url) else self._auth_headers()
            last_exc = None
            for attempt in range(len(RETRY_DELAYS) + 1):
                try:
                    if isinstance(src, (bytes, bytearray)):
                        r = self.session.post(upload_url, data=form, files={"file": (fname, src, mime)}, headers=headers, timeout=240)
                    else:
                        with open(src, "rb", buffering=8 * 1024 * 1024) as fh:
                            r = self.session.post(upload_url, data=form, files={"file": (fname, fh, mime)}, headers=headers, timeout=600)
                    if r.status_code in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
                        time.sleep(RETRY_DELAYS[attempt])
                        continue
                    r.raise_for_status()
                    return label, None
                except Exception as exc:
                    last_exc = exc
                    if attempt < len(RETRY_DELAYS):
                        time.sleep(RETRY_DELAYS[attempt])
                        continue
                    return label, str(exc)
            return label, str(last_exc)

        done = 0
        ok = 0
        failed: List[Tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
            for label, err in pool.map(_upload_one, tasks):
                done += 1
                if err is None:
                    ok += 1
                else:
                    failed.append((label, err))
                if progress_cb:
                    progress_cb(done, total, f"{'Uploaded' if err is None else 'Failed'} {done}/{total}: {label}")
        return ok, failed

    # ── Bidirectional Cloud Project Sync & Download ──────────────────────

    def list_projects(self) -> List[dict]:
        """List all cloud projects accessible to the logged-in user."""
        resp = self.session.get(
            f"{self.server_url}/api/v1/projects/",
            headers=self._auth_headers(),
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []

    def find_project_by_name(self, project_name: str) -> Optional[dict]:
        """Return existing cloud project dict matching project_name (case-insensitive), or None."""
        target = project_name.strip().lower()
        try:
            for p in self.list_projects():
                if str(p.get("project_name", "")).strip().lower() == target:
                    return p
        except Exception:
            pass
        return None

    def _candidate_asset_urls(self, project: dict, rel_path: str) -> List[str]:
        pid = project.get("id") or project.get("project_id")
        clean = rel_path.replace("\\", "/").lstrip("/")
        q = _url_quote(clean, safe="/")
        urls: List[str] = []
        node = (project.get("storage_node_url") or "").strip().rstrip("/")
        if node:
            urls.append(f"{node}/assets/{pid}/{q}")
        urls.append(f"{self.server_url}/api/v1/projects/{pid}/assets/{q}")
        return urls

    def fetch_sync_manifest(self, project: Optional[dict]) -> dict:
        """Download sync/project_sync_manifest.json from a cloud project (empty dict if new)."""
        empty = {"version": 1, "project_type": "", "project_file_rel": "", "files": {}}
        if not project:
            return empty
        for url in self._candidate_asset_urls(project, "sync/project_sync_manifest.json"):
            try:
                headers = {} if (":9000" in url) else self._auth_headers()
                r = self.session.get(url, headers=headers, timeout=15)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict) and isinstance(data.get("files"), dict):
                        return data
            except Exception:
                continue
        return empty

    def download_cloud_project(
        self,
        project: dict,
        dest_dir: Path,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> dict:
        """
        Download a cloud GIS project (.qgz/.qgs/.aprx + all source_data layers) into dest_dir,
        skipping files that already match the cloud SHA-256 locally.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.fetch_sync_manifest(project)
        files_map: dict = manifest.get("files") or {}
        if not files_map:
            return {
                "success": False,
                "error": "No sync manifest found in this cloud project yet. Publish it from QGIS/ArcGIS first.",
                "project_file": None,
                "downloaded": 0,
                "skipped": 0,
                "failed": [],
            }

        items = list(files_map.items())
        total = len(items)
        downloaded = 0
        skipped = 0
        failed: List[Tuple[str, str]] = []

        def _dl_one(entry_tuple):
            local_rel, meta = entry_tuple
            cloud_rel = meta.get("cloud_rel") or local_rel
            expected_sha = meta.get("sha256", "")
            dst_path = (dest_dir / local_rel).resolve()
            if not str(dst_path).startswith(str(dest_dir.resolve())):
                return ("failed", local_rel, "Unsafe relative path")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if dst_path.is_file() and expected_sha and compute_file_sha256(dst_path) == expected_sha:
                return ("skipped", local_rel, None)

            last_err = "Not found on server or storage node"
            for url in self._candidate_asset_urls(project, cloud_rel):
                headers = {} if (":9000" in url) else self._auth_headers()
                try:
                    with self.session.get(url, headers=headers, stream=True, timeout=180) as r:
                        if r.status_code != 200:
                            last_err = f"HTTP {r.status_code}"
                            continue
                        tmp_p = dst_path.with_suffix(dst_path.suffix + ".part")
                        with open(tmp_p, "wb", buffering=4 * 1024 * 1024) as fout:
                            for chunk in r.iter_content(chunk_size=1024 * 512):
                                if chunk:
                                    fout.write(chunk)
                        tmp_p.replace(dst_path)
                        return ("downloaded", local_rel, None)
                except Exception as exc:
                    last_err = str(exc)
            return ("failed", local_rel, last_err)

        done = 0
        with ThreadPoolExecutor(max_workers=min(6, max(1, total))) as pool:
            for kind, rel, err in pool.map(_dl_one, items):
                done += 1
                if kind == "downloaded":
                    downloaded += 1
                elif kind == "skipped":
                    skipped += 1
                else:
                    failed.append((rel, str(err)))
                if progress_cb:
                    progress_cb(done, total, f"{kind.capitalize()} {done}/{total}: {rel}")

        proj_rel = manifest.get("project_file_rel", "")
        proj_file = (dest_dir / proj_rel) if proj_rel else None
        if proj_file and not proj_file.is_file():
            proj_file = None

        return {
            "success": len(failed) == 0,
            "project_file": proj_file,
            "manifest": manifest,
            "downloaded": downloaded,
            "skipped": skipped,
            "failed": failed,
        }


def compute_file_sha256(path: Path) -> str:
    """Fast streaming SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb", buffering=4 * 1024 * 1024) as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def diff_local_vs_manifest(
    local_files: Dict[str, Path],
    remote_manifest: dict,
) -> dict:
    """
    Compare local project files ({local_rel: Path}) against cloud sync manifest.
    Returns:
      {
        "new": [local_rel, ...],
        "modified": [local_rel, ...],
        "unchanged": [local_rel, ...],
        "hashes": {local_rel: {"size": int, "mtime": int, "sha256": str}},
      }
    """
    remote_files = (remote_manifest or {}).get("files") or {}
    new_list: List[str] = []
    mod_list: List[str] = []
    unchanged_list: List[str] = []
    hashes: Dict[str, dict] = {}

    for rel, fp in local_files.items():
        if not fp.is_file():
            continue
        st = fp.stat()
        size = int(st.st_size)
        mtime = int(st.st_mtime)
        rem = remote_files.get(rel)
        if rem is None:
            sha = compute_file_sha256(fp)
            hashes[rel] = {"size": size, "mtime": mtime, "sha256": sha}
            new_list.append(rel)
            continue

        # Fast path: identical size + mtime -> unchanged without re-hashing
        if int(rem.get("size", -1)) == size and int(rem.get("mtime", -1)) == mtime and rem.get("sha256"):
            hashes[rel] = {"size": size, "mtime": mtime, "sha256": rem["sha256"]}
            unchanged_list.append(rel)
            continue

        sha = compute_file_sha256(fp)
        hashes[rel] = {"size": size, "mtime": mtime, "sha256": sha}
        if sha == rem.get("sha256"):
            unchanged_list.append(rel)
        else:
            mod_list.append(rel)

    return {
        "new": new_list,
        "modified": mod_list,
        "unchanged": unchanged_list,
        "hashes": hashes,
    }
