"""
LiDAR Workbench — CRS (Coordinate Reference System) Module.

Handles CRS detection from LAS files, EPSG/WKT lookups via pyproj,
coordinate transformations, and Helmert/affine parameter estimation
from matching point pairs.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import pyproj
    from pyproj import CRS, Transformer
    from pyproj.crs import CompoundCRS
    from pyproj.enums import WktVersion
    try:
        pyproj.network.set_network_enabled(True)
    except Exception:
        pass
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False
    pyproj = None
    CRS = None
    CompoundCRS = None
    Transformer = None
    WktVersion = None

# Curated Vertical CRS (Height System) presets: (epsg_code, description)
# epsg_code == 0 means Ellipsoidal height (on the horizontal datum's ellipsoid).
VERTICAL_CRS_PRESETS: List[Tuple[int, str]] = [
    (0, "Ellipsoidal (same datum as Horizontal CRS — no geoid)"),
    (5773, "EGM96 height (Global)"),
    (3855, "EGM2008 height (Global)"),
    (7837, "DHHN2016 height (Germany — GCG2016)"),
    (5778, "GHA height (Austria — BEV Höhengrid + Geoid)"),
    (9274, "EVRF2000 Austria height (Austria — BEV Geoid)"),
    (5610, "HVRS71 height (Croatia)"),
    (8690, "SVS2010 height (Slovenia)"),
    (5728, "LN02 height (Switzerland)"),
    (5705, "Baltic 1977 height (Central / Eastern Europe)"),
    (5621, "EVRF2007 height (Europe)"),
    (5703, "NAVD88 height (North America)"),
    (6647, "CGVD2013 height (Canada)"),
]

# Standard regional Vertical CRS associated with national horizontal projections
_HORIZONTAL_TO_DEFAULT_VERTICAL: dict[int, int] = {
    # Austria MGI -> GHA height (BEV)
    31254: 5778, 31255: 5778, 31256: 5778, 31257: 5778, 31258: 5778, 31259: 5778,
    31284: 5778, 31285: 5778, 31286: 5778, 31287: 5778,
    # Croatia HTRS96 -> HVRS71 height
    3765: 5610,
    # Slovenia D96/TM -> SVS2010 height
    3794: 8690,
    # Switzerland LV95 / LV03 -> LN02 height
    2056: 5728, 21781: 5728,
    # Czechia / Slovakia S-JTSK -> Baltic 1977 height
    5514: 5705, 5513: 5705,
}


def suggest_vertical_epsg(horizontal_epsg: Optional[int]) -> int:
    """Return the standard regional vertical EPSG for a horizontal CRS (0 = Ellipsoidal)."""
    if horizontal_epsg is None:
        return 0
    return _HORIZONTAL_TO_DEFAULT_VERTICAL.get(int(horizontal_epsg), 0)

try:
    import laspy
    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False
    laspy = None

logger = logging.getLogger("lidar_workbench.crs")


# ── CRS detection from LAS ─────────────────────────────────────────


def read_crs_from_las(path: str | Path) -> Optional[str]:
    """
    Extract the CRS WKT string from a LAS/LAZ file header.

    Supports all standard LAS CRS encodings:
      1. ``laspy`` native ``header.parse_crs()`` (handles OGC WKT VLR 2112,
         GeoTIFF GeoKeys VLRs 34735/34736/34737, and LAS 1.4 EVLRs).
      2. Raw VLR / EVLR scan for record_id=2112 (OGC WKT Coordinate System).

    Args:
        path: Path to a LAS or LAZ file.

    Returns:
        WKT string if found, ``None`` otherwise.
    """
    if not HAS_LASPY:
        logger.warning("laspy not available — cannot read CRS from LAS")
        return None

    path = Path(path)
    if not path.is_file():
        return None

    try:
        with laspy.open(str(path)) as reader:
            # 1. Preferred: laspy native CRS parser (decodes GeoTIFF 34735 + WKT 2112 + EVLRs)
            if hasattr(reader.header, "parse_crs"):
                try:
                    parsed = reader.header.parse_crs()
                    if parsed is not None:
                        wkt_str = parsed.to_wkt(WktVersion.WKT2_2019) if WktVersion else parsed.to_wkt()
                        if wkt_str and wkt_str.strip():
                            return wkt_str.strip()
                except Exception:
                    pass

            # 2. Fallback: raw VLR & EVLR scan for OGC WKT (record_id 2112)
            all_vlrs = list(getattr(reader.header, "vlrs", []) or [])
            try:
                all_vlrs.extend(list(getattr(reader.header, "evlrs", []) or []))
            except Exception:
                pass
            for vlr in all_vlrs:
                if hasattr(vlr, 'record_id') and vlr.record_id == 2112:
                    raw = getattr(vlr, 'record_data', None)
                    if raw is None:
                        raw = getattr(vlr, 'body', None)
                    if raw is not None:
                        txt = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else str(raw)
                        txt = txt.rstrip('\x00').strip()
                        if txt:
                            return txt
    except Exception:
        logger.debug("Could not read CRS from LAS VLR", exc_info=True)
    return None


def read_crs_from_las_directory(
    directory: str | Path,
) -> dict[str, Optional[str]]:
    """
    Extract CRS from every LAS/LAZ file in a directory.

    Args:
        directory: Path containing LAS/LAZ files.

    Returns:
        ``{filename: crs_wkt}`` mapping.
    """
    directory = Path(directory)
    results: dict[str, Optional[str]] = {}
    for f in sorted(directory.glob("*.las")) + sorted(directory.glob("*.laz")):
        crs = read_crs_from_las(f)
        results[f.name] = crs
    return results


def wkt_to_epsg(wkt: str) -> Optional[int]:
    """
    Try to extract an EPSG code from a WKT string using pyproj.

    Args:
        wkt: OGC WKT coordinate system string.

    Returns:
        EPSG code (e.g. 32633), or ``None`` if not determinable.
    """
    if not HAS_PYPROJ:
        logger.warning("pyproj not available — cannot resolve EPSG from WKT")
        return None
    try:
        crs = CRS.from_wkt(wkt)
        code = crs.to_epsg()
        return int(code) if code is not None else None
    except Exception:
        return None


def epsg_to_wkt(epsg: int, version: str = "WKT2_2019") -> Optional[str]:
    """
    Convert an EPSG code to a WKT string.

    Args:
        epsg:    EPSG code (e.g. 4326, 32633).
        version: ``"WKT1_GDAL"`` or ``"WKT2_2019"``.

    Returns:
        WKT string, or ``None`` on failure.
    """
    if not HAS_PYPROJ:
        return None
    try:
        crs = CRS.from_epsg(epsg)
        wkt_version = getattr(WktVersion, version, WktVersion.WKT2_2019)
        return crs.to_wkt(wkt_version)
    except Exception:
        return None


def get_crs_info(wkt_or_epsg: str | int) -> dict:
    """
    Return a human-readable information dict about a CRS.

    Args:
        wkt_or_epsg: WKT string or EPSG code.

    Returns:
        Dict with keys: ``name``, ``epsg``, ``wkt``, ``type``, ``unit``.
    """
    info: dict = {"name": "Unknown", "epsg": None, "wkt": "", "type": "", "unit": ""}
    if not HAS_PYPROJ:
        return info

    try:
        if isinstance(wkt_or_epsg, int):
            crs = CRS.from_epsg(wkt_or_epsg)
        else:
            crs = CRS.from_wkt(wkt_or_epsg)
        info["name"] = crs.name or "Unknown"
        info["epsg"] = crs.to_epsg()
        info["wkt"] = crs.to_wkt(WktVersion.WKT2_2019) if WktVersion else ""
        info["type"] = "Projected" if crs.is_projected else "Geographic" if crs.is_geographic else "Other"
        info["unit"] = crs.axis_info[0].unit_name if crs.axis_info else ""
    except Exception:
        pass
    return info


_EPSG_DB_CACHE: Optional[list[dict]] = None


def _get_epsg_db_cache() -> list[dict]:
    """Lazily load and cache all official EPSG horizontal/compound CRSs from pyproj."""
    global _EPSG_DB_CACHE
    if _EPSG_DB_CACHE is not None:
        return _EPSG_DB_CACHE
    items: list[dict] = []
    if HAS_PYPROJ:
        try:
            from pyproj.database import query_crs_info
            for info in query_crs_info(auth_name="EPSG", allow_deprecated=False):
                t_name = str(getattr(info.type, "name", info.type)).upper()
                if "VERTICAL" in t_name:
                    continue
                if "PROJECTED" in t_name:
                    kind = "Projected"
                elif "GEOGRAPHIC" in t_name:
                    kind = "Geographic"
                elif "COMPOUND" in t_name:
                    kind = "Compound"
                else:
                    kind = "Other"
                code_int = int(info.code)
                area_txt = str(getattr(info, "area_of_use", None).name if getattr(info, "area_of_use", None) else "")
                items.append({
                    "epsg": code_int,
                    "code_str": str(code_int),
                    "name": info.name,
                    "name_lower": info.name.lower(),
                    "area_lower": area_txt.lower(),
                    "type": kind,
                })
        except Exception as exc:
            logger.debug("Failed to build pyproj EPSG cache: %s", exc)
    _EPSG_DB_CACHE = items
    return items


def get_epsg_suggestions(search: str, limit: int = 30) -> list[dict]:
    """
    Search pyproj's full EPSG database (~7,000+ codes) by EPSG number, CRS name,
    or country/area of use (e.g. "3765", "Croatia", "HTRS96", "UTM 33").

    Args:
        search: Substring or EPSG number to match.
        limit:  Max results.

    Returns:
        List of ``{"epsg": int, "name": str, "type": str}`` dicts.
    """
    results: list[dict] = []
    seen: set[int] = set()
    q = search.strip().lower()
    if q.startswith("epsg:"):
        q = q[5:].strip()

    # 1. Exact numeric EPSG lookup first (even for deprecated/compound codes)
    if HAS_PYPROJ and q.isdigit():
        try:
            code_num = int(q)
            c_obj = CRS.from_epsg(code_num)
            kind = "Projected" if c_obj.is_projected else "Geographic" if c_obj.is_geographic else "Other"
            results.append({"epsg": code_num, "name": c_obj.name or f"EPSG:{code_num}", "type": kind})
            seen.add(code_num)
        except Exception:
            pass

    # 2. Full pyproj EPSG registry search (code prefix, name match, area/country match)
    db_items = _get_epsg_db_cache()
    if db_items and q:
        tokens = [tok for tok in q.split() if tok]
        # Pass A: code starts with query or all tokens in CRS name
        for it in db_items:
            if len(results) >= limit:
                break
            code = it["epsg"]
            if code in seen:
                continue
            if it["code_str"].startswith(q) or all(tok in it["name_lower"] for tok in tokens):
                results.append({"epsg": code, "name": it["name"], "type": it["type"]})
                seen.add(code)
        # Pass B: match against country / area_of_use (e.g. "croatia", "austria", "slovenia")
        if len(results) < limit:
            for it in db_items:
                if len(results) >= limit:
                    break
                code = it["epsg"]
                if code in seen:
                    continue
                hay = f"{it['code_str']} {it['name_lower']} {it['area_lower']}"
                if all(tok in hay for tok in tokens):
                    results.append({"epsg": code, "name": it["name"], "type": it["type"]})
                    seen.add(code)
        if results:
            return results[:limit]

    # 3. Quick presets fallback (used when search is empty or pyproj unavailable)
    _COMMON_EPSG = {
        4326: "WGS 84",
        4269: "NAD83",
        3035: "ETRS89-extended / LAEA Europe",
        32632: "WGS 84 / UTM zone 32N",
        32633: "WGS 84 / UTM zone 33N",
        32634: "WGS 84 / UTM zone 34N",
        25832: "ETRS89 / UTM zone 32N",
        25833: "ETRS89 / UTM zone 33N",
        25834: "ETRS89 / UTM zone 34N",
        31254: "MGI / Austria GK East",
        31255: "MGI / Austria GK Central",
        31256: "MGI / Austria GK West",
        3765: "HTRS96 / Croatia TM",
        3794: "Slovenia 1996 / Slovene National Grid",
        5514: "S-JTSK / Krovak East North",
        23700: "HD72 / EOV (Hungary)",
        2056: "CH1903+ / LV95",
        21781: "CH1903 / LV03",
        2154: "RGF93 v1 / Lambert-93",
        27700: "OSGB36 / British National Grid",
        28992: "Amersfoort / RD New",
        3003: "Monte Mario / Italy zone 1",
        3004: "Monte Mario / Italy zone 2",
        3857: "WGS 84 / Pseudo-Mercator",
    }
    for code, name in _COMMON_EPSG.items():
        if len(results) >= limit:
            break
        if code in seen:
            continue
        if not q or q in name.lower() or q in str(code):
            results.append({"epsg": code, "name": name, "type": "Projected"})
            seen.add(code)
    return results


# ── Coordinate transformation ──────────────────────────────────────


def build_compound_crs(
    horizontal_crs: str | int | "CRS",
    vertical_epsg: Optional[int] = None,
) -> "CRS":
    """
    Build a 3D CRS from a horizontal CRS and an optional vertical EPSG code.

    - If ``vertical_epsg`` is ``None`` or ``<= 0``: promotes the horizontal CRS
      to 3D (ellipsoidal height) via ``.to_3d()`` so PROJ applies geoid shifts
      when transforming to/from orthometric/normal vertical datums.
    - If ``vertical_epsg > 0``: constructs a ``CompoundCRS`` combining the 2D
      horizontal component with ``CRS.from_epsg(vertical_epsg)``.
    """
    if not HAS_PYPROJ:
        raise RuntimeError("pyproj is required for CRS operations")

    if isinstance(horizontal_crs, CRS):
        h_crs = horizontal_crs
    elif isinstance(horizontal_crs, int):
        h_crs = CRS.from_epsg(horizontal_crs)
    elif isinstance(horizontal_crs, str) and horizontal_crs.upper().startswith("EPSG:"):
        h_crs = CRS.from_user_input(horizontal_crs)
    else:
        h_crs = CRS.from_wkt(horizontal_crs)

    # Extract 2D horizontal base if input is already compound or 3D
    if h_crs.is_compound and h_crs.sub_crs_list:
        h_base = h_crs.sub_crs_list[0]
    else:
        h_base = h_crs

    if vertical_epsg and int(vertical_epsg) > 0:
        v_crs = CRS.from_epsg(int(vertical_epsg))
        h_2d = h_base.to_2d() if hasattr(h_base, "to_2d") else h_base
        return CompoundCRS(name=f"{h_2d.name} + {v_crs.name}", components=[h_2d, v_crs])

    # Ellipsoidal height: promote to 3D so PROJ performs vertical geoid shifts
    if h_crs.is_compound:
        return h_base.to_3d()
    return h_crs.to_3d() if hasattr(h_crs, "to_3d") else h_crs


def make_compound_wkt(
    horizontal_crs: str | int,
    vertical_epsg: Optional[int] = None,
    version: str = "WKT2_2019",
) -> Optional[str]:
    """Return a WKT2 string for a horizontal + optional vertical CRS."""
    if not HAS_PYPROJ:
        return None
    try:
        if vertical_epsg and int(vertical_epsg) > 0:
            crs_obj = build_compound_crs(horizontal_crs, int(vertical_epsg))
        else:
            crs_obj = (
                CRS.from_epsg(horizontal_crs)
                if isinstance(horizontal_crs, int)
                else CRS.from_user_input(horizontal_crs)
            )
        wkt_version = getattr(WktVersion, version, WktVersion.WKT2_2019)
        return crs_obj.to_wkt(wkt_version)
    except Exception:
        return None


def extract_crs_components(wkt_or_crs: str | int) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(horizontal_epsg, vertical_epsg)`` from a CRS or WKT string."""
    if not HAS_PYPROJ or not wkt_or_crs:
        return None, None
    try:
        crs = CRS.from_epsg(wkt_or_crs) if isinstance(wkt_or_crs, int) else CRS.from_user_input(wkt_or_crs)
        if crs.is_compound and len(crs.sub_crs_list) >= 2:
            return crs.sub_crs_list[0].to_epsg(), crs.sub_crs_list[1].to_epsg()
        return crs.to_epsg(), None
    except Exception:
        return None, None


def get_vertical_epsg_suggestions(search: str, limit: int = 25) -> list[dict]:
    """Search pyproj's EPSG database for vertical CRS codes & ellipsoidal height options."""
    results: list[dict] = []
    search_lower = search.lower().strip()
    search_compact = search_lower.replace(" ", "").replace("-", "").replace("_", "")
    seen: set[int] = set()

    # Match Ellipsoidal option (code=0) when user searches ellipsoid/datum names (e.g. "Bessel", "ETRS 89", "WGS 84", "GRS80")
    ellip_keywords = ("ellipsoid", "bessel", "etrs89", "etrs", "wgs84", "wgs", "grs80", "mgi", "nogeoid", "datum")
    if not search_lower or any(k in search_compact or search_compact in k for k in ellip_keywords) or search_lower == "0":
        results.append({
            "epsg": 0,
            "name": "Ellipsoidal (same ellipsoid as Horizontal CRS: WGS84 / ETRS89 / Bessel 1841 — no geoid)",
            "type": "Ellipsoidal",
        })
        seen.add(0)

    for code, desc in VERTICAL_CRS_PRESETS:
        if code <= 0:
            continue
        desc_cmp = desc.lower().replace(" ", "").replace("-", "")
        if not search_lower or search_lower in desc.lower() or search_compact in desc_cmp or search_lower in str(code):
            results.append({"epsg": code, "name": desc, "type": "Vertical"})
            seen.add(code)

    if HAS_PYPROJ and search_lower and len(results) < limit:
        try:
            from pyproj.database import query_crs_info
            from pyproj.enums import PJType
            for info in query_crs_info(auth_name="EPSG", pj_types=[PJType.VERTICAL_CRS], allow_deprecated=False):
                if len(results) >= limit:
                    break
                code = int(info.code)
                if code in seen:
                    continue
                area_txt = str(getattr(info, "area_of_use", None).name if getattr(info, "area_of_use", None) else "").lower()
                name_low = info.name.lower()
                name_cmp = name_low.replace(" ", "").replace("-", "")
                if (
                    search_lower in name_low
                    or search_compact in name_cmp
                    or search_lower in str(code)
                    or search_lower in area_txt
                ):
                    results.append({"epsg": code, "name": info.name, "type": "Vertical"})
                    seen.add(code)
        except Exception:
            pass
    return results


def transform_coordinates(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: Optional[np.ndarray],
    source_crs: str | int,
    target_crs: str | int,
    source_vertical_epsg: Optional[int] = None,
    target_vertical_epsg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Transform point coordinates (X, Y, and optionally Z) between two CRS,
    including full 3D / vertical height-system transformations via PROJ grids.
    """
    if not HAS_PYPROJ:
        raise RuntimeError("pyproj is required for coordinate transformation")

    def _resolve_crs(crs_arg, v_epsg):
        if isinstance(crs_arg, CRS):
            base = crs_arg
        elif isinstance(crs_arg, int):
            base = CRS.from_epsg(crs_arg)
        elif isinstance(crs_arg, str) and crs_arg.upper().startswith("EPSG:"):
            base = CRS.from_user_input(crs_arg)
        else:
            base = CRS.from_wkt(crs_arg)
        if v_epsg is not None:
            return build_compound_crs(base, v_epsg)
        return base

    src = _resolve_crs(source_crs, source_vertical_epsg)
    dst = _resolve_crs(target_crs, target_vertical_epsg)

    # If either side is compound/3D and Z is supplied, promote the other side to 3D
    # so PROJ applies the geoid / vertical datum transformation instead of leaving Z unchanged.
    if zs is not None and len(zs) > 0:
        src_is_3d = src.is_compound or len(src.axis_info) >= 3
        dst_is_3d = dst.is_compound or len(dst.axis_info) >= 3
        if src_is_3d and not dst_is_3d and hasattr(dst, "to_3d"):
            dst = dst.to_3d()
        elif dst_is_3d and not src_is_3d and hasattr(src, "to_3d"):
            src = src.to_3d()

    transformer = Transformer.from_crs(src, dst, always_xy=True)
    if zs is not None and len(zs) > 0:
        out_x, out_y, out_z = transformer.transform(xs, ys, zs)
        return (
            np.asarray(out_x, dtype=np.float64),
            np.asarray(out_y, dtype=np.float64),
            np.asarray(out_z, dtype=np.float64),
        )
    else:
        out_x, out_y = transformer.transform(xs, ys)
        return (
            np.asarray(out_x, dtype=np.float64),
            np.asarray(out_y, dtype=np.float64),
            None,
        )


# ── Transformation parameter estimation from matching points ───────


def estimate_helmert_2d(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
) -> dict:
    """
    Estimate a 2-D Helmert (similarity) transformation from matching
    point pairs.

    ``target = scale * R(rotation) * source + translation``

    Uses least-squares with SVD for stable rotation estimation.

    Args:
        source_xy: ``(N, 2)`` source coordinates.
        target_xy: ``(N, 2)`` target coordinates.

    Returns:
        Dict with keys: ``scale``, ``rotation_deg``, ``tx``, ``ty``,
        ``rmse`` (root-mean-square error in target units).
    """
    n = len(source_xy)
    if n < 2:
        raise ValueError("At least 2 point pairs required")

    # Centroids
    src_mean = source_xy.mean(axis=0)
    tgt_mean = target_xy.mean(axis=0)

    # Demeaned
    src_dm = source_xy - src_mean
    tgt_dm = target_xy - tgt_mean

    # Scale
    src_rms = np.sqrt(np.mean(np.sum(src_dm ** 2, axis=1)))
    tgt_rms = np.sqrt(np.mean(np.sum(tgt_dm ** 2, axis=1)))
    if src_rms < 1e-15:
        raise ValueError("Source points are coincident")
    scale = tgt_rms / src_rms

    # Rotation via SVD of covariance matrix
    H = src_dm.T @ tgt_dm
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # Ensure proper rotation (det = +1)
    det = np.linalg.det(R)
    if det < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    rotation_deg = np.degrees(np.arctan2(R[1, 0], R[0, 0]))

    # Translation
    tx = tgt_mean[0] - scale * (R[0, 0] * src_mean[0] + R[0, 1] * src_mean[1])
    ty = tgt_mean[1] - scale * (R[1, 0] * src_mean[0] + R[1, 1] * src_mean[1])

    # Residuals
    transformed = scale * (source_xy @ R.T) + np.array([tx, ty])
    residuals = np.sqrt(np.sum((transformed - target_xy) ** 2, axis=1))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "scale": float(scale),
        "rotation_deg": float(rotation_deg),
        "tx": float(tx),
        "ty": float(ty),
        "rotation_matrix": R.tolist(),
        "rmse": rmse,
        "residuals": residuals.tolist(),
    }


def estimate_affine_2d(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
) -> dict:
    """
    Estimate a 6-parameter 2-D affine transformation from matching
    point pairs.

    ``target[0] = a*source[0] + b*source[1] + c``
    ``target[1] = d*source[0] + e*source[1] + f``

    Uses ordinary least squares.

    Args:
        source_xy: ``(N, 2)`` source coordinates.
        target_xy: ``(N, 2)`` target coordinates.

    Returns:
        Dict with keys: ``a``, ``b``, ``c``, ``d``, ``e``, ``f``,
        ``rmse``.
    """
    n = len(source_xy)
    if n < 3:
        raise ValueError("At least 3 point pairs required for affine")

    # Design matrix: [x, y, 1] per row
    A = np.column_stack((source_xy, np.ones(n)))
    # Solve for X: A @ [a, b, c]^T = target_x
    params_x, _, _, _ = np.linalg.lstsq(A, target_xy[:, 0], rcond=None)
    params_y, _, _, _ = np.linalg.lstsq(A, target_xy[:, 1], rcond=None)

    a, b, c = params_x[0], params_x[1], params_x[2]
    d, e, f = params_y[0], params_y[1], params_y[2]

    # Residuals
    pred_x = a * source_xy[:, 0] + b * source_xy[:, 1] + c
    pred_y = d * source_xy[:, 0] + e * source_xy[:, 1] + f
    residuals = np.sqrt((pred_x - target_xy[:, 0]) ** 2 + (pred_y - target_xy[:, 1]) ** 2)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "a": float(a), "b": float(b), "c": float(c),
        "d": float(d), "e": float(e), "f": float(f),
        "rmse": rmse,
        "residuals": residuals.tolist(),
    }


def apply_helmert_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a 2-D Helmert transformation to coordinates.

    Args:
        xs, ys: Point coordinates.
        params: Dict from :func:`estimate_helmert_2d`.

    Returns:
        ``(transformed_xs, transformed_ys)``.
    """
    R = np.array(params["rotation_matrix"])
    scale = params["scale"]
    tx, ty = params["tx"], params["ty"]
    xy = np.column_stack((xs, ys))
    transformed = scale * (xy @ R.T) + np.array([tx, ty])
    return transformed[:, 0], transformed[:, 1]


def apply_affine_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a 2-D affine transformation to coordinates.

    Args:
        xs, ys: Point coordinates.
        params: Dict from :func:`estimate_affine_2d`.

    Returns:
        ``(transformed_xs, transformed_ys)``.
    """
    a, b, c = params["a"], params["b"], params["c"]
    d, e, f = params["d"], params["e"], params["f"]
    tx = a * xs + b * ys + c
    ty = d * xs + e * ys + f
    return tx, ty


# ── 3-D Helmert (7-parameter similarity) ──────────────────────────


def estimate_helmert_3d(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
) -> dict:
    """
    Estimate a 7-parameter 3-D Helmert (similarity) transformation.

    ``target = scale * R * source + translation``

    where *R* is a 3×3 rotation matrix built from three Euler angles
    (applied in order Z → Y → X).  Uses SVD for robust rotation
    estimation (Kabsch algorithm).

    Args:
        source_xyz: ``(N, 3)`` source coordinates (X, Y, Z).
        target_xyz: ``(N, 3)`` target coordinates (X, Y, Z).

    Returns:
        Dict with keys: ``scale``, ``rotation_matrix`` (3×3),
        ``rotation_xyz_deg`` (Euler angles in degrees around X, Y, Z),
        ``tx``, ``ty``, ``tz``, ``rmse``, ``residuals``.
    """
    n = len(source_xyz)
    if n < 3:
        raise ValueError("At least 3 point pairs required for 3-D Helmert")

    src_mean = source_xyz.mean(axis=0)
    tgt_mean = target_xyz.mean(axis=0)

    src_dm = source_xyz - src_mean
    tgt_dm = target_xyz - tgt_mean

    # Scale
    src_rms = np.sqrt(np.mean(np.sum(src_dm ** 2, axis=1)))
    tgt_rms = np.sqrt(np.mean(np.sum(tgt_dm ** 2, axis=1)))
    if src_rms < 1e-15:
        raise ValueError("Source points are coincident")
    scale = tgt_rms / src_rms

    # Rotation via SVD of 3×3 covariance matrix
    H = src_dm.T @ tgt_dm  # 3×3
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Extract Euler angles (Z-Y-X convention, intrinsic)
    # R = Rz(rz) @ Ry(ry) @ Rx(rx)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-10:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0

    # Translation: T = tgt_mean - scale * R * src_mean
    src_rotated = (src_mean.reshape(1, 3) @ R.T).ravel()
    tx = tgt_mean[0] - scale * src_rotated[0]
    ty = tgt_mean[1] - scale * src_rotated[1]
    tz = tgt_mean[2] - scale * src_rotated[2]

    # Residuals
    transformed = scale * (source_xyz @ R.T) + np.array([tx, ty, tz])
    residuals = np.sqrt(np.sum((transformed - target_xyz) ** 2, axis=1))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "scale": float(scale),
        "rotation_matrix": R.tolist(),
        "rotation_xyz_deg": [float(np.degrees(rx)), float(np.degrees(ry)), float(np.degrees(rz))],
        "tx": float(tx), "ty": float(ty), "tz": float(tz),
        "rmse": rmse,
        "residuals": residuals.tolist(),
    }


def apply_helmert_3d(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a 7-parameter 3-D Helmert transformation.

    Args:
        xs, ys, zs: Point coordinates.
        params:     Dict from :func:`estimate_helmert_3d`.

    Returns:
        ``(transformed_xs, transformed_ys, transformed_zs)``.
    """
    R = np.array(params["rotation_matrix"])
    scale = params["scale"]
    tx, ty, tz = params["tx"], params["ty"], params["tz"]
    xyz = np.column_stack((xs, ys, zs))
    transformed = scale * (xyz @ R.T) + np.array([tx, ty, tz])
    return transformed[:, 0], transformed[:, 1], transformed[:, 2]


# ── 3-D affine (12-parameter) ─────────────────────────────────────


def estimate_affine_3d(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
) -> dict:
    """
    Estimate a 12-parameter 3-D affine transformation from matching
    point pairs.

    ``target[0] = a1*x + a2*y + a3*z + a4``
    ``target[1] = b1*x + b2*y + b3*z + b4``
    ``target[2] = c1*x + c2*y + c3*z + c4``

    Uses ordinary least squares.

    Args:
        source_xyz: ``(N, 3)`` source coordinates.
        target_xyz: ``(N, 3)`` target coordinates.

    Returns:
        Dict with keys: ``matrix`` (3×3), ``translation`` (3,),
        ``rmse``, ``residuals``.
    """
    n = len(source_xyz)
    if n < 4:
        raise ValueError("At least 4 point pairs required for 3-D affine")

    A = np.column_stack((source_xyz, np.ones(n)))  # (N, 4)
    params_x, _, _, _ = np.linalg.lstsq(A, target_xyz[:, 0], rcond=None)
    params_y, _, _, _ = np.linalg.lstsq(A, target_xyz[:, 1], rcond=None)
    params_z, _, _, _ = np.linalg.lstsq(A, target_xyz[:, 2], rcond=None)

    a1, a2, a3, a4 = params_x[0], params_x[1], params_x[2], params_x[3]
    b1, b2, b3, b4 = params_y[0], params_y[1], params_y[2], params_y[3]
    c1, c2, c3, c4 = params_z[0], params_z[1], params_z[2], params_z[3]

    pred_x = a1 * source_xyz[:, 0] + a2 * source_xyz[:, 1] + a3 * source_xyz[:, 2] + a4
    pred_y = b1 * source_xyz[:, 0] + b2 * source_xyz[:, 1] + b3 * source_xyz[:, 2] + b4
    pred_z = c1 * source_xyz[:, 0] + c2 * source_xyz[:, 1] + c3 * source_xyz[:, 2] + c4
    residuals = np.sqrt(
        (pred_x - target_xyz[:, 0]) ** 2
        + (pred_y - target_xyz[:, 1]) ** 2
        + (pred_z - target_xyz[:, 2]) ** 2
    )
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "matrix": [[float(a1), float(a2), float(a3)],
                    [float(b1), float(b2), float(b3)],
                    [float(c1), float(c2), float(c3)]],
        "translation": [float(a4), float(b4), float(c4)],
        "params": {
            "a1": float(a1), "a2": float(a2), "a3": float(a3), "a4": float(a4),
            "b1": float(b1), "b2": float(b2), "b3": float(b3), "b4": float(b4),
            "c1": float(c1), "c2": float(c2), "c3": float(c3), "c4": float(c4),
        },
        "rmse": rmse,
        "residuals": residuals.tolist(),
    }


def apply_affine_3d(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a 12-parameter 3-D affine transformation.

    Args:
        xs, ys, zs: Point coordinates.
        params:     Dict from :func:`estimate_affine_3d`.

    Returns:
        ``(transformed_xs, transformed_ys, transformed_zs)``.
    """
    M = np.array(params["matrix"])
    t = np.array(params["translation"])
    xyz = np.column_stack((xs, ys, zs))
    transformed = xyz @ M.T + t
    return transformed[:, 0], transformed[:, 1], transformed[:, 2]


# ── CRS round-trip helpers ─────────────────────────────────────────


def crs_to_las_vlr_wkt(crs_input: str | int) -> Optional[bytes]:
    """
    Convert a CRS input to a WKT string suitable for LAS VLR record 2112.

    Args:
        crs_input: WKT string or EPSG code.

    Returns:
        UTF-8 encoded WKT bytes, or ``None``.
    """
    if isinstance(crs_input, int):
        wkt = epsg_to_wkt(crs_input, version="WKT1_GDAL")
    else:
        wkt = crs_input
    return wkt.encode("utf-8") if wkt else None
