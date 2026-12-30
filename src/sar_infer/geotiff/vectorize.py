"""Georeferenced water/flood polygon vectorization with exact km² area and speckle filtering.

Converts binary Sentinel-1 SAR (σ⁰, λ ≈ 5.55 cm, θ) water masks into RFC 7946 GeoJSON
``FeatureCollection`` polygons, supporting both projected CRS (e.g. UTM ``EPSG:32650``)
and geographic CRS (e.g. ``EPSG:4326`` via WGS84 ellipsoidal geodesic integration).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from affine import Affine
import numpy as np
import pyproj
import rasterio.crs
import rasterio.features
from scipy import ndimage
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.validation import make_valid


def _orient_geometry(geom: Any) -> Any:
    """Apply RFC 7946 right-hand ring orientation (CCW exterior, CW interior holes)."""
    if isinstance(geom, Polygon):
        return orient(geom, sign=1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(poly, sign=1.0) for poly in geom.geoms if not poly.is_empty])
    if isinstance(geom, GeometryCollection):
        polys = [
            orient(part, sign=1.0)
            for part in geom.geoms
            if isinstance(part, Polygon) and not part.is_empty
        ]
        for part in geom.geoms:
            if isinstance(part, MultiPolygon):
                polys.extend(
                    orient(p, sign=1.0) for p in part.geoms if not p.is_empty
                )
        if not polys:
            return Polygon()
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    return geom


def _iter_polygons(geom: Any) -> list[Polygon]:
    """Extract non-empty ``Polygon`` parts from a Shapely geometry."""
    if isinstance(geom, Polygon):
        return [] if geom.is_empty else [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if not p.is_empty]
    if isinstance(geom, GeometryCollection):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_iter_polygons(g))
        return out
    return []


def _compute_area_and_perimeter_km(
    geom: Any,
    is_geographic: bool,
    geod: pyproj.Geod | None,
    linear_units_factor: float,
) -> tuple[float, float]:
    """Compute exact polygon area in ``km²`` and perimeter in ``km``."""
    polygons = _iter_polygons(geom)
    if not polygons:
        return 0.0, 0.0

    if is_geographic:
        assert geod is not None
        total_area_m2 = 0.0
        total_perim_m = 0.0
        for poly in polygons:
            ext_area, ext_perim = geod.geometry_area_perimeter(Polygon(poly.exterior))
            poly_area_m2 = abs(float(ext_area))
            poly_perim_m = abs(float(ext_perim))
            for hole in poly.interiors:
                hole_area, hole_perim = geod.geometry_area_perimeter(Polygon(hole))
                poly_area_m2 -= abs(float(hole_area))
                poly_perim_m += abs(float(hole_perim))
            total_area_m2 += max(poly_area_m2, 0.0)
            total_perim_m += poly_perim_m
        return total_area_m2 / 1e6, total_perim_m / 1e3

    factor = float(linear_units_factor)
    area_km2 = float(geom.area) * (factor ** 2) / 1e6
    perimeter_km = float(geom.length) * factor / 1e3
    return area_km2, perimeter_km


def _parse_crs_context(
    crs: Any,
) -> tuple[dict[str, Any] | None, bool, pyproj.Geod | None, float]:
    """Resolve GeoJSON CRS metadata, geographic vs. projected mode, and metric scale."""
    if crs is None:
        return None, False, None, 1.0

    rio_crs = rasterio.crs.CRS.from_user_input(crs)
    epsg = rio_crs.to_epsg()
    crs_name = f"EPSG:{epsg}" if epsg is not None else rio_crs.to_string()
    crs_geojson: dict[str, Any] = {
        "type": "name",
        "properties": {"name": crs_name},
    }

    is_geographic = bool(rio_crs.is_geographic)
    if is_geographic:
        proj_crs = pyproj.CRS.from_user_input(rio_crs.to_wkt())
        geod = proj_crs.get_geod() or pyproj.Geod(ellps="WGS84")
        return crs_geojson, True, geod, 1.0

    try:
        _, linear_factor = rio_crs.linear_units_factor
    except Exception:
        proj_crs = pyproj.CRS.from_user_input(rio_crs.to_wkt())
        linear_factor = (
            float(proj_crs.axis_info[0].unit_conversion_factor)
            if proj_crs.axis_info
            else 1.0
        )
    return crs_geojson, False, None, float(linear_factor)


def vectorize_water_mask(
    mask: np.ndarray,
    transform: Affine,
    crs: Any,
    min_area_km2: float = 0.001,
    min_pixels: int = 16,
) -> dict[str, Any]:
    """Vectorize a binary water mask (``mask == 1``) into a GeoJSON ``FeatureCollection``.

    Parameters
    ----------
    mask:
        2D segmentation raster where ``1`` denotes water and ``0`` denotes non-water.
    transform:
        Rasterio ``Affine`` georeferencing transform of ``mask``.
    crs:
        Coordinate reference system (e.g. ``"EPSG:32650"``, ``"EPSG:4326"``, or ``rasterio.crs.CRS``).
    min_area_km2:
        Minimum physical water-body area in ``km²`` required to retain a polygon.
    min_pixels:
        Minimum 8-connected pixel count required to retain a component (removes SAR speckle blobs).

    Returns
    -------
    dict[str, Any]
        Valid GeoJSON ``FeatureCollection`` containing ``"crs"``, ``"summary"``, and ``"features"``
        sorted descending by ``area_km2``.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Water mask must be 2D (H, W), got shape {mask_arr.shape}.")
    if min_area_km2 < 0.0:
        raise ValueError(f"min_area_km2 must be >= 0, got {min_area_km2}.")
    if min_pixels < 0:
        raise ValueError(f"min_pixels must be >= 0, got {min_pixels}.")

    crs_geojson, is_geographic, geod, linear_factor = _parse_crs_context(crs)
    fg_mask = mask_arr == 1

    if not bool(np.any(fg_mask)):
        return {
            "type": "FeatureCollection",
            "crs": crs_geojson,
            "summary": {
                "polygon_count": 0,
                "total_water_area_km2": 0.0,
                "total_perimeter_km": 0.0,
                "total_water_pixels": 0,
                "filtered_speckle_count": 0,
                "min_area_km2": float(min_area_km2),
                "min_pixels": int(min_pixels),
            },
            "features": [],
        }

    # Label 8-connected foreground components for exact per-component pixel counts,
    # while tracing exact polygon boundaries via rasterio.features.shapes(..., connectivity=8).
    structure_8 = np.ones((3, 3), dtype=np.int32)
    labels, num_components = ndimage.label(fg_mask, structure=structure_8)
    pixel_counts = np.bincount(labels.ravel())

    shape_source: np.ndarray
    if num_components <= 1:
        shape_source = mask_arr.astype(np.uint8)
    else:
        shape_source = labels.astype(np.int32)

    grouped_geoms: dict[int, list[Any]] = defaultdict(list)
    for geom_dict, raw_val in rasterio.features.shapes(
        shape_source,
        mask=fg_mask,
        connectivity=8,
        transform=transform,
    ):
        comp_id = 1 if num_components <= 1 else int(round(float(raw_val)))
        if comp_id <= 0:
            continue
        geom = shape(geom_dict)
        if not geom.is_valid:
            geom = make_valid(geom)
        if not geom.is_empty:
            grouped_geoms[comp_id].append(geom)

    filtered_speckle_count = 0
    kept_candidates: list[tuple[float, int, float, Any]] = []

    for comp_id in range(1, int(num_components) + 1):
        comp_pixels = int(pixel_counts[comp_id])
        pieces = grouped_geoms.get(comp_id, [])
        if not pieces:
            filtered_speckle_count += 1
            continue

        merged = pieces[0] if len(pieces) == 1 else unary_union(pieces)
        if not merged.is_valid:
            merged = make_valid(merged)
        oriented = _orient_geometry(merged)

        area_km2, perimeter_km = _compute_area_and_perimeter_km(
            geom=oriented,
            is_geographic=is_geographic,
            geod=geod,
            linear_units_factor=linear_factor,
        )

        if comp_pixels < int(min_pixels) or area_km2 < float(min_area_km2):
            filtered_speckle_count += 1
            continue

        kept_candidates.append((area_km2, comp_pixels, perimeter_km, oriented))

    kept_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    features: list[dict[str, Any]] = []
    for idx, (area_km2, comp_pixels, perimeter_km, oriented_geom) in enumerate(
        kept_candidates, start=1
    ):
        features.append(
            {
                "type": "Feature",
                "id": idx,
                "properties": {
                    "class_id": 1,
                    "class_name": "water",
                    "area_km2": float(area_km2),
                    "perimeter_km": float(perimeter_km),
                    "pixel_count": int(comp_pixels),
                },
                "geometry": mapping(oriented_geom),
            }
        )

    total_area_km2 = float(sum(f["properties"]["area_km2"] for f in features))
    total_perim_km = float(sum(f["properties"]["perimeter_km"] for f in features))
    total_pixels = int(sum(f["properties"]["pixel_count"] for f in features))

    return {
        "type": "FeatureCollection",
        "crs": crs_geojson,
        "summary": {
            "polygon_count": len(features),
            "total_water_area_km2": total_area_km2,
            "total_perimeter_km": total_perim_km,
            "total_water_pixels": total_pixels,
            "filtered_speckle_count": int(filtered_speckle_count),
            "min_area_km2": float(min_area_km2),
            "min_pixels": int(min_pixels),
        },
        "features": features,
    }
