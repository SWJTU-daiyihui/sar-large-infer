"""Command-line interface for Sentinel-1 SAR sliding-window water segmentation & GeoJSON export.

Supports spaceborne/edge neural inference (PyTorch ``.pt`` or quantized ``.onnx`` via
``SARInferenceRunner``) as well as zero-weight physical backscatter (σ⁰ dB, C-band
λ ≈ 5.55 cm, incidence angle θ) Otsu / threshold fallback.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import rasterio
from rasterio.enums import Resampling

from sar_infer import (
    SENTINEL1_DEFAULT_INCIDENCE_DEG,
    SENTINEL1_WAVELENGTH_M,
    __version__,
)
from sar_infer.geotiff import (
    SlidingWindowConfig,
    predict_geotiff_streaming,
    vectorize_water_mask,
)

# Physical normalization bounds matching sar_infer.physics.VV_DB_RANGE
_DEFAULT_VV_DB_MIN: float = -25.0
_DEFAULT_VV_DB_MAX: float = 0.0


def _compute_otsu_threshold_db(
    vv_db_valid: np.ndarray,
    min_plausible_db: float = -22.5,
    max_plausible_db: float = -12.5,
    default_db: float = -17.0,
) -> float:
    """Estimate global Otsu water/land threshold on Sentinel-1 VV σ⁰ (dB)."""
    if vv_db_valid.size < 32:
        return default_db
    clipped = np.clip(vv_db_valid.astype(np.float64), -32.0, 2.0)
    vmin = float(np.min(clipped))
    vmax = float(np.max(clipped))
    if vmax - vmin < 1.0:
        return default_db

    hist, bin_edges = np.histogram(clipped, bins=256, range=(vmin, vmax))
    hist_f = hist.astype(np.float64)
    total = float(np.sum(hist_f))
    if total <= 0.0:
        return default_db

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(hist_f)
    w1 = total - w0
    sum_total = float(np.sum(hist_f * bin_centers))
    sum0 = np.cumsum(hist_f * bin_centers)

    valid_bins = (w0 > 0.0) & (w1 > 0.0)
    if not bool(np.any(valid_bins)):
        return default_db

    mu0 = np.zeros_like(w0)
    mu1 = np.zeros_like(w1)
    mu0[valid_bins] = sum0[valid_bins] / w0[valid_bins]
    mu1[valid_bins] = (sum_total - sum0[valid_bins]) / w1[valid_bins]

    between_var = w0 * w1 * ((mu0 - mu1) ** 2)
    best_idx = int(np.argmax(between_var))
    thresh_db = float(bin_centers[best_idx])
    return float(np.clip(thresh_db, min_plausible_db, max_plausible_db))


def _estimate_scene_otsu_db(
    input_path: str,
    vv_band: int = 1,
    input_domain: str = "auto",
) -> float:
    """Estimate scene-wide VV σ⁰ (dB) Otsu threshold from a lightweight decimated overview."""
    with rasterio.open(input_path, "r") as ds:
        out_h = min(int(ds.height), 512)
        out_w = min(int(ds.width), 512)
        vv_sample = ds.read(
            vv_band,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest,
        ).astype(np.float32)
        nodata = ds.nodatavals[vv_band - 1] if ds.nodatavals else None
        if nodata is not None and np.isfinite(nodata):
            vv_sample[np.isclose(vv_sample, float(nodata), rtol=0.0, atol=1e-6)] = np.nan

    domain = input_domain.strip().lower()
    finite = vv_sample[np.isfinite(vv_sample)]
    if finite.size == 0:
        return -17.0
    if domain == "auto":
        domain = (
            "db"
            if (float(np.median(finite)) < -0.5 or bool(np.any(finite < 0.0)))
            else "linear"
        )
    if domain == "linear":
        pos = finite[finite > 0.0]
        if pos.size == 0:
            return -17.0
        vv_db = 10.0 * np.log10(np.maximum(pos, 1e-10))
    else:
        vv_db = finite
    return _compute_otsu_threshold_db(vv_db)


def _build_physics_threshold_predictor(
    threshold_db: float,
    temperature_db: float = 1.25,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a continuous σ⁰ dB water-probability predictor from normalized dual-pol features."""
    vv_min, vv_max = _DEFAULT_VV_DB_MIN, _DEFAULT_VV_DB_MAX
    try:
        from sar_infer.physics import VV_DB_RANGE

        vv_min, vv_max = float(VV_DB_RANGE[0]), float(VV_DB_RANGE[1])
    except ImportError:
        pass

    span = vv_max - vv_min
    inv_temp = 1.0 / max(float(temperature_db), 1e-3)

    def _predictor(batch_bchw: np.ndarray) -> np.ndarray:
        vv_norm = batch_bchw[:, 0, :, :].astype(np.float64)
        vv_db = vv_min + span * vv_norm
        logits = np.clip((float(threshold_db) - vv_db) * inv_temp, -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs.astype(np.float32)

    return _predictor


def _load_model_predictor(weights_path: str, device: str) -> Callable[[np.ndarray], Any]:
    """Instantiate ``sar_infer.deploy.SARInferenceRunner`` across `.pt` or `.onnx` weights."""
    from sar_infer.deploy import SARInferenceRunner

    sig = inspect.signature(SARInferenceRunner)
    kwargs: dict[str, Any] = {}
    if "device" in sig.parameters:
        kwargs["device"] = device
    if "backend" in sig.parameters:
        kwargs["backend"] = "auto"
    return SARInferenceRunner(weights_path, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    """Create the ``sar-infer`` top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sar-infer",
        description=(
            "Sentinel-1 C-band SAR (λ ≈ "
            f"{SENTINEL1_WAVELENGTH_M * 100.0:.2f} cm, θ ≈ {SENTINEL1_DEFAULT_INCIDENCE_DEG:.1f}°) "
            "σ⁰ calibration, CRS-preserving GeoTIFF sliding-window segmentation, "
            "and GeoJSON flood/water vectorization."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    pred = subparsers.add_parser(
        "predict",
        help="Run seamless sliding-window water inference & GeoJSON vectorization on a SAR GeoTIFF.",
        description=(
            "Stream a dual-polarization Sentinel-1 SAR GeoTIFF (σ⁰ linear or dB) through "
            "2D Gaussian/Hanning blended windows, preserving CRS and Affine georeferencing."
        ),
    )
    pred.add_argument(
        "--input",
        required=True,
        help="Input Sentinel-1 dual-pol (VV, VH) GeoTIFF path (or /vsimem/ virtual path).",
    )
    pred.add_argument(
        "--weights",
        default=None,
        help="Optional trained .pt or quantized .onnx weights for SARInferenceRunner.",
    )
    pred.add_argument(
        "--threshold-db",
        type=float,
        default=None,
        help="Optional physical VV σ⁰ threshold in dB (e.g. -17.0) when --weights is omitted; defaults to scene Otsu.",
    )
    pred.add_argument(
        "--output-mask",
        default=None,
        help="Optional output uint8 binary water mask GeoTIFF path.",
    )
    pred.add_argument(
        "--output-prob",
        default=None,
        help="Optional output float32 water probability GeoTIFF path.",
    )
    pred.add_argument(
        "--output-geojson",
        default=None,
        help="Optional output vectorized water polygons GeoJSON path.",
    )
    pred.add_argument(
        "--output-summary",
        default=None,
        help="Optional output run summary JSON path.",
    )
    pred.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Sliding-window square tile size in pixels (default: 256).",
    )
    pred.add_argument(
        "--overlap",
        type=int,
        default=64,
        help="Overlap between neighboring tiles in pixels (default: 64).",
    )
    pred.add_argument(
        "--window-type",
        choices=["gaussian", "hanning", "uniform"],
        default="gaussian",
        help="2D spatial blending weight window {gaussian,hanning} (default: gaussian).",
    )
    pred.add_argument(
        "--speckle-filter",
        choices=["none", "lee", "frost", "refined_lee"],
        default="none",
        help="Linear-domain σ⁰ speckle suppression filter (default: none).",
    )
    pred.add_argument(
        "--speckle-window",
        type=int,
        default=7,
        help="Kernel window size for speckle suppression and halo padding (default: 7).",
    )
    pred.add_argument(
        "--input-domain",
        choices=["auto", "db", "linear"],
        default="auto",
        help="Input backscatter σ⁰ radiometric domain (default: auto).",
    )
    pred.add_argument(
        "--vv-band",
        type=int,
        default=1,
        help="1-based GeoTIFF band index for VV polarization (default: 1).",
    )
    pred.add_argument(
        "--vh-band",
        type=int,
        default=2,
        help="1-based GeoTIFF band index for VH polarization (default: 2).",
    )
    pred.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Tile inference batch size (default: 4).",
    )
    pred.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Water probability decision threshold in [0, 1] (default: 0.5).",
    )
    pred.add_argument(
        "--min-area-km2",
        type=float,
        default=0.001,
        help="Minimum polygon water area in km² for GeoJSON export (default: 0.001).",
    )
    pred.add_argument(
        "--min-pixels",
        type=int,
        default=16,
        help="Minimum 8-connected component pixel count to suppress speckle blobs (default: 16).",
    )
    pred.add_argument(
        "--device",
        default="cpu",
        help="Execution device for model inference, e.g. 'cpu' or 'cuda' (default: cpu).",
    )
    pred.add_argument(
        "--stdout-json",
        action="store_true",
        help="Print structured execution & water-area summary JSON to stdout.",
    )
    return parser


def _write_json_file(path_str: str, payload: dict[str, Any]) -> None:
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_predict(args: argparse.Namespace) -> int:
    input_str = str(args.input)
    if not input_str.startswith("/vsimem/") and not Path(input_str).exists():
        print(f"Error: input GeoTIFF not found: {input_str}", file=sys.stderr)
        return 2

    threshold_db_used: float | None = None
    if args.weights:
        predictor_mode = "model_weights"
        predictor_fn = _load_model_predictor(str(args.weights), device=str(args.device))
    elif args.threshold_db is not None:
        predictor_mode = "physics_threshold_db"
        threshold_db_used = float(args.threshold_db)
        predictor_fn = _build_physics_threshold_predictor(threshold_db=threshold_db_used)
    else:
        predictor_mode = "physics_otsu_db"
        threshold_db_used = _estimate_scene_otsu_db(
            input_path=input_str,
            vv_band=int(args.vv_band),
            input_domain=str(args.input_domain),
        )
        predictor_fn = _build_physics_threshold_predictor(threshold_db=threshold_db_used)

    cfg = SlidingWindowConfig(
        tile_size=int(args.tile_size),
        overlap=int(args.overlap),
        window_type=str(args.window_type),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        vv_band=int(args.vv_band),
        vh_band=int(args.vh_band),
        input_domain=str(args.input_domain),
        speckle_filter=str(args.speckle_filter),
        speckle_window=int(args.speckle_window),
    )

    result = predict_geotiff_streaming(
        src=input_str,
        predictor_fn=predictor_fn,
        dst_mask=args.output_mask,
        dst_prob=args.output_prob,
        cfg=cfg,
    )

    geojson = vectorize_water_mask(
        mask=result.water_mask,
        transform=result.transform,
        crs=result.crs,
        min_area_km2=float(args.min_area_km2),
        min_pixels=int(args.min_pixels),
    )

    if args.output_geojson:
        _write_json_file(str(args.output_geojson), geojson)

    crs_str = None
    if result.crs is not None:
        epsg = result.crs.to_epsg() if hasattr(result.crs, "to_epsg") else None
        crs_str = f"EPSG:{epsg}" if epsg is not None else str(result.crs)

    summary_payload: dict[str, Any] = {
        "input": input_str,
        "weights": str(args.weights) if args.weights else None,
        "predictor_mode": predictor_mode,
        "threshold_db": threshold_db_used,
        "crs": crs_str,
        "shape": [int(result.water_mask.shape[0]), int(result.water_mask.shape[1])],
        "tile_count": int(result.tile_count),
        "tile_size": int(cfg.tile_size),
        "overlap": int(cfg.overlap),
        "window_type": cfg.window_type,
        "speckle_filter": cfg.speckle_filter,
        "threshold": float(cfg.threshold),
        "valid_pixel_ratio": float(np.mean(result.valid_mask)),
        "water_pixel_count": int(np.sum(result.water_mask == 1)),
        "polygon_count": int(geojson["summary"]["polygon_count"]),
        "total_water_area_km2": float(geojson["summary"]["total_water_area_km2"]),
        "total_perimeter_km": float(geojson["summary"]["total_perimeter_km"]),
        "filtered_speckle_count": int(geojson["summary"]["filtered_speckle_count"]),
        "outputs": {
            "mask": str(args.output_mask) if args.output_mask else None,
            "prob": str(args.output_prob) if args.output_prob else None,
            "geojson": str(args.output_geojson) if args.output_geojson else None,
            "summary": str(args.output_summary) if args.output_summary else None,
        },
    }

    if args.output_summary:
        _write_json_file(str(args.output_summary), summary_payload)

    if args.stdout_json:
        print(json.dumps(summary_payload))

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``sar-infer``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return _run_predict(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
