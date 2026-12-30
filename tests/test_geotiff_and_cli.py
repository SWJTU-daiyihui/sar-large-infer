"""In-memory unit tests for CRS-preserving GeoTIFF sliding-window inference, GeoJSON vectorization, and CLI.

All tests execute strictly in RAM via ``rasterio.io.MemoryFile`` (/vsimem/) and ``io.StringIO``
with zero filesystem writes.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import unittest

import numpy as np
from pyproj import Geod
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from sar_infer.cli import build_parser, main
from sar_infer.geotiff import (
    SlidingWindowConfig,
    build_2d_window,
    compute_tile_grid,
    predict_geotiff_streaming,
    vectorize_water_mask,
)


def _create_memory_geotiff(
    bands_chw: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    nodata: float | None = None,
) -> MemoryFile:
    """Create an in-memory multi-band GeoTIFF inside a ``rasterio.io.MemoryFile``."""
    count, height, width = bands_chw.shape
    mem = MemoryFile()
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(bands_chw.dtype),
        "crs": crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with mem.open(**profile) as dst:
        dst.write(bands_chw)
    return mem


class TestWeightsAndTileGrid(unittest.TestCase):
    """Verify 2D blending windows and arbitrary-shape sliding-window tile grids."""

    def test_build_2d_window_properties(self) -> None:
        for wtype in ("gaussian", "hanning", "uniform"):
            w = build_2d_window(256, window_type=wtype, sigma_ratio=0.25, min_weight=1e-3)
            self.assertEqual(w.shape, (256, 256))
            self.assertEqual(w.dtype, np.float32)
            self.assertGreaterEqual(float(w.min()), 1e-3 - 1e-9)
            self.assertLessEqual(float(w.max()), 1.0 + 1e-6)
            np.testing.assert_allclose(w, w.T, atol=1e-7)
            np.testing.assert_allclose(w, w[::-1, ::-1], atol=1e-7)

        w_gauss = build_2d_window(256, window_type="gaussian")
        w_hann = build_2d_window(256, window_type="hanning", min_weight=1e-3)
        self.assertGreater(float(w_gauss[128, 128]), float(w_gauss[0, 0]) * 20.0)
        self.assertAlmostEqual(float(w_hann[0, 0]), 1e-3, places=7)
        self.assertGreater(float(w_hann[128, 128]), 0.999)

        with self.assertRaises(ValueError):
            build_2d_window(256, window_type="invalid_window")
        with self.assertRaises(ValueError):
            build_2d_window(256, min_weight=0.0)

    def test_compute_tile_grid_non_multiple_and_small(self) -> None:
        tiles = compute_tile_grid(height=530, width=610, tile_size=256, overlap=64)
        # Stride = 192 -> rows: [0, 192, 274], cols: [0, 192, 354] -> 9 full 256x256 tiles
        self.assertEqual(len(tiles), 9)
        coverage = np.zeros((530, 610), dtype=np.int32)
        for r0, c0, wh, ww in tiles:
            self.assertEqual((wh, ww), (256, 256))
            self.assertGreaterEqual(r0, 0)
            self.assertGreaterEqual(c0, 0)
            self.assertLessEqual(r0 + wh, 530)
            self.assertLessEqual(c0 + ww, 610)
            coverage[r0 : r0 + wh, c0 : c0 + ww] += 1
        self.assertTrue(bool(np.all(coverage >= 1)))
        self.assertEqual(tiles[-1], (274, 354, 256, 256))

        # Raster smaller than tile_size on one or both axes
        small_tiles = compute_tile_grid(height=120, width=180, tile_size=256, overlap=64)
        self.assertEqual(small_tiles, [(0, 0, 120, 180)])

        with self.assertRaises(ValueError):
            compute_tile_grid(height=512, width=512, tile_size=256, overlap=256)


class TestSeamlessSlidingWindowGeoTIFF(unittest.TestCase):
    """Prove seamless 2D Gaussian/Hanning blending and strict CRS/Affine preservation."""

    def test_seamless_stitching_constant_and_continuous_and_edge_bias(self) -> None:
        height, width = 530, 610
        transform = from_origin(500_000.0, 3_500_000.0, 10.0, 10.0)
        crs = "EPSG:32650"

        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, height, dtype=np.float64),
            np.linspace(0.0, 1.0, width, dtype=np.float64),
            indexing="ij",
        )
        # Exact smooth spatially varying target water probability field in [0.08, 0.92]
        true_field = (
            0.50
            + 0.24 * np.sin(2.0 * np.pi * xx * 1.7 + 0.3)
            + 0.18 * np.cos(2.0 * np.pi * yy * 1.3 - 0.2)
        ).astype(np.float32)

        # Encode true_field directly in VV dB within [-25, 0] dB so normalized ch0 == true_field
        vv_db = (-25.0 + 25.0 * true_field).astype(np.float32)
        vh_db = (vv_db - 6.5).astype(np.float32)
        bands = np.stack([vv_db, vh_db], axis=0)

        with _create_memory_geotiff(bands, crs=crs, transform=transform) as src_mem:
            # 1) Constant 2-channel logit predictor -> exact analytical softmax everywhere
            logit_c0, logit_c1 = -0.45, 0.95
            expected_const = float(
                np.exp(logit_c1 - logit_c0) / (1.0 + np.exp(logit_c1 - logit_c0))
            )

            def constant_logit_predictor(batch_x: np.ndarray) -> np.ndarray:
                b, _, h, w = batch_x.shape
                out = np.empty((b, 2, h, w), dtype=np.float32)
                out[:, 0, :, :] = logit_c0
                out[:, 1, :, :] = logit_c1
                return out

            for wtype in ("gaussian", "hanning"):
                res_const = predict_geotiff_streaming(
                    src=src_mem,
                    predictor_fn=constant_logit_predictor,
                    cfg=SlidingWindowConfig(
                        tile_size=256,
                        overlap=64,
                        window_type=wtype,
                        batch_size=3,
                    ),
                )
                max_diff_const = float(
                    np.max(np.abs(res_const.probability_map - expected_const))
                )
                self.assertLess(
                    max_diff_const,
                    1e-6,
                    f"Constant-logit seam error too large for {wtype}: {max_diff_const}",
                )

            # 2) Exact spatially varying continuous field predictor -> max_abs_diff < 1e-6
            def continuous_field_predictor(batch_x: np.ndarray) -> np.ndarray:
                return batch_x[:, 0, :, :]

            for wtype in ("gaussian", "hanning"):
                res_cont = predict_geotiff_streaming(
                    src=src_mem,
                    predictor_fn=continuous_field_predictor,
                    cfg=SlidingWindowConfig(
                        tile_size=256,
                        overlap=64,
                        window_type=wtype,
                        batch_size=4,
                    ),
                )
                max_diff_cont = float(np.max(np.abs(res_cont.probability_map - true_field)))
                self.assertLess(
                    max_diff_cont,
                    1e-6,
                    f"Continuous-field seam error too large for {wtype}: {max_diff_cont}",
                )

            # 3) Tile-boundary edge-bias predictor (simulating asymmetric CNN border error):
            #    prove 2D Gaussian and Hanning blending suppress seam jumps vs naive/uniform tiling.
            def edge_biased_predictor(batch_x: np.ndarray) -> np.ndarray:
                base = batch_x[:, 0, :, :].copy()
                _, _, w = base.shape
                x_idx = np.arange(w, dtype=np.float32)
                # Asymmetric right-vs-left tile edge bias (+0.18 at right rim, -0.18 at left rim)
                horiz_bias = 0.18 * np.exp(-(w - 1 - x_idx) / 1.5) - 0.18 * np.exp(-x_idx / 1.5)
                return np.clip(base + horiz_bias[None, None, :], 0.0, 1.0)

            res_naive = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=edge_biased_predictor,
                cfg=SlidingWindowConfig(tile_size=256, overlap=0, window_type="uniform"),
            )
            res_uniform = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=edge_biased_predictor,
                cfg=SlidingWindowConfig(tile_size=256, overlap=64, window_type="uniform"),
            )
            res_gauss = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=edge_biased_predictor,
                cfg=SlidingWindowConfig(tile_size=256, overlap=64, window_type="gaussian"),
            )
            res_hann = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=edge_biased_predictor,
                cfg=SlidingWindowConfig(tile_size=256, overlap=64, window_type="hanning"),
            )

            # Tile 0 ends at col 255 -> measure interior swath seam jump across col 255 -> 256
            err_naive = res_naive.probability_map - true_field
            err_uniform = res_uniform.probability_map - true_field
            err_gauss = res_gauss.probability_map - true_field
            err_hann = res_hann.probability_map - true_field

            interior = slice(16, height - 16)
            seam_jump_naive = float(np.max(np.abs(err_naive[interior, 256] - err_naive[interior, 255])))
            seam_jump_uniform = float(np.max(np.abs(err_uniform[interior, 256] - err_uniform[interior, 255])))
            seam_jump_gauss = float(np.max(np.abs(err_gauss[interior, 256] - err_gauss[interior, 255])))
            seam_jump_hann = float(np.max(np.abs(err_hann[interior, 256] - err_hann[interior, 255])))

            self.assertGreater(seam_jump_naive, 0.30)
            self.assertGreater(seam_jump_uniform, 0.08)
            self.assertLess(seam_jump_gauss, seam_jump_naive * 0.15)
            self.assertLess(seam_jump_gauss, seam_jump_uniform * 0.45)
            self.assertLess(seam_jump_hann, seam_jump_uniform * 0.15)
            self.assertLess(seam_jump_hann, 0.015)

            # 4) Halo-padded speckle filtering continuity across tile boundaries
            res_halo_tiled = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=continuous_field_predictor,
                cfg=SlidingWindowConfig(
                    tile_size=256,
                    overlap=64,
                    window_type="gaussian",
                    speckle_filter="lee",
                    speckle_window=7,
                ),
            )
            res_full_frame = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=continuous_field_predictor,
                cfg=SlidingWindowConfig(
                    tile_size=1024,
                    overlap=0,
                    window_type="uniform",
                    speckle_filter="lee",
                    speckle_window=7,
                ),
            )
            halo_diff = float(
                np.max(
                    np.abs(
                        res_halo_tiled.probability_map - res_full_frame.probability_map
                    )
                )
            )
            self.assertLess(halo_diff, 1e-6)

    def test_crs_and_affine_invariance_utm_and_wgs84(self) -> None:
        cases = [
            ("EPSG:32650", from_origin(462_320.0, 3_412_900.0, 10.0, 10.0)),
            ("EPSG:4326", from_origin(119.125, 31.875, 0.0000898315284, 0.0000898315284)),
        ]
        rng = np.random.default_rng(42)
        vv = rng.uniform(-24.0, -6.0, size=(180, 210)).astype(np.float32)
        vh = (vv - 6.0).astype(np.float32)
        # Inject invalid NaN border strip to verify valid_mask and zeroed mask/prob
        vv[:5, :10] = np.nan
        bands = np.stack([vv, vh], axis=0)

        def simple_pred(batch_x: np.ndarray) -> np.ndarray:
            return 1.0 - batch_x[:, 0, :, :]

        for crs_str, transform in cases:
            with (
                _create_memory_geotiff(bands, crs=crs_str, transform=transform) as src_mem,
                MemoryFile() as dst_mask_mem,
                MemoryFile() as dst_prob_mem,
            ):
                with src_mem.open() as open_reader:
                    res = predict_geotiff_streaming(
                        src=open_reader,
                        predictor_fn=simple_pred,
                        dst_mask=dst_mask_mem,
                        dst_prob=dst_prob_mem,
                        cfg=SlidingWindowConfig(
                            tile_size=128,
                            overlap=32,
                            window_type="gaussian",
                            threshold=0.5,
                        ),
                    )
                    src_crs = open_reader.crs
                    src_transform = open_reader.transform

                self.assertFalse(bool(np.any(res.valid_mask[:5, :10])))
                self.assertTrue(bool(np.all(res.water_mask[:5, :10] == 0)))
                self.assertTrue(bool(np.all(res.probability_map[:5, :10] == 0.0)))
                self.assertTrue(set(np.unique(res.water_mask)).issubset({0, 1}))

                for out_mem, expected_dtype, expected_arr in (
                    (dst_mask_mem, "uint8", res.water_mask),
                    (dst_prob_mem, "float32", res.probability_map),
                ):
                    with out_mem.open() as dst_ds:
                        self.assertEqual(dst_ds.crs, src_crs)
                        self.assertEqual(dst_ds.dtypes[0], expected_dtype)
                        max_affine_diff = max(
                            abs(float(a) - float(b))
                            for a, b in zip(dst_ds.transform, src_transform)
                        )
                        self.assertLess(max_affine_diff, 1e-12)
                        np.testing.assert_allclose(dst_ds.read(1), expected_arr, atol=1e-7)


class TestGeoJSONVectorization(unittest.TestCase):
    """Verify exact km² area (projected & geodesic WGS84) and speckle-blob filtering."""

    @staticmethod
    def _build_rectangle_with_five_speckles() -> np.ndarray:
        """Create 200 x 150 px water rectangle (3.0 km² at 10 m) + five 3-pixel noise speckles."""
        mask = np.zeros((320, 360), dtype=np.uint8)
        # Main water body: height = 150 px (1.5 km), width = 200 px (2.0 km) -> 30,000 px = 3.000 km²
        mask[60:210, 80:280] = 1

        # Five distinct 8-connected 3-pixel speckle blobs outside the rectangle
        # Speckle 1: horizontal 3-px bar
        mask[15, 20:23] = 1
        # Speckle 2: vertical 3-px bar
        mask[15:18, 330] = 1
        # Speckle 3: L-shaped 3-px cluster
        mask[290, 30] = 1
        mask[290, 31] = 1
        mask[291, 30] = 1
        # Speckle 4: diagonal 8-connected 3-px streak
        mask[285, 320] = 1
        mask[286, 321] = 1
        mask[287, 322] = 1
        # Speckle 5: bent diagonal 3-px cluster
        mask[250, 15] = 1
        mask[251, 16] = 1
        mask[250, 17] = 1
        return mask

    def test_projected_utm_3km2_and_speckle_removal(self) -> None:
        mask = self._build_rectangle_with_five_speckles()
        transform_utm = from_origin(500_000.0, 3_400_000.0, 10.0, 10.0)

        fc = vectorize_water_mask(
            mask=mask,
            transform=transform_utm,
            crs="EPSG:32650",
            min_area_km2=0.001,
            min_pixels=16,
        )
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertEqual(fc["crs"]["properties"]["name"], "EPSG:32650")
        self.assertEqual(fc["summary"]["polygon_count"], 1)
        self.assertEqual(fc["summary"]["filtered_speckle_count"], 5)

        total_area = fc["summary"]["total_water_area_km2"]
        rel_err = abs(total_area - 3.000) / 3.000
        self.assertLess(rel_err, 0.005)
        self.assertAlmostEqual(total_area, 3.000, places=6)
        self.assertEqual(fc["features"][0]["properties"]["pixel_count"], 30_000)
        self.assertAlmostEqual(fc["features"][0]["properties"]["perimeter_km"], 7.000, places=6)

    def test_geographic_wgs84_3km2_and_speckle_removal(self) -> None:
        mask = self._build_rectangle_with_five_speckles()
        geod = Geod(ellps="WGS84")
        lon_center, lat_center = 120.0, 30.0
        # Calibrate exact 10.0 m pixel spacing in degrees at (120°E, 30°N) on WGS84 ellipsoid
        lon_east, _, _ = geod.fwd(lon_center, lat_center, 90.0, 10.0)
        _, lat_north, _ = geod.fwd(lon_center, lat_center, 0.0, 10.0)
        dlon_deg = abs(lon_east - lon_center)
        dlat_deg = abs(lat_north - lat_center)

        west = lon_center - 180.0 * dlon_deg
        north = lat_center + 135.0 * dlat_deg
        transform_wgs84 = from_origin(west, north, dlon_deg, dlat_deg)

        fc = vectorize_water_mask(
            mask=mask,
            transform=transform_wgs84,
            crs="EPSG:4326",
            min_area_km2=0.001,
            min_pixels=16,
        )
        self.assertEqual(fc["crs"]["properties"]["name"], "EPSG:4326")
        self.assertEqual(fc["summary"]["polygon_count"], 1)
        self.assertEqual(fc["summary"]["filtered_speckle_count"], 5)

        total_area = fc["summary"]["total_water_area_km2"]
        rel_err = abs(total_area - 3.000) / 3.000
        self.assertLess(
            rel_err,
            0.005,
            f"WGS84 geodesic area {total_area:.6f} km² deviated >= 0.5% from 3.000 km²",
        )

        # Verify interior island hole subtraction in WGS84 (50 x 50 px = 0.25 km² island -> 2.75 km²)
        mask_with_island = mask.copy()
        mask_with_island[110:160, 155:205] = 0
        fc_island = vectorize_water_mask(
            mask=mask_with_island,
            transform=transform_wgs84,
            crs="EPSG:4326",
            min_area_km2=0.001,
            min_pixels=16,
        )
        self.assertEqual(fc_island["summary"]["polygon_count"], 1)
        self.assertLess(
            abs(fc_island["summary"]["total_water_area_km2"] - 2.750) / 2.750,
            0.005,
        )


class TestCLIPredictFlow(unittest.TestCase):
    """Test ``sar-infer predict`` argument parsing and end-to-end execution in memory."""

    def test_cli_parser_and_predict_execution(self) -> None:
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "predict",
                "--input",
                "/vsimem/sample.tif",
                "--tile-size",
                "128",
                "--overlap",
                "32",
                "--window-type",
                "hanning",
                "--speckle-filter",
                "lee",
                "--threshold",
                "0.5",
                "--min-area-km2",
                "0.002",
                "--min-pixels",
                "16",
                "--stdout-json",
            ]
        )
        self.assertEqual(parsed.command, "predict")
        self.assertEqual(parsed.tile_size, 128)
        self.assertEqual(parsed.window_type, "hanning")
        self.assertEqual(parsed.speckle_filter, "lee")
        self.assertTrue(parsed.stdout_json)

        # Construct realistic dual-pol Sentinel-1 dB GeoTIFF (3.0 km² lake + 5 speckles)
        mask_gt = TestGeoJSONVectorization._build_rectangle_with_five_speckles()
        vv_db = np.where(mask_gt == 1, -21.5, -9.0).astype(np.float32)
        vh_db = np.where(mask_gt == 1, -28.0, -15.5).astype(np.float32)
        bands = np.stack([vv_db, vh_db], axis=0)
        transform = from_origin(500_000.0, 3_400_000.0, 10.0, 10.0)

        with _create_memory_geotiff(bands, crs="EPSG:32650", transform=transform) as src_mem:
            vsimem_out_mask = "/vsimem/sar_infer_cli_test_mask.tif"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "predict",
                        "--input",
                        src_mem.name,
                        "--output-mask",
                        vsimem_out_mask,
                        "--threshold-db",
                        "-15.5",
                        "--tile-size",
                        "128",
                        "--overlap",
                        "32",
                        "--window-type",
                        "gaussian",
                        "--min-pixels",
                        "16",
                        "--stdout-json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue().strip())
            self.assertEqual(payload["predictor_mode"], "physics_threshold_db")
            self.assertEqual(payload["crs"], "EPSG:32650")
            self.assertEqual(payload["polygon_count"], 1)
            self.assertEqual(payload["filtered_speckle_count"], 5)
            self.assertAlmostEqual(payload["total_water_area_km2"], 3.000, places=5)

            with rasterio.open(vsimem_out_mask) as out_ds:
                self.assertEqual(out_ds.crs.to_epsg(), 32650)
                self.assertEqual(out_ds.shape, (320, 360))
                self.assertEqual(int(out_ds.read(1).sum()), 30_000 + 15)

            # Also verify automatic Otsu threshold fallback when --weights and --threshold-db are omitted
            buf_otsu = io.StringIO()
            with redirect_stdout(buf_otsu):
                rc_otsu = main(
                    [
                        "predict",
                        "--input",
                        src_mem.name,
                        "--tile-size",
                        "128",
                        "--overlap",
                        "32",
                        "--window-type",
                        "hanning",
                        "--stdout-json",
                    ]
                )
            self.assertEqual(rc_otsu, 0)
            payload_otsu = json.loads(buf_otsu.getvalue().strip())
            self.assertEqual(payload_otsu["predictor_mode"], "physics_otsu_db")
            self.assertEqual(payload_otsu["polygon_count"], 1)
            self.assertEqual(payload_otsu["filtered_speckle_count"], 5)
            self.assertAlmostEqual(payload_otsu["total_water_area_km2"], 3.000, places=5)

    def test_sar_inference_runner_streaming_integration(self) -> None:
        """Verify seamless end-to-end coupling with MobileNetV3UNet + SARInferenceRunner."""
        try:
            import torch
            from sar_infer.deploy import SARInferenceRunner
            from sar_infer.models import MobileNetV3UNet
        except ImportError:
            self.skipTest("sar_infer.models / sar_infer.deploy not yet available")

        torch.manual_seed(0)
        model = MobileNetV3UNet(in_channels=3, num_classes=2).eval()
        runner = SARInferenceRunner(model, backend="torch", device="cpu")

        rng = np.random.default_rng(7)
        vv_db = rng.uniform(-23.0, -7.0, size=(300, 340)).astype(np.float32)
        vh_db = (vv_db - 6.0).astype(np.float32)
        bands = np.stack([vv_db, vh_db], axis=0)
        transform = from_origin(500_000.0, 3_400_000.0, 10.0, 10.0)

        with _create_memory_geotiff(bands, crs="EPSG:32650", transform=transform) as src_mem:
            res = predict_geotiff_streaming(
                src=src_mem,
                predictor_fn=runner,
                cfg=SlidingWindowConfig(
                    tile_size=128,
                    overlap=32,
                    window_type="gaussian",
                    batch_size=4,
                ),
            )
            self.assertEqual(res.water_mask.shape, (300, 340))
            self.assertEqual(res.probability_map.shape, (300, 340))
            self.assertEqual(res.tile_count, 12)
            self.assertGreaterEqual(float(res.probability_map.min()), 0.0)
            self.assertLessEqual(float(res.probability_map.max()), 1.0)
            fc = vectorize_water_mask(
                res.water_mask, transform=res.transform, crs=res.crs
            )
            self.assertEqual(fc["type"], "FeatureCollection")


if __name__ == "__main__":
    unittest.main()
