"""Pure in-memory unit tests for Sentinel-1 SAR physical calibration (σ⁰) and speckle suppression."""

from __future__ import annotations

import time
import unittest
import warnings

import numpy as np
from scipy.ndimage import uniform_filter

import sar_infer
from sar_infer.physics import (
    RATIO_DB_RANGE,
    VH_DB_RANGE,
    VV_DB_RANGE,
    DualPolFeatures,
    build_dual_pol_features,
    db_to_linear,
    detect_sar_domain,
    edge_preservation_index,
    equivalent_number_of_looks,
    frost_filter,
    incidence_angle_correction,
    lee_filter,
    linear_to_db,
    normalize_dynamic_range,
    refined_lee_filter,
)


class TestRadiometryAndFeatures(unittest.TestCase):
    """Tests for σ⁰ linear <-> dB calibration, incidence angle θ correction, and dual-pol features."""

    def test_physical_constants(self) -> None:
        self.assertAlmostEqual(sar_infer.SENTINEL1_WAVELENGTH_M, 0.05546576, places=6)
        self.assertEqual(VV_DB_RANGE, (-25.0, 0.0))
        self.assertEqual(VH_DB_RANGE, (-32.5, -5.0))
        self.assertEqual(RATIO_DB_RANGE, (-15.0, 0.0))

    def test_linear_db_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(101)
        # Span [-38 dB, +5 dB] in linear σ⁰
        sigma0_db_gt = rng.uniform(-38.0, 5.0, size=(64, 64)).astype(np.float32)
        sigma0_lin = db_to_linear(sigma0_db_gt)
        recovered_db, valid_mask = linear_to_db(sigma0_lin)
        recovered_lin = db_to_linear(recovered_db, valid_mask=valid_mask)

        self.assertTrue(np.all(valid_mask))
        self.assertEqual(recovered_db.dtype, np.float32)
        self.assertEqual(recovered_lin.dtype, np.float32)
        self.assertLess(float(np.max(np.abs(recovered_db - sigma0_db_gt))), 1e-4)
        self.assertLess(float(np.max(np.abs(recovered_lin - sigma0_lin))), 1e-5)

    def test_non_positive_and_non_finite_mask_safety(self) -> None:
        raw = np.array(
            [
                [0.01, 0.0, -5.0],
                [np.nan, np.inf, -np.inf],
                [0.25, 1e-12, 100.0],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            arr_db, valid_mask = linear_to_db(raw, eps=1e-10, min_db=-45.0, max_db=10.0)
            arr_lin = db_to_linear(arr_db, valid_mask=valid_mask)
            arr_lin_corrupt = db_to_linear(
                np.array([0.0, -10.0, np.nan, np.inf, -np.inf], dtype=np.float32)
            )

        expected_valid = np.array(
            [
                [True, False, False],
                [False, False, False],
                [True, True, True],
            ]
        )
        np.testing.assert_array_equal(valid_mask, expected_valid)
        self.assertTrue(np.all(np.isfinite(arr_db)))
        self.assertTrue(np.all(arr_db[~valid_mask] == -45.0))
        # 1e-12 linear -> -120 dB clamped to min_db = -45 dB; 100.0 -> +20 dB clamped to max_db = +10 dB
        self.assertAlmostEqual(float(arr_db[2, 1]), -45.0, places=5)
        self.assertAlmostEqual(float(arr_db[2, 2]), 10.0, places=5)
        self.assertTrue(np.all(arr_lin[~valid_mask] == 0.0))
        self.assertAlmostEqual(float(arr_lin[0, 0]), 0.01, places=6)
        self.assertAlmostEqual(float(arr_lin[2, 0]), 0.25, places=6)
        np.testing.assert_allclose(
            arr_lin_corrupt,
            np.array([1.0, 0.1, 0.0, 0.0, 0.0], dtype=np.float32),
            atol=1e-6,
        )

    def test_incidence_angle_correction_monotonicity(self) -> None:
        sigma0 = np.full((8, 8), 0.08, dtype=np.float32)
        theta_ref = float(np.deg2rad(36.5))

        at_ref = incidence_angle_correction(sigma0, theta_rad=theta_ref, theta_ref_rad=theta_ref)
        np.testing.assert_allclose(at_ref, sigma0, rtol=0.0, atol=1e-6)

        angles_deg = [20.0, 29.0, 36.5, 45.0, 60.0, 89.99]
        means = [
            float(
                incidence_angle_correction(
                    sigma0,
                    theta_rad=float(np.deg2rad(deg)),
                    theta_ref_rad=theta_ref,
                    power=1.2,
                ).mean()
            )
            for deg in angles_deg
        ]
        for prev_val, next_val in zip(means[:-1], means[1:]):
            self.assertLess(prev_val, next_val)

        # 2D range-swath incidence angle ramp
        theta_grid = np.deg2rad(np.linspace(29.0, 46.0, 16, dtype=np.float32))[None, :]
        corr_grid = incidence_angle_correction(np.ones((4, 16), dtype=np.float32), theta_grid)
        self.assertEqual(corr_grid.shape, (4, 16))
        self.assertTrue(np.all(np.diff(corr_grid[0]) > 0.0))

    def test_normalize_dynamic_range(self) -> None:
        arr_db = np.array([[-30.0, -25.0, -12.5, 0.0, 5.0, np.nan]], dtype=np.float32)
        mask = np.array([[True, True, True, True, False, True]])
        norm = normalize_dynamic_range(arr_db, min_db=-25.0, max_db=0.0, valid_mask=mask)
        expected = np.array([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(norm, expected, atol=1e-6)

    def test_auto_domain_detection_and_dual_pol_features(self) -> None:
        rng = np.random.default_rng(202)
        # 1) Sen1Floods11-like dB chip in [-28, -4] with NaN nodata swath border
        vv_db_in = rng.uniform(-24.0, -4.0, size=(48, 48)).astype(np.float32)
        vh_db_in = (vv_db_in - rng.uniform(5.0, 10.0, size=(48, 48))).astype(np.float32)
        vv_db_in[:4, :] = np.nan
        vh_db_in[:, :3] = np.nan

        self.assertEqual(detect_sar_domain(vv_db_in, vh_db_in), "db")
        feat_db_auto = build_dual_pol_features(
            vv_db_in, vh_db_in, input_domain="auto", speckle_filter="none"
        )
        feat_db_explicit = build_dual_pol_features(
            vv_db_in, vh_db_in, input_domain="db", speckle_filter="none"
        )
        self.assertIsInstance(feat_db_auto, DualPolFeatures)
        np.testing.assert_array_equal(feat_db_auto.valid_mask, feat_db_explicit.valid_mask)
        np.testing.assert_allclose(
            feat_db_auto.stacked_features, feat_db_explicit.stacked_features, atol=1e-6
        )

        # Bounds and nodata zeroing
        self.assertEqual(feat_db_auto.stacked_features.shape, (3, 48, 48))
        self.assertEqual(feat_db_auto.rgb_composite.shape, (48, 48, 3))
        self.assertEqual(feat_db_auto.stacked_features.dtype, np.float32)
        self.assertEqual(feat_db_auto.rgb_composite.dtype, np.float32)
        self.assertGreaterEqual(float(feat_db_auto.stacked_features.min()), 0.0)
        self.assertLessEqual(float(feat_db_auto.stacked_features.max()), 1.0)
        self.assertGreaterEqual(float(feat_db_auto.rgb_composite.min()), 0.0)
        self.assertLessEqual(float(feat_db_auto.rgb_composite.max()), 1.0)
        self.assertTrue(np.all(feat_db_auto.stacked_features[:, ~feat_db_auto.valid_mask] == 0.0))
        self.assertTrue(np.all(feat_db_auto.rgb_composite[~feat_db_auto.valid_mask] == 0.0))

        # Cross-pol ratio check on valid pixels: VH_dB - VV_dB
        valid = feat_db_auto.valid_mask
        np.testing.assert_allclose(
            feat_db_auto.cross_pol_ratio_db[valid],
            vh_db_in[valid] - vv_db_in[valid],
            atol=1e-5,
        )

        # 2) Linear σ⁰ inputs with 0.0 nodata border -> "auto" detects "linear"
        vv_lin_in = rng.uniform(0.005, 0.25, size=(48, 48)).astype(np.float32)
        vh_lin_in = (vv_lin_in * rng.uniform(0.1, 0.3, size=(48, 48))).astype(np.float32)
        vv_lin_in[-3:, :] = 0.0
        self.assertEqual(detect_sar_domain(vv_lin_in, vh_lin_in), "linear")

        feat_lin_auto = build_dual_pol_features(
            vv_lin_in, vh_lin_in, input_domain="auto", speckle_filter="refined_lee"
        )
        feat_lin_explicit = build_dual_pol_features(
            vv_lin_in, vh_lin_in, input_domain="linear", speckle_filter="refined_lee"
        )
        np.testing.assert_allclose(
            feat_lin_auto.stacked_features, feat_lin_explicit.stacked_features, atol=1e-6
        )
        self.assertTrue(np.all(~feat_lin_auto.valid_mask[-3:, :]))
        self.assertTrue(np.all(feat_lin_auto.stacked_features[:, -3:, :] == 0.0))

        # 3) Verify dB input + speckle_filter converts through linear σ⁰ identically to linear input
        vv_clean_lin = rng.uniform(0.006, 0.20, size=(40, 40)).astype(np.float32)
        vh_clean_lin = (vv_clean_lin * 0.2).astype(np.float32)
        vv_clean_db, _ = linear_to_db(vv_clean_lin)
        vh_clean_db, _ = linear_to_db(vh_clean_lin)
        for filt_name in ("lee", "frost", "refined_lee"):
            f_from_lin = build_dual_pol_features(
                vv_clean_lin, vh_clean_lin, input_domain="linear", speckle_filter=filt_name
            )
            f_from_db = build_dual_pol_features(
                vv_clean_db, vh_clean_db, input_domain="db", speckle_filter=filt_name
            )
            np.testing.assert_allclose(
                f_from_db.stacked_features, f_from_lin.stacked_features, atol=1e-4
            )

        # 4) All-NaN empty swath corner tile safety
        nan_tile = np.full((32, 32), np.nan, dtype=np.float32)
        feat_empty = build_dual_pol_features(
            nan_tile, nan_tile, input_domain="auto", speckle_filter="lee"
        )
        self.assertFalse(bool(np.any(feat_empty.valid_mask)))
        self.assertEqual(float(np.max(np.abs(feat_empty.stacked_features))), 0.0)


class TestSpeckleFiltersAndMetrics(unittest.TestCase):
    """Tests for L=4 Gamma multiplicative speckle suppression (ENL) and step-edge preservation (EPI)."""

    def test_gamma_speckle_enl_and_step_edge_epi(self) -> None:
        rng = np.random.default_rng(2026)
        height, width = 512, 512
        looks = 4.0
        sigma0_water = 0.006
        sigma0_land = 0.16

        clean_sigma0 = np.full((height, width), sigma0_water, dtype=np.float64)
        clean_sigma0[:, width // 2 :] = sigma0_land

        # Realistic L=4-look multiplicative Gamma(L, 1/L) speckle with E[u]=1, Var(u)=1/4
        gamma_noise = rng.gamma(shape=looks, scale=1.0 / looks, size=(height, width))
        noisy_sigma0 = (clean_sigma0 * gamma_noise).astype(np.float32)

        boxcar = uniform_filter(noisy_sigma0.astype(np.float64), size=7, mode="reflect").astype(
            np.float32
        )
        lee = lee_filter(noisy_sigma0, window_size=7, enl_looks=looks)
        lee_auto = lee_filter(noisy_sigma0, window_size=7, enl_looks=None)

        t0 = time.perf_counter()
        frost = frost_filter(noisy_sigma0, window_size=7, damping=1.0, enl_looks=looks)
        frost_elapsed = time.perf_counter() - t0

        refined_lee = refined_lee_filter(noisy_sigma0, window_size=7, enl_looks=looks)

        # Speed sanity on 512x512
        self.assertLess(frost_elapsed, 0.30)

        # Homogeneous interior masks well away from the x = width // 2 boundary
        water_mask = np.zeros((height, width), dtype=bool)
        water_mask[16:-16, 16 : width // 2 - 16] = True
        land_mask = np.zeros((height, width), dtype=bool)
        land_mask[16:-16, width // 2 + 16 : -16] = True

        enl_raw_water = equivalent_number_of_looks(noisy_sigma0, mask=water_mask)
        enl_raw_land = equivalent_number_of_looks(noisy_sigma0, mask=land_mask)
        self.assertGreater(enl_raw_water, 3.5)
        self.assertLess(enl_raw_water, 4.5)
        self.assertGreater(enl_raw_land, 3.5)
        self.assertLess(enl_raw_land, 4.5)

        for name, filtered in (
            ("lee", lee),
            ("lee_auto", lee_auto),
            ("frost", frost),
            ("refined_lee", refined_lee),
        ):
            self.assertEqual(filtered.dtype, np.float32)
            self.assertEqual(filtered.shape, (height, width))
            enl_w = equivalent_number_of_looks(filtered, mask=water_mask)
            enl_l = equivalent_number_of_looks(filtered, mask=land_mask)
            self.assertGreater(
                enl_w,
                2.5 * enl_raw_water,
                msg=f"{name} failed water ENL target: {enl_w:.2f} vs raw {enl_raw_water:.2f}",
            )
            self.assertGreater(
                enl_l,
                2.5 * enl_raw_land,
                msg=f"{name} failed land ENL target: {enl_l:.2f} vs raw {enl_raw_land:.2f}",
            )
            # Radiometric mean preservation within 3%
            self.assertAlmostEqual(
                float(filtered[water_mask].mean()), sigma0_water, delta=0.03 * sigma0_water
            )
            self.assertAlmostEqual(
                float(filtered[land_mask].mean()), sigma0_land, delta=0.03 * sigma0_land
            )

        # Shoreline step-edge ROI straddling the exact water/land discontinuity (cols 255..256)
        edge_mask = np.zeros((height, width), dtype=bool)
        edge_mask[:, width // 2 - 1 : width // 2 + 1] = True

        # 1) 2D shoreline EPI in calibrated σ⁰ dB domain (homoscedastic additive speckle in dB)
        noisy_db, _ = linear_to_db(noisy_sigma0)
        boxcar_db, _ = linear_to_db(boxcar)
        lee_db, _ = linear_to_db(lee)
        refined_lee_db, _ = linear_to_db(refined_lee)

        epi_db_box = edge_preservation_index(noisy_db, boxcar_db, mask=edge_mask)
        epi_db_lee = edge_preservation_index(noisy_db, lee_db, mask=edge_mask)
        epi_db_refined = edge_preservation_index(noisy_db, refined_lee_db, mask=edge_mask)

        self.assertGreater(epi_db_lee, epi_db_box)
        self.assertGreater(epi_db_refined, epi_db_box)
        self.assertGreater(epi_db_refined, epi_db_lee)

        # 2) Linear σ⁰ cross-edge step profile EPI & dark-water halo suppression check
        profile_mask = edge_mask[:2, :]
        noisy_prof = np.broadcast_to(noisy_sigma0.mean(axis=0, keepdims=True), (2, width))
        box_prof = np.broadcast_to(boxcar.mean(axis=0, keepdims=True), (2, width))
        lee_prof = np.broadcast_to(lee.mean(axis=0, keepdims=True), (2, width))
        refined_prof = np.broadcast_to(refined_lee.mean(axis=0, keepdims=True), (2, width))

        epi_lin_box = edge_preservation_index(noisy_prof, box_prof, mask=profile_mask)
        epi_lin_lee = edge_preservation_index(noisy_prof, lee_prof, mask=profile_mask)
        epi_lin_refined = edge_preservation_index(noisy_prof, refined_prof, mask=profile_mask)

        self.assertGreater(epi_lin_refined, epi_lin_box)
        self.assertGreater(epi_lin_refined, epi_lin_lee)
        self.assertGreater(epi_lin_refined, 0.95)

        # Adjacent water column (width//2 - 1) must not suffer bright land halo in refined_lee
        water_edge_bias_lee = abs(float(lee[:, width // 2 - 1].mean()) - sigma0_water)
        water_edge_bias_refined = abs(float(refined_lee[:, width // 2 - 1].mean()) - sigma0_water)
        self.assertLess(water_edge_bias_refined, 0.25 * water_edge_bias_lee)

    def test_diagonal_edge_and_nan_robustness(self) -> None:
        rng = np.random.default_rng(77)
        yy, xx = np.mgrid[0:128, 0:128]
        diag_clean = np.where(yy > xx, 0.16, 0.006).astype(np.float64)
        diag_noisy = (diag_clean * rng.gamma(4.0, 0.25, size=(128, 128))).astype(np.float32)

        # Inject NaNs at corner to verify zero NaN propagation into neighbors
        diag_with_nan = diag_noisy.copy()
        diag_with_nan[:5, :5] = np.nan

        for filt_fn in (lee_filter, frost_filter, refined_lee_filter):
            res = filt_fn(diag_with_nan, window_size=7)
            self.assertTrue(np.all(np.isfinite(res)))
            self.assertTrue(np.all(res[:5, :5] == 0.0))
            self.assertTrue(np.all(res[6:, 6:] > 0.0))

        # 1-pixel thin diagonal contour mask support in edge_preservation_index
        thin_diag_mask = yy == xx
        noisy_db, _ = linear_to_db(diag_noisy)
        box_db, _ = linear_to_db(
            uniform_filter(diag_noisy.astype(np.float64), size=7, mode="reflect")
        )
        rlee_db, _ = linear_to_db(refined_lee_filter(diag_noisy, window_size=7, enl_looks=4.0))
        self.assertGreater(
            edge_preservation_index(noisy_db, rlee_db, mask=thin_diag_mask),
            edge_preservation_index(noisy_db, box_db, mask=thin_diag_mask),
        )


if __name__ == "__main__":
    unittest.main()
