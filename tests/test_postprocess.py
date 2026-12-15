"""Unit tests for point-cloud post-processing, plane fitting, and 3D circle fitting."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from postprocess import (
    PostProcessConfig,
    apply_postprocess,
    compute_plane_deviation_colors,
    filter_outliers,
    fit_circle_3d,
    fit_plane_ransac,
    verify_planar_holes_precision,
    plane_signed_distances,
    smooth_cloud_bilateral,
)


def _make_dense_grid_with_outliers() -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 13), np.linspace(-0.08, 0.08, 13))
    x = xs.ravel()
    y = ys.ravel()
    # Slight tilt: z = 2.0 + 0.15 * x - 0.10 * y
    z = 2.0 + 0.15 * x - 0.10 * y
    cluster = np.column_stack([x, y, z]).astype(np.float32)
    outliers = np.array(
        [
            [0.9, 0.8, 3.2],
            [-0.8, 0.7, 1.3],
            [0.0, 0.0, 2.65],
        ],
        dtype=np.float32,
    )
    pts = np.vstack([cluster, outliers])
    inten = np.full(len(pts), 180.0, dtype=np.float32)
    inten[-3:] = 90.0
    return pts, inten


class TestPostProcess(unittest.TestCase):
    def test_filter_outliers_ror_and_sor_both_backends(self) -> None:
        pts, inten = _make_dense_grid_with_outliers()
        n_cluster = len(pts) - 3

        for method in ("ror", "sor"):
            for backend in ("default", "python"):
                ctx = (
                    patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"})
                    if backend == "python"
                    else patch.dict(os.environ, {}, clear=False)
                )
                with ctx:
                    kept_p, kept_i, removed = filter_outliers(
                        pts,
                        inten,
                        method=method,
                        radius_m=0.025,
                        min_neighbors=3,
                        k_neighbors=6,
                        std_ratio=1.8,
                    )
                self.assertEqual(len(kept_p), n_cluster, f"{method}/{backend} kept={len(kept_p)}")
                self.assertEqual(len(kept_i), n_cluster)
                self.assertEqual(removed, 3)
                # Verify none of the far outliers survived
                self.assertTrue(np.all(kept_i == 180.0))

    def test_smooth_cloud_bilateral_preserves_step_and_reduces_noise(self) -> None:
        rng = np.random.default_rng(7)
        xs, ys = np.meshgrid(np.linspace(-0.04, 0.04, 21), np.linspace(-0.04, 0.04, 21))
        x = xs.ravel()
        y = ys.ravel()
        # Sharp 20 mm Z-step across x = 0 so bilateral edge-preservation is tested
        z_clean = np.where(x >= 0.0, 2.020, 2.000)
        z_noisy = z_clean + rng.normal(0.0, 0.0012, size=len(x))
        pts_noisy = np.column_stack([x, y, z_noisy]).astype(np.float32)

        for backend in ("default", "python"):
            ctx = (
                patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"})
                if backend == "python"
                else patch.dict(os.environ, {}, clear=False)
            )
            with ctx:
                smoothed = smooth_cloud_bilateral(pts_noisy, radius_m=0.009)
            self.assertEqual(smoothed.shape, pts_noisy.shape)
            mse_before = float(np.mean((pts_noisy[:, 2] - z_clean) ** 2))
            mse_after = float(np.mean((smoothed[:, 2] - z_clean) ** 2))
            self.assertLess(mse_after, mse_before * 0.65, f"backend={backend}")
            # Step height across sides should stay > 16 mm (true step = 20 mm)
            hi = float(np.median(smoothed[x > 0.015, 2]))
            lo = float(np.median(smoothed[x < -0.015, 2]))
            self.assertGreater((hi - lo) * 1000.0, 16.0)

    def test_fit_plane_ransac_global_and_seeded(self) -> None:
        xs, ys = np.meshgrid(np.linspace(-0.15, 0.15, 25), np.linspace(-0.15, 0.15, 25))
        x = xs.ravel()
        y = ys.ravel()
        # Plane A (large table): z = 2.0 + 0.1*x
        pts_a = np.column_stack([x, y, 2.0 + 0.10 * x]).astype(np.float32)

        # Plane B (local slanted side block centered at x=0.45, y=0.0, z=1.95): z = 1.95 - 0.5*(x-0.45) + 0.2*y
        xb, yb = np.meshgrid(np.linspace(0.38, 0.52, 11), np.linspace(-0.07, 0.07, 11))
        xb = xb.ravel()
        yb = yb.ravel()
        pts_b = np.column_stack([xb, yb, 1.95 - 0.50 * (xb - 0.45) + 0.20 * yb]).astype(np.float32)

        # Protrusion closer to camera (smaller Z -> positive camera-facing distance!)
        bump = np.array([[0.0, 0.0, 1.985], [0.01, 0.01, 1.980]], dtype=np.float32)
        all_pts = np.vstack([pts_a, pts_b, bump])

        plane_g = fit_plane_ransac(all_pts, dist_thresh_m=0.002)
        self.assertFalse(plane_g["seeded"])
        self.assertEqual(plane_g["inlier_count"], len(pts_a))
        self.assertEqual(len(plane_g["quad_corners"]), 4)
        self.assertLess(plane_g["rmse_mm"], 0.1)
        # Normal faces camera origin (0,0,0), so dot(n, centroid) < 0 and bump has +mm distance
        cen = np.asarray(plane_g["centroid"])
        nrm = np.asarray(plane_g["normal"])
        self.assertLess(float(np.dot(nrm, cen)), 0.0)
        sd_bump = plane_signed_distances(bump, plane_g)
        self.assertTrue(np.all(sd_bump > 0.010))

        cols, span_mm = compute_plane_deviation_colors(all_pts, plane_g)
        self.assertEqual(cols.shape, (len(all_pts), 3))
        self.assertEqual(cols.dtype, np.uint8)
        self.assertGreater(span_mm, 0.0)

        # Seeded fit near Plane B must pick Plane B, not the larger Plane A
        plane_b = fit_plane_ransac(
            all_pts,
            dist_thresh_m=0.002,
            seed_point=[0.45, 0.0, 1.95],
            seed_radius_m=0.12,
        )
        self.assertTrue(plane_b["seeded"])
        self.assertLess(abs(plane_b["centroid"][0] - 0.45), 0.02)
        self.assertLess(plane_b["rmse_mm"], 0.1)
        self.assertGreater(plane_b["tilt_deg"], plane_g["tilt_deg"] + 10.0)

    def test_fit_circle_3d_exact_and_degenerate_guard(self) -> None:
        center = np.array([0.12, -0.05, 1.80], dtype=np.float64)
        # Orthonormal basis on a tilted 3D plane
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v = np.array([0.0, 0.8, 0.6], dtype=np.float64)
        radius = 0.025  # 50 mm diameter
        angles = np.deg2rad([10.0, 125.0, 240.0, 310.0])
        pts = np.array([center + radius * (np.cos(a) * u + np.sin(a) * v) for a in angles])

        res = fit_circle_3d(pts)
        self.assertAlmostEqual(res["radius_mm"], 25.0, places=2)
        self.assertAlmostEqual(res["diameter_mm"], 50.0, places=2)
        self.assertLess(res["rmse_mm"], 1e-4)
        self.assertEqual(len(res["ring_points"]), 48)
        np.testing.assert_allclose(res["center"], center, atol=1e-4)

        with self.assertRaises(ValueError):
            fit_circle_3d(pts[:2])
        with self.assertRaises(ValueError):
            fit_circle_3d(np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]]))

    def test_apply_postprocess_actions_and_alignment(self) -> None:
        xs, ys = np.meshgrid(np.linspace(-0.10, 0.10, 15), np.linspace(-0.10, 0.10, 15))
        x = xs.ravel()
        y = ys.ravel()
        # Tilted base plane + elevated bump (closer to camera -> Z smaller by 20 mm)
        z_plane = 2.0 + 0.25 * x - 0.15 * y
        plane_pts = np.column_stack([x, y, z_plane]).astype(np.float32)
        bump_pts = np.array([[0.0, 0.0, 1.980], [0.002, 0.002, 1.978]], dtype=np.float32)
        outlier = np.array([[0.8, 0.8, 3.0]], dtype=np.float32)
        pts = np.vstack([plane_pts, bump_pts, outlier])
        inten = np.full(len(pts), 150.0, dtype=np.float32)

        # 1. keep_above + ROR
        cfg_keep = PostProcessConfig.from_dict(
            {
                "outlier_method": "ror",
                "ror_radius_mm": 30.0,
                "ror_min_neighbors": 1,
                "plane_action": "keep_above",
                "plane_dist_thresh_mm": 2.0,
                "plane_keep_offset_mm": 5.0,
            }
        )
        # Note bump_pts (2 points 2.8mm apart) stay if ror_min_neighbors=1 while isolated outlier is dropped
        p_keep, i_keep, rep_keep = apply_postprocess(pts, inten, cfg_keep)
        self.assertEqual(rep_keep["outliers_removed"], 1)
        self.assertEqual(rep_keep["final_points"], 2)
        self.assertEqual(len(p_keep), len(i_keep))

        # 2. remove_plane
        cfg_rem = PostProcessConfig.from_dict(
            {"plane_action": "remove_plane", "plane_dist_thresh_mm": 2.0}
        )
        p_rem, _, rep_rem = apply_postprocess(np.vstack([plane_pts, bump_pts]), inten[:-1], cfg_rem)
        self.assertEqual(rep_rem["plane_removed"], len(plane_pts))
        self.assertEqual(len(p_rem), 2)

        # 3. align_z_plane + voxel downsampling
        cfg_align = PostProcessConfig.from_dict(
            {"plane_action": "align_z_plane", "plane_dist_thresh_mm": 2.0, "voxel_size_mm": 20.0}
        )
        p_al, _, rep_al = apply_postprocess(plane_pts, inten[: len(plane_pts)], cfg_align)
        self.assertLess(rep_al["final_points"], rep_al["voxel_before"])
        # After Z alignment, variance of Z across the formerly tilted plane drops close to 0
        self.assertLess(float(np.std(p_al[:, 2])), 1e-4)

        # 4. align_y_up
        cfg_y = PostProcessConfig.from_dict({"plane_action": "align_y_up", "plane_dist_thresh_mm": 2.0})
        p_y, _, _ = apply_postprocess(plane_pts, inten[: len(plane_pts)], cfg_y)
        self.assertLess(float(np.std(p_y[:, 1])), 1e-4)



    def test_verify_planar_holes_precision_finds_holes_past_background_wall(self) -> None:
        # Construct a larger solid background wall (Z=5.0m) + perforated D28 bench plane (Z=3.0m)
        wx, wy = np.meshgrid(np.linspace(-0.8, 0.8, 70), np.linspace(-0.6, 0.6, 55))
        wall = np.column_stack([wx.ravel(), wy.ravel(), np.full(wx.size, 5.0)]).astype(np.float32)

        bx, by = np.meshgrid(np.arange(-0.35, 0.355, 0.0045), np.arange(-0.08, 0.085, 0.002))
        px, py = bx.ravel(), by.ravel()
        centers = [(-0.20, 0.0), (-0.10, 0.0), (0.0, 0.0), (0.10, 0.0), (0.20, 0.0)]
        keep = np.ones(len(px), dtype=bool)
        for cx, cy in centers:
            keep &= ((px - cx) ** 2 + (py - cy) ** 2) >= (0.014 ** 2)
        bench = np.column_stack([px[keep], py[keep], np.full(int(keep.sum()), 3.0)]).astype(np.float32)

        res = verify_planar_holes_precision(np.vstack([wall, bench]), expected_diam_mm=28.0)
        self.assertTrue(res["found"])
        self.assertEqual(res["hole_count"], 5)
        self.assertAlmostEqual(res["stacked_diameter_mm"], 28.0, delta=1.5)
        self.assertTrue(res["pass"])
        self.assertIsNotNone(res["grid_pitch_x_mm"])
        self.assertAlmostEqual(res["grid_pitch_x_mm"], 100.0, delta=2.0)

        empty = verify_planar_holes_precision(wall, expected_diam_mm=28.0)
        self.assertFalse(empty["found"])
        self.assertEqual(empty["hole_count"], 0)


if __name__ == "__main__":
    unittest.main()
