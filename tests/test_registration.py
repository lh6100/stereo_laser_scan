"""Unit tests for multi-view FPFH + RANSAC + Point-to-Plane ICP registration and voxel fusion."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Tuple
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from registration import (
    fuse_point_clouds_with_transforms,
    register_and_fuse_scans,
    register_point_cloud_pair,
    registration_native_available,
    transform_points,
)


def _rotation_error_deg(r_est: np.ndarray, r_true: np.ndarray) -> float:
    tr = float(np.trace(r_est[:3, :3].T @ r_true[:3, :3]))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))))


def _make_asymmetric_surface(n: int = 5500, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.35, 0.35, n)
    v = rng.uniform(-0.35, 0.35, n)
    z = (
        1.2
        + 0.08 * np.sin(8.0 * u) * np.cos(7.0 * v)
        + 0.14 * np.exp(-((u - 0.11) ** 2 + (v + 0.09) ** 2) / 0.015)
        + 0.08 * u
        - 0.05 * (v ** 2)
    )
    pts = np.stack([u, v, z], axis=1).astype(np.float32)
    return pts, u


class TestMultiViewRegistration(unittest.TestCase):
    def test_pairwise_global_fpfh_and_point_to_plane_icp_large_angle(self):
        if not registration_native_available():
            self.skipTest("libstereo_reconstruct.so not compiled on this host")

        pts_full, u = _make_asymmetric_surface(6000, seed=123)
        rng = np.random.default_rng(99)
        dst = np.ascontiguousarray(pts_full[u <= 0.18] + rng.normal(0, 0.0003, size=(int((u <= 0.18).sum()), 3)).astype(np.float32))
        src_raw = pts_full[u >= -0.15] + rng.normal(0, 0.0003, size=(int((u >= -0.15).sum()), 3)).astype(np.float32)

        ay, ap, ar = math.radians(65.0), math.radians(20.0), math.radians(-14.0)
        ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        rx = np.array([[1, 0, 0], [0, math.cos(ap), -math.sin(ap)], [0, math.sin(ap), math.cos(ap)]])
        rz = np.array([[math.cos(ar), -math.sin(ar), 0], [math.sin(ar), math.cos(ar), 0], [0, 0, 1]])
        r_true = rz @ ry @ rx
        t_true = np.array([0.30, -0.22, 0.16], dtype=np.float64)
        T_true = np.eye(4, dtype=np.float64)
        T_true[:3, :3] = r_true
        T_true[:3, 3] = t_true
        src = transform_points(src_raw, np.linalg.inv(T_true))

        res = register_point_cloud_pair(src, dst)
        T_est = res["transform"]
        rot_err = _rotation_error_deg(T_est, T_true)
        trans_err_mm = float(np.linalg.norm(T_est[:3, 3] - t_true) * 1000.0)

        self.assertTrue(res["native_backend"])
        self.assertGreater(res["fitness"], 0.50)
        self.assertLess(res["inlier_rmse_mm"], 4.0)
        self.assertLess(rot_err, 0.30)
        self.assertLess(trans_err_mm, 2.5)

    def test_multiview_360_scrambled_fusion_and_voxel_averaging(self):
        if not registration_native_available():
            self.skipTest("libstereo_reconstruct.so not compiled on this host")

        rng = np.random.default_rng(7)
        theta = rng.uniform(0.0, 2.0 * math.pi, 9000)
        y = rng.uniform(-0.22, 0.22, 9000)
        rad = 0.22 + 0.045 * np.sin(3.0 * theta + 5.0 * y) + 0.03 * np.cos(2.0 * theta - 4.0 * y) + 0.025 * (theta < 2.2)
        C = np.array([0.0, 0.0, 1.2], dtype=np.float64)
        pts_world = np.stack([rad * np.sin(theta), y, 1.2 - rad * np.cos(theta)], axis=1).astype(np.float32)

        def make_view(center_deg: float, span_deg: float = 140.0):
            c = math.radians(center_deg)
            dth = np.arctan2(np.sin(theta - c), np.cos(theta - c))
            m = np.abs(dth) <= math.radians(span_deg * 0.5)
            sub = pts_world[m].astype(np.float64)
            R = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]], dtype=np.float64)
            shift = np.array([0.12 * math.sin(c), 0.0, 0.15 * (1.0 - math.cos(c))], dtype=np.float64)
            local = ((sub - C) @ R.T + C + shift).astype(np.float32)
            return local, np.full((len(local),), 185.0, dtype=np.float32)

        v0, i0 = make_view(0.0)
        v90, i90 = make_view(90.0)
        v180, i180 = make_view(180.0)
        v270, i270 = make_view(270.0)

        # Intentionally pass 180 deg before 90 deg so spanning-tree must align 90/270 first and bridge 180
        fused_xyz, fused_int, rep = register_and_fuse_scans(
            [("scan_000", v0, i0), ("scan_180", v180, i180), ("scan_090", v90, i90), ("scan_270", v270, i270)],
            fusion_voxel_m=0.004,
            pre_ror=False,
        )
        self.assertEqual(rep["ref_scan_id"], "scan_000")
        self.assertEqual(rep["source_count"], 4)
        self.assertGreater(rep["min_fitness"], 0.30)
        self.assertLess(rep["mean_rmse_mm"], 3.0)
        self.assertLess(len(fused_xyz), rep["input_points_total"])
        self.assertEqual(len(fused_int), len(fused_xyz))

        # Check all 360 deg of world cylinder (note anchor v0 had shift=0 at Y!) are tightly covered
        d2_cov = ((pts_world[::4, None, :] - fused_xyz[None, :, :]) ** 2).sum(axis=2)
        cov_mm = np.sqrt(d2_cov.min(axis=1)) * 1000.0
        self.assertLess(float(cov_mm.mean()), 8.0)

    def test_low_overlap_rejection_and_python_fallback(self):
        pts_a = np.random.default_rng(1).normal(0.0, 0.05, size=(120, 3)).astype(np.float32)
        pts_b = np.random.default_rng(2).normal(0.0, 0.05, size=(120, 3)).astype(np.float32) + np.array([2.5, 0.0, 0.0], dtype=np.float32)
        ia = np.full((120,), 140.0, dtype=np.float32)
        ib = np.full((120,), 160.0, dtype=np.float32)

        if registration_native_available():
            with self.assertRaises(RuntimeError):
                register_and_fuse_scans(
                    [("scan_a", pts_a, ia), ("scan_b", pts_b, ib)],
                    min_fitness=0.20,
                    pre_ror=False,
                )

        # Verify Python fallback path runs cleanly with STEREO_RECON_BACKEND=python
        with patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"}):
            pts_full, _ = _make_asymmetric_surface(1200, seed=5)
            ang = math.radians(6.0)
            T_small = np.eye(4, dtype=np.float64)
            T_small[:3, :3] = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
            T_small[:3, 3] = [0.015, -0.010, 0.008]
            src_s = transform_points(pts_full, np.linalg.inv(T_small))
            r_py = register_point_cloud_pair(src_s, pts_full, max_corr_dist_m=0.05)
            self.assertFalse(r_py["native_backend"])
            self.assertLess(_rotation_error_deg(r_py["transform"], T_small), 1.5)

            fused_p, fused_i, fstats = fuse_point_clouds_with_transforms(
                [pts_full[:200], pts_full[100:300]],
                fusion_voxel_m=0.01,
            )
            self.assertFalse(fstats["native_backend"])
            self.assertGreater(len(fused_p), 100)
            self.assertEqual(len(fused_i), len(fused_p))


if __name__ == "__main__":
    unittest.main()
