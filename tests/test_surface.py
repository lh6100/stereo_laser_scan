"""Unit tests for surface normal estimation, RIMLS upsampling, Marching Cubes mesh, and STL/OBJ/PLY I/O."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reconstruct import use_native_recon_backend
from surface import (
    estimate_normals,
    mesh_to_obj_bytes,
    mesh_to_stl_bytes,
    npu_upsample_available,
    read_mesh_ply,
    reconstruct_surface_mesh,
    upsample_surface_npu,
    upsample_surface_rimls,
    write_mesh_ply,
)


def _make_sphere_points(center=(0.0, 0.0, 2.0), radius=0.08, n_lat=28, n_lon=56) -> tuple[np.ndarray, np.ndarray]:
    thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    th, ph = np.meshgrid(thetas, phis, indexing="ij")
    x = center[0] + radius * np.sin(th) * np.cos(ph)
    y = center[1] + radius * np.sin(th) * np.sin(ph)
    z = center[2] + radius * np.cos(th)
    pts = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    inten = np.full(len(pts), 180.0, dtype=np.float32)
    return pts, inten


def _make_striped_step_plates() -> tuple[np.ndarray, np.ndarray]:
    # Simulates real stereo-laser anisotropy: 2.2 mm intra-line (y), 7.0 mm inter-line (x)
    ys = np.arange(-0.08, 0.081, 0.0022)
    xs_left = np.arange(-0.08, -0.015, 0.0070)
    xs_right = np.arange(0.015, 0.081, 0.0070)

    gx_l, gy_l = np.meshgrid(xs_left, ys, indexing="ij")
    pts_l = np.column_stack([gx_l.ravel(), gy_l.ravel(), np.full(gx_l.size, 2.000)]).astype(np.float32)

    gx_r, gy_r = np.meshgrid(xs_right, ys, indexing="ij")
    # 35 mm closer to camera on right plate
    pts_r = np.column_stack([gx_r.ravel(), gy_r.ravel(), np.full(gx_r.size, 1.965)]).astype(np.float32)

    pts = np.vstack([pts_l, pts_r])
    inten = np.full(len(pts), 160.0, dtype=np.float32)
    return pts, inten


class TestSurfaceReconstruction(unittest.TestCase):
    def test_estimate_normals_and_bilateral_denoising(self) -> None:
        rng = np.random.default_rng(19)
        xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 25), np.linspace(-0.08, 0.08, 25))
        x, y = xs.ravel(), ys.ravel()
        z_clean = 2.0 + 0.15 * x - 0.10 * y
        z_noisy = z_clean + rng.normal(0.0, 0.0014, size=len(x))
        pts = np.column_stack([x, y, z_noisy]).astype(np.float32)

        # True normal facing camera (-Z)
        n_true = np.array([0.15, -0.10, -1.0], dtype=np.float64)
        n_true /= np.linalg.norm(n_true)

        for backend in ("default", "python"):
            ctx = (
                patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"})
                if backend == "python"
                else patch.dict(os.environ, {}, clear=False)
            )
            with ctx:
                den_pts, nrms = estimate_normals(pts, radius_m=0.018, smooth_iters=2)
            self.assertEqual(nrms.shape, pts.shape)
            dots = nrms.astype(np.float64) @ n_true
            self.assertGreater(float(np.median(dots)), 0.985, f"backend={backend}")
            if backend == "default" and use_native_recon_backend():
                err_before = float(np.sqrt(np.mean((z_noisy - z_clean) ** 2)))
                err_after = float(np.sqrt(np.mean((den_pts[:, 2] - z_clean) ** 2)))
                self.assertLess(err_after, err_before * 0.65)

    @unittest.skipUnless(use_native_recon_backend(), "Requires compiled libstereo_reconstruct.so")
    def test_sphere_normals_bfs_consistent_around_closed_object(self) -> None:
        center = np.array([0.0, 0.0, 2.0], dtype=np.float64)
        pts, _ = _make_sphere_points(center=tuple(center), radius=0.08, n_lat=30, n_lon=60)
        _, nrms = estimate_normals(pts, radius_m=0.018, smooth_iters=0)
        radial = pts.astype(np.float64) - center
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        dots = np.sum(nrms.astype(np.float64) * radial, axis=1)
        # Even the back hemisphere away from camera must consistently face outward!
        self.assertGreater(float(np.min(dots)), 0.85)
        self.assertGreater(float(np.mean(dots)), 0.98)

    def test_upsample_rimls_fills_interline_gaps_without_bridging_steps(self) -> None:
        pts, inten = _make_striped_step_plates()
        for backend in ("default", "python"):
            ctx = (
                patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"})
                if backend == "python"
                else patch.dict(os.environ, {}, clear=False)
            )
            with ctx:
                up_pts, up_nrm, up_int, stats = upsample_surface_rimls(
                    pts,
                    inten,
                    target_spacing_m=0.0025,
                    normal_radius_m=0.016,
                    smooth_iters=1,
                    support_radius_m=0.016,
                    edge_sigma_m=0.006,
                )
            self.assertEqual(len(up_pts), len(up_nrm))
            self.assertEqual(len(up_pts), len(up_int))
            self.assertGreater(stats["final_points"], int(stats["initial_points"] * 1.6), f"backend={backend}")
            # Must NOT bridge across the 35 mm Z jump into the forbidden (1.972..1.993) m band
            in_gap_band = (up_pts[:, 2] > 1.972) & (up_pts[:, 2] < 1.993)
            self.assertEqual(int(np.sum(in_gap_band)), 0, f"backend={backend} bridged Z step!")

    @unittest.skipUnless(use_native_recon_backend(), "Requires compiled libstereo_reconstruct.so")
    def test_reconstruct_surface_mesh_sphere_and_striped_plane(self) -> None:
        # 1. Closed sphere mesh verification
        center = np.array([0.0, 0.0, 2.0], dtype=np.float64)
        radius = 0.08
        s_pts, s_int = _make_sphere_points(center=tuple(center), radius=radius, n_lat=32, n_lon=64)
        mesh, rep = reconstruct_surface_mesh(
            s_pts,
            s_int,
            voxel_size_m=0.005,
            upsample_before_mesh=False,
            normal_radius_m=0.018,
            smooth_iters=0,
            taubin_iters=1,
            min_island_tris=10,
        )
        verts = mesh["vertices"]
        norms = mesh["normals"]
        faces = mesh["faces"]
        self.assertGreater(len(verts), 400)
        self.assertGreater(len(faces), 800)
        self.assertTrue(np.all(np.isfinite(verts)))
        self.assertTrue(np.all(np.isfinite(norms)))

        radial = verts.astype(np.float64) - center
        dists = np.linalg.norm(radial, axis=1)
        self.assertLess(abs(float(np.mean(dists)) - radius), 0.003)
        unit_rad = radial / np.maximum(1e-9, dists[:, None])
        ndots = np.sum(norms.astype(np.float64) * unit_rad, axis=1)
        self.assertGreater(float(np.mean(ndots)), 0.97)
        true_area = 4.0 * np.pi * (radius ** 2)
        self.assertLess(abs(rep["surface_area_m2"] - true_area) / true_area, 0.10)

        # 2. Striped tilted plane bridged via auto RIMLS + Marching Cubes
        ys = np.arange(-0.08, 0.081, 0.0022)
        xs = np.arange(-0.08, 0.081, 0.0070)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        p_pts = np.column_stack([gx.ravel(), gy.ravel(), 2.0 + 0.20 * gx.ravel()]).astype(np.float32)
        p_int = np.full(len(p_pts), 150.0, dtype=np.float32)
        p_mesh, p_rep = reconstruct_surface_mesh(
            p_pts,
            p_int,
            voxel_size_m=0.005,
            upsample_before_mesh=True,
            upsample_spacing_m=0.0025,
            normal_radius_m=0.018,
            taubin_iters=2,
        )
        self.assertGreater(p_rep["tri_count"], 400)
        n_plane = np.array([0.20, 0.0, -1.0], dtype=np.float64)
        n_plane /= np.linalg.norm(n_plane)
        p_dots = p_mesh["normals"].astype(np.float64) @ n_plane
        self.assertGreater(float(np.median(p_dots)), 0.98)

    def test_mesh_ply_stl_obj_exporters(self) -> None:
        verts = np.array([[0, 0, 1.0], [0.1, 0, 1.0], [0, 0.1, 1.0]], dtype=np.float32)
        norms = np.array([[0, 0, -1], [0, 0, -1], [0, 0, -1]], dtype=np.float32)
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        inten = np.array([100, 150, 200], dtype=np.float32)
        faces = np.array([[0, 2, 1]], dtype=np.int32)

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "surface_mesh.ply")
            write_mesh_ply(p, verts, norms, rgb, inten, faces)
            loaded = read_mesh_ply(p)
            np.testing.assert_allclose(loaded["vertices"], verts, atol=1e-6)
            np.testing.assert_allclose(loaded["normals"], norms, atol=1e-6)
            np.testing.assert_array_equal(loaded["rgb"], rgb)
            np.testing.assert_array_equal(loaded["faces"], faces)

        stl_mm = mesh_to_stl_bytes(verts, faces, scale=1000.0)
        self.assertEqual(len(stl_mm), 84 + 50)
        self.assertEqual(struct.unpack("<I", stl_mm[80:84])[0], 1)
        # faces=[[0,2,1]]: STL vertex1=verts[2] (Y=100mm), STL vertex2=verts[1] (X=100mm)
        v1y = struct.unpack("<f", stl_mm[84 + 28 : 84 + 32])[0]
        v2x = struct.unpack("<f", stl_mm[84 + 36 : 84 + 40])[0]
        self.assertAlmostEqual(v1y, 100.0, places=3)
        self.assertAlmostEqual(v2x, 100.0, places=3)

        obj_text = mesh_to_obj_bytes(verts, norms, faces, scale=1.0).decode("ascii")
        self.assertIn("v 0.10000 0.00000 1.00000", obj_text)
        self.assertIn("vn 0.00000 0.00000 -1.00000", obj_text)
        self.assertIn("f 1//1 3//3 2//2", obj_text)

    def test_npu_missing_model_and_invalid_method_guards(self):
        self.assertFalse(npu_upsample_available("/nonexistent/path/missing_model.rknn"))
        pts = np.random.default_rng(7).normal(size=(30, 3)).astype(np.float32)
        inten = np.full((30,), 150.0, dtype=np.float32)
        if use_native_recon_backend():
            with self.assertRaises(ValueError):
                reconstruct_surface_mesh(pts, inten, upsample_before_mesh=True, upsample_method="invalid")
            with self.assertRaises(FileNotFoundError):
                upsample_surface_npu(pts, inten, model_path="/nonexistent/path/missing_model.rknn")

    def test_npu_upsample_4x_count_and_accuracy(self):
        if not npu_upsample_available():
            self.skipTest("RK3588 NPU or pu_edge4x_rk3588.rknn unavailable on this host")
        rng = np.random.default_rng(42)
        # Sparse spherical dome around (0, 0, 1.0) with R=0.30 m
        theta = rng.uniform(-0.45, 0.45, size=384)
        phi = rng.uniform(-0.45, 0.45, size=384)
        r = 0.30
        x = r * np.sin(theta)
        y = r * np.sin(phi) * np.cos(theta)
        z = 1.0 - r * np.cos(theta) * np.cos(phi)
        pts = np.stack([x, y, z], axis=1).astype(np.float32)
        inten = np.linspace(80.0, 220.0, len(pts), dtype=np.float32)

        out_pts, out_nrm, out_int, stats = upsample_surface_npu(pts, inten, compute_normals=False)
        self.assertEqual(len(out_pts), 4 * len(pts))
        self.assertEqual(len(out_int), 4 * len(pts))
        self.assertEqual(out_nrm.shape, (0, 3))
        self.assertEqual(stats["method"], "npu")
        self.assertTrue(stats["npu_accelerated"])

        # All upsampled points remain tightly hugging the spherical surface R=0.30 m
        rad = np.linalg.norm(out_pts - np.array([0.0, 0.0, 1.0], dtype=np.float32), axis=1)
        self.assertLess(float(np.abs(rad - r).mean()), 0.008)

        # Also test meshing with upsample_method="npu"
        mesh, rep = reconstruct_surface_mesh(
            pts,
            inten,
            voxel_size_m=0.012,
            upsample_before_mesh=True,
            upsample_method="npu",
            normal_radius_m=0.035,
            support_radius_m=0.045,
            taubin_iters=1,
            min_island_tris=5,
        )
        self.assertEqual(rep["upsample_method"], "npu")
        self.assertGreater(rep["tri_count"], 20)
        self.assertEqual(len(mesh["faces"]), rep["tri_count"])


if __name__ == "__main__":
    unittest.main()
