"""Unit tests for Flask Web API routes without touching hardware GPIO, CAN, or cameras."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reconstruct import write_ply_xyzrgb
from scanner import build_scan_integrity
from web_app import ScannerWebService, create_app


class _FakeLaser:
    def __init__(self) -> None:
        self.on = False

    def is_on(self) -> bool:
        return self.on

    def set_state(self, on: bool) -> bool:
        self.on = bool(on)
        return self.on

    def status(self) -> dict:
        return {
            "ok": True,
            "gpio_num": 129,
            "pin_label": "Pin 11 (GPIO4_A1)",
            "on": self.on,
            "voltage": "3.3V" if self.on else "0V",
        }


class TestWebApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.scans_dir = self.td / "scans"
        self.scans_dir.mkdir()
        self.limits_path = self.td / "motor_limits.json"
        self.calib_path = self.td / "missing_calib.npz"

        self.svc = ScannerWebService(
            scans_dir=str(self.scans_dir),
            calib_path=str(self.calib_path),
            dm_repo=str(self.td),
            limits_path=str(self.limits_path),
            laser_ttl=_FakeLaser(),
        )
        self.client = create_app(self.svc).test_client()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_index_and_status(self) -> None:
        with self.client.get("/") as r_html:
            self.assertEqual(r_html.status_code, 200)
            html = r_html.data.decode("utf-8")
            self.assertIn("开启激光 (3.3V 亮)", html)
            self.assertIn("单程（左 → 右）", html)
            self.assertIn('href="/calib"', html)

        with self.client.get("/calib") as r_calib:
            self.assertEqual(r_calib.status_code, 200)
            chtml = r_calib.data.decode("utf-8")
            self.assertIn("双目相机在线自动标定", chtml)
            self.assertIn("自动均衡亮度", chtml)

        st = self.client.get("/api/status").get_json()
        self.assertFalse(st["busy"])
        self.assertFalse(st["calib_ready"])
        self.assertFalse(st["laser"]["on"])
        self.assertFalse(st["limits"]["ready"])

    def test_laser_ttl_endpoints_and_busy_lock(self) -> None:
        r1 = self.client.post("/api/laser", json={"on": True})
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.get_json()["on"])
        self.assertEqual(r1.get_json()["voltage"], "3.3V")

        # String "false" must parse to False rather than truthy bool("false")
        r2 = self.client.post("/api/laser", json={"on": "false"})
        self.assertEqual(r2.status_code, 200)
        self.assertFalse(r2.get_json()["on"])

        r3 = self.client.post("/api/laser", json={"action": "toggle"})
        self.assertEqual(r3.status_code, 200)
        self.assertTrue(r3.get_json()["on"])

        r_bad = self.client.post("/api/laser", json={})
        self.assertEqual(r_bad.status_code, 400)

        self.svc._op_lock.acquire()
        try:
            r_busy = self.client.post("/api/laser", json={"on": False})
            self.assertEqual(r_busy.status_code, 409)
        finally:
            self.svc._op_lock.release()

    def test_scan_listing_cloud_buffer_and_ply_download(self) -> None:
        sdir = self.scans_dir / "scan_20261210_000001"
        (sdir / "left").mkdir(parents=True)
        pts = np.array([[0.0, 0.0, 2.0], [0.1, 0.1, 3.0], [-0.1, 0.2, 4.0]], dtype=np.float32)
        write_ply_xyzrgb(str(sdir / "pointcloud.ply"), pts, np.array([100.0, 120.0, 140.0], dtype=np.float32))
        (sdir / "reconstruct_summary.json").write_text(json.dumps({"final_points": 3}), encoding="utf-8")

        scans = self.client.get("/api/scans").get_json()
        self.assertTrue(scans["ok"])
        self.assertEqual(len(scans["scans"]), 1)
        self.assertEqual(scans["scans"][0]["scan_id"], "scan_20261210_000001")

        cloud = self.client.get("/api/scans/scan_20261210_000001/cloud?max_points=100").get_json()
        self.assertTrue(cloud["ok"])
        self.assertEqual(cloud["raw_points"], 3)
        self.assertEqual(cloud["shown_points"], 3)
        self.assertEqual(cloud["z_min_m"], 2.0)
        self.assertEqual(cloud["z_max_m"], 4.0)

        with self.client.get("/api/scans/scan_20261210_000001/ply") as ply_dl:
            self.assertEqual(ply_dl.status_code, 200)
            self.assertIn(b"element vertex 3", ply_dl.data)

        missing = self.client.get("/api/scans/nonexistent/cloud")
        self.assertEqual(missing.status_code, 404)

    def test_scan_delete_integrity_and_ui_elements(self) -> None:
        integ_ok = build_scan_integrity(
            [{"left_complete": True, "right_complete": True}] * 10,
            10,
            {"left_incomplete": 0, "right_incomplete": 0, "left_dropped_stale": 0, "right_dropped_stale": 0, "resync_count": 0},
            [],
        )
        self.assertTrue(integ_ok["ok"])
        integ_bad = build_scan_integrity(
            [{"left_complete": False, "right_complete": True}] * 5,
            10,
            {"left_incomplete": 5, "right_incomplete": 0, "left_dropped_stale": 2, "right_dropped_stale": 0, "resync_count": 3},
            ["err1"],
        )
        self.assertFalse(integ_bad["ok"])
        self.assertEqual(integ_bad["dropped_stale"], 2)

        with self.client.get("/") as r_html:
            html = r_html.data.decode("utf-8")
            self.assertIn("integrityBanner", html)
            self.assertIn("deleteScan", html)
            self.assertIn("stereo_scanner_prefs_v1", html)
            self.assertIn("roi_2448x1024", html)
            self.assertIn("/api/scans/live", html)
            self.assertIn("bufferSubData", html)

        sdir = self.scans_dir / "scan_20261210_120000"
        (sdir / "left").mkdir(parents=True)
        pts = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
        write_ply_xyzrgb(str(sdir / "pointcloud.ply"), pts, np.array([120.0], dtype=np.float32))

        self.assertEqual(self.client.delete("/api/scans/not_a_scan").status_code, 400)
        self.assertEqual(self.client.delete("/api/scans/scan_99999999_000000").status_code, 404)

        self.svc._op_lock.acquire()
        try:
            self.assertEqual(self.client.delete("/api/scans/scan_20261210_120000").status_code, 409)
        finally:
            self.svc._op_lock.release()

        r_del = self.client.delete("/api/scans/scan_20261210_120000")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.get_json()["ok"])
        self.assertFalse(sdir.exists())
        self.assertEqual(len(self.client.get("/api/scans").get_json()["scans"]), 0)

    def test_live_cloud_buffer_incremental_deltas_and_route(self) -> None:
        buf = self.svc._live_cloud
        gen0 = buf.reset("scan_20261210_150000", z_min_m=1.5, z_max_m=5.0)
        c1 = np.array([[0.1, 0.2, 2.0], [0.2, 0.3, 2.5]], dtype=np.float32)
        c2 = np.array([[0.3, 0.4, 3.0], [0.4, 0.5, 3.5], [0.5, 0.6, 4.0]], dtype=np.float32)
        buf.append_points("scan_20261210_150000", c1, expected_gen=gen0)

        r1 = self.client.get(f"/api/scans/live?scan_id=scan_20261210_150000&cursor=0&gen={gen0}")
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertTrue(d1["ok"] and d1["active"] and not d1["reset"])
        self.assertEqual(d1["delta_points"], 2)
        self.assertEqual(d1["next_cursor"], 2)

        buf.append_points("scan_20261210_150000", c2, expected_gen=gen0)
        d2 = self.client.get(f"/api/scans/live?scan_id=scan_20261210_150000&cursor=2&gen={gen0}").get_json()
        self.assertEqual(d2["delta_points"], 3)
        self.assertEqual(d2["next_cursor"], 5)
        self.assertEqual(d2["total_points"], 5)

        gen1 = buf.replace_all("scan_20261210_150000", [c1, c2])
        self.assertGreater(gen1, gen0)
        d3 = self.client.get(f"/api/scans/live?scan_id=scan_20261210_150000&cursor=5&gen={gen0}").get_json()
        self.assertTrue(d3["reset"])
        self.assertEqual(d3["gen"], gen1)
        self.assertEqual(d3["delta_points"], 5)

        buf.clear_if("scan_20261210_150000")
        d4 = self.client.get("/api/scans/live?scan_id=scan_20261210_150000&cursor=0&gen=-1").get_json()
        self.assertFalse(d4["active"])

    def test_postprocess_fit_and_restore_api(self) -> None:
        with self.client.get("/") as r_html:
            html = r_html.data.decode("utf-8")
            self.assertIn("fitMainPlane", html)
            self.assertIn("runPostprocess", html)
            self.assertIn("restoreRawCloud", html)
            self.assertIn("overlay2d", html)
            self.assertIn("pickMode", html)
            self.assertIn("colorMode", html)

        scan_id = "scan_20261210_180000"
        sdir = self.scans_dir / scan_id
        (sdir / "left").mkdir(parents=True)

        xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 11), np.linspace(-0.08, 0.08, 11))
        x = xs.ravel()
        y = ys.ravel()
        plane_pts = np.column_stack([x, y, 2.0 + 0.1 * x]).astype(np.float32)
        bump_pts = np.array([[0.0, 0.0, 1.980], [0.005, 0.005, 1.978]], dtype=np.float32)
        outlier = np.array([[0.9, 0.9, 3.0]], dtype=np.float32)
        all_pts = np.vstack([plane_pts, bump_pts, outlier])
        inten = np.full(len(all_pts), 150.0, dtype=np.float32)

        write_ply_xyzrgb(str(sdir / "pointcloud.ply"), all_pts, inten)
        (sdir / "summary.json").write_text(
            json.dumps({"scan_id": scan_id, "pairs": 10, "final_points": len(all_pts)}, ensure_ascii=False),
            encoding="utf-8",
        )

        # Read-only plane fitting
        r_pl = self.client.post(f"/api/scans/{scan_id}/fit_plane", json={"dist_thresh_mm": 2.0})
        self.assertEqual(r_pl.status_code, 200)
        pl = r_pl.get_json()["plane"]
        self.assertEqual(pl["inlier_count"], len(plane_pts))
        self.assertEqual(len(pl["quad_corners"]), 4)
        self.assertEqual(self.client.post("/api/scans/not_a_scan/fit_plane", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/scans/scan_99999999_000000/fit_plane", json={}).status_code, 404)

        # Read-only 3D circle fitting
        r_c = self.client.post(
            f"/api/scans/{scan_id}/fit_circle",
            json={"points": [[0.02, 0.0, 2.0], [0.0, 0.02, 2.0], [-0.02, 0.0, 2.0]]},
        )
        self.assertEqual(r_c.status_code, 200)
        self.assertAlmostEqual(r_c.get_json()["circle"]["diameter_mm"], 40.0, places=2)
        self.assertEqual(
            self.client.post(f"/api/scans/{scan_id}/fit_circle", json={"points": [[0, 0, 1], [1, 0, 1]]}).status_code,
            400,
        )

        # Automatic hole verification route + error guards
        r_hv = self.client.post(
            f"/api/scans/{scan_id}/verify_holes",
            json={"expected_diam_mm": 28.0, "persist": False},
        )
        self.assertEqual(r_hv.status_code, 200)
        self.assertFalse(r_hv.get_json()["hole_verification"]["found"])
        self.assertEqual(self.client.post("/api/scans/scan_99999999_000000/verify_holes", json={}).status_code, 404)

        # Busy lock must block mutating postprocess/restore routes with 409
        self.svc._op_lock.acquire()
        try:
            self.assertEqual(self.client.post(f"/api/scans/{scan_id}/postprocess", json={}).status_code, 409)
            self.assertEqual(self.client.post(f"/api/scans/{scan_id}/restore_raw").status_code, 409)
        finally:
            self.svc._op_lock.release()

        # Post-processing creates pointcloud_raw.ply backup & updates pointcloud.ply + summary.json
        r_pp = self.client.post(
            f"/api/scans/{scan_id}/postprocess",
            json={
                "outlier_method": "ror",
                "ror_radius_mm": 30.0,
                "ror_min_neighbors": 2,
                "plane_action": "remove_plane",
                "plane_dist_thresh_mm": 2.0,
            },
        )
        self.assertEqual(r_pp.status_code, 200)
        d_pp = r_pp.get_json()
        self.assertTrue(d_pp["ok"] and d_pp["has_raw_backup"])
        self.assertEqual(d_pp["report"]["final_points"], 2)
        self.assertTrue((sdir / "pointcloud_raw.ply").is_file())

        cloud_after = self.client.get(f"/api/scans/{scan_id}/cloud").get_json()
        self.assertEqual(cloud_after["raw_points"], 2)
        self.assertTrue(cloud_after["has_raw_backup"])

        # Restore original point cloud removes backup and restores full count
        r_rst = self.client.post(f"/api/scans/{scan_id}/restore_raw")
        self.assertEqual(r_rst.status_code, 200)
        d_rst = r_rst.get_json()
        self.assertTrue(d_rst["ok"])
        self.assertFalse(d_rst["has_raw_backup"])
        self.assertFalse((sdir / "pointcloud_raw.ply").exists())

        cloud_restored = self.client.get(f"/api/scans/{scan_id}/cloud").get_json()
        self.assertEqual(cloud_restored["raw_points"], len(all_pts))
        self.assertFalse(cloud_restored["has_raw_backup"])

    def test_surface_upsample_mesh_and_export_api(self) -> None:
        with self.client.get("/") as r_html:
            html = r_html.data.decode("utf-8")
            self.assertIn("runUpsample", html)
            self.assertIn("runReconstructMesh", html)
            self.assertIn("exportMesh", html)
            self.assertIn("renderMode", html)
            self.assertIn("btnExportStl", html)

        scan_id = "scan_20261210_190000"
        sdir = self.scans_dir / scan_id
        (sdir / "left").mkdir(parents=True)

        ys = np.arange(-0.06, 0.061, 0.0022)
        xs = np.arange(-0.06, 0.061, 0.0070)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), 2.0 + 0.15 * gx.ravel()]).astype(np.float32)
        inten = np.full(len(pts), 170.0, dtype=np.float32)
        write_ply_xyzrgb(str(sdir / "pointcloud.ply"), pts, inten)

        # Missing mesh -> 404
        self.assertEqual(self.client.get(f"/api/scans/{scan_id}/mesh").status_code, 404)
        self.assertEqual(self.client.get(f"/api/scans/{scan_id}/mesh/export?fmt=stl").status_code, 404)

        # Busy lock -> 409
        self.svc._op_lock.acquire()
        try:
            self.assertEqual(self.client.post(f"/api/scans/{scan_id}/upsample", json={}).status_code, 409)
            self.assertEqual(self.client.post(f"/api/scans/{scan_id}/reconstruct_mesh", json={}).status_code, 409)
        finally:
            self.svc._op_lock.release()

        # RIMLS upsampling updates pointcloud.ply with raw backup
        r_up = self.client.post(
            f"/api/scans/{scan_id}/upsample",
            json={"target_spacing_mm": 2.5, "normal_radius_mm": 18.0, "smooth_iters": 1, "pre_ror": False},
        )
        self.assertEqual(r_up.status_code, 200)
        d_up = r_up.get_json()
        self.assertTrue(d_up["ok"] and d_up["has_raw_backup"])
        self.assertGreater(d_up["stats"]["final_points"], len(pts))
        self.assertTrue((sdir / "pointcloud_raw.ply").is_file())

        from reconstruct import use_native_recon_backend

        if use_native_recon_backend():
            r_mesh = self.client.post(
                f"/api/scans/{scan_id}/reconstruct_mesh",
                json={"voxel_size_mm": 5.0, "upsample_before_mesh": False, "taubin_iters": 2, "pre_ror": False},
            )
            self.assertEqual(r_mesh.status_code, 200)
            d_mesh = r_mesh.get_json()
            self.assertTrue(d_mesh["ok"] and d_mesh["has_mesh"])
            self.assertGreater(d_mesh["report"]["tri_count"], 100)
            self.assertTrue((sdir / "surface_mesh.ply").is_file())

            r_get = self.client.get(f"/api/scans/{scan_id}/mesh").get_json()
            self.assertTrue(r_get["ok"])
            self.assertEqual(r_get["tri_count"], d_mesh["report"]["tri_count"])
            self.assertTrue(len(r_get["xyz_b64"]) > 0 and len(r_get["idx_b64"]) > 0)

            with self.client.get(f"/api/scans/{scan_id}/mesh/export?fmt=stl&unit=mm") as r_stl:
                self.assertEqual(r_stl.status_code, 200)
                self.assertEqual(len(r_stl.data), 84 + 50 * d_mesh["report"]["tri_count"])
            with self.client.get(f"/api/scans/{scan_id}/mesh/export?fmt=obj") as r_obj:
                self.assertEqual(r_obj.status_code, 200)
                self.assertIn(b"vn ", r_obj.data)
            with self.client.get(f"/api/scans/{scan_id}/mesh/export?fmt=ply") as r_ply:
                self.assertEqual(r_ply.status_code, 200)
                self.assertIn(b"element face", r_ply.data)
            self.assertEqual(self.client.get(f"/api/scans/{scan_id}/mesh/export?fmt=bad").status_code, 400)

    def test_batch_delete_scans_api_and_ui_elements(self) -> None:
        with self.client.get("/") as r_html:
            html = r_html.data.decode("utf-8")
            self.assertIn("chkSelectAllScans", html)
            self.assertIn("btnBatchDeleteScans", html)
            self.assertIn("batchDeleteScans", html)
            self.assertIn("onScanCheckClick", html)

        for sid in ("scan_20261210_200001", "scan_20261210_200002", "scan_20261210_200003"):
            d = self.scans_dir / sid / "left"
            d.mkdir(parents=True)

        # Validation guards
        self.assertEqual(self.client.post("/api/scans/batch_delete", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/scans/batch_delete", json={"scan_ids": []}).status_code, 400)
        self.assertEqual(
            self.client.post("/api/scans/batch_delete", json={"scan_ids": ["scan_20261210_200001", "../bad"]}).status_code,
            400,
        )
        # Ensure nothing was deleted when validation failed
        self.assertEqual(len(self.client.get("/api/scans").get_json()["scans"]), 3)

        # Busy lock guard -> 409
        self.svc._op_lock.acquire()
        try:
            self.assertEqual(
                self.client.post("/api/scans/batch_delete", json={"scan_ids": ["scan_20261210_200001"]}).status_code,
                409,
            )
        finally:
            self.svc._op_lock.release()

        # Batch delete 2 of 3 scans (including deduplicated ID and 1 already-missing ID)
        r_bd = self.client.post(
            "/api/scans/batch_delete",
            json={
                "scan_ids": [
                    "scan_20261210_200001",
                    "scan_20261210_200001",
                    "scan_20261210_200003",
                    "scan_99999999_000000",
                ]
            },
        )
        self.assertEqual(r_bd.status_code, 200)
        dbd = r_bd.get_json()
        self.assertTrue(dbd["ok"])
        self.assertEqual(dbd["deleted_count"], 2)
        self.assertEqual(set(dbd["deleted"]), {"scan_20261210_200001", "scan_20261210_200003"})
        self.assertEqual(dbd["missing"], ["scan_99999999_000000"])
        self.assertFalse((self.scans_dir / "scan_20261210_200001").exists())
        self.assertTrue((self.scans_dir / "scan_20261210_200002").exists())
        self.assertFalse((self.scans_dir / "scan_20261210_200003").exists())

    def test_npu_status_and_upsample_method(self):
        r_st = self.client.get("/api/status")
        self.assertEqual(r_st.status_code, 200)
        st = r_st.get_json()
        self.assertIn("npu_available", st)
        self.assertIsInstance(st["npu_available"], bool)

        # Seed a dense planar grid scan in temp scans dir
        scan_id = "scan_20261210_210001"
        sdir = self.scans_dir / scan_id
        sdir.mkdir(parents=True, exist_ok=True)
        gx, gy = np.meshgrid(np.linspace(-0.08, 0.08, 12), np.linspace(-0.08, 0.08, 12))
        pts = np.stack([gx.ravel(), gy.ravel(), np.full(144, 0.85)], axis=1).astype(np.float32)
        inten = np.full((144,), 190.0, dtype=np.float32)
        write_ply_xyzrgb(str(sdir / "pointcloud.ply"), pts, inten)
        with open(sdir / "summary.json", "w", encoding="utf-8") as f:
            json.dump({"scan_id": scan_id, "final_points": 144, "pairs_saved": 12}, f)

        # Invalid method rejected cleanly
        r_bad = self.client.post(f"/api/scans/{scan_id}/upsample", json={"method": "bad_algo", "pre_ror": False})
        self.assertEqual(r_bad.status_code, 400)

        # Mocked NPU route verifies routing + pointcloud.ply + summary.json update even without NPU HW
        pts4 = np.repeat(pts, 4, axis=0)
        int4 = np.repeat(inten, 4, axis=0)
        mock_stats = {
            "method": "npu",
            "initial_points": 144,
            "final_points": 576,
            "added_points": 432,
            "npu_accelerated": True,
            "elapsed_s": 0.02,
        }
        with patch("web_app.upsample_surface_npu", return_value=(pts4, np.empty((0, 3), dtype=np.float32), int4, mock_stats)) as m_npu:
            r_ok = self.client.post(f"/api/scans/{scan_id}/upsample", json={"method": "npu", "pre_ror": False})
            self.assertEqual(r_ok.status_code, 200)
            dok = r_ok.get_json()
            self.assertTrue(dok["ok"])
            self.assertEqual(dok["stats"]["method"], "npu")
            self.assertEqual(dok["stats"]["final_points"], 576)
            m_npu.assert_called_once()

        # When running on actual RK3588 hardware, exercise real NPU inference through Flask route
        if st["npu_available"]:
            # Restore original 144-pt raw backup before running real NPU path
            r_rest = self.client.post(f"/api/scans/{scan_id}/restore_raw")
            self.assertEqual(r_rest.status_code, 200)
            r_real = self.client.post(f"/api/scans/{scan_id}/upsample", json={"method": "npu", "pre_ror": False})
            self.assertEqual(r_real.status_code, 200)
            dreal = r_real.get_json()
            self.assertTrue(dreal["ok"])
            self.assertEqual(dreal["stats"]["method"], "npu")
            self.assertTrue(dreal["stats"]["npu_accelerated"])
            self.assertEqual(dreal["stats"]["final_points"], 576)

    def test_fuse_scans_api_and_ui_elements(self):
        # UI exposes fuse controls and status reports registration backend
        html = self.client.get("/").data.decode("utf-8")
        self.assertIn("btnFuseScans", html)
        self.assertIn("fuse_voxel_mm", html)
        self.assertIn("fuseSelectedScans", html)
        self.assertIn("/api/scans/fuse", html)

        st = self.client.get("/api/status").get_json()
        self.assertIn("reg_native_available", st)
        self.assertIsInstance(st["reg_native_available"], bool)

        # Validation guards
        self.assertEqual(self.client.post("/api/scans/fuse", json={"scan_ids": ["scan_20261210_220001"]}).status_code, 400)
        self.assertEqual(
            self.client.post("/api/scans/fuse", json={"scan_ids": ["../etc", "scan_20261210_220002"]}).status_code,
            400,
        )

        # Create 2 overlapping multi-view scans on an asymmetric bumped surface
        rng = np.random.default_rng(31)
        u = rng.uniform(-0.28, 0.28, 1600)
        v = rng.uniform(-0.28, 0.28, 1600)
        z = (
            1.1
            + 0.06 * np.sin(9.0 * u) * np.cos(8.0 * v)
            + 0.10 * np.exp(-((u - 0.08) ** 2 + (v + 0.07) ** 2) / 0.012)
            + 0.05 * u
        )
        pts = np.stack([u, v, z], axis=1).astype(np.float32)
        p1 = np.ascontiguousarray(pts[u <= 0.16])
        p2_raw = pts[u >= -0.14]
        ang = float(np.radians(40.0)) if st["reg_native_available"] else float(np.radians(5.0))
        Ry = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]], dtype=np.float64)
        shift = np.array([0.22, -0.10, 0.12], dtype=np.float64) if st["reg_native_available"] else np.array([0.015, -0.01, 0.01], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Ry
        T[:3, 3] = shift
        T_inv = np.linalg.inv(T)
        p2 = np.ascontiguousarray((p2_raw.astype(np.float64) @ T_inv[:3, :3].T + T_inv[:3, 3]).astype(np.float32))

        for sid, cloud, n_pairs in [("scan_20261210_220001", p1, 18), ("scan_20261210_220002", p2, 20)]:
            d = self.scans_dir / sid
            d.mkdir(parents=True, exist_ok=True)
            write_ply_xyzrgb(str(d / "pointcloud.ply"), cloud, np.full((len(cloud),), 195.0, dtype=np.float32))
            with open(d / "reconstruct_summary.json", "w", encoding="utf-8") as f:
                json.dump({"scan_id": sid, "frames_processed": n_pairs, "final_points": len(cloud)}, f)

        # Busy lock guard -> 409
        self.svc._op_lock.acquire()
        try:
            r_busy = self.client.post(
                "/api/scans/fuse",
                json={"scan_ids": ["scan_20261210_220001", "scan_20261210_220002"]},
            )
            self.assertEqual(r_busy.status_code, 409)
        finally:
            self.svc._op_lock.release()

        # Execute live multi-view alignment + fusion through Web API
        r_fuse = self.client.post(
            "/api/scans/fuse",
            json={
                "scan_ids": ["scan_20261210_220001", "scan_20261210_220002"],
                "ref_scan_id": "scan_20261210_220001",
                "fusion_voxel_mm": 4.0,
                "pre_ror": False,
            },
        )
        self.assertEqual(r_fuse.status_code, 200)
        df = r_fuse.get_json()
        self.assertTrue(df["ok"])
        fused_id = df["scan_id"]
        self.assertTrue(fused_id.startswith("scan_"))
        self.assertTrue(fused_id.endswith("_fused"))
        self.assertEqual(df["report"]["source_count"], 2)
        self.assertEqual(df["report"]["ref_scan_id"], "scan_20261210_220001")
        self.assertGreater(df["report"]["min_fitness"], 0.40)
        self.assertLess(df["report"]["mean_rmse_mm"], 5.0)
        self.assertTrue((self.scans_dir / fused_id / "pointcloud.ply").exists())

        # Fused scan appears in scan list with fused summary badge and loads cleanly in WebGL cloud route
        scans = self.client.get("/api/scans").get_json()["scans"]
        matched = [s for s in scans if s["scan_id"] == fused_id]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["pairs"], 38)
        self.assertTrue(matched[0]["summary"]["fused"])
        r_cloud = self.client.get(f"/api/scans/{fused_id}/cloud")
        self.assertEqual(r_cloud.status_code, 200)
        d_cloud = r_cloud.get_json()
        self.assertGreater(d_cloud["raw_points"], 500)
        self.assertGreater(d_cloud["shown_points"], 500)

    def test_viewer_depth_legend_and_dist_measure_ui(self):
        with self.client.get("/") as r_html:
            self.assertEqual(r_html.status_code, 200)
            html = r_html.data.decode("utf-8")
        for token in (
            'id="depthLegend"',
            'id="depthLegendCanvas"',
            'id="depthTickMax"',
            'id="hoverDepthText"',
            'id="btnMeasureDist"',
            'id="viewerMeasureHud"',
            "toggleDistMeasure",
            "renderDepthLegend",
            "updateDepthRangeFromBuffer",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
