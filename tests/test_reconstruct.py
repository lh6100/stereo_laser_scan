"""Unit tests for vectorized laser stripe extraction, dy auto-alignment, DP matching, and PLY export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reconstruct import (
    LaserExtractConfig,
    StereoReconstructor,
    _extract_row_peaks,
    _unrotate_maps,
    use_native_recon_backend,
    voxel_downsample,
    write_ply_xyzrgb,
)


def _build_synthetic_calib_npz(npz_path: Path, w: int = 240, h: int = 320, f: float = 400.0, b_m: float = 0.5) -> None:
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    T = np.array([[-b_m], [0.0], [0.0]], dtype=np.float64)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, dist, K, dist, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.5)
    ml1, ml2 = cv2.initUndistortRectifyMap(K, dist, R1, P1, (w, h), cv2.CV_32FC1)
    mr1, mr2 = cv2.initUndistortRectifyMap(K, dist, R2, P2, (w, h), cv2.CV_32FC1)
    np.savez(
        npz_path,
        image_size=np.array([w, h], dtype=np.int32),
        rotate_left=np.array("cw90"),
        rotate_right=np.array("ccw90"),
        rectify_alpha=np.array(0.5, dtype=np.float64),
        K_left=K,
        dist_left=dist,
        K_right=K,
        dist_right=dist,
        R=R,
        T=T,
        P1=P1,
        P2=P2,
        Q=Q,
        map_l1=ml1,
        map_l2=ml2,
        map_r1=mr1,
        map_r2=mr2,
    )


def _draw_gaussian_stripe(img: np.ndarray, y: int, x_center: float, amp: float = 200.0, sigma: float = 1.1) -> None:
    w = img.shape[1]
    xs = np.arange(max(0, int(x_center) - 5), min(w, int(x_center) + 6))
    vals = amp * np.exp(-0.5 * ((xs - x_center) / sigma) ** 2)
    img[y, xs] = np.clip(np.maximum(img[y, xs], vals), 0, 255).astype(np.uint8)


class TestReconstructPipeline(unittest.TestCase):
    def test_unrotate_maps_matches_apply_rotation(self) -> None:
        w, h = 40, 30
        raw = np.arange(w * h, dtype=np.uint8).reshape((h, w))
        for rot, code in [("none", None), ("cw90", cv2.ROTATE_90_CLOCKWISE), ("ccw90", cv2.ROTATE_90_COUNTERCLOCKWISE), ("180", cv2.ROTATE_180)]:
            rot_img = raw if code is None else cv2.rotate(raw, code)
            rh, rw = rot_img.shape
            mx, my = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
            rx, ry = _unrotate_maps(mx, my, rot, (w, h))
            remapped = cv2.remap(raw, rx, ry, cv2.INTER_NEAREST)
            np.testing.assert_array_equal(remapped, rot_img)

    def test_vectorized_peak_extractor_subpixel_and_thresholds(self) -> None:
        img = np.zeros((80, 120), dtype=np.uint8)
        mask = np.ones((80, 120), dtype=bool)
        cfg = LaserExtractConfig(min_intensity=25.0, min_contrast=15.0, centroid_radius=4, max_candidates_per_row=2)

        _draw_gaussian_stripe(img, 20, 55.37, amp=210.0)
        _draw_gaussian_stripe(img, 20, 80.12, amp=90.0)  # secondary peak on same row
        _draw_gaussian_stripe(img, 40, 62.00, amp=15.0)  # below min_intensity -> rejected

        peaks = _extract_row_peaks(img, mask, cfg, radius=4)
        self.assertIn(20, peaks)
        self.assertNotIn(40, peaks)
        self.assertEqual(len(peaks[20]), 2)
        self.assertAlmostEqual(peaks[20][0][0], 55.37, delta=0.03)
        self.assertAlmostEqual(peaks[20][1][0], 80.12, delta=0.05)

    def test_synthetic_stereo_dy_alignment_segment_filter_and_ply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            calib_npz = td_path / "stereo_calib.npz"
            w, h, f, b_m = 240, 320, 400.0, 0.5
            _build_synthetic_calib_npz(calib_npz, w=w, h=h, f=f, b_m=b_m)

            # Target plane at Z=3.0m -> disp = 400*0.5/3.0 = 66.67 px; plus a step/gap so dy correlation locks onto +7 px
            z_target = 3.0
            disp = f * b_m / z_target
            xl_true = 150.0
            xr_true = xl_true - disp
            dy_shift = 7  # Simulate +7px vertical shift in right camera!

            rect_l = np.zeros((h, w), dtype=np.uint8)
            rect_r = np.zeros((h, w), dtype=np.uint8)
            # Three separated stripe segments with a step offset (total edge energy >= 30 > 25)
            segments = [range(40, 90), range(110, 160), range(180, 230)]
            for seg_idx, y_rng in enumerate(segments):
                x_off = 10.0 if seg_idx >= 1 else 0.0
                for y in y_rng:
                    _draw_gaussian_stripe(rect_l, y, xl_true + x_off, amp=210.0)
                    _draw_gaussian_stripe(rect_r, y + dy_shift, xr_true + x_off, amp=210.0)

            # Inject an isolated 1-row glint that DP/min_segment_points=4 must reject
            _draw_gaussian_stripe(rect_l, 260, 190.0, amp=230.0)
            _draw_gaussian_stripe(rect_r, 260 + dy_shift, 140.0, amp=230.0)

            # Convert synthetic rectified images back to raw sensor orientations (inverse of cw90 / ccw90)
            raw_l = cv2.rotate(rect_l, cv2.ROTATE_90_COUNTERCLOCKWISE)
            raw_r = cv2.rotate(rect_r, cv2.ROTATE_90_CLOCKWISE)

            cfg = LaserExtractConfig(min_intensity=25.0, min_contrast=15.0, z_min_m=1.0, z_max_m=6.0, min_segment_points=4)
            recon = StereoReconstructor(str(calib_npz), cfg)

            scan_dir = td_path / "scan_001"
            (scan_dir / "left").mkdir(parents=True)
            (scan_dir / "right").mkdir(parents=True)
            for idx in range(1, 5):
                cv2.imwrite(str(scan_dir / "left" / f"{idx:04d}.png"), raw_l)
                cv2.imwrite(str(scan_dir / "right" / f"{idx:04d}.png"), raw_r)

            # Test in-RAM path first
            sm_ram = recon.reconstruct_scan_dir(str(scan_dir), pairs=[(raw_l, raw_r)] * 4)
            self.assertAlmostEqual(sm_ram["epipolar_dy_full_px"], float(dy_shift), delta=0.8)
            # Each valid frame has 3 segments * 50 rows = 150 rows; 4 frames = 600 points (isolated glint row=260 rejected)
            self.assertGreater(sm_ram["final_points"], 560)
            self.assertLess(sm_ram["final_points"], 610)

            # Test PNG directory path and PLY readout + voxel downsampling
            sm_disk = recon.reconstruct_scan_dir(str(scan_dir))
            self.assertEqual(sm_disk["final_points"], sm_ram["final_points"])
            z_lo, z_hi = sm_disk["z_range_m"]
            self.assertAlmostEqual(z_lo, z_target, delta=0.03)
            self.assertAlmostEqual(z_hi, z_target, delta=0.03)

            ply_path = Path(sm_disk["ply_path"])
            self.assertTrue(ply_path.exists())
            pts = np.array([[0.0, 0.0, 3.0], [0.002, 0.002, 3.001], [0.1, 0.1, 3.0]], dtype=np.float32)
            ds_pts, ds_i = voxel_downsample(pts, np.ones(3, dtype=np.float32), 0.01)
            self.assertEqual(len(ds_pts), 2)
            out_ply2 = td_path / "empty.ply"
            write_ply_xyzrgb(str(out_ply2), np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32))
            self.assertIn(b"element vertex 0", out_ply2.read_bytes())

    def test_hardware_roi_reconstruction_preserves_3d_depth(self) -> None:
        """Cropping full-res sensors via hardware ROI (centered & off-center) preserves exact 3D depth Z."""
        import json

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            calib_npz = td_path / "stereo_calib.npz"
            w, h, f, b_m = 240, 320, 400.0, 0.5
            _build_synthetic_calib_npz(calib_npz, w=w, h=h, f=f, b_m=b_m)

            z_target = 2.5
            disp = f * b_m / z_target
            xl_true = 165.0
            xr_true = xl_true - disp

            rect_l = np.zeros((h, w), dtype=np.uint8)
            rect_r = np.zeros((h, w), dtype=np.uint8)
            for y in range(90, 230):
                _draw_gaussian_stripe(rect_l, y, xl_true, amp=220.0)
                _draw_gaussian_stripe(rect_r, y, xr_true, amp=220.0)

            raw_l = cv2.rotate(rect_l, cv2.ROTATE_90_COUNTERCLOCKWISE)  # shape (w_raw=240, h_raw=320) -> numpy (240, 320)
            raw_r = cv2.rotate(rect_r, cv2.ROTATE_90_CLOCKWISE)

            recon = StereoReconstructor(str(calib_npz), LaserExtractConfig(min_intensity=25.0, min_contrast=15.0, z_min_m=1.0, z_max_m=6.0))
            pts_full, _ = recon.reconstruct_pair(raw_l, raw_r)
            self.assertGreater(len(pts_full), 110)

            # 1) Exact 50% centered bin=1 ROI (160x120) shares pixel shape with 2x2 binning but keeps full focal length!
            ox_c, oy_c, w_c, h_c = 80, 60, 160, 120
            roi_l_c = raw_l[oy_c : oy_c + h_c, ox_c : ox_c + w_c]
            roi_r_c = raw_r[oy_c : oy_c + h_c, ox_c : ox_c + w_c]
            roi_c = {
                "binning": 1,
                "left": {"width": w_c, "height": h_c, "offset_x": ox_c, "offset_y": oy_c},
                "right": {"width": w_c, "height": h_c, "offset_x": ox_c, "offset_y": oy_c},
            }
            pts_roi_c, _ = recon.reconstruct_pair(roi_l_c, roi_r_c, roi=roi_c)
            self.assertGreater(len(pts_roi_c), 60)
            self.assertAlmostEqual(float(np.median(pts_roi_c[:, 2])), z_target, delta=0.01)

            # 2) Asymmetric off-center ROI saved via manifest.json camera_roi
            ox_l, oy_l, w_a, h_a = 40, 45, 200, 150
            ox_r, oy_r = 44, 40
            roi_a = {
                "binning": 1,
                "left": {"width": w_a, "height": h_a, "offset_x": ox_l, "offset_y": oy_l},
                "right": {"width": w_a, "height": h_a, "offset_x": ox_r, "offset_y": oy_r},
            }
            sdir = td_path / "scan_roi"
            (sdir / "left").mkdir(parents=True)
            (sdir / "right").mkdir(parents=True)
            cv2.imwrite(str(sdir / "left" / "0001.png"), raw_l[oy_l : oy_l + h_a, ox_l : ox_l + w_a])
            cv2.imwrite(str(sdir / "right" / "0001.png"), raw_r[oy_r : oy_r + h_a, ox_r : ox_r + w_a])
            (sdir / "manifest.json").write_text(json.dumps({"camera_roi": roi_a}), encoding="utf-8")

            sm = recon.reconstruct_scan_dir(str(sdir))
            self.assertGreater(sm["final_points"], 80)
            self.assertAlmostEqual(sm["z_range_m"][0], z_target, delta=0.02)
            self.assertAlmostEqual(sm["z_range_m"][1], z_target, delta=0.02)

    def test_native_cpp_equals_python_on_synthetic_and_roi(self) -> None:
        if not use_native_recon_backend():
            self.skipTest("libstereo_reconstruct.so not built on this host")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            calib_npz = td_path / "stereo_calib.npz"
            w, h, f, b_m = 240, 320, 400.0, 0.5
            _build_synthetic_calib_npz(calib_npz, w=w, h=h, f=f, b_m=b_m)

            z_target = 3.0
            disp = f * b_m / z_target
            rect_l = np.zeros((h, w), dtype=np.uint8)
            rect_r = np.zeros((h, w), dtype=np.uint8)
            for seg_idx, y_rng in enumerate([range(40, 90), range(110, 160), range(180, 230)]):
                x_off = 10.0 if seg_idx >= 1 else 0.0
                for y in y_rng:
                    _draw_gaussian_stripe(rect_l, y, 150.0 + x_off, amp=210.0)
                    _draw_gaussian_stripe(rect_r, y + 7, 150.0 - disp + x_off, amp=210.0)
            raw_l = cv2.rotate(rect_l, cv2.ROTATE_90_COUNTERCLOCKWISE)
            raw_r = cv2.rotate(rect_r, cv2.ROTATE_90_CLOCKWISE)

            cfg = LaserExtractConfig(min_intensity=25.0, min_contrast=15.0, z_min_m=1.0, z_max_m=6.0)
            recon = StereoReconstructor(str(calib_npz), cfg)

            dy_cpp = recon.estimate_epipolar_dy([(raw_l, raw_r)] * 4)
            with patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"}):
                dy_py = recon.estimate_epipolar_dy([(raw_l, raw_r)] * 4)
            self.assertAlmostEqual(dy_cpp, dy_py, delta=0.05)

            recon.set_epipolar_dy(dy_cpp)
            pts_cpp, int_cpp = recon.reconstruct_pair(raw_l, raw_r)
            batch_out = recon.reconstruct_pairs_batch([(raw_l, raw_r), (raw_l, raw_r)], num_threads=2)
            with patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"}):
                pts_py, int_py = recon.reconstruct_pair(raw_l, raw_r)

            self.assertEqual(len(pts_cpp), len(pts_py))
            self.assertEqual(len(batch_out[0][0]), len(pts_py))
            self.assertLess(float(np.max(np.abs(pts_cpp - pts_py))), 1e-4)
            self.assertLess(float(np.max(np.abs(int_cpp - int_py))), 1e-2)

            # Asymmetric ROI comparison
            ox_l, oy_l, w_a, h_a = 40, 45, 200, 150
            ox_r, oy_r = 44, 40
            roi_a = {
                "binning": 1,
                "left": {"width": w_a, "height": h_a, "offset_x": ox_l, "offset_y": oy_l},
                "right": {"width": w_a, "height": h_a, "offset_x": ox_r, "offset_y": oy_r},
            }
            sub_l = raw_l[oy_l : oy_l + h_a, ox_l : ox_l + w_a]
            sub_r = raw_r[oy_r : oy_r + h_a, ox_r : ox_r + w_a]
            p_roi_cpp, _ = recon.reconstruct_pair(sub_l, sub_r, roi=roi_a)
            with patch.dict(os.environ, {"STEREO_RECON_BACKEND": "python"}):
                p_roi_py, _ = recon.reconstruct_pair(sub_l, sub_r, roi=roi_a)
            self.assertEqual(len(p_roi_cpp), len(p_roi_py))
            if len(p_roi_py) > 0:
                self.assertLess(float(np.max(np.abs(p_roi_cpp - p_roi_py))), 1e-4)


if __name__ == "__main__":
    unittest.main()
