#!/usr/bin/env python3
"""LAN Web server for NanoPi-R6C stereo laser-line scanning and 3D point cloud preview."""
from __future__ import annotations

import argparse
import base64
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import glob
import io
import json
import os
import queue
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
from flask import Flask, jsonify, request, send_file, send_from_directory
import numpy as np
from waitress import serve

from calib_engine import apply_rotation
from calib_web import CalibWebSession
from config import CameraConfig, LaserTtlConfig, ScanConfig, SweepConfig, TriggerConfig, camera_config_from_params
from gige_camera import DualCameraSyncRig
from postprocess import PostProcessConfig, apply_postprocess, fit_circle_3d, fit_plane_ransac, verify_planar_holes_precision
from registration import register_and_fuse_scans, registration_native_available
from surface import (
    mesh_to_obj_bytes,
    mesh_to_stl_bytes,
    npu_upsample_available,
    read_mesh_ply,
    reconstruct_surface_mesh,
    upsample_surface_npu,
    upsample_surface_rimls,
    write_mesh_ply,
)
from reconstruct import (
    LaserExtractConfig,
    StereoReconstructor,
    use_native_recon_backend,
    voxel_downsample,
    write_ply_xyzrgb,
    z_to_turbo_rgb,
)
from scanner import (
    DEFAULT_LIMITS_PATH,
    _load_dm_modules,
    build_scan_integrity,
    build_sweep_motion,
    load_motor_limits,
    resolve_sweep_bounds,
    save_motor_limits,
    save_scan_pairs_png,
    use_native_motor_backend,
)
from trigger_gpio import GpioTrigger, LaserTtlController

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIB = os.path.join(BASE_DIR, "stereo_calib.npz")
DEFAULT_SCANS_DIR = "/home/pi/scans"
DEFAULT_DM_REPO = "/home/pi/dm-j4310-socketcan"


def _read_ply_vertices(ply_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read binary little-endian PLY (x, y, z, r, g, b, intensity) written by reconstruct.py."""
    with open(ply_path, "rb") as f:
        vertex_count = 0
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("Invalid PLY header")
            text = line.decode("ascii", errors="ignore").strip()
            if text.startswith("element vertex"):
                vertex_count = int(text.split()[-1])
            elif text == "end_header":
                break
        if vertex_count == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8),
                np.empty((0,), dtype=np.float32),
            )
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
                ("intensity", "<f4"),
            ]
        )
        arr = np.fromfile(f, dtype=dtype, count=vertex_count)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.uint8)
    inten = arr["intensity"].astype(np.float32)
    return xyz, rgb, inten


class LiveCloudBuffer:
    """Thread-safe incremental XYZ+RGB point buffer supporting generation resets and cursor deltas."""

    def __init__(self, max_display_points: int = 300_000) -> None:
        self.max_display_points = int(max_display_points)
        self._lock = threading.Lock()
        self._scan_id: Optional[str] = None
        self._gen: int = 0
        self._z_min_m: float = 1.5
        self._z_max_m: float = 7.0
        self._chunks_xyz: List[np.ndarray] = []
        self._chunks_rgb: List[np.ndarray] = []
        self._cum_counts: List[int] = []
        self._total_points: int = 0
        self._sum_xyz = np.zeros(3, dtype=np.float64)
        self._min_xyz: Optional[np.ndarray] = None
        self._max_xyz: Optional[np.ndarray] = None

    def reset(
        self,
        scan_id: Optional[str],
        z_min_m: float = 1.5,
        z_max_m: float = 7.0,
        *,
        increment_gen: bool = True,
    ) -> int:
        with self._lock:
            self._scan_id = scan_id
            if increment_gen:
                self._gen += 1
            self._z_min_m = float(z_min_m)
            self._z_max_m = float(z_max_m)
            self._chunks_xyz.clear()
            self._chunks_rgb.clear()
            self._cum_counts.clear()
            self._total_points = 0
            self._sum_xyz.fill(0.0)
            self._min_xyz = None
            self._max_xyz = None
            return self._gen

    def current_gen(self) -> int:
        with self._lock:
            return self._gen

    def clear_if(self, scan_id: str) -> None:
        with self._lock:
            if self._scan_id == scan_id:
                self._scan_id = None
                self._gen += 1
                self._chunks_xyz.clear()
                self._chunks_rgb.clear()
                self._cum_counts.clear()
                self._total_points = 0
                self._sum_xyz.fill(0.0)
                self._min_xyz = None
                self._max_xyz = None

    def _append_locked(self, xyz: np.ndarray, rgb: np.ndarray) -> None:
        rem = self.max_display_points - self._total_points
        if rem <= 0:
            return
        if len(xyz) > rem:
            xyz = xyz[:rem]
            rgb = rgb[:rem]
        if len(xyz) == 0:
            return
        xyz_c = np.ascontiguousarray(xyz, dtype="<f4")
        rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._chunks_xyz.append(xyz_c)
        self._chunks_rgb.append(rgb_c)
        self._total_points += int(len(xyz_c))
        self._cum_counts.append(self._total_points)
        self._sum_xyz += xyz_c.sum(axis=0, dtype=np.float64)
        cmin = xyz_c.min(axis=0)
        cmax = xyz_c.max(axis=0)
        self._min_xyz = cmin if self._min_xyz is None else np.minimum(self._min_xyz, cmin)
        self._max_xyz = cmax if self._max_xyz is None else np.maximum(self._max_xyz, cmax)

    def append_points(self, scan_id: str, xyz: np.ndarray, *, expected_gen: Optional[int] = None) -> None:
        if len(xyz) == 0:
            return
        with self._lock:
            if self._scan_id != scan_id or (expected_gen is not None and self._gen != expected_gen):
                return
            z_lo, z_hi = self._z_min_m, self._z_max_m
        rgb = z_to_turbo_rgb(xyz[:, 2], z_lo, z_hi)
        with self._lock:
            if self._scan_id != scan_id or (expected_gen is not None and self._gen != expected_gen):
                return
            self._append_locked(xyz, rgb)

    def replace_all(self, scan_id: str, chunks_xyz: List[np.ndarray]) -> int:
        non_empty = [c for c in chunks_xyz if len(c) > 0]
        if non_empty:
            merged = np.vstack(non_empty)
            with self._lock:
                z_lo, z_hi = self._z_min_m, self._z_max_m
            merged_rgb = z_to_turbo_rgb(merged[:, 2], z_lo, z_hi)
        else:
            merged = np.empty((0, 3), dtype="<f4")
            merged_rgb = np.empty((0, 3), dtype=np.uint8)
        with self._lock:
            if self._scan_id != scan_id:
                return self._gen
            self._gen += 1
            self._chunks_xyz.clear()
            self._chunks_rgb.clear()
            self._cum_counts.clear()
            self._total_points = 0
            self._sum_xyz.fill(0.0)
            self._min_xyz = None
            self._max_xyz = None
            if len(merged) > 0:
                self._append_locked(merged, merged_rgb)
            return self._gen

    def get_delta(self, scan_id: str, *, cursor: int = 0, client_gen: int = -1,
                  page_size: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if self._scan_id != scan_id:
                return {
                    "scan_id": scan_id,
                    "active": False,
                    "gen": self._gen,
                    "reset": False,
                    "next_cursor": 0,
                    "delta_points": 0,
                    "total_points": 0,
                    "z_min_m": 0.0,
                    "z_max_m": 0.0,
                    "center": [0.0, 0.0, 2.5],
                    "radius": 1.0,
                    "xyz_b64": "",
                    "rgb_b64": "",
                }
            reset = (client_gen >= 0 and client_gen != self._gen) or cursor < 0 or cursor > self._total_points
            start = 0 if reset else int(cursor)
            cur_gen = self._gen
            tot = self._total_points

            if tot == 0:
                return {
                    "scan_id": scan_id,
                    "active": True,
                    "gen": cur_gen,
                    "reset": reset,
                    "next_cursor": 0,
                    "delta_points": 0,
                    "total_points": 0,
                    "z_min_m": 0.0,
                    "z_max_m": 0.0,
                    "center": [0.0, 0.0, 2.5],
                    "radius": 1.0,
                    "xyz_b64": "",
                    "rgb_b64": "",
                }

            center = [round(float(v), 4) for v in (self._sum_xyz / float(tot))]
            span = (self._max_xyz - self._min_xyz) if (self._min_xyz is not None and self._max_xyz is not None) else np.zeros(3)
            radius = max(0.3, round(float(0.5 * np.linalg.norm(span)), 4))
            z_obs_min = round(float(self._min_xyz[2]), 4) if self._min_xyz is not None else 0.0
            z_obs_max = round(float(self._max_xyz[2]), 4) if self._max_xyz is not None else 0.0

            if start >= tot:
                return {
                    "scan_id": scan_id,
                    "active": True,
                    "gen": cur_gen,
                    "reset": reset,
                    "next_cursor": tot,
                    "delta_points": 0,
                    "total_points": tot,
                    "z_min_m": z_obs_min,
                    "z_max_m": z_obs_max,
                    "center": center,
                    "radius": radius,
                    "xyz_b64": "",
                    "rgb_b64": "",
                }

            idx0 = bisect_right(self._cum_counts, start)
            prev_end = self._cum_counts[idx0 - 1] if idx0 > 0 else 0
            local_off = start - prev_end
            end = tot if page_size is None else min(tot, start + max(1, page_size))
            idx1 = bisect_right(self._cum_counts, end - 1)
            xyz_slices = self._chunks_xyz[idx0:idx1+1]
            rgb_slices = self._chunks_rgb[idx0:idx1+1]
            for chunks in (xyz_slices, rgb_slices):
                chunks[-1] = chunks[-1][:len(chunks[-1]) - (self._cum_counts[idx1] - end)]
                chunks[0] = chunks[0][local_off:]

        xyz_cat = np.vstack(xyz_slices) if len(xyz_slices) > 1 else np.ascontiguousarray(xyz_slices[0], dtype="<f4")
        rgb_cat = np.vstack(rgb_slices) if len(rgb_slices) > 1 else np.ascontiguousarray(rgb_slices[0], dtype=np.uint8)
        return {
            "scan_id": scan_id,
            "active": True,
            "gen": cur_gen,
            "reset": reset,
            "next_cursor": end,
            "delta_points": int(len(xyz_cat)),
            "total_points": tot,
            "z_min_m": z_obs_min,
            "z_max_m": z_obs_max,
            "center": center,
            "radius": radius,
            "xyz_b64": base64.b64encode(np.ascontiguousarray(xyz_cat, dtype="<f4").tobytes()).decode("ascii"),
            "rgb_b64": base64.b64encode(np.ascontiguousarray(rgb_cat, dtype=np.uint8).tobytes()).decode("ascii"),
        }


class ScannerWebService:
    """Thread-safe coordinator managing motor status, camera preview, scan jobs, and point clouds."""

    def __init__(
        self,
        scans_dir: str,
        calib_path: str,
        dm_repo: str,
        limits_path: str = DEFAULT_LIMITS_PATH,
        laser_ttl: Optional[Any] = None,
        calib_out_dir: Optional[str] = None,
        calib_session: Optional[CalibWebSession] = None,
    ) -> None:
        self.scans_dir = scans_dir
        self.calib_path = calib_path
        self.dm_repo = dm_repo
        self.limits_path = limits_path
        os.makedirs(self.scans_dir, exist_ok=True)

        self._op_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._cached_recon: Optional[StereoReconstructor] = None
        self._cached_calib_mtime: Optional[float] = None
        self._last_dy_full_px: float = 0.0
        self._live_cloud = LiveCloudBuffer()
        self._bg_png_lock = threading.Lock()
        self._bg_png_pool: Optional[ThreadPoolExecutor] = None
        self._bg_png_future: Any = None
        self._limits: Dict[str, Any] = load_motor_limits(self.limits_path)
        self.laser_cfg = LaserTtlConfig()
        if laser_ttl is not None:
            self.laser_ttl = laser_ttl
        else:
            self.laser_ttl = LaserTtlController(self.laser_cfg.gpio_num)
            try:
                self.laser_ttl.set_state(False)
            except Exception:
                pass

        self._status: Dict[str, Any] = {
            "busy": False,
            "phase": "idle",
            "message": "就绪",
            "progress_pct": 0,
            "triggers_fired": 0,
            "pairs_saved": 0,
            "motor_deg": None,
            "active_scan_id": None,
            "last_error": None,
            "last_integrity": None,
            "updated_at": time.time(),
        }
        self.calib: CalibWebSession = calib_session or CalibWebSession(
            op_lock=self._op_lock,
            calib_target_path=self.calib_path,
            calib_out_root=calib_out_dir or os.path.join(BASE_DIR, "calib_result"),
            on_applied=self.invalidate_calib_cache,
        )

    def invalidate_calib_cache(self) -> None:
        """Clear cached StereoReconstructor maps after calibration files are replaced."""
        with self._state_lock:
            self._cached_recon = None
            self._cached_calib_mtime = None

    def _get_reconstructor(self, extract_cfg: LaserExtractConfig) -> StereoReconstructor:
        """Reuse loaded 80 MB calibration maps while updating extraction config per request."""
        mtime = os.path.getmtime(self.calib_path)
        if self._cached_recon is None or self._cached_calib_mtime != mtime:
            self._cached_recon = StereoReconstructor(self.calib_path, extract_cfg)
            self._cached_calib_mtime = mtime
        else:
            self._cached_recon.update_config(extract_cfg)
        return self._cached_recon

    def _start_bg_png(self, session_dir: str, pairs: List[Tuple[int, np.ndarray, np.ndarray]], max_workers: int = 4) -> None:
        if not pairs:
            return
        self._wait_bg_png()

        def _task() -> None:
            try:
                save_scan_pairs_png(session_dir, pairs, max_workers=max_workers)
            finally:
                pairs.clear()

        with self._bg_png_lock:
            pool = ThreadPoolExecutor(max_workers=1)
            self._bg_png_pool = pool
            self._bg_png_future = pool.submit(_task)

    def _wait_bg_png(self, timeout_s: float = 60.0) -> None:
        with self._bg_png_lock:
            fut = self._bg_png_future
            pool = self._bg_png_pool
            self._bg_png_future = None
            self._bg_png_pool = None
        if fut is not None:
            try:
                fut.result(timeout=timeout_s)
            except Exception:
                pass
        if pool is not None:
            pool.shutdown(wait=True)

    def get_live_cloud(self, scan_id: str, *, cursor: int = 0, gen: int = -1) -> Dict[str, Any]:
        """Return incremental live point cloud chunk accumulated during the current scan."""
        return self._live_cloud.get_delta(scan_id, cursor=cursor, client_gen=gen)

    def get_limits(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._limits)

    def mark_limit(self, side: str) -> Dict[str, Any]:
        """Read current live motor position from can0 and persist as left or right safe limit."""
        if side not in ("left", "right"):
            raise ValueError("限位方向必须是 left 或 right")
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成或急停后再标定限位")
        try:
            SocketCanMotor = _load_dm_modules(self.dm_repo)[0]
            drv = SocketCanMotor(channel="can0", motor_id=1, feedback_id=0, motor_type="4310")
            try:
                drv.connect()
                fb = drv.poll_status()
            finally:
                drv.close(disable_first=False)
            pos_rad = float(fb.pos)
            if abs(pos_rad) > 11.5:
                raise RuntimeError(f"当前位置 {math.degrees(pos_rad):.1f}° 超出有效单圈范围")
            with self._state_lock:
                left_rad = pos_rad if side == "left" else self._limits.get("left_rad")
                right_rad = pos_rad if side == "right" else self._limits.get("right_rad")
                self._limits = save_motor_limits(left_rad, right_rad, self.limits_path)
                out = dict(self._limits)
            return out
        finally:
            self._op_lock.release()

    def clear_limits(self) -> Dict[str, Any]:
        """Clear persisted left/right safe motor limits."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再清除限位")
        try:
            with self._state_lock:
                self._limits = save_motor_limits(None, None, self.limits_path)
                return dict(self._limits)
        finally:
            self._op_lock.release()

    def get_laser_state(self) -> Dict[str, Any]:
        return self.laser_ttl.status()

    def set_laser_state(self, on: bool) -> Dict[str, Any]:
        """Manually switch Pin 11 TTL laser ON (3.3V) or OFF (0V) when idle."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成或急停后再开关激光")
        try:
            self.laser_ttl.set_state(bool(on))
            return self.laser_ttl.status()
        finally:
            self._op_lock.release()

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            out = dict(self._status)
            out["limits"] = dict(self._limits)
        out["calib_ready"] = os.path.exists(self.calib_path)
        out["calib_active"] = self.calib.is_active()
        out["laser"] = self.get_laser_state()
        out["motor_backend"] = "cpp" if use_native_motor_backend() else "python"
        out["npu_available"] = npu_upsample_available()
        out["reg_native_available"] = registration_native_available()
        return out

    def _set_status(self, **kwargs: Any) -> None:
        with self._state_lock:
            self._status.update(kwargs)
            self._status["updated_at"] = time.time()

    def poll_motor(self) -> Dict[str, Any]:
        """Read non-intrusive motor telemetry from can0."""
        if not self._op_lock.acquire(blocking=False):
            return {"ok": True, "busy": True, "note": "正在执行采图或扫描任务"}
        try:
            SocketCanMotor = _load_dm_modules(self.dm_repo)[0]
            drv = SocketCanMotor(channel="can0", motor_id=1, feedback_id=0, motor_type="4310")
            try:
                drv.connect()
                fb = drv.poll_status()
                voltage = drv.read_voltage()
                return {
                    "ok": True,
                    "busy": False,
                    "connected": True,
                    "voltage_v": round(float(voltage), 2),
                    "pos_rad": round(float(fb.pos), 4),
                    "pos_deg": round(float(np.degrees(fb.pos)), 2),
                    "vel_rad_s": round(float(fb.vel), 3),
                    "temp_mos": round(float(fb.t_mos), 1),
                    "temp_rotor": round(float(fb.t_rotor), 1),
                    "status_code": fb.status_code,
                    "status_zh": fb.status_zh,
                }
            finally:
                drv.close(disable_first=False)
        except Exception as exc:
            return {"ok": False, "connected": False, "error": str(exc)}
        finally:
            self._op_lock.release()

    def emergency_stop(self) -> Dict[str, Any]:
        """Cancel active scan, stop live calibration preview, turn laser TTL OFF, and disable motor."""
        self._cancel_event.set()
        try:
            self.calib.stop()
        except Exception:
            pass
        try:
            self.laser_ttl.set_state(False)
        except Exception:
            pass
        self._set_status(message="正在急停并关闭激光与电机...")
        with self._op_lock:
            try:
                SocketCanMotor = _load_dm_modules(self.dm_repo)[0]
                drv = SocketCanMotor(channel="can0", motor_id=1, feedback_id=0, motor_type="4310")
                try:
                    drv.connect()
                    fb = drv.stop()
                    return {"ok": True, "status_zh": fb.status_zh, "pos_deg": round(float(np.degrees(fb.pos)), 2)}
                finally:
                    drv.close(disable_first=True)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def capture_preview(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fire a single Pin 7 hardware trigger to inspect exposure, focus, and live laser extraction."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成或点击急停")
        try:
            cam_cfg, _ = camera_config_from_params(params)
            exp = cam_cfg.exposure_us
            min_i = float(params.get("min_intensity", 20.0))
            min_c = float(params.get("min_contrast", 12.0))
            z_min = float(params.get("z_min_m", 1.5))
            z_max = float(params.get("z_max_m", 7.0))

            with (
                self.laser_ttl.active(warmup_s=self.laser_cfg.warmup_s, force_off_on_exit=False),
                GpioTrigger(128, 0.0003) as trig,
                DualCameraSyncRig(cam_cfg) as rig,
            ):
                roi_info = rig.roi_summary()
                time.sleep(0.15)
                trig.pulse()
                lf, rf = rig.get_pair(timeout_s=max(2.0, exp / 1_000_000.0 + 1.8))

            rot_l_name = "cw90"
            rot_r_name = "ccw90"
            recon: Optional[StereoReconstructor] = None
            if os.path.exists(self.calib_path):
                recon = self._get_reconstructor(
                    LaserExtractConfig(min_intensity=min_i, min_contrast=min_c, z_min_m=z_min, z_max_m=z_max),
                )
                rot_l_name = recon.rotate_left
                rot_r_name = recon.rotate_right

            rot_l = apply_rotation(lf.image, rot_l_name)
            rot_r = apply_rotation(rf.image, rot_r_name)
            vis_l = cv2.cvtColor(rot_l, cv2.COLOR_GRAY2BGR)
            vis_r = cv2.cvtColor(rot_r, cv2.COLOR_GRAY2BGR)

            pts_count = 0
            z_range = [0.0, 0.0]
            if recon is not None:
                pts, _ = recon.reconstruct_pair(lf.image, rf.image, roi=roi_info)
                pts_count = int(len(pts))
                if pts_count > 0:
                    z_range = [round(float(pts[:, 2].min()), 3), round(float(pts[:, 2].max()), 3)]
                    bundle = recon.get_bundle((rot_l.shape[1], rot_l.shape[0]), roi=roi_info)
                    P1, P2 = bundle["P1"], bundle["P2"]
                    hom = np.hstack([pts, np.ones((pts_count, 1), dtype=np.float32)])
                    uv_l = (P1 @ hom.T).T
                    uv_l = uv_l[:, :2] / uv_l[:, 2:3]
                    vis_l = cv2.remap(vis_l, bundle["map_l1"], bundle["map_l2"], cv2.INTER_LINEAR)
                    vis_r = cv2.remap(vis_r, bundle["map_r1"], bundle["map_r2_eff"], cv2.INTER_LINEAR)
                    uv_r = (P2 @ hom.T).T
                    uv_r = uv_r[:, :2] / uv_r[:, 2:3]
                    for u, v in uv_l[::2]:
                        cv2.circle(vis_l, (int(round(u)), int(round(v))), 3, (0, 255, 100), -1)
                    for u, v in uv_r[::2]:
                        cv2.circle(vis_r, (int(round(u)), int(round(v))), 3, (0, 255, 100), -1)

            combo = np.hstack([vis_l, vis_r])
            scale = min(1.0, 1100.0 / combo.shape[1])
            combo_small = cv2.resize(combo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", combo_small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise RuntimeError("预览图编码失败")

            return {
                "ok": True,
                "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
                "left_pkts": f"{lf.received_packets}/{lf.expected_packets}",
                "right_pkts": f"{rf.received_packets}/{rf.expected_packets}",
                "mean_l": round(float(lf.image.mean()), 1),
                "mean_r": round(float(rf.image.mean()), 1),
                "max_l": int(lf.image.max()),
                "max_r": int(rf.image.max()),
                "laser_points": pts_count,
                "z_range_m": z_range,
                "roi": roi_info,
                "resolution": f"{roi_info['width']}x{roi_info['height']}",
                "resulting_fps": roi_info["resulting_fps"],
                "laser": self.get_laser_state(),
            }
        finally:
            self._op_lock.release()

    def start_scan(self, params: Dict[str, Any]) -> str:
        """Launch asynchronous motor sweep + synchronized capture + PLY reconstruction."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("已有扫描任务正在运行")

        self._cancel_event.clear()
        scan_id = time.strftime("scan_%Y%m%d_%H%M%S")
        session_dir = os.path.join(self.scans_dir, scan_id)
        self._set_status(
            busy=True,
            phase="initializing",
            message="正在连接电机与双目相机...",
            progress_pct=5,
            triggers_fired=0,
            pairs_saved=0,
            active_scan_id=scan_id,
            last_error=None,
            last_integrity=None,
        )

        t = threading.Thread(target=self._run_scan_worker, args=(scan_id, session_dir, params), daemon=True)
        t.start()
        return scan_id

    def _run_scan_worker(self, scan_id: str, session_dir: str, params: Dict[str, Any]) -> None:
        import math

        self._wait_bg_png()
        os.makedirs(os.path.join(session_dir, "left"), exist_ok=True)
        os.makedirs(os.path.join(session_dir, "right"), exist_ok=True)

        drv = None
        try:
            cam_cfg, rec_interval = camera_config_from_params(params)
            exp = cam_cfg.exposure_us
            gain = cam_cfg.gain_db
            binning = cam_cfg.binning
            left_deg = float(params.get("left_deg", -15.0))
            right_deg = float(params.get("right_deg", 15.0))
            speed = float(params.get("speed_rad_s", 0.025))
            step_deg = float(params.get("step_deg", 0.06))
            cycles = int(params.get("cycles", 1))
            one_way = bool(params.get("one_way", True))
            center_mode = str(params.get("center_mode", "current"))
            req_ctrl_mode = str(params.get("control_mode", "MIT_SERVO")).upper()
            servo_kp = float(params.get("servo_kp", 400.0))
            servo_kd = float(params.get("servo_kd", 1.2))
            servo_ki_torq = float(params.get("servo_ki_torq", 3.0))
            servo_torq_ff_limit = float(params.get("servo_torq_ff_limit", 0.35))
            raw_min_int = params.get("min_interval_s")
            min_interval = rec_interval if (raw_min_int is None or str(raw_min_int).strip() == "") else float(raw_min_int)
            min_i = float(params.get("min_intensity", 20.0))
            min_c = float(params.get("min_contrast", 12.0))
            z_min = float(params.get("z_min_m", 1.5))
            z_max = float(params.get("z_max_m", 7.0))
            voxel_m = float(params.get("voxel_m", 0.0))

            SocketCanMotor, run_motion, MitServoSweepPath, PosVelSweepPath, LimitSweepPath = _load_dm_modules(self.dm_repo)
            drv = SocketCanMotor(channel="can0", motor_id=1, feedback_id=0, motor_type="4310")
            drv.connect()
            initial = drv.poll_status()
            saved_limits = self.get_limits()
            left_rad, right_rad, center_rad, guard_limits = resolve_sweep_bounds(
                initial.pos, left_deg, right_deg, center_mode, saved_limits
            )
            min_pos, max_pos = min(left_rad, right_rad), max(left_rad, right_rad)
            span_rad = max_pos - min_pos
            if span_rad < math.radians(3.0):
                raise RuntimeError("摆扫总角度跨度至少需要 3°")

            ctrl_mode, path, tune_preset, loop_period = build_sweep_motion(
                req_ctrl_mode,
                left_rad,
                right_rad,
                cycles,
                speed,
                0.15,
                MitServoSweepPath,
                PosVelSweepPath,
                LimitSweepPath,
                one_way=one_way,
            )
            approach_spd = float(getattr(path, "approach_speed", abs(speed)))
            max_spd_limit = max(abs(speed), approach_spd)
            if one_way:
                est_duration = max(12.0, (span_rad / max(abs(speed), 1e-3)) * 2.0 + (span_rad / approach_spd) + 8.0)
            else:
                est_duration = max(12.0, (span_rad * (2 * cycles + 1)) / speed * 2.5 + 10.0)

            trig_meta_q: queue.Queue[Dict[str, Any]] = queue.Queue()
            saved_records: List[Dict[str, Any]] = []
            saved_pairs_mem: List[Tuple[int, np.ndarray, np.ndarray]] = []
            overflow_pairs_written = False
            mem_bytes = 0
            mem_limit_bytes = 1_500_000_000
            saved_lock = threading.Lock()
            pair_errors: List[str] = []
            scan_done = threading.Event()
            sync_stats: Dict[str, Any] = {}
            camera_roi: Dict[str, Any] = {}
            png_opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]

            has_calib = os.path.exists(self.calib_path)
            recon: Optional[StereoReconstructor] = None
            dy_assumed = 0.0
            dy_verified = True
            dy_checking = False
            dy_thread: Optional[threading.Thread] = None
            dy_probe_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            stream_raw_pairs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            stream_results: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            stream_lock = threading.Lock()
            pause_cond = threading.Condition(stream_lock)
            realign_paused = False
            in_flight = 0
            recon_q: queue.Queue[Optional[Tuple[int, np.ndarray, np.ndarray]]] = queue.Queue()

            if has_calib:
                recon = self._get_reconstructor(
                    LaserExtractConfig(
                        min_intensity=min_i,
                        min_contrast=min_c,
                        z_min_m=z_min,
                        z_max_m=z_max,
                        voxel_size_m=voxel_m,
                    ),
                )
                dy_assumed = float(recon.cfg.epipolar_dy_px) if recon.cfg.epipolar_dy_px is not None else float(self._last_dy_full_px)
                recon.set_epipolar_dy(dy_assumed)
                dy_verified = recon.cfg.epipolar_dy_px is not None

            def _apply_dy_realign(new_dy: float) -> None:
                nonlocal realign_paused, dy_verified, dy_assumed
                assert recon is not None
                if abs(new_dy - dy_assumed) < 0.8:
                    with stream_lock:
                        dy_verified = True
                        stream_raw_pairs.clear()
                    self._last_dy_full_px = float(new_dy)
                    return

                with pause_cond:
                    realign_paused = True
                    while in_flight > 0:
                        pause_cond.wait(timeout=0.05)
                    existing_idxs = sorted(stream_results.keys())
                    raw_map = dict(stream_raw_pairs)

                try:
                    recon.set_epipolar_dy(float(new_dy))
                    self._last_dy_full_px = float(new_dy)
                    dy_assumed = float(new_dy)
                    recomp_idxs = [k for k in existing_idxs if k in raw_map]
                    if recomp_idxs:
                        batch = [raw_map[k] for k in recomp_idxs]
                        recomp_out = recon.reconstruct_pairs_batch(batch, roi=camera_roi, num_threads=4)
                        with stream_lock:
                            for k, res in zip(recomp_idxs, recomp_out):
                                stream_results[k] = res
                            ordered_xyz = [stream_results[k][0] for k in sorted(stream_results.keys())]
                    else:
                        ordered_xyz = []
                    self._live_cloud.replace_all(scan_id, ordered_xyz)
                finally:
                    with pause_cond:
                        dy_verified = True
                        stream_raw_pairs.clear()
                        realign_paused = False
                        pause_cond.notify_all()

            def _dy_probe_worker(probe_snapshot: List[Tuple[np.ndarray, np.ndarray]]) -> None:
                assert recon is not None
                try:
                    dy_est = recon.estimate_epipolar_dy(probe_snapshot, roi=camera_roi)
                    _apply_dy_realign(dy_est)
                except Exception:
                    with stream_lock:
                        stream_raw_pairs.clear()

            def _saver(rig: DualCameraSyncRig) -> None:
                nonlocal mem_bytes, overflow_pairs_written, dy_checking, dy_thread
                last_saved_ui = 0.0
                while not (scan_done.is_set() and trig_meta_q.empty()):
                    try:
                        meta = trig_meta_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    try:
                        lf, rf = rig.get_pair(
                            timeout_s=max(2.0, exp / 1_000_000.0 + 1.8),
                            expected_dt_ms=meta.get("expected_dt_ms"),
                        )
                        meta.update(
                            {
                                "block_id": lf.block_id,
                                "left_ts_ns": lf.timestamp_ns,
                                "right_ts_ns": rf.timestamp_ns,
                                "left_complete": lf.complete,
                                "right_complete": rf.complete,
                            }
                        )
                        idx = meta["trigger_index"]
                        pair_bytes = int(lf.image.nbytes + rf.image.nbytes)
                        write_now = False
                        with saved_lock:
                            saved_records.append(meta)
                            n_saved = len(saved_records)
                            if not overflow_pairs_written and mem_bytes + pair_bytes <= mem_limit_bytes:
                                saved_pairs_mem.append((idx, lf.image, rf.image))
                                mem_bytes += pair_bytes
                            else:
                                overflow_pairs_written = True
                                write_now = True
                        if write_now and not self._cancel_event.is_set():
                            cv2.imwrite(os.path.join(session_dir, "left", f"{idx:04d}.png"), lf.image, png_opts)
                            cv2.imwrite(os.path.join(session_dir, "right", f"{idx:04d}.png"), rf.image, png_opts)
                        if recon is not None and not self._cancel_event.is_set():
                            launch_probe: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
                            with stream_lock:
                                if not dy_verified:
                                    stream_raw_pairs[idx] = (lf.image, rf.image)
                                    if (
                                        not dy_checking
                                        and len(dy_probe_pairs) < 8
                                        and int(lf.image[::2, ::2].max()) >= min_i
                                        and int(rf.image[::2, ::2].max()) >= min_i
                                    ):
                                        dy_probe_pairs.append((lf.image, rf.image))
                                        if len(dy_probe_pairs) >= 8:
                                            dy_checking = True
                                            launch_probe = list(dy_probe_pairs)
                            if launch_probe is not None:
                                dy_thread = threading.Thread(target=_dy_probe_worker, args=(launch_probe,), daemon=True)
                                dy_thread.start()
                            recon_q.put((idx, lf.image, rf.image))
                        now_s = time.monotonic()
                        if now_s - last_saved_ui >= 0.08:
                            self._set_status(pairs_saved=n_saved)
                            last_saved_ui = now_s
                    except Exception as exc:
                        pair_errors.append(f"trigger #{meta['trigger_index']}: {exc}")
                with saved_lock:
                    self._set_status(pairs_saved=len(saved_records))

            step_rad = math.radians(step_deg)
            last_trig_pos: Optional[float] = None
            last_trig_time = 0.0
            prev_trig_mono: Optional[float] = None
            trig_count = 0

            with (
                self.laser_ttl.active(warmup_s=self.laser_cfg.warmup_s, force_off_on_exit=True),
                GpioTrigger(128, 0.0003) as trig,
                DualCameraSyncRig(cam_cfg) as rig,
            ):
                camera_roi = rig.roi_summary()
                recon_workers: List[threading.Thread] = []
                if recon is not None:
                    rot_size = recon.rot_size_for_dims(camera_roi["width"], camera_roi["height"])
                    recon.get_bundle(rot_size, roi=camera_roi)
                    self._live_cloud.reset(scan_id, z_min_m=z_min, z_max_m=z_max, increment_gen=True)
                    n_rw = 4 if use_native_recon_backend() else 2

                    def _recon_worker() -> None:
                        nonlocal in_flight
                        assert recon is not None
                        ws = recon.create_native_workspace(rot_size)
                        try:
                            while True:
                                item = recon_q.get()
                                if item is None:
                                    return
                                idx, il, ir = item
                                with pause_cond:
                                    while realign_paused:
                                        pause_cond.wait(timeout=0.05)
                                    in_flight += 1
                                    gen_snapshot = self._live_cloud.current_gen()
                                try:
                                    pts, intens = recon.reconstruct_pair(
                                        il, ir, roi=camera_roi, ws_handle=ws, pin_big_cores=True,
                                    )
                                finally:
                                    with pause_cond:
                                        in_flight -= 1
                                        if in_flight == 0:
                                            pause_cond.notify_all()
                                with stream_lock:
                                    stream_results[idx] = (pts, intens)
                                if len(pts) > 0 and not self._cancel_event.is_set():
                                    self._live_cloud.append_points(scan_id, pts, expected_gen=gen_snapshot)
                        finally:
                            recon.destroy_native_workspace(ws)

                    for _ in range(n_rw):
                        wt = threading.Thread(target=_recon_worker, daemon=True)
                        wt.start()
                        recon_workers.append(wt)

                time.sleep(0.2)
                rig.reset_sync_state()
                saver = threading.Thread(target=_saver, args=(rig,), daemon=True)
                saver.start()
                self._set_status(
                    phase="scanning",
                    message="激光已开启 (3.3V)，正在移至左起点准备单程扫描..." if one_way else "激光已开启 (3.3V)，正在电机摆扫与硬同步采图...",
                    progress_pct=12,
                )

                vel_thresh = min(0.012, abs(speed) * 0.3)
                cmd_vel_thresh = max(0.001, abs(speed) * 0.25)
                last_ui_tick = 0.0

                def _on_tick(latest, cmd_vel, elapsed) -> None:
                    nonlocal last_trig_pos, last_trig_time, trig_count, prev_trig_mono, last_ui_tick
                    now = time.monotonic()
                    if not getattr(path, "scanning_active", True):
                        if now - last_ui_tick >= 0.08:
                            self._set_status(motor_deg=round(math.degrees(latest.pos), 2), progress_pct=14)
                            last_ui_tick = now
                        return
                    if now - last_ui_tick >= 0.08:
                        if one_way:
                            frac = max(0.0, min(1.0, abs(latest.pos - left_rad) / max(1e-3, span_rad)))
                            pct = 15 + int(60 * frac)
                            msg = "激光已开启 (3.3V)，正在从左向右单程扫描并实时重建点云..."
                        else:
                            pct = min(75, 15 + int(60 * min(1.0, elapsed / max(2.0, span_rad * (2 * cycles) / speed))))
                            msg = "激光已开启 (3.3V)，正在电机摆扫与实时重建点云..."
                        self._set_status(motor_deg=round(math.degrees(latest.pos), 2), progress_pct=pct, message=msg)
                        last_ui_tick = now
                    if self._cancel_event.is_set():
                        return
                    active_motion = (abs(cmd_vel) >= cmd_vel_thresh) if ctrl_mode == "MIT_SERVO" else (abs(latest.vel) >= vel_thresh)
                    if not active_motion:
                        return
                    if not (min_pos - math.radians(1.0) <= latest.pos <= max_pos + math.radians(1.0)):
                        return
                    if now - last_trig_time < min_interval:
                        return
                    if step_rad > 0 and last_trig_pos is not None and abs(latest.pos - last_trig_pos) < step_rad:
                        return

                    t_rise = trig.pulse()
                    exp_dt_ms = (t_rise - prev_trig_mono) * 1000.0 if prev_trig_mono is not None else None
                    prev_trig_mono = t_rise
                    trig_count += 1
                    last_trig_pos = latest.pos
                    last_trig_time = t_rise
                    if now - last_ui_tick >= 0.08:
                        self._set_status(triggers_fired=trig_count)
                    trig_meta_q.put(
                        {
                            "trigger_index": trig_count,
                            "elapsed_s": round(elapsed, 4),
                            "t_trigger_mono": t_rise,
                            "expected_dt_ms": round(exp_dt_ms, 2) if exp_dt_ms is not None else None,
                            "motor_pos_rad": latest.pos,
                            "motor_pos_deg_rel": round(math.degrees(latest.pos - center_rad), 3),
                            "motor_vel_rad_s": round(latest.vel, 4),
                        }
                    )

                native_kwargs = (
                    {
                        "servo_ki_torq": servo_ki_torq,
                        "servo_torq_ff_limit": servo_torq_ff_limit,
                    }
                    if (use_native_motor_backend() and ctrl_mode == "MIT_SERVO" and one_way)
                    else {}
                )
                try:
                    peak_v, peak_t = run_motion(
                        drv,
                        speed,
                        est_duration,
                        0.8,
                        trajectory=path,
                        cancelled=lambda: self._cancel_event.is_set(),
                        report=_on_tick,
                        control_mode=ctrl_mode,
                        max_speed_limit=max_spd_limit,
                        loop_period=loop_period,
                        tune_preset=tune_preset,
                        servo_kp=servo_kp,
                        servo_kd=servo_kd,
                        report_interval=0.004,
                        soft_limits=guard_limits,
                        stop_on_limit=False,
                        **native_kwargs,
                    )
                finally:
                    scan_done.set()
                    saver.join(timeout=5.0)
                    for _ in recon_workers:
                        recon_q.put(None)
                    for wt in recon_workers:
                        wt.join(timeout=15.0)
                    if dy_thread is not None:
                        dy_thread.join(timeout=5.0)
                    self._set_status(triggers_fired=trig_count, pairs_saved=len(saved_records))
                    sync_stats = rig.stats()
                    camera_roi = rig.roi_summary()

            if self._cancel_event.is_set():
                self._live_cloud.reset(None)
                self._set_status(busy=False, phase="cancelled", message="扫描已由用户急停取消", progress_pct=0)
                return

            post_scan_t0 = time.monotonic()
            saved_records.sort(key=lambda r: r["trigger_index"])
            integrity = build_scan_integrity(saved_records, trig_count, sync_stats, pair_errors)
            self._set_status(last_integrity=integrity)

            manifest: Dict[str, Any] = {
                "scan_id": scan_id,
                "session_dir": session_dir,
                "binning": binning,
                "camera_config": asdict(cam_cfg),
                "camera_roi": camera_roi,
                "control_mode": ctrl_mode,
                "motor_backend": "cpp" if getattr(path, "native_timing", None) is not None else "python",
                "tune_preset": tune_preset,
                "peak_speed_rad_s": round(float(peak_v), 4) if "peak_v" in locals() else None,
                "center_mode": center_mode,
                "left_deg": left_deg,
                "right_deg": right_deg,
                "step_deg": step_deg,
                "speed_rad_s": speed,
                "cycles": cycles,
                "triggers_fired": trig_count,
                "pairs_saved": len(saved_records),
                "all_complete": integrity["ok"],
                "integrity": integrity,
                "sync_stats": sync_stats,
                "pair_errors": pair_errors,
                "records": saved_records,
            }
            if getattr(path, "native_timing", None) is not None:
                manifest["motor_native_timing"] = path.native_timing
            with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)

            bg_pairs = list(saved_pairs_mem)
            saved_pairs_mem.clear()
            if bg_pairs:
                self._start_bg_png(session_dir, bg_pairs, max_workers=4)

            summary: Optional[Dict[str, Any]] = None
            if recon is not None and saved_records:
                self._set_status(
                    phase="reconstructing",
                    message="采图完成，正在收尾导出点云...",
                    progress_pct=92,
                )
                if not dy_verified and recon.cfg.epipolar_dy_px is None and len(dy_probe_pairs) >= 2:
                    dy_est = recon.estimate_epipolar_dy(dy_probe_pairs, roi=camera_roi)
                    _apply_dy_realign(dy_est)
                with stream_lock:
                    stream_raw_pairs.clear()

                all_pts: List[np.ndarray] = []
                all_int: List[np.ndarray] = []
                frame_counts: List[int] = []
                for r in saved_records:
                    tidx = r["trigger_index"]
                    res = stream_results.get(tidx)
                    if res is None:
                        frame_counts.append(0)
                    else:
                        pts, intens = res
                        frame_counts.append(int(len(pts)))
                        if len(pts) > 0:
                            all_pts.append(pts)
                            all_int.append(intens)
                stream_results.clear()
                summary = recon.finalize_reconstruction(
                    session_dir,
                    all_pts,
                    all_int,
                    frame_counts,
                    elapsed_s=time.monotonic() - post_scan_t0,
                )
                summary["integrity"] = integrity
                with open(os.path.join(session_dir, "reconstruct_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2, ensure_ascii=False)

            if summary is not None:
                manifest["reconstruction"] = summary
                with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2, ensure_ascii=False)
                drift_note = f"（已自动校正垂直偏移 {summary['epipolar_dy_full_px']:+.1f}px）" if summary.get("calib_drift_warning") else ""
                native_timing = getattr(path, "native_timing", None)
                cpp_note = f" [C++ {native_timing['ticks']} ticks, 丢拍 {native_timing['missed']}]" if native_timing else ""
                integ_note = (
                    " [双目100%无损]"
                    if integrity["ok"]
                    else f" [告警: 丢包/堆积={integrity['incomplete_frames'] + integrity['dropped_stale']} 重同步={integrity['resync_count']}]"
                )
                self._set_status(
                    busy=False,
                    phase="done",
                    message=f"完成：{len(saved_records)} 组 → {summary['final_points']} 点 (收尾 {summary['elapsed_s']}s){drift_note}{cpp_note}{integ_note}",
                    progress_pct=100,
                )
            else:
                self._set_status(
                    busy=False,
                    phase="done",
                    message=f"采图完成（未检测到标定文件，未重建点云）：{len(saved_records)} 组",
                    progress_pct=100,
                )
        except Exception as exc:
            self._set_status(
                busy=False,
                phase="error",
                message=f"扫描异常: {exc}",
                last_error=str(exc),
                progress_pct=0,
            )
        finally:
            try:
                self.laser_ttl.set_state(False)
            except Exception:
                pass
            if drv is not None:
                try:
                    drv.close(disable_first=True)
                except Exception:
                    pass
            self._op_lock.release()

    def reconstruct_existing(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Re-run 3D reconstruction on an existing scan directory with adjusted thresholds."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请稍后再试")
        try:
            self._wait_bg_png()
            scan_dir = os.path.join(self.scans_dir, os.path.basename(scan_id))
            if not os.path.isdir(scan_dir):
                raise FileNotFoundError(f"扫描目录不存在: {scan_id}")
            if not os.path.exists(self.calib_path):
                raise FileNotFoundError("未找到 stereo_calib.npz 标定文件")

            recon = self._get_reconstructor(
                LaserExtractConfig(
                    min_intensity=float(params.get("min_intensity", 20.0)),
                    min_contrast=float(params.get("min_contrast", 12.0)),
                    z_min_m=float(params.get("z_min_m", 1.5)),
                    z_max_m=float(params.get("z_max_m", 7.0)),
                    voxel_size_m=float(params.get("voxel_m", 0.0)),
                ),
            )
            summary = recon.reconstruct_scan_dir(scan_dir)
            raw_bak = os.path.join(scan_dir, "pointcloud_raw.ply")
            for stale in (raw_bak, os.path.join(scan_dir, "surface_mesh.ply")):
                if os.path.exists(stale):
                    try:
                        os.remove(stale)
                    except OSError:
                        pass
            mpath = os.path.join(scan_dir, "manifest.json")
            if os.path.exists(mpath):
                try:
                    with open(mpath, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                    if isinstance(mdata.get("integrity"), dict):
                        summary["integrity"] = mdata["integrity"]
                        with open(os.path.join(scan_dir, "reconstruct_summary.json"), "w", encoding="utf-8") as sf:
                            json.dump(summary, sf, indent=2, ensure_ascii=False)
                except Exception:
                    pass
            return summary
        finally:
            self._op_lock.release()

    def _resolve_scan_dir(self, scan_id: str) -> Tuple[str, str]:
        safe_id = os.path.basename(scan_id or "")
        if not safe_id or safe_id != scan_id or not safe_id.startswith("scan_"):
            raise ValueError(f"非法的扫描记录名称: {scan_id}")
        scan_dir = os.path.join(self.scans_dir, safe_id)
        if not os.path.isdir(scan_dir):
            raise FileNotFoundError(f"扫描目录不存在: {safe_id}")
        return safe_id, scan_dir

    def fit_scan_plane(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fit RANSAC + SVD plane (global or seeded neighborhood) on a scan's PLY."""
        _, scan_dir = self._resolve_scan_dir(scan_id)
        ply_path = os.path.join(scan_dir, "pointcloud.ply")
        if not os.path.exists(ply_path):
            raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")
        xyz, _, _ = _read_ply_vertices(ply_path)
        dist_thresh_m = max(0.0005, float(params.get("dist_thresh_mm", 3.0)) / 1000.0)
        max_iters = int(params.get("max_iters", 300))
        raw_seed = params.get("seed_point")
        seed_pt = (
            (float(raw_seed[0]), float(raw_seed[1]), float(raw_seed[2]))
            if isinstance(raw_seed, (list, tuple)) and len(raw_seed) == 3
            else None
        )
        seed_rad_m = max(0.01, float(params.get("seed_radius_mm", 150.0)) / 1000.0)
        plane = fit_plane_ransac(
            xyz,
            dist_thresh_m=dist_thresh_m,
            max_iters=max_iters,
            seed_point=seed_pt,
            seed_radius_m=seed_rad_m,
        )
        return {"ok": True, "scan_id": scan_id, "plane": plane}

    def fit_scan_circle(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fit a 3D circle from >= 3 picked coordinates on the point cloud."""
        self._resolve_scan_dir(scan_id)
        pts = np.asarray(params.get("points", []), dtype=np.float64)
        circle = fit_circle_3d(pts)
        return {"ok": True, "scan_id": scan_id, "circle": circle}

    def verify_scan_holes(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Automatically detect circular holes on a planar bench/target and verify accuracy."""
        _, scan_dir = self._resolve_scan_dir(scan_id)
        ply_path = os.path.join(scan_dir, "pointcloud.ply")
        if not os.path.exists(ply_path):
            raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")
        xyz, _, _ = _read_ply_vertices(ply_path)
        raw_seed = params.get("seed_point")
        seed_pt = (
            (float(raw_seed[0]), float(raw_seed[1]), float(raw_seed[2]))
            if isinstance(raw_seed, (list, tuple)) and len(raw_seed) == 3
            else None
        )
        plane = params.get("plane") if isinstance(params.get("plane"), dict) else None
        exp_raw = params.get("expected_diam_mm")
        expected = float(exp_raw) if exp_raw not in (None, "", 0, "0") else None
        hv = verify_planar_holes_precision(
            xyz,
            plane=plane,
            seed_point=seed_pt,
            seed_radius_m=max(0.15, float(params.get("seed_radius_mm", 650.0)) / 1000.0),
            dist_thresh_mm=float(params.get("dist_thresh_mm", 5.0)),
            min_diam_mm=float(params.get("min_diam_mm", 14.0)),
            max_diam_mm=float(params.get("max_diam_mm", 80.0)),
            expected_diam_mm=expected,
        )
        if params.get("persist", True):
            self._save_summary_section(scan_dir, "hole_verification", hv)
        return {"ok": True, "scan_id": scan_id, "hole_verification": hv}

    @staticmethod
    def _update_summary_after_postprocess(
        scan_dir: str,
        pts: np.ndarray,
        post_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        sum_path = os.path.join(scan_dir, "reconstruct_summary.json")
        summary: Dict[str, Any] = {}
        if os.path.exists(sum_path):
            try:
                with open(sum_path, "r", encoding="utf-8") as f:
                    summary = json.load(f)
            except Exception:
                summary = {}
        z_range = [round(float(pts[:, 2].min()), 4), round(float(pts[:, 2].max()), 4)] if len(pts) > 0 else [0.0, 0.0]
        summary["final_points"] = int(len(pts))
        summary["z_range_m"] = z_range
        if post_report is not None:
            summary["postprocess"] = post_report
        else:
            summary.pop("postprocess", None)
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    @staticmethod
    def _ensure_raw_backup(scan_dir: str, ply_path: str) -> str:
        raw_bak = os.path.join(scan_dir, "pointcloud_raw.ply")
        if not os.path.exists(raw_bak):
            shutil.copy2(ply_path, raw_bak)
        return raw_bak

    @staticmethod
    def _save_summary_section(scan_dir: str, key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        sum_path = os.path.join(scan_dir, "reconstruct_summary.json")
        summary: Dict[str, Any] = {}
        if os.path.exists(sum_path):
            try:
                with open(sum_path, "r", encoding="utf-8") as f:
                    summary = json.load(f)
            except Exception:
                summary = {}
        summary[key] = payload
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    def postprocess_scan(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Apply outlier removal, smoothing, plane segmentation/alignment, and voxel downsampling cleanly with raw backup."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再执行点云后处理")
        try:
            self._wait_bg_png()
            _, scan_dir = self._resolve_scan_dir(scan_id)
            ply_path = os.path.join(scan_dir, "pointcloud.ply")
            if not os.path.exists(ply_path):
                raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")
            raw_bak = self._ensure_raw_backup(scan_dir, ply_path)

            xyz, _, inten = _read_ply_vertices(ply_path)
            cfg = PostProcessConfig.from_dict(params)
            seed_plane = params.get("plane") if isinstance(params.get("plane"), dict) else None
            out_xyz, out_int, report = apply_postprocess(xyz, inten, cfg, plane=seed_plane)
            write_ply_xyzrgb(ply_path, out_xyz, out_int)
            summary = self._update_summary_after_postprocess(scan_dir, out_xyz, report)
            return {
                "ok": True,
                "scan_id": scan_id,
                "report": report,
                "summary": summary,
                "has_raw_backup": os.path.exists(raw_bak),
            }
        finally:
            self._op_lock.release()

    def restore_scan_raw(self, scan_id: str) -> Dict[str, Any]:
        """Restore `pointcloud_raw.ply` backup back to `pointcloud.ply`."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再还原")
        try:
            self._wait_bg_png()
            _, scan_dir = self._resolve_scan_dir(scan_id)
            raw_bak = os.path.join(scan_dir, "pointcloud_raw.ply")
            ply_path = os.path.join(scan_dir, "pointcloud.ply")
            if not os.path.exists(raw_bak):
                raise FileNotFoundError("当前扫描没有可还原的原始备份 (pointcloud_raw.ply)")
            shutil.copy2(raw_bak, ply_path)
            os.remove(raw_bak)
            xyz, _, _ = _read_ply_vertices(ply_path)
            summary = self._update_summary_after_postprocess(scan_dir, xyz, None)
            return {"ok": True, "scan_id": scan_id, "summary": summary, "has_raw_backup": False}
        finally:
            self._op_lock.release()

    def upsample_scan(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Denoise and RIMLS/NPU-upsample a scan's point cloud into `pointcloud.ply` with raw backup."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再执行曲面超分")
        try:
            self._wait_bg_png()
            _, scan_dir = self._resolve_scan_dir(scan_id)
            ply_path = os.path.join(scan_dir, "pointcloud.ply")
            if not os.path.exists(ply_path):
                raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")
            raw_bak = self._ensure_raw_backup(scan_dir, ply_path)
            xyz, _, inten = _read_ply_vertices(ply_path)

            if bool(params.get("pre_ror", True)) and len(xyz) > 0:
                from postprocess import filter_outliers

                xyz, inten, _ = filter_outliers(
                    xyz,
                    inten,
                    method="ror",
                    radius_m=max(0.004, float(params.get("ror_radius_mm", 18.0)) / 1000.0),
                    min_neighbors=max(1, int(params.get("ror_min_neighbors", 4))),
                )

            method = str(params.get("method", "rimls")).strip().lower()
            if method not in ("rimls", "npu"):
                raise ValueError(f"不支持的超分方法: {method}")
            if method == "npu":
                out_xyz, _, out_int, stats = upsample_surface_npu(
                    xyz,
                    inten,
                    normal_radius_m=max(0.004, float(params.get("normal_radius_mm", 14.0)) / 1000.0),
                    max_out_points=max(10_000, int(params.get("max_points", 1_200_000))),
                    compute_normals=False,
                )
            else:
                out_xyz, _, out_int, stats = upsample_surface_rimls(
                    xyz,
                    inten,
                    target_spacing_m=max(0.0005, float(params.get("target_spacing_mm", 2.5)) / 1000.0),
                    normal_radius_m=max(0.004, float(params.get("normal_radius_mm", 18.0)) / 1000.0),
                    smooth_iters=max(0, min(6, int(params.get("smooth_iters", 1)))),
                    edge_sigma_m=max(0.001, float(params.get("edge_sigma_mm", 6.0)) / 1000.0),
                    max_out_points=max(10_000, int(params.get("max_points", 850_000))),
                )
            write_ply_xyzrgb(ply_path, out_xyz, out_int)
            summary = self._update_summary_after_postprocess(scan_dir, out_xyz, None)
            summary = self._save_summary_section(scan_dir, "upsample", stats)
            return {
                "ok": True,
                "scan_id": scan_id,
                "stats": stats,
                "summary": summary,
                "has_raw_backup": os.path.exists(raw_bak),
            }
        finally:
            self._op_lock.release()

    def reconstruct_mesh_scan(self, scan_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Reconstruct oriented surface triangle mesh (`surface_mesh.ply`) via C++ IMLS Marching Cubes."""
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再执行网格重建")
        try:
            self._wait_bg_png()
            _, scan_dir = self._resolve_scan_dir(scan_id)
            ply_path = os.path.join(scan_dir, "pointcloud.ply")
            if not os.path.exists(ply_path):
                raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")
            xyz, _, inten = _read_ply_vertices(ply_path)

            if bool(params.get("pre_ror", True)) and len(xyz) > 0:
                from postprocess import filter_outliers

                xyz, inten, _ = filter_outliers(
                    xyz,
                    inten,
                    method="ror",
                    radius_m=max(0.004, float(params.get("ror_radius_mm", 18.0)) / 1000.0),
                    min_neighbors=max(1, int(params.get("ror_min_neighbors", 4))),
                )

            upsample_method = str(params.get("upsample_method", "rimls")).strip().lower()
            mesh, report = reconstruct_surface_mesh(
                xyz,
                inten,
                voxel_size_m=max(0.001, float(params.get("voxel_size_mm", 5.0)) / 1000.0),
                upsample_before_mesh=bool(params.get("upsample_before_mesh", True)),
                upsample_spacing_m=max(0.0005, float(params.get("target_spacing_mm", 2.5)) / 1000.0),
                normal_radius_m=max(0.004, float(params.get("normal_radius_mm", 18.0)) / 1000.0),
                smooth_iters=max(0, min(6, int(params.get("smooth_iters", 1)))),
                taubin_iters=max(0, min(8, int(params.get("taubin_iters", 2)))),
                min_island_tris=max(1, int(params.get("min_island_tris", 15))),
                upsample_method=upsample_method,
            )
            mesh_path = os.path.join(scan_dir, "surface_mesh.ply")
            write_mesh_ply(
                mesh_path,
                mesh["vertices"],
                mesh["normals"],
                mesh["rgb"],
                mesh["intensity"],
                mesh["faces"],
            )
            summary = self._save_summary_section(scan_dir, "mesh", report)
            return {
                "ok": True,
                "scan_id": scan_id,
                "report": report,
                "summary": summary,
                "has_mesh": os.path.exists(mesh_path),
            }
        finally:
            self._op_lock.release()

    def get_mesh_preview(self, scan_id: str) -> Dict[str, Any]:
        """Load saved `surface_mesh.ply` buffers (xyz, normals, rgb, uint32 indices) for WebGL solid rendering."""
        safe_id, scan_dir = self._resolve_scan_dir(scan_id)
        mesh_path = os.path.join(scan_dir, "surface_mesh.ply")
        if not os.path.exists(mesh_path):
            raise FileNotFoundError("该扫描尚未重建三维实体网格 (surface_mesh.ply)")
        m = read_mesh_ply(mesh_path)
        verts = m["vertices"]
        norms = m["normals"]
        rgb = m["rgb"]
        faces = m["faces"]
        if len(verts) == 0 or len(faces) == 0:
            return {
                "scan_id": safe_id,
                "vertex_count": 0,
                "tri_count": 0,
                "center": [0, 0, 2.0],
                "radius": 1.0,
                "xyz_b64": "",
                "norm_b64": "",
                "rgb_b64": "",
                "idx_b64": "",
            }
        center = np.mean(verts, axis=0)
        radius = float(np.percentile(np.linalg.norm(verts - center, axis=1), 98)) or 1.0
        return {
            "scan_id": safe_id,
            "vertex_count": int(len(verts)),
            "tri_count": int(len(faces)),
            "z_min_m": round(float(verts[:, 2].min()), 4),
            "z_max_m": round(float(verts[:, 2].max()), 4),
            "center": [round(float(v), 4) for v in center],
            "radius": round(radius, 4),
            "xyz_b64": base64.b64encode(np.ascontiguousarray(verts, dtype="<f4").tobytes()).decode("ascii"),
            "norm_b64": base64.b64encode(np.ascontiguousarray(norms, dtype="<f4").tobytes()).decode("ascii"),
            "rgb_b64": base64.b64encode(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).decode("ascii"),
            "idx_b64": base64.b64encode(np.ascontiguousarray(faces, dtype="<u4").tobytes()).decode("ascii"),
        }

    def export_mesh(self, scan_id: str, fmt: str = "stl", unit: Optional[str] = None) -> Dict[str, Any]:
        """Export `surface_mesh.ply` as binary STL, Wavefront OBJ, or Mesh PLY."""
        safe_id, scan_dir = self._resolve_scan_dir(scan_id)
        mesh_path = os.path.join(scan_dir, "surface_mesh.ply")
        if not os.path.exists(mesh_path):
            raise FileNotFoundError("该扫描尚未重建三维实体网格 (surface_mesh.ply)")
        f_norm = str(fmt or "stl").strip().lower()
        if f_norm == "ply":
            return {"path": mesh_path, "download_name": f"{safe_id}_mesh.ply", "mimetype": "application/octet-stream"}
        m = read_mesh_ply(mesh_path)
        u_norm = str(unit or ("mm" if f_norm == "stl" else "m")).strip().lower()
        if u_norm not in ("mm", "m"):
            raise ValueError(f"不支持的导出单位: {unit}")
        scale = 1000.0 if u_norm == "mm" else 1.0
        if f_norm == "stl":
            data = mesh_to_stl_bytes(m["vertices"], m["faces"], scale=scale)
            return {"bytes": data, "download_name": f"{safe_id}_mesh_{u_norm}.stl", "mimetype": "application/sla"}
        if f_norm == "obj":
            data = mesh_to_obj_bytes(m["vertices"], m["normals"], m["faces"], scale=scale)
            return {"bytes": data, "download_name": f"{safe_id}_mesh_{u_norm}.obj", "mimetype": "text/plain"}
        raise ValueError(f"不支持的网格导出格式: {fmt}")

    def _delete_scan_dir_locked(self, safe_id: str) -> None:
        _, scan_dir = self._resolve_scan_dir(safe_id)
        shutil.rmtree(scan_dir)
        with self._state_lock:
            if self._status.get("active_scan_id") == safe_id:
                self._status["active_scan_id"] = None
                self._status["last_integrity"] = None
        self._live_cloud.clear_if(safe_id)

    def _check_delete_locked(self, ids: List[str]) -> None:
        """Subclasses can reject a locked selection before deleting any member."""

    def delete_scan(self, scan_id: str) -> Dict[str, Any]:
        """Safely delete a saved scan directory when the hardware pipeline is idle."""
        safe_id, _ = self._resolve_scan_dir(scan_id)
        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前扫描或标定任务结束后再删除")
        try:
            self._wait_bg_png()
            self._check_delete_locked([safe_id])
            self._delete_scan_dir_locked(safe_id)
            return {"ok": True, "deleted": safe_id}
        finally:
            self._op_lock.release()

    def delete_scans_batch(self, scan_ids: List[str]) -> Dict[str, Any]:
        """Safely delete multiple saved scan directories in one locked operation."""
        if not isinstance(scan_ids, list) or not scan_ids:
            raise ValueError("请至少选择一条待删除的扫描记录")
        seen = set()
        normalized: List[str] = []
        for raw_id in scan_ids:
            sid = str(raw_id or "")
            safe_id = os.path.basename(sid)
            if not safe_id or safe_id != sid or not safe_id.startswith("scan_"):
                raise ValueError(f"非法的扫描记录名称: {sid}")
            if safe_id not in seen:
                seen.add(safe_id)
                normalized.append(safe_id)

        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前扫描或标定任务结束后再批量删除")
        try:
            self._wait_bg_png()
            self._check_delete_locked(normalized)
            deleted: List[str] = []
            missing: List[str] = []
            for safe_id in normalized:
                scan_dir = os.path.join(self.scans_dir, safe_id)
                if not os.path.isdir(scan_dir):
                    missing.append(safe_id)
                    continue
                self._delete_scan_dir_locked(safe_id)
                deleted.append(safe_id)
            return {"ok": True, "deleted": deleted, "missing": missing, "deleted_count": len(deleted)}
        finally:
            self._op_lock.release()

    def fuse_scans(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Auto-register (FPFH + RANSAC + Point-to-Plane ICP) and voxel-fuse K >= 2 scans into a new scan."""
        scan_ids = params.get("scan_ids")
        if not isinstance(scan_ids, list) or len(scan_ids) < 2:
            raise ValueError("多视角融合至少需要勾选 2 组扫描记录")
        seen = set()
        normalized: List[str] = []
        for raw_id in scan_ids:
            sid = str(raw_id or "")
            safe_id = os.path.basename(sid)
            if not safe_id or safe_id != sid or not safe_id.startswith("scan_"):
                raise ValueError(f"非法的扫描记录名称: {sid}")
            if safe_id not in seen:
                seen.add(safe_id)
                normalized.append(safe_id)
        if len(normalized) < 2:
            raise ValueError("请至少选择 2 组不同的扫描记录进行融合")

        ref_scan_id_raw = str(params.get("ref_scan_id") or "").strip()
        ref_scan_id = ref_scan_id_raw if ref_scan_id_raw else None
        if ref_scan_id is not None and ref_scan_id not in normalized:
            raise ValueError(f"指定的基准视角 {ref_scan_id} 不在选中的融合列表内")

        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，请等待当前任务完成后再执行多视角融合")
        try:
            self._wait_bg_png()
            loaded: List[Tuple[str, np.ndarray, np.ndarray]] = []
            total_pairs = 0
            for safe_id in normalized:
                _, scan_dir = self._resolve_scan_dir(safe_id)
                ply_path = os.path.join(scan_dir, "pointcloud.ply")
                if getattr(self,"v2",False):
                    with open(os.path.join(scan_dir,"reconstruct_summary.json"),encoding="utf-8") as sf:
                        summary = json.load(sf)
                        if summary.get("save_mode") == "compact":
                            raise ValueError(f"{safe_id} 为精简模式，未保留融合所需的测量点云")
                        from stability_v2 import quality_gate
                        gate=quality_gate(summary)
                    if not gate.get("allow_fusion"):
                        raise ValueError(f"{safe_id} 未通过质量检查，禁止融合")
                    ply_path=os.path.join(scan_dir,"measured.ply")
                if not os.path.exists(ply_path):
                    raise FileNotFoundError(f"扫描 {safe_id} 尚未生成测量点云")
                xyz, _, inten = _read_ply_vertices(ply_path)
                loaded.append((safe_id, xyz, inten))
                n_left = len(glob.glob(os.path.join(scan_dir, "left", "*.png")))
                if n_left == 0:
                    sum_p = os.path.join(scan_dir, "reconstruct_summary.json")
                    if os.path.exists(sum_p):
                        try:
                            with open(sum_p, "r", encoding="utf-8") as sf:
                                sdata = json.load(sf)
                            n_left = int(sdata.get("frames_processed") or 0)
                        except Exception:
                            n_left = 0
                total_pairs += n_left

            fusion_voxel_mm = float(params.get("fusion_voxel_mm", 2.0))
            fusion_voxel_m = 0.0 if fusion_voxel_mm <= 0.0 else max(0.0005, fusion_voxel_mm / 1000.0)
            feat_mm = float(params.get("feature_voxel_mm", 0.0))
            icp_mm = float(params.get("icp_voxel_mm", 0.0))
            min_fit = max(0.0, min(0.90, float(params.get("min_fitness", 0.10))))
            pre_ror = bool(params.get("pre_ror", True))

            fused_xyz, fused_int, report = register_and_fuse_scans(
                loaded,
                ref_id=ref_scan_id,
                feature_voxel_m=0.0 if feat_mm <= 0 else feat_mm / 1000.0,
                icp_voxel_m=0.0 if icp_mm <= 0 else icp_mm / 1000.0,
                fusion_voxel_m=fusion_voxel_m,
                min_fitness=min_fit,
                pre_ror=pre_ror,
                ror_radius_m=max(0.004, float(params.get("ror_radius_mm", 18.0)) / 1000.0),
                ror_min_neighbors=max(1, int(params.get("ror_min_neighbors", 4))),
            )

            if getattr(self,"v2",False) and (report["min_fitness"]<0.30 or report["mean_rmse_mm"]>8.0):
                raise ValueError("配准重叠度低于 0.30 或内点平均 RMSE 大于 8 mm，停止发布")
            base_id = time.strftime("scan_%Y%m%d_%H%M%S") + "_fused"
            fused_id = base_id
            suffix = 2
            while os.path.exists(os.path.join(self.scans_dir, fused_id)):
                fused_id = f"{base_id}_{suffix}"
                suffix += 1
            fused_dir = os.path.join(self.scans_dir, fused_id)
            os.makedirs(fused_dir, exist_ok=True)
            ply_out = os.path.join(fused_dir, "pointcloud.ply")
            write_ply_xyzrgb(ply_out, fused_xyz, fused_int)

            z_range = (
                [round(float(fused_xyz[:, 2].min()), 4), round(float(fused_xyz[:, 2].max()), 4)]
                if len(fused_xyz) > 0
                else [0.0, 0.0]
            )
            summary = {
                "scan_id": fused_id,
                "fused": True,
                "source_scans": normalized,
                "ref_scan_id": report["ref_scan_id"],
                "frames_processed": total_pairs,
                "final_points": int(len(fused_xyz)),
                "z_range_m": z_range,
                "elapsed_s": report["elapsed_s"],
                "fusion": report,
            }
            with open(os.path.join(fused_dir, "reconstruct_summary.json"), "w", encoding="utf-8") as sf:
                json.dump(summary, sf, indent=2, ensure_ascii=False)
            return {
                "ok": True,
                "scan_id": fused_id,
                "report": report,
                "summary": summary,
            }
        finally:
            self._op_lock.release()

    def list_scans(self) -> List[Dict[str, Any]]:
        """List saved scan sessions sorted newest first."""
        items: List[Dict[str, Any]] = []
        for path in sorted(glob.glob(os.path.join(self.scans_dir, "scan_*")), reverse=True):
            if not os.path.isdir(path):
                continue
            sid = os.path.basename(path)
            ply_path = os.path.join(path, "pointcloud.ply")
            sum_path = os.path.join(path, "reconstruct_summary.json")
            summary = None
            if os.path.exists(sum_path):
                try:
                    with open(sum_path, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                except Exception:
                    pass
            n_left = len(glob.glob(os.path.join(path, "left", "*.png")))
            summary_pairs = 0
            if isinstance(summary, dict):
                integ = summary.get("integrity")
                if isinstance(integ, dict) and integ.get("pairs_saved"):
                    summary_pairs = int(integ["pairs_saved"])
                elif summary.get("frames_processed"):
                    summary_pairs = int(summary["frames_processed"])
            items.append(
                {
                    "scan_id": sid,
                    "pairs": max(n_left, summary_pairs),
                    "has_ply": os.path.exists(ply_path),
                    "has_raw_backup": os.path.exists(os.path.join(path, "pointcloud_raw.ply")),
                    "has_mesh": os.path.exists(os.path.join(path, "surface_mesh.ply")),
                    "ply_bytes": os.path.getsize(ply_path) if os.path.exists(ply_path) else 0,
                    "summary": summary,
                }
            )
        return items

    def get_downsampled_cloud(
        self,
        scan_id: str,
        *,
        max_points: int = 200000,
        voxel_m: float = 0.0,
    ) -> Dict[str, Any]:
        """Load PLY, downsample for smooth WebGL display, and return compact base64 buffers."""
        scan_dir = os.path.join(self.scans_dir, os.path.basename(scan_id))
        ply_path = os.path.join(scan_dir, "pointcloud.ply")
        if not os.path.exists(ply_path):
            raise FileNotFoundError("该扫描尚未生成 pointcloud.ply")

        xyz, rgb, inten = _read_ply_vertices(ply_path)
        raw_count = int(len(xyz))
        if raw_count == 0:
            return {"raw_points": 0, "shown_points": 0, "center": [0, 0, 2.0], "radius": 1.0, "xyz_b64": "", "rgb_b64": ""}

        if voxel_m > 0:
            xyz, inten = voxel_downsample(xyz, inten, voxel_m)
            rgb = z_to_turbo_rgb(xyz[:, 2])

        if len(xyz) > max_points:
            idx = np.linspace(0, len(xyz) - 1, max_points, dtype=np.int64)
            xyz = xyz[idx]
            rgb = rgb[idx]

        center = np.mean(xyz, axis=0)
        radius = float(np.percentile(np.linalg.norm(xyz - center, axis=1), 98)) or 1.0

        extra_meta: Dict[str, Any] = {}
        sum_path = os.path.join(scan_dir, "reconstruct_summary.json")
        if os.path.exists(sum_path):
            try:
                with open(sum_path, "r", encoding="utf-8") as sf:
                    sm = json.load(sf)
                for k in ("epipolar_dy_full_px", "measured_epipolar_dy_px", "epipolar_dy_verified", "epipolar_auto_realigned", "epipolar_diagnostics", "hole_verification"):
                    if k in sm:
                        extra_meta[k] = sm[k]
                cfg=sm.get("extract_config",{})
                if "subpixel_method" in cfg:
                    extra_meta["profile_summary"]=dict(method=cfg["subpixel_method"],
                        quality_matching=cfg.get("quality_matching",False),
                        sensor=sm.get("sensor_saturation"),features=sm.get("features"))
            except Exception:
                pass

        return {
            "scan_id": os.path.basename(scan_id),
            "raw_points": raw_count,
            "shown_points": int(len(xyz)),
            "has_raw_backup": os.path.exists(os.path.join(scan_dir, "pointcloud_raw.ply")),
            "has_mesh": os.path.exists(os.path.join(scan_dir, "surface_mesh.ply")),
            "z_min_m": round(float(xyz[:, 2].min()), 4),
            "z_max_m": round(float(xyz[:, 2].max()), 4),
            "center": [round(float(v), 4) for v in center],
            "radius": round(radius, 4),
            "xyz_b64": base64.b64encode(np.ascontiguousarray(xyz, dtype="<f4").tobytes()).decode("ascii"),
            "rgb_b64": base64.b64encode(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).decode("ascii"),
            **extra_meta,
        }


def create_app(service: ScannerWebService) -> Flask:
    static_dir = os.path.join(BASE_DIR, "static")
    app = Flask(__name__, static_folder=static_dir)

    @app.route("/")
    def index():
        return send_from_directory(static_dir, "v2.html" if getattr(service,"v2",False) else "index.html")

    @app.route("/calib")
    def calib_page():
        return send_from_directory(static_dir, "calib.html")

    @app.route("/api/calib/state", methods=["GET"])
    def api_calib_state():
        since_frame = request.args.get("since_frame", default=None, type=int)
        state = service.calib.get_state(since_frame=since_frame)
        state["ok"] = True
        state["laser_on"] = bool(service.get_laser_state().get("on", False))
        return jsonify(state)

    @app.route("/api/calib/start", methods=["POST"])
    def api_calib_start():
        try:
            body = request.get_json(silent=True) or {}
            state = service.calib.start(body)
            state["ok"] = True
            return jsonify(state)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/calib/stop", methods=["POST"])
    def api_calib_stop():
        try:
            state = service.calib.stop()
            state["ok"] = True
            return jsonify(state)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/api/calib/params", methods=["POST"])
    def api_calib_params():
        try:
            body = request.get_json(silent=True) or {}
            state = service.calib.update_params(body)
            state["ok"] = True
            return jsonify(state)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/calib/action", methods=["POST"])
    def api_calib_action():
        try:
            body = request.get_json(silent=True) or {}
            action = str(body.get("action", "")).strip()
            if not action:
                return jsonify({"ok": False, "error": "缺少参数 action"}), 400
            state = service.calib.perform_action(action)
            state["ok"] = True
            return jsonify(state)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/status", methods=["GET"])
    def api_status():
        return jsonify(service.get_status())

    @app.route("/api/motor/status", methods=["GET"])
    def api_motor_status():
        return jsonify(service.poll_motor())

    @app.route("/api/motor/stop", methods=["POST"])
    def api_motor_stop():
        return jsonify(service.emergency_stop())

    @app.route("/api/limits", methods=["GET"])
    def api_limits():
        return jsonify({"ok": True, "limits": service.get_limits()})

    @app.route("/api/limits/mark", methods=["POST"])
    def api_limits_mark():
        try:
            body = request.get_json(silent=True) or {}
            limits = service.mark_limit(str(body.get("side", "")))
            return jsonify({"ok": True, "limits": limits})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/limits/clear", methods=["POST"])
    def api_limits_clear():
        try:
            return jsonify({"ok": True, "limits": service.clear_limits()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/laser", methods=["GET", "POST"])
    def api_laser():
        if request.method == "GET":
            return jsonify(service.get_laser_state())
        try:
            body = request.get_json(silent=True) or {}
            action = str(body.get("action", "")).lower()
            if action == "toggle":
                target = not bool(service.get_laser_state().get("on", False))
            elif "on" in body:
                raw_on = body["on"]
                target = raw_on if isinstance(raw_on, bool) else (
                    bool(raw_on) if isinstance(raw_on, (int, float))
                    else str(raw_on).strip().lower() in ("1", "true", "on", "yes")
                )
            else:
                return jsonify({"ok": False, "error": "缺少参数 on (true/false) 或 action=toggle"}), 400
            return jsonify(service.set_laser_state(target))
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/api/preview", methods=["POST"])
    def api_preview():
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.capture_preview(body))
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/scan/start", methods=["POST"])
    def api_scan_start():
        try:
            body = request.get_json(silent=True) or {}
            sid = service.start_scan(body)
            return jsonify({"ok": True, "scan_id": sid})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/scans", methods=["GET"])
    def api_scans():
        return jsonify({"ok": True, "scans": service.list_scans()})

    @app.route("/api/scans/<scan_id>", methods=["DELETE"])
    def api_delete_scan(scan_id: str):
        try:
            return jsonify(service.delete_scan(scan_id))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/scans/batch_delete", methods=["POST"])
    def api_batch_delete_scans():
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.delete_scans_batch(body.get("scan_ids")))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409

    @app.route("/api/scans/fuse", methods=["POST"])
    def api_fuse_scans():
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.fuse_scans(body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/reconstruct", methods=["POST"])
    def api_reconstruct(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify({"ok": True, "summary": service.reconstruct_existing(scan_id, body)})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/fit_plane", methods=["POST"])
    def api_fit_plane(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.fit_scan_plane(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/fit_circle", methods=["POST"])
    def api_fit_circle(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.fit_scan_circle(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/verify_holes", methods=["POST"])
    def api_verify_holes(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.verify_scan_holes(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/postprocess", methods=["POST"])
    def api_postprocess(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.postprocess_scan(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/restore_raw", methods=["POST"])
    def api_restore_raw(scan_id: str):
        try:
            return jsonify(service.restore_scan_raw(scan_id))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/upsample", methods=["POST"])
    def api_upsample_scan(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.upsample_scan(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/reconstruct_mesh", methods=["POST"])
    def api_reconstruct_mesh(scan_id: str):
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(service.reconstruct_mesh_scan(scan_id, body))
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), (409 if "忙" in str(exc) else 400)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/mesh", methods=["GET"])
    def api_get_mesh(scan_id: str):
        try:
            return jsonify({"ok": True, **service.get_mesh_preview(scan_id)})
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/mesh/export", methods=["GET"])
    def api_export_mesh(scan_id: str):
        try:
            fmt = str(request.args.get("fmt", "stl")).strip().lower()
            unit = request.args.get("unit")
            exp = service.export_mesh(scan_id, fmt=fmt, unit=unit)
            if "path" in exp:
                return send_file(exp["path"], as_attachment=True, download_name=exp["download_name"])
            return send_file(
                io.BytesIO(exp["bytes"]),
                as_attachment=True,
                download_name=exp["download_name"],
                mimetype=exp["mimetype"],
            )
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/scans/<scan_id>/cloud", methods=["GET"])
    def api_cloud(scan_id: str):
        try:
            max_pts = int(request.args.get("max_points", 200000))
            voxel_m = float(request.args.get("voxel_m", 0.0))
            return jsonify({"ok": True, **service.get_downsampled_cloud(scan_id, max_points=max_pts, voxel_m=voxel_m)})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404

    @app.route("/api/scans/live", methods=["GET"])
    def api_live_cloud():
        scan_id = str(request.args.get("scan_id", "")).strip()
        if not scan_id:
            status = service.get_status()
            scan_id = str(status.get("active_scan_id") or "")
        cursor = request.args.get("cursor", default=0, type=int) or 0
        gen = request.args.get("gen", default=-1, type=int)
        if gen is None:
            gen = -1
        return jsonify({"ok": True, **service.get_live_cloud(scan_id, cursor=cursor, gen=gen)})

    @app.route("/api/scans/<scan_id>/ply", methods=["GET"])
    def api_download_ply(scan_id: str):
        ply_path = os.path.join(service.scans_dir, os.path.basename(scan_id), "pointcloud.ply")
        if not os.path.exists(ply_path):
            return jsonify({"ok": False, "error": "PLY 文件不存在"}), 404
        return send_file(ply_path, as_attachment=True, download_name=f"{os.path.basename(scan_id)}.ply")

    return app


def main() -> int:
    p = argparse.ArgumentParser(description="NanoPi-R6C 双目线激光扫描 Web 服务")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--scans-dir", default=DEFAULT_SCANS_DIR)
    p.add_argument("--calib", default=DEFAULT_CALIB)
    p.add_argument("--dm-repo", default=DEFAULT_DM_REPO)
    args = p.parse_args()

    svc = ScannerWebService(args.scans_dir, args.calib, args.dm_repo)
    app = create_app(svc)
    print(f"Stereo laser scanner Web UI listening on http://{args.host}:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port, threads=6)
    return 0


if __name__ == "__main__":
    raise SystemExit("V2 请使用 web_v2.py 启动管理端")
