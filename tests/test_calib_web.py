"""Unit tests for CalibWebSession and /api/calib/* Web endpoints using synthetic ChArUco stereo pairs."""
from __future__ import annotations

import base64
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from typing import List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calib_engine import CharucoSpec, create_charuco_detector
from calib_web import CalibWebSession, compute_auto_balance
from config import CameraConfig
from gige_camera import CapturedFrame
from web_app import ScannerWebService, create_app


def _make_synthetic_stereo_sequence(
    spec: CharucoSpec,
    width: int = 800,
    height: int = 600,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate 14 geometrically consistent synthetic ChArUco stereo pairs spanning the 3x3 FOV."""
    board, _ = create_charuco_detector(spec)
    tex = board.generateImage((560, 408), marginSize=16)
    th, tw = tex.shape[:2]
    src_quad = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)

    bw = spec.squares_x * spec.square_length_m
    bh = spec.squares_y * spec.square_length_m
    obj_quad = np.array(
        [
            [-bw / 2, -bh / 2, 0.0],
            [bw / 2, -bh / 2, 0.0],
            [bw / 2, bh / 2, 0.0],
            [-bw / 2, bh / 2, 0.0],
        ],
        dtype=np.float32,
    )
    K = np.array([[900.0, 0.0, width / 2.0], [0.0, 900.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    baseline = 0.06  # 60 mm stereo shift

    poses = [
        (-0.12, -0.09, 0.58, 0.15, -0.10, 0.04),
        (0.00, -0.09, 0.58, -0.15, 0.12, -0.03),
        (0.12, -0.09, 0.60, 0.12, 0.18, 0.05),
        (-0.12, 0.00, 0.60, -0.18, -0.14, -0.04),
        (0.00, 0.00, 0.56, 0.05, 0.05, 0.02),
        (0.12, 0.00, 0.62, -0.12, 0.16, 0.06),
        (-0.12, 0.09, 0.59, 0.18, 0.12, -0.05),
        (0.00, 0.09, 0.60, -0.14, -0.16, 0.03),
        (0.12, 0.09, 0.61, 0.16, -0.12, -0.04),
        (-0.06, -0.05, 0.72, 0.22, -0.10, 0.08),
        (0.07, -0.05, 0.70, -0.20, 0.15, -0.08),
        (-0.07, 0.05, 0.52, 0.14, 0.20, 0.06),
        (0.06, 0.05, 0.53, -0.16, -0.20, -0.06),
        (0.00, 0.00, 0.68, 0.24, 0.00, 0.10),
    ]
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for tx, ty, tz, rx, ry, rz in poses:
        rvec = np.array([[rx], [ry], [rz]], dtype=np.float64)
        t_l = np.array([[tx], [ty], [tz]], dtype=np.float64)
        t_r = np.array([[tx - baseline], [ty], [tz]], dtype=np.float64)
        proj_l, _ = cv2.projectPoints(obj_quad, rvec, t_l, K, dist)
        proj_r, _ = cv2.projectPoints(obj_quad, rvec, t_r, K, dist)
        hl = cv2.getPerspectiveTransform(src_quad, proj_l.reshape(4, 2).astype(np.float32))
        hr = cv2.getPerspectiveTransform(src_quad, proj_r.reshape(4, 2).astype(np.float32))
        img_l = cv2.warpPerspective(tex, hl, (width, height), borderValue=225)
        img_r = cv2.warpPerspective(tex, hr, (width, height), borderValue=225)
        out.append((img_l, img_r))
    return out


class _FakeLaser:
    def __init__(self) -> None:
        self.on = False

    def is_on(self) -> bool:
        return self.on

    def set_state(self, on: bool) -> bool:
        self.on = bool(on)
        return self.on

    def status(self) -> dict:
        return {"ok": True, "gpio_num": 129, "on": self.on, "voltage": "3.3V" if self.on else "0V"}


class _FakeCam:
    def __init__(self, exp: int, gain: float) -> None:
        self.exposure_history: List[int] = []
        self.gain_history: List[float] = []
        self.cur_exp = exp
        self.cur_gain = gain

    def set_exposure_us(self, exposure_us: int) -> int:
        clamped = max(45, min(1_000_000, int(exposure_us)))
        self.cur_exp = clamped
        self.exposure_history.append(clamped)
        return clamped

    def set_gain_db(self, gain_db: float) -> float:
        clamped = round(max(0.0, min(12.7, float(gain_db))), 1)
        self.cur_gain = clamped
        self.gain_history.append(clamped)
        return clamped


class _FakeTrigger:
    def __init__(self) -> None:
        self.pulses = 0
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def pulse(self) -> None:
        self.pulses += 1

    def close(self) -> None:
        self.closed = True


class _FakeRig:
    def __init__(self, cfg: CameraConfig, sequence: List[Tuple[np.ndarray, np.ndarray]], repeats_per_pose: int = 3) -> None:
        self.cfg = cfg
        self.left = _FakeCam(cfg.exposure_us, cfg.gain_db)
        self.right = _FakeCam(cfg.exposure_us, cfg.gain_db)
        self._seq = sequence
        self._repeats = repeats_per_pose
        self._idx = 0
        self.opened = False
        self.closed = False

    def open_and_start(self) -> None:
        self.opened = True

    def reset_sync_state(self) -> None:
        pass

    def get_pair(self, timeout_s: float = 1.0) -> Tuple[CapturedFrame, CapturedFrame]:
        pose_idx = min(len(self._seq) - 1, self._idx // self._repeats)
        self._idx += 1
        img_l, img_r = self._seq[pose_idx]
        now_ns = time.monotonic_ns()
        h, w = img_l.shape[:2]
        lf = CapturedFrame("left", self._idx, now_ns, time.monotonic(), w, h, img_l.copy(), 100, 100, True)
        rf = CapturedFrame("right", self._idx, now_ns, time.monotonic(), w, h, img_r.copy(), 100, 100, True)
        return lf, rf

    def close(self) -> None:
        self.closed = True


class TestCalibWebApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = CharucoSpec()
        cls.sequence = _make_synthetic_stereo_sequence(cls.spec)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.scans_dir = self.td / "scans"
        self.calib_path = self.td / "stereo_calib.npz"
        self.out_root = self.td / "calib_result"
        self.created_rigs: List[_FakeRig] = []
        self.created_trigs: List[_FakeTrigger] = []
        self.applied_calls = 0

        def make_rig(cfg: CameraConfig) -> _FakeRig:
            rig = _FakeRig(cfg, self.sequence, repeats_per_pose=3)
            self.created_rigs.append(rig)
            return rig

        def make_trig() -> _FakeTrigger:
            trig = _FakeTrigger()
            self.created_trigs.append(trig)
            return trig

        self.svc = ScannerWebService(
            scans_dir=str(self.scans_dir),
            calib_path=str(self.calib_path),
            dm_repo=str(self.td / "no_dm"),
            limits_path=str(self.td / "limits.json"),
            laser_ttl=_FakeLaser(),
            calib_out_dir=str(self.out_root),
        )
        self.op_lock = self.svc._op_lock
        self.calib_session = CalibWebSession(
            op_lock=self.svc._op_lock,
            calib_target_path=str(self.calib_path),
            calib_out_root=str(self.out_root),
            on_applied=self._on_applied,
            rig_factory=make_rig,
            trigger_factory=make_trig,
            spec=self.spec,
            rotate_left="none",
            rotate_right="none",
            inactivity_timeout_s=30.0,
        )
        # Keep fast cadence for deterministic tests
        self.calib_session._cooldown_s = 0.0
        self.svc.calib = self.calib_session
        self.client = create_app(self.svc).test_client()

    def _on_applied(self) -> None:
        self.applied_calls += 1
        self.svc.invalidate_calib_cache()

    def tearDown(self) -> None:
        self.calib_session.stop()
        self._tmp.cleanup()

    def test_auto_balance_helper(self) -> None:
        exp, gl, gr = compute_auto_balance(59.0, 29.5, 15000, 0.0, 0.0)
        self.assertGreater(exp, 20000)
        self.assertEqual(gl, 0.0)
        self.assertGreater(gr, 4.0)

        # Very dark scene (~mean 1.4/2.3) should push exposure up to max_auto_exp_us (200ms) + gain
        exp_d, gl_d, gr_d = compute_auto_balance(1.4, 2.3, 15000, 0.0, 0.0)
        self.assertEqual(exp_d, 200000)
        self.assertGreater(gl_d, 10.0)
        self.assertGreater(gr_d, 8.0)

        r_high = self.client.post("/api/calib/params", json={"exposure_us": 500000})
        self.assertEqual(r_high.status_code, 200)
        self.assertEqual(r_high.get_json()["exposure_us"], 500000)

    def test_end_to_end_calib_params_capture_compute_and_apply(self) -> None:
        r_start = self.client.post("/api/calib/start", json={"exposure_us": 12000})
        self.assertEqual(r_start.status_code, 200)

        # Shared op_lock prevents scan/laser interference during calibration
        r_laser_busy = self.client.post("/api/laser", json={"on": True})
        self.assertEqual(r_laser_busy.status_code, 409)

        # Live camera parameter controls + auto_balance
        r_p1 = self.client.post("/api/calib/params", json={"exposure_us": 20000, "gain_db_left": 2.5, "link_gain": False, "gain_db_right": 4.0})
        self.assertEqual(r_p1.status_code, 200)
        p1 = r_p1.get_json()
        self.assertEqual(p1["exposure_us"], 20000)
        self.assertEqual(p1["gain_db_left"], 2.5)
        self.assertEqual(p1["gain_db_right"], 4.0)

        # Wait for synthetic ChArUco sequence to collect >= 10 diverse pairs
        deadline = time.monotonic() + 12.0
        st = None
        while time.monotonic() < deadline:
            st = self.client.get("/api/calib/state").get_json()
            if st["count"] >= 10:
                break
            time.sleep(0.08)
        self.assertIsNotNone(st)
        self.assertGreaterEqual(st["count"], 10)
        self.assertGreater(st["frame_seq"], 0)
        self.assertIsNotNone(st["preview_b64"])
        self.assertGreater(len(base64.b64decode(st["preview_b64"])), 1000)

        # Trigger auto_balance using live telemetry
        r_bal = self.client.post("/api/calib/params", json={"op": "auto_balance"})
        self.assertEqual(r_bal.status_code, 200)

        # Undo decreases sample count, manual capture increments back
        cnt_before = st["count"]
        r_undo = self.client.post("/api/calib/action", json={"action": "undo"})
        self.assertEqual(r_undo.status_code, 200)
        self.assertEqual(r_undo.get_json()["count"], cnt_before - 1)

        r_cap = self.client.post("/api/calib/action", json={"action": "capture"})
        self.assertEqual(r_cap.status_code, 200)
        deadline_cap = time.monotonic() + 3.0
        while time.monotonic() < deadline_cap:
            st = self.client.get("/api/calib/state").get_json()
            if st["count"] >= cnt_before:
                break
            time.sleep(0.06)
        self.assertGreaterEqual(st["count"], cnt_before)

        # Compute calibration (automatically stops camera rig and computes intrinsics + extrinsics)
        r_comp = self.client.post("/api/calib/action", json={"action": "compute"})
        self.assertEqual(r_comp.status_code, 200)
        deadline_comp = time.monotonic() + 15.0
        res_state = None
        while time.monotonic() < deadline_comp:
            res_state = self.client.get("/api/calib/state").get_json()
            if not res_state["computing"] and res_state.get("result") is not None:
                break
            time.sleep(0.1)
        self.assertIsNotNone(res_state)
        self.assertFalse(res_state["computing"])
        self.assertFalse(res_state["running"])
        result = res_state["result"]
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["pairs_used"], 10)
        self.assertLess(result["rms_stereo_px"], 2.0)
        self.assertGreater(result["baseline_mm"], 30.0)
        self.assertIsNotNone(result["rectified_b64"])

        # Apply calibration target + verify ScannerWebService becomes calib_ready and releases lock
        r_app = self.client.post("/api/calib/action", json={"action": "apply"})
        self.assertEqual(r_app.status_code, 200)
        self.assertTrue(r_app.get_json()["result"]["applied"])
        self.assertEqual(self.applied_calls, 1)
        self.assertTrue(self.calib_path.exists())
        self.assertTrue((self.td / "stereo_calib.json").exists())

        svc_status = self.client.get("/api/status").get_json()
        self.assertTrue(svc_status["calib_ready"])
        self.assertFalse(svc_status["calib_active"])
        self.assertEqual(self.client.post("/api/laser", json={"on": False}).status_code, 200)
        self.assertTrue(self.created_rigs[0].closed)
        self.assertTrue(self.created_trigs[0].closed)

    def test_inactivity_timeout_releases_cameras(self) -> None:
        self.calib_session.inactivity_timeout_s = 0.25
        r_start = self.client.post("/api/calib/start", json={})
        self.assertEqual(r_start.status_code, 200)
        time.sleep(0.55)
        self.assertFalse(self.calib_session.is_active())
        self.assertFalse(self.op_lock.locked())
        self.assertTrue(self.created_rigs[0].closed)


if __name__ == "__main__":
    unittest.main()
