"""Unit tests for safe motor limits persistence, sweep bounds, and one-way trajectories."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scanner import (
    OneWayMitServoPath,
    _OneWaySetpointPath,
    build_sweep_motion,
    load_motor_limits,
    resolve_sweep_bounds,
    save_motor_limits,
    use_native_motor_backend,
)


class _FakeTelemetry:
    def __init__(self, pos: float, vel: float = 0.0) -> None:
        self.pos = pos
        self.unwrapped_pos = pos
        self.vel = vel


class TestScannerLimitsAndTrajectories(unittest.TestCase):
    def test_limits_persistence_and_corruption_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "motor_limits.json"
            empty = load_motor_limits(str(p))
            self.assertFalse(empty["ready"])
            self.assertIsNone(empty["left_deg"])

            p.write_text("{corrupt json", encoding="utf-8")
            self.assertFalse(load_motor_limits(str(p))["ready"])

            saved = save_motor_limits(-0.8, -0.4, str(p))
            self.assertTrue(saved["ready"])
            self.assertAlmostEqual(saved["min_rad"], -0.8, places=5)
            self.assertAlmostEqual(saved["max_rad"], -0.4, places=5)
            reloaded = load_motor_limits(str(p))
            self.assertEqual(reloaded["span_deg"], saved["span_deg"])

    def test_resolve_sweep_bounds_clamping_and_guards(self) -> None:
        limits = save_motor_limits.__wrapped__ if hasattr(save_motor_limits, "__wrapped__") else None
        del limits
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "limits.json")
            lim = save_motor_limits(math.radians(-45.0), math.radians(-20.0), p)

            # Limits mode uses exact recorded bounds
            lr, rr, cr, guard = resolve_sweep_bounds(math.radians(-30.0), -15, 15, "limits", lim)
            self.assertAlmostEqual(lr, math.radians(-45.0), places=5)
            self.assertAlmostEqual(rr, math.radians(-20.0), places=5)
            self.assertAlmostEqual(cr, math.radians(-32.5), places=5)
            self.assertEqual(guard, (lim["min_rad"], lim["max_rad"]))

            # Current mode clamps inside saved limits
            lr2, rr2, _, _ = resolve_sweep_bounds(math.radians(-30.0), -40.0, 40.0, "current", lim)
            self.assertAlmostEqual(lr2, lim["min_rad"], places=5)
            self.assertAlmostEqual(rr2, lim["max_rad"], places=5)

            # Reject starting outside safe bounds
            with self.assertRaises(RuntimeError):
                resolve_sweep_bounds(math.radians(-5.0), -5.0, 5.0, "current", lim)

    def test_one_way_mit_servo_path_rewind_then_left_to_right(self) -> None:
        left_r = math.radians(-47.0)
        right_r = math.radians(-25.0)
        ctrl, path, _, period = build_sweep_motion(
            "MIT_SERVO", left_r, right_r, 1, 0.05, 0.15, one_way=True, native_cpp=False
        )
        self.assertEqual(ctrl, "MIT_SERVO")
        self.assertIsInstance(path, OneWayMitServoPath)
        self.assertEqual(period, 0.005)

        cur_p = right_r  # Start at right limit (e.g. immediately after prior scan)
        t = 0.0
        inactive_p, active_p = [], []
        for _ in range(8000):
            out = path(t, _FakeTelemetry(cur_p), 12.5)
            if out is None:
                break
            cur_p, _ = out
            (active_p if path.scanning_active else inactive_p).append(cur_p)
            t += period

        self.assertGreater(len(inactive_p), 20)
        self.assertGreater(len(active_p), 50)
        # Rewind must not trigger cameras; active scan must be monotonic left -> right
        self.assertLess(abs(active_p[0] - left_r), 0.01)
        self.assertLess(abs(active_p[-1] - right_r), 0.01)
        self.assertTrue(all(b >= a - 1e-7 for a, b in zip(active_p, active_p[1:])))
        self.assertLess(abs(cur_p - right_r), 0.005)

    def test_one_way_pos_vel_and_vel_paths(self) -> None:
        left_r, right_r = -0.5, 0.5
        for mode in ("POS_VEL", "VEL"):
            ctrl, path, _, _ = build_sweep_motion(mode, left_r, right_r, 1, 0.2, 0.05, one_way=True)
            self.assertEqual(ctrl, mode)
            self.assertIsInstance(path, _OneWaySetpointPath)
            # Approach stage (pos far from left_r): scanning_active stays False
            out0 = path(0.0, _FakeTelemetry(right_r, vel=0.0), 12.5)
            self.assertIsNotNone(out0)
            self.assertFalse(path.scanning_active)
            # Settle at left_r -> transitions cleanly to stage 1
            path(0.2, _FakeTelemetry(left_r, vel=0.0), 12.5)
            path(0.3, _FakeTelemetry(left_r, vel=0.0), 12.5)
            self.assertEqual(path.stage, 1)
            self.assertTrue(path.scanning_active)
            # Settle at right_r -> finishes with None
            path(1.0, _FakeTelemetry(right_r, vel=0.0), 12.5)
            end = path(1.2, _FakeTelemetry(right_r, vel=0.0), 12.5)
            self.assertIsNone(end)

    def test_native_backend_selection_and_400hz_period(self) -> None:
        left_r = math.radians(-47.0)
        right_r = math.radians(-25.0)
        _, _, _, cpp_period = build_sweep_motion(
            "MIT_SERVO", left_r, right_r, 1, 0.025, 0.15, one_way=True, native_cpp=True
        )
        self.assertEqual(cpp_period, 0.001)

        with mock.patch.dict(os.environ, {"STEREO_MOTOR_BACKEND": "python"}, clear=False):
            self.assertFalse(use_native_motor_backend())
        with mock.patch.dict(os.environ, {"STEREO_MOTOR_BACKEND": "cpp"}, clear=False):
            self.assertTrue(use_native_motor_backend())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STEREO_MOTOR_BACKEND", None)
            with mock.patch("scanner.os.path.isfile", return_value=True):
                self.assertTrue(use_native_motor_backend())
            with mock.patch("scanner.os.path.isfile", return_value=False):
                self.assertFalse(use_native_motor_backend())


if __name__ == "__main__":
    unittest.main()
