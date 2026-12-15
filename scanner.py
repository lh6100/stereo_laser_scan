"""Integrated stereo laser-line scanner combining DM-J4310-2EC sweep, GPIO sync, and GigE capture."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import cv2

from config import ScanConfig
from gige_camera import DualCameraSyncRig
from reconstruct import LaserExtractConfig, StereoReconstructor
from trigger_gpio import GpioTrigger, LaserTtlController

DEFAULT_LIMITS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motor_limits.json")


def build_scan_integrity(
    saved_records: List[Dict[str, Any]],
    trig_count: int,
    sync_stats: Dict[str, Any],
    pair_errors: List[str],
) -> Dict[str, Any]:
    """Summarize dual-camera packet completeness, dropped frames, and resync counts."""
    l_comp = sum(1 for r in saved_records if r.get("left_complete"))
    r_comp = sum(1 for r in saved_records if r.get("right_complete"))
    resync_cnt = int(sync_stats.get("resync_count", 0))
    inc_cnt = int(sync_stats.get("left_incomplete", 0)) + int(sync_stats.get("right_incomplete", 0))
    stale_cnt = int(sync_stats.get("left_dropped_stale", 0)) + int(sync_stats.get("right_dropped_stale", 0))
    all_ok = (
        len(saved_records) > 0
        and len(saved_records) == int(trig_count)
        and l_comp == len(saved_records)
        and r_comp == len(saved_records)
        and not pair_errors
        and resync_cnt == 0
    )
    return {
        "ok": bool(all_ok),
        "triggers_fired": int(trig_count),
        "pairs_saved": len(saved_records),
        "left_complete": int(l_comp),
        "right_complete": int(r_comp),
        "incomplete_frames": int(inc_cnt),
        "dropped_stale": int(stale_cnt),
        "resync_count": int(resync_cnt),
        "pair_errors": len(pair_errors),
    }


def save_scan_pairs_png(
    session_dir: str,
    pairs: List[tuple[int, Any, Any]],
    *,
    max_workers: int = 4,
) -> None:
    """Batch-compress buffered stereo pairs to left/right PNGs after camera streaming ends."""
    if not pairs:
        return
    png_opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    left_dir = os.path.join(session_dir, "left")
    right_dir = os.path.join(session_dir, "right")
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    def _write_one(item: tuple[int, Any, Any]) -> None:
        idx, img_l, img_r = item
        cv2.imwrite(os.path.join(left_dir, f"{idx:04d}.png"), img_l, png_opts)
        cv2.imwrite(os.path.join(right_dir, f"{idx:04d}.png"), img_r, png_opts)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, os.cpu_count() or 2))) as pool:
        list(pool.map(_write_one, pairs))


def _format_limits_payload(left_rad: Optional[float], right_rad: Optional[float], updated_at: Optional[str] = None) -> Dict[str, Any]:
    ready = (
        left_rad is not None
        and right_rad is not None
        and abs(right_rad - left_rad) >= math.radians(3.0)
    )
    min_rad = min(left_rad, right_rad) if ready else None  # type: ignore[arg-type]
    max_rad = max(left_rad, right_rad) if ready else None  # type: ignore[arg-type]
    return {
        "left_rad": round(float(left_rad), 6) if left_rad is not None else None,
        "right_rad": round(float(right_rad), 6) if right_rad is not None else None,
        "left_deg": round(math.degrees(left_rad), 2) if left_rad is not None else None,
        "right_deg": round(math.degrees(right_rad), 2) if right_rad is not None else None,
        "min_rad": round(float(min_rad), 6) if min_rad is not None else None,
        "max_rad": round(float(max_rad), 6) if max_rad is not None else None,
        "min_deg": round(math.degrees(min_rad), 2) if min_rad is not None else None,
        "max_deg": round(math.degrees(max_rad), 2) if max_rad is not None else None,
        "span_deg": round(math.degrees(max_rad - min_rad), 2) if ready and min_rad is not None and max_rad is not None else None,
        "ready": ready,
        "updated_at": updated_at,
    }


def load_motor_limits(path: str = DEFAULT_LIMITS_PATH) -> Dict[str, Any]:
    """Load persisted safe motor sweep limits from disk (returns empty structure if absent)."""
    if not os.path.exists(path):
        return _format_limits_payload(None, None, None)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        lr = raw.get("left_rad")
        rr = raw.get("right_rad")
        left_rad = float(lr) if isinstance(lr, (int, float)) and math.isfinite(lr) else None
        right_rad = float(rr) if isinstance(rr, (int, float)) and math.isfinite(rr) else None
        return _format_limits_payload(left_rad, right_rad, raw.get("updated_at"))
    except Exception:
        return _format_limits_payload(None, None, None)


def save_motor_limits(
    left_rad: Optional[float],
    right_rad: Optional[float],
    path: str = DEFAULT_LIMITS_PATH,
) -> Dict[str, Any]:
    """Atomically persist left/right safe motor limits to JSON on disk."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = _format_limits_payload(left_rad, right_rad, ts)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)
    return payload


def resolve_sweep_bounds(
    initial_pos_rad: float,
    left_deg: float,
    right_deg: float,
    center_mode: str,
    saved_limits: Optional[Dict[str, Any]] = None,
) -> tuple[float, float, float, tuple[float, float]]:
    """Compute (left_rad, right_rad, center_rad, guard_limits) enforced against saved limits."""
    has_saved = bool(saved_limits and saved_limits.get("ready"))
    if center_mode == "limits":
        if not has_saved:
            raise RuntimeError("尚未记录完整的左右安全限位，请先手动摆动并记录左、右限位")
        assert saved_limits is not None
        left_rad = float(saved_limits["left_rad"])
        right_rad = float(saved_limits["right_rad"])
        center_rad = 0.5 * (left_rad + right_rad)
    else:
        center_rad = initial_pos_rad if center_mode == "current" else 0.0
        left_rad = center_rad + math.radians(left_deg)
        right_rad = center_rad + math.radians(right_deg)

    if has_saved:
        assert saved_limits is not None
        lim_min = float(saved_limits["min_rad"])
        lim_max = float(saved_limits["max_rad"])
        tol_start = math.radians(3.0)
        if initial_pos_rad < lim_min - tol_start or initial_pos_rad > lim_max + tol_start:
            raise RuntimeError(
                f"当前电机位置 {math.degrees(initial_pos_rad):.1f}° 超出安全限位 "
                f"[{saved_limits['min_deg']:.1f}°, {saved_limits['max_deg']:.1f}°]，请手动移回区间内再启动"
            )
        left_rad = max(lim_min, min(lim_max, left_rad))
        right_rad = max(lim_min, min(lim_max, right_rad))
        if abs(right_rad - left_rad) < math.radians(3.0):
            raise RuntimeError("被安全限位截断后摆扫跨度不足 3°，请检查限位或摆角参数")
        return left_rad, right_rad, center_rad, (lim_min, lim_max)

    margin = math.radians(6.0)
    return left_rad, right_rad, center_rad, (min(left_rad, right_rad) - margin, max(left_rad, right_rad) + margin)


def use_native_motor_backend() -> bool:
    """Use C++ real-time MIT_SERVO backend by default when libstereo_motor_native.so is built."""
    backend = os.environ.get("STEREO_MOTOR_BACKEND", "").strip().lower()
    if backend == "python":
        return False
    if backend == "cpp":
        return True
    return os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_motor_native.so"))


def _load_dm_modules(repo_dir: str):
    """Import SocketCanMotor, run_motion, and sweep paths from the existing Damiao repo."""
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from motion import LimitSweepPath, MitServoSweepPath, PosVelSweepPath  # type: ignore
    from motor_driver import SocketCanMotor, run_motion  # type: ignore

    if use_native_motor_backend():
        from motor_native import with_native_servo

        run_motion = with_native_servo(run_motion, OneWayMitServoPath)

    return SocketCanMotor, run_motion, MitServoSweepPath, PosVelSweepPath, LimitSweepPath


class OneWayMitServoPath:
    """Smooth C1 trajectory: pre-position cleanly to left start, then sweep once left -> right."""

    def __init__(
        self,
        left_pos: float,
        right_pos: float,
        scan_speed: float,
        approach_speed: float,
        dwell_sec: float = 0.15,
    ) -> None:
        self.start_pos = float(left_pos)
        self.end_pos = float(right_pos)
        self.scan_speed = abs(float(scan_speed))
        self.approach_speed = max(self.scan_speed, abs(float(approach_speed)))
        self.dwell_sec = dwell_sec
        self.stage = 0  # 0=approach_left, 1=scan left->right
        self.phase = "approach_left"
        self.scanning_active = False
        self._p_des: Optional[float] = None
        self._vel: float = 0.0
        self._last_elapsed: float = 0.0
        self._dwell_until: Optional[float] = None

    def __call__(self, elapsed: float, telemetry, pmax: float) -> Optional[tuple[float, float]]:
        if self._p_des is None:
            self._p_des = float(telemetry.pos)
            self._last_elapsed = elapsed
            return (self._p_des, 0.0)

        dt = max(0.002, min(0.05, elapsed - self._last_elapsed))
        self._last_elapsed = elapsed

        if self._dwell_until is not None:
            self.scanning_active = False
            if elapsed < self._dwell_until:
                return (self._p_des, 0.0)
            self._dwell_until = None
            self.stage += 1
            if self.stage > 1:
                return None
            self.phase = "scanning"
            self.scanning_active = True

        target = self.start_pos if self.stage == 0 else self.end_pos
        spd = self.approach_speed if self.stage == 0 else self.scan_speed
        max_accel = max(1.8, spd * 2.5)
        error = target - self._p_des
        dist = abs(error)
        if dist <= 0.0015:
            self._p_des = target
            self._vel = 0.0
            self.scanning_active = False
            self._dwell_until = elapsed + (self.dwell_sec if self.stage == 0 else 0.10)
            return (self._p_des, 0.0)

        self.scanning_active = self.stage == 1
        brake_vel = math.sqrt(2.0 * max_accel * dist)
        desired_vel = math.copysign(min(spd, brake_vel), error)
        max_step = max_accel * dt
        dv = desired_vel - self._vel
        self._vel += math.copysign(max_step, dv) if abs(dv) > max_step else dv

        next_p = self._p_des + self._vel * dt
        if (error > 0 and next_p >= target) or (error < 0 and next_p <= target):
            self._p_des = target
            self._vel = 0.0
            self.scanning_active = False
            self._dwell_until = elapsed + (self.dwell_sec if self.stage == 0 else 0.10)
        else:
            self._p_des = next_p
        return (self._p_des, self._vel)


class _OneWaySetpointPath:
    """Two-stage left-start -> right-end trajectory for POS_VEL (pos+vel) or VEL (signed vel)."""

    tolerance = math.radians(1.5)
    stall_tolerance = math.radians(4.0)

    def __init__(
        self,
        left_pos: float,
        right_pos: float,
        scan_speed: float,
        approach_speed: float,
        vel_only: bool = False,
        dwell_sec: float = 0.15,
    ) -> None:
        self.targets = (float(left_pos), float(right_pos))
        self.speeds = (max(abs(scan_speed), abs(approach_speed)), abs(scan_speed))
        self.vel_only = vel_only
        self.dwell_sec = dwell_sec
        self.stage = 0
        self.phase = "approach_left"
        self.scanning_active = False
        self._segment_started = 0.0
        self._settled_since: Optional[float] = None
        self._stalled_since: Optional[float] = None

    def __call__(self, elapsed: float, telemetry, pmax: float):
        target = self.targets[self.stage]
        spd = self.speeds[self.stage]
        cur = float(telemetry.unwrapped_pos if self.vel_only else telemetry.pos)
        error = target - cur

        done_seg = False
        if abs(error) <= self.tolerance and abs(telemetry.vel) < 0.15:
            if self._settled_since is None:
                self._settled_since = elapsed
            dwell = self.dwell_sec if self.stage == 0 else 0.10
            if elapsed - self._settled_since >= dwell:
                done_seg = True
        elif abs(error) <= self.stall_tolerance and abs(telemetry.vel) < 0.05 and (elapsed - self._segment_started) > 0.4:
            if self._stalled_since is None:
                self._stalled_since = elapsed
            if elapsed - self._stalled_since >= 0.45:
                done_seg = True
        else:
            self._settled_since = None
            self._stalled_since = None

        if done_seg:
            self.stage += 1
            self.scanning_active = False
            if self.stage > 1:
                return None
            self.phase = "scanning"
            self._settled_since = None
            self._stalled_since = None
            self._segment_started = elapsed
            target = self.targets[self.stage]
            spd = self.speeds[self.stage]
            error = target - cur

        self.scanning_active = (self.stage == 1) and (self._settled_since is None)
        if not self.vel_only:
            return (target, spd)
        if abs(error) <= self.tolerance:
            return 0.0
        decel_zone = max(math.radians(5.0), spd * 0.25)
        ramp_in = min(1.0, max(0.12, (elapsed - self._segment_started) * 3.0))
        cmd = max(0.10, spd * (abs(error) / decel_zone)) if abs(error) < decel_zone else spd * ramp_in
        return math.copysign(min(spd, cmd), error)


def build_sweep_motion(
    control_mode: str,
    left_rad: float,
    right_rad: float,
    cycles: int,
    speed_rad_s: float,
    dwell_sec: float,
    MitServoSweepPath=None,
    PosVelSweepPath=None,
    LimitSweepPath=None,
    *,
    one_way: bool = True,
    native_cpp: Optional[bool] = None,
):
    """Select one-way (left -> right) or legacy reciprocating planner matching control_mode."""
    mode = control_mode.upper()
    use_cpp = use_native_motor_backend() if native_cpp is None else bool(native_cpp)
    low_speed_preset = "low_speed" if abs(speed_rad_s) <= 0.8 else "fast_ramp"
    if one_way:
        approach_spd = max(abs(speed_rad_s), min(0.6, max(0.30, abs(speed_rad_s) * 4.0)))
        if mode == "MIT_SERVO" and min(left_rad, right_rad) >= -11.5 and max(left_rad, right_rad) <= 11.5:
            servo_period = 0.001 if use_cpp else 0.005
            return "MIT_SERVO", OneWayMitServoPath(left_rad, right_rad, speed_rad_s, approach_spd, dwell_sec=dwell_sec), "factory", servo_period
        if mode == "POS_VEL" and min(left_rad, right_rad) >= -11.5 and max(left_rad, right_rad) <= 11.5:
            return "POS_VEL", _OneWaySetpointPath(left_rad, right_rad, speed_rad_s, approach_spd, vel_only=False, dwell_sec=dwell_sec), low_speed_preset, 0.02
        return "VEL", _OneWaySetpointPath(left_rad, right_rad, speed_rad_s, approach_spd, vel_only=True, dwell_sec=dwell_sec), ("low_speed" if abs(speed_rad_s) <= 0.8 else "ki_boost"), 0.02

    if mode == "MIT_SERVO" and min(left_rad, right_rad) >= -11.5 and max(left_rad, right_rad) <= 11.5:
        return "MIT_SERVO", MitServoSweepPath(left_rad, right_rad, cycles, speed_rad_s, dwell_sec=dwell_sec), "factory", 0.005
    if mode == "POS_VEL" and min(left_rad, right_rad) >= -11.5 and max(left_rad, right_rad) <= 11.5:
        return "POS_VEL", PosVelSweepPath(left_rad, right_rad, cycles, speed_rad_s, dwell_sec=dwell_sec), low_speed_preset, 0.02
    return "VEL", LimitSweepPath(left_rad, right_rad, cycles, speed_rad_s), ("low_speed" if abs(speed_rad_s) <= 0.8 else "ki_boost"), 0.02


def verify_sync(cfg: ScanConfig, count: int = 10, interval_s: float = 0.50, save_images: bool = True) -> Dict[str, Any]:
    """Verify lossless full-frame dual-camera hard sync via Pin 7 pulses without moving the motor."""
    session_dir = os.path.join(cfg.output_dir, time.strftime("verify_%Y%m%d_%H%M%S"))
    if save_images:
        os.makedirs(os.path.join(session_dir, "left"), exist_ok=True)
        os.makedirs(os.path.join(session_dir, "right"), exist_ok=True)

    records: List[Dict[str, Any]] = []
    with GpioTrigger(cfg.trigger.gpio_num, cfg.trigger.pulse_width_s) as trig, DualCameraSyncRig(cfg.camera) as rig:
        time.sleep(0.2)
        for i in range(count):
            t_rise = trig.pulse()
            lf, rf = rig.get_pair(timeout_s=1.5)
            rec = {
                "index": i + 1,
                "block_id": lf.block_id,
                "t_trigger_mono": t_rise,
                "left_ts_ns": lf.timestamp_ns,
                "right_ts_ns": rf.timestamp_ns,
                "left_pkts": f"{lf.received_packets}/{lf.expected_packets}",
                "right_pkts": f"{rf.received_packets}/{rf.expected_packets}",
                "left_complete": lf.complete,
                "right_complete": rf.complete,
                "shape": [lf.height, lf.width],
            }
            records.append(rec)
            if save_images:
                png_opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]
                cv2.imwrite(os.path.join(session_dir, "left", f"{i + 1:04d}.png"), lf.image, png_opts)
                cv2.imwrite(os.path.join(session_dir, "right", f"{i + 1:04d}.png"), rf.image, png_opts)
            rem = interval_s - (time.monotonic() - t_rise)
            if rem > 0 and i + 1 < count:
                time.sleep(rem)

    summary = {
        "session_dir": session_dir if save_images else None,
        "count_requested": count,
        "count_paired": len(records),
        "all_complete": all(r["left_complete"] and r["right_complete"] for r in records),
        "records": records,
    }
    if save_images:
        with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def calib_capture(cfg: ScanConfig, count: int = 20, auto_interval_s: float = 0.0) -> str:
    """Capture synchronized stereo image pairs for camera calibration."""
    session_dir = os.path.join(cfg.output_dir, time.strftime("calib_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(session_dir, "left"), exist_ok=True)
    os.makedirs(os.path.join(session_dir, "right"), exist_ok=True)

    records: List[Dict[str, Any]] = []
    with GpioTrigger(cfg.trigger.gpio_num, cfg.trigger.pulse_width_s) as trig, DualCameraSyncRig(cfg.camera) as rig:
        time.sleep(0.2)
        for i in range(count):
            if auto_interval_s <= 0:
                ans = input(f"[标定采图 {i + 1}/{count}] 摆好标定板后按回车采集 (输入 q 结束): ").strip().lower()
                if ans == "q":
                    break
            else:
                if i > 0:
                    time.sleep(auto_interval_s)
            t_rise = trig.pulse()
            lf, rf = rig.get_pair(timeout_s=1.5)
            idx = len(records) + 1
            cv2.imwrite(os.path.join(session_dir, "left", f"{idx:04d}.png"), lf.image)
            cv2.imwrite(os.path.join(session_dir, "right", f"{idx:04d}.png"), rf.image)
            records.append(
                {
                    "index": idx,
                    "block_id": lf.block_id,
                    "t_trigger_mono": t_rise,
                    "left_ts_ns": lf.timestamp_ns,
                    "right_ts_ns": rf.timestamp_ns,
                    "left_complete": lf.complete,
                    "right_complete": rf.complete,
                }
            )
            print(
                f"  已保存 #{idx:04d} | block={lf.block_id} | "
                f"L={lf.received_packets}/{lf.expected_packets} R={rf.received_packets}/{rf.expected_packets}"
            )

    with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"count": len(records), "records": records}, f, indent=2, ensure_ascii=False)
    return session_dir


def sweep_scan(
    cfg: ScanConfig,
    *,
    center_mode: str = "current",
    min_trigger_interval_s: Optional[float] = None,
    calib_npz: Optional[str] = None,
    extract_cfg: Optional[LaserExtractConfig] = None,
    one_way: bool = True,
) -> Dict[str, Any]:
    """Run a one-way (left -> right) or reciprocating DM-J4310-2EC laser sweep with Pin 7 stereo triggers."""
    SocketCanMotor, run_motion, MitServoSweepPath, PosVelSweepPath, LimitSweepPath = _load_dm_modules(cfg.sweep.dm_repo_dir)
    if min_trigger_interval_s is None:
        min_trigger_interval_s = cfg.camera.recommended_min_interval_s()

    session_dir = os.path.join(cfg.output_dir, time.strftime("scan_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(session_dir, "left"), exist_ok=True)
    os.makedirs(os.path.join(session_dir, "right"), exist_ok=True)

    cancelled = False

    def _on_sig(signum, frame):
        nonlocal cancelled
        cancelled = True

    old_sigint = signal.signal(signal.SIGINT, _on_sig)
    old_sigterm = signal.signal(signal.SIGTERM, _on_sig)

    drv = SocketCanMotor(
        channel=cfg.sweep.channel,
        motor_id=cfg.sweep.motor_id,
        feedback_id=cfg.sweep.feedback_id,
        motor_type=cfg.sweep.motor_type,
    )

    trig_meta_q: queue.Queue[Dict[str, Any]] = queue.Queue()
    saved_records: List[Dict[str, Any]] = []
    saved_pairs_mem: List[tuple[int, Any, Any]] = []
    overflow_pairs_written = False
    mem_bytes = 0
    mem_limit_bytes = 1_500_000_000
    saved_lock = threading.Lock()
    pair_errors: List[str] = []
    scan_done = threading.Event()
    png_opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]

    def _saver_worker(rig: DualCameraSyncRig) -> None:
        nonlocal mem_bytes, overflow_pairs_written
        while not (scan_done.is_set() and trig_meta_q.empty()):
            try:
                meta = trig_meta_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                lf, rf = rig.get_pair(
                    timeout_s=max(1.8, cfg.camera.exposure_us / 1_000_000.0 + 1.8),
                    expected_dt_ms=meta.get("expected_dt_ms"),
                )
                meta.update(
                    {
                        "block_id": lf.block_id,
                        "left_ts_ns": lf.timestamp_ns,
                        "right_ts_ns": rf.timestamp_ns,
                        "left_complete": lf.complete,
                        "right_complete": rf.complete,
                        "left_pkts": f"{lf.received_packets}/{lf.expected_packets}",
                        "right_pkts": f"{rf.received_packets}/{rf.expected_packets}",
                    }
                )
                idx = meta["trigger_index"]
                pair_bytes = int(lf.image.nbytes + rf.image.nbytes)
                write_now = False
                with saved_lock:
                    saved_records.append(meta)
                    if not overflow_pairs_written and mem_bytes + pair_bytes <= mem_limit_bytes:
                        saved_pairs_mem.append((idx, lf.image, rf.image))
                        mem_bytes += pair_bytes
                    else:
                        overflow_pairs_written = True
                        write_now = True
                if write_now and not cancelled:
                    cv2.imwrite(os.path.join(session_dir, "left", f"{idx:04d}.png"), lf.image, png_opts)
                    cv2.imwrite(os.path.join(session_dir, "right", f"{idx:04d}.png"), rf.image, png_opts)
            except Exception as exc:
                pair_errors.append(f"trigger #{meta['trigger_index']}: {exc}")

    try:
        drv.connect()
        initial = drv.poll_status()
        saved_limits = load_motor_limits()
        left_rad, right_rad, center_rad, guard_limits = resolve_sweep_bounds(
            initial.pos, cfg.sweep.left_deg, cfg.sweep.right_deg, center_mode, saved_limits
        )
        min_pos, max_pos = min(left_rad, right_rad), max(left_rad, right_rad)

        span_rad = max_pos - min_pos
        ctrl_mode, path, tune_preset, loop_period = build_sweep_motion(
            cfg.sweep.control_mode,
            left_rad,
            right_rad,
            cfg.sweep.cycles,
            cfg.sweep.speed_rad_s,
            cfg.sweep.dwell_sec,
            MitServoSweepPath,
            PosVelSweepPath,
            LimitSweepPath,
            one_way=one_way,
        )
        approach_spd = float(getattr(path, "approach_speed", abs(cfg.sweep.speed_rad_s)))
        max_spd_limit = max(abs(cfg.sweep.speed_rad_s), approach_spd)
        if one_way:
            est_duration = max(12.0, (span_rad / max(abs(cfg.sweep.speed_rad_s), 1e-3)) * 2.0 + (span_rad / approach_spd) + 8.0)
        else:
            est_duration = max(12.0, (span_rad * (2 * cfg.sweep.cycles + 1)) / cfg.sweep.speed_rad_s * 2.5 + 10.0)

        step_rad = math.radians(cfg.sweep.step_deg)
        last_trig_pos: Optional[float] = None
        last_trig_time = 0.0
        trig_count = 0

        with (
            LaserTtlController(cfg.laser.gpio_num).active(warmup_s=cfg.laser.warmup_s, force_off_on_exit=True),
            GpioTrigger(cfg.trigger.gpio_num, cfg.trigger.pulse_width_s) as trig,
            DualCameraSyncRig(cfg.camera) as rig,
        ):
            time.sleep(0.2)
            rig.reset_sync_state()
            saver = threading.Thread(target=_saver_worker, args=(rig,), daemon=True)
            saver.start()

            vel_thresh = min(0.012, abs(cfg.sweep.speed_rad_s) * 0.3)
            cmd_vel_thresh = max(0.001, abs(cfg.sweep.speed_rad_s) * 0.25)
            prev_trig_mono: Optional[float] = None

            def _on_tick(latest, cmd_vel, elapsed) -> None:
                nonlocal last_trig_pos, last_trig_time, trig_count, prev_trig_mono
                if not getattr(path, "scanning_active", True):
                    return
                now = time.monotonic()
                # Use commanded velocity in MIT_SERVO to avoid 12-bit vel quantization dropouts below 0.025 rad/s
                active_motion = (abs(cmd_vel) >= cmd_vel_thresh) if ctrl_mode == "MIT_SERVO" else (abs(latest.vel) >= vel_thresh)
                if not active_motion:
                    return
                if not (min_pos - math.radians(1.0) <= latest.pos <= max_pos + math.radians(1.0)):
                    return
                if now - last_trig_time < min_trigger_interval_s:
                    return
                if step_rad > 0 and last_trig_pos is not None and abs(latest.pos - last_trig_pos) < step_rad:
                    return

                t_rise = trig.pulse()
                exp_dt_ms = (t_rise - prev_trig_mono) * 1000.0 if prev_trig_mono is not None else None
                prev_trig_mono = t_rise
                trig_count += 1
                last_trig_pos = latest.pos
                last_trig_time = t_rise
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
                    "servo_ki_torq": cfg.sweep.servo_ki_torq,
                    "servo_torq_ff_limit": cfg.sweep.servo_torq_ff_limit,
                }
                if (use_native_motor_backend() and ctrl_mode == "MIT_SERVO" and isinstance(path, OneWayMitServoPath))
                else {}
            )
            try:
                peak_v, peak_t = run_motion(
                    drv,
                    cfg.sweep.speed_rad_s,
                    est_duration,
                    cfg.sweep.torque_limit,
                    trajectory=path,
                    cancelled=lambda: cancelled,
                    report=_on_tick,
                    control_mode=ctrl_mode,
                    max_speed_limit=max_spd_limit,
                    loop_period=loop_period,
                    tune_preset=tune_preset,
                    servo_kp=cfg.sweep.servo_kp,
                    servo_kd=cfg.sweep.servo_kd,
                    report_interval=0.004,
                    soft_limits=guard_limits,
                    stop_on_limit=False,
                    **native_kwargs,
                )
            finally:
                scan_done.set()
                saver.join(timeout=5.0)
                sync_stats = rig.stats()
                camera_roi = rig.roi_summary()

        saved_records.sort(key=lambda r: r["trigger_index"])
        integrity = build_scan_integrity(saved_records, trig_count, sync_stats, pair_errors)

        summary = {
            "session_dir": session_dir,
            "center_mode": center_mode,
            "center_rad": center_rad,
            "left_deg": cfg.sweep.left_deg,
            "right_deg": cfg.sweep.right_deg,
            "step_deg": cfg.sweep.step_deg,
            "speed_rad_s": cfg.sweep.speed_rad_s,
            "cycles": cfg.sweep.cycles,
            "triggers_fired": trig_count,
            "pairs_saved": len(saved_records),
            "all_complete": integrity["ok"],
            "integrity": integrity,
            "sync_stats": sync_stats,
            "pair_errors": pair_errors,
            "peak_speed_rad_s": peak_v,
            "peak_torque_nm": peak_t,
            "camera_config": asdict(cfg.camera),
            "camera_roi": camera_roi,
            "motor_backend": "cpp" if getattr(path, "native_timing", None) is not None else "python",
            "records": saved_records,
        }
        if getattr(path, "native_timing", None) is not None:
            summary["motor_native_timing"] = path.native_timing
        with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        pairs_to_save = [] if cancelled else list(saved_pairs_mem)
        bg_pool = ThreadPoolExecutor(max_workers=1) if pairs_to_save else None
        png_future = bg_pool.submit(save_scan_pairs_png, session_dir, pairs_to_save, max_workers=4) if bg_pool else None
        try:
            if calib_npz and os.path.exists(calib_npz) and saved_records:
                recon = StereoReconstructor(calib_npz, extract_cfg)
                mem_pairs = None
                if not overflow_pairs_written and len(saved_pairs_mem) == len(saved_records):
                    saved_pairs_mem.sort(key=lambda item: item[0])
                    mem_pairs = [(il, ir) for _, il, ir in saved_pairs_mem]
                summary["reconstruction"] = recon.reconstruct_scan_dir(session_dir, pairs=mem_pairs, roi=camera_roi)
        finally:
            if png_future is not None:
                png_future.result()
            if bg_pool is not None:
                bg_pool.shutdown(wait=True)

        saved_pairs_mem.clear()
        if "reconstruction" in summary:
            with open(os.path.join(session_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        drv.close(disable_first=True)
