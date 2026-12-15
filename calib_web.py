"""Thread-safe Web session manager for hand-held stereo ChArUco auto-calibration."""
from __future__ import annotations

import base64
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from calib_engine import (
    CALIB_ZONES,
    CharucoSpec,
    StereoDetection,
    apply_calibration_files,
    apply_rotation,
    build_rectified_vis_rgb,
    center_sharpness,
    compute_grid_counts,
    corner_motion_px,
    create_charuco_detector,
    detect_stereo_charuco,
    is_pose_novel,
    render_calib_preview_bgr,
    run_stereo_calibration,
)
from config import CameraConfig
from gige_camera import DualCameraSyncRig
from trigger_gpio import GpioTrigger


def compute_auto_balance(
    mean_l: float,
    mean_r: float,
    exp_us: int,
    gain_l: float,
    gain_r: float,
    *,
    target_gray: float = 118.0,
    max_auto_exp_us: int = 200000,
) -> Tuple[int, float, float]:
    """Compute balanced (exposure_us, gain_left_db, gain_right_db) to align both cameras near target brightness."""
    ml = max(0.5, float(mean_l))
    mr = max(0.5, float(mean_r))
    exp_cur = max(45, int(exp_us))
    kl = 10.0 ** (float(gain_l) / 20.0)
    kr = 10.0 ** (float(gain_r) / 20.0)

    sens_l = ml / (exp_cur * kl)
    sens_r = mr / (exp_cur * kr)
    sens_ref = max(1e-9, sens_l, sens_r)

    ideal_exp = int(round(target_gray / sens_ref))
    new_exp = max(200, min(max_auto_exp_us, ideal_exp))

    new_gain_l = 20.0 * math.log10(max(1e-6, target_gray / max(1e-9, new_exp * sens_l)))
    new_gain_r = 20.0 * math.log10(max(1e-6, target_gray / max(1e-9, new_exp * sens_r)))
    new_gain_l = round(max(0.0, min(12.7, new_gain_l)), 1)
    new_gain_r = round(max(0.0, min(12.7, new_gain_r)), 1)
    return new_exp, new_gain_l, new_gain_r


def _encode_jpeg_b64(bgr: np.ndarray, quality: int = 78) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 图像编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _default_trigger_factory() -> GpioTrigger:
    return GpioTrigger(gpio_num=128, pulse_width_s=0.001)


class CalibWebSession:
    """Manages live dual-camera ChArUco preview, auto/manual capture, and stereo calibration for Web clients."""

    MIN_EXPOSURE_US = 45
    MAX_EXPOSURE_US = 1_000_000
    DEFAULT_EXPOSURE_US = 30000
    DEFAULT_GAIN_DB = 0.0
    MIN_PAIRS = 10
    DEFAULT_TARGET_PAIRS = 25

    @classmethod
    def _clamp_exposure(cls, val: Any) -> int:
        return max(cls.MIN_EXPOSURE_US, min(cls.MAX_EXPOSURE_US, int(round(float(val)))))

    def __init__(
        self,
        *,
        op_lock: threading.Lock,
        calib_target_path: str,
        calib_out_root: str,
        on_applied: Optional[Callable[[], None]] = None,
        rig_factory: Optional[Callable[[CameraConfig], Any]] = None,
        trigger_factory: Optional[Callable[[], Any]] = None,
        spec: CharucoSpec = CharucoSpec(),
        rotate_left: str = "cw90",
        rotate_right: str = "ccw90",
        inactivity_timeout_s: float = 180.0,
    ) -> None:
        self._op_lock = op_lock
        self.calib_target_path = calib_target_path
        self.calib_out_root = calib_out_root
        self._on_applied = on_applied
        self._rig_factory = rig_factory or DualCameraSyncRig
        self._trigger_factory = trigger_factory or _default_trigger_factory
        self.spec = spec
        self._rotate_left = rotate_left
        self._rotate_right = rotate_right
        self.inactivity_timeout_s = float(inactivity_timeout_s)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._compute_thread: Optional[threading.Thread] = None
        self._running = False
        self._computing = False
        self._holds_op_lock = False
        self._last_poll_t = time.monotonic()

        self._exposure_us = self.DEFAULT_EXPOSURE_US
        self._gain_db_left = self.DEFAULT_GAIN_DB
        self._gain_db_right = self.DEFAULT_GAIN_DB
        self._link_gain = True
        self._hw_dirty = False
        self._focus_aid = True
        self._auto_capture = True
        self._manual_capture_req = False

        self._target_pairs = self.DEFAULT_TARGET_PAIRS
        self._min_corners = 18
        self._max_motion_px = 3.5
        self._min_sharpness = 15.0
        self._cooldown_s = 0.8

        self._session_dir: Optional[str] = None
        self._accepted: List[StereoDetection] = []
        self._saved_paths: List[Tuple[str, str]] = []
        self._last_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._last_image_size: Optional[Tuple[int, int]] = None

        self._phase = "idle"
        self._message = "待机：点击“开启双目预览”开始采集标定板"
        self._error: Optional[str] = None
        self._capture_seq = 0
        self._file_seq = 0
        self._frame_seq = 0
        self._preview_b64: Optional[str] = None
        self._telemetry: Dict[str, Any] = self._empty_telemetry()
        self._result: Optional[Dict[str, Any]] = None

    @staticmethod
    def _empty_telemetry() -> Dict[str, Any]:
        return {
            "mean_l": 0.0,
            "mean_r": 0.0,
            "clip_l": 0.0,
            "clip_r": 0.0,
            "focus_l": 0.0,
            "focus_r": 0.0,
            "corners_l": 0,
            "corners_r": 0,
            "corners_common": 0,
            "motion_px": 0.0,
            "steady_streak": 0,
            "left_pkts": "--",
            "right_pkts": "--",
            "fps": 0.0,
            "enough": False,
            "sharp_ok": False,
            "steady_ok": False,
            "novel_ok": False,
        }

    def is_active(self) -> bool:
        with self._lock:
            return self._running or self._computing

    def _ensure_session_dir(self) -> str:
        if self._session_dir is None:
            stamp = time.strftime("calib_%Y%m%d_%H%M%S")
            self._session_dir = os.path.join(self.calib_out_root, stamp)
        os.makedirs(os.path.join(self._session_dir, "left"), exist_ok=True)
        os.makedirs(os.path.join(self._session_dir, "right"), exist_ok=True)
        return self._session_dir

    def get_state(self, *, since_frame: Optional[int] = None) -> Dict[str, Any]:
        """Return full calibration UI state; omits preview_b64 when client already holds frame_seq."""
        with self._lock:
            self._last_poll_t = time.monotonic()
            grid_raw, guidance = compute_grid_counts(self._accepted)
            grid_counts = {f"{gx},{gy}": grid_raw[(gx, gy)] for gx, gy in CALIB_ZONES}
            include_preview = (
                self._preview_b64 is not None
                and (since_frame is None or int(since_frame) != self._frame_seq)
            )
            busy_ext = not self._running and not self._computing and self._op_lock.locked()
            return {
                "running": self._running,
                "computing": self._computing,
                "busy_external": busy_ext,
                "phase": self._phase,
                "message": self._message,
                "error": self._error,
                "exposure_us": self._exposure_us,
                "gain_db_left": self._gain_db_left,
                "gain_db_right": self._gain_db_right,
                "link_gain": self._link_gain,
                "focus_aid": self._focus_aid,
                "auto_capture": self._auto_capture,
                "target_pairs": self._target_pairs,
                "min_pairs": self.MIN_PAIRS,
                "count": len(self._accepted),
                "capture_seq": self._capture_seq,
                "frame_seq": self._frame_seq,
                "grid_counts": grid_counts,
                "guidance": guidance,
                "session_dir": self._session_dir,
                "calib_target_path": self.calib_target_path,
                "telemetry": dict(self._telemetry),
                "preview_b64": self._preview_b64 if include_preview else None,
                "result": dict(self._result) if self._result is not None else None,
            }

    def start(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Acquire exclusive hardware lock and start background ChArUco capture preview loop."""
        opts = params or {}
        already_running = False
        with self._lock:
            if self._computing:
                raise RuntimeError("正在计算双目标定结果，请稍候")
            if self._running:
                self._last_poll_t = time.monotonic()
                already_running = True
        if already_running:
            return self.get_state()

        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙（扫描/预览中），请先停止当前任务后再开启双目标定")

        try:
            with self._lock:
                self._last_poll_t = time.monotonic()
                if "exposure_us" in opts:
                    self._exposure_us = self._clamp_exposure(opts["exposure_us"])
                if "gain_db_left" in opts:
                    self._gain_db_left = round(max(0.0, min(12.7, float(opts["gain_db_left"]))), 1)
                if "gain_db_right" in opts:
                    self._gain_db_right = round(max(0.0, min(12.7, float(opts["gain_db_right"]))), 1)
                if "link_gain" in opts:
                    self._link_gain = bool(opts["link_gain"])
                if "focus_aid" in opts:
                    self._focus_aid = bool(opts["focus_aid"])
                if "auto_capture" in opts:
                    self._auto_capture = bool(opts["auto_capture"])
                if "target_pairs" in opts:
                    self._target_pairs = max(10, min(60, int(opts["target_pairs"])))
                if "rotate_left" in opts:
                    self._rotate_left = str(opts["rotate_left"])
                if "rotate_right" in opts:
                    self._rotate_right = str(opts["rotate_right"])

                self._stop_event.clear()
                self._running = True
                self._holds_op_lock = True
                self._error = None
                self._phase = "starting"
                self._message = "正在连接双目相机与硬件触发..."
                self._capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
                self._capture_thread.start()
        except Exception:
            with self._lock:
                self._running = False
                holds = self._holds_op_lock
                self._holds_op_lock = False
            if holds:
                self._op_lock.release()
            raise

        return self.get_state()

    def stop(self) -> Dict[str, Any]:
        """Stop live camera capture loop and release cameras + hardware lock cleanly."""
        self._stop_event.set()
        thread: Optional[threading.Thread]
        with self._lock:
            thread = self._capture_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=4.0)
        with self._lock:
            if self._phase in ("starting", "running"):
                self._phase = "idle" if self._result is None else "done"
                self._message = "相机预览已停止，硬件锁已释放"
        return self.get_state()

    def update_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Update live exposure, L/R gain, balance mode, focus aid, or auto-capture toggle."""
        op = str(params.get("op", "")).strip().lower()
        with self._lock:
            self._last_poll_t = time.monotonic()
            hw_changed = False
            if op == "reset":
                self._exposure_us = self.DEFAULT_EXPOSURE_US
                self._gain_db_left = self.DEFAULT_GAIN_DB
                self._gain_db_right = self.DEFAULT_GAIN_DB
                self._link_gain = True
                hw_changed = True
                self._message = "已恢复默认曝光 (30ms) 与增益 (0dB)"
            elif op == "auto_balance":
                mean_l = float(self._telemetry.get("mean_l", 0.0))
                mean_r = float(self._telemetry.get("mean_r", 0.0))
                if mean_l <= 0.0 or mean_r <= 0.0:
                    raise RuntimeError("暂无实时图像亮度数据，请先开启预览并等待首帧")
                exp, gl_db, gr_db = compute_auto_balance(
                    mean_l, mean_r, self._exposure_us, self._gain_db_left, self._gain_db_right,
                )
                self._exposure_us = exp
                self._gain_db_left = gl_db
                self._gain_db_right = gr_db
                self._link_gain = abs(gl_db - gr_db) < 0.2
                hw_changed = True
                self._message = f"自动均衡亮度 -> 曝光 {exp} us, L/R增益 {gl_db:.1f}/{gr_db:.1f} dB"
            else:
                if "link_gain" in params:
                    self._link_gain = bool(params["link_gain"])
                if "exposure_us" in params:
                    self._exposure_us = self._clamp_exposure(params["exposure_us"])
                    hw_changed = True
                if "gain_db" in params:
                    g = round(max(0.0, min(12.7, float(params["gain_db"]))), 1)
                    self._gain_db_left = g
                    self._gain_db_right = g
                    hw_changed = True
                if "gain_db_left" in params:
                    self._gain_db_left = round(max(0.0, min(12.7, float(params["gain_db_left"]))), 1)
                    if self._link_gain and "gain_db_right" not in params:
                        self._gain_db_right = self._gain_db_left
                    hw_changed = True
                if "gain_db_right" in params:
                    self._gain_db_right = round(max(0.0, min(12.7, float(params["gain_db_right"]))), 1)
                    if self._link_gain and "gain_db_left" not in params:
                        self._gain_db_left = self._gain_db_right
                    hw_changed = True
                if "focus_aid" in params:
                    self._focus_aid = bool(params["focus_aid"])
                if "auto_capture" in params:
                    self._auto_capture = bool(params["auto_capture"])

            if hw_changed:
                self._hw_dirty = True
        return self.get_state()

    def perform_action(self, action: str) -> Dict[str, Any]:
        """Execute workflow action: capture, undo, reset, compute, or apply."""
        act = action.strip().lower()
        if act == "capture":
            return self._request_manual_capture()
        if act == "undo":
            return self._undo_last()
        if act == "reset":
            return self._reset_samples()
        if act == "compute":
            return self._start_compute()
        if act == "apply":
            return self._apply_result()
        raise ValueError(f"不支持的标定操作: {action}")

    def _request_manual_capture(self) -> Dict[str, Any]:
        with self._lock:
            if not self._running:
                raise RuntimeError("请先开启双目相机预览后再手动采集")
            self._manual_capture_req = True
            self._last_poll_t = time.monotonic()
        return self.get_state()

    def _undo_last(self) -> Dict[str, Any]:
        with self._lock:
            if self._computing:
                raise RuntimeError("正在计算标定结果，请稍后再操作")
            if self._accepted:
                self._accepted.pop()
                if self._saved_paths:
                    lp, rp = self._saved_paths.pop()
                    for p in (lp, rp):
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
                self._message = f"已撤销上一组，当前已采 {len(self._accepted)}/{self._target_pairs} 组"
        return self.get_state()

    def _reset_samples(self) -> Dict[str, Any]:
        with self._lock:
            if self._computing:
                raise RuntimeError("正在计算标定结果，请稍后再清空")
            self._accepted.clear()
            for lp, rp in self._saved_paths:
                for p in (lp, rp):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            self._saved_paths.clear()
            self._last_pair = None
            self._result = None
            self._error = None
            self._message = "已清空采集样本，请移动标定板重新采集"
        return self.get_state()

    def _start_compute(self) -> Dict[str, Any]:
        with self._lock:
            if self._computing:
                raise RuntimeError("正在计算双目标定结果，请稍候")
            if len(self._accepted) < self.MIN_PAIRS:
                raise ValueError(f"有效标定图不足 {self.MIN_PAIRS} 组（当前 {len(self._accepted)} 组），无法计算")
            was_running = self._running

        if was_running:
            self.stop()

        if not self._op_lock.acquire(blocking=False):
            raise RuntimeError("系统正在忙，无法开始双目标定计算")

        try:
            with self._lock:
                if len(self._accepted) < self.MIN_PAIRS:
                    raise ValueError(f"有效标定图不足 {self.MIN_PAIRS} 组")
                self._computing = True
                self._holds_op_lock = True
                self._error = None
                self._phase = "computing"
                self._message = f"正在计算双目标定与外参优化（共 {len(self._accepted)} 组）..."
                self._compute_thread = threading.Thread(target=self._compute_worker, daemon=True)
                self._compute_thread.start()
        except Exception:
            with self._lock:
                self._computing = False
                holds = self._holds_op_lock
                self._holds_op_lock = False
            if holds:
                self._op_lock.release()
            raise
        return self.get_state()

    def _apply_result(self) -> Dict[str, Any]:
        with self._lock:
            if self._computing:
                raise RuntimeError("仍在计算中，请等待计算完成")
            res = self._result
            if not res or not res.get("npz_path"):
                raise ValueError("尚未生成可应用的标定结果")
            npz_path = str(res["npz_path"])

        apply_calibration_files(npz_path, self.calib_target_path)
        if self._on_applied is not None:
            self._on_applied()

        with self._lock:
            if self._result is not None:
                self._result["applied"] = True
            self._message = f"已应用到 {os.path.basename(self.calib_target_path)}，扫描服务将立即生效"
        return self.get_state()

    def _save_accepted_pair(
        self,
        det: StereoDetection,
        gl: np.ndarray,
        gr: np.ndarray,
    ) -> Tuple[int, str]:
        with self._lock:
            self._file_seq += 1
            idx = self._file_seq
            sdir = self._ensure_session_dir()
            lp = os.path.join(sdir, "left", f"{idx:04d}.png")
            rp = os.path.join(sdir, "right", f"{idx:04d}.png")

        cv2.imwrite(lp, gl)
        cv2.imwrite(rp, gr)

        with self._lock:
            self._accepted.append(det)
            self._saved_paths.append((lp, rp))
            self._last_pair = (gl.copy(), gr.copy())
            self._last_image_size = (gl.shape[1], gl.shape[0])
            self._capture_seq += 1
            return len(self._accepted), self._ensure_session_dir()

    def _apply_queued_hw(self, rig: Any) -> int:
        with self._lock:
            cur_exp = self._exposure_us
            if not self._hw_dirty:
                return cur_exp
            exp = cur_exp
            gl_db = self._gain_db_left
            gr_db = self._gain_db_right
            self._hw_dirty = False

        actual_exp = int(rig.left.set_exposure_us(exp))
        rig.right.set_exposure_us(exp)
        actual_gl = float(rig.left.set_gain_db(gl_db))
        actual_gr = float(rig.right.set_gain_db(gr_db))
        with self._lock:
            self._exposure_us = actual_exp
            self._gain_db_left = actual_gl
            self._gain_db_right = actual_gr
        return actual_exp

    def _capture_worker(self) -> None:
        rig = None
        trig = None
        _, detector = create_charuco_detector(self.spec)
        prev_det: Optional[StereoDetection] = None
        steady_streak = 0
        last_capture_t = 0.0
        consec_errors = 0

        try:
            with self._lock:
                exp = self._exposure_us
                gl_db = self._gain_db_left
                gr_db = self._gain_db_right
                self._hw_dirty = False

            cam_cfg = CameraConfig(
                exposure_us=exp,
                gain_db=gl_db,
                binning=1,
                host_ip="auto",
            )
            rig = self._rig_factory(cam_cfg)
            trig = self._trigger_factory()
            if hasattr(trig, "open"):
                trig.open()
            rig.open_and_start()
            rig.left.set_exposure_us(exp)
            rig.right.set_exposure_us(exp)
            rig.left.set_gain_db(gl_db)
            rig.right.set_gain_db(gr_db)
            if hasattr(rig, "reset_sync_state"):
                rig.reset_sync_state()

            if self._stop_event.is_set():
                return

            with self._lock:
                self._phase = "running"
                self._message = "相机已就绪，请手持标定板在视野内缓慢移动并停稳"

            while not self._stop_event.is_set():
                t0 = time.monotonic()
                with self._lock:
                    idle_elapsed = t0 - self._last_poll_t
                if self.inactivity_timeout_s > 0 and idle_elapsed > self.inactivity_timeout_s:
                    with self._lock:
                        self._message = "长时间未操作，已自动关闭预览释放相机"
                    break

                cur_exp = self._apply_queued_hw(rig)

                try:
                    trig.pulse()
                    lf, rf = rig.get_pair(timeout_s=max(2.2, cur_exp / 1_000_000.0 + 1.8))
                    consec_errors = 0
                except TimeoutError as exc:
                    consec_errors += 1
                    if hasattr(rig, "reset_sync_state"):
                        rig.reset_sync_state()
                    if consec_errors >= 5:
                        raise RuntimeError(f"连续 {consec_errors} 帧同步采图超时: {exc}") from exc
                    continue

                if not (getattr(lf, "complete", True) and getattr(rf, "complete", True)):
                    continue

                gl = apply_rotation(lf.image, self._rotate_left)
                gr = apply_rotation(rf.image, self._rotate_right)
                det = detect_stereo_charuco(gl, gr, detector)

                with self._lock:
                    self._last_image_size = (gl.shape[1], gl.shape[0])
                    accepted_snapshot = list(self._accepted)
                    focus_aid = self._focus_aid
                    auto_cap = self._auto_capture
                    manual_req = self._manual_capture_req
                    self._manual_capture_req = False
                    target_pairs = self._target_pairs

                motion = corner_motion_px(prev_det, det) if prev_det is not None else 999.0
                prev_det = det
                enough = det.num_common >= self._min_corners
                sharp_ok = min(det.sharpness_left, det.sharpness_right) >= self._min_sharpness
                steady_ok = motion <= self._max_motion_px
                novel_ok = is_pose_novel(det, accepted_snapshot) if enough else False

                if enough and sharp_ok and steady_ok:
                    steady_streak += 1
                else:
                    steady_streak = 0

                should_auto = (
                    auto_cap
                    and len(accepted_snapshot) < target_pairs
                    and steady_streak >= 2
                    and novel_ok
                    and (t0 - last_capture_t) >= self._cooldown_s
                )
                manual_failed = False
                if manual_req and det.num_common < 8:
                    manual_failed = True
                should_save = should_auto or (manual_req and not manual_failed)

                flash = False
                if should_save:
                    saved_cnt, _ = self._save_accepted_pair(det, gl, gr)
                    last_capture_t = t0
                    steady_streak = 0
                    flash = True
                    with self._lock:
                        accepted_snapshot = list(self._accepted)
                else:
                    saved_cnt = len(accepted_snapshot)

                focus_l = center_sharpness(gl)
                focus_r = center_sharpness(gr)
                clip_l = float(np.mean(gl >= 252) * 100.0)
                clip_r = float(np.mean(gr >= 252) * 100.0)

                vis_bgr = render_calib_preview_bgr(
                    gl,
                    gr,
                    det,
                    accepted_snapshot,
                    focus_aid=focus_aid,
                    flash=flash,
                    display_width=1080,
                )
                preview_b64 = _encode_jpeg_b64(vis_bgr, quality=78)
                guidance = compute_grid_counts(accepted_snapshot)[1]

                if manual_failed:
                    msg = f"手动采图跳过：当前公共角点仅 {det.num_common} 个（需 >=8）"
                elif flash:
                    if saved_cnt >= target_pairs:
                        msg = f"已采够 {saved_cnt}/{target_pairs} 组！可点击“立即计算标定参数”"
                    else:
                        msg = f"采集成功 ({saved_cnt}/{target_pairs}) -> {guidance}"
                elif not auto_cap:
                    msg = f"已暂停自动采集（可专心调焦/调曝光）| 公共角点={det.num_common}"
                elif saved_cnt >= target_pairs:
                    msg = f"已达目标 {saved_cnt}/{target_pairs} 组，可点击计算标定（也可手动补拍）"
                elif not enough:
                    msg = f"公共角点不足 ({det.num_common}/{self._min_corners}) | {guidance}"
                elif not sharp_ok:
                    msg = "画面偏模糊，请拿稳标定板或调短曝光"
                elif not steady_ok:
                    msg = f"移动中 ({motion:.1f} px)，请停稳..."
                elif not novel_ok:
                    msg = f"该位置角度已采集过 -> {guidance}"
                else:
                    msg = f"检测到稳定新姿态，正在锁定 ({steady_streak}/2)..."

                dt = max(1e-3, time.monotonic() - t0)
                fps = round(1.0 / max(dt, 0.05), 1)
                with self._lock:
                    self._frame_seq += 1
                    self._preview_b64 = preview_b64
                    self._message = msg
                    self._telemetry = {
                        "mean_l": round(float(gl.mean()), 1),
                        "mean_r": round(float(gr.mean()), 1),
                        "clip_l": round(clip_l, 2),
                        "clip_r": round(clip_r, 2),
                        "focus_l": round(focus_l, 1),
                        "focus_r": round(focus_r, 1),
                        "corners_l": int(0 if det.left_ids is None else len(det.left_ids)),
                        "corners_r": int(0 if det.right_ids is None else len(det.right_ids)),
                        "corners_common": int(det.num_common),
                        "motion_px": 0.0 if motion > 500 else round(float(motion), 1),
                        "steady_streak": int(steady_streak),
                        "left_pkts": f"{lf.received_packets}/{lf.expected_packets}",
                        "right_pkts": f"{rf.received_packets}/{rf.expected_packets}",
                        "fps": fps,
                        "enough": bool(enough),
                        "sharp_ok": bool(sharp_ok),
                        "steady_ok": bool(steady_ok),
                        "novel_ok": bool(novel_ok),
                    }

                elapsed = time.monotonic() - t0
                if elapsed < 0.05:
                    time.sleep(0.05 - elapsed)

        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._phase = "error"
                self._message = f"相机标定异常: {exc}"
        finally:
            if rig is not None:
                try:
                    rig.close()
                except Exception:
                    pass
            if trig is not None and hasattr(trig, "close"):
                try:
                    trig.close()
                except Exception:
                    pass
            with self._lock:
                self._running = False
                if self._phase in ("starting", "running"):
                    self._phase = "idle"
                holds = self._holds_op_lock
                self._holds_op_lock = False
            if holds:
                self._op_lock.release()

    def _compute_worker(self) -> None:
        try:
            with self._lock:
                samples = list(self._accepted)
                img_size = self._last_image_size
                last_pair = self._last_pair
                saved_paths = list(self._saved_paths)
                out_dir = self._ensure_session_dir()
                rot_l = self._rotate_left
                rot_r = self._rotate_right

            if last_pair is None and saved_paths:
                img_l = cv2.imread(saved_paths[-1][0], cv2.IMREAD_GRAYSCALE)
                img_r = cv2.imread(saved_paths[-1][1], cv2.IMREAD_GRAYSCALE)
                if img_l is not None and img_r is not None:
                    last_pair = (img_l, img_r)

            if img_size is None and last_pair is not None:
                img_size = (last_pair[0].shape[1], last_pair[0].shape[0])
            if img_size is None:
                raise RuntimeError("未知图像分辨率，请重新采图后再计算")

            board, _ = create_charuco_detector(self.spec)
            summary = run_stereo_calibration(
                samples,
                img_size,
                board,
                out_dir,
                prune_outliers=True,
                rectify_alpha=0.5,
                rotate_left=rot_l,
                rotate_right=rot_r,
            )

            rectified_b64 = None
            if last_pair is not None:
                vis_rgb = build_rectified_vis_rgb(last_pair[0], last_pair[1], summary["npz_path"], max_width=1280)
                vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
                rectified_b64 = _encode_jpeg_b64(vis_bgr, quality=84)

            summary_out = dict(summary)
            summary_out["rectified_b64"] = rectified_b64
            summary_out["applied"] = False

            with self._lock:
                self._result = summary_out
                self._phase = "done"
                self._message = (
                    f"标定完成：有效 {summary['pairs_used']} 组 | "
                    f"Stereo RMS={summary['rms_stereo_px']} px | 基线={summary['baseline_mm']} mm"
                )
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._phase = "error"
                self._message = f"标定计算失败: {exc}"
        finally:
            with self._lock:
                self._computing = False
                holds = self._holds_op_lock
                self._holds_op_lock = False
            if holds:
                self._op_lock.release()
