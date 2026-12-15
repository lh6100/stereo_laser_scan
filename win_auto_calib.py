#!/usr/bin/env python3
"""Cross-platform (NanoPi-R6C Linux & Windows) GUI automatic hand-held ChArUco stereo calibrator."""
from __future__ import annotations

import argparse
import glob
import os
import socket
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
import queue
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from calib_engine import (
    CharucoSpec,
    StereoDetection,
    apply_calibration_files,
    apply_rotation,
    build_rectified_vis_rgb,
    center_sharpness,
    corner_motion_px,
    create_charuco_detector,
    detect_stereo_charuco,
    grid_guidance,
    is_pose_novel,
    render_calib_preview_bgr,
    run_stereo_calibration,
)
from config import CameraConfig
from gige_camera import DualCameraSyncRig

try:
    import winsound
except ImportError:
    winsound = None

IS_LINUX = sys.platform.startswith("linux")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _beep(freq: int = 1200, dur_ms: int = 120) -> None:
    if winsound is not None:
        try:
            winsound.Beep(freq, dur_ms)
            return
        except Exception:
            pass
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass


class UdpTriggerClient:
    """Requests hardware Pin 7 trigger pulses from NanoPi-R6C trigger_relay.py."""

    def __init__(self, relay_ip: str = "192.168.1.44", relay_port: int = 5005) -> None:
        self.addr = (relay_ip, relay_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(1.0)

    def ping(self) -> bool:
        try:
            self.sock.sendto(b"PING", self.addr)
            data, _ = self.sock.recvfrom(64)
            return data.strip() == b"PONG"
        except Exception:
            return False

    def pulse(self) -> None:
        self.sock.sendto(b"PULSE", self.addr)
        data, _ = self.sock.recvfrom(64)
        if not data.startswith(b"OK"):
            raise RuntimeError(f"Unexpected trigger relay reply: {data!r}")

    def close(self) -> None:
        self.sock.close()


class LocalGpioTriggerClient:
    """Directly drives NanoPi-R6C Pin 7 (gpio128) via sysfs without UDP round-trip."""

    def __init__(self, gpio_num: int = 128, pulse_width_s: float = 0.001) -> None:
        from trigger_gpio import GpioTrigger

        self._trig = GpioTrigger(gpio_num=gpio_num, pulse_width_s=pulse_width_s)
        self._trig.open()

    def pulse(self) -> None:
        self._trig.pulse()

    def close(self) -> None:
        self._trig.close()


def _show_rectified_tk(img_l: np.ndarray, img_r: np.ndarray, npz_path: str, summary: dict, apply_target: Optional[str]) -> None:
    """Display rectified result in pure Tkinter (works with opencv-python-headless on NanoPi)."""
    vis_rgb = build_rectified_vis_rgb(img_l, img_r, npz_path)
    ok, ppm_buf = cv2.imencode(".ppm", vis_rgb)
    if not ok:
        return

    win = tk.Tk()
    win.title("双目标定完成 - 极线校正验证")

    info = (
        f"有效图像: {summary['pairs_used']} 组 | "
        f"RMS L={summary['rms_left_px']}px R={summary['rms_right_px']}px Stereo={summary['rms_stereo_px']}px | "
        f"基线={summary['baseline_mm']} mm | 相对欧拉角={summary['relative_euler_deg']}"
    )
    top = ttk.Frame(win, padding=8)
    top.pack(fill=tk.X)
    ttk.Label(top, text=info, font=("Sans" if IS_LINUX else "Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)

    def _apply_calib() -> None:
        if not apply_target:
            return
        apply_calibration_files(npz_path, apply_target)
        messagebox.showinfo("已应用标定", f"已更新当前标定文件：\n{apply_target}\nWeb 扫描与 CLI 将立即使用该标定。")

    if apply_target:
        ttk.Button(top, text="设为当前扫描标定 (更新 stereo_calib.npz)", command=_apply_calib).pack(side=tk.RIGHT, padx=4)
    ttk.Button(top, text="关闭", command=win.destroy).pack(side=tk.RIGHT, padx=4)

    photo = tk.PhotoImage(data=ppm_buf.tobytes())
    lbl = ttk.Label(win, image=photo)
    lbl.image = photo
    lbl.pack(padx=8, pady=6)
    win.mainloop()


def calibrate_from_dir(
    folder: str,
    out_dir: str,
    *,
    rotate_left: str = "cw90",
    rotate_right: str = "ccw90",
    rectify_alpha: float = 0.5,
) -> int:
    """Offline calibration from saved left/*.png and right/*.png directories."""
    left_files = sorted(glob.glob(os.path.join(folder, "left", "*.png")))
    right_files = sorted(glob.glob(os.path.join(folder, "right", "*.png")))
    if len(left_files) != len(right_files) or not left_files:
        raise RuntimeError(f"在 {folder} 中未找到数量匹配的 left/*.png 与 right/*.png")

    board, detector = create_charuco_detector(CharucoSpec())
    samples: List[StereoDetection] = []
    last_imgs: Optional[Tuple[np.ndarray, np.ndarray]] = None
    img_size: Optional[Tuple[int, int]] = None

    for lp, rp in zip(left_files, right_files):
        gl_raw = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        gr_raw = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
        if gl_raw is None or gr_raw is None:
            continue
        gl = apply_rotation(gl_raw, rotate_left)
        gr = apply_rotation(gr_raw, rotate_right)
        img_size = (gl.shape[1], gl.shape[0])
        det = detect_stereo_charuco(gl, gr, detector)
        if det.num_common >= 12:
            samples.append(det)
            last_imgs = (gl, gr)
        print(f"{os.path.basename(lp)}: common={det.num_common}")

    if len(samples) < 8 or img_size is None or last_imgs is None:
        raise RuntimeError(f"有效标定图像对不足 ({len(samples)} < 8)")

    summary = run_stereo_calibration(
        samples,
        img_size,
        board,
        out_dir,
        rectify_alpha=rectify_alpha,
        rotate_left=rotate_left,
        rotate_right=rotate_right,
    )
    print("=== 标定结果 ===")
    for k in ("pairs_used", "pairs_dropped", "rms_left_px", "rms_right_px", "rms_stereo_px", "baseline_mm", "relative_euler_deg", "npz_path"):
        print(f"  {k}: {summary[k]}")
    return 0


class StereoCalibApp:
    """Interactive Tkinter GUI for camera tuning + automated hand-held ChArUco stereo calibration."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.spec = CharucoSpec()
        self.board, self.detector = create_charuco_detector(self.spec)

        self.session_dir = os.path.abspath(args.out_dir)
        os.makedirs(os.path.join(self.session_dir, "left"), exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "right"), exist_ok=True)

        if args.trigger_mode == "local":
            self.relay = LocalGpioTriggerClient(args.gpio, 0.001)
        else:
            udp_relay = UdpTriggerClient(args.relay_ip, args.relay_port)
            if not udp_relay.ping():
                raise RuntimeError(
                    f"无法连接 NanoPi-R6C 硬件触发中继 {args.relay_ip}:{args.relay_port}，请检查 trigger_relay 服务。"
                )
            self.relay = udp_relay

        self.cam_cfg = CameraConfig(
            left_ip=args.left_ip,
            right_ip=args.right_ip,
            host_ip=args.host_ip,
            exposure_us=args.exposure,
            gain_db=args.gain,
            binning=1,
            packet_delay_ticks=args.scpd,
        )
        self.rig = DualCameraSyncRig(self.cam_cfg)
        self.rig.open_and_start()

        self._cmd_q: queue.Queue[Tuple[str, Any]] = queue.Queue()
        self._frame_lock = threading.Lock()
        self._latest_packet: Optional[Dict[str, Any]] = None
        self._stop_flag = threading.Event()
        self._calib_result: Optional[Tuple[dict, np.ndarray, np.ndarray]] = None

        self.accepted: List[StereoDetection] = []
        self.saved_paths: List[Tuple[str, str]] = []
        self.last_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.image_size: Optional[Tuple[int, int]] = None
        self._photo: Optional[tk.PhotoImage] = None
        self._syncing_widgets = False
        self._auto_cap_enabled = True
        self._focus_aid_enabled = True
        self._disp_width = 1220

        self.root = tk.Tk()
        self.root.title("双目 ChArUco 自动标定与相机调参台 (MV-CS050-60GM)")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{min(1360, max(960, sw - 60))}x{min(880, max(660, sh - 80))}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._bind_keys()

        self._worker = threading.Thread(target=self._capture_loop, daemon=True)
        self._worker.start()
        self.root.after(30, self._ui_tick)

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self.root, padding=6)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        cam_frame = ttk.LabelFrame(ctrl, text="相机参数调节（标定前请先调好亮度与焦距并锁紧镜头）", padding=5)
        cam_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.exp_var = tk.IntVar(value=self.cam_cfg.exposure_us)
        self.gain_l_var = tk.DoubleVar(value=self.cam_cfg.gain_db)
        self.gain_r_var = tk.DoubleVar(value=self.cam_cfg.gain_db)
        self.link_gain_var = tk.BooleanVar(value=True)
        self.focus_aid_var = tk.BooleanVar(value=True)
        self.auto_cap_var = tk.BooleanVar(value=True)

        row_e = ttk.Frame(cam_frame)
        row_e.pack(fill=tk.X, pady=2)
        ttk.Label(row_e, text="曝光(us):", width=9).pack(side=tk.LEFT)
        self.exp_scale = tk.Scale(
            row_e, from_=500, to=60000, resolution=100, orient=tk.HORIZONTAL,
            variable=self.exp_var, command=lambda _v: self._on_exposure_changed(), length=220, showvalue=True
        )
        self.exp_scale.pack(side=tk.LEFT, padx=3)
        for label, delta in [("-5ms", -5000), ("-1ms", -1000), ("+1ms", 1000), ("+5ms", 5000)]:
            ttk.Button(row_e, text=label, width=5, command=lambda d=delta: self._nudge_exposure(d)).pack(side=tk.LEFT, padx=1)
        ttk.Separator(row_e, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)
        for label, val in [("800us", 800), ("15ms", 15000), ("30ms", 30000)]:
            ttk.Button(row_e, text=label, width=5, command=lambda v=val: self._set_exposure(v)).pack(side=tk.LEFT, padx=1)

        row_g = ttk.Frame(cam_frame)
        row_g.pack(fill=tk.X, pady=2)
        ttk.Label(row_g, text="左增益:", width=7).pack(side=tk.LEFT)
        self.gl_scale = tk.Scale(
            row_g, from_=0.0, to=12.7, resolution=0.1, orient=tk.HORIZONTAL,
            variable=self.gain_l_var, command=lambda _v: self._on_gain_changed("left"), length=130, showvalue=True
        )
        self.gl_scale.pack(side=tk.LEFT, padx=2)
        ttk.Button(row_g, text="-1", width=3, command=lambda: self._nudge_gain("left", -1.0)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row_g, text="+1", width=3, command=lambda: self._nudge_gain("left", 1.0)).pack(side=tk.LEFT, padx=1)

        ttk.Label(row_g, text=" 右增益:").pack(side=tk.LEFT)
        self.gr_scale = tk.Scale(
            row_g, from_=0.0, to=12.7, resolution=0.1, orient=tk.HORIZONTAL,
            variable=self.gain_r_var, command=lambda _v: self._on_gain_changed("right"), length=130, showvalue=True
        )
        self.gr_scale.pack(side=tk.LEFT, padx=2)
        ttk.Button(row_g, text="-1", width=3, command=lambda: self._nudge_gain("right", -1.0)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row_g, text="+1", width=3, command=lambda: self._nudge_gain("right", 1.0)).pack(side=tk.LEFT, padx=1)

        ttk.Checkbutton(row_g, text="联动", variable=self.link_gain_var).pack(side=tk.LEFT, padx=4)
        ttk.Button(row_g, text="自动亮度", command=self._auto_balance_brightness).pack(side=tk.LEFT, padx=2)
        ttk.Button(row_g, text="重置", command=self._reset_cam_params).pack(side=tk.LEFT, padx=2)

        act_frame = ttk.LabelFrame(ctrl, text="标定采集操作", padding=5)
        act_frame.pack(side=tk.RIGHT, fill=tk.Y)

        r1 = ttk.Frame(act_frame)
        r1.pack(fill=tk.X, pady=2)
        self.btn_auto = tk.Button(
            r1, text="自动采集中 (点击暂停)", bg="#1f7a3e", fg="white", width=19,
            command=self._toggle_auto_capture
        )
        self.btn_auto.pack(side=tk.LEFT, padx=2)
        ttk.Button(r1, text="手动拍 [Space]", command=lambda: self._cmd_q.put(("manual_cap", None))).pack(side=tk.LEFT, padx=2)
        ttk.Button(r1, text="撤销", command=self._undo_last).pack(side=tk.LEFT, padx=2)

        r2 = ttk.Frame(act_frame)
        r2.pack(fill=tk.X, pady=3)
        ttk.Checkbutton(
            r2,
            text="对焦辅助",
            variable=self.focus_aid_var,
            command=lambda: setattr(self, "_focus_aid_enabled", bool(self.focus_aid_var.get())),
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(r2, text="清空 [R]", command=self._reset_samples).pack(side=tk.LEFT, padx=2)
        self.btn_calib = tk.Button(
            r2, text="立即标定 [C]", bg="#2058a8", fg="white", width=12,
            command=self._trigger_calibrate
        )
        self.btn_calib.pack(side=tk.LEFT, padx=2)

        ui_font = ("Sans", 11, "bold") if IS_LINUX else ("Microsoft YaHei UI", 11, "bold")
        mono_font = ("Monospace", 10) if IS_LINUX else ("Consolas", 10)
        self.status_var = tk.StringVar(value="正在初始化相机与硬触发同步...")
        self.metrics_var = tk.StringVar(value="等待首帧...")
        stat = ttk.Frame(self.root, padding=(8, 2))
        stat.pack(fill=tk.X)
        ttk.Label(stat, textvariable=self.status_var, font=ui_font, foreground="#0a662a").pack(anchor=tk.W)
        ttk.Label(stat, textvariable=self.metrics_var, font=mono_font).pack(anchor=tk.W)

        self.video_label = ttk.Label(self.root)
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

    def _bind_keys(self) -> None:
        self.root.bind("<space>", lambda _e: self._cmd_q.put(("manual_cap", None)))
        self.root.bind("c", lambda _e: self._trigger_calibrate())
        self.root.bind("C", lambda _e: self._trigger_calibrate())
        self.root.bind("r", lambda _e: self._reset_samples())
        self.root.bind("R", lambda _e: self._reset_samples())
        self.root.bind("+", lambda _e: self._nudge_exposure(2000))
        self.root.bind("=", lambda _e: self._nudge_exposure(2000))
        self.root.bind("-", lambda _e: self._nudge_exposure(-2000))
        self.root.bind("q", lambda _e: self._on_close())
        self.root.bind("<Escape>", lambda _e: self._on_close())

    def _set_exposure(self, val: int) -> None:
        clamped = max(45, min(100000, int(val)))
        self._syncing_widgets = True
        self.exp_var.set(clamped)
        self._syncing_widgets = False
        self._cmd_q.put(("set_exposure", clamped))

    def _nudge_exposure(self, delta: int) -> None:
        self._set_exposure(self.exp_var.get() + delta)

    def _on_exposure_changed(self) -> None:
        if not self._syncing_widgets:
            self._cmd_q.put(("set_exposure", int(self.exp_var.get())))

    def _set_gain(self, side: str, val: float) -> None:
        clamped = round(max(0.0, min(12.78, float(val))), 2)
        self._syncing_widgets = True
        if self.link_gain_var.get():
            self.gain_l_var.set(clamped)
            self.gain_r_var.set(clamped)
            self._cmd_q.put(("set_gain", ("both", clamped)))
        else:
            if side == "left":
                self.gain_l_var.set(clamped)
            else:
                self.gain_r_var.set(clamped)
            self._cmd_q.put(("set_gain", (side, clamped)))
        self._syncing_widgets = False

    def _nudge_gain(self, side: str, delta: float) -> None:
        cur = self.gain_l_var.get() if side == "left" else self.gain_r_var.get()
        self._set_gain(side, cur + delta)

    def _on_gain_changed(self, side: str) -> None:
        if not self._syncing_widgets:
            val = self.gain_l_var.get() if side == "left" else self.gain_r_var.get()
            self._set_gain(side, val)

    def _reset_cam_params(self) -> None:
        self._set_exposure(15000)
        self._syncing_widgets = True
        self.gain_l_var.set(0.0)
        self.gain_r_var.set(0.0)
        self._syncing_widgets = False
        self._cmd_q.put(("set_gain", ("both", 0.0)))

    def _auto_balance_brightness(self) -> None:
        with self._frame_lock:
            pkt = self._latest_packet
        if pkt is None or "mean_l" not in pkt:
            return
        mean_l = float(pkt["mean_l"])
        mean_r = float(pkt["mean_r"])
        target = 110.0
        cur_exp = float(self.exp_var.get())
        avg_mean = max(3.0, 0.5 * (mean_l + mean_r))
        new_exp = int(max(500, min(45000, cur_exp * (target / avg_mean))))
        self._set_exposure(new_exp)

        if mean_l > 5 and mean_r > 5 and not self.link_gain_var.get():
            ratio = mean_l / mean_r
            db_diff = 20.0 * np.log10(max(0.25, min(4.0, ratio)))
            self._set_gain("right", max(0.0, self.gain_r_var.get() + db_diff))

    def _toggle_auto_capture(self) -> None:
        new_val = not self.auto_cap_var.get()
        self.auto_cap_var.set(new_val)
        self._auto_cap_enabled = new_val
        if new_val:
            self.btn_auto.configure(text="自动采集中 (点击暂停)", bg="#1f7a3e")
        else:
            self.btn_auto.configure(text="已暂停自动采集 (点击开启)", bg="#b36b00")

    def _undo_last(self) -> None:
        if not self.accepted:
            return
        self.accepted.pop()
        lp, rp = self.saved_paths.pop()
        for p in (lp, rp):
            if os.path.exists(p):
                os.remove(p)

    def _reset_samples(self) -> None:
        self.accepted.clear()
        for lp, rp in self.saved_paths:
            for p in (lp, rp):
                if os.path.exists(p):
                    os.remove(p)
        self.saved_paths.clear()

    def _trigger_calibrate(self) -> None:
        if len(self.accepted) < 10:
            messagebox.showwarning("样本不足", f"至少需要 10 组有效图像才能标定（当前 {len(self.accepted)} 组）。")
            return
        self._finish_calibration()

    def _capture_loop(self) -> None:
        prev_det: Optional[StereoDetection] = None
        steady_streak = 0
        last_capture_t = 0.0

        while not self._stop_flag.is_set():
            manual_req = False
            while not self._cmd_q.empty():
                cmd, val = self._cmd_q.get_nowait()
                if cmd == "set_exposure":
                    self.cam_cfg.exposure_us = val
                    self.rig.left.set_exposure_us(val)
                    self.rig.right.set_exposure_us(val)
                elif cmd == "set_gain":
                    side, db = val
                    if side in ("left", "both"):
                        self.rig.left.set_gain_db(db)
                    if side in ("right", "both"):
                        self.rig.right.set_gain_db(db)
                elif cmd == "manual_cap":
                    manual_req = True

            t0 = time.monotonic()
            try:
                self.relay.pulse()
                lf, rf = self.rig.get_pair(timeout_s=1.2)
            except Exception as exc:
                with self._frame_lock:
                    self._latest_packet = {"error": str(exc)}
                continue

            if not (lf.complete and rf.complete):
                continue

            gl = apply_rotation(lf.image, self.args.rotate_left)
            gr = apply_rotation(rf.image, self.args.rotate_right)
            self.image_size = (gl.shape[1], gl.shape[0])
            det = detect_stereo_charuco(gl, gr, self.detector)
            motion = corner_motion_px(prev_det, det) if prev_det is not None else 999.0
            prev_det = det

            enough = det.num_common >= self.args.min_corners
            sharp_ok = min(det.sharpness_left, det.sharpness_right) >= self.args.min_sharpness
            steady_ok = motion <= self.args.max_motion_px

            if enough and sharp_ok and steady_ok:
                steady_streak += 1
            else:
                steady_streak = 0

            novel_ok = is_pose_novel(det, self.accepted) if enough else False
            cooldown_ok = (time.monotonic() - last_capture_t) >= 0.8

            auto_trigger = (
                self._auto_cap_enabled
                and steady_streak >= 2
                and novel_ok
                and cooldown_ok
                and len(self.accepted) < self.args.target_pairs
            )

            flash = False
            if auto_trigger or (manual_req and det.num_common >= 12):
                idx = len(self.accepted) + 1
                lp = os.path.join(self.session_dir, "left", f"{idx:04d}.png")
                rp = os.path.join(self.session_dir, "right", f"{idx:04d}.png")
                cv2.imwrite(lp, lf.image)
                cv2.imwrite(rp, rf.image)
                self.accepted.append(det)
                self.saved_paths.append((lp, rp))
                self.last_pair = (gl.copy(), gr.copy())
                last_capture_t = time.monotonic()
                steady_streak = 0
                flash = True
                _beep(1250, 120)

            focus_l = center_sharpness(gl)
            focus_r = center_sharpness(gr)
            clip_l = float(np.mean(gl >= 252) * 100.0)
            clip_r = float(np.mean(gr >= 252) * 100.0)

            disp_w = self._disp_width
            vis_bgr = render_calib_preview_bgr(
                gl, gr, det, self.accepted,
                focus_aid=self._focus_aid_enabled, flash=flash, display_width=disp_w,
            )
            vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
            ok, ppm_buf = cv2.imencode(".ppm", vis_rgb)

            with self._frame_lock:
                self._latest_packet = {
                    "ppm": ppm_buf.tobytes() if ok else None,
                    "det": det,
                    "motion": motion,
                    "steady_streak": steady_streak,
                    "enough": enough,
                    "sharp_ok": sharp_ok,
                    "steady_ok": steady_ok,
                    "novel_ok": novel_ok,
                    "mean_l": float(gl.mean()),
                    "mean_r": float(gr.mean()),
                    "focus_l": focus_l,
                    "focus_r": focus_r,
                    "clip_l": clip_l,
                    "clip_r": clip_r,
                }

            dt = time.monotonic() - t0
            if dt < 0.05:
                time.sleep(0.05 - dt)

    def _ui_tick(self) -> None:
        if self._stop_flag.is_set():
            return

        w_cur = self.root.winfo_width()
        if w_cur > 100:
            self._disp_width = max(800, min(1320, w_cur - 30))

        with self._frame_lock:
            pkt = self._latest_packet

        if pkt is not None:
            if "error" in pkt:
                self.status_var.set(f"采图异常: {pkt['error']}")
            else:
                if pkt["ppm"] is not None:
                    self._photo = tk.PhotoImage(data=pkt["ppm"])
                    self.video_label.configure(image=self._photo)

                det: StereoDetection = pkt["det"]
                n_acc = len(self.accepted)
                guidance = grid_guidance(self.accepted)
                if not self.auto_cap_var.get():
                    state_msg = f"已暂停自动采集（可先对焦/调曝光） | 公共角点={det.num_common}"
                elif not pkt["enough"]:
                    state_msg = f"公共角点不足 ({det.num_common}/{self.args.min_corners}) | {guidance}"
                elif not pkt["sharp_ok"]:
                    state_msg = "画面偏模糊，请拿稳标定板或调短曝光"
                elif not pkt["steady_ok"]:
                    state_msg = f"移动中 ({pkt['motion']:.1f} px)，请停稳..."
                elif not pkt["novel_ok"]:
                    state_msg = f"当前位置角度已采过 -> {guidance}"
                else:
                    state_msg = f"请保持静止，正在锁定 ({pkt['steady_streak']}/2)..."

                self.status_var.set(f"已采 {n_acc}/{self.args.target_pairs} 组 | {state_msg}")
                self.metrics_var.set(
                    f"亮度 L={pkt['mean_l']:.1f} R={pkt['mean_r']:.1f} | "
                    f"过曝 L={pkt['clip_l']:.2f}% R={pkt['clip_r']:.2f}% | "
                    f"锐度 L={pkt['focus_l']:.0f} R={pkt['focus_r']:.0f} | "
                    f"角点 L={len(det.left_ids) if det.left_ids is not None else 0} "
                    f"R={len(det.right_ids) if det.right_ids is not None else 0} "
                    f"公共={det.num_common} 抖动={pkt['motion']:.1f}px"
                )

                if n_acc >= self.args.target_pairs:
                    self._finish_calibration()
                    return

        self.root.after(30, self._ui_tick)

    def _finish_calibration(self) -> None:
        self._stop_flag.set()
        self._worker.join(timeout=2.0)
        self.rig.close()
        self.relay.close()
        self.root.destroy()

        assert self.image_size is not None and self.last_pair is not None
        print(f"开始执行双目标定计算 ({len(self.accepted)} 组图像)...")
        summary = run_stereo_calibration(
            self.accepted,
            self.image_size,
            self.board,
            self.session_dir,
            rectify_alpha=self.args.alpha,
            rotate_left=self.args.rotate_left,
            rotate_right=self.args.rotate_right,
        )
        _beep(1800, 300)
        print("=== 双目标定完成 ===")
        for k in ("pairs_used", "pairs_dropped", "rms_left_px", "rms_right_px", "rms_stereo_px", "baseline_mm", "relative_euler_deg", "npz_path"):
            print(f"  {k}: {summary[k]}")
        self._calib_result = (summary, self.last_pair[0], self.last_pair[1])

    def _on_close(self) -> None:
        self._stop_flag.set()
        if hasattr(self, "_worker"):
            self._worker.join(timeout=2.0)
        try:
            self.rig.close()
        finally:
            self.relay.close()
        self.root.destroy()

    def run(self) -> int:
        self.root.mainloop()
        if self._calib_result is not None:
            summary, gl, gr = self._calib_result
            apply_target = self.args.apply_to
            _show_rectified_tk(gl, gr, summary["npz_path"], summary, apply_target)
        return 0


def main() -> int:
    default_host = "192.168.1.44" if IS_LINUX else "192.168.1.99"
    default_trig = "local" if IS_LINUX else "udp"
    default_out = os.path.join(BASE_DIR, "calib_result", time.strftime("calib_%Y%m%d_%H%M%S"))
    default_apply = os.path.join(BASE_DIR, "stereo_calib.npz") if IS_LINUX else None

    p = argparse.ArgumentParser(description="双目 ChArUco 自动手持标定程序 (支持 NanoPi-R6C 与 Windows)")
    p.add_argument("--host-ip", default=default_host, help="本机有线网卡 IP")
    p.add_argument("--left-ip", default="192.168.1.201")
    p.add_argument("--right-ip", default="192.168.1.202")
    p.add_argument("--trigger-mode", choices=["local", "udp"], default=default_trig, help="local=直接操作本机GPIO128, udp=请求NanoPi中继")
    p.add_argument("--gpio", type=int, default=128)
    p.add_argument("--relay-ip", default="192.168.1.44", help="NanoPi-R6C Pin7 UDP 中继 IP")
    p.add_argument("--relay-port", type=int, default=5005)
    p.add_argument("--exposure", type=int, default=15000, help="室内标定默认曝光 (us)")
    p.add_argument("--gain", type=float, default=0.0, help="默认增益 (dB)")
    p.add_argument("--scpd", type=int, default=9000, help="GigE 包间延迟 (10ns ticks)")
    p.add_argument("--target-pairs", type=int, default=20, help="自动采集目标组数")
    p.add_argument("--min-corners", type=int, default=18, help="自动采集最少公共角点数")
    p.add_argument("--min-sharpness", type=float, default=15.0, help="最低清晰度阈值")
    p.add_argument("--max-motion-px", type=float, default=3.5, help="防抖静止判定像素位移上限")
    p.add_argument("--out-dir", default=default_out)
    p.add_argument("--apply-to", default=default_apply, help="标定完成后提示一键覆盖应用的目标 stereo_calib.npz 路径")
    p.add_argument("--from-dir", default=None, help="离线重算已保存的标定目录")
    p.add_argument("--rotate-left", choices=["none", "cw90", "ccw90", "180"], default="cw90")
    p.add_argument("--rotate-right", choices=["none", "cw90", "ccw90", "180"], default="ccw90")
    p.add_argument("--alpha", type=float, default=0.5, help="stereoRectify alpha (0=裁剪无黑边, 1=保留全图)")
    args = p.parse_args()

    if args.from_dir:
        return calibrate_from_dir(
            args.from_dir,
            args.out_dir,
            rotate_left=args.rotate_left,
            rotate_right=args.rotate_right,
            rectify_alpha=args.alpha,
        )
    return StereoCalibApp(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
