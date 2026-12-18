"""Configuration dataclasses for NanoPi-R6C dual-camera laser line scanner."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import socket
from typing import Any, Dict, Optional, Tuple


SENSOR_WIDTH_FULL = 2448
SENSOR_HEIGHT_FULL = 2048

ROI_PRESETS: Dict[str, Dict[str, Any]] = {
    "dynamic_2448x512": {
        "binning": 1, "roi_width": 2448, "roi_height": 512,
        "min_interval_s": 1.0 / 60,
    },
    "roi_1224x1024": {
        "binning": 1,
        "roi_width": 1224,
        "roi_height": 1024,
        "min_interval_s": 0.0225,
    },
    "roi_1224x768": {
        "binning": 1,
        "roi_width": 1224,
        "roi_height": 768,
        "min_interval_s": 0.0175,
    },
    "roi_2448x1024": {
        "binning": 1,
        "roi_width": 2448,
        "roi_height": 1024,
        "min_interval_s": 0.0225,
    },
    "roi_1600x1024": {
        "binning": 1,
        "roi_width": 1600,
        "roi_height": 1024,
        "min_interval_s": 0.0225,
    },
    "bin2_full": {
        "binning": 2,
        "roi_width": None,
        "roi_height": None,
        "min_interval_s": 0.043,
    },
    "full_res": {
        "binning": 1,
        "roi_width": None,
        "roi_height": None,
        "min_interval_s": 0.044,
    },
}


def _read_iface_mtu(iface: Optional[str]) -> Optional[int]:
    """Read Linux sysfs MTU for `iface` when available, or return None."""
    if not iface:
        return None
    try:
        with open(f"/sys/class/net/{iface}/mtu", "r", encoding="ascii") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def resolve_route_src_ip(target_ip: str, fallback: str = "192.168.1.44") -> str:
    """Query Linux routing table for the local source IP used to reach `target_ip`."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((target_ip, 3956))
            ip = s.getsockname()[0]
            if ip and ip != "0.0.0.0":
                return ip
    except OSError:
        pass
    return fallback


@dataclass
class CameraConfig:
    """GigE Vision camera network, image, and trigger settings."""

    left_ip: str = "192.168.1.201"
    right_ip: str = "192.168.1.202"
    host_ip: str = "auto"  # "auto" picks eth0 (192.168.1.45) for left and eth1 (192.168.1.44) for right
    left_host_ip: Optional[str] = None
    right_host_ip: Optional[str] = None
    exposure_us: int = 800
    gain_db: float = 0.0
    binning: int = 2  # 1 = full pixel readout (supports hardware ROI), 2 = 2x2 pixel binning
    roi_width: Optional[int] = None   # None = full width for current binning
    roi_height: Optional[int] = None  # None = full height for current binning
    roi_offset_x: Optional[int] = None  # None = auto-center horizontally on sensor
    roi_offset_y: Optional[int] = None  # None = auto-center vertically on sensor
    packet_size: int = 1500
    left_packet_size: Optional[int] = None   # None = auto (8192B on jumbo-capable eth0/eth1, 1500B fallback)
    right_packet_size: Optional[int] = None  # None = auto (8192B on jumbo-capable eth0/eth1, 1500B fallback)
    jumbo_packet_size: int = 8192
    # Inter-packet delay in 100 MHz ticks (None = auto: 100 @ 8192B jumbo, 200-300 @ 1500B C++ RX)
    packet_delay_ticks: Optional[int] = None
    left_packet_delay_ticks: Optional[int] = None
    right_packet_delay_ticks: Optional[int] = None
    direct_jumbo_iface: str = "eth0"
    jumbo_ifaces: Tuple[str, ...] = ("eth0", "eth1")  # Both direct eth0 and switch eth1 pass 8192B jumbo frames
    trigger_source: str = "Line0"
    trigger_activation: str = "RisingEdge"
    debouncer_us: int = 20
    heartbeat_timeout_ms: int = 5000
    max_ts_skew_ms: float = 8.0

    def resolve_host_ip(self, side: str, target_ip: str) -> str:
        override = self.left_host_ip if side == "left" else self.right_host_ip
        if override:
            return override
        if self.host_ip and self.host_ip.lower() != "auto":
            return self.host_ip
        return resolve_route_src_ip(target_ip)

    def resolve_packet_size(self, side: str, iface: Optional[str] = None) -> int:
        override = self.left_packet_size if side == "left" else self.right_packet_size
        if override is not None:
            return int(override)
        jumbo_sz = int(self.jumbo_packet_size)
        mtu = _read_iface_mtu(iface)
        if mtu is not None and mtu < jumbo_sz:
            return min(int(self.packet_size), max(576, mtu))
        if iface and (
            iface in self.jumbo_ifaces
            or (self.direct_jumbo_iface and iface == self.direct_jumbo_iface)
            or (mtu is not None and mtu >= jumbo_sz)
        ):
            return jumbo_sz
        return int(self.packet_size)

    def active_pixel_count(self) -> int:
        """Return effective per-camera pixel count after binning and ROI."""
        b = 2 if int(self.binning) == 2 else 1
        max_w = SENSOR_WIDTH_FULL // b
        max_h = SENSOR_HEIGHT_FULL // b
        w = min(max_w, max(1, int(self.roi_width))) if self.roi_width is not None else max_w
        h = min(max_h, max(1, int(self.roi_height))) if self.roi_height is not None else max_h
        return int(w) * int(h)

    def resolve_roi(
        self,
        width_max: int,
        height_max: int,
        inc_w: int = 4,
        inc_h: int = 2,
        min_w: int = 32,
        min_h: int = 4,
    ) -> Tuple[int, int, int, int]:
        """Resolve step-aligned (width, height, offset_x, offset_y), auto-centering omitted offsets."""
        iw = max(1, int(inc_w))
        ih = max(1, int(inc_h))
        wmax = int(width_max)
        hmax = int(height_max)

        if self.roi_width is None:
            w = wmax
        else:
            w = max(int(min_w), min(wmax, int(self.roi_width)))
            w -= w % iw
            w = max(min(wmax, int(min_w)), w)

        if self.roi_height is None:
            h = hmax
        else:
            h = max(int(min_h), min(hmax, int(self.roi_height)))
            h -= h % ih
            h = max(min(hmax, int(min_h)), h)

        if self.roi_offset_x is None:
            ox = max(0, (wmax - w) // 2)
        else:
            ox = max(0, min(wmax - w, int(self.roi_offset_x)))
        ox -= ox % iw

        if self.roi_offset_y is None:
            oy = max(0, (hmax - h) // 2)
        else:
            oy = max(0, min(hmax - h, int(self.roi_offset_y)))
        oy -= oy % ih
        return w, h, ox, oy

    def recommended_min_interval_s(self) -> float:
        """Return safe lossless trigger interval bounded by sensor row readout and GigE jumbo wire rate."""
        b = 2 if int(self.binning) == 2 else 1
        max_h = SENSOR_HEIGHT_FULL // b
        h = min(max_h, int(self.roi_height)) if self.roi_height is not None else max_h
        h_sensor = h * b
        px = self.active_pixel_count()
        sensor_period_s = (0.00215 + h_sensor * 0.0000192) * 1.035
        has_1500_override = (
            (self.left_packet_size is not None and int(self.left_packet_size) < 4000)
            or (self.right_packet_size is not None and int(self.right_packet_size) < 4000)
        )
        wire_bps = 95_000_000.0 if has_1500_override else 114_000_000.0
        return round(max(0.012, sensor_period_s, px / wire_bps), 4)

    def resolve_packet_delay(self, side: str, iface: Optional[str] = None, packet_size: Optional[int] = None) -> int:
        override = self.left_packet_delay_ticks if side == "left" else self.right_packet_delay_ticks
        if override is not None:
            return int(override)
        if self.packet_delay_ticks is not None:
            return int(self.packet_delay_ticks)
        pkt = int(packet_size) if packet_size is not None else self.resolve_packet_size(side, iface)
        if pkt >= 4000:
            return 100
        px = self.active_pixel_count()
        return 300 if px > 2_500_000 else 200


def timed_period_s(mode: str) -> float:
    """Validated fixed periods. Bin2 has a shorter minimum than the angular guard."""
    return .04125 if mode == "bin2_full" else float(ROI_PRESETS[mode]["min_interval_s"])


def check_timed_roi(mode: str, roi: Dict[str, Any]) -> None:
    preset = ROI_PRESETS[mode]
    b = int(preset["binning"])
    width = preset["roi_width"] or SENSOR_WIDTH_FULL // b
    height = preset["roi_height"] or SENSOR_HEIGHT_FULL // b
    period = timed_period_s(mode)
    for side in ("left", "right"):
        actual = roi[side]
        if (actual["width"], actual["height"], roi["binning"]) != (width, height, b):
            raise ValueError(f"{side} 实际 ROI 与所选等时预设不一致")
        if not actual["resulting_fps"] >= 1 / period:
            raise ValueError(f"{side} 相机帧率不足，当前预设需要 {1/period:.2f} fps")


def camera_config_from_params(params: Dict[str, Any]) -> Tuple[CameraConfig, float]:
    """Build CameraConfig and default min_interval_s from preset `camera_mode` or raw ROI params."""
    exp = int(params.get("exposure_us", 800))
    gain = float(params.get("gain_db", 0.0))
    mode = str(params.get("camera_mode", "")).strip()

    def _opt_int(key: str) -> Optional[int]:
        v = params.get(key)
        if v is None or str(v).strip() == "":
            return None
        val = int(v)
        return None if val < 0 else val

    if mode in ROI_PRESETS:
        p = ROI_PRESETS[mode]
        cfg = CameraConfig(
            exposure_us=exp,
            gain_db=gain,
            binning=int(p["binning"]),
            roi_width=p["roi_width"],
            roi_height=p["roi_height"],
        )
        return cfg, float(p["min_interval_s"])

    binning = int(params.get("binning", 2))
    cfg = CameraConfig(
        exposure_us=exp,
        gain_db=gain,
        binning=binning,
        roi_width=_opt_int("roi_width"),
        roi_height=_opt_int("roi_height"),
        roi_offset_x=_opt_int("roi_offset_x"),
        roi_offset_y=_opt_int("roi_offset_y"),
    )
    return cfg, cfg.recommended_min_interval_s()


@dataclass
class TriggerConfig:
    """NanoPi-R6C GPIO trigger output settings."""

    gpio_num: int = 128  # Physical Pin 7 (PIN_07 / GPIO4_A0)
    pulse_width_s: float = 0.0003


@dataclass
class LaserTtlConfig:
    """NanoPi-R6C Pin 11 TTL laser enable output settings."""

    gpio_num: int = 129  # Physical Pin 11 (PIN_11 / GPIO4_A1): 3.3V HIGH=ON, 0V LOW=OFF
    warmup_s: float = 0.05


@dataclass
class SweepConfig:
    """DM-J4310-2EC oscillating scan parameters."""

    channel: str = "can0"
    motor_id: int = 1
    feedback_id: int = 0
    motor_type: str = "4310"
    left_deg: float = -15.0
    right_deg: float = 15.0
    speed_rad_s: float = 0.025
    torque_limit: float = 0.8
    cycles: int = 1
    step_deg: float = 0.06
    control_mode: str = "MIT_SERVO"  # MIT_SERVO (C++ 1000Hz Kp=400/Kd=1.2/Ki=3) | POS_VEL | VEL
    tune_preset: str = "low_speed"
    servo_kp: float = 400.0
    servo_kd: float = 1.2
    servo_ki_torq: float = 3.0
    servo_torq_ff_limit: float = 0.35
    dwell_sec: float = 0.18
    dm_repo_dir: str = "/home/pi/dm-j4310-socketcan"


@dataclass
class ScanConfig:
    """Top-level scan session configuration."""

    output_dir: str = "/home/pi/scans"
    camera: CameraConfig = field(default_factory=CameraConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    laser: LaserTtlConfig = field(default_factory=LaserTtlConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
