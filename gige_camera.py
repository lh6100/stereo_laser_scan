"""Pure-Python GigE Vision (GVCP + GVSP) synchronized dual-camera capture driver."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import os
import queue
import socket
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import CameraConfig

# GigE Vision Bootstrap & Hikrobot MV-CS050-60GM GenICam Register Addresses
REG_HEARTBEAT_TIMEOUT = 0x0938
REG_TICK_FREQ_HI = 0x093C
REG_TICK_FREQ_LO = 0x0940
REG_CCP = 0x0A00
REG_SCP0 = 0x0D00
REG_SCPS0 = 0x0D04
REG_SCPD0 = 0x0D08
REG_SCDA0 = 0x0D18

REG_WIDTH_MAX = 0x00030310
REG_HEIGHT_MAX = 0x00030314
REG_WIDTH_MIN = 0x00010184
REG_HEIGHT_MIN = 0x00010188
REG_HUNIT = 0x00010190
REG_VUNIT = 0x00010194
REG_WIDTH = 0x00030360
REG_HEIGHT = 0x000303A0
REG_OFFSET_X = 0x000303E0
REG_OFFSET_Y = 0x00030420
REG_BINNING = 0x000304A0
REG_PIXEL_FORMAT = 0x00030610
REG_PAYLOAD_SIZE = 0x00031900

REG_ACQ_MODE = 0x00030800
REG_ACQ_START = 0x00030804
REG_ACQ_STOP = 0x00030808
REG_RESULTING_FPS = 0x00030824
REG_TRIGGER_SELECTOR = 0x00030844
REG_TRIGGER_MODE = 0x00030840
REG_TRIGGER_SOURCE_FS = 0x000308CC
REG_TRIGGER_ACTIVATION_FS = 0x0003090C

REG_EXPOSURE_TIME = 0x00030B04
REG_EXPOSURE_AUTO = 0x00030B08
REG_GAIN_ABS = 0x00031200
REG_GAIN_AUTO = 0x00031220
REG_LINE0_DEBOUNCER = 0x00030F20

GAIN_OFFSET = 64
GAIN_STEP_DB = 0.0359
GAIN_RAW_MIN = 64
GAIN_RAW_MAX = 420

PIXEL_FORMAT_MONO8 = 0x01080001
TRIGGER_SOURCES = {"Line0": 0, "Line1": 1, "Line2": 2, "Software": 7}
TRIGGER_ACTIVATIONS = {"RisingEdge": 0, "FallingEdge": 1, "LevelHigh": 2, "LevelLow": 3}

_SO_BINDTODEVICE = getattr(socket, "SO_BINDTODEVICE", 25)


class _GigeFrameMeta(ct.Structure):
    _fields_ = [
        ("block_id", ct.c_uint64),
        ("timestamp_ns", ct.c_uint64),
        ("received_monotonic", ct.c_double),
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
        ("received_packets", ct.c_uint32),
        ("expected_packets", ct.c_uint32),
        ("complete", ct.c_uint32),
        ("offset_y", ct.c_uint32),
    ]


def use_native_rx_backend() -> bool:
    """Use C++ zero-GIL GVSP UDP receiver when libstereo_gige_rx.so is available."""
    backend = os.environ.get("STEREO_GIGE_RX_BACKEND", "").strip().lower()
    if backend == "python":
        return False
    if backend == "cpp":
        return True
    return os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_gige_rx.so"))


@lru_cache(maxsize=1)
def _load_rx_library():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_gige_rx.so")
    lib = ct.CDLL(lib_path)
    lib.gige_rx_start.argtypes = [ct.c_int, ct.c_int, ct.c_uint64, ct.c_uint32, ct.c_uint32, ct.c_int]
    lib.gige_rx_start.restype = ct.c_void_p
    lib.gige_rx_pop.argtypes = [
        ct.c_void_p,
        ct.POINTER(_GigeFrameMeta),
        ct.POINTER(ct.c_uint8),
        ct.c_int,
        ct.c_int,
    ]
    lib.gige_rx_pop.restype = ct.c_int
    lib.gige_rx_flush.argtypes = [ct.c_void_p]
    lib.gige_rx_flush.restype = None
    lib.gige_rx_get_stats.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_uint64),
    ]
    lib.gige_rx_get_stats.restype = None
    lib.gige_rx_request_stop.argtypes = [ct.c_void_p]
    lib.gige_rx_request_stop.restype = None
    lib.gige_rx_destroy.argtypes = [ct.c_void_p]
    lib.gige_rx_destroy.restype = None
    return lib


def _list_ipv4_ifaces() -> List[Tuple[str, str]]:
    """Return [(iface_name, ipv4_str), ...] for UP Ethernet interfaces on this Linux host."""
    out: List[Tuple[str, str]] = []
    net_dir = "/sys/class/net"
    if not os.path.isdir(net_dir):
        return out
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for name in sorted(os.listdir(net_dir)):
            if name == "lo" or name.startswith(("can", "docker", "veth", "br-")):
                continue
            try:
                with open(os.path.join(net_dir, name, "operstate"), "r", encoding="ascii") as f:
                    if f.read().strip().lower() not in ("up", "unknown"):
                        continue
            except OSError:
                continue
            try:
                ifreq = struct.pack("256s", name.encode("ascii")[:15])
                res = fcntl.ioctl(probe.fileno(), 0x8915, ifreq)  # SIOCGIFADDR
                ip = socket.inet_ntoa(res[20:24])
                if ip and not ip.startswith("127."):
                    out.append((name, ip))
            except OSError:
                continue
    finally:
        probe.close()
    return out


def discover_camera_interfaces(target_ips: Tuple[str, ...], timeout_s: float = 0.35) -> Dict[str, Tuple[str, str]]:
    """Broadcast GVCP DISCOVERY_CMD per interface to map camera_ip -> (iface_name, host_ip)."""
    targets = set(target_ips)
    mapping: Dict[str, Tuple[str, str]] = {}
    ifaces = _list_ipv4_ifaces()
    if not ifaces:
        return mapping

    disc_pkt = struct.pack("!BBHHH", 0x42, 0x01, 0x0002, 0, 1)
    socks: List[Tuple[str, str, socket.socket]] = []
    try:
        for idx, (iface, host_ip) in enumerate(ifaces):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                s.setsockopt(socket.SOL_SOCKET, _SO_BINDTODEVICE, iface.encode("ascii"))
                s.bind((host_ip, 0))
                s.settimeout(0.05)
                pkt = struct.pack("!BBHHH", 0x42, 0x01, 0x0002, 0, idx + 1) if idx else disc_pkt
                s.sendto(pkt, ("255.255.255.255", 3956))
                socks.append((iface, host_ip, s))
            except OSError:
                s.close()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not targets.issubset(mapping.keys()):
            for iface, host_ip, s in socks:
                try:
                    data, addr = s.recvfrom(1024)
                    cam_ip = addr[0]
                    if cam_ip in targets or not mapping.get(cam_ip):
                        if len(data) >= 48:
                            dev_ip = socket.inet_ntoa(data[44:48])
                            if dev_ip and dev_ip != "0.0.0.0":
                                cam_ip = dev_ip
                        mapping[cam_ip] = (iface, host_ip)
                except socket.timeout:
                    continue
                except OSError:
                    continue
    finally:
        for _, _, s in socks:
            s.close()
    return mapping


@dataclass
class CapturedFrame:
    """Single assembled image frame from one GigE Vision camera."""

    camera_name: str
    block_id: int
    timestamp_ns: int
    received_monotonic: float
    width: int
    height: int
    image: np.ndarray
    received_packets: int
    expected_packets: int
    complete: bool


class GigECamera:
    """Controls and streams one Hikrobot MV-CS050-60GM camera via GVCP + GVSP."""

    def __init__(
        self,
        name: str,
        ip: str,
        cfg: CameraConfig,
        *,
        host_ip: Optional[str] = None,
        iface: Optional[str] = None,
        packet_size: Optional[int] = None,
        packet_delay_ticks: Optional[int] = None,
    ) -> None:
        self.name = name
        self.ip = ip
        self.cfg = cfg
        self.iface: Optional[str] = iface
        self.host_ip = host_ip or cfg.resolve_host_ip(name, ip)
        self.packet_size = int(packet_size if packet_size is not None else cfg.resolve_packet_size(name, iface))
        self.packet_delay_ticks = int(
            packet_delay_ticks
            if packet_delay_ticks is not None
            else cfg.resolve_packet_delay(name, iface, self.packet_size)
        )
        self._explicit_pkt = packet_size is not None
        self._explicit_scpd = packet_delay_ticks is not None

        self._ctrl_sock: Optional[socket.socket] = None
        self._rx_sock: Optional[socket.socket] = None
        self._ctrl_lock = threading.Lock()
        self._req_id = 0
        self._tick_freq = 100_000_000

        self.width = 0
        self.height = 0
        self.offset_x = 0
        self.offset_y = 0
        self.sensor_width_max = 0
        self.sensor_height_max = 0
        self.resulting_fps = 0.0
        self.payload_size = 0

        self.frames: queue.Queue[CapturedFrame] = queue.Queue(maxsize=128)
        self.frames_completed = 0
        self.frames_incomplete = 0
        self.frames_dropped_stale = 0

        self._stop_event = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None
        self._hb_thread: Optional[threading.Thread] = None
        self._native_rx_lib: Any = None
        self._native_rx_handle: Optional[int] = None
        self._streaming = False

    def _gvcp(self, cmd: int, payload: bytes) -> bytes:
        assert self._ctrl_sock is not None
        with self._ctrl_lock:
            self._req_id = (self._req_id + 1) & 0xFFFF or 1
            rid = self._req_id
            pkt = struct.pack("!BBHHH", 0x42, 0x01, cmd, len(payload), rid) + payload
            for attempt in range(3):
                self._ctrl_sock.sendto(pkt, (self.ip, 3956))
                try:
                    data, _ = self._ctrl_sock.recvfrom(2048)
                    st, _, ack_len, ack_id = struct.unpack("!HHHH", data[:8])
                    if ack_id != rid:
                        continue
                    if st != 0:
                        raise RuntimeError(f"[{self.name}] GVCP cmd=0x{cmd:04x} status=0x{st:04x}")
                    return data[8 : 8 + ack_len]
                except socket.timeout:
                    if attempt == 2:
                        raise TimeoutError(f"[{self.name}] GVCP cmd=0x{cmd:04x} timeout")
        raise RuntimeError(f"[{self.name}] GVCP unreachable")

    def read_reg(self, addr: int) -> int:
        body = self._gvcp(0x0080, struct.pack("!I", addr))
        return struct.unpack("!I", body[:4])[0]

    def write_reg(self, addr: int, val: int) -> None:
        self._gvcp(0x0082, struct.pack("!II", addr, val & 0xFFFFFFFF))

    def set_exposure_us(self, exposure_us: int) -> int:
        """Set manual exposure time in microseconds (clamped to hardware range)."""
        clamped = max(45, min(9_958_371, int(round(exposure_us))))
        self.write_reg(REG_EXPOSURE_TIME, clamped)
        return clamped

    def set_gain_db(self, gain_db: float) -> float:
        """Set manual analog gain in dB using MV-CS050-60GM conversion formula."""
        raw = int(round(float(gain_db) / GAIN_STEP_DB + GAIN_OFFSET))
        raw = max(GAIN_RAW_MIN, min(GAIN_RAW_MAX, raw))
        self.write_reg(REG_GAIN_ABS, raw)
        return round(GAIN_STEP_DB * (raw - GAIN_OFFSET), 2)

    def flush_frames(self) -> int:
        """Discard any buffered frames from queue (and C++ RX ring if active)."""
        if self._native_rx_handle is not None and self._native_rx_lib is not None:
            self._native_rx_lib.gige_rx_flush(self._native_rx_handle)
        dropped = 0
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        return dropped

    def configure_link(self, iface: Optional[str], host_ip: Optional[str] = None) -> None:
        """Apply discovered NIC, local source IP, and link-appropriate packet size/delay."""
        self.iface = iface
        has_host_override = bool(self.cfg.left_host_ip if self.name == "left" else self.cfg.right_host_ip)
        if host_ip and not has_host_override:
            self.host_ip = host_ip
        if not self._explicit_pkt:
            self.packet_size = self.cfg.resolve_packet_size(self.name, self.iface)
        if not self._explicit_scpd:
            self.packet_delay_ticks = self.cfg.resolve_packet_delay(self.name, self.iface, self.packet_size)

    def connect(self) -> None:
        """Open sockets, acquire exclusive CCP control, and configure image & trigger settings."""
        self._ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if self.iface:
            self._ctrl_sock.setsockopt(socket.SOL_SOCKET, _SO_BINDTODEVICE, self.iface.encode("ascii"))
        self._ctrl_sock.bind((self.host_ip, 0))
        self._ctrl_sock.settimeout(1.0)

        self._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Allow full-resolution bursts during writeback. Linux caps this at rmem_max.
        self._rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 25 * 1024 * 1024)
        if self.iface:
            self._rx_sock.setsockopt(socket.SOL_SOCKET, _SO_BINDTODEVICE, self.iface.encode("ascii"))
        self._rx_sock.bind((self.host_ip, 0))
        self._rx_sock.settimeout(0.2)

        self.write_reg(REG_CCP, 2)
        self.write_reg(REG_HEARTBEAT_TIMEOUT, self.cfg.heartbeat_timeout_ms)

        freq_hi = self.read_reg(REG_TICK_FREQ_HI)
        freq_lo = self.read_reg(REG_TICK_FREQ_LO)
        self._tick_freq = (freq_hi << 32) | freq_lo or 100_000_000

        # Ensure acquisition is stopped before configuring parameters
        self.write_reg(REG_ACQ_STOP, 0)

        # Configure stream channel per link (e.g., 8192B jumbo frames on jumbo-capable eth0/eth1, 1500B fallback)
        rx_port = self._rx_sock.getsockname()[1]
        host_u32 = struct.unpack("!I", socket.inet_aton(self.host_ip))[0]
        self.write_reg(REG_SCDA0, host_u32)
        self.write_reg(REG_SCPS0, 0x40000000 | self.packet_size)
        self.write_reg(REG_SCPD0, self.packet_delay_ticks)
        self.write_reg(REG_SCP0, rx_port)

        # Hardware binning (1x1 or 2x2), ROI crop/offset, and manual exposure/gain
        bin_factor = 2 if int(self.cfg.binning) == 2 else 1
        self.write_reg(REG_BINNING, (bin_factor << 16) | bin_factor)
        self.write_reg(REG_PIXEL_FORMAT, PIXEL_FORMAT_MONO8)
        self.write_reg(REG_OFFSET_X, 0)
        self.write_reg(REG_OFFSET_Y, 0)
        wmax = self.read_reg(REG_WIDTH_MAX)
        hmax = self.read_reg(REG_HEIGHT_MAX)
        if wmax > 0 and hmax > 0:
            inc_w = self.read_reg(REG_HUNIT) or 4
            inc_h = self.read_reg(REG_VUNIT) or 2
            min_w = self.read_reg(REG_WIDTH_MIN) or 32
            min_h = self.read_reg(REG_HEIGHT_MIN) or 4
            roi_w, roi_h, roi_ox, roi_oy = self.cfg.resolve_roi(wmax, hmax, inc_w, inc_h, min_w, min_h)
            self.write_reg(REG_WIDTH, roi_w)
            self.write_reg(REG_HEIGHT, roi_h)
            self.write_reg(REG_OFFSET_X, roi_ox)
            self.write_reg(REG_OFFSET_Y, roi_oy)
            self.sensor_width_max = int(wmax)
            self.sensor_height_max = int(hmax)
        self.write_reg(REG_EXPOSURE_AUTO, 0)
        self.set_exposure_us(self.cfg.exposure_us)
        self.write_reg(REG_GAIN_AUTO, 0)
        self.set_gain_db(self.cfg.gain_db)

        self.width = self.read_reg(REG_WIDTH)
        self.height = self.read_reg(REG_HEIGHT)
        self.offset_x = self.read_reg(REG_OFFSET_X)
        self.offset_y = self.read_reg(REG_OFFSET_Y)
        self.payload_size = self.read_reg(REG_PAYLOAD_SIZE)
        fps_raw = self.read_reg(REG_RESULTING_FPS)
        self.resulting_fps = round(fps_raw / 10000.0, 2) if fps_raw > 0 else 0.0

        # Configure hardware trigger on FrameStart
        self.write_reg(REG_ACQ_MODE, 2)  # Continuous
        self.write_reg(REG_TRIGGER_SELECTOR, 3)  # FrameStart
        tm = self.read_reg(REG_TRIGGER_MODE)
        self.write_reg(REG_TRIGGER_MODE, tm | (1 << 3))
        self.write_reg(REG_TRIGGER_SOURCE_FS, TRIGGER_SOURCES[self.cfg.trigger_source])
        self.write_reg(REG_TRIGGER_ACTIVATION_FS, TRIGGER_ACTIVATIONS[self.cfg.trigger_activation])
        self.write_reg(REG_LINE0_DEBOUNCER, int(self.cfg.debouncer_us))

        self._stop_event.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

    def _heartbeat_loop(self) -> None:
        interval = max(0.5, (self.cfg.heartbeat_timeout_ms / 1000.0) / 3.0)
        while not self._stop_event.wait(interval):
            try:
                self.read_reg(REG_CCP)
            except Exception:
                if self._stop_event.is_set():
                    break

    def start_acquisition(self) -> None:
        """Start GVSP receive worker and enable camera acquisition."""
        self.flush_frames()
        self.frames_completed = 0
        self.frames_incomplete = 0
        self.frames_dropped_stale = 0
        self._streaming = True
        started_native = False
        if use_native_rx_backend() and self._rx_sock is not None and hasattr(self._rx_sock, "fileno"):
            try:
                lib = _load_rx_library()
                fd = int(self._rx_sock.fileno())
                handle = lib.gige_rx_start(
                    fd,
                    int(self.packet_size),
                    int(self._tick_freq),
                    int(self.width),
                    int(self.height),
                    8 if getattr(self, "engine_consumer", False) else 128,
                )
                if handle:
                    self._native_rx_lib = lib
                    self._native_rx_handle = handle
                    if not getattr(self, "engine_consumer", False):
                        self._rx_thread = threading.Thread(target=self._rx_native_feeder, daemon=True)
                        self._rx_thread.start()
                    started_native = True
            except Exception:
                self._native_rx_lib = None
                self._native_rx_handle = None
        if not started_native and getattr(self, "engine_consumer", False):
            raise RuntimeError("V2 requires native GigE")
        if not started_native:
            self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
            self._rx_thread.start()
        self.write_reg(REG_ACQ_START, 1)

    def stop_acquisition(self) -> None:
        """Stop camera acquisition and join receive worker."""
        if not self._streaming:
            return
        self._streaming = False
        try:
            self.write_reg(REG_ACQ_STOP, 0)
        except Exception:
            pass
        if self._native_rx_handle is not None and self._native_rx_lib is not None:
            self._native_rx_lib.gige_rx_request_stop(self._native_rx_handle)
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.5)
            self._rx_thread = None
        if self._native_rx_handle is not None and self._native_rx_lib is not None:
            self._native_rx_lib.gige_rx_destroy(self._native_rx_handle)
            self._native_rx_handle = None

    def _enqueue_frame(self, frame: CapturedFrame) -> None:
        try:
            self.frames.put_nowait(frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(frame)

    def _sync_native_stale(self) -> None:
        if self._native_rx_handle is None or self._native_rx_lib is None:
            return
        c_done = ct.c_uint64(0)
        c_inc = ct.c_uint64(0)
        c_stale = ct.c_uint64(0)
        self._native_rx_lib.gige_rx_get_stats(
            self._native_rx_handle, ct.byref(c_done), ct.byref(c_inc), ct.byref(c_stale),
        )
        self.frames_dropped_stale = int(c_stale.value)

    def _rx_native_feeder(self) -> None:
        lib = self._native_rx_lib
        handle = self._native_rx_handle
        assert lib is not None and handle is not None
        meta = _GigeFrameMeta()
        cap = max(512 * 1024, int(self.width) * int(self.height))
        scratch = np.empty(cap, dtype=np.uint8)
        stale_tick = 0
        while self._streaming and not self._stop_event.is_set():
            ptr = scratch.ctypes.data_as(ct.POINTER(ct.c_uint8))
            rc = lib.gige_rx_pop(handle, ct.byref(meta), ptr, int(scratch.size), 100)
            if rc == 0:
                stale_tick += 1
                if stale_tick >= 3:
                    stale_tick = 0
                    self._sync_native_stale()
                continue
            if rc == -2:
                need = int(meta.width) * int(meta.height)
                if need > scratch.size:
                    scratch = np.empty(need, dtype=np.uint8)
                continue
            if rc < 0:
                break
            w, h = int(meta.width), int(meta.height)
            img = scratch[: w * h].reshape((h, w)).copy()
            complete = bool(meta.complete)
            if complete:
                self.frames_completed += 1
            else:
                self.frames_incomplete += 1
            self._sync_native_stale()
            self._enqueue_frame(
                CapturedFrame(
                    camera_name=self.name,
                    block_id=int(meta.block_id),
                    timestamp_ns=int(meta.timestamp_ns),
                    received_monotonic=float(meta.received_monotonic),
                    width=w,
                    height=h,
                    image=img,
                    received_packets=int(meta.received_packets),
                    expected_packets=int(meta.expected_packets),
                    complete=complete,
                )
            )
        self._sync_native_stale()

    def _rx_loop(self) -> None:
        assert self._rx_sock is not None
        active: Dict[int, dict] = {}
        chunk_stride = self.packet_size - 28 - 8
        rx_buf = bytearray(max(2048, self.packet_size + 128))
        rx_view = memoryview(rx_buf)

        while self._streaming and not self._stop_event.is_set():
            try:
                nbytes, _ = self._rx_sock.recvfrom_into(rx_buf)
            except socket.timeout:
                continue
            except OSError:
                break

            if nbytes < 8:
                continue

            fmt_byte = rx_buf[4]
            ei = (fmt_byte & 0x80) != 0
            fmt = fmt_byte & 0x0F
            if ei:
                if nbytes < 20:
                    continue
                block_id = struct.unpack("!Q", rx_view[8:16])[0]
                pkt_id = struct.unpack("!I", rx_view[16:20])[0]
                hdr_len = 20
            else:
                block_id = struct.unpack("!H", rx_view[2:4])[0]
                pkt_id = int.from_bytes(rx_view[5:8], "big")
                hdr_len = 8

            if fmt == 1 and nbytes >= hdr_len + 32:  # Data Leader
                ts_hi, ts_lo, _, sx, sy = struct.unpack("!IIIII", rx_view[hdr_len + 4 : hdr_len + 24])
                ts_ticks = (ts_hi << 32) | ts_lo
                ts_ns = int(ts_ticks * 1_000_000_000 // self._tick_freq)
                w = sx or self.width
                h = sy or self.height
                active[block_id] = {
                    "buf": bytearray(w * h),
                    "w": w,
                    "h": h,
                    "ts_ns": ts_ns,
                    "t_rx": time.monotonic(),
                    "pkt_count": 0,
                }
                if len(active) > 4:
                    oldest = sorted(active.keys())[0]
                    if oldest != block_id:
                        active.pop(oldest, None)
                        self.frames_dropped_stale += 1

            elif fmt == 3:  # Data Payload
                st = active.get(block_id)
                if st is None:
                    continue
                payload_len = nbytes - hdr_len
                offset = (pkt_id - 1) * chunk_stride
                buf = st["buf"]
                if 0 <= offset < len(buf):
                    copy_len = min(payload_len, len(buf) - offset)
                    buf[offset : offset + copy_len] = rx_view[hdr_len : hdr_len + copy_len]
                st["pkt_count"] += 1

            elif fmt == 2:  # Data Trailer
                st = active.pop(block_id, None)
                if st is None:
                    continue
                w, h = st["w"], st["h"]
                exp_pkts = (w * h + chunk_stride - 1) // chunk_stride
                complete = st["pkt_count"] >= exp_pkts
                if complete:
                    self.frames_completed += 1
                else:
                    self.frames_incomplete += 1
                img = np.frombuffer(st["buf"], dtype=np.uint8).reshape((h, w)).copy()
                self._enqueue_frame(
                    CapturedFrame(
                        camera_name=self.name,
                        block_id=block_id,
                        timestamp_ns=st["ts_ns"],
                        received_monotonic=st["t_rx"],
                        width=w,
                        height=h,
                        image=img,
                        received_packets=st["pkt_count"],
                        expected_packets=exp_pkts,
                        complete=complete,
                    )
                )

    def close(self) -> None:
        """Stop streaming, restore trigger off, and release exclusive CCP."""
        self.stop_acquisition()
        self._stop_event.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=1.0)
            self._hb_thread = None

        if self._ctrl_sock is not None:
            try:
                tm = self.read_reg(REG_TRIGGER_MODE)
                self.write_reg(REG_TRIGGER_MODE, tm & ~(1 << 3))
                self.write_reg(REG_OFFSET_X, 0)
                self.write_reg(REG_OFFSET_Y, 0)
                self.write_reg(REG_BINNING, 0x00010001)
                wmax = self.read_reg(REG_WIDTH_MAX)
                hmax = self.read_reg(REG_HEIGHT_MAX)
                if wmax > 0 and hmax > 0:
                    self.write_reg(REG_WIDTH, wmax)
                    self.write_reg(REG_HEIGHT, hmax)
                self.write_reg(REG_SCP0, 0)
                self.write_reg(REG_SCDA0, 0)
                self.write_reg(REG_CCP, 0)
            except Exception:
                pass
            self._ctrl_sock.close()
            self._ctrl_sock = None

        if self._rx_sock is not None:
            self._rx_sock.close()
            self._rx_sock = None

    def roi_dict(self) -> Dict[str, Any]:
        """Return active sensor binning, ROI dimensions, offsets, and max FPS."""
        return {
            "binning": 2 if int(self.cfg.binning) == 2 else 1,
            "width": self.width,
            "height": self.height,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "sensor_width_max": self.sensor_width_max or self.width,
            "sensor_height_max": self.sensor_height_max or self.height,
            "resulting_fps": self.resulting_fps,
        }


class DualCameraSyncRig:
    """Manages synchronized Left + Right GigECamera pair with timestamp-verified pairing."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.left = GigECamera("left", cfg.left_ip, cfg)
        self.right = GigECamera("right", cfg.right_ip, cfg)

        self._prev_l_ts: Optional[int] = None
        self._prev_r_ts: Optional[int] = None
        self._block_offset: Optional[int] = None
        self.paired_count: int = 0
        self.resync_events: List[Dict[str, Any]] = []
        self.sync_warnings: List[str] = []

    def reset_sync_state(self) -> None:
        """Flush queues and reset pairing baseline before starting a trigger sequence."""
        self.left.flush_frames()
        self.right.flush_frames()
        self._prev_l_ts = None
        self._prev_r_ts = None
        self._block_offset = None
        self.paired_count = 0
        self.resync_events = []
        self.sync_warnings = []

    def open_and_start(self) -> None:
        if self.cfg.host_ip and self.cfg.host_ip.lower() == "auto":
            discovered = discover_camera_interfaces((self.cfg.left_ip, self.cfg.right_ip))
            for cam in (self.left, self.right):
                if cam.ip in discovered:
                    iface, host_ip = discovered[cam.ip]
                    cam.configure_link(iface, host_ip)
        try:
            for method,stage in (("connect","连接"),("start_acquisition","启动采集")):
                for side,cam in (("左目",self.left),("右目",self.right)):
                    try:
                        getattr(cam,method)()
                    except Exception as exc:
                        raise RuntimeError(f"{side} {cam.ip} {stage}失败，网口 {cam.iface or '未识别'}，{exc}") from exc
        except Exception:
            self.close()
            raise
        self.reset_sync_state()

    def get_pair(
        self,
        timeout_s: float = 1.0,
        *,
        expected_dt_ms: Optional[float] = None,
    ) -> Tuple[CapturedFrame, CapturedFrame]:
        """Retrieve next synchronized left/right pair verified by both block_id and hardware timestamp delta."""
        deadline = time.monotonic() + timeout_s
        lf: Optional[CapturedFrame] = None
        rf: Optional[CapturedFrame] = None
        max_skew = float(self.cfg.max_ts_skew_ms)

        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("等待双目同步图像超时")
            if lf is None:
                try:
                    lf = self.left.frames.get(timeout=rem)
                except queue.Empty:
                    raise TimeoutError("等待左相机同步图像超时")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("等待右相机同步图像超时")
            if rf is None:
                try:
                    rf = self.right.frames.get(timeout=rem)
                except queue.Empty:
                    raise TimeoutError("等待右相机同步图像超时")

            # First pair: align initial block_id
            if self._prev_l_ts is None or self._prev_r_ts is None:
                if lf.block_id == rf.block_id:
                    self._prev_l_ts = lf.timestamp_ns
                    self._prev_r_ts = rf.timestamp_ns
                    self._block_offset = 0
                    self.paired_count += 1
                    if not (lf.complete and rf.complete):
                        self.sync_warnings.append(
                            f"pair #{self.paired_count} incomplete L={lf.received_packets}/{lf.expected_packets} R={rf.received_packets}/{rf.expected_packets}"
                        )
                    return lf, rf
                if lf.block_id < rf.block_id:
                    self.resync_events.append({"at": "init", "dropped": "left", "l_block": lf.block_id, "r_block": rf.block_id})
                    lf = None
                else:
                    self.resync_events.append({"at": "init", "dropped": "right", "l_block": lf.block_id, "r_block": rf.block_id})
                    rf = None
                continue

            # Subsequent pairs: verify hardware timestamp delta agrees across both cameras
            dt_l_ms = (lf.timestamp_ns - self._prev_l_ts) / 1e6
            dt_r_ms = (rf.timestamp_ns - self._prev_r_ts) / 1e6
            skew_ms = dt_l_ms - dt_r_ms

            if abs(skew_ms) > max_skew:
                # One camera missed a trigger or dropped a frame; drop the older frame and resync!
                if skew_ms > 0:
                    self.resync_events.append(
                        {
                            "pair_index": self.paired_count + 1,
                            "reason": "ts_skew_drop_right",
                            "skew_ms": round(skew_ms, 2),
                            "l_block": lf.block_id,
                            "r_block": rf.block_id,
                        }
                    )
                    rf = None
                else:
                    self.resync_events.append(
                        {
                            "pair_index": self.paired_count + 1,
                            "reason": "ts_skew_drop_left",
                            "skew_ms": round(skew_ms, 2),
                            "l_block": lf.block_id,
                            "r_block": rf.block_id,
                        }
                    )
                    lf = None
                continue

            # Timestamps agree within max_skew; verify block_id consistency
            cur_offset = lf.block_id - rf.block_id
            if self._block_offset is not None and cur_offset != self._block_offset:
                self.sync_warnings.append(
                    f"pair #{self.paired_count + 1} block offset shifted {self._block_offset}->{cur_offset} (ts synced, skew={skew_ms:+.2f}ms)"
                )
            self._block_offset = cur_offset

            if expected_dt_ms is not None and expected_dt_ms > 0:
                trig_diff = abs(0.5 * (dt_l_ms + dt_r_ms) - expected_dt_ms)
                if trig_diff > max(12.0, max_skew * 1.5):
                    self.sync_warnings.append(
                        f"pair #{self.paired_count + 1} trigger interval mismatch dt_cam={0.5*(dt_l_ms+dt_r_ms):.1f}ms vs dt_trig={expected_dt_ms:.1f}ms"
                    )

            self._prev_l_ts = lf.timestamp_ns
            self._prev_r_ts = rf.timestamp_ns
            self.paired_count += 1
            if not (lf.complete and rf.complete):
                self.sync_warnings.append(
                    f"pair #{self.paired_count} incomplete L={lf.received_packets}/{lf.expected_packets} R={rf.received_packets}/{rf.expected_packets}"
                )
            return lf, rf

    def stats(self) -> Dict[str, Any]:
        """Return frame accounting and synchronization diagnostics."""
        return {
            "left_iface": self.left.iface,
            "right_iface": self.right.iface,
            "left_host_ip": self.left.host_ip,
            "right_host_ip": self.right.host_ip,
            "left_packet_size": self.left.packet_size,
            "right_packet_size": self.right.packet_size,
            "left_scpd": self.left.packet_delay_ticks,
            "right_scpd": self.right.packet_delay_ticks,
            "left_completed": self.left.frames_completed,
            "right_completed": self.right.frames_completed,
            "left_incomplete": self.left.frames_incomplete,
            "right_incomplete": self.right.frames_incomplete,
            "left_dropped_stale": self.left.frames_dropped_stale,
            "right_dropped_stale": self.right.frames_dropped_stale,
            "paired_count": self.paired_count,
            "resync_count": len(self.resync_events),
            "resync_events": self.resync_events[:20],
            "sync_warnings": self.sync_warnings[:20],
            "roi": self.roi_summary(),
        }

    def roi_summary(self) -> Dict[str, Any]:
        """Return combined ROI geometry and joint bottleneck hardware FPS."""
        fps_vals = [f for f in (self.left.resulting_fps, self.right.resulting_fps) if f > 0]
        return {
            "binning": 2 if int(self.cfg.binning) == 2 else 1,
            "width": self.left.width,
            "height": self.left.height,
            "resulting_fps": min(fps_vals) if fps_vals else 0.0,
            "left": self.left.roi_dict(),
            "right": self.right.roi_dict(),
        }

    def close(self) -> None:
        try:
            self.left.close()
        finally:
            self.right.close()

    def __enter__(self) -> "DualCameraSyncRig":
        self.open_and_start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
