"""Unit tests for GVCP/GVSP protocol assembly and dual-camera timestamp resync."""
from __future__ import annotations

from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CameraConfig
from gige_camera import CapturedFrame, DualCameraSyncRig, GigECamera


def _send_gvsp_frame(
    sender: socket.socket,
    port: int,
    width: int,
    height: int,
    stride: int,
    img: np.ndarray,
    block_id: int,
    ts_ticks: int,
    *,
    extended: bool = False,
) -> None:
    raw_bytes = img.tobytes()
    if extended:
        leader = (
            b"\x00\x00\x00\x00"
            + bytes([0x81, 0, 0, 0])
            + struct.pack("!QI", block_id, 0)
            + struct.pack("!IIIIII", 0, 0, ts_ticks, 0x01080001, width, height)
            + b"\x00" * 12
        )
        sender.sendto(leader, ("127.0.0.1", port))
        pid = 1
        for off in range(0, len(raw_bytes), stride):
            chunk = raw_bytes[off : off + stride]
            pkt = b"\x00\x00\x00\x00" + bytes([0x83, 0, 0, 0]) + struct.pack("!QI", block_id, pid) + chunk
            sender.sendto(pkt, ("127.0.0.1", port))
            pid += 1
        trailer = b"\x00\x00\x00\x00" + bytes([0x82, 0, 0, 0]) + struct.pack("!QI", block_id, pid) + b"\x00" * 8
        sender.sendto(trailer, ("127.0.0.1", port))
    else:
        leader = b"\x00\x00" + struct.pack("!H", block_id) + bytes([0x01, 0, 0, 0]) + struct.pack(
            "!IIIIII", 0, 0, ts_ticks, 0x01080001, width, height
        ) + b"\x00" * 12
        sender.sendto(leader, ("127.0.0.1", port))
        pid = 1
        for off in range(0, len(raw_bytes), stride):
            chunk = raw_bytes[off : off + stride]
            pkt = b"\x00\x00" + struct.pack("!H", block_id) + bytes([0x03]) + pid.to_bytes(3, "big") + chunk
            sender.sendto(pkt, ("127.0.0.1", port))
            pid += 1
        trailer = b"\x00\x00" + struct.pack("!H", block_id) + bytes([0x02]) + pid.to_bytes(3, "big") + b"\x00" * 8
        sender.sendto(trailer, ("127.0.0.1", port))


class TestGigEProtocol(unittest.TestCase):
    def test_gvsp_rx_loop_reassembles_standard_and_extended_frames(self) -> None:
        cfg = CameraConfig(left_host_ip="127.0.0.1", packet_size=1500)
        cam = GigECamera("left", "127.0.0.1", cfg, packet_size=500)
        cam.width = 40
        cam.height = 30
        cam._tick_freq = 100_000_000
        cam._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cam._rx_sock.bind(("127.0.0.1", 0))
        cam._rx_sock.settimeout(0.2)
        rx_port = cam._rx_sock.getsockname()[1]

        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cam._streaming = True
        cam._stop_event.clear()
        rx_thread = threading.Thread(target=cam._rx_loop, daemon=True)
        rx_thread.start()

        try:
            img_gt = np.arange(cam.width * cam.height, dtype=np.uint8).reshape((cam.height, cam.width))
            stride = cam.packet_size - 28 - 8  # 464

            _send_gvsp_frame(sender, rx_port, cam.width, cam.height, stride, img_gt, 1, 123_456, extended=False)
            frame = cam.frames.get(timeout=1.5)
            self.assertTrue(frame.complete)
            self.assertEqual(frame.block_id, 1)
            self.assertEqual(frame.timestamp_ns, 1_234_560)
            np.testing.assert_array_equal(frame.image, img_gt)

            _send_gvsp_frame(sender, rx_port, cam.width, cam.height, stride, img_gt, 70001, 200_000, extended=True)
            frame2 = cam.frames.get(timeout=1.5)
            self.assertTrue(frame2.complete)
            self.assertEqual(frame2.block_id, 70001)
            np.testing.assert_array_equal(frame2.image, img_gt)
        finally:
            cam._streaming = False
            cam._stop_event.set()
            rx_thread.join(timeout=1.5)
            cam._rx_sock.close()
            sender.close()

    @unittest.skipUnless(Path(__file__).resolve().parents[1].joinpath("libstereo_gige_rx.so").is_file(), "native rx lib not built")
    def test_native_cpp_gvsp_rx_reassembles_and_flushes(self) -> None:
        cfg = CameraConfig(left_host_ip="127.0.0.1", packet_size=1500)
        cam = GigECamera("left", "127.0.0.1", cfg, packet_size=500)
        cam.width = 40
        cam.height = 30
        cam._tick_freq = 100_000_000
        cam._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cam._rx_sock.bind(("127.0.0.1", 0))
        rx_port = cam._rx_sock.getsockname()[1]
        cam.write_reg = lambda _addr, _val: None  # type: ignore[method-assign]
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            cam.start_acquisition()
            self.assertIsNotNone(cam._native_rx_handle)
            img_gt = np.arange(cam.width * cam.height, dtype=np.uint8).reshape((cam.height, cam.width))
            stride = cam.packet_size - 28 - 8
            _send_gvsp_frame(sender, rx_port, cam.width, cam.height, stride, img_gt, 1, 123_456, extended=False)
            _send_gvsp_frame(sender, rx_port, cam.width, cam.height, stride, img_gt, 70001, 200_000, extended=True)
            f1 = cam.frames.get(timeout=1.5)
            f2 = cam.frames.get(timeout=1.5)
            self.assertTrue(f1.complete and f2.complete)
            self.assertEqual((f1.block_id, f2.block_id), (1, 70001))
            self.assertEqual(f1.timestamp_ns, 1_234_560)
            np.testing.assert_array_equal(f1.image, img_gt)
            np.testing.assert_array_equal(f2.image, img_gt)
        finally:
            cam.stop_acquisition()
            self.assertIsNone(cam._native_rx_handle)
            cam._rx_sock.close()
            sender.close()

    def test_gvcp_read_write_roundtrip_over_loopback(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        srv.bind(("127.0.0.1", 0))
        srv_port = srv.getsockname()[1]

        # Test _gvcp packet packing/unpacking against local echo responder
        cfg = CameraConfig(left_host_ip="127.0.0.1")
        cam = GigECamera("left", "127.0.0.1", cfg)
        cam._ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cam._ctrl_sock.bind(("127.0.0.1", 0))
        cam._ctrl_sock.settimeout(0.5)

        stop = threading.Event()
        regs = {0x0A00: 0}

        def _echo() -> None:
            srv.settimeout(0.1)
            while not stop.is_set():
                try:
                    data, addr = srv.recvfrom(512)
                except socket.timeout:
                    continue
                _, _, cmd, _, rid = struct.unpack("!BBHHH", data[:8])
                if cmd == 0x0082:
                    a, v = struct.unpack("!II", data[8:16])
                    regs[a] = v
                    ack = struct.pack("!HHHH", 0, 0x0083, 0, rid)
                elif cmd == 0x0080:
                    a = struct.unpack("!I", data[8:12])[0]
                    ack = struct.pack("!HHHH", 0, 0x0081, 4, rid) + struct.pack("!I", regs.get(a, 0))
                else:
                    ack = struct.pack("!HHHH", 1, 0, 0, rid)
                srv.sendto(ack, addr)

        t = threading.Thread(target=_echo, daemon=True)
        t.start()
        try:
            # Temporarily patch port 3956 by calling _gvcp logic directly? Instead swap sendto on mock wrapper
            orig_sock = cam._ctrl_sock

            class _PortRemapSock:
                def sendto(self, pkt, addr):
                    return orig_sock.sendto(pkt, (addr[0], srv_port))

                def recvfrom(self, n):
                    return orig_sock.recvfrom(n)

            cam._ctrl_sock = _PortRemapSock()  # type: ignore[assignment]
            cam.write_reg(0x0A00, 2)
            self.assertEqual(cam.read_reg(0x0A00), 2)
        finally:
            stop.set()
            t.join(timeout=1.0)
            orig_sock.close()
            srv.close()

    def test_dual_rig_timestamp_skew_resync(self) -> None:
        cfg = CameraConfig(left_host_ip="127.0.0.1", right_host_ip="127.0.0.1", max_ts_skew_ms=8.0)
        rig = DualCameraSyncRig(cfg)
        blank = np.zeros((10, 10), dtype=np.uint8)

        def mk(side: str, bid: int, ts_ms: float) -> CapturedFrame:
            return CapturedFrame(side, bid, int(ts_ms * 1_000_000), 0.0, 10, 10, blank, 1, 1, True)

        # Pair 1: synchronized at block=1, t=100ms
        rig.left.frames.put(mk("left", 1, 100.0))
        rig.right.frames.put(mk("right", 1, 100.0))
        # Pair 2: left misses trigger @150ms, so left jumps to 200ms while right has stale 150ms then 200ms!
        rig.left.frames.put(mk("left", 2, 200.0))
        rig.right.frames.put(mk("right", 2, 150.0))
        rig.right.frames.put(mk("right", 3, 200.0))

        l1, r1 = rig.get_pair(timeout_s=0.5)
        self.assertEqual((l1.block_id, r1.block_id), (1, 1))
        l2, r2 = rig.get_pair(timeout_s=0.5)
        self.assertEqual((l2.block_id, r2.block_id), (2, 3))
        self.assertEqual(l2.timestamp_ns, 200_000_000)
        self.assertEqual(r2.timestamp_ns, 200_000_000)
        self.assertEqual(len(rig.resync_events), 1)
        self.assertEqual(rig.resync_events[0]["reason"], "ts_skew_drop_right")


if __name__ == "__main__":
    unittest.main()
