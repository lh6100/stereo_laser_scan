"""Exercise the real C++ loop and MIT wire format without a CAN interface."""
import math
from pathlib import Path
import socket
import struct
import threading
import time
from types import SimpleNamespace
import unittest

from config import SweepConfig
from motor_native import Config, _load_library, _run_thread
from scanner import _load_dm_modules


FRAME = struct.Struct("=IB3x8s")
ARMED = bytes.fromhex("ffffffffff ffff fc")
DISABLED = bytes.fromhex("ffffffffff ffff fd")
ZERO_POSITION = 32767
ZERO_VELOCITY = 2047
ZERO_TORQUE = 2047


class MotorSimulator:
    def __init__(self, socket):
        self.socket = socket
        self.socket.settimeout(0.05)
        self.commands = []
        self.ids = []
        self.replies = True
        self.pos_lag_lsb = 0
        self.done = threading.Event()

    def emulate(self):
        while not self.done.is_set():
            try:
                raw = self.socket.recv(FRAME.size)
            except TimeoutError:
                continue
            can_id, length, data = FRAME.unpack(raw)
            self.ids.append(can_id)
            assert length == 8
            if data == DISABLED:
                self.commands.append((time.monotonic(), data))
                return
            assert data != ARMED
            if can_id == 0x101:
                self.commands.append((time.monotonic(), data))
                pos, limit = struct.unpack("<ff", data)
                assert 0 < limit <= .31
                position = round((pos+12.5)*65535/25)
                velocity = ZERO_VELOCITY
            elif can_id == 1:
                self.commands.append((time.monotonic(), data))
                position = max(0, int.from_bytes(data[:2], "big") - self.pos_lag_lsb)
                velocity = (data[2] << 4) | (data[3] >> 4)
            else:
                assert can_id == 0x7ff and data[:3] == b"\x01\x00\xcc"
                position = ZERO_POSITION
                velocity = ZERO_VELOCITY
            if self.replies:
                payload = bytes([
                    0x11, position >> 8, position & 0xff, velocity >> 4,
                    ((velocity & 15) << 4) | (ZERO_TORQUE >> 8),
                    ZERO_TORQUE & 0xff, 30, 30,
                ])
                self.socket.send(FRAME.pack(0, 8, payload))


@unittest.skipUnless(Path(__file__).resolve().parents[1].joinpath("libstereo_motor_native.so").is_file(),
                     "build libstereo_motor_native.so to exercise the C++ loop")
class TestNativeMotor(unittest.TestCase):
    def setUp(self):
        client, simulated = socket.socketpair(type=socket.SOCK_DGRAM)
        self.client = client
        self.simulator = MotorSimulator(simulated)
        self.thread = threading.Thread(target=self.simulator.emulate)
        self.thread.start()
        self.addCleanup(simulated.close)
        self.addCleanup(client.close)
        self.addCleanup(self.stop_simulator)

    def stop_simulator(self):
        self.simulator.done.set()
        self.thread.join(timeout=1)
        self.assertFalse(self.thread.is_alive())

    def run_motion(self, report=None, cancelled=lambda: False):
        _load_dm_modules(SweepConfig().dm_repo_dir)
        from motor_driver import Telemetry

        initial = Telemetry(
            1, 0, 1, "enabled", -0.01, -0.01, 0, 0, 30, 30, time.monotonic(), 1
        )
        config = Config(-0.01, 0.02, 0.025, 0.3, 0.05, 4.0, 0.005,
                        240, 4.2, 12.5, 50, 10, 4, -0.1, 0.1, 1, True)
        self.path = SimpleNamespace(scanning_active=False)
        return _run_thread(
            _load_library(), self.client, config, initial, self.path, cancelled, report, 0.0
        )

    def test_scan_keeps_sending_during_python_callback_and_confirms_mit_bytes(self):
        from damiao_motor import DaMiaoMotor

        motor = DaMiaoMotor(1, 0, bus=None, motor_type="4310")
        motor.set_limits(p_min=-12.5, p_max=12.5, v_min=-50, v_max=50, t_min=-10, t_max=10)
        expected = motor.encode_cmd_msg(pos=-0.01, vel=0, torq=0, kp=240, kd=4.2)
        blocked = []

        def report(_status, _velocity, _elapsed):
            if self.path.scanning_active and not blocked:
                start = time.monotonic()
                time.sleep(0.08)
                blocked.extend((start, time.monotonic()))

        peak, _ = self.run_motion(report)
        self.thread.join(timeout=1)
        commands = self.simulator.commands
        self.assertEqual(commands[0][1], expected)
        self.assertEqual(commands[-1][1], DISABLED)
        self.assertGreaterEqual(sum(blocked[0] < stamp < blocked[1] for stamp, _ in commands), 8)
        self.assertGreater(peak, 0)
        self.assertLess(peak, math.nextafter(0.4, 1))
        self.assertGreater(self.path.native_timing["ticks"], 150)

    def test_missing_feedback_stops_with_disable_frame(self):
        self.simulator.replies = False
        with self.assertRaisesRegex(RuntimeError, "150 ms"):
            self.run_motion()
        self.thread.join(timeout=1)
        self.assertEqual(self.simulator.commands[-1][1], DISABLED)

    def test_cancel_sends_disable_frame_before_motion_completes(self):
        started = time.monotonic()
        self.run_motion(cancelled=lambda: time.monotonic() - started > 0.10)
        self.thread.join(timeout=1)
        self.assertEqual(self.simulator.commands[-1][1], DISABLED)
        self.assertLess(self.simulator.commands[-1][0] - started, 0.5)

    def test_400hz_period_and_integral_torque_feedforward(self):
        _load_dm_modules(SweepConfig().dm_repo_dir)
        from motor_driver import Telemetry

        self.simulator.pos_lag_lsb = 12
        initial = Telemetry(1, 0, 1, "enabled", -0.01, -0.01, 0, 0, 30, 30, time.monotonic(), 1)
        config = Config(
            -0.01, 0.02, 0.025, 0.3, 0.02, 4.0, 0.0025,
            400, 1.2, 12.5, 50, 10, 4, -0.1, 0.1, 1, True, 40.0, 0.35,
        )
        self.path = SimpleNamespace(scanning_active=False)
        peak, _ = _run_thread(
            _load_library(), self.client, config, initial, self.path, lambda: False, None, 0.0
        )
        self.thread.join(timeout=1)
        commands = self.simulator.commands
        self.assertGreater(peak, 0)
        self.assertGreater(self.path.native_timing["ticks"], 350)
        self.assertEqual(commands[-1][1], DISABLED)
        torq_codes = [((data[6] & 0xf) << 8) | data[7] for _, data in commands[:-1]]
        max_allowed = int((0.35 + 10.0) * 4095 / 20.0) + 1
        self.assertGreater(max(torq_codes), ZERO_TORQUE)
        self.assertLessEqual(max(torq_codes), max_allowed)

    def test_with_native_servo_preserves_sub_4ms_loop_period_and_defaults(self):
        from unittest import mock
        from motor_native import with_native_servo
        from scanner import OneWayMitServoPath

        _load_dm_modules(SweepConfig().dm_repo_dir)
        from motor_driver import Telemetry

        seen = {}
        fake_sock = mock.MagicMock()
        fake_sock.__enter__.return_value = fake_sock

        def fake_run_motion(
            driver, speed, duration, torque_limit, *, trajectory=None,
            cancelled=None, report=None, control_mode="MIT", max_speed_limit=None,
            report_interval=0.03, loop_period=0.02, tune_preset="factory",
            soft_limits=None, stop_on_limit=True, servo_kp=240.0, servo_kd=4.2,
            native_servo=None,
        ):
            st = Telemetry(1, 0, 1, "enabled", -0.01, -0.01, 0, 0, 30, 30, time.monotonic(), 1)
            return native_servo(st, 0.004)  # Simulate dm-j4310 run_motion clamping loop_period to 0.004

        def fake_run_thread(library, sock, config, status, path, cancelled, report, report_interval):
            seen["config"] = config
            return 0.025, 0.2

        driver = SimpleNamespace(
            channel="can0", motor_id=1, feedback_id=0, pmax=12.5, vmax=50.0, tmax=10.0
        )
        path = OneWayMitServoPath(-0.01, 0.02, 0.025, 0.3, dwell_sec=0.05)
        wrapped = with_native_servo(fake_run_motion, OneWayMitServoPath)
        with mock.patch("motor_native.socket.socket", return_value=fake_sock), \
             mock.patch("motor_native._run_thread", side_effect=fake_run_thread):
            fake_sock.recv.side_effect = BlockingIOError()
            wrapped(
                driver, 0.025, 4.0, 0.8, trajectory=path, control_mode="MIT_SERVO",
                loop_period=0.0025, servo_ki_torq=4.0, servo_torq_ff_limit=0.35,
            )

        cfg = seen["config"]
        self.assertAlmostEqual(cfg.period, 0.0025)
        self.assertAlmostEqual(cfg.kp, 400.0)
        self.assertAlmostEqual(cfg.kd, 1.2)
        self.assertAlmostEqual(cfg.ki_torq, 4.0)
        self.assertAlmostEqual(cfg.torq_ff_limit, 0.35)
