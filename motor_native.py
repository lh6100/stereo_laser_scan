"""Optional C++ loop for the scanner's one-way MIT position servo."""
from __future__ import annotations

import ctypes as ct
from dataclasses import replace
from functools import lru_cache, wraps
from pathlib import Path
import os
import select
import socket
import struct
import threading
import time


class Config(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in (
        "left", "right", "speed", "approach", "dwell", "duration", "period",
        "kp", "kd", "pmax", "vmax", "tmax", "guard_speed", "lower", "upper",
    )] + [
        ("motor_id", ct.c_uint32),
        ("use_limits", ct.c_int),
        ("ki_torq", ct.c_double),
        ("torq_ff_limit", ct.c_double),
    ]


class Feedback(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in (
        "position", "unwrapped", "velocity", "torque", "timestamp",
    )] + [
        ("sequence", ct.c_uint64), ("status", ct.c_int),
        ("mos", ct.c_int), ("rotor", ct.c_int),
    ]


class Sample(ct.Structure):
    _fields_ = [
        ("feedback", Feedback), ("target_velocity", ct.c_double),
        ("elapsed", ct.c_double), ("scanning", ct.c_int),
    ]


class Cycle(ct.Structure):
    _fields_ = ([(s, ct.c_int64) for s in
        "deadline_ns wake_ns send_start_ns send_end_ns feedback_ns".split()]
        + [(s, ct.c_double) for s in
        "target_rad actual_rad reference_rad_s limit_rad_s velocity_rad_s torque_nm".split()]
        + [(s, ct.c_uint64) for s in "feedback_seq skipped cruise sent".split()])


class Trace(ct.Structure):
    _fields_ = [("rows", ct.POINTER(Cycle)), ("capacity", ct.c_uint64), ("count", ct.c_uint64)]


class Timing(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in (
        "ticks", "missed", "max_late_ns", "max_interval_ns",
    )] + [("peak_velocity", ct.c_double), ("peak_torque", ct.c_double)]


_STANDARD_DATA_MASK = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK

_ERRORS = {
    -10: "逐周期日志容量不足",
    -11: "电机反馈超时或跟随偏差过大",
    -1: "C++ 电机循环参数或初始反馈无效",
    -2: "C++ 电机控制周期超时",
    -3: "C++ SocketCAN 收发异常",
    -4: "电机状态、速度或温度超出保护条件",
    -5: "Python 扫描监督线程心跳超时",
    -6: "电机状态反馈超时 (>150 ms)",
    -7: "C++ 单程扫描轨迹超过预计时限",
    -9: "扫描管线停止或硬件触发失败",
    -8: "电机超出软限位保护范围",
}


@lru_cache(maxsize=1)
def _load_library():
    lib_path = Path(__file__).with_name("libstereo_motor_native.so")
    library = ct.CDLL(str(lib_path))
    run = library.motor_native_run
    run.argtypes = [ct.c_int, ct.c_int, ct.POINTER(Config), ct.POINTER(Feedback), ct.POINTER(Timing)]
    run.restype = ct.c_int
    scan = library.motor_native_scan
    scan.argtypes = run.argtypes + [ct.c_void_p]
    scan.restype = ct.c_int
    library.motor_pos_vel.argtypes = scan.argtypes + [ct.POINTER(Trace)]
    library.motor_pos_vel.restype = ct.c_int
    library.motor_mit_rt.argtypes = library.motor_pos_vel.argtypes + [ct.c_int]
    library.motor_mit_rt.restype = ct.c_int
    if hasattr(library,"motor_mit_ripple"):
        ptr=ct.POINTER(ct.c_double)
        library.motor_mit_ripple.argtypes=library.motor_pos_vel.argtypes+[ptr,ct.c_int,ptr]
        library.motor_mit_ripple.restype=ct.c_int
    return library


def _read_latest(channel):
    latest = None
    for _ in range(64):
        try:
            packet = channel.recv(ct.sizeof(Sample))
        except BlockingIOError:
            break
        if len(packet) != ct.sizeof(Sample):
            raise RuntimeError("C++ 电机反馈消息长度错误")
        latest = Sample.from_buffer_copy(packet)
    return latest


def _signal(channel, message):
    try:
        channel.send(message)
    except BlockingIOError:
        # A full queue already contains a recent heartbeat. Retry stop on exit.
        return False
    return True


def _run_thread(library, can_socket, config, status, path, cancelled, report, report_interval):
    initial = Feedback(
        status.pos, status.unwrapped_pos, status.vel, status.torq,
        status.received_at, status.seq, status.status_code, int(status.t_mos), int(status.t_rotor),
    )
    timing = Timing()
    result = []
    supervisor, native = socket.socketpair(type=socket.SOCK_DGRAM)
    with supervisor, native:
        supervisor.setblocking(False)

        scheduling = {"target_hz": round(1 / config.period) if config.period > 0 else 0}
        def run():
            try:
                if "STEREO_MOTOR_CPU" in os.environ:
                    cpu = int(os.environ["STEREO_MOTOR_CPU"])
                    priority = int(os.environ["STEREO_MOTOR_FIFO"])
                    os.sched_setaffinity(0, {cpu})
                    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
                    if (os.sched_getaffinity(0) != {cpu} or os.sched_getscheduler(0) != os.SCHED_FIFO
                            or os.sched_getparam(0).sched_priority != priority):
                        raise RuntimeError("Motor scheduling verification failed")
                    scheduling.update(cpu=cpu, fifo=priority)
                invoke()
            except Exception as exc:
                result.append(exc)

        def invoke():
            args = (can_socket.fileno(), native.fileno(), ct.byref(config), ct.byref(initial), ct.byref(timing))
            hooks = getattr(path, "engine_hooks", None)
            if getattr(path, "mit_rt", False):
                if getattr(path,"ripple",None) is not None:
                    result.append(library.motor_mit_ripple(*args,hooks,ct.byref(path.trace),
                                  path.ripple,len(path.ripple),path.ripple_log))
                    return
                result.append(library.motor_mit_rt(*args, hooks, ct.byref(path.trace), int(path.fixed_count)))
                return
            if getattr(path,"pos_vel",False):
                result.append(library.motor_pos_vel(*args, hooks, ct.byref(path.trace)))
                return
            result.append(library.motor_native_scan(*args, hooks) if hooks else library.motor_native_run(*args))

        thread = threading.Thread(target=run, name="stereo-motor")
        thread.start()
        last_report = -float("inf")
        try:
            while thread.is_alive() and not cancelled():
                _signal(supervisor, b"H")
                if not select.select([supervisor], [], [], 0.02)[0]:
                    continue
                sample = _read_latest(supervisor)
                if sample is None:
                    continue
                path.scanning_active = bool(sample.scanning)
                if report is not None and sample.elapsed - last_report >= report_interval:
                    feedback = sample.feedback
                    current = replace(
                        status, pos=feedback.position, unwrapped_pos=feedback.unwrapped,
                        vel=feedback.velocity, torq=feedback.torque, t_mos=feedback.mos,
                        t_rotor=feedback.rotor, received_at=feedback.timestamp, seq=feedback.sequence,
                    )
                    report(current, sample.target_velocity, sample.elapsed)
                    last_report = sample.elapsed
        finally:
            while thread.is_alive():
                _signal(supervisor, b"S")
                thread.join(timeout=0.02)
            path.scanning_active = False
            path.native_timing = {
                **scheduling, "ticks": timing.ticks, "missed": timing.missed,
                "max_lateness_ms": round(timing.max_late_ns / 1e6, 3),
                "max_interval_ms": round(timing.max_interval_ns / 1e6, 3),
            }
    if not result:
        raise RuntimeError("C++ 电机控制线程未返回结果")
    if isinstance(result[0], Exception):
        raise RuntimeError(f"Motor thread: {result[0]}") from result[0]
    if result[0] < 0:
        raise RuntimeError(_ERRORS.get(result[0], f"C++ 电机循环错误 {result[0]}"))
    return timing.peak_velocity, timing.peak_torque


def with_native_servo(run_motion, one_way_path_class):
    @wraps(run_motion)
    def run(driver, speed, duration, torque_limit, *, trajectory=None, **kwargs):
        servo_ki_torq = float(kwargs.pop("servo_ki_torq", 3.0))
        servo_torq_ff_limit = float(kwargs.pop("servo_torq_ff_limit", 0.35))
        if kwargs.get("control_mode", "").upper() != "MIT_SERVO" or not isinstance(trajectory, one_way_path_class):
            return run_motion(driver, speed, duration, torque_limit, trajectory=trajectory, **kwargs)

        library = _load_library()
        limits = kwargs.get("soft_limits")
        lower, upper = sorted(limits) if limits is not None else (0.0, 0.0)
        max_speed = kwargs.get("max_speed_limit")
        speed_cap = abs(speed) if max_speed is None else abs(max_speed)
        guard_speed = 1.0 if getattr(trajectory, "engine_hooks", None) else max(4.0, 2.0 * speed_cap + 1.5)
        cancelled = kwargs.get("cancelled", lambda: False)
        report = kwargs.get("report")
        report_interval = kwargs.get("report_interval", 0.03)

        with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as can_socket:
            can_socket.setsockopt(
                socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                struct.pack("=II", driver.feedback_id, _STANDARD_DATA_MASK),
            )
            can_socket.setblocking(False)
            can_socket.bind((driver.channel,))

            requested_period = kwargs.get("loop_period")

            def native_servo(status, period):
                # Preserve sub-4ms (e.g. 1000 Hz = 1 ms) periods before run_motion's 250 Hz Python clamp.
                effective_period = (
                    float(period)
                    if requested_period is None
                    else max(0.001, min(0.05, float(requested_period)))
                )
                config = Config(
                    trajectory.start_pos, trajectory.end_pos, trajectory.scan_speed,
                    trajectory.approach_speed, trajectory.dwell_sec, duration, effective_period,
                    float(kwargs.get("servo_kp", 400.0)), float(kwargs.get("servo_kd", 1.2)),
                    driver.pmax, driver.vmax, driver.tmax, guard_speed,
                    lower, upper, driver.motor_id, limits is not None,
                    servo_ki_torq, servo_torq_ff_limit,
                )
                # Discard feedback queued during Python's mode/watchdog setup.
                for _ in range(256):
                    try:
                        can_socket.recv(16)
                    except BlockingIOError:
                        break
                else:
                    raise RuntimeError("电机反馈缓存无法清空")
                return _run_thread(
                    library, can_socket, config, status, trajectory,
                    cancelled, report, report_interval,
                )

            return run_motion(
                driver, speed, duration, torque_limit, trajectory=trajectory,
                native_servo=native_servo, **kwargs,
            )

    return run
