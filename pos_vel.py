"""V2 single-pass POS_VEL and MIT real-time control. A preallocated trace separates disk I/O from control."""
from contextlib import contextmanager
from types import SimpleNamespace
import csv
import math
import os
import socket
import struct
from pathlib import Path
from motor_native import Config, Cycle, Trace, _run_thread, _load_library, _STANDARD_DATA_MASK


@contextmanager
def performance():
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lease:
        lease.settimeout(4)
        lease.connect("/run/stereo-v2-performance.sock")
        if lease.recv(1) != b"1":
            raise RuntimeError("CPU performance policy unavailable")
        yield


def dump_cycles(path, trace, mit_pmax=None):
    fields = [f for f, _ in Cycle._fields_]
    with Path(path).open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(["cycle", *fields, "lateness_us", "send_us", "interval_us", "mit_position_code"])
        prev = 0
        for i in range(trace.count):
            c = trace.rows[i]
            w.writerow([i + 1, *(getattr(c, k) for k in fields),
                        (c.wake_ns-c.deadline_ns)/1000, (c.send_end_ns-c.send_start_ns)/1000,
                        (c.wake_ns-prev)/1000 if prev else "",
                        round((c.target_rad+mit_pmax)*65535/(2*mit_pmax)) if mit_pmax else ""])
            prev = c.wake_ns


def run_position(driver, first, last, speed, bounds, duration, output, cancelled,
                 hooks=None, approach=0.05, *, control_mode="POS_VEL"):
    if control_mode not in ("POS_VEL", "MIT_RT", "MIT_RT_COUNT"):
        raise ValueError("Invalid control mode")
    mit = control_mode != "POS_VEL"
    requested = 1 if mit else 2
    from motor_driver import check_healthy
    lo, hi = bounds
    approach = max(approach, speed)
    if not (lo <= first < last <= hi and hi-lo >= math.radians(5)
            and .01 <= speed <= .075 and speed <= approach <= min(.30,driver.vmax)
            and 0 < duration <= 1200 and -driver.pmax <= lo < hi <= driver.pmax):
        raise ValueError("Invalid motor trajectory or limits")
    if (os.getenv("STEREO_MOTOR_CPU"),os.getenv("STEREO_MOTOR_FIFO")) != ("7","40"):
        raise RuntimeError("Missing motor RT settings")
    lib = _load_library()
    capacity = math.ceil(duration * 1000) + 2
    trace = Trace((Cycle*capacity)(),capacity,0)
    path = SimpleNamespace(pos_vel=not mit, mit_rt=mit, fixed_count=control_mode=="MIT_RT_COUNT",
                           trace=trace, engine_hooks=hooks)
    cfg = Config(first,last,speed,approach,.15,duration,.001,0,0,driver.pmax,
                 driver.vmax,driver.tmax,1,lo,hi,driver.motor_id,True)
    if mit:
        cfg.kp, cfg.kd, cfg.ki_torq, cfg.torq_ff_limit = 400., 1.2, 3., .35
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    try:
        with performance(), socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                           struct.pack("=II",driver.feedback_id,_STANDARD_DATA_MASK))
            bus.setblocking(False)
            bus.bind((driver.channel,))
            initial = driver.poll_status()
            check_healthy(initial, enabled=False, speed_limit=.25, max_temp=60)
            if not (lo-.005 <= initial.pos <= hi+.005 and 15 <= driver.read_voltage() <= 30):
                raise RuntimeError("Motor outside limits or voltage out of range")
            mode = int(driver.read_register_fresh(10))
            timeout = int(driver.read_register_fresh(9))
            # Register responses share the feedback CAN ID. Refresh the status
            # before cancellation checks and again after changing the mode.
            def fresh_disabled():
                fb = driver.poll_status()
                check_healthy(fb, enabled=False, speed_limit=.25, max_temp=60)
                if not (lo-.005 <= fb.pos <= hi+.005 and abs(fb.pos-initial.pos)<.005
                        and abs(fb.unwrapped_pos-fb.pos)<.005):
                    raise RuntimeError("Unexpected position during mode change")
                return fb
            fresh_disabled()
            engaged = False
            try:
                if cancelled():
                    raise InterruptedError("Cancelled")
                if timeout != 4000:
                    driver.write_register_verified(9,4000)
                if mode != requested:
                    driver.write_register_verified(10,requested)
                hold = fresh_disabled()
                if cancelled():
                    raise InterruptedError("Cancelled before enable")
                if mit:
                    driver.send_mit_servo(hold.pos, 0., cfg.kp, cfg.kd)
                else:
                    driver.send_pos_vel_command(hold.pos,0.)
                engaged = True
                status = driver.enable_and_wait(cancelled=cancelled,control_mode=requested)
                if status is None or cancelled():
                    raise InterruptedError("Cancelled during enable")
                check_healthy(status, enabled=True, speed_limit=.25, max_temp=60)
                for _ in range(256):
                    try:
                        bus.recv(16)
                    except BlockingIOError:
                        break
                else:
                    raise RuntimeError("Stale CAN backlog")
                _run_thread(lib,bus,cfg,status,path,cancelled,None,0)
                if cancelled():
                    raise InterruptedError("Cancelled during scan")
            finally:
                if engaged:
                    driver.stop()  # require disabled acknowledgement before restoring registers
                try:
                    if mode != requested:
                        driver.write_register_verified(10,mode)
                finally:
                    if timeout != 4000:
                        driver.write_register_verified(9,timeout)
    finally:
        if trace.count:
            dump_cycles(dest,trace,driver.pmax if mit else None)
    return dict(path.native_timing,mode=control_mode,log=dest.name,cycles=trace.count,
                governor="performance",timebase="CLOCK_MONOTONIC")
