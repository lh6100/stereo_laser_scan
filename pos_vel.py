"""V2 single-pass POS_VEL and MIT real-time control. A preallocated trace separates disk I/O from control."""
from contextlib import contextmanager
from types import SimpleNamespace
import csv
import ctypes as ct
import hashlib
import json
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


def load_ripple(data):
    values=json.loads(data)
    if not isinstance(values,list) or len(values)!=2049 or any(
            type(x) not in (float,int) or not math.isfinite(x) or abs(x)>.10 or
            (i and abs(x-values[i-1])>.06) for i,x in enumerate(values)):
        raise ValueError("Invalid ripple table")
    return (ct.c_double*2049)(*values)


def dump_cycles(path, trace, mit_pmax=None, ripple_log=None):
    fields = [f for f, _ in Cycle._fields_]
    with Path(path).open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(["cycle", *fields, "lateness_us", "send_us", "interval_us", "mit_position_code"]+
                   (["ripple_nm"] if ripple_log is not None else []))
        prev = 0
        for i in range(trace.count):
            c = trace.rows[i]
            w.writerow([i + 1, *(getattr(c, k) for k in fields),
                        (c.wake_ns-c.deadline_ns)/1000, (c.send_end_ns-c.send_start_ns)/1000,
                        (c.wake_ns-prev)/1000 if prev else "",
                        round((c.target_rad+mit_pmax)*65535/(2*mit_pmax)) if mit_pmax else ""]+
                       ([ripple_log[i]] if ripple_log is not None else []))
            prev = c.wake_ns


def motor_period(mode, hz):
    valid = (1000, 500, 250, 200) if mode == "MIT_RT" else (1000,)
    if type(hz) is not int or hz not in valid:
        raise ValueError("该控制模式不支持所选电机频率")
    return 1.0 / hz


def select_sweep(requested,position,left,right):
    """Select one pass using fresh feedback. Keep physical limits in ascending order."""
    if requested not in ("auto","forward","reverse"):
        raise ValueError("未知扫描方向")
    if not all(map(math.isfinite,(position,left,right))) or not left<right:
        raise ValueError("无效位置或扫描范围")
    reverse=requested=="reverse" or (requested=="auto" and position>0.5*(left+right))
    return (right,left,"reverse") if reverse else (left,right,"forward")


def run_position(driver, first, last, speed, bounds, duration, output, cancelled,
                 hooks=None, approach=0.05, *, control_mode="POS_VEL", motor_hz=1000,mit_profile="off"):
    if control_mode not in ("POS_VEL", "MIT_RT", "MIT_RT_COUNT"):
        raise ValueError("Invalid control mode")
    period = motor_period(control_mode, motor_hz)
    mit = control_mode != "POS_VEL"
    if mit and speed * period * 65535 > 2 * driver.pmax:
        raise ValueError("MIT position increment exceeds one code per tick")
    requested = 1 if mit else 2
    from motor_driver import check_healthy
    lo, hi = bounds
    approach = max(approach, speed)
    if not (lo <= first <= hi and lo <= last <= hi and first != last and hi-lo >= math.radians(5)
            and .01 <= speed <= .075 and speed <= approach <= min(.30,driver.vmax)
            and 0 < duration <= 1200 and -driver.pmax <= lo < hi <= driver.pmax):
        raise ValueError("Invalid motor trajectory or limits")
    if (os.getenv("STEREO_MOTOR_CPU"),os.getenv("STEREO_MOTOR_FIFO")) != ("7","40"):
        raise RuntimeError("Missing motor RT settings")
    lib = _load_library()
    capacity = math.ceil(duration * motor_hz) + 2
    trace = Trace((Cycle*capacity)(),capacity,0)
    path = SimpleNamespace(pos_vel=not mit, mit_rt=mit, fixed_count=control_mode=="MIT_RT_COUNT",
                           trace=trace, engine_hooks=hooks)
    cfg = Config(first,last,speed,approach,.15,duration,period,0,0,driver.pmax,
                 driver.vmax,driver.tmax,1,lo,hi,driver.motor_id,True)
    if mit:
        cfg.kp, cfg.kd, cfg.ki_torq, cfg.torq_ff_limit = 400., 1.2, 3., .35
    info={}
    if mit_profile!="off":
        if (mit_profile not in ("ripple","damping","combined") or control_mode!="MIT_RT" or
            motor_hz!=1000 or speed!=.038 or (lo,hi)!=(-.897803,-.372511) or
            (driver.pmax,driver.vmax,driver.tmax)!=(12.5,50.,10.) or driver.motor_id!=1):
            raise ValueError("Unsupported rig or trajectory for MIT profile")
        if mit_profile in ("damping","combined"):
            cfg.kd=1.6
        if mit_profile in ("ripple","combined"):
            if (first,last)!=(lo,hi):
                raise ValueError("Ripple map requires the calibrated full sweep")
            if not hasattr(lib,"motor_mit_ripple"):
                raise RuntimeError("Update motor library before enabling ripple compensation")
            data=Path(__file__).with_name("mit_ripple.json").read_bytes()
            digest=hashlib.sha256(data).hexdigest()
            if digest!="be663acdf172cf48cd0ac74b46b5a1afb8383af64eaa536a9d715febcd3e2a37":
                raise ValueError("Unverified MIT ripple map")
            path.ripple=load_ripple(data)
            path.ripple_log=(ct.c_double*capacity)()
            info["table_sha256"]=digest
        info.update(mit_profile=mit_profile,kp=cfg.kp,kd=cfg.kd)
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
            dump_cycles(dest,trace,driver.pmax if mit else None,getattr(path,"ripple_log",None))
    return dict(path.native_timing,mode=control_mode,log=dest.name,cycles=trace.count,
                governor="performance",timebase="CLOCK_MONOTONIC",**info)
