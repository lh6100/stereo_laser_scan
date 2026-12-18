"""Interactive stereo calibration worker spawned by stereo-engine (`C` command)."""
import fcntl
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback

from calib_web import CalibWebSession
from ipc_v2 import BASE, CALIB, RUN
from trigger_gpio import LaserTtlController


def _recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("eof")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(conn, obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def _save_snapshot(state):
    snap = dict(state)
    snap["preview_b64"] = None
    snap["running"] = False
    snap["computing"] = False
    tmp = RUN / "calib_last_state.tmp"
    dst = RUN / "calib_last_state.json"
    tmp.write_text(json.dumps(snap, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(dst)


def main() -> int:
    ch = socket.socket(fileno=int(sys.argv[1]))
    pkt = ch.recv(16384)
    start_params = json.loads(pkt[1:]) if pkt.startswith(b"C") and len(pkt) > 1 else {}

    stop_event = threading.Event()
    unload_event = threading.Event()

    def watch_parent():
        try:
            while not stop_event.is_set():
                data = ch.recv(1024)
                if not data or b"STOP" in data:
                    stop_event.set()
                    break
        except OSError:
            stop_event.set()

    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    threading.Thread(target=watch_parent, daemon=True).start()

    if "_focus_token" in start_params:
        from focus_v2 import serve_focus
        with (BASE / "device.lock").open("a") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return serve_focus(ch,start_params["_focus_token"],stop_event,_send_msg)

    sock_path = RUN / "calib.sock"
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(8)
    srv.settimeout(0.25)

    op_lock = threading.Lock()
    laser = LaserTtlController(129)
    session = CalibWebSession(
        op_lock=op_lock,
        calib_target_path=str(CALIB),
        calib_out_root=str(BASE / "calib_result"),
    )

    last_activity = time.monotonic()

    try:
        with (BASE / "device.lock").open("a") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                # Start camera preview immediately unless requested passive
                if start_params.pop("_start_cameras", True):
                    session.start(start_params)
            except Exception as exc:
                traceback.print_exc()
                ch.send(
                    b"!"
                    + json.dumps(
                        {"ok": False, "busy": False, "calib_active": False, "phase": "error", "message": str(exc)},
                        ensure_ascii=False,
                    ).encode("utf-8")
                )
                return 1

            ch.send(
                json.dumps(
                    {
                        "ok": True,
                        "busy": True,
                        "calib_active": True,
                        "phase": "calibrating",
                        "active_scan_id": None,
                        "message": "双目标定会话运行中",
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            )

            while not stop_event.is_set() and not unload_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    # Auto-exit cleanly if page closed without beacon and cameras aren't active
                    if not session.is_active() and (time.monotonic() - last_activity > 45.0):
                        break
                    continue

                with conn:
                    last_activity = time.monotonic()
                    try:
                        (n,) = struct.unpack("!I", _recv_exact(conn, 4))
                        req = json.loads(_recv_exact(conn, n).decode("utf-8"))
                        op = req.get("op", "state")
                        if op == "state":
                            st = session.get_state(since_frame=req.get("since_frame"))
                            try:
                                st["laser_on"] = bool(laser.status().get("on", False))
                            except Exception:
                                st["laser_on"] = False
                            st["ok"] = True
                            _save_snapshot(st)
                            _send_msg(conn, st)
                        elif op == "start":
                            st = session.start(req.get("params") or {})
                            st["ok"] = True
                            _send_msg(conn, st)
                        elif op == "params":
                            st = session.update_params(req.get("params") or {})
                            st["ok"] = True
                            _send_msg(conn, st)
                        elif op == "action":
                            st = session.perform_action(str(req.get("action", "")))
                            st["ok"] = True
                            _save_snapshot(st)
                            _send_msg(conn, st)
                        elif op == "stop":
                            st = session.stop()
                            st["ok"] = True
                            _save_snapshot(st)
                            _send_msg(conn, st)
                            if req.get("unload"):
                                unload_event.set()
                        else:
                            _send_msg(conn, {"ok": False, "error": f"unknown calib op: {op}"})
                    except Exception as exc:
                        _send_msg(conn, {"ok": False, "error": str(exc)})

            session.stop()
            _save_snapshot(session.get_state())
    except BlockingIOError:
        ch.send(
            b"!"
            + json.dumps(
                {"ok": False, "busy": False, "calib_active": False, "phase": "error", "message": "设备正在被其他任务占用"},
                ensure_ascii=False,
            ).encode("utf-8")
        )
        return 1
    finally:
        try:
            srv.close()
        except Exception:
            pass
        if sock_path.exists():
            sock_path.unlink()

    ch.send(
        b"!"
        + json.dumps(
            {"ok": True, "phase": "idle", "busy": False, "calib_active": False, "message": "标定已结束，硬件已释放"},
            ensure_ascii=False,
        ).encode("utf-8")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
