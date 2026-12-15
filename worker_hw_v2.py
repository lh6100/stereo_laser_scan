"""Serialized single-shot hardware worker spawned by stereo-engine (`H` command)."""
import fcntl
import json
import os
import signal
import socket
import sys
import traceback

from ipc_v2 import BASE, CALIB, RESULTS, RUN
from trigger_gpio import LaserTtlController
from web_app import DEFAULT_DM_REPO, ScannerWebService


def main() -> int:
    ch = socket.socket(fileno=int(sys.argv[1]))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    pkt = ch.recv(16384)
    if not pkt.startswith(b"H"):
        ch.send(b"!" + json.dumps({"ok": False, "error": "invalid hardware packet"}).encode())
        return 1
    req = json.loads(pkt[1:])
    cmd = str(req.get("cmd", "")).strip()

    try:
        with (BASE / "device.lock").open("a") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            svc = ScannerWebService(
                str(RESULTS),
                str(CALIB),
                DEFAULT_DM_REPO,
                limits_path=str(BASE / "motor_limits.json"),
                laser_ttl=LaserTtlController(129),
            )
            if cmd == "laser_set":
                out = svc.set_laser_state(bool(req.get("on", False)))
            elif cmd == "motor_status":
                out = svc.poll_motor()
            elif cmd == "mark_limit":
                limits = svc.mark_limit(str(req.get("side", "")))
                out = {"ok": True, "limits": limits}
            elif cmd == "clear_limits":
                limits = svc.clear_limits()
                out = {"ok": True, "limits": limits}
            elif cmd == "emergency_stop":
                out = svc.emergency_stop()
            elif cmd == "preview":
                out = svc.capture_preview(req.get("params") or {})
                tmp = RUN / "preview_latest.tmp"
                dst = RUN / "preview_latest.json"
                tmp.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                tmp.replace(dst)
                out = {"ok": True, "file": dst.name}
            else:
                out = {"ok": False, "error": f"未知硬件指令: {cmd}"}
    except BlockingIOError:
        out = {"ok": False, "error": "硬件设备忙，请稍后重试"}
    except Exception as exc:
        traceback.print_exc()
        out = {"ok": False, "error": str(exc)}

    ch.send(b"!" + json.dumps(out, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
