"""Wire format: one UTF-8 message per AF_UNIX SEQPACKET; V2 never touches V1 outputs."""
import json
import os
from pathlib import Path
import re
import socket
import struct

BASE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("STEREO_RUN", BASE / "run"))
ARCHIVE = Path(os.environ.get("STEREO_ARCHIVE", "/home/pi/scans")).resolve()
RESULTS = Path(os.environ.get("STEREO_RESULTS", BASE / "sessions")).resolve()
CALIB = BASE / "stereo_calib.npz"
if RESULTS == ARCHIVE or ARCHIVE in RESULTS.parents or RESULTS in ARCHIVE.parents:
    raise ValueError("输入库和输出库必须相互独立")


def source(name):
    if not isinstance(name, str) or not re.fullmatch(r"scan_\d{8}_\d{6}(?:_\d+)?", name):
        raise ValueError("扫描编号无效")
    for root in (ARCHIVE, RESULTS):
        d = root / name
        if not d.is_symlink() and (d / "manifest.json").is_file() and (d / "left" / "0001.png").is_file():
            return d
    raise ValueError("找不到包含双目原图的历史扫描")


def request(cmd, body=None, timeout=2.0):
    msg = cmd.encode()
    if body is not None:
        msg += json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
    if len(msg) > 16000:
        raise ValueError("request too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as s:
        s.settimeout(timeout)
        s.connect(str(RUN / "engine.sock"))
        s.sendall(msg)
        return json.loads(s.recv(65536))


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("calib socket closed")
        buf.extend(chunk)
    return bytes(buf)


def calib_request(payload, timeout=12.0, *, focus=False):
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(RUN / ("focus.sock" if focus else "calib.sock")))
        s.sendall(struct.pack("!I", len(raw)) + raw)
        hdr = _recv_exact(s, 4)
        (n,) = struct.unpack("!I", hdr)
        return json.loads(_recv_exact(s, n).decode("utf-8"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["status", "stop", "replay", "caps", "laser"])
    ap.add_argument("scan_id", nargs="?")
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--zero-dy", action="store_true")
    a = ap.parse_args()
    if a.command == "replay":
        source(a.scan_id)
        res = request("R", dict(scan_id=a.scan_id, background=a.background, zero_dy=a.zero_dy))
    else:
        res = request(a.command.upper())
    print(json.dumps(res, ensure_ascii=False, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
