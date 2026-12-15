"""Lightweight UDP trigger relay running on NanoPi-R6C for Windows host calibration/capture."""
from __future__ import annotations

import argparse
import socket

from trigger_gpio import GpioTrigger


def serve(host: str = "0.0.0.0", port: int = 5005, gpio_num: int = 128, pulse_width_s: float = 0.001) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    print(f"GPIO trigger relay listening on {host}:{port} (gpio{gpio_num})", flush=True)
    with GpioTrigger(gpio_num=gpio_num, pulse_width_s=pulse_width_s) as trig:
        try:
            while True:
                data, addr = sock.recvfrom(256)
                cmd = data.strip().upper()
                if cmd == b"PING":
                    sock.sendto(b"PONG", addr)
                elif cmd == b"PULSE":
                    t = trig.pulse()
                    sock.sendto(f"OK {t:.6f}".encode("ascii"), addr)
                elif cmd == b"QUIT":
                    sock.sendto(b"BYE", addr)
                    break
        except KeyboardInterrupt:
            pass
    sock.close()


def main() -> int:
    p = argparse.ArgumentParser(description="NanoPi-R6C Pin 7 UDP 触发中继")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--gpio", type=int, default=128)
    p.add_argument("--width-ms", type=float, default=1.0)
    args = p.parse_args()
    serve(args.host, args.port, args.gpio, args.width_ms / 1000.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
