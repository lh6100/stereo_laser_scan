"""One privileged lease per scan. No paths or commands are supplied by the client."""
from pathlib import Path
import signal
import socket
import fcntl

policy = Path("/sys/devices/system/cpu/cpu7/cpufreq")
governor = policy / "scaling_governor"
def stop(*_):
    raise SystemExit

with socket.socket(fileno=0) as client, open("/run/stereo-v2-governor.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    before = governor.read_text().strip()
    if set((policy/"related_cpus").read_text().split()) != {"6","7"}:
        raise RuntimeError("CPU policy changed")
    signal.signal(signal.SIGTERM, stop)
    try:
        governor.write_text("performance\n")
        if governor.read_text().strip() != "performance":
            raise RuntimeError("Governor verification failed")
        client.sendall(b"1")
        client.settimeout(1230)
        client.recv(1)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        governor.write_text(before+"\n")
