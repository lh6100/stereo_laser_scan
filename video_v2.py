"""Optional MPP consumers of the immutable Mono8 pair bank. No camera access."""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import cv2
import numpy as np


def preview_path(sid, create=False):
    root = Path("/dev/shm") / ("stereo-preview-%d" % os.getuid())
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError("预览目录权限异常")
    if create:
        for old in root.glob("scan_*.mp4"):
            old.unlink(missing_ok=True)
    return root / (sid + ".mp4")


def command(path, width, height, fps, preview):
    if width%4 or height%2:
        raise ValueError("视频要求宽度为 4 的倍数且高度为偶数")
    rate = Fraction(fps).limit_denominator(10000)
    args = ["gst-launch-1.0", "-q", "fdsrc", "fd=0", "blocksize=262144", "!",
            "rawvideoparse", "format=nv12", f"width={width}", f"height={height}",
            f"framerate={rate.numerator}/{rate.denominator}", "!"]
    if preview:
        return args + ["mpph264enc", "profile=baseline", "bps=1500000", "gop=4", "!",
                       "fdsink", "fd=1", "sync=false"]
    else:
        args += ["mpph265enc", "bps=8000000", f"gop={max(1,round(fps))}", "!",
                 "h265parse", "!", "video/x-h265,stream-format=hvc1", "!", "mp4mux"]
    return args + ["!", "filesink", "buffer-mode=unbuffered", "location=" + str(path)]


def remux(dest, fps, pipe):
    # The board's mp4mux emits invalid trun offsets for multi-sample fragments.
    # FFmpeg only packages the MPP bitstream, without decoding or re-encoding.
    return subprocess.Popen([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-probesize", "32", "-analyzeduration", "0",
        "-r", str(Fraction(fps).limit_denominator(10000)), "-f", "h264", "-i", "pipe:0",
        "-c:v", "copy", "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-flush_packets", "1", "-f", "mp4", str(dest)
    ], stdin=pipe, stdout=subprocess.DEVNULL)


def verify(path, count, width, height):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_packets", "-show_entries",
        "stream=codec_name,width,height,nb_read_packets", "-of", "json", str(path)
    ], timeout=6)
    stream, = json.loads(data)["streams"]
    if (stream["codec_name"], stream["width"], stream["height"], int(stream["nb_read_packets"])) != (
            "hevc", width, height, count):
        raise ValueError("录像帧数或尺寸校验失败")
    return path.stat().st_size


class CpuWindow:
    """Mean system activity between the first and last observed validated pairs."""
    def __init__(self):
        self.start = None
        self.finished = False
        self.summary = {}

    def sample(self, last):
        if self.start is not None and not last:
            return
        try:
            with open("/proc/stat") as f:
                rows = [line.split() for line in f if line.startswith("cpu")]
            snap = {row[0]: list(map(int,row[1:9])) for row in rows}
            if self.start is None:
                self.start = snap
            if last:
                self.finished = True
                for key, ticks in snap.items():
                    delta = [a-b for a,b in zip(ticks,self.start[key])]
                    if sum(delta)>0:
                        self.summary[key] = round(100*(1-(delta[3]+delta[4])/sum(delta)),2)
        except (OSError,KeyError,ValueError,IndexError):
            self.finished = True

    def usage(self):
        return self.summary


class ScanVideo:
    """Readers only retain indices. Capture never waits for video I/O."""
    def __init__(self, path, sid, bank, mode, fps):
        self.path, self.sid, self.bank = path, sid, bank
        self.fps = fps
        self.count = 0
        self.done = threading.Event()
        self.cancel = threading.Event()
        self.threads = []
        self.processes = {}
        self.result = dict(mode=mode, fps=round(fps, 5), streams={}, recording_ok=False)
        self.temp = None

    def start(self):
        mode = self.result["mode"]
        if mode == "off":
            return
        if self.bank is None:
            self.result["error"] = "内存不足，已跳过视频并保留原采集流程"
            return
        keys = ["left", "right"] if mode in ("both", "record") else []
        if mode in ("both", "preview"):
            keys.append("preview")
        for key in keys:
            stats = self.result["streams"][key] = dict(frames=0, peak_pending=0)
            t = threading.Thread(target=self._feed, args=(key, stats), daemon=True)
            try:
                t.start()
                self.threads.append(t)
            except RuntimeError as exc:
                stats["error"] = str(exc)

    def _feed(self, key, stats):
        proc = mux = None
        try:
            os.nice(7)
            preview = key == "preview"
            h, w = self.bank.shape[-2:]
            fps = self.fps
            step = 1
            if preview:
                step = max(1, round(fps / 15))
                fps /= step
                w, h = 816, max(48, round(408 * h / w)) * 2
                image = np.empty((2*h, w), np.uint8)
                h *= 2
                self.temp = dest = preview_path(self.sid, True)
            else:
                dest = self.path / (key + ".part.mp4")
                side = 0 if key == "left" else 1
            stats.update(width=w, height=h, fps=round(fps, 5))
            # Mono8 already supplies the Y plane. Reuse a constant neutral UV plane.
            chroma = memoryview(bytes([128]) * (w*h//2))
            proc = subprocess.Popen(command(dest, w, h, fps, preview),
                                    stdin=subprocess.PIPE, bufsize=0,
                                    stdout=subprocess.PIPE if preview else subprocess.DEVNULL)
            self.processes[key] = proc
            try:
                import fcntl
                fcntl.fcntl(proc.stdin.fileno(), fcntl.F_SETPIPE_SZ, 524288)
            except (ImportError, AttributeError, OSError):
                pass
            if preview:
                try:
                    self.processes["mux"] = mux = remux(dest, fps, proc.stdout)
                finally:
                    proc.stdout.close()
            index = 0
            while not self.cancel.is_set():
                available = self.count
                if index >= available:
                    if self.done.is_set() and index >= self.count:
                        break
                    if proc.poll() is not None:
                        raise RuntimeError("硬件编码器提前退出")
                    self.done.wait(.006)
                    continue
                stats["peak_pending"] = max(stats["peak_pending"], available-index)
                if preview:
                    index += ((available-1-index)//step)*step
                    for k in range(2):
                        cv2.resize(self.bank[index, k], (w, h//2), image[k*h//2:(k+1)*h//2],
                                   interpolation=cv2.INTER_LINEAR)
                    frame = image
                else:
                    frame = self.bank[index, side]
                for view in (memoryview(frame).cast("B"), chroma):
                    while view:
                        sent = os.write(proc.stdin.fileno(), view)
                        if not sent:
                            raise BrokenPipeError("编码管道关闭")
                        view = view[sent:]
                stats["frames"] += 1
                index += step
            proc.stdin.close()
            if proc.wait(timeout=4) or self.cancel.is_set():
                raise RuntimeError("视频编码未完成")
            if preview:
                if mux.wait(timeout=2):
                    raise RuntimeError("H.264 封装失败")
                stats["bytes"] = dest.stat().st_size
                stats["skipped"] = (self.count+step-1)//step - stats["frames"]
                if not stats["bytes"]:
                    raise ValueError("预览未输出")
        except Exception as exc:
            stats["error"] = str(exc)
        finally:
            if mux is not None and mux.poll() is None:
                mux.kill()
                mux.wait()
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdin.close()

    def finish(self, count, aborted=False):
        self.count = count
        if aborted:
            self.cancel.set()
        self.done.set()
        deadline = time.monotonic() + (0 if aborted else 6)
        for thread in self.threads:
            thread.join(max(0, deadline-time.monotonic()))
        if any(t.is_alive() for t in self.threads):
            self.cancel.set()
            for proc in list(self.processes.values()):
                if proc.poll() is None:
                    proc.kill()
            for thread in self.threads:
                thread.join(1)
        streams = self.result["streams"]
        try:
            if self.temp:
                self.temp.unlink(missing_ok=True)
            if "left" in streams:
                if aborted or not count or self.cancel.is_set():
                    raise ValueError("任务中断或录像超时")
                paths = []
                for key in ("left", "right"):
                    s = streams[key]
                    if "error" in s or s["frames"] != count:
                        raise ValueError("录像未收齐全部双目帧")
                    tmp = self.path / (key + ".part.mp4")
                    s["bytes"] = verify(tmp, count, s["width"], s["height"])
                    paths.append((tmp, self.path / (key + ".mp4")))
                for src, dst in paths:
                    src.replace(dst)
                self.result["recording_ok"] = True
            if "preview" in streams and "error" in streams["preview"]:
                self.result["error"] = "H.264 预览失败"
        except Exception as exc:
            self.result["error"] = str(exc)
        finally:
            if "left" in streams and not self.result["recording_ok"]:
                for key in ("left", "right"):
                    for suffix in (".part.mp4", ".mp4"):
                        (self.path / (key + suffix)).unlink(missing_ok=True)
        return self.result
