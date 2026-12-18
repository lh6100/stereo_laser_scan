"""Storage policies for V2 results. Never modify the source archive or calibration."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

MIB = 1024**2
MODES = ("research", "standard", "compact", "features")
PATTERN = re.compile(r"(?:\.partial_)?scan_[0-9]{8}_[0-9]{6}(?:_[0-9]+|_fused(?:_[0-9]+)?)?")
LOCK = ".storage-protected"
POLICY = ".storage-policy.json"
KEEP_RECENT = 3


def mode_of(params):
    mode = params.get("save_mode", "research")
    if mode not in MODES:
        raise ValueError("无效的保存模式")
    return mode


def video_mode(params):
    mode = params.get("scan_video", "off")
    if mode not in ("off", "preview", "record", "both"):
        raise ValueError("无效的扫描视频模式")
    return mode


def feature_space(count, width, candidates=3):
    # Two copies during realignment or NPZ export, plus metadata and cycle log.
    return count * (width * (88*candidates+32)*2 + 4096) + 32*MIB


def required_bytes(count, width, height, recording=False, features=False):
    # The pipeline needs both PNG streams until epipolar verification is complete.
    return math.ceil(count * (width * height * 2.2 + 150000) + 512 * MIB
                     + (count * 300000 if recording else 0)
                     + (feature_space(count,width) if features else 0))


def capacity(root):
    total, used, free = shutil.disk_usage(root)
    return dict(total=total, used=used, free=free, low=free < total * .2)


def estimate(params, limits, free):
    from config import ROI_PRESETS, timed_period_s
    key = params.get("camera_mode", "bin2_full")
    cfg = ROI_PRESETS[key]
    width = cfg["roi_width"] or 2448 // cfg["binning"]
    height = cfg["roi_height"] or 2048 // cfg["binning"]
    if params.get("center_mode") == "limits":
        if not limits.get("ready"):
            return {}
        span = limits["right_rad"] - limits["left_rad"]
    else:
        span = math.radians(float(params["right_deg"]) - float(params["left_deg"]))
    speed = float(params["speed_rad_s"])
    if not .01 <= speed <= .075 or not 0 < span <= math.tau:
        return {}
    if params.get("trigger_mode") == "time":
        exposure = float(params["exposure_us"]) / 1e6
        count = 1 + math.floor((span / speed - .35 - .0045 - exposure) / timed_period_s(key))
    else:
        count = 1 + math.floor(span / math.radians(float(params["step_deg"])))
    if not 2 <= count <= 9999:
        return {}
    recording = video_mode(params) in ("record", "both")
    need = required_bytes(count, width, height, recording, mode_of(params)=="features")
    # Approximate stored size, not the admission test. PNG compression varies with exposure.
    cloud = count * width * 19
    standard = cloud * 2 + count * 700 + math.ceil((span / speed + 12) * 210000)
    expected = dict(research=standard + count * width * height * .60,
                    standard=standard, compact=cloud + 32768,
                    features=standard+count*width*120)[mode_of(params)]
    if recording:
        expected += (span / speed) * 2100000
    runs = 0 if free <= need else math.ceil((free - need) / expected)
    return dict(count=count, required=need, expected=round(expected), runs=runs)


def read_json(path):
    if path.is_symlink():
        raise ValueError("不支持符号链接")
    try:
        obj = json.loads(path.read_text(encoding="utf8"))
        return obj if isinstance(obj, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def auto_enabled(root):
    return read_json(root / POLICY).get("enabled") is True


def set_auto(root, enabled):
    if type(enabled) is not bool:
        raise ValueError("清理开关无效")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        f.write(json.dumps(dict(enabled=enabled)).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, root / POLICY)


def folder(root, key):
    if not isinstance(key, str) or not PATTERN.fullmatch(key):
        raise ValueError("无效的扫描编号")
    path = root / key
    if path.is_symlink() or not path.is_dir() or path.resolve().parent != root.resolve():
        raise ValueError("记录已变化，请刷新")
    return path


def protected(path):
    return os.path.lexists(path / LOCK)


def writable(path):
    if protected(path):
        raise ValueError(f"{path.name} 已锁定，请先解锁")


def entries(path):
    """Reject links even within image subdirectories, including for ZIP export."""
    for item in path.iterdir():
        mode = item.lstat().st_mode
        if stat.S_ISREG(mode):
            yield item
        elif stat.S_ISDIR(mode) and not item.is_mount():
            yield from entries(item)
        else:
            raise ValueError(f"{path.name} 含链接或特殊文件，已跳过")


def is_image(path, item):
    return ((item.parent in (path / "left", path / "right") and item.suffix.lower() == ".png")
            or (item.parent == path and bool(re.fullmatch(r"background_(?:[0-3]_)?(left|right)\.png",item.name))))


def has_cloud(path):
    cloud = path / "pointcloud.ply"
    if cloud.is_symlink() or not cloud.is_file():
        return False
    with cloud.open("rb") as f:
        header, end, _ = f.read(2048).partition(b"end_header\n")
        length = os.fstat(f.fileno()).st_size
    # Only accept complete V2 PLYs from reconstruct.write_ply_xyzrgb.
    match = re.fullmatch(
        rb"ply\nformat binary_little_endian 1\.0\nelement vertex ([1-9][0-9]*)\n"
        rb"property float x\nproperty float y\nproperty float z\n"
        rb"property uchar red\nproperty uchar green\nproperty uchar blue\n"
        rb"property float intensity\n", header)
    return bool(end and match and length == len(header) + len(end) + int(match[1]) * 19)


def inventory(root):
    rows = []
    for p in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        if not PATTERN.fullmatch(p.name) or p.is_symlink() or not p.is_dir():
            continue
        try:
            size = raw = 0
            for item in entries(p):
                length = item.stat().st_size
                size += length
                if is_image(p, item):
                    raw += length
            summary = read_json(p / "reconstruct_summary.json")
            rows.append(dict(id=p.name, size=size, raw=raw, locked=protected(p),
                             partial=p.name.startswith(".partial_"), cloud=has_cloud(p),
                             recoverable=p.name.startswith(".partial_") and (p/"stream.bin").is_file()
                                 and (p/"frames.csv").is_file() and not (root/p.name[9:]).exists(),
                             mode=summary.get("save_mode", "legacy"),
                             replay=bool(summary.get("source_id"))))
        except FileNotFoundError:
            continue
    return rows


def remove_images(path):
    writable(path)
    if not has_cloud(path):
        raise ValueError("没有有效点云，不能单独清理原图")
    files = [f for f in entries(path) if is_image(path, f)]
    # Commit the result and its metadata to the card before removing any input.
    for name in ("pointcloud.ply", "manifest.json", "reconstruct_summary.json"):
        with (path / name).open("rb") as f:
            os.fsync(f.fileno())
    for directory in (path, path.parent):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    for f in files:
        f.unlink()
    for side in ("left", "right"):
        sub = path / side
        if sub.is_dir() and not any(sub.iterdir()):
            sub.rmdir()


def finalize_mode(path, mode):
    """Only called on the just-written result after all validation and final publication."""
    if mode != "research":
        remove_images(path)
    if mode == "compact":
        for filename in ("measured.ply", "frames.csv", "motor_cycles.csv"):
            (path / filename).unlink(missing_ok=True)


def auto_prune(root, current):
    # Opt-in only, after a successful new scan. Keep the newest three raw sessions.
    if not auto_enabled(root) or not capacity(root)["low"]:
        return 0
    raw = [p for p in sorted(root.glob("scan_*"), reverse=True)
           if PATTERN.fullmatch(p.name) and not p.is_symlink()
           and (p / "left" / "0001.png").is_file()]
    cleared = 0
    for p in reversed(raw[KEEP_RECENT:]):
        if p == current or protected(p) or not has_cloud(p):
            continue
        summary = read_json(p / "reconstruct_summary.json")
        integrity = summary.get("integrity")
        if (summary.get("source_id") or summary.get("save_mode") != "research"
                or not isinstance(integrity, dict) or integrity.get("ok") is not True):
            continue
        if not capacity(root)["low"]:
            break
        remove_images(p)
        cleared += 1
    return cleared


def selection(root, keys):
    if not isinstance(keys, list) or not 1 <= len(keys) <= 100:
        raise ValueError("请选择 1 至 100 条记录")
    if any(not isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("编号无效或重复")
    return [folder(root, k) for k in keys]


def manage(root, body):
    action = body.get("action")
    if action == "auto":
        set_auto(root, body.get("enabled"))
        return
    paths = selection(root, body.get("ids"))
    if action not in ("lock", "unlock", "images", "partial"):
        raise ValueError("无效操作")
    for p in paths:
        if action in ("images", "partial"):
            writable(p)
            if p.name.startswith(".partial_") != (action == "partial"):
                raise ValueError("中断任务与已完成任务须分开处理")
            if action == "images" and (not has_cloud(p) or not (p / "manifest.json").is_file()
                                       or not (p / "reconstruct_summary.json").is_file()):
                raise ValueError("点云或参数文件不完整，不能清理原图")
            for _ in entries(p):
                pass
    for p in paths:
        if action == "lock":
            if not protected(p):
                (p / LOCK).touch(exist_ok=False)
        elif action == "unlock":
            (p / LOCK).unlink(missing_ok=True)
        elif action == "partial":
            shutil.rmtree(p)
        else:
            remove_images(p)


class ZipBuffer:
    """Non-seekable sink consumed by the HTTP generator in bounded chunks."""
    def __init__(self):
        self.data = bytearray()

    def write(self, chunk):
        self.data.extend(chunk)
        return len(chunk)

    def flush(self):
        pass

    def take(self):
        chunk = bytes(self.data)
        self.data.clear()
        return chunk


def zip_stream(files):
    buf = ZipBuffer()
    with zipfile.ZipFile(buf, "w", allowZip64=True, strict_timestamps=False) as z:
        for path, key in files:
            if path.is_dir():
                z.writestr(key + "/", b"")
                continue
            zi = zipfile.ZipInfo.from_file(path, key, strict_timestamps=False)
            with path.open("rb") as src, z.open(zi, "w") as out:
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    yield buf.take()
            yield buf.take()
    yield buf.take()

