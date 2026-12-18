"""V2 post-run diagnostics and read-only recovery from interrupted captures."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time

import numpy as np
import storage_v2 as storage


def quality_gate(summary):
    """Recheck both the measured and applied offsets, including historical scans."""
    quality=dict(summary.get("quality") or {})
    flags=list(quality.get("flags") or [])
    def reject(reason):
        if reason not in flags:
            flags.append(reason)
        quality.update(allow_fusion=False,flags=flags)
    if summary.get("epipolar_dy_verified") is False and not summary.get("recovered_from"):
        reject("未独立验证当次极线误差")
    for k in ("epipolar_dy_full_px","measured_epipolar_dy_px"):
        v=summary.get(k)
        if v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>=4):
            reject("极线偏移告警")
    if summary.get("recovered_from"):
        quality["allow_fusion"]=False
    return quality


def small_text(f, tail=8192):
    if f.is_symlink() or not f.is_file():
        return ""
    with f.open("rb") as src:
        src.seek(max(0, f.stat().st_size-tail))
        return src.read(tail).decode("utf8", "replace").strip()


def atomic_json(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def system_info(path):
    return dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                kernel=platform.release(), cpu=sorted(os.sched_getaffinity(0)),
                free_bytes=shutil.disk_usage(path).free,
                isolated=small_text(Path("/sys/devices/system/cpu/isolated")))


def links(rig):
    out={}
    for side in ("left","right"):
        cam=getattr(rig,side)
        item=dict(ip=cam.ip, interface=cam.iface, packet_size=cam.packet_size,
                  width=cam.width, height=cam.height)
        if cam.iface:
            dev=Path("/sys/class/net")/cam.iface
            for field in ("carrier","speed","mtu","statistics/rx_errors","statistics/rx_dropped"):
                try:
                    item[field.split("/")[-1]]=small_text(dev/field)
                except OSError:
                    pass
        out[side]=item
    return out


def socket_stats(rig):
    """Snapshot Linux per-socket drops before closing GVSP sockets."""
    import socket
    out={}
    try:
        rows=[s.split() for s in Path("/proc/net/udp").read_text().splitlines()[1:]]
        for side in ("left","right"):
            sock=getattr(rig,side)._rx_sock
            inode=str(os.fstat(sock.fileno()).st_ino)
            item=dict(rcvbuf=sock.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF))
            for fields in rows:
                if len(fields)>=13 and fields[9]==inode:
                    item["drops"]=int(fields[-1])
                    break
            out[side]=item
    except (AttributeError,ValueError,OSError):
        pass
    return out


def cameras(path):
    f=path/"camera_stats.csv"
    info={}
    if f.is_file() and not f.is_symlink():
        with f.open(encoding="utf8") as rows:
            for row in csv.DictReader(rows):
                key=row.pop("side")
                if key in ("left","right"):
                    info[key]={k:int(v) for k,v in row.items()}
    return info


def evidence(path):
    info={}
    for name in ("frames.csv","motor_cycles.csv","stream.bin","pointcloud.ply"):
        f=path/name
        if not f.is_file() or f.is_symlink():
            continue
        info[name]=dict(bytes=f.stat().st_size)
        if name.endswith(".csv"):
            info[name]["last_lines"]=small_text(f,4096).splitlines()[-5:]
    for side in ("left","right"):
        d=path/side
        if d.is_dir() and not d.is_symlink():
            info[side+"_images"]=sum(1 for f in d.glob("*.png") if f.stem.isdecimal())
    return info


def read_report(path):
    report=storage.read_json(path/"diagnostics.json")
    if not report:
        report={"state":"legacy","id":path.name,"reason":"此任务未记录新版诊断"}
    if path.name.startswith(".partial_") and report.get("state")=="running":
        report.update(state="interrupted",reason="任务未正常收尾，请检查原生日志和系统日志")
    report["files"]=evidence(path)
    report["quality"]=quality_gate(storage.read_json(path/"reconstruct_summary.json"))
    report["cameras"]=cameras(path) or report.get("cameras",{})
    report["native_log_tail"]=small_text(path/"native.log")
    return report


def recover(root, key):
    """Publish only complete sequential CSV records backed by finite XYZ-I data."""
    src=storage.folder(root,key)
    if not key.startswith(".partial_scan_"):
        raise ValueError("仅能恢复中断任务")
    for _ in storage.entries(src):
        pass
    stream=src/"stream.bin"
    frames=src/"frames.csv"
    if not stream.is_file() or not frames.is_file():
        raise ValueError("缺少点云流或逐帧记录，原目录已保留")
    if (src/".realign").exists():
        raise ValueError("补偿重算中断，帧表与点云版本不确定，已保留现场")
    # The original task ID is unique. Never overwrite an existing published result.
    sid=key[len(".partial_"):]
    dest=root/sid
    if dest.exists() or dest.is_symlink():
        raise ValueError("对应结果已存在，请先查看已有点云")
    length=stream.stat().st_size
    rows=[]
    count=0
    issue=None
    with frames.open("rb") as f:
        header=f.readline(4096)
        columns=next(csv.reader([header.decode("ascii")]),[])
        if not {"trigger_index","points"} <= set(columns):
            raise ValueError("帧表缺少序号或点数")
        for line in iter(lambda:f.readline(4096),b""):
            try:
                values=next(csv.reader([line.decode("ascii")]))
                r=dict(zip(columns,values))
                n=int(r["points"])
                if (not line.endswith(b"\n") or len(columns)!=len(values)
                        or int(r["trigger_index"])!=len(rows)+1 or not 0<=n<=2448
                        or (count+n)*16>length or len(rows)>=9999):
                    raise ValueError
            except (ValueError,KeyError,csv.Error,StopIteration):
                issue=f"第 {len(rows)+1} 条记录或点云不完整，后续未使用"
                break
            rows.append(line)
            count+=n
    if count==0:
        raise ValueError("未找到可校验的连续点云，原目录已保留")
    if shutil.disk_usage(root).free < count*19 + frames.stat().st_size + 128*1024**2:
        raise ValueError("恢复空间不足，原目录已保留")
    data=np.memmap(stream,dtype="<f4",mode="r",shape=(count,4))
    if not np.isfinite(data).all() or np.any(data[:,2]<=0):
        raise ValueError("点云包含无效坐标，请保留源数据人工复核")
    from reconstruct import write_ply_xyzrgb
    reason="中断恢复，仅供复核，禁止融合"
    record=dict(recovered_from=key,committed_frames=len(rows),points=count,
                unused_bytes=length-count*16,issue=issue,source_files=evidence(src),
                stream_prefix_sha256=hashlib.sha256(memoryview(data)).hexdigest(),
                frames_prefix_sha256=hashlib.sha256(header+b"".join(rows)).hexdigest())
    summary=dict(scan_id=sid,scan_dir=str(dest),ply_path=str(dest/"pointcloud.ply"),
                 frames_processed=len(rows),raw_points=count,final_points=count,
                 save_mode="recovered",recovered_from=key,epipolar_dy_verified=False,
                 z_range_m=[float(data[:,2].min()),float(data[:,2].max())],
                 integrity=dict(ok=False,pairs_saved=len(rows)),quality=dict(allow_fusion=False,flags=[reason]))
    report=read_report(src)
    with tempfile.TemporaryDirectory(prefix=".recover-",dir=root) as tmp:
        p=Path(tmp)
        write_ply_xyzrgb(str(p/"pointcloud.ply"),data[:,:3],data[:,3])
        if not storage.has_cloud(p):
            raise ValueError("恢复点云大小校验失败")
        with (p/"frames.csv").open("wb") as f:
            f.write(header)
            f.writelines(rows)
        atomic_json(p/"reconstruct_summary.json",summary)
        atomic_json(p/"manifest.json",dict(scan_id=sid,save_mode="recovered",v2_mode="recovered",
                    recovery=record,integrity=summary["integrity"],reconstruction=summary,
                    calibration_sha256=report.get("calibration_sha256")))
        atomic_json(p/"diagnostics.json",dict(state="recovered",id=sid,recovery=record,source_report=report))
        for f in p.iterdir():
            with f.open("rb") as src_file:
                os.fsync(src_file.fileno())
        if storage.protected(src):
            (p/storage.LOCK).touch()
        p.rename(dest)
    return dict(scan_id=sid,frames=len(rows),points=count,issue=issue)

