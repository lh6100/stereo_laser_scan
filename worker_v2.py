"""Per-job calibration and device lifecycle adapter. Native code owns every hot path."""
from contextlib import contextmanager
from pathlib import Path
import csv
import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import math
import os
import shutil
import storage_v2 as storage
import video_v2
import subpixel_v2
import exposure_v2
import stability_v2 as stability
import faulthandler
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

import cv2
import dynamic_roi as droi
import dual_v2 as dual
import numpy as np
from ipc_v2 import BASE, ARCHIVE, CALIB, RESULTS, source
from reconstruct import LaserExtractConfig, StereoReconstructor, write_ply_xyzrgb, _ReconConfigC

P=ct.c_void_p
class Job(ct.Structure):
    _fields_=[(k,ct.c_int) for k in "w h rw rh frames workers slots pulse laser dark_reference clocked".split()]
    _fields_+=[(k,ct.c_double) for k in "step min_dt first last speed exposure".split()]
    _fields_+=[("source",ct.c_char_p),("out",ct.c_char_p)]
    _fields_+=[(k,P) for k in "left right l1 l2 r1 r2 vl vr bg_l bg_r q cfg".split()]
    _fields_+=[("bank",P),("peaks",P)]
    _fields_+=[(k,ct.c_int) for k in "bank_frames cache_mode capacity encoders".split()]
    _fields_+=[(k,P) for k in "stages replay_stages move_roi".split()]
    _fields_+=[("initial_stage",ct.c_int),("no_light",ct.c_int),("features",ct.c_int)]

def library():
    lib=ct.CDLL(str(BASE/"libpipeline.so"))
    expected=ct.sizeof(_ReconConfigC)*1000+subpixel_v2.PEAK.itemsize
    if lib.engine_profile_abi()!=expected or lib.stereo_profile_abi()!=expected:
        raise RuntimeError("亚像素算法与采集库不匹配")
    for name,ret,args in [
        ("init_error",ct.c_char_p,[]),
        ("metrics",None,[P,P]),
        ("png_pairs",ct.c_int,[P]),
        ("received",ct.c_int,[P]),
        ("job_size",ct.c_size_t,[]),("start",P,[P]),("hooks",P,[P]),
        ("progress",ct.c_int,[P,P]),("cancel",None,[P]),
        ("finish",ct.c_char_p,[P,P]),("free",None,[P])]:
        f=getattr(lib,"engine_"+name)
        f.argtypes=args
        f.restype=ret
    if lib.engine_job_size()!=ct.sizeof(Job):
        raise RuntimeError("incompatible engine ABI")
    return lib

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def save(path,data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text())

def dy_cache_path():
    return RESULTS / ".calibration" / "epipolar_dy_cache.json"

def read_dy_cache(calib_sha):
    cp = dy_cache_path()
    if not cp.is_file():
        return None
    try:
        data = read(cp)
        val = data.get(calib_sha)
        if val is not None and math.isfinite(float(val)) and abs(float(val)) < 4.0:
            return float(val)
    except Exception:
        return None
    return None

def write_dy_cache(calib_sha, dy):
    if not (math.isfinite(float(dy)) and abs(float(dy)) < 4.0):
        return
    cp = dy_cache_path()
    cp.parent.mkdir(exist_ok=True)
    data = {}
    if cp.is_file():
        try:
            data = read(cp)
        except Exception:
            data = {}
    data[calib_sha] = round(float(dy), 4)
    save(cp, data)

def estimate_bg(src,n):
    ids=[1,4,8,60,100,150,200,250,300,350,400] if n>=400 else np.unique(np.linspace(1,n,min(n,11),dtype=int))
    if len(ids)<5:
        raise ValueError("背景估计至少需要 5 对图像")
    result=[]
    for side in ("left","right"):
        seq=[cv2.imread(str(src/side/f"{i:04d}.png"),0) for i in ids]
        if any(x is None for x in seq):raise ValueError("背景采样帧缺失")
        result.append(np.ascontiguousarray(np.median(np.stack(seq),axis=0),dtype=np.uint8))
    return result

def check(condition,msg):
    if not condition:raise ValueError(msg)

def buffer_budget():
    """Leave headroom for calibration maps, six workspaces, receive buffers and OS."""
    mib=1<<20
    available=next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()
                   if s.startswith("MemAvailable:"))
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if not line.startswith("0::"):continue
        root=Path("/sys/fs/cgroup")
        group=root/line[3:].lstrip("/")
        while root in group.parents or group==root:
            try:
                free=int((group/"memory.max").read_text())-int((group/"memory.current").read_text())
                available=min(available,free)
            except (OSError,ValueError):
                pass
            group=group.parent
    return max(0,min(3328*mib,available*3//5,available-1700*mib))

def review(points,counts,dy,source_dy,missed):
    flags=[]
    far=float(np.mean(points[:,2]>7)) if len(points) else 0.
    if not len(points):flags.append("无有效点")
    if abs(dy)>=4 or abs(source_dy)>=4:flags.append("极线偏移告警")
    if far>.20:flags.append("远景占比偏高，需核对工作距离")
    if np.count_nonzero(counts)<0.5*len(counts):flags.append("非空截面不足一半")
    if missed:flags.append("采样网格缺口")
    return dict(allow_fusion=not flags,flags=flags,far_fraction=far,grid_missing=missed)

class Task:
    def __init__(self,channel,sid):
        self.ch=channel
        self.sid=sid
        self.path=RESULTS/(".partial_"+sid)
        self.final=RESULTS/sid
        self.stop=threading.Event()
        self.status=dict(active_scan_id=sid,triggers_fired=0,pairs_saved=0,progress_pct=0)
        self.t0=time.monotonic()
        self.live=False
        self.dual_parent=None
        self.save_mode="research"
        self.video_mode="off"
        self.missed=0
        self.timing={}
        self.extra={}
        self.bg=None
        self.src=None
        self.source_dy=0.
        self.dy=0.
        self.auto_dy=True
        self.measured_dy=None
        self.dy_verified=False
        self.dy_info=dict(verified=False,reason="not_evaluated")
        self.dy_auto_realigned=False
        self.n=0
        self.lib=library()
        self.stats=(ct.c_int*3)()
        self.diag={}
        self.rig=None
        self.dynamic=False
        self.switcher=None
        self.stage_ids=None
        self.live_slots=0
        self.native_log=None
        self.perf={}
        self.bank=None
        self.left_cache=None
        self.recon=None
        self.bank_valid=0
        self.has_dark=False
        self.realign=False

    def checkpoint(self, stage, error=None):
        path=self.path if self.path.is_dir() else self.final
        if not self.diag or not path.is_dir():
            return
        if error is not None:
            self.diag["failed_during"]=self.diag.get("stage","initializing")
        self.diag.update(stage=stage,system=stability.system_info(path),performance=self.perf,
                         elapsed_s=round(time.monotonic()-self.t0,3),status=self.status.copy(),
                         epipolar=self.dy_info,progress=list(self.stats),missed=self.missed)
        if self.rig is not None:
            self.diag["links"]=stability.links(self.rig)
        if stage in ("done","error","cancelled"):
            self.diag["state"]=stage
            self.diag["cameras"]=stability.cameras(path)
        if error is not None:
            self.diag.update(reason=str(error),exception=type(error).__name__,
                             traceback=traceback.format_exc(),files=stability.evidence(path),
                             native_log_tail=stability.small_text(path/"native.log"))
        stability.atomic_json(path/"diagnostics.json",self.diag)

    def send(self,phase,msg,final=False,**kwargs):
        self.status.update(ok=phase!="error",phase=phase,message=msg,busy=not final,**kwargs)
        data=json.dumps(self.status,ensure_ascii=False,allow_nan=False).encode()
        try:self.ch.send((b"!" if final else b"")+data)
        except (BrokenPipeError,ConnectionResetError):self.stop.set()

    def watch(self):
        try:self.ch.recv(16)
        finally:self.stop.set()

    def check(self):
        if self.stop.is_set():raise InterruptedError("任务已取消")

    def run(self):
        # Keep non-RT capture/PNG threads away from both hot cores. The pulse
        # and motor threads set and verify their own masks before operation.
        mask=os.sched_getaffinity(0)-{6,7}
        if mask:
            os.sched_setaffinity(0,mask)
        pkt=self.ch.recv(16384)
        self.live=pkt[:1]==b"L"
        p=json.loads(pkt[1:])
        check(isinstance(p,dict),"无效任务")
        threading.Thread(target=self.watch,daemon=True).start()
        self.path.mkdir(parents=True,exist_ok=False)
        check(RESULTS.is_dir() and not self.path.is_symlink(),"输出路径无效")
        self.diag=dict(id=self.sid,state="running",live=self.live,params=p,
                       pid=os.getpid(),start=stability.system_info(self.path))
        self.checkpoint("initializing")
        self.native_log=(self.path/"native.log").open("ab",buffering=0)
        faulthandler.enable(file=self.native_log)
        self.stderr_fd=os.dup(2)
        os.dup2(self.native_log.fileno(),2)
        self.save_mode=storage.mode_of(p) if self.live or p.get("save_mode")=="features" else "standard"
        if self.live:
            self.video_mode=storage.video_mode(p)
            self.status["scan_video"]=self.video_mode
        self.send("preparing","校验输入和标定")
        self.check()
        self.lib_hash={f.name:sha(f) for f in BASE.glob("*.so")}
        self.calib_hash=sha(CALIB)
        self.diag.update(calibration_sha256=self.calib_hash,libraries=self.lib_hash)
        self.checkpoint("preparing")
        self.job=Job()
        self.job.out=os.fsencode(self.path)
        self.job.pulse=self.job.laser=-1
        self.job.source=b""
        try:
            if self.live:
                import fcntl
                with (BASE/"device.lock").open("a") as device:
                    fcntl.flock(device,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if p.get("dual_exposure") is True:
                        return self.run_dual(p)
                    self.capture(p)
            else:self.replay(p)
            self.check()
            self.checkpoint("commit")
            self.commit()
        except Exception:
            # Capture has already shut down the laser, motor and native workers.
            if self.bank is not None and self.path.is_dir():
                try:self.spill_raw()
                except Exception as exc:self.perf["spill_error"]=str(exc)
            raise

    def dual_leg(self,p,index):
        direction,us=(("forward",4500),("reverse",9000))[index]
        sid=self.sid+str(index+1)
        leg=Task(self.ch,sid)
        leg.live=True
        leg.dual_parent=self.sid
        leg.stop=self.stop
        leg.save_mode="features"
        leg.lib_hash=self.lib_hash
        leg.calib_hash=self.calib_hash
        leg.path.mkdir(exist_ok=False)
        leg.job=Job(out=os.fsencode(leg.path),pulse=-1,laser=-1,source=b"")
        params=dict(p,scan_direction=direction,exposure_us=us)
        leg.diag=dict(id=sid,dual_parent=self.sid,live=True,params=params,state="running")
        prefix=("正向 4500 μs","反向 9000 μs")[index]
        def relay(phase,msg,final=False,**fields):
            fields["progress_pct"]=index*45+.45*fields.get("progress_pct",0)
            fields.update(dual_leg=index+1,stream_id=sid,dual_exposure=True)
            self.send("reconstructing" if final else phase,prefix+" · "+msg,False,**fields)
        leg.send=relay
        try:
            self.check()
            leg.checkpoint("initializing")
            leg.send("preparing","检查起点与相机")
            leg.capture(params)
            self.check()
            check(Path("/sys/class/gpio/gpio129/value").read_text().strip()=="0","未确认关光")
            leg.extra["dual_parent"]=self.sid
            leg.commit()
            m=read(leg.final/"manifest.json")
            dual.check_leg(m,direction,us)
            check(m["roi_dark"]==p["roi_dark"],"出光模式不符")
            check(leg.stats[0]==leg.n and leg.stats[1]==leg.n,"双曝光单程不完整")
            return leg.final,dict(id=sid,exposure_us=us,direction=direction,
                frames=leg.n,frames_with_laser=m["reconstruction"]["frames_with_laser"],
                points=m["reconstruction"]["raw_points"],
                duration_s=round(time.monotonic()-leg.t0,4),trigger_sd_us=m["trigger_stats"]["interval_sd_us"])
        except Exception as exc:
            if leg.path.is_dir() and leg.bank is not None:
                try:leg.spill_raw()
                except Exception:traceback.print_exc()
            leg.checkpoint("cancelled" if self.stop.is_set() else "error",exc)
            raise

    def run_dual(self,p):
        import gc
        from scanner import load_motor_limits
        dual.validate_request(p)
        limits=load_motor_limits(str(BASE/"motor_limits.json"))
        free=shutil.disk_usage(RESULTS).free
        estimate=storage.estimate(p,limits,free)
        check(estimate and free>estimate["required"]+estimate["expected"]+192*storage.MIB,
              "双曝光往返临时空间不足")
        legs=[]
        paths=[]
        dark=p["roi_dark"]
        self.diag.update(dual_legs=legs)
        for index in range(2):
            self.check()
            check(sha(CALIB)==self.calib_hash and limits==load_motor_limits(str(BASE/"motor_limits.json")),
                  "限位或标定发生变化")
            if index:
                self.send("preparing","正程结束，已关光，核验返程条件",progress_pct=45)
                if self.stop.wait(.5):self.check()
            path,info=self.dual_leg(p,index)
            paths.append(path)
            legs.append(info)
            self.checkpoint("forward_done" if not index else "return_done")
            gc.collect()
        self.check()
        self.send("reconstructing","关光往返校验" if dark else "核对双向几何与匹配置信度",
                  progress_pct=91,stream_id=None)
        n=sum(a["frames"] for a in legs)
        integrity=dict(ok=True,pairs_saved=n,triggers_fired=n,left_complete=n,right_complete=n,
                       incomplete_frames=0,pair_errors=0,dropped_stale=0,resync_count=0)
        if dark:
            report=dict(review_only=True,flags=["关光诊断"],points=0)
        else:
            cloud,report=dual.fuse(paths,self.path,self.check)
            self.check()
            write_ply_xyzrgb(str(self.path/"measured.ply"),cloud[:,:3],cloud[:,3])
            shutil.copyfile(self.path/"measured.ply",self.path/"pointcloud.ply")
            report["z_range_m"]=[float(cloud[:,2].min()),float(cloud[:,2].max())]
        qc=dict(flags=report["flags"],allow_fusion=not report["review_only"])
        total=round(time.monotonic()-self.t0,4)
        report.update(legs=legs,total_s=total,finish_s=round(total-sum(v["duration_s"] for v in legs),4))
        summary=dict(scan_id=self.sid,scan_dir=str(self.final),raw_points=report["points"],
            final_points=report["points"],frames_processed=n,
            frames_with_laser=sum(a["frames_with_laser"] for a in legs),
            z_range_m=report.get("z_range_m",[0,0]),quality=qc,save_mode="dual",dual=report,
            roi_dark=dark,integrity=integrity,elapsed_s=total,calibration_sha256=self.calib_hash,
            epipolar_dy_verified=not report["review_only"])
        save(self.path/"reconstruct_summary.json",summary)
        save(self.path/"manifest.json",dict(scan_id=self.sid,v2_mode="dual",pairs_saved=n,triggers_fired=n,
             save_mode="dual",calibration_sha256=self.calib_hash,integrity=integrity,reconstruction=summary))
        self.check()
        self.path.rename(self.final)
        self.checkpoint("done")
        title="关光往返完成" if dark else ("双曝光试验结果 · 需复核" if report["review_only"] else "双曝光融合完成")
        self.send("done",f"{title} · {n} 对 · {report['points']} 点 · {total:.1f} s",True,
                  stream_id=None,dual_exposure=True,dual=report,triggers_fired=n,pairs_saved=n,
                  progress_pct=100,last_integrity=integrity,quality=qc,points=report["points"])

    def spill_raw(self):
        if self.bank is None:return
        start=time.monotonic()
        def put(path,im):
            tmp=path.with_suffix(".part.png")
            if path.is_file() and path.stat().st_size:return
            check(cv2.imwrite(str(tmp),im),"原图回存失败")
            tmp.replace(path)
        for side in ("left","right"):(self.path/side).mkdir(exist_ok=True)
        if self.has_dark and not self.dynamic:
            for side,im in zip(("left","right"),self.bank[-1]):
                put(self.path/f"background_{side}.png",im)
        for i in range(self.bank_valid):
            for side,im in zip(("left","right"),self.bank[i]):
                put(self.path/side/f"{i+1:04d}.png",im)
            self.perf["spill_pairs"]=i+1
        self.perf["spill_s"]=round(time.monotonic()-start,4)

    def prepare_buffers(self):
        j=self.job
        start=time.monotonic()
        budget=buffer_budget()
        pair_bytes=2*j.w*j.h
        cache_bytes=self.n*j.rh*7*4
        check(0<self.n<=9999,"无效帧数")
        self.perf["budget_mib"]=budget>>20
        # The position-only cache does not store stripe profile diagnostics.
        if not j.features and not self.cfg.quality_matching and self.auto_dy and self.cfg.max_candidates_per_row<=3 and cache_bytes<=min(budget//8,128<<20):
            try:
                self.left_cache=np.empty((self.n,j.rh,7),np.float32)
                j.peaks=self.left_cache.ctypes.data
                j.capacity=self.n
                j.cache_mode=1
                budget-=cache_bytes
            except MemoryError:
                self.left_cache=None
        j.slots=min(512,max(j.workers,self.n+4))
        if pair_bytes*(self.n+1)<=budget:
            try:
                self.bank=np.empty((self.n+1,2,j.h,j.w),np.uint8)
                self.bank.fill(0)
                j.bank=self.bank.ctypes.data
                j.bank_frames=self.n
            except MemoryError:
                self.bank=None
        if j.no_light:check(self.bank is not None,"关光诊断内存不足，请缩短行程")
        if self.save_mode=="research" or self.bank is None:j.encoders=4
        if self.bank is None:
            j.slots=min(j.slots,budget//pair_bytes)
            check(j.slots>=min(64,self.n+4) and j.slots>=j.workers,"可用内存不足，请缩短扫描或降低分辨率")
        self.perf.update(raw_path="png" if self.save_mode=="research" else ("ram" if j.bank else "png_fallback"),
                         raw_mib=round(((self.n+1) if j.bank else j.slots)*pair_bytes/2**20,1),
                         buffer_s=round(time.monotonic()-start,4))

    def _estimate_scan_dy(self, img_dir, n, bg_pair=None):
        info=self.dy_info
        info.update(policy="rectified-v2",prior_dy_px=self.dy,target_dy_px=self.dy,decision="hold")
        if n < 5:
            info.update(verified=False,reason="insufficient_frames")
            return None
        if self.dynamic:
            raw=self._estimate_stages(img_dir,n)
        else:
            ids=np.unique(np.linspace(1,n,min(n,12),dtype=int))
            raw=self._estimate_subset(img_dir,ids,bg_pair,info)
            if raw is not None:
                raw=info.get("raw_dy_px",raw)
                if abs(raw-self.dy)>.6:
                    if n<24:
                        info.update(verified=False,reason="insufficient_crosscheck")
                        return None
                    remaining=np.setdiff1d(np.arange(1,n+1),ids)
                    others=remaining[((np.arange(12)+.5)*len(remaining)/12).astype(int)]
                    second_info=info["crosscheck"]={}
                    self.check()
                    second=self._estimate_subset(img_dir,others,bg_pair,second_info)
                    if second is not None:
                        second=second_info.get("raw_dy_px",second)
                    if second is None or not math.isfinite(second) or abs(raw-second)>1.:
                        info.update(verified=False,reason="inconsistent_subsets")
                        return None
                    if max(abs(raw),abs(second))>=4:
                        info.update(verified=False,reason="excessive_shift")
                        return None
                    raw=(raw+second)/2
        if raw is None:
            return None
        if not math.isfinite(raw) or abs(raw)>=4:
            info.update(verified=False,reason="excessive_shift")
            return None
        # Continuous transition. Hold within 0.6 px of the applied value,
        # ramp up to full correction at 1.2 px. Never round a fit to zero.
        delta=raw-self.dy
        step=min(abs(delta),max(0.,2*(abs(delta)-.6)))
        target=self.dy+math.copysign(step,delta)
        info.update(verified=True,reason="ok",consensus_dy_px=raw,target_dy_px=target,
                    decision="adjust" if step else "hold")
        return target

    def _estimate_stages(self,img_dir,n):
        info=self.dy_info
        fits=info["stages"]=[]
        if self.recon is None:self.recon=StereoReconstructor(str(CALIB),self.cfg)
        full=self.recon.get_bundle((2048,2448))
        for index in np.unique(self.stage_ids[:n]):
            idx=int(index)
            ids=np.flatnonzero(self.stage_ids[:n]==idx)+1
            row=dict(stage=idx,frames=len(ids),verified=False,subsets=[])
            fits.append(row)
            if len(ids)<8:
                row.update(reason="insufficient_frames")
                continue
            size=min(len(ids)//2,12)*2
            sel=ids[((np.arange(size)+.5)*len(ids)/size).astype(int)]
            crop=droi.crop_bundle(full,idx)
            refs=[]
            for side in ("left","right"):
                if self.job.dark_reference:
                    ref=cv2.imread(str(img_dir/f"background_{idx}_{side}.png"),0)
                    if ref is None:raise ValueError("动态 ROI 背景图缺失")
                    refs.append(ref)
            for subset in (sel[::2],sel[1::2]):
                self.check()
                pairs=[]
                for i in subset:
                    pair=[]
                    for k,side in enumerate(("left","right")):
                        im=self.bank[int(i)-1,k] if self.bank is not None else cv2.imread(str(img_dir/side/f"{i:04d}.png"),0)
                        if im is None or im.shape!=(512,2448):raise ValueError("动态 ROI 原图缺失或尺寸异常")
                        pair.append(cv2.subtract(im,refs[k]) if refs else im)
                    pairs.append(tuple(pair))
                diag=dict(samples=subset.tolist())
                self.recon.estimate_epipolar_dy(pairs,diagnostics=diag,rectified_bundle=crop)
                row["subsets"].append(diag)
            a,b=[d.get("raw_dy_px") if d.get("verified") else None for d in row["subsets"]]
            if a is None or b is None:
                row.update(reason="low_confidence")
            else:
                row.update(raw_dy_px=(a+b)/2,split_delta_px=abs(a-b))
                if abs(a-b)>1.:
                    row.update(reason="inconsistent_subsets")
                elif max(abs(a),abs(b))>=4:
                    row.update(reason="excessive_shift")
                else:
                    row.update(verified=True,reason="ok")
        values=[r["raw_dy_px"] for r in fits if r["verified"]]
        if values:
            median=float(np.median(values))
            info.update(raw_dy_px=median,stage_span_px=max(values)-min(values),
                        outlier_stages=[r["stage"] for r in fits if r["verified"] and abs(r["raw_dy_px"]-median)>1.0])
        if not values or len(values)!=len(fits):
            info.update(verified=False,reason="unverified_stage")
            return None
        if info["stage_span_px"]>1.5 or info["outlier_stages"]:
            info.update(verified=False,reason="inconsistent_stages")
            return None
        return median

    def _estimate_subset(self,img_dir,ids,bg_pair,info):
        info["samples"]=[int(i) for i in ids]
        if self.has_dark and self.bank is not None:bg_pair=self.bank[-1]
        if bg_pair is None:
            bgl = img_dir / "background_left.png"
            bgr = img_dir / "background_right.png"
            if bgl.is_file() and bgr.is_file():
                la0 = cv2.imread(str(bgl), 0)
                ra0 = cv2.imread(str(bgr), 0)
                if la0 is not None and ra0 is not None:
                    bg_pair = (la0, ra0)
        pairs = []
        for i in ids:
            if self.bank is not None:
                la,ra=self.bank[int(i)-1]
            else:
                la = cv2.imread(str(img_dir / "left" / f"{int(i):04d}.png"), 0)
                ra = cv2.imread(str(img_dir / "right" / f"{int(i):04d}.png"), 0)
            if la is None or ra is None:
                continue
            if bg_pair is not None and la.shape == bg_pair[0].shape and ra.shape == bg_pair[1].shape:
                la = cv2.subtract(la, bg_pair[0])
                ra = cv2.subtract(ra, bg_pair[1])
            pairs.append((la, ra))
        if len(pairs) < 4:
            return None
        if self.recon is None:self.recon=StereoReconstructor(str(CALIB),self.cfg)
        est = float(self.recon.estimate_epipolar_dy(pairs, roi=self.roi, diagnostics=info))
        if not info.get("verified"):
            return None
        if not math.isfinite(est) or abs(est) > 40.0:
            return None
        return est

    def _realign_live_output(self, n, target):
        self.send("reconstructing", f"检测到极线偏移 {self.measured_dy:+.2f} px，正在按 {target:+.2f} px 补偿重算...",
                  triggers_fired=n, pairs_saved=n, progress_pct=96)
        self.dy = float(target)
        realign_dir = self.path / ".realign"
        realign_dir.mkdir(exist_ok=True)
        bg_loaded = None
        if self.dynamic:
            bg_loaded=None
        elif self.has_dark and self.bank is not None:
            bg_loaded=list(self.bank[-1])
        elif self.job.dark_reference:
            bgl = cv2.imread(str(self.path / "background_left.png"), 0)
            bgr = cv2.imread(str(self.path / "background_right.png"), 0)
            if bgl is not None and bgr is not None:
                bg_loaded = [np.ascontiguousarray(bgl, dtype=np.uint8), np.ascontiguousarray(bgr, dtype=np.uint8)]
        orig_path, orig_live, orig_src, orig_bg = self.path, self.live, self.src, self.bg
        orig_pulse, orig_laser = self.job.pulse, self.job.laser
        try:
            self.live = False
            self.realign=True
            self.job.cache_mode=2 if self.left_cache is not None else 0
            self.src = orig_path
            self.path = realign_dir
            self.bg = bg_loaded
            self.job.frames = n
            self.job.source = os.fsencode(orig_path)
            self.job.out = os.fsencode(realign_dir)
            self.job.left = self.job.right = None
            self.job.pulse = self.job.laser = -1
            self.job.bg_l = self.job.bg_r = None
            with self.pipeline():
                pass
        finally:
            self.realign=False
            self.path, self.live, self.src, self.bg = orig_path, orig_live, orig_src, orig_bg
            self.job.pulse, self.job.laser = orig_pulse, orig_laser
            self.job.source = b""
            self.job.out = os.fsencode(orig_path)
        with (orig_path / "frames.csv").open() as f1, (realign_dir / "frames.csv").open() as f2:
            r1 = list(csv.DictReader(f1))
            r2 = list(csv.DictReader(f2))
        check(len(r1) == len(r2) == n, "极线补偿重算帧数不一致")
        fields = list(r1[0].keys())
        for a, b in zip(r1, r2):
            a["points"] = b["points"]
        tmp_csv = orig_path / "frames.csv.tmp"
        with tmp_csv.open("w", newline="") as out_f:
            w = csv.DictWriter(out_f, fieldnames=fields)
            w.writeheader()
            w.writerows(r1)
        tmp_csv.replace(orig_path / "frames.csv")
        (realign_dir / "stream.bin").replace(orig_path / "stream.bin")
        if self.job.features:
            for name in subpixel_v2.FILES:
                (realign_dir/name).replace(orig_path/name)
        shutil.rmtree(realign_dir, ignore_errors=True)
        self.dy_auto_realigned = True

    def replay(self,p):
        self.src=source(p["scan_id"])
        self.job.source=os.fsencode(self.src)
        self.extra=read(self.src/"manifest.json")
        b=read(self.src/"reconstruct_summary.json")
        self.extra.pop("reconstruction",None)
        self.extra["source_integrity"]=self.extra.get("integrity")
        self.missed=int(b.get("quality",{}).get("grid_missing",0))
        self.extra["source_triggers"]=self.extra.get("triggers_fired")
        self.n=int(self.extra["pairs_saved"])
        self.job.frames=self.n
        check(0<self.n<=9999 and len(self.extra["records"])==self.n,"清单帧数不一致")
        check(self.extra.get("integrity",{}).get("ok",True) and self.extra.get("all_complete",True),"原始采集不完整")
        for i,r in enumerate(self.extra["records"],1):
            check(r.get("trigger_index",i)==i,"原始帧序不连续")
            check(r.get("left_complete",True) and r.get("right_complete",True),f"第 {i} 对图像原始数据包不完整")
        self.roi=self.extra.get("camera_roi")
        self.dynamic=bool(self.extra.get("dynamic_roi"))
        if self.dynamic:
            check(self.calib_hash==self.extra.get("calibration_sha256")==droi.CALIB_SHA,"动态 ROI 标定不匹配")
            self.stage_ids=droi.sequence(self.extra["records"],self.extra.get("scan_direction","forward"))
            self.job.dark_reference=int(self.extra.get("background")=="dark_mean_3")
        im=cv2.imread(str(self.src/"left"/"0001.png"),0)
        check(im is not None,"首帧不可读")
        self.job.h,self.job.w=im.shape
        config=dict(b.get("extract_config",{}))
        config.update({key:p[key] for key in ("subpixel_method","quality_matching") if key in p})
        self.cfg=LaserExtractConfig(**config)
        if self.save_mode=="features":
            need=storage.feature_space(self.n,self.job.w,self.cfg.max_candidates_per_row)+512*storage.MIB
            check(shutil.disk_usage(self.path).free>need,"空间不足，无法导出历史亚像素特征")
        self.cfg.voxel_size_m=0
        self.source_dy=float(b.get("epipolar_dy_full_px") or 0)
        check(math.isfinite(self.source_dy) and abs(self.source_dy)<=40,"无效极线偏移")
        if p.get("background") and not self.dynamic:self.bg=estimate_bg(self.src,self.n)
        if p.get("zero_dy"):
            self.auto_dy=False
            self.dy=0.
        elif p.get("epipolar_dy_px") is not None:
            self.auto_dy=False
            self.dy=float(p["epipolar_dy_px"])
            check(math.isfinite(self.dy) and abs(self.dy)<=40,"无效极线偏移")
        else:
            self.auto_dy=True
            before=time.monotonic()
            est_dy=self._estimate_scan_dy(self.src,self.n,bg_pair=self.bg)
            self.perf["epipolar_s"]=round(time.monotonic()-before,4)
            if est_dy is not None:
                self.dy=est_dy
                self.measured_dy=self.dy_info["consensus_dy_px"]
                self.dy_verified=True
            else:
                # Legacy source corrections used a different coordinate system.
                self.measured_dy=self.dy_info.get("raw_dy_px")
        self.extra["source_scan"]=self.src.name
        self.extra["source_manifest_sha256"]=sha(self.src/"manifest.json")
        self.extra["historical_calibration_verified"]=bool(self.dy_verified)
        self.extra["replay_expected_points"]=b.get("raw_points")
        with self.pipeline():pass

    @contextmanager
    def pipeline(self):
        begin=time.monotonic()
        j=self.job
        j.rw,j.rh=j.h,j.w
        if self.dynamic:j.rw=1024
        check(0<j.w<=2448 and 0<j.h<=2048,"图像尺寸错误")
        j.workers = 6
        j.features=int(self.save_mode=="features" and not j.no_light)
        if j.features:
            check(1<=self.cfg.max_candidates_per_row<=3,"亚像素特征支持每行 1～3 个候选")
        if self.live:self.prepare_buffers()
        else:j.slots=18
        info=self.perf["realign" if self.realign else "pipeline"]=dict(
            workers=j.workers,slots=j.slots,encoders=j.encoders if self.live else 0,
            left_cache=("off","store","reuse")[j.cache_mode])
        maps=time.monotonic()
        if self.recon is None:self.recon=StereoReconstructor(str(CALIB),self.cfg)
        recon=self.recon
        recon.set_epipolar_dy(self.dy)
        if self.dynamic:
            b=recon.get_bundle((2048,2448))
            stages,keep_alive=droi.maps(b)
            j.stages=ct.addressof(stages)
            if self.live:
                j.move_roi=ct.cast(self.switcher.callback,P).value
            else:
                check(len(self.stage_ids)==j.frames,"动态 ROI 帧数不匹配")
                j.replay_stages=self.stage_ids.ctypes.data
        else:
            b=recon.get_bundle((j.rw,j.rh),roi=self.roi)
        if j.features:
            self.feature_q=[b["Q"].copy()]
            if self.dynamic:
                self.feature_q=[np.ctypeslib.as_array(ct.cast(s.q,ct.POINTER(ct.c_double)),
                                shape=(16,)).reshape(4,4).copy() for s in stages]
        cfg=recon._build_native_config(b)
        j.cfg=ct.addressof(cfg)
        for k,name in zip(["l1","l2","r1","r2","vl","vr","q"],
                          ["raw_l1","raw_l2","raw_r1_eff","raw_r2_eff","valid_l_u8","valid_r_u8_eff","Q"]):
            setattr(j,k,b[name].ctypes.data)
        if self.bg:
            check(all(x.shape==(j.h,j.w) for x in self.bg),"背景尺寸不一致")
            j.bg_l,j.bg_r=[x.ctypes.data for x in self.bg]
        self.check()
        init=time.monotonic()
        info["maps_s"]=round(init-maps,4)
        if self.live:self.perf["prepare_s"]=round(init-self.t0,4)
        ptr=self.lib.engine_start(ct.byref(j))
        if not ptr:
            raise RuntimeError("引擎初始化失败 · "+(self.lib.engine_init_error() or b"unknown").decode(errors="replace"))
        ready=time.monotonic()
        info["start_s"]=round(ready-init,4)
        if self.live:self.has_dark=bool(j.dark_reference)
        video=None
        if self.live and self.video_mode!="off":
            period=j.min_dt if j.clocked else max(j.min_dt,j.step/j.speed)
            video=video_v2.ScanVideo(self.path,self.sid,self.bank,self.video_mode,1/period)
            video.start()
        complete=threading.Event()
        def monitor():
            cpu=video_v2.CpuWindow()
            next_status=0
            while not complete.wait(.015 if self.live else .075):
                if self.live:
                    received=self.lib.engine_received(ptr)
                    if video:video.count=received
                    if received and not cpu.finished:
                        cpu.sample(received>=self.n)
                        if cpu.finished:info["capture_cpu"]=cpu.usage()
                if time.monotonic()<next_status:continue
                next_status=time.monotonic()+.07
                if self.stop.is_set():self.lib.engine_cancel(ptr)
                self.lib.engine_progress(ptr,self.stats)
                n,w,q=self.stats
                saving=self.live and j.encoders>0
                saved=self.lib.engine_png_pairs(ptr) if saving else 0
                msg="在线单程扫描" if self.live else "离线重建 · "+self.src.name
                if j.no_light:msg="关光诊断 · 实际角度分段 ROI"
                if self.realign:msg=f"极线补偿重算 {w}/{self.n} 对"
                if saving:msg+=f" · 原图已写入 {saved}/{self.n} 对"
                draining=self.live and j.clocked and n>=self.n
                if draining:msg=msg.replace("在线单程扫描","采集完成，处理剩余队列")
                self.send("scanning" if self.live and not draining else "reconstructing",msg,
                          triggers_fired=self.n if self.realign else n,pairs_saved=w,queue_peak=q,
                          progress_pct=97 if self.realign else min(96,round(w*96/max(self.n,1))))
        t=threading.Thread(target=monitor)
        t.start()
        try:
            err_exc = None
            try:
                self.check()
                yield ptr
            except BaseException as exc:
                err_exc = exc
                self.lib.engine_cancel(ptr)
            finally:
                missed = ct.c_int()
                returned=time.monotonic()
                error = self.lib.engine_finish(ptr, ct.byref(missed))
                finished=time.monotonic()
                values=(ct.c_double*10)()
                self.lib.engine_metrics(ptr,values)
                if self.live and j.bank:self.bank_valid=int(values[0])
                info.update(received=int(values[0]),png_pairs=int(values[1]),png_peak=int(values[2]),
                            recon_peak=int(values[3]),decode_sum_s=round(values[4],4),
                            recon_sum_s=round(values[5],4),png_sum_s=round(values[6],4),
                            publish_s=round(values[7],4),first_result_s=round(values[8],4),
                            capture_span_s=round(values[9],4),wall_s=round(finished-begin,4),
                            run_s=round(finished-ready,4))
                if self.live:
                    info.update(motion_s=round(returned-ready,4),drain_s=round(finished-returned,4))
                    self.diag["udp"]=stability.socket_stats(self.rig)
                # A second offline pass for epipolar alignment has no trigger grid.
                if self.live:
                    self.missed = missed.value
                complete.set()
                t.join()
                if video:
                    try:
                        self.perf["video"]=video.finish(int(values[0]),bool(error or err_exc or self.stop.is_set()))
                    except Exception as exc:
                        self.perf["video"]=dict(mode=self.video_mode,error=str(exc),recording_ok=False)
                        traceback.print_exc()
                self.lib.engine_progress(ptr, self.stats)
            if err_exc is not None:
                if error:
                    err_msg = error.decode(errors="replace")
                    if err_msg != "stopped":
                        raise RuntimeError(f"{err_msg} ({err_exc})") from err_exc
                raise err_exc
            self.check()
            if error:
                raise RuntimeError(error.decode(errors="replace"))
        finally:
            self.lib.engine_free(ptr)

    def capture(self,p):
        from scanner import load_motor_limits, resolve_sweep_bounds, _load_dm_modules
        from pos_vel import run_position, motor_period, select_sweep
        from config import camera_config_from_params, ROI_PRESETS, timed_period_s, check_timed_roi
        from trigger_gpio import LaserTtlController,GpioTrigger
        from gige_camera import DualCameraSyncRig
        check(subprocess.run(["systemctl","is-active","stereo-laser-web.service"],capture_output=True).stdout.strip()==b"inactive","旧扫描服务未停止，拒绝接管")
        mode = p.get("control_mode", "MIT_RT")
        motor_hz = p.get("motor_hz", 1000)
        profile=p.get("mit_profile","off")
        requested=p.get("scan_direction","forward")
        check(requested in ("auto","forward","reverse"),"扫描方向无效")
        check(requested=="forward" or profile=="off","低速补偿仅支持固定正向")
        check(profile=="off" or (profile in ("ripple","damping","combined") and mode=="MIT_RT" and
              p.get("center_mode")=="limits" and motor_hz==1000 and float(p.get("speed_rad_s",0))==.038 and
              p.get("camera_mode")==droi.MODE and p.get("trigger_mode","time")=="time"),
              "补偿仅适用于 MIT_RT 1000 Hz、动态 ROI 等时触发、0.038 rad/s 及原限位全程")
        period = motor_period(mode, motor_hz)
        check(motor_hz == 1000 or p.get("trigger_mode","time") == "time",
              "对照频率仅用于等时触发")
        check(mode in ("MIT_RT","MIT_RT_COUNT","POS_VEL") and p.get("one_way",True) is True,
              "请使用单程 MIT_RT、MIT_RT_COUNT 或 POS_VEL")
        check(p.get("camera_mode") in ROI_PRESETS,"请选择已验证的相机 ROI")
        check(p.get("center_mode") in ("limits","current","zero","absolute"),"无效角度模式")
        cam,minimum=camera_config_from_params(p)
        j=self.job
        if p.get("zero_dy"):
            self.auto_dy=False
            self.dy=0.
        elif p.get("epipolar_dy_px") is not None:
            self.auto_dy=False
            self.dy=float(p["epipolar_dy_px"])
            check(math.isfinite(self.dy) and abs(self.dy)<=40,"无效极线偏移")
        else:
            self.auto_dy=True
            self.dy_key=self.calib_hash+":"+p["camera_mode"]+":rectified-v2"
            cached_dy=read_dy_cache(self.dy_key)
            self.dy=cached_dy if cached_dy is not None else 0.
        self.source_dy=self.dy
        j.dark_reference=int(p.get("dark_reference") is True)
        trigger_mode=p.get("trigger_mode","time")
        check(trigger_mode in ("time","angle"),"触发模式无效")
        j.clocked=int(trigger_mode=="time")
        self.dynamic=p["camera_mode"]==droi.MODE
        if self.dynamic:
            check(self.calib_hash==droi.CALIB_SHA,"动态 ROI 已更换标定，需要重新核对角度窗口表")
            check(j.clocked and cam.exposure_us<=9000,"动态 ROI 仅支持等时触发，曝光不超过 9000 μs")
            check(type(p.get("roi_dark",True)) is bool,"关光诊断参数错误")
            j.no_light=int(p.get("roi_dark",True))
            if j.no_light:
                self.auto_dy=False
                self.save_mode="standard"
            self.diag.update(dynamic_roi=droi.PLAN,roi_dark=bool(j.no_light))
        j.min_dt=timed_period_s(p["camera_mode"]) if j.clocked else max(minimum,float(p.get("min_interval_s") or minimum))
        j.speed=float(p.get("speed_rad_s",.025))
        j.step=j.speed*j.min_dt if j.clocked else math.radians(float(p.get("step_deg",.06)))
        j.exposure=cam.exposure_us/1e6
        check(.01<=j.speed<=.075, f"摆动速度 {j.speed:.3f} rad/s 需在 0.010~0.075 rad/s 之间")
        if not j.clocked:
            check(.0004<=j.step<=.01, f"触发步长 {math.degrees(j.step):.3f}° 超出有效范围")
            check(j.step/j.speed>=j.min_dt - 1e-6, f"触发间隔 {j.step/j.speed*1000:.1f} ms 小于当前ROI最短周期 {j.min_dt*1000:.1f} ms，请增大步长或降低速度")
        check(0<j.exposure<=min(.01,j.min_dt) and 0<=cam.gain_db<=24,"曝光或增益超出范围")
        self.cfg=LaserExtractConfig(min_intensity=float(p.get("min_intensity",20)),min_contrast=float(p.get("min_contrast",12)),
            z_min_m=float(p.get("z_min_m",1.5)),z_max_m=float(p.get("z_max_m",7)),
            subpixel_method=p.get("subpixel_method","legacy"),quality_matching=p.get("quality_matching",False))
        check(0.1<=self.cfg.z_min_m<self.cfg.z_max_m<=30 and 0<self.cfg.min_intensity<=255 and 0<self.cfg.min_contrast<=255,"重建参数无效")
        check(not float(p.get("voxel_m",0)),"体素下采样请在重建后执行")
        limits=load_motor_limits(str(BASE/"motor_limits.json"))
        check(limits.get("ready"),"请先确认安全限位")
        self.check()
        laser=LaserTtlController(129)
        laser.set_state(False)
        check(not laser.is_on(),"无法确认关光")
        Driver,*_=_load_dm_modules("/home/pi/dm-j4310-socketcan")
        drv=Driver(channel="can0",motor_id=1,feedback_id=0,motor_type="4310")
        rig=DualCameraSyncRig(cam)
        self.rig=rig
        self.diag.update(motor_hz=motor_hz,control_mode=mode,trigger_period_s=j.min_dt)
        self.checkpoint("connecting")
        rig.left.engine_consumer=rig.right.engine_consumer=True
        try:
            drv.connect()
            initial=drv.poll_status()
            left,right=float(p.get("left_deg",-15)),float(p.get("right_deg",15))
            check(math.isfinite(left) and math.isfinite(right) and left<right,"角度无效")
            lo,hi,center,bounds=resolve_sweep_bounds(initial.pos,left,right,p["center_mode"],limits)
            j.first,j.last,direction=select_sweep(requested,initial.pos,lo,hi)
            if self.dual_parent and direction=="reverse":
                check(abs(initial.pos-j.first)<.005,"返程起点偏离，拒绝自动运动")
            span=hi-lo
            sweep_info=dict(direction_mode=requested,scan_direction=direction,
                            actual_bounds_rad=[lo,hi],sweep_endpoints_rad=[j.first,j.last],
                            initial_motor_rad=initial.pos,approach_rad=abs(initial.pos-j.first))
            self.diag.update(sweep_info)
            self.status.update(scan_direction=direction,direction_mode=requested)
            if self.dynamic:
                j.initial_stage=droi.initial(j.first)
                droi.initial(j.last)
            pos_tol = 0.005
            check(
                bounds[0] - pos_tol <= initial.pos <= bounds[1] + pos_tol,
                f"当前电机位置 {math.degrees(initial.pos):.2f}° 超出安全限位 [{math.degrees(bounds[0]):.2f}°, {math.degrees(bounds[1]):.2f}°] 容差范围，请微调回区间内或重新记录限位",
            )
            self.n=int(span/j.step)+1
            if j.clocked:
                cruise_time=span/j.speed-.35
                self.n=1+math.floor((cruise_time-.0045-j.exposure)/j.min_dt)
                check(2<=self.n<10000,"无效等时采集长度")
            duration=span*2/j.speed+(bounds[1]-bounds[0])/.05+10
            with rig, GpioTrigger(128,.0003) as trigger:
                self.roi=rig.roi_summary()
                if self.dynamic:
                    self.switcher=droi.Switcher(rig)
                    self.diag["roi_writes"]=self.switcher.log
                    for k,side in enumerate(("left","right")):
                        self.roi[side]["offset_y"]=droi.PLAN[j.initial_stage][k+1]
                j.w,j.h=self.roi["width"],self.roi["height"]
                if j.clocked:
                    check_timed_roi(p["camera_mode"],self.roi)
                check((j.w,j.h)==(rig.right.width,rig.right.height),"双目尺寸不一致")
                required=storage.required_bytes(self.n,j.w,j.h,self.video_mode in ("record","both"),
                                                self.save_mode=="features")
                free=shutil.disk_usage(self.path).free
                check(free>required,f"磁盘空间不足，临时采集需要 {required/1024**3:.2f} GiB，当前可用 {free/1024**3:.2f} GiB")
                for side in ("left","right"):(self.path/side).mkdir()
                j.left,j.right=rig.left._native_rx_handle,rig.right._native_rx_handle
                self.diag.update(expected_pairs=self.n,roi=self.roi)
                self.checkpoint("capture")
                check(j.left and j.right,"原生采集未启动")
                j.pulse=trigger._fd
                with open("/sys/class/gpio/gpio129/value","r+b",buffering=0) as ttl:
                    j.laser=ttl.fileno()
                    with self.pipeline() as ptr:
                        hooks=self.lib.engine_hooks(ptr)
                        def abort():
                            return self.stop.is_set() or bool(self.lib.engine_progress(ptr,(ct.c_int*3)()))
                        self.check()
                        self.timing=run_position(drv,j.first,j.last,j.speed,bounds,duration,
                                                 self.path/"motor_cycles.csv",abort,hooks,control_mode=mode,
                                                 motor_hz=motor_hz,mit_profile=profile)
                        check(not abort(),"采集错误或已停止")
                if self.dual_parent:
                    from motor_driver import check_healthy
                    end=drv.poll_status()
                    check_healthy(end,enabled=False,speed_limit=.25,max_temp=60)
                    check(abs(end.pos-j.last)<.005,"单程终点偏离，停止往返")
                self.extra=dict(camera_config=asdict(cam),camera_roi=self.roi,binning=cam.binning,camera_mode=p["camera_mode"],
                    motor_backend="cpp",control_mode=mode,step_deg=math.degrees(j.step),speed_rad_s=j.speed,
                    motor_native_timing=self.timing,center_rad=center,**sweep_info,
                    period_s=period,motor_hz=motor_hz,min_interval_s=j.min_dt,trigger_mode=trigger_mode,
                    trigger_period_s=j.min_dt if j.clocked else None,
                    timed_count=self.n if j.clocked else None,
                    packet_sizes=[rig.left.packet_size,rig.right.packet_size])
                if self.dynamic:
                    self.extra.update(dynamic_roi=droi.PLAN,roi_dark=bool(j.no_light),roi_writes=self.switcher.log)
        finally:
            if self.switcher:self.switcher.close()
            try:laser.set_state(False)
            finally:drv.close()

    def commit(self):
        start=time.monotonic()
        n,w,q=self.stats
        live_q=int(q)
        self.live_slots=self.job.slots
        check(n==w and n>0,"未完成全部帧")
        self.send("reconstructing","核对帧序与极线误差",triggers_fired=n,pairs_saved=w,progress_pct=96)
        with (self.path/"frames.csv").open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==n and all(int(r["trigger_index"])==i for i,r in enumerate(rows,1)),"帧序错误")
        counts=[int(r["points"]) for r in rows]
        if self.live:
            verify=time.monotonic()
            if self.dynamic:
                direction=self.extra["scan_direction"]
                self.stage_ids=droi.sequence(rows,direction)
                self.extra["roi_stats"]=droi.statistics(rows,direction)
                if self.extra["actual_bounds_rad"]==[droi.PLAN[0][0],-.372511]:
                    check(self.extra["roi_stats"]["switches"]==3,"全程动态 ROI 未完成 3 次切换")
                self.diag["roi_stats"]=self.extra["roi_stats"]
            if self.job.clocked:
                check(n==self.n and self.missed==0,"等时触发序列不完整")
                dt=np.diff([float(r["t_trigger_mono"]) for r in rows])
                waits=[float(r["spacing_wait_us"]) for r in rows]
                self.extra["trigger_stats"]=dict(period_s=self.job.min_dt,interval_sd_us=float(dt.std()*1e6),
                    spacing_adjustments=sum(v>0 for v in waits),max_spacing_wait_us=max(waits),
                    max_gpio_write_us=max(float(r["gpio_write_us"]) for r in rows),
                    max_error_us=float(np.max(np.abs(dt-self.job.min_dt))*1e6),cpu=6,fifo=30,
                    cadence="CLOCK_MONOTONIC absolute",count=n)
            if self.bank is not None:
                check(self.bank_valid==n and n<=self.job.bank_frames,"内存图像数不一致")
            if self.bank is None or self.save_mode=="research":
                for side in ("left","right"):
                    check(all((self.path/side/f"{i:04d}.png").stat().st_size>0 for i in range(1,n+1)),"图像未完整保存")
            self.perf["verify_s"]=round(time.monotonic()-verify,4)
            if self.auto_dy and n>=5 and int(np.count_nonzero(counts))>=5:
                before=time.monotonic()
                est_dy=self._estimate_scan_dy(self.path,n)
                self.measured_dy=self.dy_info.get("raw_dy_px")
                self.perf["epipolar_s"]=round(time.monotonic()-before,4)
                if est_dy is not None:
                    self.measured_dy=self.dy_info["consensus_dy_px"]
                    self.dy_verified=True
                    if abs(est_dy-self.dy)>1e-7:
                        self._realign_live_output(n,est_dy)
                        with (self.path/"frames.csv").open() as f:rows=list(csv.DictReader(f))
                        counts=[int(r["points"]) for r in rows]
            records=[]
            for r in rows:
                d={k:(int(v) if k in ("trigger_index","left_ts_ns","right_ts_ns","block_id","points") else float(v)) for k,v in r.items()}
                d.update(left_complete=True,right_complete=True,
                         exposure_mid_est_mono=d["t_trigger_mono"]+self.job.exposure/2,
                         motor_pos_deg_rel=math.degrees(d["motor_pos_rad"]-self.extra["center_rad"]))
                records.append(d)
            self.extra["records"]=records
        stream=self.path/"stream.bin"
        check(stream.stat().st_size==16*sum(counts),"点数校验失败")
        data=np.memmap(stream,dtype="<f4",mode="r",shape=(sum(counts),4)) if sum(counts) else np.empty((0,4))
        check(np.isfinite(data).all(),"点云包含无效数值")
        qc=review(data,counts,self.dy,self.source_dy,self.missed)
        if not self.live and not self.extra.get("source_integrity"):
            qc["flags"].append("缺少原始完整性统计")
            qc["allow_fusion"]=False
        if not self.live and self.extra.get("source_triggers")!=n:
            qc["flags"].append("历史触发与保存数量不一致")
            qc["allow_fusion"]=False
        if not self.dy_verified:
            reason=self.dy_info.get("reason")
            qc["flags"].append({"inconsistent_stages":"动态 ROI 各段极线偏移不一致，保留原补偿",
                                "unverified_stage":"动态 ROI 分段估计置信度不足",
                                "excessive_shift":"极线偏移超限，需复核标定"}.get(reason,"未独立验证当次极线误差"))
            qc["allow_fusion"]=False
        if not self.live and self.bg:
            qc["flags"].append("试验性扣背景，需核验弱线")
            qc["allow_fusion"]=False
        integrity=dict(ok=True,triggers_fired=n,pairs_saved=w,left_complete=w,right_complete=w,
                       incomplete_frames=0,dropped_stale=0,resync_count=0,pair_errors=0)
        actual=self.save_mode if len(data) or not self.live or self.job.no_light else "research"
        if self.live and not len(data) and not self.job.no_light:self.spill_raw()
        export=time.monotonic()
        if actual=="compact":
            write_ply_xyzrgb(str(self.path/"pointcloud.ply"),data[:,:3],data[:,3])
        else:
            write_ply_xyzrgb(str(self.path/"measured.ply"),data[:,:3],data[:,3])
            shutil.copyfile(self.path/"measured.ply",self.path/"pointcloud.ply")
        self.perf["export_s"]=round(time.monotonic()-export,4)
        check(sha(CALIB)==self.calib_hash,"任务期间标定文件变化")
        snapshots=RESULTS/".calibration"
        snapshots.mkdir(exist_ok=True)
        target=snapshots/(self.calib_hash+".npz")
        if not target.exists():
            tmp=snapshots/(self.sid+".part")
            shutil.copyfile(CALIB,tmp)
            check(sha(tmp)==self.calib_hash,"标定快照复制失败")
            tmp.replace(target)
        summary=dict(scan_id=self.sid,scan_dir=str(self.final),ply_path=str(self.final/"pointcloud.ply"),
            frames_processed=n,frames_with_laser=int(np.count_nonzero(counts)),frame_point_counts=counts,
            epipolar_dy_full_px=round(float(self.dy),4),
            measured_epipolar_dy_px=round(float(self.measured_dy),4) if self.measured_dy is not None else None,
            epipolar_dy_verified=bool(self.dy_verified),
            epipolar_auto_realigned=bool(self.dy_auto_realigned),
            raw_points=len(data),final_points=len(data),quality=qc,
            elapsed_s=round(time.monotonic()-self.t0,3),integrity=integrity,extract_config=asdict(self.cfg),
            z_range_m=[float(data[:,2].min()),float(data[:,2].max())] if len(data) else [0,0])
        summary["source_id"]=None if self.live else self.src.name
        if self.dual_parent:summary["dual_parent"]=self.dual_parent
        if self.live and not self.job.no_light and self.extra.get("camera_mode"):
            meter_start=time.monotonic()
            try:
                summary["exposure_advice"]=exposure_v2.advice(self.path,self.extra,
                    self.extra["camera_mode"],self.bank,self.has_dark)
            except Exception as exc:
                # This optional diagnostic must never discard a complete scan.
                summary["exposure_meter_error"]=str(exc)[:200]
            self.perf["exposure_meter_s"]=round(time.monotonic()-meter_start,4)
            self.check()
        if rows and "clipped_l" in rows[0]:
            pixels=len(rows)*self.job.w*self.job.h
            summary["sensor_saturation"]={side:sum(int(row[col]) for row in rows)/pixels
                    for side,col in (("left","clipped_l"),("right","clipped_r"))}
        for key in ("scan_direction","direction_mode","sweep_endpoints_rad","approach_rad"):
            if key in self.extra:summary[key]=self.extra[key]
        if self.dynamic:
            summary.update(roi_stats=self.extra.get("roi_stats"),roi_dark=bool(self.job.no_light))
            if self.live:
                summary["motor_native_timing"]=self.timing
        summary["epipolar_diagnostics"]=self.dy_info
        if self.save_mode=="features":
            self.send("reconstructing","校验并封装双目亚像素特征",progress_pct=98)
            meta=dict(scan_id=self.sid,source_id=summary["source_id"],calibration_sha256=self.calib_hash,
                      rect_size=[self.job.rw,self.job.rh],roi=self.roi,
                      roi_plan=droi.PLAN if self.dynamic else None,
                      scan_direction=self.extra.get("scan_direction"),extract_config=summary["extract_config"],
                      applied_dy_px=self.dy,measured_dy_px=self.measured_dy,dy_verified=bool(self.dy_verified),
                      epipolar_diagnostics=self.dy_info,auto_realigned=self.dy_auto_realigned,
                      frames=[dict(row,points=k,**{key:int(f[key]) for key in ("clipped_l","clipped_r") if key in f})
                              for row,k,f in zip(self.extra["records"],counts,rows)])
            summary["features"]=subpixel_v2.export(self.path,counts,data,self.feature_q,meta,
                                                  (self.path if self.live else self.src)/"motor_cycles.csv")
            self.perf["features"]=summary["features"]
        qc=summary["quality"]=stability.quality_gate(summary)
        # A failed/empty reconstruction must not discard the only image set.
        summary.update(save_mode=actual,requested_save_mode=self.save_mode)
        if "video" in self.perf:
            summary["video"]=self.perf["video"]
        self.extra.update(save_mode=actual,requested_save_mode=self.save_mode)
        if actual=="compact":
            self.extra.pop("records",None)
            summary.pop("frame_point_counts",None)
        summary["background"]="temporal_median" if self.bg else ("dark_mean_3" if self.job.dark_reference else "off")
        self.extra.update(engine_version="2.0",scan_id=self.sid,session_dir=str(self.final),triggers_fired=n,pairs_saved=w,integrity=integrity,
            reconstruction=summary,calibration_sha256=self.calib_hash,libraries=self.lib_hash,
            background="temporal_median" if self.bg else ("dark_mean_3" if self.job.dark_reference else "off"),source_dy=self.source_dy,
            epipolar_dy_full_px=summary["epipolar_dy_full_px"],measured_epipolar_dy_px=summary["measured_epipolar_dy_px"],
            epipolar_dy_verified=summary["epipolar_dy_verified"],epipolar_auto_realigned=summary["epipolar_auto_realigned"],
            v2_mode="live" if self.live else "replay",pool_slots=self.live_slots,pool_peak=live_q)
        if self.live:
            self.extra["camera_diagnostics"]=stability.cameras(self.path)
        self.perf.update(commit_s=round(time.monotonic()-start,4),to_metadata_s=round(time.monotonic()-self.t0,4))
        summary["performance"]=self.perf
        cleanup=time.monotonic()
        save(self.path/"reconstruct_summary.json",summary)
        save(self.path/"manifest.json",self.extra)
        self.check()
        self.path.rename(self.final)
        note=""
        try:
            (self.final/"stream.bin").unlink()
        except OSError as exc:
            note=f" · 结果已保存，诊断收尾未完成 {exc}"
        if self.live:
            try:
                if not self.job.no_light:storage.finalize_mode(self.final,actual)
                if not self.dual_parent and self.dy_verified and len(data) and not qc["flags"]:
                    write_dy_cache(self.dy_key,self.dy)
                if actual!=self.save_mode:
                    note=" · 空点云，已保留原图"
                if len(data) and not self.dual_parent:
                    removed=storage.auto_prune(RESULTS,self.final)
                    if removed:
                        note=f" · 已按策略清理 {removed} 组历史原图"
            except (OSError,ValueError) as exc:
                traceback.print_exc()
                note=f" · 点云已保存，存储整理未完成：{exc}"
        self.perf.update(finalize_s=round(time.monotonic()-cleanup,4),total_s=round(time.monotonic()-self.t0,4))
        try:self.checkpoint("done")
        except OSError as exc:note+=f" · 诊断写入失败 {exc}"
        msg=f"完成 {w} 对，{len(data)} 点 · "+("需复核" if qc["flags"] else "已通过初筛")+note
        if self.dynamic and self.live:
            rs=self.extra["roi_stats"]
            if self.job.no_light:msg=f"关光诊断完成 {w} 对"
            msg+=f" · 切换 {rs['switches']} 次 · 触发 σ {rs['t_trigger_mono']['all']['sd_us']:.1f} μs"
            edge=rs['t_trigger_mono']['switch']
            if edge:msg+=f" · 切换最大偏差 {edge['max_error_us']:.1f} μs"
        if "features" in summary:msg+=f" · 已保存 {summary['features']['matches']} 个亚像素匹配"
        video=self.perf.get("video",{})
        if video.get("recording_ok"):msg+=" · 双目录像已保存"
        if video.get("error"):msg+=" · "+video["error"]
        self.send("done",msg,True,
                  performance=self.perf,
                  triggers_fired=n,pairs_saved=w,progress_pct=100,last_integrity=integrity,quality=qc,points=len(data),queue_peak=live_q,
                  epipolar_dy_full_px=summary["epipolar_dy_full_px"],
                  measured_epipolar_dy_px=summary["measured_epipolar_dy_px"],
                  epipolar_dy_verified=summary["epipolar_dy_verified"],
                  epipolar_auto_realigned=summary["epipolar_auto_realigned"])

if __name__=="__main__":
    ch=socket.socket(fileno=int(sys.argv[1]))
    task=Task(ch,sys.argv[2])
    signal.signal(signal.SIGTERM,lambda *_:task.stop.set())
    try:task.run()
    except Exception as e:
        if hasattr(task,"stderr_fd"):
            os.dup2(task.stderr_fd,2)
            detail=stability.small_text(task.path/"native.log")
            if detail:print(detail,file=sys.stderr)
        phase="cancelled" if task.stop.is_set() else "error"
        try:
            task.checkpoint(phase,e)
        except Exception:
            traceback.print_exc()
        traceback.print_exc()
        task.send(phase,str(e)[:600],True,last_error=str(e)[:600],diagnostics=bool(task.diag))
