"""Per-job calibration and device lifecycle adapter. Native code owns every hot path."""
from contextlib import contextmanager
import csv
import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np
from ipc_v2 import BASE, ARCHIVE, CALIB, RESULTS, source
from reconstruct import LaserExtractConfig, StereoReconstructor, write_ply_xyzrgb

P=ct.c_void_p
class Job(ct.Structure):
    _fields_=[(k,ct.c_int) for k in "w h rw rh frames workers slots pulse laser dark_reference clocked".split()]
    _fields_+=[(k,ct.c_double) for k in "step min_dt first last speed exposure".split()]
    _fields_+=[("source",ct.c_char_p),("out",ct.c_char_p)]
    _fields_+=[(k,P) for k in "left right l1 l2 r1 r2 vl vr bg_l bg_r q cfg".split()]

def library():
    lib=ct.CDLL(str(BASE/"libpipeline.so"))
    for name,ret,args in [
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
        if val is not None and math.isfinite(float(val)) and abs(float(val)) <= 40.0:
            return float(val)
    except Exception:
        return None
    return None

def write_dy_cache(calib_sha, dy):
    if not (math.isfinite(float(dy)) and abs(float(dy)) <= 40.0):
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
        self.dy_auto_realigned=False
        self.n=0
        self.lib=library()
        self.stats=(ct.c_int*3)()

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
        pkt=self.ch.recv(16384)
        self.live=pkt[:1]==b"L"
        p=json.loads(pkt[1:])
        check(isinstance(p,dict),"无效任务")
        threading.Thread(target=self.watch,daemon=True).start()
        self.path.mkdir(parents=True,exist_ok=False)
        check(RESULTS.is_dir() and not self.path.is_symlink(),"输出路径无效")
        self.send("preparing","校验输入和标定")
        self.check()
        self.lib_hash={f.name:sha(f) for f in BASE.glob("*.so")}
        self.calib_hash=sha(CALIB)
        self.job=Job()
        self.job.out=os.fsencode(self.path)
        self.job.pulse=self.job.laser=-1
        self.job.source=b""
        if self.live:
            import fcntl
            with (BASE/"device.lock").open("a") as device:
                fcntl.flock(device,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.capture(p)
        else:self.replay(p)
        self.check()
        self.commit()

    def _estimate_scan_dy(self, img_dir, n, bg_pair=None):
        if n < 5:
            return None
        ids = np.unique(np.linspace(1, n, min(n, 12), dtype=int))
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
        recon = StereoReconstructor(str(CALIB), self.cfg)
        est = float(recon.estimate_epipolar_dy(pairs, roi=self.roi))
        if not math.isfinite(est) or abs(est) > 40.0:
            return None
        return est

    def _realign_live_output(self, n):
        self.send("reconstructing", f"检测到极线偏移 {self.measured_dy:+.2f} px，正在自动补偿重算...",
                  triggers_fired=n, pairs_saved=n, progress_pct=96)
        self.dy = float(self.measured_dy)
        realign_dir = self.path / ".realign"
        realign_dir.mkdir(exist_ok=True)
        bg_loaded = None
        if self.job.dark_reference:
            bgl = cv2.imread(str(self.path / "background_left.png"), 0)
            bgr = cv2.imread(str(self.path / "background_right.png"), 0)
            if bgl is not None and bgr is not None:
                bg_loaded = [np.ascontiguousarray(bgl, dtype=np.uint8), np.ascontiguousarray(bgr, dtype=np.uint8)]
        orig_path, orig_live, orig_src, orig_bg = self.path, self.live, self.src, self.bg
        orig_pulse, orig_laser = self.job.pulse, self.job.laser
        try:
            self.live = False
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
        im=cv2.imread(str(self.src/"left"/"0001.png"),0)
        check(im is not None,"首帧不可读")
        self.job.h,self.job.w=im.shape
        self.cfg=LaserExtractConfig(**b.get("extract_config",{}))
        self.cfg.voxel_size_m=0
        self.source_dy=float(b.get("epipolar_dy_full_px") or 0)
        check(math.isfinite(self.source_dy) and abs(self.source_dy)<=40,"无效极线偏移")
        if p.get("background"):self.bg=estimate_bg(self.src,self.n)
        if p.get("zero_dy"):
            self.auto_dy=False
            self.dy=0.
        elif p.get("epipolar_dy_px") is not None:
            self.auto_dy=False
            self.dy=float(p["epipolar_dy_px"])
            check(math.isfinite(self.dy) and abs(self.dy)<=40,"无效极线偏移")
        else:
            self.auto_dy=True
            est_dy=self._estimate_scan_dy(self.src,self.n,bg_pair=self.bg)
            if est_dy is not None:
                self.dy=est_dy
                self.measured_dy=est_dy
                self.dy_verified=True
                write_dy_cache(self.calib_hash,est_dy)
            else:
                self.dy=self.source_dy
        self.extra["source_scan"]=self.src.name
        self.extra["source_manifest_sha256"]=sha(self.src/"manifest.json")
        self.extra["historical_calibration_verified"]=bool(self.dy_verified)
        self.extra["replay_expected_points"]=b.get("raw_points")
        with self.pipeline():pass

    @contextmanager
    def pipeline(self):
        j=self.job
        j.rw,j.rh=j.h,j.w
        check(0<j.w<=2448 and 0<j.h<=2048,"图像尺寸错误")
        j.workers = 6
        j.slots = 280 if (self.live and j.w * j.h >= 2_000_000) else (128 if self.live else 32)
        if self.live and j.clocked:
            # Buffer the whole normal sweep when TF card writeback stalls.
            j.slots=max(j.slots,min(512,self.n+4))
        recon=StereoReconstructor(str(CALIB),self.cfg)
        recon.set_epipolar_dy(self.dy)
        b=recon.get_bundle((j.rw,j.rh),roi=self.roi)
        cfg=recon._build_native_config(b)
        j.cfg=ct.addressof(cfg)
        for k,name in zip(["l1","l2","r1","r2","vl","vr","q"],
                          ["raw_l1","raw_l2","raw_r1_eff","raw_r2_eff","valid_l_u8","valid_r_u8","Q"]):
            setattr(j,k,b[name].ctypes.data)
        if self.bg:
            check(all(x.shape==(j.h,j.w) for x in self.bg),"背景尺寸不一致")
            j.bg_l,j.bg_r=[x.ctypes.data for x in self.bg]
        self.check()
        ptr=self.lib.engine_start(ct.byref(j))
        check(ptr,"引擎初始化失败")
        complete=threading.Event()
        def monitor():
            while not complete.wait(.075):
                if self.stop.is_set():self.lib.engine_cancel(ptr)
                self.lib.engine_progress(ptr,self.stats)
                n,w,q=self.stats
                self.send("scanning" if self.live else "reconstructing",
                          "在线单程扫描" if self.live else "离线重建 · "+self.src.name,
                          triggers_fired=n,pairs_saved=w,queue_peak=q,
                          progress_pct=min(97,round(w*97/max(self.n,1))))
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
                error = self.lib.engine_finish(ptr, ct.byref(missed))
                # A second offline pass for epipolar alignment has no trigger grid.
                if self.live:
                    self.missed = missed.value
                complete.set()
                t.join()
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
        from pos_vel import run_position
        from config import camera_config_from_params, ROI_PRESETS, timed_period_s, check_timed_roi
        from trigger_gpio import LaserTtlController,GpioTrigger
        from gige_camera import DualCameraSyncRig
        check(subprocess.run(["systemctl","is-active","stereo-laser-web.service"],capture_output=True).stdout.strip()==b"inactive","旧扫描服务未停止，拒绝接管")
        mode = p.get("control_mode", "MIT_RT")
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
            cached_dy=read_dy_cache(self.calib_hash)
            self.dy=cached_dy if cached_dy is not None else 0.
        self.source_dy=self.dy
        j.dark_reference=int(p.get("dark_reference") is True)
        trigger_mode=p.get("trigger_mode","time")
        check(trigger_mode in ("time","angle"),"触发模式无效")
        j.clocked=int(trigger_mode=="time")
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
            z_min_m=float(p.get("z_min_m",1.5)),z_max_m=float(p.get("z_max_m",7)))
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
        rig.left.engine_consumer=rig.right.engine_consumer=True
        try:
            drv.connect()
            initial=drv.poll_status()
            left,right=float(p.get("left_deg",-15)),float(p.get("right_deg",15))
            check(math.isfinite(left) and math.isfinite(right) and left<right,"角度无效")
            j.first,j.last,center,bounds=resolve_sweep_bounds(initial.pos,left,right,p["center_mode"],limits)
            pos_tol = 0.005
            check(
                bounds[0] - pos_tol <= initial.pos <= bounds[1] + pos_tol,
                f"当前电机位置 {math.degrees(initial.pos):.2f}° 超出安全限位 [{math.degrees(bounds[0]):.2f}°, {math.degrees(bounds[1]):.2f}°] 容差范围，请微调回区间内或重新记录限位",
            )
            check(j.last > j.first, f"扫描区间无效: left={math.degrees(j.first):.2f}°, right={math.degrees(j.last):.2f}°")
            self.n=int((j.last-j.first)/j.step)+1
            if j.clocked:
                cruise_time=(j.last-j.first)/j.speed-.35
                self.n=1+math.floor((cruise_time-.0045-j.exposure)/j.min_dt)
                check(2<=self.n<10000,"无效等时采集长度")
            period=.001
            duration=(j.last-j.first)*2/j.speed+(bounds[1]-bounds[0])/.05+10
            with rig, GpioTrigger(128,.0003) as trigger:
                self.roi=rig.roi_summary()
                j.w,j.h=self.roi["width"],self.roi["height"]
                if j.clocked:
                    check_timed_roi(p["camera_mode"],self.roi)
                check((j.w,j.h)==(rig.right.width,rig.right.height),"双目尺寸不一致")
                check(shutil.disk_usage(self.path).free>self.n*(j.w*j.h*2.2+150000)+512*1024**2,"磁盘空间不足")
                for side in ("left","right"):(self.path/side).mkdir()
                j.left,j.right=rig.left._native_rx_handle,rig.right._native_rx_handle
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
                                                 self.path/"motor_cycles.csv",abort,hooks,control_mode=mode)
                        check(not abort(),"采集错误或已停止")
                self.extra=dict(camera_config=asdict(cam),camera_roi=self.roi,binning=cam.binning,
                    motor_backend="cpp",control_mode=mode,step_deg=math.degrees(j.step),speed_rad_s=j.speed,
                    motor_native_timing=self.timing,actual_bounds_rad=[j.first,j.last],center_rad=center,
                    period_s=period,min_interval_s=j.min_dt,trigger_mode=trigger_mode,
                    trigger_period_s=j.min_dt if j.clocked else None,
                    timed_count=self.n if j.clocked else None,
                    packet_sizes=[rig.left.packet_size,rig.right.packet_size])
        finally:
            try:laser.set_state(False)
            finally:drv.close()

    def commit(self):
        n,w,q=self.stats
        live_q=int(q)
        check(n==w and n>0,"未完成全部帧")
        self.send("reconstructing","核对帧序与极线误差",triggers_fired=n,pairs_saved=w,progress_pct=96)
        with (self.path/"frames.csv").open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==n and all(int(r["trigger_index"])==i for i,r in enumerate(rows,1)),"帧序错误")
        counts=[int(r["points"]) for r in rows]
        if self.live:
            if self.job.clocked:
                check(n==self.n and self.missed==0,"等时触发序列不完整")
                dt=np.diff([float(r["t_trigger_mono"]) for r in rows])
                waits=[float(r["spacing_wait_us"]) for r in rows]
                self.extra["trigger_stats"]=dict(period_s=self.job.min_dt,interval_sd_us=float(dt.std()*1e6),
                    spacing_adjustments=sum(v>0 for v in waits),max_spacing_wait_us=max(waits),
                    max_gpio_write_us=max(float(r["gpio_write_us"]) for r in rows),
                    max_error_us=float(np.max(np.abs(dt-self.job.min_dt))*1e6),cpu=6,fifo=30,
                    cadence="CLOCK_MONOTONIC absolute",count=n)
            for side in ("left","right"):
                check(all((self.path/side/f"{i:04d}.png").stat().st_size>0 for i in range(1,n+1)),"图像未完整保存")
            if self.auto_dy and n>=5 and int(np.count_nonzero(counts))>=5:
                est_dy=self._estimate_scan_dy(self.path,n)
                if est_dy is not None:
                    self.measured_dy=est_dy
                    self.dy_verified=True
                    write_dy_cache(self.calib_hash,est_dy)
                    if abs(est_dy-self.dy)>0.6:
                        self._realign_live_output(n)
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
        if self.live and not self.dy_verified:
            qc["flags"].append("未独立验证当次极线误差")
            qc["allow_fusion"]=False
        if not self.live and self.bg:
            qc["flags"].append("试验性扣背景，需核验弱线")
            qc["allow_fusion"]=False
        integrity=dict(ok=True,triggers_fired=n,pairs_saved=w,left_complete=w,right_complete=w,
                       incomplete_frames=0,dropped_stale=0,resync_count=0,pair_errors=0)
        write_ply_xyzrgb(str(self.path/"measured.ply"),data[:,:3],data[:,3])
        shutil.copyfile(self.path/"measured.ply",self.path/"pointcloud.ply")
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
        summary["background"]="temporal_median" if self.bg else ("dark_mean_3" if self.job.dark_reference else "off")
        self.extra.update(engine_version="2.0",scan_id=self.sid,session_dir=str(self.final),triggers_fired=n,pairs_saved=w,integrity=integrity,
            reconstruction=summary,calibration_sha256=self.calib_hash,libraries=self.lib_hash,
            background="temporal_median" if self.bg else ("dark_mean_3" if self.job.dark_reference else "off"),source_dy=self.source_dy,
            epipolar_dy_full_px=summary["epipolar_dy_full_px"],measured_epipolar_dy_px=summary["measured_epipolar_dy_px"],
            epipolar_dy_verified=summary["epipolar_dy_verified"],epipolar_auto_realigned=summary["epipolar_auto_realigned"],
            v2_mode="live" if self.live else "replay",pool_slots=self.job.slots,pool_peak=live_q)
        save(self.path/"reconstruct_summary.json",summary)
        save(self.path/"manifest.json",self.extra)
        self.check()
        stream.unlink()
        self.path.rename(self.final)
        self.send("done",f"完成 {w} 对，{len(data)} 点 · "+("需复核" if qc["flags"] else "已通过初筛"),True,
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
        traceback.print_exc()
        task.send("cancelled" if task.stop.is_set() else "error",str(e)[:600],True,last_error=str(e)[:600])
