"""Full-resolution, laser-off focus assistance. No scan or calibration writes."""
import base64
import os
import socket
import json
import struct
import time
from contextlib import ExitStack

import cv2
import numpy as np

from config import camera_config_from_params
from gige_camera import DualCameraSyncRig
from trigger_gpio import LaserTtlController, GpioTrigger
from ipc_v2 import RUN, _recv_exact

W,H=2048,2448
IDLE_S=8.0


def settings(body):
    exp=int(body["exposure"])
    gain=float(body["gain"])
    if not 100<=exp<=150000 or not 0<=gain<=12.7:
        raise ValueError("曝光或增益超出范围")
    return exp,round(gain,1)


def region(params):
    n=int(params["size"])
    if n not in (96,160,240,320):
        raise ValueError("选区尺寸无效")
    x,y=[int(params[k]) for k in ("x","y")]
    return max(0,min(W-n,x-n//2)),max(0,min(H-n,y-n//2)),n


def sharpness(patch):
    """Fraction of gradient energy attenuated at a coarser scale, on raw mono8."""
    p5,p95=np.percentile(patch,[5,95])
    mean=float(patch.mean())
    white=float((patch>=252).mean())
    def result(score,reason):
        return dict(score=score,reason=reason,gray=round(mean,1),clipped=round(100*white,1))
    if mean<12 or p95<28:return result(None,"过暗，请增加曝光")
    if white>.12 or mean>239:return result(None,"过曝，请减少曝光")
    if p95-p5<24:return result(None,"纹理不足，请选黑白边缘")
    gray=patch.astype(np.float32)
    def power(sigma):
        blurred=cv2.GaussianBlur(gray,(0,0),sigma)
        x=cv2.Sobel(blurred,cv2.CV_32F,1,0,scale=.125)
        y=cv2.Sobel(blurred,cv2.CV_32F,0,1,scale=.125)
        return float(np.mean((x*x+y*y)[6:-6,6:-6]))
    fine,coarse=power(.85),power(2.0)
    if fine<2 or coarse<.5:return result(None,"缺少有效边缘")
    return result(round(max(0.,100*(1-coarse/fine)),2),"")


def encode(im,quality=None):
    ok,data=cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,quality]) if quality else cv2.imencode(".png",im)
    if not ok:raise RuntimeError("预览编码失败")
    return base64.b64encode(data).decode("ascii")


def analyze(raw,side,box):
    if raw.shape!=(W,H) or raw.dtype!=np.uint8:
        raise RuntimeError("相机未返回全分辨率灰度图")
    x,y,n=box
    # Crop the original sensor buffer before rotation. Only downsample the overview.
    if side=="left":
        rotation=cv2.ROTATE_90_CLOCKWISE
        tile=raw[W-x-n:W-x,y:y+n]
    else:
        rotation=cv2.ROTATE_90_COUNTERCLOCKWISE
        tile=raw[x:x+n,H-y-n:H-y]
    tile=cv2.rotate(tile,rotation)
    small=cv2.rotate(cv2.resize(raw,(H//4,W//4),interpolation=cv2.INTER_AREA),rotation)
    return dict(**sharpness(tile),box=box,preview=encode(small,82),detail=encode(tile))


class Focus:
    def __init__(self):
        self.resources=ExitStack()
        self.rig=None
        self.current=None
        self.seq=0
        self.last=0.

    def close(self):
        self.resources.close()

    def open(self,exposure,gain):
        self.laser=LaserTtlController(129)
        if self.laser.is_on():raise RuntimeError("请先关闭激光")
        cfg,_=camera_config_from_params(dict(camera_mode="full_res",exposure_us=exposure,gain_db=gain))
        self.trigger=self.resources.enter_context(GpioTrigger(128,.0003))
        rig=DualCameraSyncRig(cfg)
        self.resources.callback(rig.close)
        rig.open_and_start()
        self.rig=rig
        self.current=exposure,gain
        time.sleep(.18)

    def frame(self,body,stop):
        exposure,gain=settings(body)
        boxes={k:region(body[k]) for k in ("left","right")}
        if self.rig is None:
            self.open(exposure,gain)
        elif self.current!=(exposure,gain):
            for cam in (self.rig.left,self.rig.right):
                cam.set_exposure_us(exposure)
                cam.set_gain_db(gain)
            self.current=exposure,gain
            time.sleep(.05)
        wait=self.last+max(.065,exposure/1e6+.005)-time.monotonic()
        if stop.wait(max(0.,wait)):raise RuntimeError("对焦已停止")
        if self.laser.is_on():raise RuntimeError("检测到激光开启，对焦已停止")
        self.trigger.pulse()
        self.last=time.monotonic()
        a,b=self.rig.get_pair(timeout_s=2.)
        if not a.complete or not b.complete or a.block_id!=b.block_id:
            raise RuntimeError("双目帧不完整或帧号不一致")
        self.seq+=1
        return dict(ok=True,seq=self.seq,block=int(a.block_id),exposure=exposure,gain=gain,
                    left=analyze(a.image,"left",boxes["left"]),
                    right=analyze(b.image,"right",boxes["right"]))


def serve_focus(ch,token,stop,send):
    """Request-driven preview. Only a valid camera request renews the lease."""
    cv2.setNumThreads(1)
    path=RUN/"focus.sock"
    session=Focus()
    path.unlink(missing_ok=True)
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as srv:
            srv.bind(str(path))
            os.chmod(path,0o600)
            srv.listen(3)
            srv.settimeout(.2)
            ch.send(json.dumps(dict(ok=True,busy=True,calib_active=True,phase="focusing",
                                    message="双目辅助对焦中",active_scan_id=None)).encode())
            deadline=time.monotonic()+IDLE_S
            while not stop.is_set() and time.monotonic()<deadline:
                try:conn,_=srv.accept()
                except socket.timeout:continue
                with conn:
                    conn.settimeout(2.)
                    try:
                        n=struct.unpack("!I",_recv_exact(conn,4))[0]
                        if n>4096:continue
                        req=json.loads(_recv_exact(conn,n))
                        if not isinstance(req,dict) or req.get("token")!=token:
                            send(conn,dict(ok=False,error="对焦会话已失效"))
                            continue
                        if req.get("op")=="stop":
                            stop.set()
                            session.close()
                            send(conn,dict(ok=True))
                            break
                        if req.get("op")!="frame":continue
                        try:
                            response=session.frame(req,stop)
                        except Exception as e:
                            stop.set()
                            response=dict(ok=False,error=str(e) or "相机取图失败")
                        send(conn,response)
                        deadline=time.monotonic()+IDLE_S
                    except (OSError,EOFError,ValueError):
                        continue
    finally:
        path.unlink(missing_ok=True)
        session.close()
    return 0

