"""Calibrated V2 ROI sequence, triggered from measured motor positions."""
import concurrent.futures
import ctypes as ct
import math
import time
import traceback

import numpy as np

MODE="dynamic_2448x512"
CALIB_SHA="b3db1e46073a0894cc3dfcc4619f5d0c6adbda06b37559d2db0e5b25659756d5"
# Lower angle (rad), raw left/right Y offsets, common rectified crop X.
# Fit from scan_20261216_095353_314094664, Z=2..3.5 m, then widen for overlap.
PLAN=((-0.897803,424,1052,816),(-0.766480,652,812,588),
      (-0.635157,888,576,332),(-0.503834,1128,340,96))
P=ct.c_void_p
MOVE=ct.CFUNCTYPE(ct.c_int,ct.c_int)

class Stage(ct.Structure):
    _fields_=[("lower",ct.c_double),("left",ct.c_int),("right",ct.c_int)]
    _fields_+=[(k,P) for k in "l1 r1 l2 r2 vl vr q".split()]

def initial(angle):
    if not math.isfinite(angle) or not PLAN[0][0]-.00001<=angle<=-.372501:
        raise ValueError("动态 ROI 超出已标定角度范围")
    return sum(angle>=p[0] for p in PLAN[1:])

def sequence(rows,direction="forward"):
    if direction not in ("forward","reverse"):
        raise ValueError("需要实际扫描方向")
    step=1 if direction=="forward" else -1
    ids=[]
    for row in rows:
        s=int(row["roi_stage"])
        if not 0<=s<len(PLAN) or (int(row["left_offset_y"]),int(row["right_offset_y"]))!=PLAN[s][1:3]:
            raise ValueError("动态 ROI 帧记录与窗口表不匹配")
        if ids and s-ids[-1] not in (0,step):
            raise ValueError("动态 ROI 段序异常")
        ids.append(s)
    return np.array(ids,np.int32)

def crop_bundle(bundle, index, effective=False):
    """Share the native ROI coordinate system with uncorrected dy sampling."""
    _,left,right,x=PLAN[index]
    cut=np.s_[:,x:x+1024]
    q=bundle["Q"].copy()
    q[:,3]+=x*q[:,0]
    out=dict(bundle,Q=q,size=(1024,bundle["raw_l1"].shape[0]))
    for side,y in (("l",left),("r",right)):
        suffix="_eff" if effective and side=="r" else ""
        prefix="raw_"+side
        src=bundle[prefix+"1"+suffix][cut].copy()
        src[:,:,1]-=y
        out[prefix+"1"]=src
        out[prefix+"2"]=bundle[prefix+"2"+suffix][cut].copy()
        key="valid_"+side+"_u8"
        valid=bundle.get(key+suffix,bundle[key])[cut].copy()
        valid[(src[:,:,1]<4)|(src[:,:,1]>=507)]=0
        out[key]=valid
        out["valid_"+side]=valid.view(np.bool_)
    return out


def maps(bundle):
    stages=(Stage*len(PLAN))()
    arrays=[]
    for i,stage in enumerate(stages):
        stage.lower,stage.left,stage.right=PLAN[i][:3]
        b=crop_bundle(bundle,i,effective=True)
        for field,key in zip(("q","l1","l2","vl","r1","r2","vr"),
                             ("Q","raw_l1","raw_l2","valid_l_u8","raw_r1","raw_r2","valid_r_u8")):
            arrays.append(b[key])
            setattr(stage,field,b[key].ctypes.data)
    return stages,arrays

class Switcher:
    def __init__(self,rig):
        self.cams=(rig.left,rig.right)
        self.pool=concurrent.futures.ThreadPoolExecutor(2,thread_name_prefix="roi")
        self.log=[]
        self.callback=MOVE(self.move)

    def write(self,cam,y):
        from gige_camera import REG_OFFSET_Y
        start=time.monotonic()
        cam.write_reg(REG_OFFSET_Y,y)
        return [start,time.monotonic()]

    def move(self,index):
        try:
            tasks=[self.pool.submit(self.write,c,y) for c,y in zip(self.cams,PLAN[index][1:3])]
            timings=[f.result() for f in tasks]
            self.log.append(dict(stage=index,left=timings[0],right=timings[1]))
            return 0
        except Exception:
            traceback.print_exc()
            return -1

    def close(self):
        self.pool.shutdown(wait=True)

def statistics(rows,direction="forward"):
    stages=sequence(rows,direction)
    changes=np.diff(stages)!=0
    out={"pairs":len(rows),"switches":int(changes.sum()),"transitions":[]}
    for key,scale in (("t_trigger_mono",1e6),("left_ts_ns",.001),("right_ts_ns",.001)):
        arr=np.array([float(r[key]) for r in rows])
        dt=np.diff(arr)*scale
        def stat(x):
            if not len(x):return None
            return dict(n=len(x),mean_us=float(x.mean()),sd_us=float(x.std()),
                        min_us=float(x.min()),max_us=float(x.max()),max_error_us=float(abs(x-1e6/60).max()))
        out[key]=dict(all=stat(dt),steady=stat(dt[~changes]),switch=stat(dt[changes]))
    for i in np.flatnonzero(changes):
        i=int(i)
        out["transitions"].append(dict(frame=i+2,stage=int(stages[i+1]),
            decision_deg=math.degrees(float(rows[i]["motor_pos_rad"])),
            trigger_ms=(float(rows[i+1]["t_trigger_mono"])-float(rows[i]["t_trigger_mono"]))*1e3,
            left_ms=(int(rows[i+1]["left_ts_ns"])-int(rows[i]["left_ts_ns"]))*1e-6,
            right_ms=(int(rows[i+1]["right_ts_ns"])-int(rows[i]["right_ts_ns"]))*1e-6))
    return out
