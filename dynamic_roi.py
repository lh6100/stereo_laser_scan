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

def sequence(rows):
    ids=[]
    for row in rows:
        s=int(row["roi_stage"])
        if not 0<=s<len(PLAN) or (int(row["left_offset_y"]),int(row["right_offset_y"]))!=PLAN[s][1:3]:
            raise ValueError("动态 ROI 帧记录与窗口表不匹配")
        if ids and s-ids[-1] not in (0,1):
            raise ValueError("动态 ROI 段序异常")
        ids.append(s)
    return np.array(ids,np.int32)

def maps(bundle):
    """Crop a common rectified grid. X shift cancels in disparity but not in Q."""
    stages=(Stage*4)()
    arrays=[]
    for stage,(angle,left,right,x) in zip(stages,PLAN):
        stage.lower,stage.left,stage.right=angle,left,right
        cut=np.s_[:,x:x+1024]
        q=bundle["Q"].copy()
        q[:,3]+=x*q[:,0]
        arrays.append(q)
        stage.q=q.ctypes.data
        for side,y,suffix in (("l",left,""),("r",right,"_eff")):
            src=bundle["raw_"+side+"1"+suffix][cut].copy()
            src[:,:,1]-=y
            frac=bundle["raw_"+side+"2"+suffix][cut].copy()
            valid=bundle["valid_"+side+"_u8"][cut].copy()
            valid[(src[:,:,1]<4)|(src[:,:,1]>=507)]=0
            arrays.extend([src,frac,valid])
            for key,v in ((side+"1",src),(side+"2",frac),("v"+side,valid)):
                setattr(stage,key,v.ctypes.data)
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

def statistics(rows):
    stages=sequence(rows)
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
