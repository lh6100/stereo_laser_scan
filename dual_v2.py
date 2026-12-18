"""Static stereo pair, two laser sweeps. Fuse on rectified rays in camera coordinates."""
import json
import math
import time
from pathlib import Path

import numpy as np

import dynamic_roi as roi
from verify_subpixel import verify
from stability_v2 import quality_gate


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def settings(dark=False):
    return dict(dual_exposure=True,camera_mode=roi.MODE,center_mode="limits",left_deg=-15,right_deg=15,
                control_mode="MIT_RT",motor_hz=1000,mit_profile="off",speed_rad_s=.038,one_way=True,
                scan_direction="forward",trigger_mode="time",dark_reference=True,roi_dark=dark,
                save_mode="features",scan_video="off",min_intensity=18,min_contrast=12,z_min_m=1.2,
                z_max_m=8.,subpixel_method="normal",quality_matching=False,exposure_us=4500,gain_db=0.)


def validate_request(p):
    require(type(p.get("roi_dark")) is bool,"双曝光必须明确出光或关光")
    for key,v in settings(p["roi_dark"]).items():
        require(p.get(key)==v and (type(v)!=bool or type(p[key])==bool),"双曝光参数不匹配 "+key)
    require(not p.get("zero_dy") and p.get("epipolar_dy_px") is None,"双曝光要求自动极线诊断")


def read(path):
    return json.loads(Path(path).read_text())


def check_leg(m,direction,us):
    c=m["camera_config"]
    require(m["scan_direction"]==direction and c["exposure_us"]==us and c["gain_db"]==0,
            "曝光、增益或实际方向不符")
    require(m["integrity"]["ok"] and m["triggers_fired"]==m["pairs_saved"]==len(m["records"])>0
            and not m["motor_native_timing"]["missed"],"采集或电机时序不完整")
    for side in ("left","right"):
        c=m["camera_diagnostics"][side]
        require(c["complete"]==m["pairs_saved"]+c["background_pairs"] and
                not any(c[k] for k in ("incomplete","stale","timeouts","invalid")),
                side+" 相机采集异常")
    require(m["roi_stats"]["switches"]==3 and m["calibration_sha256"]==roi.CALIB_SHA,
            "动态 ROI 或标定异常")
    require(m["control_mode"]=="MIT_RT" and m["motor_hz"]==1000 and m["speed_rad_s"]==.038
            and m["trigger_mode"]=="time" and m["background"]=="dark_mean_3","扫描设置不符")
    if not m.get("roi_dark"):
        require(m["reconstruction"]["raw_points"]>0,"缺少有效条纹")


def load_leg(folder):
    f=folder/"subpixel.npz"
    verify(f)
    with np.load(f,allow_pickle=False) as z:
        meta=json.loads(z["metadata_json"].tobytes())
        a=z["xyzi"]
        o=z["offsets"]
        pairs=z["matches"]
        require(meta["version"]==2 and meta["extract_config"]["subpixel_method"]=="normal" and
                meta["calibration_sha256"]==roi.CALIB_SHA and meta["roi_plan"]==[list(p) for p in roi.PLAN],
                "亚像素方法、标定或窗口不匹配")
        stage=roi.sequence(meta["frames"],meta["scan_direction"])
        offsets=np.array([p[3] for p in roi.PLAN],dtype=np.float32)
        frames=np.repeat(np.arange(len(stage)),np.diff(o[:,2]))
        left=z["left"][o[frames,0]+pairs["left"]]
        x=left["x"]+offsets[stage[frames]]
        y=left["y"].astype(np.int32)
        require(np.isfinite(a).all() and len(a)>0 and np.all((x>=0)&(x<2048)&(y<2448)),
                "非法点云坐标")
        # A fixed-point row key preserves fractional X without float32 loss.
        key=y.astype(np.int64)*4194304+np.rint(x*1024).astype(np.int64)
        return dict(key=key,xyz=a,conf=pairs["confidence"].copy(),meta=meta)


def nearest(keys,targets):
    order=np.argsort(targets,kind="stable")
    ref=targets[order]
    at=np.searchsorted(ref,keys)
    j=np.minimum(at,len(ref)-1)
    i=np.maximum(at-1,0)
    j=np.where(abs(keys-ref[i])<=abs(keys-ref[j]),i,j)
    return order[j],abs(keys-ref[j])/1024.


def merge(short,long,check=lambda:None):
    a,b=short["xyz"],long["xyz"]
    # No motor-index pairing. Search both ways on the same full rectified row.
    j,dist=nearest(short["key"],long["key"])
    check()
    i,reverse_dist=nearest(long["key"],short["key"])
    mutual=(i[j]==np.arange(len(a)))&(dist<=1.5)
    dz=b[j,2]-a[:,2]
    limit=np.clip(.00085*a[:,2]**2,.002,.005)
    good=mutual&(abs(dz)<=limit)
    count=int(good.sum())
    require(count>=min(len(a),len(b))*.15 and count>=10,"两程几何重合不足，不生成融合点云")
    require(count>=np.count_nonzero(mutual)*.70,"两程深度冲突过多，检查工件是否移动")
    # Keep the short cloud as the base. Blend mutual pairs only. Fill uncovered
    # rays with supported long-exposure observations, never interpolate a hole.
    ia=np.flatnonzero(good)
    ib=j[ia]
    wa=np.maximum(short["conf"][ia],.01)**2
    wb=np.maximum(long["conf"][ib],.01)**2
    alpha=wb/(wa+wb)
    fused=a.copy()
    fused[ia]=a[ia]+(b[ib]-a[ia])*alpha[:,None]
    extra=(reverse_dist>1.5)&(long["conf"]>=.25)
    fused=np.concatenate((fused,b[extra]))
    check()
    metrics=dict(short_points=len(a),long_points=len(b),matched=count,
        short_only=len(a)-count,long_only=int(extra.sum()),depth_conflicts=int((mutual&~good).sum()),
        discarded_long=len(b)-count-int(extra.sum()),points=len(fused),mean_long_weight=float(alpha.mean()),
        median_dz_mm=float(1000*np.median(dz[mutual])),abs_dz_p95_mm=float(1000*np.percentile(abs(dz[mutual]),95)),
        ray_tolerance_px=1.5,extra_confidence_floor=.25)
    return fused,metrics,dict(short_matched=ia.astype(np.int32),long_matched=ib.astype(np.int32),
        long_weight=alpha,long_extra=np.flatnonzero(extra).astype(np.int32))


def fuse(folders,out,check=lambda:None):
    started=time.monotonic()
    sources=[]
    flags=[]
    require(len(folders)==2,"需要正反两程扫描")
    for k,(folder,direction,us) in enumerate(zip(folders,("forward","reverse"),(4500,9000))):
        check()
        m=read(folder/"manifest.json")
        check_leg(m,direction,us)
        require(not m.get("roi_dark"),"关光诊断无法融合")
        s=read(folder/"reconstruct_summary.json")
        require(not s.get("recovered_from") and s["integrity"]["ok"],"禁止融合中断恢复结果")
        item=load_leg(folder)
        meta=item["meta"]
        require(meta["scan_id"]==folder.name and meta["scan_direction"]==direction and
                s["raw_points"]==len(item["xyz"]) and len(meta["frames"])==m["pairs_saved"],
                "特征与扫描记录不符")
        if k:
            require(m["actual_bounds_rad"]==previous["actual_bounds_rad"] and
                    meta["extract_config"]==sources[0]["meta"]["extract_config"],"两程限位或提取配置不同")
            require(abs(meta["applied_dy_px"]-sources[0]["meta"]["applied_dy_px"])<.001,
                    "两程采用了不同的极线补偿，禁止混合")
        previous=m
        gate=quality_gate(s)
        if not gate.get("allow_fusion") or not meta["dy_verified"] or gate.get("flags"):
            flags.append(("正向" if not k else "反向")+"单程质量待复核")
        sources.append(item)
    cloud,report,index=merge(*sources,check)
    if abs(report["median_dz_mm"])>1.:
        flags.append("两程深度中位差超过 1 mm")
    np.savez(out/"dual_weights.npz",**index)
    report.update(sources=[p.name for p in folders],review_only=bool(flags),flags=flags,
                  algorithm="rectified_mutual_confidence_v1",fusion_s=round(time.monotonic()-started,4))
    return cloud,report
