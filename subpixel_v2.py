"""Portable, pickle-free stereo features. Offsets are per frame, indices are local."""
import json
import time
import numpy as np

PEAK = np.dtype([("x","<f4"), ("peak","<f4"), ("sigma","<f4"),
                 ("snr_db","<f4"), ("rmse","<f4"), ("y","<u2"), ("peak_x","<u2"),
                 ("saturation","<f4"),("asymmetry","<f4"),("threshold","<f4"),("quality","<f4"),
                 ("radius","<u2"),("method","<u2")])
MATCH = np.dtype([("left","<u2"), ("right","<u2"), ("disparity","<f4"),
                  ("score","<f4"), ("confidence","<f4")])
FILES = ("peaks_l.bin", "peaks_r.bin", "matches.bin", "feature_counts.bin")


def mapped(file, dtype, length):
    if file.stat().st_size != length*dtype.itemsize:
        raise ValueError("亚像素特征长度异常 " + file.name)
    return np.memmap(file, dtype=dtype, mode="r") if length else np.empty(0, dtype=dtype)


def export(path, counts, points, matrices, metadata, motor_file):
    start = time.monotonic()
    n = len(counts)
    sizes = mapped(path/FILES[3], np.dtype("<u4"), 3*n).reshape(n,3)
    if not np.array_equal(sizes[:,2], counts) or len(points)!=sum(counts):
        raise ValueError("亚像素匹配数与点云不一致")
    offsets = np.zeros((n+1,3), dtype="<i8")
    np.cumsum(sizes, axis=0, out=offsets[1:], dtype=np.int64)
    left,right,matches = [mapped(path/name, dtype, int(length)) for name,dtype,length in
                          zip(FILES,(PEAK,PEAK,MATCH),offsets[-1])]
    matrices = np.asarray(matrices,dtype="<f8")
    records = metadata["frames"]
    if len(records)!=n or matrices.shape not in ((1,4,4),(4,4,4)) or not np.isfinite(matrices).all():
        raise ValueError("缺少逐帧记录或重投影矩阵")
    for i,(l,r,m) in enumerate(offsets[:-1]):
        le,re,me = offsets[i+1]
        a,b,p = left[l:le],right[r:re],matches[m:me]
        stage = int(records[i].get("roi_stage",0))
        if not 0<=stage<len(matrices) or int(records[i].get("trigger_index",i+1))!=i+1:
            raise ValueError("特征帧序或 ROI 段异常")
        if not len(p):
            continue
        if p["left"].max()>=len(a) or p["right"].max()>=len(b):
            raise ValueError("匹配索引超出本帧候选范围")
        x,y = a[p["left"]],b[p["right"]]
        if (not np.array_equal(x["y"],y["y"]) or
            not np.array_equal(x["x"]-y["x"],p["disparity"]) or
            not np.array_equal((x["peak"]+y["peak"])*.5,points[m:me,3])):
            raise ValueError(f"第 {i+1} 帧匹配关联校验失败")
    tmp = path/"subpixel.part.npz"
    # Preserve original timestamps and integer nanoseconds, even for offline replay.
    from reconstruct import SUBPIXEL_METHODS
    meta = json.dumps(dict(metadata,version=2,methods=SUBPIXEL_METHODS),ensure_ascii=False,allow_nan=False,
                      separators=(",",":")).encode("utf-8")
    motor = np.fromfile(motor_file,dtype=np.uint8) if motor_file.is_file() else np.empty(0,np.uint8)
    np.savez(tmp,left=left,right=right,matches=matches,xyzi=points,offsets=offsets,
             Q=matrices,metadata_json=np.frombuffer(meta,np.uint8),motor_csv=motor)
    dest = path/"subpixel.npz"
    tmp.replace(dest)
    report = dict(version=2,left=len(left),right=len(right),matches=len(matches),
                  frames=n,bytes=dest.stat().st_size,export_s=round(time.monotonic()-start,4))
    for side,peaks in (("left",left),("right",right)):
        if len(peaks):
            report[side+"_profile"]=dict(
                saturation=float(np.mean(peaks["saturation"],dtype=float)),
                abs_asymmetry=float(np.mean(abs(peaks["asymmetry"]),dtype=float)),
                methods=dict(zip(SUBPIXEL_METHODS,np.bincount(peaks["method"],minlength=4).tolist())))
    if len(matches):
        report["confidence_median"]=float(np.median(matches["confidence"].copy()))
    report["export_s"]=round(time.monotonic()-start,4)
    for name in FILES:
        (path/name).unlink()
    return report
