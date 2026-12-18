"""Read a V2 subpixel NPZ and independently triangulate its selected matches."""
import argparse
import json

import numpy as np


def verify(path):
    with np.load(path, allow_pickle=False) as z:
        meta=json.loads(z["metadata_json"].tobytes())
        if meta["version"] not in (1,2):
            raise ValueError("Unsupported subpixel version")
        left,right,matches=z["left"],z["right"],z["matches"]
        offsets,q,xyzi=z["offsets"],z["Q"],z["xyzi"]
    frames=meta["frames"]
    if (offsets.shape!=(len(frames)+1,3) or offsets[0].any() or
        np.any(np.diff(offsets,axis=0)<0) or xyzi.shape!=(len(matches),4) or
        tuple(offsets[-1])!=(len(left),len(right),len(matches))):
        raise ValueError("Invalid feature offsets")
    for peaks in (left,right):
        if meta["version"]==2:
            for field,lo,hi in [("saturation",0,1),("asymmetry",-1,1),("quality",0,1),
                                ("threshold",0,255),("method",0,3),("radius",1,65535)]:
                v=peaks[field]
                if not np.all((v>=lo)&(v<=hi)):
                    raise ValueError("Invalid "+field)
        for field in ("x","peak","sigma","rmse"):
            if not np.isfinite(peaks[field]).all():
                raise ValueError("Non-finite peak data")
    if not np.all((matches["confidence"]>=0)&(matches["confidence"]<=1)):
        raise ValueError("Invalid match confidence")
    max_delta=0.
    stages=set()
    for i,frame in enumerate(frames):
        stage=int(frame.get("roi_stage",0))
        stages.add(stage)
        l,r,m=offsets[i]
        le,re,me=offsets[i+1]
        p=matches[m:me]
        if len(p)!=frame["points"] or not 0<=stage<len(q):
            raise ValueError(f"Invalid frame {i+1}")
        if not len(p):
            continue
        a=left[l:le][p["left"]]
        b=right[r:re][p["right"]]
        disp=a["x"]-b["x"]
        if not np.array_equal(a["y"],b["y"]) or not np.array_equal(disp,p["disparity"]):
            raise ValueError(f"Invalid correspondence in frame {i+1}")
        uv=np.column_stack((a["x"],a["y"],disp,np.ones(len(p))))
        hom=uv @ q[stage].T
        xyz=hom[:,:3]/hom[:,3:4]
        error=np.max(np.abs(xyz-xyzi[m:me,:3]))
        if not np.isfinite(error) or error>2e-6:
            raise ValueError(f"Reprojection mismatch at frame {i+1}: {error} m")
        max_delta=max(max_delta,float(error))
    return dict(frames=len(frames),stages=sorted(stages),left=len(left),right=len(right),
                matches=len(matches),max_coordinate_delta_m=max_delta)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz")
    print(json.dumps(verify(parser.parse_args().npz),indent=2))
