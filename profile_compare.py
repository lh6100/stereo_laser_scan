"""Compare feature exports of the same scan on shared frame/row observations."""
import argparse
import json
from pathlib import Path
import numpy as np
from geometry_compare import PATCHES, plane, read
from verify_subpixel import verify


def compare(paths):
    groups=[]
    for root in paths:
        check=verify(root/"subpixel.npz")
        p,stage,key,meta=read(root)
        summary=json.loads((root/"reconstruct_summary.json").read_text())
        cfg=meta["extract_config"].copy()
        method=cfg.pop("subpixel_method","legacy")
        quality=cfg.pop("quality_matching",False)
        params=[meta[k] for k in ("source_id","calibration_sha256","applied_dy_px","roi_plan","scan_direction")]
        params.extend((cfg,len(meta["frames"]),summary.get("background")))
        if not groups:
            reference=params
            shared=key
        else:
            if params!=reference or not params[0]:
                raise ValueError("Unrelated source or different geometry/extraction settings")
            shared=np.intersect1d(shared,key,assume_unique=True)
        with np.load(root/"subpixel.npz",allow_pickle=False) as z:
            confidence=z["matches"]["confidence"].copy()
        report=dict(label=root.name,method=method,quality_matching=quality,n=len(p),
                    sensor=summary.get("sensor_saturation"),features=summary.get("features"),
                    performance=summary.get("performance",{}).get("pipeline",{}),validation=check,
                    patches={})
        groups.append((p,stage,key,confidence,report))
    index=[]
    for p,s,k,c,r in groups:
        order=np.argsort(k)
        ix=order[np.searchsorted(k[order],shared)]
        np.testing.assert_array_equal(k[ix],shared)
        index.append(ix)
    for name,(x0,x1,y0,y1) in PATCHES.items():
        keep=np.ones(len(shared),bool)
        for (p,s,k,c,r),ix in zip(groups,index):
            x,y,z=p.T
            mask=(x>=x0)&(x<x1)&(y>=y0)&(y<y1)&(z>1.5)&(z<2.5)
            keep&=mask[ix]
            r["patches"][name]=dict(all=plane(p[mask]))
        for (p,s,k,c,r),ix in zip(groups,index):
            j=ix[keep]
            fit=plane(p[j])
            errors=abs((p[j]-fit["center_m"])@fit["normal"])*1000
            lo,hi=np.percentile(c[j],[25,75])
            fit["confidence_quartiles"]=[float(lo),float(hi)]
            fit["abs_p95_mm_low_high"]=[float(np.percentile(errors[m],95)) for m in (c[j]<=lo,c[j]>=hi)]
            fit["stages"]=np.bincount(s[j],minlength=4).tolist()
            r["patches"][name]["shared"]=fit
    return dict(source=reference[0],calibration=reference[1],dy=reference[2],
                patches=PATCHES,shared_rows=len(shared),groups=[g[-1] for g in groups])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs="+")
    print(json.dumps(compare(parser.parse_args().paths),indent=2,allow_nan=False))
