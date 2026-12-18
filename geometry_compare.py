"""Paired comparison of V2 feature exports on fixed physical patches (metres)."""
import argparse
import json
from pathlib import Path
import numpy as np

PATCHES = {
    "A": (.23,.58,.03,.36),
    "B": (-.08,.74,-.78,-.66),
    "C": (-.26,-.10,-.72,-.45),
}


def read(root):
    with np.load(root/"subpixel.npz",allow_pickle=False) as z:
        meta=json.loads(z["metadata_json"].tobytes())
        offsets=z["offsets"]
        frame=np.repeat(np.arange(len(meta["frames"])),np.diff(offsets[:,2]))
        stage=np.array([int(r["roi_stage"]) for r in meta["frames"]])[frame]
        xyz=z["xyzi"][:,:3].astype(float)
        row=z["left"]["y"][offsets[frame,0]+z["matches"]["left"]]
        key=frame*2448+row
        if len(np.unique(key))!=len(xyz):
            raise ValueError("Non-unique frame/row or inconsistent feature export")
        return xyz,stage,key,meta


def plane(xyz):
    if len(xyz)<20:
        raise ValueError("Too few samples for a plane")
    center=xyz.mean(0)
    x=xyz-center
    normal=np.linalg.eigh(x.T@x/len(x))[1][:,0]
    if normal[2]<0:
        normal=-normal
    e=x@normal*1000
    return dict(n=len(x),rms_mm=float(np.sqrt(np.mean(e**2))),
                p95_mm=float(np.percentile(abs(e),95)),
                center_m=center.tolist(),normal=normal.tolist())


def compare(before,after):
    a,sa,ka,ma=read(before)
    b,sb,kb,mb=read(after)
    for k in ("source_id","calibration_sha256","extract_config","roi_plan","scan_direction"):
        if ma[k]!=mb[k]:
            raise ValueError("Mismatched "+k)
    if not ma["source_id"] or len(ma["frames"])!=len(mb["frames"]):
        raise ValueError("Expected replays of one scan")
    _,ia,ib=np.intersect1d(ka,kb,assume_unique=True,return_indices=True)
    if not np.array_equal(sa[ia],sb[ib]):
        raise ValueError("ROI stage mismatch")
    out=dict(source=ma["source_id"],direction=ma["scan_direction"],frames=len(ma["frames"]),
             points=[len(a),len(b)],common=len(ia),dy=[ma["applied_dy_px"],mb["applied_dy_px"]],
             diagnostics=[ma["epipolar_diagnostics"],mb["epipolar_diagnostics"]],patches={})
    for name,(x0,x1,y0,y1) in PATCHES.items():
        def select(xyz):
            x,y,z=xyz.T
            return (x>=x0)&(x<x1)&(y>=y0)&(y<y1)&(z>1.5)&(z<2.5)
        u,v=select(a),select(b)
        keep=u[ia]&v[ib]
        p,q=a[ia[keep]],b[ib[keep]]
        out["patches"][name]=dict(bounds_m=[x0,x1,y0,y1,1.5,2.5],
            stage_histogram=np.bincount(sa[ia[keep]],minlength=4).tolist(),
            all_points=[plane(a[u]),plane(b[v])],paired=[plane(p),plane(q)],
            abs_delta_z_p95_mm=float(np.percentile(abs(p[:,2]-q[:,2]),95)*1000))
    return out


def diagnose(root):
    """Use uncorrected subpixel exports only. Rows are rectified full-image Y."""
    from reconstruct import StereoReconstructor as S
    with np.load(root/"subpixel.npz",allow_pickle=False) as z:
        meta=json.loads(z["metadata_json"].tobytes())
        if meta["applied_dy_px"]!=0:
            raise ValueError("Use zero-dy feature exports for stage diagnostics")
        offsets=z["offsets"]
        peaks=z["left"],z["right"]
    seg=np.array([int(r["roi_stage"]) for r in meta["frames"]])
    shifts=list(range(-40,41))
    bands=[(0,2448),(0,816),(816,1632),(1632,2448)]
    scores=np.zeros((len(bands),len(seg),len(shifts)))
    valid=np.zeros(scores.shape[:2],bool)
    for f in range(len(seg)):
        a=np.full((2,2448),np.nan,np.float32)
        for k in (0,1):
            p=peaks[k][offsets[f,k]:offsets[f+1,k]]
            if len(p):
                first=p[np.r_[True,np.diff(p["y"])!=0]]
                a[k,first["y"]]=first["x"]
        valid[0,f]=S._accumulate_dy_scores(a[0],a[1],2448,shifts,scores[0,f])
        if not valid[0,f]:
            continue
        # Split the full-image correlation by left row. Cutting the stripe
        # before taking derivatives would introduce artificial edges.
        finite=np.isfinite(a)
        presence=np.abs(np.diff(finite.astype(float),axis=1,prepend=0.))*5
        jumps=np.zeros_like(a)
        jumps[:,1:]=np.where(finite[:,1:]&finite[:,:-1],np.minimum(20,np.abs(np.diff(a))),0)
        left,right=presence+jumps
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(right,40),81)
        for b,(lo,hi) in enumerate(bands[1:],1):
            valid[b,f]=True
            scores[b,f]=np.einsum("i,ij->j",left[lo:hi],windows[lo:hi])
        np.testing.assert_allclose(scores[0,f],scores[1:,f].sum(0),rtol=1e-6,atol=1e-5)
    def fit(sel,b=0):
        diag={}
        S._finalize_dy_scores(scores[b,sel].sum(0),shifts,valid[b,sel].sum(),1.,diag)
        return diag
    out=[]
    for stage in np.unique(seg):
        ix=np.flatnonzero(seg==stage)
        # Contributions to preference for +2 over -1 px at each left row.
        preference=(scores[1:,ix[10:-10],42]-scores[1:,ix[10:-10],39]).sum(axis=1)
        out.append(dict(stage=int(stage),frames=len(ix),full=fit(ix),
                        plus2_minus_neg1=preference.tolist(),
                        trim10=fit(ix[10:-10]),odd=fit(ix[::2]),even=fit(ix[1::2]),
                        trimmed_bands=[fit(ix[10:-10],b) for b in range(1,4)]))
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before",type=Path)
    ap.add_argument("after",type=Path)
    args=ap.parse_args()
    ap.add_argument("--probe-after",action="store_true",help="Analyse per-stage zero-dy feature exports")
    result=compare(args.before,args.after)
    if args.probe_after:
        result["probe"]=diagnose(args.after)
    print(json.dumps(result,indent=2,allow_nan=False))
