"""Read-only validation of rotated ChArUco captures and dynamic ROI geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from calib_engine import create_charuco_detector, detect_stereo_charuco
from dynamic_roi import PLAN, crop_bundle
from reconstruct import StereoReconstructor


def check_crops(path):
    """Check fixed-point remap coordinates and homogeneous reprojection."""
    recon=StereoReconstructor(str(path))
    out=[]
    for shift in (0.,-1.135,1.65):
        recon.set_epipolar_dy(shift)
        full=recon.get_bundle((2048,2448))
        for idx,(_,left,right,x) in enumerate(PLAN):
            c=crop_bundle(full,idx,effective=True)
            errors={}
            for k,offset,suffix in (("l",left,""),("r",right,"_eff")):
                base=full["raw_"+k+"1"+suffix][:,x:x+1024]
                back=c["raw_"+k+"1"].copy()
                back[:,:,1]+=offset
                errors[k]=int(abs(back.astype(np.int32)-base).max())
                np.testing.assert_array_equal(c["raw_"+k+"2"],full["raw_"+k+"2"+suffix][:,x:x+1024])
            a=np.array([[u,v,d,1.] for u in (0,511,1023) for v in (0,1224,2447)
                        for d in (200,320,450)],float)
            roi=a@c["Q"].T
            a[:,0]+=x
            ref=a@full["Q"].T
            delta=roi[:,:3]/roi[:,3:]-ref[:,:3]/ref[:,3:]
            err=float(np.linalg.norm(delta,axis=1).max()*1000)
            if max(errors.values()) or err>1e-8:
                raise ValueError("Inconsistent dynamic ROI geometry")
            out.append(dict(stage=idx,dy_px=shift,max_integer_map_error=errors,
                            fractions_equal=True,max_q_error_mm=err))
    return out


def stats(vals):
    v = np.asarray(vals, dtype=float)
    if not v.size:
        return {"n": 0}
    return dict(n=v.size, mean=float(v.mean()), rms=float(np.sqrt(np.mean(v*v))),
                abs_p95=float(np.percentile(abs(v),95)), max_abs=float(abs(v).max()))


def residuals(obj, xy, k, dist):
    ok, r, t = cv2.solvePnP(obj, xy, k, dist)
    if not ok:
        raise ValueError("ChArUco pose estimation failed")
    projected = cv2.projectPoints(obj,r,t,k,dist)[0].reshape(-1,2)
    delta = xy.reshape(-1,2) - projected
    direction = xy.reshape(-1,2) - k[:2,2]
    radius = np.linalg.norm(direction,axis=1)
    radial = (delta*direction).sum(axis=1)/np.maximum(1e-9,radius)
    return np.column_stack((radius,np.linalg.norm(delta,axis=1),radial))


def rectify(xy,cal,side):
    suffix = "1" if side=="left" else "2"
    return cv2.undistortPoints(xy,cal["K_"+side],cal["dist_"+side],
            R=cal["R"+suffix],P=cal["P"+suffix]).reshape(-1,2)


def audit(cal, directory, board, detector):
    obj = board.getChessboardCorners()
    per_view, rejected = [], []
    residual = {"left":[], "right":[]}
    diffs, pitches = [], []
    stages = [[] for _ in PLAN]
    for f in sorted((directory/"left").glob("*.png")):
        images = [cv2.imread(str(directory/key/f.name),0) for key in residual]
        if any(a is None or a.shape[::-1]!=tuple(cal["image_size"]) for a in images):
            raise ValueError("Invalid calibration image "+str(f))
        s = detect_stereo_charuco(*images,detector)
        if s.num_common<12:
            rejected.append(f.name)
            continue
        for side in residual:
            ids = getattr(s,side+"_ids").ravel()
            xy = getattr(s,side+"_corners")
            residual[side].append(residuals(obj[ids],xy,cal["K_"+side],cal["dist_"+side]))
        l,r = (rectify(getattr(s,key+"_common"),cal,key) for key in residual)
        diff = r[:,1]-l[:,1]
        diffs.extend(diff)
        # Saved images have already undergone cw90 (left) and ccw90 (right).
        raw_yl = cal["image_size"][0]-1-s.left_common.reshape(-1,2)[:,0]
        raw_yr = s.right_common.reshape(-1,2)[:,0]
        for j,(_,yl,yr,x) in enumerate(PLAN):
            ok = ((raw_yl>=yl+4)&(raw_yl<yl+507)&(raw_yr>=yr+4)&(raw_yr<yr+507)&
                  (l[:,0]>=x)&(l[:,0]<x+1024)&(r[:,0]>=x)&(r[:,0]<x+1024))
            stages[j].extend(diff[ok])
        xyz = cv2.triangulatePoints(cal["P1"],cal["P2"],l.T,r.T)
        xyz = (xyz[:3]/xyz[3]).T
        expected = obj[s.common_ids.ravel()]
        i,j = np.triu_indices(len(xyz),1)
        lengths = np.linalg.norm(expected[i]-expected[j],axis=1)
        adj = np.isclose(lengths,board.getSquareLength())
        errors = 1000*(np.linalg.norm(xyz[i]-xyz[j],axis=1)-lengths)
        pitches.extend(errors[adj])
        per_view.append(dict(id=f.name,depth_m=float(np.median(xyz[:,2])),dy_px=stats(diff)))
    if not per_view:
        raise ValueError("No usable ChArUco pairs")
    out = dict(views=per_view,rejected=rejected,dy_px=stats(diffs),
               roi_dy_px=[stats(a) for a in stages],pitch_error_mm=stats(pitches))
    for side,blocks in residual.items():
        radius,errors,radial = np.vstack(blocks).T
        out[side] = dict(reprojection_px=stats(errors),radial_px=stats(radial),bands=[])
        for lo,hi in ((0,400),(400,800),(800,1200),(1200,2000)):
            mask = (radius>=lo)&(radius<hi)
            out[side]["bands"].append(dict(radius_px=[lo,hi],residual_px=stats(errors[mask]),
                                             radial_px=stats(radial[mask])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("calibration",type=Path)
    ap.add_argument("captures",type=Path,nargs="+")
    args=ap.parse_args()
    board,detector=create_charuco_detector()
    cv2.setNumThreads(2)
    with np.load(args.calibration,allow_pickle=False) as data:
        cal = {k:data[k] for k in data.files if not k.startswith("map_")}
    if (str(cal["rotate_left"]),str(cal["rotate_right"]))!=("cw90","ccw90"):
        raise ValueError("Expected V2 rotated calibration views")
    r,t=cal["R"],cal["T"]
    out=dict(calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
             baseline_mm=float(np.linalg.norm(t)*1000),rotation_det=float(np.linalg.det(r)),
             orthogonality=float(np.linalg.norm(r.T@r-np.eye(3))),
             rectification_rotation_error=float(np.linalg.norm(cal["R2"]@r-cal["R1"])),
             K_left=cal["K_left"].tolist(),K_right=cal["K_right"].tolist(),
             dist_left=cal["dist_left"].tolist(),dist_right=cal["dist_right"].tolist(),
             R=r.tolist(),T=t.tolist(),square_m=float(board.getSquareLength()),
             crop_checks=check_crops(args.calibration),
             sets={p.name:audit(cal,p,board,detector) for p in args.captures})
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
