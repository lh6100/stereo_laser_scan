"""Read-only comparison of V2 scans with recorded dark references."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def shifts(folder, side, size):
    bg = cv.imread(str(folder/f"background_{side}.png"), 0)
    if bg is None:
        raise ValueError(f"Missing dark frame in {folder}")
    pix = []
    x = np.arange(bg.shape[1])
    for i in range(1, size + 1):
        im = cv.subtract(cv.imread(str(folder/side/f"{i:04d}.png"), 0), bg)
        y = im.argmax(axis=0)
        keep = (im[y, x] > 45) & (y > 5) & (y < im.shape[0]-6)
        yy = y[None, :] + np.arange(-4, 5)[:, None]
        w = np.maximum(im[yy.clip(0, im.shape[0]-1), x].astype("f") - 15, 0)
        pix.append(np.where(keep, (w*yy).sum(0)/np.maximum(w.sum(0), 1), np.nan))
    delta = np.diff(pix, axis=0)
    if np.min(np.isfinite(delta).sum(1)) < 20:
        raise ValueError(f"Insufficient shared stripe columns in {folder}")
    return np.nanmedian(delta, axis=1)


def measure(folder, writer):
    m = json.loads((folder/"manifest.json").read_text())
    a = np.genfromtxt(folder/"frames.csv", names=True, delimiter=",", ndmin=1)
    if len(a) < 3 or len(a) != m["pairs_saved"] or not np.all(np.diff(a["trigger_index"]) == 1):
        raise ValueError(f"Incomplete time series in {folder}")
    dt = np.diff(a["t_trigger_mono"])
    if not np.all(dt > 0):
        raise ValueError("Nonmonotonic timestamps")
    dp = np.rad2deg(np.diff(a["motor_pos_rad"]))
    left = shifts(folder, "left", len(a))
    right = -shifts(folder, "right", len(a))
    speed = (left + right) / (2*dt)
    for i in range(len(dt)):
        writer.writerow([folder.name, m["control_mode"], i+2, dt[i]*1000, dp[i],
                         left[i], right[i], speed[i]])
    return dict(id=folder.name, mode=m["control_mode"], pairs=len(a),
                period_ms=1000*m["period_s"], grid_missing=m["reconstruction"]["quality"]["grid_missing"],
                step_deg=m["step_deg"], setpoint_rad_s=m["speed_rad_s"],
                mean_interval_ms=1000*dt.mean(), sd_interval_ms=1000*dt.std(),
                sd_feedback_step_deg=dp.std(), stripe_speed_cv_pct=100*speed.std()/abs(speed.mean()),
                stripe_correlation=np.corrcoef(left, right)[0, 1],
                timing=m["motor_native_timing"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path, nargs="+")
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    with args.csv.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("scan,mode,end_frame,interval_ms,feedback_step_deg,left_px,right_reoriented_px,image_px_s".split(","))
        for scan in args.scans:
            print(json.dumps(measure(scan, writer), allow_nan=False), flush=True)
