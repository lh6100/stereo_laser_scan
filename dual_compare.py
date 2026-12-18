"""Read-only verification and comparison of one V2 round trip. No scanner imports."""
import argparse
import json
from pathlib import Path
import numpy as np
from geometry_compare import PATCHES, plane


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def shared_area(sets):
    # One vote per common 5 mm XY cell, all samples retained within each cell.
    ids = {k: np.floor(v[:, 0]*200).astype(int)*10000 + np.floor(v[:, 1]*200).astype(int)
           for k, v in sets.items()}
    common = set.intersection(*(set(c) for c in ids.values()))
    result = {}
    for key, cells in ids.items():
        mask = np.isin(cells, list(common))
        p = sets[key][mask]
        out = dict(shared_cells=len(common), cells=len(np.unique(cells)), shared_points=len(p))
        result[key] = out
        if len(sets[key]) >= 20:
            out["all"] = plane(sets[key])
        if len(common) < 20:
            continue
        _, inv, count = np.unique(cells[mask], return_counts=True, return_inverse=True)
        w = 1./count[inv]/len(common)
        u = p-w@p
        lam, normal = np.linalg.eigh(u.T@(w[:, None]*u))
        residual = abs(u@normal[:, 0])*1000
        order = residual.argsort()
        p95 = residual[order][np.searchsorted(w[order].cumsum(), .95)]
        out.update(weighted_rms_mm=float(1000*np.sqrt(max(0, lam[0]))), p95_mm=float(p95),
                   above_2mm_pct=float(100*w[residual>2].sum()))
    return result


def coverage(projected, size):
    # Count each occupied viewing cell once, including at most one per depth discontinuity.
    bins = {k: np.unique((uv[:, 1]//size)*10000 + (uv[:, 0]//size)) for k, uv in projected.items()}
    ref = np.union1d(bins["short"], bins["long"])
    counts = {k: len(np.intersect1d(c, ref, assume_unique=True)) for k, c in bins.items()}
    return dict(union=len(ref), covered=counts, new_cells=len(bins["dual"])-counts["dual"],
                pct={k: 100*n/len(ref) for k, n in counts.items()})


def compare(folder):
    report = json.loads((folder/"reconstruct_summary.json").read_text())["dual"]
    data, timing, uv = {}, {}, {}
    require(report["sources"] == [folder.name+"1", folder.name+"2"], "Invalid child scan IDs")
    for key, sid in zip(("short", "long"), report["sources"]):
        root = folder.parent/sid
        m = json.loads((root/"manifest.json").read_text())
        s = json.loads((root/"reconstruct_summary.json").read_text())
        diag = s["epipolar_diagnostics"]
        rec = m["records"]
        first, last = rec[0]["t_trigger_mono"], rec[-1]["t_trigger_mono"]
        timing[key] = dict(first=first, last=last, trigger_span_s=last-first, pairs=len(rec),
            laser_frames=s["frames_with_laser"], saturation=s["sensor_saturation"],
            integrity=m["integrity"], cameras=m["camera_diagnostics"], motor_missed=m["motor_native_timing"]["missed"],
            switches=m["roi_stats"]["switches"], trigger=m["trigger_stats"], epipolar=diag["reason"],
            dy_stage_px=[v.get("raw_dy_px") for v in diag["stages"]], applied_px=s["epipolar_dy_full_px"])
        with np.load(root/"subpixel.npz", allow_pickle=False) as z:
            data[key] = z["xyzi"][:, :3].copy()
            meta = json.loads(z["metadata_json"].tobytes())
            q = z["Q"]
            k = np.column_stack((q[:, 2, 3], np.array(meta["roi_plan"])[:, 3]-q[:, 0, 3], -q[:, 1, 3]))
            if key == "short":
                intrinsics = k[0]
            require(np.allclose(k, intrinsics), "Rectification mismatch")
    with (folder/"measured.ply").open("rb") as f:
        for _ in range(40):
            if f.readline().strip() == b"end_header":
                break
        data["dual"] = np.fromfile(f, dtype=[("xyz", "<f4", 3), ("other", "u1", 7)])["xyz"].copy()
    with np.load(folder/"dual_weights.npz", allow_pickle=False) as weights:
        ia, ib, w, extra = (weights[k] for k in ("short_matched", "long_matched", "long_weight", "long_extra"))
        a, b = data["short"].copy(), data["long"]
        require(np.all((w >= 0) & (w <= 1)), "Invalid blend")
        a[ia] += (b[ib]-a[ia])*w[:, None]
        require(np.array_equal(np.vstack((a, b[extra])), data["dual"]), "PLY differs from recorded weights")
    f, cx, cy = intrinsics
    for key, points in data.items():
        p = data[key] = points.astype(float)
        uv[key] = np.rint(p[:, :2]*f/p[:, 2:] + [cx, cy]).astype(int)
    patches, paired = {}, {}
    for name, (x0, x1, y0, y1) in PATCHES.items():
        sets = {}
        for key, p in data.items():
            x, y, z = p.T
            sets[key] = p[(x>=x0)&(x<x1)&(y>=y0)&(y<y1)&(z>=1.5)&(z<2.5)]
        patches[name] = shared_area(sets)
        # Compare exactly the same correspondences without any infill or rejection.
        x, y, z = data["short"][ia].T
        keep = (x>=x0)&(x<x1)&(y>=y0)&(y<y1)&(z>=1.5)&(z<2.5)
        if keep.sum() >= 20:
            paired[name] = {k: plane(data[k][indices[keep]]) for k, indices in
                            (("short", ia), ("long", ib), ("dual", ia))}
    return dict(scan=folder.name, dual=report, verified_weights=True, legs=timing,
                gap_s=timing["long"]["first"]-timing["short"]["last"],
                area_m=PATCHES, z_m=[1.5, 2.5], patches=patches, paired=paired,
                left_grid_px={str(size): coverage(uv, size) for size in (2, 4, 8)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(compare(parser.parse_args().folder), indent=2, ensure_ascii=False, allow_nan=False))
