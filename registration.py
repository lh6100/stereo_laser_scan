"""Multi-view point cloud registration (FPFH + RANSAC + Point-to-Plane ICP) and voxel fusion."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reconstruct import use_native_recon_backend, voxel_downsample
from surface import _SurfacePointsResultC


class _RegPairwiseResultC(ct.Structure):
    _fields_ = [
        ("transform", ct.c_float * 16),
        ("fitness", ct.c_float),
        ("inlier_rmse_m", ct.c_float),
        ("inlier_count", ct.c_int32),
        ("ransac_inliers", ct.c_int32),
    ]


@lru_cache(maxsize=1)
def _load_reg_library():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so")
    lib = ct.CDLL(lib_path)

    lib.stereo_pc_register_pair.argtypes = [
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.POINTER(_RegPairwiseResultC),
    ]
    lib.stereo_pc_register_pair.restype = ct.c_int32

    lib.stereo_pc_fuse_clouds.argtypes = [
        ct.POINTER(ct.POINTER(ct.c_float)),
        ct.POINTER(ct.POINTER(ct.c_float)),
        ct.POINTER(ct.c_int32),
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.c_float,
        ct.c_int32,
        ct.POINTER(_SurfacePointsResultC),
    ]
    lib.stereo_pc_fuse_clouds.restype = ct.c_int32

    lib.stereo_pc_free_points.argtypes = [ct.POINTER(_SurfacePointsResultC)]
    lib.stereo_pc_free_points.restype = None
    return lib


def registration_native_available() -> bool:
    """Return True when C++ multi-core FPFH/ICP registration symbols are available."""
    if not use_native_recon_backend():
        return False
    try:
        lib = _load_reg_library()
        return hasattr(lib, "stereo_pc_register_pair") and hasattr(lib, "stereo_pc_fuse_clouds")
    except Exception:
        return False


def transform_points(pts: np.ndarray, t4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform cleanly to (N, 3) points."""
    p = np.asarray(pts, dtype=np.float32)
    if len(p) == 0:
        return p.copy()
    t = np.asarray(t4x4, dtype=np.float64)
    return (p.astype(np.float64) @ t[:3, :3].T + t[:3, 3]).astype(np.float32)


def _rotation_angle_deg(t4x4: np.ndarray) -> float:
    tr = float(np.trace(np.asarray(t4x4[:3, :3], dtype=np.float64)))
    cos_val = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return float(math.degrees(math.acos(cos_val)))


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute rigid SE(3) transform mapping (M, 3) src -> dst via SVD."""
    ms = src.mean(axis=0)
    md = dst.mean(axis=0)
    H = (dst - md).T @ (src - ms)
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = md - R @ ms
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _python_icp_pair(
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    *,
    max_corr_dist_m: float,
    init_transform: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float, int]:
    """Pure-NumPy point-to-point ICP fallback for non-native test runs."""
    src_ds, _ = voxel_downsample(src_xyz.astype(np.float32), np.ones(len(src_xyz), dtype=np.float32), 0.015)
    dst_ds, _ = voxel_downsample(dst_xyz.astype(np.float32), np.ones(len(dst_xyz), dtype=np.float32), 0.015)
    if len(src_ds) > 1500:
        src_ds = src_ds[np.linspace(0, len(src_ds) - 1, 1500, dtype=int)]
    if len(dst_ds) > 1500:
        dst_ds = dst_ds[np.linspace(0, len(dst_ds) - 1, 1500, dtype=int)]
    T = np.eye(4, dtype=np.float64) if init_transform is None else np.array(init_transform, dtype=np.float64, copy=True)

    r_base = max(0.02, float(max_corr_dist_m) if max_corr_dist_m > 0 else 0.05)
    for thresh in (r_base * 2.0, r_base):
        t2 = thresh * thresh
        for _ in range(15):
            cur = src_ds.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            d2 = np.sum((cur[:, None, :] - dst_ds[None, :, :].astype(np.float64)) ** 2, axis=2)
            min_idx = np.argmin(d2, axis=1)
            min_d2 = d2[np.arange(len(cur)), min_idx]
            mask = min_d2 <= t2
            if int(mask.sum()) < 6:
                break
            dT = _kabsch_rigid(cur[mask], dst_ds[min_idx[mask]].astype(np.float64))
            T = dT @ T
            if _rotation_angle_deg(dT) < 0.02 and np.linalg.norm(dT[:3, 3]) < 1e-4:
                break

    cur = src_ds.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    d2 = np.sum((cur[:, None, :] - dst_ds[None, :, :].astype(np.float64)) ** 2, axis=2)
    min_d2 = d2.min(axis=1)
    mask = min_d2 <= (r_base * r_base)
    cnt = int(mask.sum())
    fit = float(cnt) / max(1, len(cur))
    rmse = float(np.sqrt(np.mean(min_d2[mask]))) if cnt > 0 else float(r_base)
    return T, fit, rmse, cnt


def register_point_cloud_pair(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    feature_voxel_m: float = 0.0,
    icp_voxel_m: float = 0.0,
    max_corr_dist_m: float = 0.0,
    init_transform: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Globally register source_xyz into target_xyz frame via C++ FPFH + RANSAC + Multi-Scale Point-to-Plane ICP."""
    t0 = time.monotonic()
    src = np.ascontiguousarray(source_xyz, dtype=np.float32)
    dst = np.ascontiguousarray(target_xyz, dtype=np.float32)
    if src.ndim != 2 or src.shape[1] != 3 or dst.ndim != 2 or dst.shape[1] != 3:
        raise ValueError("source_xyz 与 target_xyz 必须为 (N, 3) 数组")
    if len(src) < 10 or len(dst) < 10:
        raise ValueError("点云点数过少（<10），无法执行配准")

    init_arr: Optional[np.ndarray] = None
    if init_transform is not None:
        init_arr = np.ascontiguousarray(init_transform, dtype=np.float32).reshape(16)

    used_native = False
    if registration_native_available():
        lib = _load_reg_library()
        res = _RegPairwiseResultC()
        nw = min(8, max(1, os.cpu_count() or 4))
        init_ptr = init_arr.ctypes.data_as(ct.POINTER(ct.c_float)) if init_arr is not None else ct.POINTER(ct.c_float)()
        rc = lib.stereo_pc_register_pair(
            src.ctypes.data_as(ct.POINTER(ct.c_float)),
            len(src),
            dst.ctypes.data_as(ct.POINTER(ct.c_float)),
            len(dst),
            float(feature_voxel_m),
            float(icp_voxel_m),
            float(max_corr_dist_m),
            init_ptr,
            nw,
            ct.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"C++ 点云配准失败 (rc={rc})")
        T = np.array(list(res.transform), dtype=np.float64).reshape(4, 4)
        fitness = float(res.fitness)
        rmse_m = float(res.inlier_rmse_m)
        inlier_cnt = int(res.inlier_count)
        ransac_cnt = int(res.ransac_inliers)
        used_native = True
    else:
        T, fitness, rmse_m, inlier_cnt = _python_icp_pair(
            src,
            dst,
            max_corr_dist_m=float(max_corr_dist_m),
            init_transform=init_transform,
        )
        ransac_cnt = 0

    elapsed = time.monotonic() - t0
    return {
        "transform": T,
        "transform_list": [[round(float(v), 6) for v in row] for row in T.tolist()],
        "fitness": round(fitness, 4),
        "inlier_rmse_mm": round(rmse_m * 1000.0, 3),
        "inlier_count": inlier_cnt,
        "ransac_inliers": ransac_cnt,
        "rot_deg": round(_rotation_angle_deg(T), 3),
        "trans_mm": round(float(np.linalg.norm(T[:3, 3]) * 1000.0), 2),
        "native_backend": used_native,
        "elapsed_s": round(elapsed, 3),
    }


def fuse_point_clouds_with_transforms(
    clouds_xyz: Sequence[np.ndarray],
    clouds_intensity: Optional[Sequence[np.ndarray]] = None,
    transforms: Optional[Sequence[np.ndarray]] = None,
    *,
    fusion_voxel_m: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Transform multiple point clouds into a common frame and seamlessly fuse overlapping voxels."""
    t0 = time.monotonic()
    k = len(clouds_xyz)
    if k == 0:
        raise ValueError("待融合点云列表不能为空")
    if clouds_intensity is not None and len(clouds_intensity) != k:
        raise ValueError("强度数组数量与点云数量不一致")
    if transforms is not None and len(transforms) != k:
        raise ValueError("变换矩阵数量与点云数量不一致")

    norm_xyz = [np.ascontiguousarray(c, dtype=np.float32) for c in clouds_xyz]
    norm_int = [
        np.ascontiguousarray(clouds_intensity[i], dtype=np.float32)
        if clouds_intensity is not None
        else np.full((len(norm_xyz[i]),), 128.0, dtype=np.float32)
        for i in range(k)
    ]
    norm_T = (
        np.ascontiguousarray(np.stack([np.asarray(t, dtype=np.float32).reshape(4, 4) for t in transforms], axis=0))
        if transforms is not None
        else np.ascontiguousarray(np.tile(np.eye(4, dtype=np.float32), (k, 1, 1)))
    )

    used_native = False
    out_pts: Optional[np.ndarray] = None
    out_int: Optional[np.ndarray] = None
    if registration_native_available():
        lib = _load_reg_library()
        xyz_ptrs = (ct.POINTER(ct.c_float) * k)(*[c.ctypes.data_as(ct.POINTER(ct.c_float)) for c in norm_xyz])
        int_ptrs = (ct.POINTER(ct.c_float) * k)(*[c.ctypes.data_as(ct.POINTER(ct.c_float)) for c in norm_int])
        counts = (ct.c_int32 * k)(*[len(c) for c in norm_xyz])
        res = _SurfacePointsResultC()
        nw = min(8, max(1, os.cpu_count() or 4))
        rc = lib.stereo_pc_fuse_clouds(
            xyz_ptrs,
            int_ptrs,
            counts,
            norm_T.ctypes.data_as(ct.POINTER(ct.c_float)),
            k,
            float(max(0.0, fusion_voxel_m)),
            nw,
            ct.byref(res),
        )
        try:
            if rc != 0 or res.count <= 0:
                raise RuntimeError(f"C++ 多视角体素融合失败 (rc={rc})")
            cnt = int(res.count)
            out_pts = np.array(np.ctypeslib.as_array(res.xyz, shape=(cnt, 3)), dtype=np.float32, copy=True)
            out_int = np.array(np.ctypeslib.as_array(res.intensity, shape=(cnt,)), dtype=np.float32, copy=True)
            used_native = True
        finally:
            lib.stereo_pc_free_points(ct.byref(res))
    else:
        merged_pts = [transform_points(norm_xyz[i], norm_T[i]) for i in range(k)]
        all_p = np.concatenate(merged_pts, axis=0)
        all_i = np.concatenate(norm_int, axis=0)
        if fusion_voxel_m > 0.0 and len(all_p) > 0:
            out_pts, out_int = voxel_downsample(all_p, all_i, float(fusion_voxel_m))
        else:
            out_pts, out_int = all_p, all_i

    return out_pts, out_int, {
        "input_points_total": int(sum(len(c) for c in norm_xyz)),
        "fused_points": int(len(out_pts)),
        "fusion_voxel_mm": round(float(fusion_voxel_m) * 1000.0, 2),
        "native_backend": used_native,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _cap_reference_cloud(pts: np.ndarray, voxel_m: float, max_pts: int = 75_000) -> np.ndarray:
    """Keep multi-view accumulated reference cloud compact for fast FPFH/ICP lookup."""
    if voxel_m > 0.0:
        pts, _ = voxel_downsample(pts, np.ones((len(pts),), dtype=np.float32), max(voxel_m, 0.002))
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts, dtype=int)
        pts = np.ascontiguousarray(pts[idx])
    return pts


def register_and_fuse_scans(
    scans: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    *,
    ref_id: Optional[str] = None,
    feature_voxel_m: float = 0.0,
    icp_voxel_m: float = 0.0,
    max_corr_dist_m: float = 0.0,
    fusion_voxel_m: float = 0.002,
    min_fitness: float = 0.12,
    refine_passes: int = 1,
    pre_ror: bool = True,
    ror_radius_m: float = 0.018,
    ror_min_neighbors: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Auto-register K >= 2 scans via greedy best-overlap FPFH+ICP + multi-view refinement + voxel fusion."""
    t0 = time.monotonic()
    k = len(scans)
    if k < 2:
        raise ValueError("多视角融合至少需要 2 组扫描数据")

    ids = [str(s[0]) for s in scans]
    clean_pts: List[np.ndarray] = []
    clean_int: List[np.ndarray] = []
    raw_counts: List[int] = []

    if pre_ror:
        from postprocess import filter_outliers

    for sid, xyz, inten in scans:
        p = np.ascontiguousarray(xyz, dtype=np.float32)
        iv = np.ascontiguousarray(inten, dtype=np.float32)
        raw_counts.append(int(len(p)))
        if len(p) < 10:
            raise ValueError(f"扫描 {sid} 点数过少（<10），无法参与拼接融合")
        if pre_ror:
            fp, fi, _ = filter_outliers(
                p, iv, method="ror", radius_m=float(ror_radius_m), min_neighbors=int(ror_min_neighbors)
            )
            if len(fp) >= max(20, len(p) // 10):
                p, iv = fp, fi
        clean_pts.append(p)
        clean_int.append(iv)

    ref_idx = 0
    if ref_id is not None:
        if ref_id not in ids:
            raise ValueError(f"指定的基准扫描不存在于选中列表中: {ref_id}")
        ref_idx = ids.index(ref_id)

    aligned_T: List[Optional[np.ndarray]] = [None] * k
    aligned_stats: Dict[int, Dict[str, Any]] = {}
    aligned_T[ref_idx] = np.eye(4, dtype=np.float64)
    aligned_stats[ref_idx] = {
        "scan_id": ids[ref_idx],
        "role": "anchor",
        "raw_points": raw_counts[ref_idx],
        "clean_points": int(len(clean_pts[ref_idx])),
        "fitness": 1.0,
        "inlier_rmse_mm": 0.0,
        "rot_deg": 0.0,
        "trans_mm": 0.0,
        "transform_4x4": [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)],
    }

    ref_voxel = max(float(icp_voxel_m) if icp_voxel_m > 0 else 0.004, 0.002)
    accum_pts = _cap_reference_cloud(clean_pts[ref_idx], ref_voxel)
    aligned_order: List[int] = [ref_idx]
    pending = [i for i in range(k) if i != ref_idx]

    # Greedy best-overlap spanning tree: score all pending scans and pick strongest tight match
    def _reg_quality(r: Dict[str, Any]) -> float:
        return float(r["fitness"]) / max(0.5, float(r["inlier_rmse_mm"]) + 1.0)

    while pending:
        best_idx = -1
        best_reg: Optional[Dict[str, Any]] = None
        best_q = -1.0
        for idx in pending:
            reg = register_point_cloud_pair(
                clean_pts[idx],
                accum_pts,
                feature_voxel_m=feature_voxel_m,
                icp_voxel_m=icp_voxel_m,
                max_corr_dist_m=max_corr_dist_m,
            )
            q = _reg_quality(reg)
            if reg["fitness"] >= float(min_fitness) and q > best_q:
                best_idx = idx
                best_reg = reg
                best_q = q
            elif best_reg is None:
                best_idx = idx
                best_reg = reg

        # Pairwise fallback against individual already-aligned views when union didn't give strong tight match
        if len(aligned_order) > 1 and (best_reg is None or best_reg["fitness"] < float(min_fitness) or best_reg["inlier_rmse_mm"] > 4.5):
            for idx in pending:
                for anchor_i in aligned_order:
                    reg_rel = register_point_cloud_pair(
                        clean_pts[idx],
                        clean_pts[anchor_i],
                        feature_voxel_m=feature_voxel_m,
                        icp_voxel_m=icp_voxel_m,
                        max_corr_dist_m=max_corr_dist_m,
                    )
                    q_rel = _reg_quality(reg_rel)
                    if reg_rel["fitness"] >= float(min_fitness) and q_rel > best_q:
                        composed_T = aligned_T[anchor_i] @ reg_rel["transform"]
                        best_idx = idx
                        best_reg = dict(reg_rel)
                        best_reg["transform"] = composed_T
                        best_reg["transform_list"] = [[round(float(v), 6) for v in r] for r in composed_T.tolist()]
                        best_reg["rot_deg"] = round(_rotation_angle_deg(composed_T), 3)
                        best_reg["trans_mm"] = round(float(np.linalg.norm(composed_T[:3, 3]) * 1000.0), 2)
                        best_q = q_rel

        assert best_idx >= 0 and best_reg is not None
        if float(min_fitness) > 0.0 and best_reg["fitness"] < float(min_fitness):
            raise RuntimeError(
                f"扫描 {ids[best_idx]} 与基准模型重叠度过低 "
                f"(fitness={best_reg['fitness']:.3f} < {min_fitness:.2f})，无法可靠自动拼接"
            )

        T_k = best_reg["transform"]
        aligned_T[best_idx] = T_k
        aligned_order.append(best_idx)
        pending.remove(best_idx)
        aligned_stats[best_idx] = {
            "scan_id": ids[best_idx],
            "role": "aligned",
            "raw_points": raw_counts[best_idx],
            "clean_points": int(len(clean_pts[best_idx])),
            "fitness": best_reg["fitness"],
            "inlier_rmse_mm": best_reg["inlier_rmse_mm"],
            "rot_deg": best_reg["rot_deg"],
            "trans_mm": best_reg["trans_mm"],
            "transform_4x4": best_reg["transform_list"],
        }
        warped_k = transform_points(clean_pts[best_idx], T_k)
        accum_pts = _cap_reference_cloud(np.concatenate([accum_pts, warped_k], axis=0), ref_voxel)

    # Multi-view Gauss-Seidel fine ICP pose polish across >= 3 scans to eliminate loop closure drift
    fine_corr = max(0.008, (float(icp_voxel_m) if icp_voxel_m > 0 else 0.004) * 3.0)
    if k >= 3 and int(refine_passes) > 0:
        for _ in range(int(refine_passes)):
            for idx in range(k):
                if idx == ref_idx:
                    continue
                others = [transform_points(clean_pts[j], aligned_T[j]) for j in range(k) if j != idx]
                other_ref = _cap_reference_cloud(np.concatenate(others, axis=0), ref_voxel)
                ref_reg = register_point_cloud_pair(
                    clean_pts[idx],
                    other_ref,
                    feature_voxel_m=feature_voxel_m,
                    icp_voxel_m=icp_voxel_m,
                    max_corr_dist_m=fine_corr,
                    init_transform=aligned_T[idx],
                )
                prev = aligned_stats[idx]
                if ref_reg["fitness"] >= prev["fitness"] * 0.96 and ref_reg["inlier_rmse_mm"] <= max(prev["inlier_rmse_mm"] * 1.15, 2.0):
                    aligned_T[idx] = ref_reg["transform"]
                    prev["fitness"] = ref_reg["fitness"]
                    prev["inlier_rmse_mm"] = ref_reg["inlier_rmse_mm"]
                    prev["rot_deg"] = ref_reg["rot_deg"]
                    prev["trans_mm"] = ref_reg["trans_mm"]
                    prev["transform_4x4"] = ref_reg["transform_list"]

    final_T = [aligned_T[i] for i in range(k)]
    fused_xyz, fused_int, fuse_stats = fuse_point_clouds_with_transforms(
        clean_pts, clean_int, final_T, fusion_voxel_m=float(fusion_voxel_m)
    )

    non_anchor = [aligned_stats[i] for i in range(k) if i != ref_idx]
    mean_rmse = float(np.mean([v["inlier_rmse_mm"] for v in non_anchor])) if non_anchor else 0.0
    min_fit_obs = float(min(v["fitness"] for v in non_anchor)) if non_anchor else 1.0
    report = {
        "ref_scan_id": ids[ref_idx],
        "source_scans": ids,
        "source_count": k,
        "input_points_total": fuse_stats["input_points_total"],
        "fused_points": fuse_stats["fused_points"],
        "fusion_voxel_mm": fuse_stats["fusion_voxel_mm"],
        "min_fitness": round(min_fit_obs, 4),
        "mean_rmse_mm": round(mean_rmse, 3),
        "native_backend": fuse_stats["native_backend"],
        "elapsed_s": round(time.monotonic() - t0, 3),
        "views": [aligned_stats[i] for i in range(k)],
    }
    return fused_xyz, fused_int, report
