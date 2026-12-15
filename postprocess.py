"""Point cloud post-processing: C++-accelerated outlier filtering, smoothing, RANSAC plane fitting, and 3D circle fitting."""
from __future__ import annotations

import ctypes as ct
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from reconstruct import voxel_downsample, z_to_turbo_rgb


def _use_native_post_backend() -> bool:
    backend = os.environ.get("STEREO_RECON_BACKEND", "").strip().lower()
    if backend == "python":
        return False
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so")
    return os.path.isfile(lib_path)


@lru_cache(maxsize=1)
def _load_post_library():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so")
    lib = ct.CDLL(lib_path)
    lib.stereo_pc_filter_ror.argtypes = [
        ct.POINTER(ct.c_float), ct.c_int32, ct.c_float, ct.c_int32, ct.c_int32, ct.POINTER(ct.c_uint8),
    ]
    lib.stereo_pc_filter_ror.restype = ct.c_int32
    lib.stereo_pc_filter_sor.argtypes = [
        ct.POINTER(ct.c_float), ct.c_int32, ct.c_int32, ct.c_float, ct.c_int32, ct.POINTER(ct.c_uint8),
    ]
    lib.stereo_pc_filter_sor.restype = ct.c_int32
    lib.stereo_pc_smooth_bilateral.argtypes = [
        ct.POINTER(ct.c_float), ct.c_int32, ct.c_float, ct.c_float, ct.c_float, ct.c_int32, ct.POINTER(ct.c_float),
    ]
    lib.stereo_pc_smooth_bilateral.restype = ct.c_int32
    return lib


def _python_ror_mask(pts: np.ndarray, radius_m: float, min_neighbors: int) -> np.ndarray:
    """Pure-NumPy spatial-cell fallback for Radius Outlier Removal."""
    n = len(pts)
    if n == 0 or min_neighbors <= 0:
        return np.ones(n, dtype=bool)
    cell = max(1e-4, float(radius_m))
    coords = np.floor(pts / cell).astype(np.int64)
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    for i, c in enumerate(coords):
        key = (int(c[0]), int(c[1]), int(c[2]))
        buckets.setdefault(key, []).append(i)
    r2 = float(radius_m) ** 2
    keep = np.zeros(n, dtype=bool)
    for key, idxs in buckets.items():
        kx, ky, kz = key
        cand: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = buckets.get((kx + dx, ky + dy, kz + dz))
                    if nb:
                        cand.extend(nb)
        if len(cand) - 1 < min_neighbors:
            continue
        sub = pts[cand]
        cur = pts[idxs]
        d2 = np.sum((cur[:, None, :] - sub[None, :, :]) ** 2, axis=2)
        counts = np.sum(d2 <= r2, axis=1) - 1
        keep[idxs] = counts >= min_neighbors
    return keep


def _python_sor_mask(pts: np.ndarray, k_neighbors: int, std_ratio: float) -> np.ndarray:
    """Pure-NumPy fallback for Statistical Outlier Removal (exact kNN mean + std filter)."""
    n = len(pts)
    if n <= 1:
        return np.ones(n, dtype=bool)
    k = min(max(1, int(k_neighbors)), n - 1)
    mean_d = np.empty(n, dtype=np.float64)
    # Chunked distance computation keeps memory bounded cleanly in fallback path
    chunk = 512
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        d2 = np.sum((pts[start:end, None, :] - pts[None, :, :]) ** 2, axis=2)
        for row_i in range(end - start):
            d2[row_i, start + row_i] = np.inf
        part = np.partition(d2, k - 1, axis=1)[:, :k]
        mean_d[start:end] = np.sqrt(np.maximum(0.0, part)).mean(axis=1)
    mu = float(mean_d.mean())
    sigma = float(mean_d.std())
    return mean_d <= (mu + float(std_ratio) * sigma)


def filter_outliers(
    points: np.ndarray,
    intensities: np.ndarray,
    *,
    method: str = "ror",
    radius_m: float = 0.015,
    min_neighbors: int = 5,
    k_neighbors: int = 8,
    std_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Remove sparse/isolated outlier points via ROR or SOR; returns (pts, intens, removed_count)."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    inten = np.ascontiguousarray(intensities, dtype=np.float32)
    n = int(len(pts))
    m = str(method or "none").strip().lower()
    if n == 0 or m == "none":
        return pts, inten, 0

    keep_mask: Optional[np.ndarray] = None
    if _use_native_post_backend():
        try:
            lib = _load_post_library()
            nw = min(8, max(1, os.cpu_count() or 4))
            mask_u8 = np.empty(n, dtype=np.uint8)
            if m == "ror":
                rc = lib.stereo_pc_filter_ror(
                    pts.ctypes.data_as(ct.POINTER(ct.c_float)),
                    n, float(radius_m), int(min_neighbors), nw,
                    mask_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                )
            elif m == "sor":
                rc = lib.stereo_pc_filter_sor(
                    pts.ctypes.data_as(ct.POINTER(ct.c_float)),
                    n, int(k_neighbors), float(std_ratio), nw,
                    mask_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                )
            else:
                raise ValueError(f"未知的离群点滤波方法: {method}")
            if rc == 0:
                keep_mask = mask_u8.astype(bool)
        except ValueError:
            raise
        except Exception:
            keep_mask = None

    if keep_mask is None:
        if m == "ror":
            keep_mask = _python_ror_mask(pts, float(radius_m), int(min_neighbors))
        elif m == "sor":
            keep_mask = _python_sor_mask(pts, int(k_neighbors), float(std_ratio))
        else:
            raise ValueError(f"未知的离群点滤波方法: {method}")

    kept_pts = pts[keep_mask]
    kept_int = inten[keep_mask]
    return kept_pts, kept_int, int(n - len(kept_pts))


def smooth_cloud_bilateral(
    points: np.ndarray,
    *,
    radius_m: float = 0.006,
    sigma_spatial_m: Optional[float] = None,
    sigma_z_m: Optional[float] = None,
) -> np.ndarray:
    """Edge-preserving bilateral Gaussian smoothing on 3D points."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    n = int(len(pts))
    if n == 0 or radius_m <= 0:
        return pts
    ss = float(sigma_spatial_m) if sigma_spatial_m is not None else float(radius_m) * 0.5
    sz = float(sigma_z_m) if sigma_z_m is not None else float(radius_m) * 0.85

    if _use_native_post_backend():
        try:
            lib = _load_post_library()
            out = np.empty_like(pts)
            nw = min(8, max(1, os.cpu_count() or 4))
            rc = lib.stereo_pc_smooth_bilateral(
                pts.ctypes.data_as(ct.POINTER(ct.c_float)),
                n, float(radius_m), float(ss), float(sz), nw,
                out.ctypes.data_as(ct.POINTER(ct.c_float)),
            )
            if rc == 0:
                return out
        except Exception:
            pass

    # Pure-NumPy spatial-cell fallback
    cell = max(1e-4, float(radius_m))
    coords = np.floor(pts / cell).astype(np.int64)
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    for i, c in enumerate(coords):
        buckets.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(i)
    r2 = float(radius_m) ** 2
    inv_2ss2 = 0.5 / max(1e-10, ss * ss)
    inv_2sz2 = 0.5 / max(1e-10, sz * sz)
    out = np.empty_like(pts)
    for key, idxs in buckets.items():
        kx, ky, kz = key
        cand: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = buckets.get((kx + dx, ky + dy, kz + dz))
                    if nb:
                        cand.extend(nb)
        sub = pts[cand]
        cur = pts[idxs]
        diff = sub[None, :, :] - cur[:, None, :]
        d2 = np.sum(diff ** 2, axis=2)
        dz2 = diff[:, :, 2] ** 2
        w = np.where(d2 <= r2, np.exp(-(d2 * inv_2ss2 + dz2 * inv_2sz2)), 0.0)
        wsum = np.maximum(1e-9, w.sum(axis=1, keepdims=True))
        out[idxs] = ((w[:, :, None] * sub[None, :, :]).sum(axis=1) / wsum).astype(np.float32)
    return out


def _fit_plane_svd(pts: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Least-squares plane via SVD; returns (unit_normal_toward_camera, d, centroid)."""
    centroid = pts.mean(axis=0, dtype=np.float64)
    centered = pts.astype(np.float64) - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1]
    norm = float(np.linalg.norm(n))
    n = n / (norm if norm > 1e-12 else 1.0)
    # Orient normal toward camera origin (0,0,0) so protrusions toward camera have positive height
    if float(np.linalg.norm(centroid)) > 1e-4:
        if float(np.dot(n, centroid)) > 0.0:
            n = -n
    elif n[2] > 0.0:
        n = -n
    d = -float(np.dot(n, centroid))
    return n, d, centroid


def plane_signed_distances(points: np.ndarray, plane: Dict[str, Any]) -> np.ndarray:
    """Compute signed distance (meters, + toward camera side) of each point to `plane`."""
    n = np.asarray(plane["normal"], dtype=np.float64)
    d = float(plane["d"])
    return points.astype(np.float64) @ n + d


def fit_plane_ransac(
    points: np.ndarray,
    *,
    dist_thresh_m: float = 0.003,
    max_iters: int = 300,
    seed_point: Optional[Tuple[float, float, float]] = None,
    seed_radius_m: float = 0.15,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Fit dominant or local-seed plane using batched vectorized RANSAC + 2-pass SVD refinement."""
    pts = np.asarray(points, dtype=np.float32)
    n_tot = int(len(pts))
    if n_tot < 3:
        raise ValueError("点云数量不足 3 个，无法拟合平面")
    thresh = max(1e-4, float(dist_thresh_m))

    if seed_point is not None:
        sp = np.asarray(seed_point, dtype=np.float32)
        d_seed = np.linalg.norm(pts - sp[None, :], axis=1)
        cand_pool = pts[d_seed <= max(0.01, float(seed_radius_m))]
        if len(cand_pool) < 12:
            raise ValueError(f"拾取点附近 {seed_radius_m*1000:.0f} mm 范围内点数不足（{len(cand_pool)} 个），请放大搜索半径或换一处表面")
    else:
        cand_pool = pts

    # Subsample pool for fast hypothesis generation + scoring
    max_sample = 8192
    if len(cand_pool) > max_sample:
        step = max(1, len(cand_pool) // max_sample)
        eval_pts = cand_pool[::step][:max_sample].astype(np.float64)
    else:
        eval_pts = cand_pool.astype(np.float64)

    rng = np.random.default_rng(int(rng_seed))
    m = len(eval_pts)
    n_iters = max(24, int(max_iters))
    batch = 64
    top_candidates: List[Tuple[int, float, np.ndarray, float]] = []

    for start in range(0, n_iters, batch):
        cur_b = min(batch, n_iters - start)
        idx3 = rng.integers(0, m, size=(cur_b, 3))
        p0 = eval_pts[idx3[:, 0]]
        p1 = eval_pts[idx3[:, 1]]
        p2 = eval_pts[idx3[:, 2]]
        normals = np.cross(p1 - p0, p2 - p0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        if not np.any(valid):
            continue
        normals = normals[valid] / norms[valid]
        ds = -np.sum(normals * p0[valid], axis=1, keepdims=True)
        dists = np.abs(normals @ eval_pts.T + ds)
        inliers_b = dists <= thresh
        counts = inliers_b.sum(axis=1)
        best_local = int(np.argmax(counts))
        c_best = int(counts[best_local])
        inl_d = dists[best_local][inliers_b[best_local]]
        sse = float(np.sum(inl_d ** 2)) if len(inl_d) > 0 else 1e9
        top_candidates.append((c_best, -sse, normals[best_local], float(ds[best_local, 0])))

    if not top_candidates:
        raise ValueError("点云共线或退化，未能拟合有效平面")

    # Verify top batch winners on the full candidate pool
    top_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_n: Optional[np.ndarray] = None
    best_d = 0.0
    best_cnt = -1
    best_sse = 1e18
    pool64 = cand_pool.astype(np.float64)
    for _, _, cn, cd in top_candidates[:6]:
        dist_all = np.abs(pool64 @ cn + cd)
        inl = dist_all <= thresh
        cnt = int(np.sum(inl))
        sse = float(np.sum(dist_all[inl] ** 2)) if cnt > 0 else 1e18
        if cnt > best_cnt or (cnt == best_cnt and sse < best_sse):
            best_cnt = cnt
            best_sse = sse
            best_n, best_d = cn, cd

    assert best_n is not None
    # Two-pass SVD refinement on all points (global if no seed, or seed neighborhood for local plane)
    ref_pts = cand_pool if seed_point is not None else pts
    ref64 = ref_pts.astype(np.float64)
    n_cur, d_cur = best_n, best_d
    centroid = ref64.mean(axis=0)
    for _ in range(2):
        inl_mask = np.abs(ref64 @ n_cur + d_cur) <= thresh
        if int(np.sum(inl_mask)) < 3:
            break
        n_cur, d_cur, centroid = _fit_plane_svd(ref_pts[inl_mask])

    all_signed = pts.astype(np.float64) @ n_cur + d_cur
    inlier_mask = np.abs(all_signed) <= thresh
    if seed_point is not None:
        # Local plane metrics summarize local region inliers; global inlier count also tracked
        eval_mask = np.abs(ref64 @ n_cur + d_cur) <= thresh
        eval_pts_in = ref_pts[eval_mask]
        eval_signed = (ref64[eval_mask] @ n_cur + d_cur) if len(eval_pts_in) > 0 else np.zeros(1)
    else:
        eval_pts_in = pts[inlier_mask]
        eval_signed = all_signed[inlier_mask] if len(eval_pts_in) > 0 else np.zeros(1)

    inlier_cnt = int(len(eval_pts_in))
    abs_err = np.abs(eval_signed)
    rmse_mm = float(np.sqrt(np.mean(eval_signed ** 2)) * 1000.0) if inlier_cnt > 0 else 0.0
    mean_abs_mm = float(np.mean(abs_err) * 1000.0) if inlier_cnt > 0 else 0.0
    p95_abs_mm = float(np.percentile(abs_err, 95) * 1000.0) if inlier_cnt > 0 else 0.0
    pv_mm = float((eval_signed.max() - eval_signed.min()) * 1000.0) if inlier_cnt > 0 else 0.0
    pv_robust_mm = (
        float((np.percentile(eval_signed, 98) - np.percentile(eval_signed, 2)) * 1000.0)
        if inlier_cnt >= 20
        else pv_mm
    )

    # Orthonormal tangent frame (u, v) on plane for quad visualization
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref_x, n_cur))) > 0.9:
        ref_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = ref_x - float(np.dot(ref_x, n_cur)) * n_cur
    u_axis /= max(1e-12, float(np.linalg.norm(u_axis)))
    v_axis = np.cross(n_cur, u_axis)
    v_axis /= max(1e-12, float(np.linalg.norm(v_axis)))

    rel = (eval_pts_in.astype(np.float64) - centroid) if inlier_cnt >= 3 else (ref64 - centroid)
    u_coord = rel @ u_axis
    v_coord = rel @ v_axis
    u_lo, u_hi = float(np.percentile(u_coord, 1)), float(np.percentile(u_coord, 99))
    v_lo, v_hi = float(np.percentile(v_coord, 1)), float(np.percentile(v_coord, 99))
    pad_u = max(0.02, 0.05 * (u_hi - u_lo))
    pad_v = max(0.02, 0.05 * (v_hi - v_lo))
    u_lo -= pad_u
    u_hi += pad_u
    v_lo -= pad_v
    v_hi += pad_v
    quad_corners = [
        [round(float(v), 5) for v in (centroid + u_lo * u_axis + v_lo * v_axis)],
        [round(float(v), 5) for v in (centroid + u_hi * u_axis + v_lo * v_axis)],
        [round(float(v), 5) for v in (centroid + u_hi * u_axis + v_hi * v_axis)],
        [round(float(v), 5) for v in (centroid + u_lo * u_axis + v_hi * v_axis)],
    ]

    tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(-n_cur[2]))))))
    eq_str = f"{n_cur[0]:+.4f}x {n_cur[1]:+.4f}y {n_cur[2]:+.4f}z {d_cur:+.4f} = 0"
    return {
        "normal": [round(float(v), 6) for v in n_cur],
        "d": round(float(d_cur), 6),
        "equation": eq_str,
        "centroid": [round(float(v), 5) for v in centroid],
        "quad_corners": quad_corners,
        "tilt_deg": round(tilt_deg, 2),
        "dist_thresh_mm": round(thresh * 1000.0, 2),
        "inlier_count": inlier_cnt,
        "global_inlier_count": int(np.sum(inlier_mask)),
        "total_count": n_tot,
        "inlier_ratio_pct": round(100.0 * inlier_cnt / max(1, len(ref_pts)), 1),
        "rmse_mm": round(rmse_mm, 3),
        "mean_abs_mm": round(mean_abs_mm, 3),
        "p95_abs_mm": round(p95_abs_mm, 3),
        "flatness_pv_mm": round(pv_mm, 3),
        "flatness_robust_pv_mm": round(pv_robust_mm, 3),
        "seeded": seed_point is not None,
    }


def compute_plane_deviation_colors(
    points: np.ndarray,
    plane: Dict[str, Any],
    *,
    max_dev_mm: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Color points by signed plane deviation (blue=recessed, green=on-plane, red=protruding)."""
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8), 0.0
    signed_mm = plane_signed_distances(points, plane) * 1000.0
    if max_dev_mm > 0:
        span = float(max_dev_mm)
    else:
        span = float(np.percentile(np.abs(signed_mm), 98))
        span = max(2.0, span)
    rgb = z_to_turbo_rgb(signed_mm, -span, span)
    return rgb, round(span, 2)


def rodrigues_align_rotation(n_src: np.ndarray, n_dst: np.ndarray) -> np.ndarray:
    """Compute 3x3 rotation matrix R aligning unit vector `n_src` onto `n_dst`."""
    a = np.asarray(n_src, dtype=np.float64)
    b = np.asarray(n_dst, dtype=np.float64)
    a /= max(1e-12, float(np.linalg.norm(a)))
    b /= max(1e-12, float(np.linalg.norm(b)))
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree flip about an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(1e-12, float(np.linalg.norm(axis)))
        K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        return np.eye(3) + 2.0 * (K @ K)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def fit_circle_3d(picked_points: np.ndarray, *, ring_segments: int = 48) -> Dict[str, Any]:
    """Fit a 3D circle to >= 3 points via plane SVD + 2D algebraic circle fit."""
    pts = np.asarray(picked_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        raise ValueError("至少需要 3 个 3D 点才能拟合空间圆")

    normal, _, centroid = _fit_plane_svd(pts.astype(np.float32))
    # Build orthonormal 2D basis in the circle plane
    e0 = pts[1] - pts[0]
    e0 = e0 - float(np.dot(e0, normal)) * normal
    n0 = float(np.linalg.norm(e0))
    if n0 < 1e-8:
        raise ValueError("所选点过于接近或重合，无法拟合空间圆")
    u_axis = e0 / n0
    v_axis = np.cross(normal, u_axis)
    v_axis /= max(1e-12, float(np.linalg.norm(v_axis)))

    rel = pts - centroid
    us = rel @ u_axis
    vs = rel @ v_axis
    A = np.column_stack([2.0 * us, 2.0 * vs, np.ones(len(pts), dtype=np.float64)])
    b = us * us + vs * vs
    if len(pts) == 3 and abs(float(np.linalg.det(A))) < 1e-10:
        raise ValueError("所选三点共线，无法拟合空间圆")

    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise ValueError("所选点共线或退化，无法拟合空间圆")
    uc, vc, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = uc * uc + vc * vc + c0
    if r2 <= 1e-12:
        raise ValueError("圆拟合半径无效")
    radius_m = math.sqrt(r2)
    center = centroid + uc * u_axis + vc * v_axis

    # Radial + planar residual RMSE in mm
    radii = np.sqrt((us - uc) ** 2 + (vs - vc) ** 2)
    plane_res = np.abs(rel @ normal)
    err_3d = np.sqrt((radii - radius_m) ** 2 + plane_res ** 2)
    rmse_mm = float(np.sqrt(np.mean(err_3d ** 2)) * 1000.0)

    angles = np.linspace(0.0, 2.0 * math.pi, max(16, int(ring_segments)), endpoint=False)
    ring_pts = [
        [round(float(val), 5) for val in (center + radius_m * (math.cos(a) * u_axis + math.sin(a) * v_axis))]
        for a in angles
    ]
    return {
        "center": [round(float(v), 5) for v in center],
        "normal": [round(float(v), 6) for v in normal],
        "radius_mm": round(radius_m * 1000.0, 3),
        "diameter_mm": round(radius_m * 2000.0, 3),
        "rmse_mm": round(rmse_mm, 3),
        "ring_points": ring_pts,
    }


@dataclass
class PostProcessConfig:
    """Parameters for destructive/reversible post-processing pipeline on a point cloud."""

    outlier_method: str = "none"  # none | ror | sor
    ror_radius_mm: float = 15.0
    ror_min_neighbors: int = 5
    sor_k: int = 8
    sor_std_ratio: float = 2.0
    smooth_enabled: bool = False
    smooth_radius_mm: float = 6.0
    plane_action: str = "none"  # none | keep_above | remove_plane | align_z_plane | align_y_up
    plane_dist_thresh_mm: float = 3.0
    plane_keep_offset_mm: float = 2.0
    voxel_size_mm: float = 0.0

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PostProcessConfig":
        return cls(
            outlier_method=str(raw.get("outlier_method", "none")).strip().lower(),
            ror_radius_mm=float(raw.get("ror_radius_mm", 15.0)),
            ror_min_neighbors=int(raw.get("ror_min_neighbors", 5)),
            sor_k=int(raw.get("sor_k", 8)),
            sor_std_ratio=float(raw.get("sor_std_ratio", 2.0)),
            smooth_enabled=bool(raw.get("smooth_enabled", False)),
            smooth_radius_mm=float(raw.get("smooth_radius_mm", 6.0)),
            plane_action=str(raw.get("plane_action", "none")).strip().lower(),
            plane_dist_thresh_mm=float(raw.get("plane_dist_thresh_mm", 3.0)),
            plane_keep_offset_mm=float(raw.get("plane_keep_offset_mm", 2.0)),
            voxel_size_mm=float(raw.get("voxel_size_mm", 0.0)),
        )


def apply_postprocess(
    points: np.ndarray,
    intensities: np.ndarray,
    cfg: PostProcessConfig,
    *,
    plane: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run filtering, smoothing, plane segmentation/alignment, and voxel downsampling."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    inten = np.ascontiguousarray(intensities, dtype=np.float32)
    initial_count = int(len(pts))
    if initial_count == 0:
        return pts, inten, {"initial_points": 0, "final_points": 0, "outliers_removed": 0, "config": asdict(cfg)}

    outliers_removed = 0
    if cfg.outlier_method in ("ror", "sor"):
        pts, inten, outliers_removed = filter_outliers(
            pts,
            inten,
            method=cfg.outlier_method,
            radius_m=max(0.001, cfg.ror_radius_mm / 1000.0),
            min_neighbors=max(1, cfg.ror_min_neighbors),
            k_neighbors=max(2, cfg.sor_k),
            std_ratio=max(0.2, cfg.sor_std_ratio),
        )

    if cfg.smooth_enabled and len(pts) > 0:
        pts = smooth_cloud_bilateral(pts, radius_m=max(0.001, cfg.smooth_radius_mm / 1000.0))

    fitted_plane: Optional[Dict[str, Any]] = plane
    plane_removed = 0
    if cfg.plane_action != "none" and len(pts) >= 3:
        if fitted_plane is None:
            fitted_plane = fit_plane_ransac(pts, dist_thresh_m=max(0.0005, cfg.plane_dist_thresh_mm / 1000.0))
        signed = plane_signed_distances(pts, fitted_plane)
        if cfg.plane_action == "keep_above":
            keep = signed > (cfg.plane_keep_offset_mm / 1000.0)
            plane_removed = int(len(pts) - np.sum(keep))
            pts, inten = pts[keep], inten[keep]
        elif cfg.plane_action == "remove_plane":
            keep = np.abs(signed) > max(0.0005, cfg.plane_dist_thresh_mm / 1000.0)
            plane_removed = int(len(pts) - np.sum(keep))
            pts, inten = pts[keep], inten[keep]
        elif cfg.plane_action in ("align_z_plane", "align_y_up"):
            n_src = np.asarray(fitted_plane["normal"], dtype=np.float64)
            cen = np.asarray(fitted_plane["centroid"], dtype=np.float64)
            target = np.array([0.0, 0.0, -1.0]) if cfg.plane_action == "align_z_plane" else np.array([0.0, 1.0, 0.0])
            rot = rodrigues_align_rotation(n_src, target)
            pts = ((pts.astype(np.float64) - cen) @ rot.T + cen).astype(np.float32)
        else:
            raise ValueError(f"未知的平面后处理动作: {cfg.plane_action}")

    voxel_before = int(len(pts))
    if cfg.voxel_size_mm > 0 and len(pts) > 0:
        pts, inten = voxel_downsample(pts, inten, cfg.voxel_size_mm / 1000.0)

    report = {
        "initial_points": initial_count,
        "outliers_removed": outliers_removed,
        "plane_removed": plane_removed,
        "voxel_before": voxel_before,
        "final_points": int(len(pts)),
        "plane": fitted_plane,
        "config": asdict(cfg),
    }
    return pts, inten, report
def _plane_tangent_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed (u, v, normal) frame with v roughly aligned to +Y and normal toward -Z."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(1e-12, float(np.linalg.norm(n)))
    if n[2] > 0:
        n = -n
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref_x, n))) > 0.9:
        ref_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_ax = ref_x - float(np.dot(ref_x, n)) * n
    u_ax /= max(1e-12, float(np.linalg.norm(u_ax)))
    v_ax = np.cross(n, u_ax)
    if v_ax[1] < 0:
        v_ax = -v_ax
    v_ax /= max(1e-12, float(np.linalg.norm(v_ax)))
    return u_ax, v_ax, n


def _fit_circle_2d_irls(
    pts_2d: np.ndarray,
    cx0: float,
    cy0: float,
    r0: float,
    *,
    iters: int = 25,
    huber_delta: float = 1.5,
) -> Tuple[float, float, float, float]:
    """Huber-IRLS geometric circle fit returning (cx, cy, radius, radial_rmse)."""
    cx, cy, r = float(cx0), float(cy0), float(r0)
    for _ in range(iters):
        dx = cx - pts_2d[:, 0]
        dy = cy - pts_2d[:, 1]
        d = np.maximum(np.hypot(dx, dy), 1e-6)
        res = d - r
        w = np.where(np.abs(res) <= huber_delta, 1.0, huber_delta / np.abs(res))
        J = np.column_stack([dx / d, dy / d, -np.ones_like(d)])
        JW = J * w[:, None]
        H = JW.T @ J + 1e-6 * np.eye(3)
        try:
            step = np.linalg.solve(H, -(JW.T @ res))
        except np.linalg.LinAlgError:
            break
        cx += float(step[0])
        cy += float(step[1])
        r = max(1.0, r + float(step[2]))
        if float(np.linalg.norm(step)) < 1e-5:
            break
    radial_res = np.hypot(pts_2d[:, 0] - cx, pts_2d[:, 1] - cy) - r
    return cx, cy, r, float(np.sqrt(np.mean(radial_res ** 2)))


def _detect_holes_on_plane(
    points: np.ndarray,
    plane: Dict[str, Any],
    *,
    dist_thresh_m: float = 0.005,
    min_diam_mm: float = 14.0,
    max_diam_mm: float = 80.0,
    max_holes_out: int = 80,
) -> Optional[Dict[str, Any]]:
    """Project planar inliers to 2D mm, detect interior circular voids, and fit Huber-IRLS circles."""
    import cv2

    pts = np.asarray(points, dtype=np.float64)
    n_in = np.asarray(plane["normal"], dtype=np.float64)
    cen_in = np.asarray(plane["centroid"], dtype=np.float64)
    signed = (pts - cen_in) @ n_in
    # Also compute signed via plane d if available for exact alignment
    if "d" in plane:
        signed = pts @ n_in + float(plane["d"])
    in_mask = np.abs(signed) <= dist_thresh_m
    in_pts = pts[in_mask]
    if len(in_pts) < 200:
        return None

    # Refine plane using SVD on inliers for lowest normal tilt error
    n_ref, d_ref, cen = _fit_plane_svd(in_pts.astype(np.float32))
    signed_ref = in_pts @ n_ref + d_ref
    in_mask2 = np.abs(signed_ref) <= dist_thresh_m
    in_pts = in_pts[in_mask2]
    if len(in_pts) < 200:
        return None
    plane_rmse_mm = float(np.sqrt(np.mean((in_pts @ n_ref + d_ref) ** 2)) * 1000.0)

    u_ax, v_ax, n_unit = _plane_tangent_basis(n_ref)
    rel_mm = (in_pts - cen) * 1000.0
    u_mm = rel_mm @ u_ax
    v_mm = rel_mm @ v_ax

    # Robust 0.5..99.5% bounds avoid distant outlier fragments inflating the raster grid
    u_lo, u_hi = float(np.percentile(u_mm, 0.2)), float(np.percentile(u_mm, 99.8))
    v_lo, v_hi = float(np.percentile(v_mm, 0.2)), float(np.percentile(v_mm, 99.8))
    u_span, v_span = u_hi - u_lo, v_hi - v_lo
    if u_span < 35.0 or v_span < 35.0:
        return None

    # Keep raster at 1 mm/px up to 2400 mm; scale down cleanly for giant walls
    res_mm = max(1.0, max(u_span, v_span) / 2200.0)
    pad_px = 16
    x0 = u_lo - pad_px * res_mm
    y0 = v_lo - pad_px * res_mm
    W = int(math.ceil(u_span / res_mm)) + 2 * pad_px
    H = int(math.ceil(v_span / res_mm)) + 2 * pad_px
    if W < 30 or H < 30:
        return None

    # Estimate horizontal scan-stripe pitch cleanly on a thin mid-v slice (collapse intra-stripe jitter)
    v_mid = float(np.median(v_mm))
    band = np.sort(u_mm[np.abs(v_mm - v_mid) < 7.0])
    if len(band) < 12:
        band = np.sort(u_mm[np.abs(v_mm - v_mid) < 20.0])
    stripe_dx = 5.5
    if len(band) >= 10:
        splits_b = np.where(np.diff(band) > 2.2)[0] + 1
        stripe_centers = np.array([float(g.mean()) for g in np.split(band, splits_b) if len(g) > 0])
        if len(stripe_centers) >= 4:
            cdiffs = np.diff(stripe_centers)
            stripe_dx = float(np.clip(np.median(cdiffs), 1.5, 25.0))

    in_box = (u_mm >= u_lo - 2) & (u_mm <= u_hi + 2) & (v_mm >= v_lo - 2) & (v_mm <= v_hi + 2)
    ub, vb = u_mm[in_box], v_mm[in_box]
    ix = np.clip(np.round((ub - x0) / res_mm).astype(np.int32), 0, W - 1)
    iy = np.clip(np.round((vb - y0) / res_mm).astype(np.int32), 0, H - 1)

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[iy, ix] = 255
    # Estimate typical vertical step along stripes (1.8 mm for 1x1 vs 3.5 mm for 2x2 binning)
    stripe_dy = 1.8
    u_mid = float(np.median(u_mm))
    vband = np.sort(v_mm[np.abs(u_mm - u_mid) < max(8.0, stripe_dx * 1.5)])
    if len(vband) >= 15:
        vd = np.diff(vband)
        vd = vd[(vd >= 1.2) & (vd <= 6.0)]
        if len(vd) >= 5:
            stripe_dy = float(np.clip(np.median(vd), 1.4, 5.5))
    eff_min_diam = max(float(min_diam_mm), 2.3 * stripe_dx, 5.2 * stripe_dy)
    # Kernel width must exceed ~2.2x stripe_dx to bridge normal scan lines while leaving >= 2.3x holes open
    kx = max(7, min(int(round(stripe_dx * 2.3 / res_mm)) | 1, 25))
    ky = max(5, min(11, int(round(max(4.5, stripe_dx * 1.2) / res_mm))) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)))

    # Clear border-connected empty background (only interior voids can be holes!)
    ff = closed.copy()
    flood_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
    for bx in range(W):
        if ff[0, bx] == 0:
            cv2.floodFill(ff, flood_mask, (bx, 0), 128)
        if ff[H - 1, bx] == 0:
            cv2.floodFill(ff, flood_mask, (bx, H - 1), 128)
    for by in range(H):
        if ff[by, 0] == 0:
            cv2.floodFill(ff, flood_mask, (0, by), 128)
        if ff[by, W - 1] == 0:
            cv2.floodFill(ff, flood_mask, (W - 1, by), 128)
    interior_voids = np.where(ff == 0, np.uint8(255), np.uint8(0))
    if int(np.count_nonzero(interior_voids)) == 0:
        return None

    dist = cv2.distanceTransform(interior_voids, cv2.DIST_L2, 5) * res_mm
    min_r = 0.40 * eff_min_diam
    max_r = 0.55 * max_diam_mm
    nms_k = max(9, int(round(min_diam_mm * 0.9 / res_mm)) | 1)
    dil = cv2.dilate(dist, np.ones((nms_k, nms_k), dtype=np.uint8))
    cand_yx = np.argwhere((dist == dil) & (dist >= min_r) & (dist <= max_r))
    if len(cand_yx) == 0:
        return None

    # Sort descending by EDT radius and greedily suppress centers closer than min_diam_mm * 1.15
    order_p = np.argsort(-dist[cand_yx[:, 0], cand_yx[:, 1]])
    min_sep = max(12.0, min_diam_mm * 1.15)
    peaks: List[Tuple[float, float, float]] = []
    for idx in order_p:
        py, px = int(cand_yx[idx, 0]), int(cand_yx[idx, 1])
        cx0 = x0 + px * res_mm
        cy0 = y0 + py * res_mm
        if any(math.hypot(cx0 - ex, cy0 - ey) < min_sep for ex, ey, _ in peaks):
            continue
        peaks.append((cx0, cy0, float(dist[py, px])))

    raw_holes: List[Dict[str, Any]] = []
    for cx0, cy0, r0 in peaks:
        search_r = max(24.0, r0 + 18.0)
        m = (np.abs(ub - cx0) <= search_r) & (np.abs(vb - cy0) <= search_r)
        lu, lv = ub[m], vb[m]
        if len(lu) < 16:
            continue
        du, dv = lu - cx0, lv - cy0
        rr = np.hypot(du, dv)
        # Verify solid metal enclosure in at least 6 of 8 angular sectors around the void
        ang = np.arctan2(dv, du)
        sec_cov = 0
        for k in range(8):
            a0 = -math.pi + k * (math.pi / 4.0)
            a1 = a0 + (math.pi / 4.0)
            if int(np.count_nonzero((ang >= a0) & (ang < a1) & (rr >= 0.7 * r0) & (rr <= r0 + 18.0))) >= 2:
                sec_cov += 1
        if sec_cov < 6:
            continue

        # 1) Laser stripe chord boundaries (minimal phase bias along stripe direction)
        s_ord = np.argsort(lu)
        su, sv = lu[s_ord], lv[s_ord]
        splits = np.where(np.diff(su) > max(2.2, 0.45 * stripe_dx))[0] + 1
        stripes = np.split(np.column_stack([su, sv]), splits)
        chord_pts_list: List[np.ndarray] = []
        max_half_u = min(0.60 * max_diam_mm, max(18.0, 1.35 * r0))
        for st in stripes:
            if len(st) < 4 or abs(float(np.median(st[:, 0])) - cx0) > max_half_u:
                continue
            ab = st[st[:, 1] < cy0]
            bl = st[st[:, 1] > cy0]
            if len(ab) > 0 and len(bl) > 0:
                p_top = ab[int(np.argmax(ab[:, 1]))]
                p_bot = bl[int(np.argmin(bl[:, 1]))]
                gap = float(p_bot[1] - p_top[1])
                if 0.65 * min_diam_mm <= gap <= 1.25 * max_diam_mm:
                    chord_pts_list.append(p_top)
                    chord_pts_list.append(p_bot)

        # 2) Angular 20-sector innermost points (fallback for uniform / fused clouds)
        sec_pts_list: List[List[float]] = []
        for k in range(20):
            a0 = -math.pi + k * (2.0 * math.pi / 20.0)
            a1 = a0 + (2.0 * math.pi / 20.0)
            sm = (ang >= a0) & (ang < a1) & (rr >= 0.55 * r0) & (rr <= r0 + 8.0)
            if np.any(sm):
                idx_m = int(np.argmin(rr[sm]))
                sec_pts_list.append([float(lu[sm][idx_m]), float(lv[sm][idx_m])])

        use_chord = len(chord_pts_list) >= 6
        fit_pts = np.asarray(chord_pts_list if use_chord else sec_pts_list, dtype=np.float64)
        if len(fit_pts) < 6:
            continue

        cx, cy, R_fit, rms_fit = _fit_circle_2d_irls(fit_pts, cx0, cy0, r0)
        diam_fit = 2.0 * R_fit
        if not (eff_min_diam <= diam_fit <= max_diam_mm) or rms_fit > 2.8:
            continue

        # Ensure fitted circle interior is genuinely empty (rejects solid blobs or sparse stripe pockets)
        r_chk = np.hypot(lu - cx, lv - cy)
        n_inside = int(np.count_nonzero(r_chk < 0.62 * R_fit))
        if n_inside > 1:
            continue
        # Reject elongated rectangles via aspect ratio of fit_pts bounding span relative to 2*R_fit
        span_u = float(fit_pts[:, 0].max() - fit_pts[:, 0].min())
        span_v = float(fit_pts[:, 1].max() - fit_pts[:, 1].min())
        if span_v < 0.65 * diam_fit or span_u < max(0.55 * diam_fit, 1.3 * stripe_dx):
            continue

        c3d = cen + (cx / 1000.0) * u_ax + (cy / 1000.0) * v_ax
        raw_holes.append({
            "cx_mm": cx,
            "cy_mm": cy,
            "center": [round(float(v), 5) for v in c3d],
            "normal": [round(float(v), 6) for v in n_unit],
            "radius_mm": round(R_fit, 2),
            "diameter_mm": round(diam_fit, 2),
            "rmse_mm": round(rms_fit, 2),
            "support_pts": int(len(fit_pts)),
            "_shifted": fit_pts - np.array([cx, cy], dtype=np.float64),
        })

    if not raw_holes:
        return None

    # Keep dominant low-RMS diameter family when >= 3 candidates exist
    diams_all = np.array([h["diameter_mm"] for h in raw_holes], dtype=np.float64)
    if len(raw_holes) >= 3:
        wts = np.array([1.0 / (0.25 + h["rmse_mm"] ** 2) for h in raw_holes], dtype=np.float64)
        best_mode = float(np.median(diams_all))
        best_w = -1.0
        for d0 in diams_all:
            tol0 = max(3.5, 0.18 * d0)
            w_sum = float(wts[np.abs(diams_all - d0) <= tol0].sum())
            if w_sum > best_w:
                best_w = w_sum
                best_mode = float(d0)
        tol = max(4.2, 0.22 * best_mode)
        kept = [h for h in raw_holes if abs(h["diameter_mm"] - best_mode) <= tol]
        if len(kept) >= 2:
            raw_holes = kept

    diams = np.array([h["diameter_mm"] for h in raw_holes], dtype=np.float64)
    shifted = np.vstack([h["_shifted"] for h in raw_holes])
    _, _, r_stack, rms_stack = _fit_circle_2d_irls(shifted, 0.0, 0.0, float(np.median(diams) / 2.0))

    # Estimate center-to-center pitch along U and V
    cxy = np.array([[h["cx_mm"], h["cy_mm"]] for h in raw_holes], dtype=np.float64)
    px_list, py_list = [], []
    if len(cxy) >= 2:
        med_d = float(np.median(diams))
        for i in range(len(cxy)):
            du_v = np.abs(cxy[:, 0] - cxy[i, 0])
            dv_v = np.abs(cxy[:, 1] - cxy[i, 1])
            same_row = du_v[(dv_v < 0.35 * med_d) & (du_v > 1.2 * med_d)]
            if len(same_row):
                px_list.append(float(same_row.min()))
            same_col = dv_v[(du_v < 0.35 * med_d) & (dv_v > 1.2 * med_d)]
            if len(same_col):
                py_list.append(float(same_col.min()))

    holes_clean = [{k: v for k, v in h.items() if not k.startswith("_")} for h in raw_holes]
    holes_clean.sort(key=lambda h: (round(h["cy_mm"] / 20.0), h["cx_mm"]))

    return {
        "found": True,
        "hole_count": len(holes_clean),
        "diameter_mean_mm": round(float(diams.mean()), 2),
        "diameter_median_mm": round(float(np.median(diams)), 2),
        "diameter_std_mm": round(float(diams.std()), 2),
        "diameter_iqr_mm": [round(float(np.quantile(diams, 0.25)), 2), round(float(np.quantile(diams, 0.75)), 2)],
        "stacked_diameter_mm": round(2.0 * r_stack, 2),
        "stacked_rms_mm": round(rms_stack, 2),
        "stacked_boundary_points": int(len(shifted)),
        "plane_rmse_mm": round(plane_rmse_mm, 2),
        "plane_inliers": int(len(in_pts)),
        "plane_center": [round(float(v), 5) for v in cen],
        "plane_normal": [round(float(v), 6) for v in n_unit],
        "plane_u_axis": [round(float(v), 6) for v in u_ax],
        "plane_v_axis": [round(float(v), 6) for v in v_ax],
        "center_z_m": round(float(cen[2]), 4),
        "grid_pitch_x_mm": round(float(np.median(px_list)), 2) if px_list else None,
        "grid_pitch_y_mm": round(float(np.median(py_list)), 2) if py_list else None,
        "holes": holes_clean[:max_holes_out],
    }


def verify_planar_holes_precision(
    points: np.ndarray,
    *,
    plane: Optional[Dict[str, Any]] = None,
    seed_point: Optional[Tuple[float, float, float]] = None,
    seed_radius_m: float = 0.65,
    dist_thresh_mm: float = 5.0,
    min_diam_mm: float = 14.0,
    max_diam_mm: float = 80.0,
    expected_diam_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Automatically locate planar circular-hole arrays (bench/target) and evaluate dimensional accuracy."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 200:
        return {"found": False, "hole_count": 0, "message": "点数不足，无法执行自动孔径精度校验"}

    thresh_m = max(0.002, float(dist_thresh_mm) / 1000.0)
    best: Optional[Dict[str, Any]] = None
    best_plane_rmse: Optional[float] = None

    if plane is not None:
        best = _detect_holes_on_plane(
            pts, plane, dist_thresh_m=thresh_m, min_diam_mm=min_diam_mm, max_diam_mm=max_diam_mm
        )
        best_plane_rmse = plane.get("rmse_mm")
    elif seed_point is not None:
        pl = fit_plane_ransac(
            pts, dist_thresh_m=thresh_m, max_iters=250, seed_point=seed_point, seed_radius_m=max(0.15, float(seed_radius_m))
        )
        best_plane_rmse = pl.get("rmse_mm")
        best = _detect_holes_on_plane(
            pts, pl, dist_thresh_m=thresh_m, min_diam_mm=min_diam_mm, max_diam_mm=max_diam_mm
        )
    else:
        # Sequential multi-plane discovery so background wall/floor don't hide a perforated workbench
        rem = pts
        for _ in range(4):
            if len(rem) < 200:
                break
            try:
                pl = fit_plane_ransac(rem, dist_thresh_m=thresh_m, max_iters=200)
            except ValueError:
                break
            if best_plane_rmse is None:
                best_plane_rmse = pl.get("rmse_mm")
            cand = _detect_holes_on_plane(
                pts, pl, dist_thresh_m=thresh_m, min_diam_mm=min_diam_mm, max_diam_mm=max_diam_mm
            )
            d_rem = np.abs(plane_signed_distances(rem, pl))
            rem = rem[d_rem > max(0.012, thresh_m * 2.5)]
            if cand is not None and cand["hole_count"] >= 2:
                # Reject sparse-wall noise pockets while scoring tight low-RMS circular hole arrays
                if cand["hole_count"] > 70 and cand["stacked_rms_mm"] > 2.0:
                    continue
                cv_d = cand["diameter_std_mm"] / max(1.0, cand["diameter_median_mm"])
                eff_cnt = min(cand["hole_count"], 50)
                rms_term = max(0.5, cand["stacked_rms_mm"]) ** 2
                score = eff_cnt / (rms_term * (0.04 + cv_d))
                if best is None or score > best.get("_score", -1.0):
                    cand["_score"] = score
                    best = cand

    if best is not None:
        best.pop("_score", None)
    if best is None or not best.get("found"):
        return {
            "found": False,
            "hole_count": 0,
            "plane_rmse_mm": best_plane_rmse,
            "message": "未在主平面检测到规则圆孔（可点击“选点拟合局部平面”后拾取孔板再点校验）",
        }

    if expected_diam_mm is not None and float(expected_diam_mm) > 0:
        exp = float(expected_diam_mm)
        err = best["stacked_diameter_mm"] - exp
        best["expected_diam_mm"] = round(exp, 2)
        best["error_mm"] = round(err, 2)
        best["abs_error_mm"] = round(abs(err), 2)
        best["rel_error_pct"] = round(abs(err) / exp * 100.0, 2)
        best["pass"] = abs(err) <= max(1.0, 0.05 * exp)
    return best
