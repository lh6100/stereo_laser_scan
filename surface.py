"""Surface super-resolution (RIMLS), oriented normal estimation, Marching Cubes mesh reconstruction, and STL/OBJ/PLY I/O."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import io
import os
import struct
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from reconstruct import use_native_recon_backend, z_to_turbo_rgb

DEFAULT_NPU_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "pu_edge4x_rk3588.rknn"
)


class _SurfacePointsResultC(ct.Structure):
    _fields_ = [
        ("xyz", ct.POINTER(ct.c_float)),
        ("normals", ct.POINTER(ct.c_float)),
        ("intensity", ct.POINTER(ct.c_float)),
        ("count", ct.c_int32),
    ]


class _SurfaceMeshResultC(ct.Structure):
    _fields_ = [
        ("vertices", ct.POINTER(ct.c_float)),
        ("normals", ct.POINTER(ct.c_float)),
        ("intensity", ct.POINTER(ct.c_float)),
        ("indices", ct.POINTER(ct.c_int32)),
        ("vertex_count", ct.c_int32),
        ("tri_count", ct.c_int32),
    ]


@lru_cache(maxsize=1)
def _load_surface_library():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so")
    lib = ct.CDLL(lib_path)

    lib.stereo_pc_estimate_normals.argtypes = [
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.c_float,
        ct.c_int32,
        ct.c_int32,
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
    ]
    lib.stereo_pc_estimate_normals.restype = ct.c_int32

    lib.stereo_pc_upsample_rimls.argtypes = [
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_int32,
        ct.c_int32,
        ct.POINTER(_SurfacePointsResultC),
    ]
    lib.stereo_pc_upsample_rimls.restype = ct.c_int32

    lib.stereo_pc_free_points.argtypes = [ct.POINTER(_SurfacePointsResultC)]
    lib.stereo_pc_free_points.restype = None

    lib.stereo_pc_reconstruct_mesh.argtypes = [
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.POINTER(_SurfaceMeshResultC),
    ]
    lib.stereo_pc_reconstruct_mesh.restype = ct.c_int32

    lib.stereo_pc_free_mesh.argtypes = [ct.POINTER(_SurfaceMeshResultC)]
    lib.stereo_pc_free_mesh.restype = None

    if hasattr(lib, "stereo_pc_npu_available"):
        lib.stereo_pc_npu_available.argtypes = [ct.c_char_p]
        lib.stereo_pc_npu_available.restype = ct.c_int32

    if hasattr(lib, "stereo_pc_upsample_npu"):
        lib.stereo_pc_upsample_npu.argtypes = [
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_float),
            ct.c_int32,
            ct.c_char_p,
            ct.c_float,
            ct.c_int32,
            ct.c_int32,
            ct.c_int32,
            ct.POINTER(_SurfacePointsResultC),
        ]
        lib.stereo_pc_upsample_npu.restype = ct.c_int32
    return lib


def _orient_normals_to_view(pts: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Fallback normal orientation facing camera origin (0,0,0) cleanly."""
    out = np.array(normals, dtype=np.float32, copy=True)
    for i in range(len(out)):
        p = pts[i]
        d = float(np.dot(out[i], -p)) if float(np.linalg.norm(p)) > 1e-4 else float(-out[i, 2])
        if d < 0.0:
            out[i] = -out[i]
    return out


def _python_estimate_normals(pts: np.ndarray, radius_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy local PCA fallback for small test clouds."""
    n = len(pts)
    if n == 0:
        return pts, np.empty((0, 3), dtype=np.float32)
    normals = np.empty((n, 3), dtype=np.float32)
    r2 = float(radius_m) ** 2
    chunk = 256
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        diff = pts[None, :, :] - pts[s:e, None, :]
        d2 = np.sum(diff ** 2, axis=2)
        for ri in range(e - s):
            mask = d2[ri] <= r2
            nb = pts[mask]
            if len(nb) < 3:
                p = pts[s + ri]
                nl = float(np.linalg.norm(p))
                normals[s + ri] = (-p / nl) if nl > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
                continue
            cen = nb.mean(axis=0, dtype=np.float64)
            _, _, vt = np.linalg.svd(nb.astype(np.float64) - cen, full_matrices=False)
            normals[s + ri] = vt[-1].astype(np.float32)
    return pts.copy(), _orient_normals_to_view(pts, normals)


def estimate_normals(
    points: np.ndarray,
    *,
    radius_m: float = 0.018,
    smooth_iters: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate consistently oriented normals and optionally apply tangent-normal denoising."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    n = int(len(pts))
    if n == 0:
        return pts, np.empty((0, 3), dtype=np.float32)
    rad = max(0.002, float(radius_m))
    iters = max(0, min(6, int(smooth_iters)))

    if use_native_recon_backend():
        try:
            lib = _load_surface_library()
            out_xyz = np.empty_like(pts)
            out_nrm = np.empty_like(pts)
            nw = min(8, max(1, os.cpu_count() or 4))
            rc = lib.stereo_pc_estimate_normals(
                pts.ctypes.data_as(ct.POINTER(ct.c_float)),
                n,
                float(rad),
                int(iters),
                nw,
                out_xyz.ctypes.data_as(ct.POINTER(ct.c_float)),
                out_nrm.ctypes.data_as(ct.POINTER(ct.c_float)),
            )
            if rc == 0:
                return out_xyz, out_nrm
        except Exception:
            pass

    return _python_estimate_normals(pts, rad)


def _python_upsample_rimls(
    pts: np.ndarray,
    normals: np.ndarray,
    intensities: np.ndarray,
    target_spacing_m: float,
    support_radius_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy chord-bridge fallback for unit tests when C++ backend is disabled."""
    n = len(pts)
    if n < 3:
        return pts.copy(), normals.copy(), intensities.copy()
    new_pts = [pts]
    new_nrm = [normals]
    new_int = [intensities]
    min_c = target_spacing_m * 1.35
    max_c = support_radius_m
    inv_sp = 1.0 / max(1e-5, target_spacing_m)
    occ = {tuple(np.floor(p * inv_sp).astype(np.int64).tolist()) for p in pts}
    for i in range(n):
        dvec = pts[i + 1 :] - pts[i]
        if len(dvec) == 0:
            break
        dists = np.linalg.norm(dvec, axis=1)
        cand_mask = (dists >= min_c) & (dists <= max_c)
        cand_idx = np.nonzero(cand_mask)[0]
        if len(cand_idx) == 0:
            continue
        order = cand_idx[np.argsort(dists[cand_idx])][:4]
        for off in order:
            j = i + 1 + int(off)
            if float(np.dot(normals[i], normals[j])) < 0.6:
                continue
            d = float(dists[off])
            if abs(float(np.dot(dvec[off], normals[i]))) > 0.35 * d:
                continue
            steps = max(2, min(10, int(d // target_spacing_m)))
            for s in range(1, steps):
                t = s / steps
                q = (1.0 - t) * pts[i] + t * pts[j]
                key = tuple(np.floor(q * inv_sp).astype(np.int64).tolist())
                if key in occ:
                    continue
                occ.add(key)
                qn = (1.0 - t) * normals[i] + t * normals[j]
                qnl = float(np.linalg.norm(qn))
                qn = (qn / qnl) if qnl > 1e-6 else normals[i]
                new_pts.append(q[None, :].astype(np.float32))
                new_nrm.append(qn[None, :].astype(np.float32))
                new_int.append(np.array([(1.0 - t) * intensities[i] + t * intensities[j]], dtype=np.float32))
    return (
        np.ascontiguousarray(np.vstack(new_pts), dtype=np.float32),
        np.ascontiguousarray(np.vstack(new_nrm), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(new_int), dtype=np.float32),
    )


def upsample_surface_rimls(
    points: np.ndarray,
    intensities: np.ndarray,
    *,
    target_spacing_m: float = 0.0025,
    normal_radius_m: float = 0.018,
    smooth_iters: int = 1,
    support_radius_m: Optional[float] = None,
    edge_sigma_m: float = 0.006,
    max_out_points: int = 850_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Denoise along surface normals and densify sparse inter-stripe gaps via RIMLS projection."""
    t0 = time.monotonic()
    pts = np.ascontiguousarray(points, dtype=np.float32)
    inten = np.ascontiguousarray(intensities, dtype=np.float32)
    n_in = int(len(pts))
    if n_in == 0:
        return pts, np.empty((0, 3), dtype=np.float32), inten, {
            "initial_points": 0, "final_points": 0, "added_points": 0, "elapsed_s": 0.0
        }

    sp = max(0.0005, float(target_spacing_m))
    nrad = max(0.003, float(normal_radius_m))
    srad = max(sp * 3.0, float(support_radius_m) if support_radius_m is not None else max(0.015, nrad))
    esig = max(0.001, float(edge_sigma_m))

    den_pts, normals = estimate_normals(pts, radius_m=nrad, smooth_iters=smooth_iters)
    out_pts: Optional[np.ndarray] = None
    out_nrm: Optional[np.ndarray] = None
    out_int: Optional[np.ndarray] = None
    used_native = False

    if use_native_recon_backend():
        try:
            lib = _load_surface_library()
            res = _SurfacePointsResultC()
            nw = min(8, max(1, os.cpu_count() or 4))
            rc = lib.stereo_pc_upsample_rimls(
                den_pts.ctypes.data_as(ct.POINTER(ct.c_float)),
                normals.ctypes.data_as(ct.POINTER(ct.c_float)),
                inten.ctypes.data_as(ct.POINTER(ct.c_float)),
                n_in,
                float(sp),
                float(srad),
                float(esig),
                int(max_out_points),
                nw,
                ct.byref(res),
            )
            try:
                if rc == 0 and res.count > 0:
                    cnt = int(res.count)
                    out_pts = np.array(
                        np.ctypeslib.as_array(res.xyz, shape=(cnt, 3)), dtype=np.float32, copy=True
                    )
                    out_nrm = np.array(
                        np.ctypeslib.as_array(res.normals, shape=(cnt, 3)), dtype=np.float32, copy=True
                    )
                    out_int = np.array(
                        np.ctypeslib.as_array(res.intensity, shape=(cnt,)), dtype=np.float32, copy=True
                    )
                    used_native = True
            finally:
                lib.stereo_pc_free_points(ct.byref(res))
        except Exception:
            out_pts = None

    if out_pts is None or out_nrm is None or out_int is None:
        out_pts, out_nrm, out_int = _python_upsample_rimls(den_pts, normals, inten, sp, srad)

    elapsed = time.monotonic() - t0
    stats = {
        "method": "rimls",
        "initial_points": n_in,
        "final_points": int(len(out_pts)),
        "added_points": int(len(out_pts) - n_in),
        "target_spacing_mm": round(sp * 1000.0, 2),
        "support_radius_mm": round(srad * 1000.0, 2),
        "smooth_iters": int(smooth_iters),
        "native_backend": used_native,
        "elapsed_s": round(elapsed, 3),
    }
    return out_pts, out_nrm, out_int, stats


def _resolve_npu_model_path(model_path: Optional[str] = None) -> str:
    cand = model_path or os.environ.get("STEREO_NPU_MODEL") or DEFAULT_NPU_MODEL
    return os.path.abspath(str(cand))


def npu_upsample_available(model_path: Optional[str] = None) -> bool:
    """Return True when RK3588 librknnrt + compiled C++ NPU upsampler + .rknn weights are ready."""
    if not use_native_recon_backend():
        return False
    mpath = _resolve_npu_model_path(model_path)
    if not os.path.isfile(mpath):
        return False
    try:
        lib = _load_surface_library()
        if not hasattr(lib, "stereo_pc_npu_available"):
            return False
        return bool(lib.stereo_pc_npu_available(mpath.encode("utf-8")) == 1)
    except Exception:
        return False


def upsample_surface_npu(
    points: np.ndarray,
    intensities: np.ndarray,
    *,
    model_path: Optional[str] = None,
    normal_radius_m: float = 0.014,
    max_out_points: int = 1_200_000,
    compute_normals: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """4x point cloud super-resolution using RK3588 NPU INT8 model with C++ Voronoi patch fusion."""
    t0 = time.monotonic()
    pts = np.ascontiguousarray(points, dtype=np.float32)
    inten = np.ascontiguousarray(intensities, dtype=np.float32)
    n_in = int(len(pts))
    if n_in == 0:
        return pts, np.empty((0, 3), dtype=np.float32), inten, {
            "method": "npu",
            "initial_points": 0,
            "final_points": 0,
            "added_points": 0,
            "elapsed_s": 0.0,
        }

    if not use_native_recon_backend():
        raise RuntimeError("NPU 点云超分需要已编译的 C++ 引擎 libstereo_reconstruct.so")
    mpath = _resolve_npu_model_path(model_path)
    if not os.path.isfile(mpath):
        raise FileNotFoundError(f"未找到 RKNN 模型文件: {mpath}")

    lib = _load_surface_library()
    if not hasattr(lib, "stereo_pc_upsample_npu"):
        raise RuntimeError("当前 libstereo_reconstruct.so 不包含 NPU 超分符号，请重新编译")

    res = _SurfacePointsResultC()
    nw = min(8, max(1, os.cpu_count() or 4))
    nrad = max(0.003, float(normal_radius_m))
    rc = lib.stereo_pc_upsample_npu(
        pts.ctypes.data_as(ct.POINTER(ct.c_float)),
        inten.ctypes.data_as(ct.POINTER(ct.c_float)),
        n_in,
        mpath.encode("utf-8"),
        float(nrad),
        int(max_out_points),
        1 if compute_normals else 0,
        nw,
        ct.byref(res),
    )
    try:
        if rc != 0 or res.count <= 0:
            raise RuntimeError(f"RK3588 NPU 点云超分失败 (rc={rc})")
        cnt = int(res.count)
        out_pts = np.array(np.ctypeslib.as_array(res.xyz, shape=(cnt, 3)), dtype=np.float32, copy=True)
        out_int = np.array(np.ctypeslib.as_array(res.intensity, shape=(cnt,)), dtype=np.float32, copy=True)
        if compute_normals and res.normals:
            out_nrm = np.array(np.ctypeslib.as_array(res.normals, shape=(cnt, 3)), dtype=np.float32, copy=True)
        else:
            out_nrm = np.empty((0, 3), dtype=np.float32)
    finally:
        lib.stereo_pc_free_points(ct.byref(res))

    elapsed = time.monotonic() - t0
    stats = {
        "method": "npu",
        "initial_points": n_in,
        "final_points": int(len(out_pts)),
        "added_points": int(len(out_pts) - n_in),
        "scale_factor": round(float(len(out_pts)) / max(1, n_in), 2),
        "native_backend": True,
        "npu_accelerated": True,
        "model_file": os.path.basename(mpath),
        "elapsed_s": round(elapsed, 3),
    }
    return out_pts, out_nrm, out_int, stats


def reconstruct_surface_mesh(
    points: np.ndarray,
    intensities: np.ndarray,
    *,
    voxel_size_m: float = 0.005,
    upsample_before_mesh: bool = True,
    upsample_spacing_m: float = 0.0025,
    normal_radius_m: float = 0.018,
    smooth_iters: int = 1,
    support_radius_m: Optional[float] = None,
    taubin_iters: int = 2,
    min_island_tris: int = 15,
    upsample_method: str = "rimls",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run optional RIMLS/NPU densification + C++ IMLS Marching Cubes + Taubin smoothing."""
    if not use_native_recon_backend():
        raise RuntimeError("三维表面网格重构需要已编译的 C++ 引擎 libstereo_reconstruct.so")

    t0 = time.monotonic()
    pts = np.ascontiguousarray(points, dtype=np.float32)
    inten = np.ascontiguousarray(intensities, dtype=np.float32)
    if len(pts) < 10:
        raise ValueError("点数过少（<10），无法重构三维表面网格")

    vox = max(0.001, float(voxel_size_m))
    nrad = max(0.004, float(normal_radius_m))
    srad = max(vox * 2.6, float(support_radius_m) if support_radius_m is not None else max(0.014, vox * 2.8))

    up_stats: Optional[Dict[str, Any]] = None
    umethod = str(upsample_method or "rimls").strip().lower()
    if umethod not in ("rimls", "npu"):
        raise ValueError(f"不支持的超分方法: {upsample_method}")
    if upsample_before_mesh:
        if umethod == "npu":
            work_pts, work_nrm, work_int, up_stats = upsample_surface_npu(
                pts,
                inten,
                normal_radius_m=nrad,
                compute_normals=True,
            )
        else:
            work_pts, work_nrm, work_int, up_stats = upsample_surface_rimls(
                pts,
                inten,
                target_spacing_m=min(float(upsample_spacing_m), vox * 0.65),
                normal_radius_m=nrad,
                smooth_iters=smooth_iters,
                support_radius_m=max(srad, 0.016),
            )
    else:
        work_pts, work_nrm = estimate_normals(pts, radius_m=nrad, smooth_iters=smooth_iters)
        work_int = inten

    lib = _load_surface_library()
    res = _SurfaceMeshResultC()
    nw = min(8, max(1, os.cpu_count() or 4))
    t_mc0 = time.monotonic()
    rc = lib.stereo_pc_reconstruct_mesh(
        work_pts.ctypes.data_as(ct.POINTER(ct.c_float)),
        work_nrm.ctypes.data_as(ct.POINTER(ct.c_float)),
        work_int.ctypes.data_as(ct.POINTER(ct.c_float)),
        int(len(work_pts)),
        float(vox),
        float(srad),
        max(0, min(8, int(taubin_iters))),
        max(1, int(min_island_tris)),
        nw,
        ct.byref(res),
    )
    t_mc1 = time.monotonic()
    try:
        if rc != 0:
            raise RuntimeError(f"C++ 表面网格重构失败 (rc={rc})")
        nv = int(res.vertex_count)
        nt = int(res.tri_count)
        if nv == 0 or nt == 0:
            raise RuntimeError("当前体素分辨率下未能提取到有效三角网格，请适当增大支持半径或减小体素尺寸")
        verts = np.array(np.ctypeslib.as_array(res.vertices, shape=(nv, 3)), dtype=np.float32, copy=True)
        norms = np.array(np.ctypeslib.as_array(res.normals, shape=(nv, 3)), dtype=np.float32, copy=True)
        vint = np.array(np.ctypeslib.as_array(res.intensity, shape=(nv,)), dtype=np.float32, copy=True)
        faces = np.array(np.ctypeslib.as_array(res.indices, shape=(nt, 3)), dtype=np.int32, copy=True)
    finally:
        lib.stereo_pc_free_mesh(ct.byref(res))

    rgb = z_to_turbo_rgb(verts[:, 2])
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area_m2 = float(areas.sum())

    mesh = {
        "vertices": verts,
        "normals": norms,
        "intensity": vint,
        "rgb": rgb,
        "faces": faces,
    }
    report = {
        "input_points": int(len(pts)),
        "dense_points": int(len(work_pts)),
        "upsampled": bool(upsample_before_mesh),
        "upsample_method": umethod if upsample_before_mesh else "none",
        "upsample_stats": up_stats,
        "voxel_size_mm": round(vox * 1000.0, 2),
        "support_radius_mm": round(srad * 1000.0, 2),
        "taubin_iters": int(taubin_iters),
        "vertex_count": nv,
        "tri_count": nt,
        "surface_area_m2": round(total_area_m2, 4),
        "mc_elapsed_s": round(t_mc1 - t_mc0, 3),
        "total_elapsed_s": round(time.monotonic() - t0, 3),
    }
    return mesh, report


def write_mesh_ply(
    path: str,
    vertices: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    faces: np.ndarray,
) -> None:
    """Write binary little-endian PLY containing vertex normals, RGB colors, intensity, and triangle faces."""
    verts = np.ascontiguousarray(vertices, dtype="<f4")
    norms = np.ascontiguousarray(normals, dtype="<f4")
    cols = np.ascontiguousarray(rgb, dtype="u1")
    inten = np.ascontiguousarray(intensity, dtype="<f4")
    fidx = np.ascontiguousarray(faces, dtype="<i4")

    nv = len(verts)
    nt = len(fidx)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {nv}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float intensity\n"
        f"element face {nt}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ("i", "<f4"),
        ]
    )
    v_arr = np.empty(nv, dtype=v_dtype)
    if nv > 0:
        v_arr["x"] = verts[:, 0]
        v_arr["y"] = verts[:, 1]
        v_arr["z"] = verts[:, 2]
        v_arr["nx"] = norms[:, 0]
        v_arr["ny"] = norms[:, 1]
        v_arr["nz"] = norms[:, 2]
        v_arr["r"] = cols[:, 0]
        v_arr["g"] = cols[:, 1]
        v_arr["b"] = cols[:, 2]
        v_arr["i"] = inten

    f_dtype = np.dtype([("cnt", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
    f_arr = np.empty(nt, dtype=f_dtype)
    if nt > 0:
        f_arr["cnt"] = 3
        f_arr["v0"] = fidx[:, 0]
        f_arr["v1"] = fidx[:, 1]
        f_arr["v2"] = fidx[:, 2]

    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(header)
        v_arr.tofile(f)
        f_arr.tofile(f)
    os.replace(tmp_path, path)


def read_mesh_ply(path: str) -> Dict[str, np.ndarray]:
    """Read binary little-endian mesh PLY written by `write_mesh_ply`."""
    nv = 0
    nt = 0
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("Invalid mesh PLY header")
            text = line.decode("ascii", errors="ignore").strip()
            if text.startswith("element vertex"):
                nv = int(text.split()[-1])
            elif text.startswith("element face"):
                nt = int(text.split()[-1])
            elif text == "end_header":
                break

        v_dtype = np.dtype(
            [
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                ("r", "u1"), ("g", "u1"), ("b", "u1"),
                ("i", "<f4"),
            ]
        )
        v_arr = np.fromfile(f, dtype=v_dtype, count=nv) if nv > 0 else np.empty(0, dtype=v_dtype)
        f_dtype = np.dtype([("cnt", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
        f_arr = np.fromfile(f, dtype=f_dtype, count=nt) if nt > 0 else np.empty(0, dtype=f_dtype)

    return {
        "vertices": np.stack([v_arr["x"], v_arr["y"], v_arr["z"]], axis=1).astype(np.float32) if nv else np.empty((0, 3), dtype=np.float32),
        "normals": np.stack([v_arr["nx"], v_arr["ny"], v_arr["nz"]], axis=1).astype(np.float32) if nv else np.empty((0, 3), dtype=np.float32),
        "rgb": np.stack([v_arr["r"], v_arr["g"], v_arr["b"]], axis=1).astype(np.uint8) if nv else np.empty((0, 3), dtype=np.uint8),
        "intensity": v_arr["i"].astype(np.float32) if nv else np.empty((0,), dtype=np.float32),
        "faces": np.stack([f_arr["v0"], f_arr["v1"], f_arr["v2"]], axis=1).astype(np.int32) if nt else np.empty((0, 3), dtype=np.int32),
    }


def mesh_to_stl_bytes(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float = 1.0,
    header_note: str = "NanoPi-R6C Stereo Laser Surface Mesh",
) -> bytes:
    """Serialize indexed triangle mesh into standard binary STL."""
    verts = np.asarray(vertices, dtype=np.float32)
    if scale != 1.0 and len(verts) > 0:
        verts = (verts * np.float32(scale)).astype(np.float32)
    fidx = np.asarray(faces, dtype=np.int32)
    nt = int(len(fidx))

    buf = io.BytesIO()
    unit_tag = "mm" if abs(scale - 1000.0) < 1e-3 else f"scale={scale:g}m"
    hdr = f"{header_note} ({unit_tag})".encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    buf.write(hdr)
    buf.write(struct.pack("<I", nt))

    if nt > 0:
        v0 = verts[fidx[:, 0]]
        v1 = verts[fidx[:, 1]]
        v2 = verts[fidx[:, 2]]
        fn = np.cross((v1 - v0).astype(np.float64), (v2 - v0).astype(np.float64))
        flen = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = (fn / np.maximum(1e-12, flen)).astype(np.float32)

        tri_dtype = np.dtype(
            [
                ("n", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        arr = np.empty(nt, dtype=tri_dtype)
        arr["n"] = fn
        arr["v0"] = v0
        arr["v1"] = v1
        arr["v2"] = v2
        arr["attr"] = 0
        buf.write(arr.tobytes())
    return buf.getvalue()


def mesh_to_obj_bytes(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float = 1.0,
) -> bytes:
    """Serialize indexed triangle mesh with normals into Wavefront OBJ text."""
    verts = np.asarray(vertices, dtype=np.float32)
    if scale != 1.0 and len(verts) > 0:
        verts = (verts * np.float32(scale)).astype(np.float32)
    norms = np.asarray(normals, dtype=np.float32)
    fidx = np.asarray(faces, dtype=np.int32) + 1  # OBJ is 1-based

    unit_tag = "mm" if abs(scale - 1000.0) < 1e-3 else f"scale={scale:g}m"
    out = io.BytesIO()
    out.write(f"# NanoPi-R6C Stereo Laser Surface Mesh ({unit_tag})\n".encode("ascii"))
    if len(verts) > 0:
        np.savetxt(out, verts, fmt="v %.5f %.5f %.5f")
    if len(norms) == len(verts) and len(norms) > 0:
        np.savetxt(out, norms, fmt="vn %.5f %.5f %.5f")
        if len(fidx) > 0:
            faces6 = np.column_stack([fidx[:, 0], fidx[:, 0], fidx[:, 1], fidx[:, 1], fidx[:, 2], fidx[:, 2]])
            np.savetxt(out, faces6, fmt="f %d//%d %d//%d %d//%d")
    elif len(fidx) > 0:
        np.savetxt(out, fidx, fmt="f %d %d %d")
    return out.getvalue()
