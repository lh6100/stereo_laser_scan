"""Sub-pixel laser-line extraction, epipolar matching, and 3D PLY reconstruction."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict, dataclass
from functools import lru_cache
import glob
import json
import os
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from calib_engine import apply_rotation


class _ReconConfigC(ct.Structure):
    _fields_ = [
        ("min_intensity", ct.c_float),
        ("min_contrast", ct.c_float),
        ("centroid_radius", ct.c_int32),
        ("max_candidates_per_row", ct.c_int32),
        ("intensity_ratio_min", ct.c_float),
        ("disp_min", ct.c_float),
        ("disp_max", ct.c_float),
        ("jump_tol", ct.c_float),
        ("max_slope", ct.c_float),
        ("min_segment_points", ct.c_int32),
        ("z_min_m", ct.c_float),
        ("z_max_m", ct.c_float),
        ("k1d", ct.c_float * 5),
        ("subpixel_method",ct.c_int32),
        ("quality_matching",ct.c_int32),
    ]


class _ReconResultC(ct.Structure):
    _fields_ = [
        ("xyz", ct.POINTER(ct.c_float)),
        ("intensity", ct.POINTER(ct.c_float)),
        ("count", ct.c_int32),
    ]


class _ReconBatchItemC(ct.Structure):
    _fields_ = [
        ("raw_l", ct.POINTER(ct.c_uint8)),
        ("raw_r", ct.POINTER(ct.c_uint8)),
        ("raw_lw", ct.c_int32),
        ("raw_lh", ct.c_int32),
        ("raw_l_stride", ct.c_int32),
        ("raw_rw", ct.c_int32),
        ("raw_rh", ct.c_int32),
        ("raw_r_stride", ct.c_int32),
    ]


def use_native_recon_backend() -> bool:
    """Use zero-GIL C++ reconstruction library when libstereo_reconstruct.so is present."""
    backend = os.environ.get("STEREO_RECON_BACKEND", "").strip().lower()
    if backend == "python":
        return False
    if backend == "cpp":
        return True
    return os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so"))


@lru_cache(maxsize=1)
def _load_recon_library():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstereo_reconstruct.so")
    lib = ct.CDLL(lib_path)
    if lib.stereo_profile_abi()!=ct.sizeof(_ReconConfigC)*1000+44:
        raise RuntimeError("请重新编译亚像素重建库")
    lib.stereo_recon_ws_create.argtypes = [ct.c_int32, ct.c_int32]
    lib.stereo_recon_ws_create.restype = ct.c_void_p
    lib.stereo_recon_ws_destroy.argtypes = [ct.c_void_p]
    lib.stereo_recon_ws_destroy.restype = None
    lib.stereo_recon_dy_features.argtypes = [
        ct.POINTER(_ReconBatchItemC), ct.c_int32,
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint8),
        ct.c_int32, ct.c_int32,
        ct.POINTER(_ReconConfigC), ct.c_int32,
        ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
    ]
    lib.stereo_recon_dy_features.restype = ct.c_int32
    lib.stereo_recon_pair.argtypes = [
        ct.c_void_p, ct.POINTER(_ReconBatchItemC),
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint8),
        ct.c_int32, ct.c_int32,
        ct.POINTER(ct.c_double), ct.POINTER(_ReconConfigC),
        ct.POINTER(_ReconResultC), ct.c_int32,
    ]
    lib.stereo_recon_pair.restype = ct.c_int32
    lib.stereo_recon_batch.argtypes = [
        ct.POINTER(_ReconBatchItemC), ct.c_int32,
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_int16), ct.POINTER(ct.c_uint16),
        ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint8),
        ct.c_int32, ct.c_int32,
        ct.POINTER(ct.c_double), ct.POINTER(_ReconConfigC),
        ct.c_int32, ct.POINTER(_ReconResultC),
    ]
    lib.stereo_recon_batch.restype = ct.c_int32
    lib.stereo_recon_free_results.argtypes = [ct.POINTER(_ReconResultC), ct.c_int32]
    lib.stereo_recon_free_results.restype = None
    return lib


SUBPIXEL_METHODS=("legacy","adaptive","normal","gaussian")


def validate_profile(p):
    if p.get("subpixel_method","legacy") not in SUBPIXEL_METHODS:
        raise ValueError("未知亚像素提取方法")
    if type(p.get("quality_matching",False)) is not bool:
        raise ValueError("匹配评分开关必须为布尔值")


@dataclass
class LaserExtractConfig:
    """Parameters controlling laser stripe extraction and stereo triangulation."""

    min_intensity: float = 20.0
    min_contrast: float = 12.0
    centroid_radius: int = 6
    max_candidates_per_row: int = 3
    intensity_ratio_min: float = 0.35
    z_min_m: float = 1.5
    z_max_m: float = 7.0
    max_disparity_jump_px: float = 8.0
    min_segment_points: int = 4
    max_step_disp_per_row: float = 5.0  # Full-res px disparity slope per row (auto-scaled for binning)
    epipolar_dy_px: Optional[float] = None  # Full-res vertical shift (R - L); None = auto-estimate
    voxel_size_m: float = 0.0
    subpixel_method: str = "legacy"
    quality_matching: bool = False

    def __post_init__(self):
        validate_profile(vars(self))


def z_to_turbo_rgb(z: np.ndarray, z_lo: Optional[float] = None, z_hi: Optional[float] = None) -> np.ndarray:
    """Map depth array `z` (meters) into (N, 3) uint8 RGB colors using COLORMAP_TURBO."""
    n = int(len(z))
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)
    lo = float(np.percentile(z, 2)) if z_lo is None else float(z_lo)
    hi = float(np.percentile(z, 98)) if z_hi is None else float(z_hi)
    if hi <= lo + 1e-6:
        z_norm = np.full((n, 1), 128, dtype=np.uint8)
    else:
        z_norm = np.clip((z - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(z_norm, cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]


def write_ply_xyzrgb(path: str, points: np.ndarray, intensities: np.ndarray) -> None:
    """Write binary little-endian PLY with XYZ coordinates, depth RGB colormap, and intensity."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = int(len(points))
    if n == 0:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex 0\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "property float intensity\n"
            "end_header\n"
        )
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
        return

    pts = np.asarray(points, dtype=np.float32)
    inten = np.asarray(intensities, dtype=np.float32)
    rgb = z_to_turbo_rgb(pts[:, 2])

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("intensity", "<f4"),
        ]
    )
    arr = np.empty(n, dtype=dtype)
    arr["x"] = pts[:, 0]
    arr["y"] = pts[:, 1]
    arr["z"] = pts[:, 2]
    arr["red"] = rgb[:, 0]
    arr["green"] = rgb[:, 1]
    arr["blue"] = rgb[:, 2]
    arr["intensity"] = inten

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float intensity\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        arr.tofile(f)


def voxel_downsample(points: np.ndarray, intensities: np.ndarray, voxel_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Fast NumPy voxel-grid averaging for point cloud reduction."""
    if voxel_m <= 0 or len(points) == 0:
        return points, intensities
    coords = np.floor(points / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    m = len(counts)
    out_pts = np.zeros((m, 3), dtype=np.float32)
    out_int = np.zeros(m, dtype=np.float32)
    np.add.at(out_pts, inv, points)
    np.add.at(out_int, inv, intensities)
    out_pts /= counts[:, None]
    out_int /= counts
    return out_pts, out_int


_K1D_X = cv2.getGaussianKernel(5, 1.0).astype(np.float32).reshape(1, 5)
_K1D_Y = np.ones((1, 1), dtype=np.float32)


def _unrotate_maps(
    map_x: np.ndarray,
    map_y: np.ndarray,
    rot_name: str,
    raw_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert rectification maps from rotated-image coords back to raw sensor coords."""
    w_raw, h_raw = raw_size
    r = rot_name.lower()
    if r == "cw90":
        return map_y.astype(np.float32), (np.float32(h_raw - 1) - map_x).astype(np.float32)
    if r == "ccw90":
        return (np.float32(w_raw - 1) - map_y).astype(np.float32), map_x.astype(np.float32)
    if r == "180":
        return (np.float32(w_raw - 1) - map_x).astype(np.float32), (np.float32(h_raw - 1) - map_y).astype(np.float32)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _extract_row_peaks(
    rect_u8: np.ndarray,
    valid_mask: np.ndarray,
    cfg: LaserExtractConfig,
    radius: Optional[int] = None,
) -> Dict[int, List[Tuple[float, float]]]:
    """Vectorized sub-pixel squared-gray-centroid peak extractor on rectified uint8 frames."""
    _, w = rect_u8.shape
    r = int(cfg.centroid_radius if radius is None else radius)

    # Convexity bound: non-negative 1D Gaussian weights cannot raise a row's peak above raw row max
    raw_max = rect_u8.max(axis=1)
    cand_rows = np.flatnonzero(raw_max >= cfg.min_intensity)
    peaks_by_row: Dict[int, List[Tuple[float, float]]] = {}
    if len(cand_rows) == 0:
        return peaks_by_row

    # Blur only candidate rows directly to float32 (zero full-frame float allocation)
    sub_blur = cv2.sepFilter2D(rect_u8[cand_rows], cv2.CV_32F, _K1D_X, _K1D_Y)
    sub_mask = valid_mask[cand_rows]
    sub_blur *= sub_mask

    row_max = sub_blur.max(axis=1)
    stride = sub_blur[:, ::8]
    k_idx = max(0, int(0.25 * (stride.shape[1] - 1)))
    row_bg = np.partition(stride, k_idx, axis=1)[:, k_idx]

    keep = (row_max >= cfg.min_intensity) & ((row_max - row_bg) >= cfg.min_contrast)
    if not np.any(keep):
        return peaks_by_row

    act_rows = cand_rows[keep]
    act_img = sub_blur[keep]
    act_mask = sub_mask[keep]
    act_bg = row_bg[keep]
    act_thresh = np.maximum(cfg.min_intensity, act_bg + cfg.min_contrast)
    n_act = len(act_rows)

    offsets = np.arange(-r, r + 1, dtype=np.int32)
    sup_offsets = np.arange(-2 * r, 2 * r + 1, dtype=np.int32)
    active_local = np.arange(n_act, dtype=np.int32)
    row_cands: List[List[Tuple[float, float]]] = [[] for _ in range(n_act)]

    for _ in range(cfg.max_candidates_per_row):
        if len(active_local) == 0:
            break
        cur_sub = act_img[active_local]
        xp = np.argmax(cur_sub, axis=1)
        pk = cur_sub[np.arange(len(active_local)), xp]
        alive = pk >= act_thresh[active_local]
        if not np.any(alive):
            break
        active_local = active_local[alive]
        xp = xp[alive]
        pk = pk[alive]

        cols = xp[:, None] + offsets[None, :]
        in_bounds = (cols >= 0) & (cols < w)
        cols_c = np.clip(cols, 0, w - 1)
        win = np.where(in_bounds, act_img[active_local[:, None], cols_c], 0.0)

        c_valid = act_mask[active_local, xp] & ((np.minimum(w, xp + r + 1) - np.maximum(0, xp - r)) >= 3)
        floor = np.maximum(act_bg[active_local], 0.25 * pk)[:, None]
        weights = np.maximum(0.0, win - floor)
        weights *= weights
        wsum = weights.sum(axis=1)
        good = c_valid & (wsum > 1e-6)
        x_sub = (cols_c.astype(np.float32) * weights).sum(axis=1) / np.maximum(wsum, 1e-6)

        for idx_i in np.flatnonzero(good):
            row_cands[int(active_local[idx_i])].append((float(x_sub[idx_i]), float(pk[idx_i])))

        sup_cols = np.clip(xp[:, None] + sup_offsets[None, :], 0, w - 1)
        act_img[active_local[:, None], sup_cols] = 0.0

    for i, cands in enumerate(row_cands):
        if cands:
            peaks_by_row[int(act_rows[i])] = cands
    return peaks_by_row


def compute_roi_intrinsics(
    K_full: np.ndarray,
    calib_size: Tuple[int, int],
    rot_name: str,
    binning: int,
    raw_w: int,
    raw_h: int,
    raw_ox: int,
    raw_oy: int,
) -> np.ndarray:
    """Adjust full-resolution calibrated camera matrix K_full for binning + sensor ROI offset."""
    calib_w, calib_h = int(calib_size[0]), int(calib_size[1])
    rot = rot_name.lower()
    if rot in ("cw90", "ccw90"):
        raw_w_full, raw_h_full = calib_h, calib_w
    else:
        raw_w_full, raw_h_full = calib_w, calib_h

    b = float(2 if int(binning) == 2 else 1)
    inv_b = 1.0 / b
    half_shift = 0.5 * inv_b - 0.5

    if rot == "cw90":
        du = float(raw_h) - float(raw_h_full) * inv_b + half_shift + float(raw_oy)
        dv = half_shift - float(raw_ox)
    elif rot == "ccw90":
        du = half_shift - float(raw_oy)
        dv = float(raw_w) - float(raw_w_full) * inv_b + half_shift + float(raw_ox)
    elif rot == "180":
        du = float(raw_w) - float(raw_w_full) * inv_b + half_shift + float(raw_ox)
        dv = float(raw_h) - float(raw_h_full) * inv_b + half_shift + float(raw_oy)
    else:
        du = half_shift - float(raw_ox)
        dv = half_shift - float(raw_oy)

    S = np.array([[inv_b, 0.0, du], [0.0, inv_b, dv], [0.0, 0.0, 1.0]], dtype=np.float64)
    return S @ K_full


def _normalize_roi_spec(
    roi: Optional[Dict[str, Any]],
    calib_size: Tuple[int, int],
    rot_left: str,
    rot_right: str,
) -> Optional[Tuple[int, Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Normalize camera ROI metadata into (binning, (wl, hl, oxl, oyl), (wr, hr, oxr, oyr))."""
    if not roi:
        return None
    b = 2 if int(roi.get("binning", 1)) == 2 else 1
    rot_l = rot_left.lower()
    raw_w_full, raw_h_full = (calib_size[1], calib_size[0]) if rot_l in ("cw90", "ccw90") else calib_size
    max_wb = max(1, raw_w_full // b)
    max_hb = max(1, raw_h_full // b)

    if isinstance(roi.get("left"), dict) and isinstance(roi.get("right"), dict):
        l_d, r_d = roi["left"], roi["right"]
        wl = int(l_d.get("width") or max_wb)
        hl = int(l_d.get("height") or max_hb)
        oxl = int(l_d.get("offset_x") if l_d.get("offset_x") is not None else max(0, (max_wb - wl) // 2))
        oyl = int(l_d.get("offset_y") if l_d.get("offset_y") is not None else max(0, (max_hb - hl) // 2))
        wr = int(r_d.get("width") or wl)
        hr = int(r_d.get("height") or hl)
        oxr = int(r_d.get("offset_x") if r_d.get("offset_x") is not None else max(0, (max_wb - wr) // 2))
        oyr = int(r_d.get("offset_y") if r_d.get("offset_y") is not None else max(0, (max_hb - hr) // 2))
        return b, (wl, hl, oxl, oyl), (wr, hr, oxr, oyr)

    w_raw = roi.get("width", roi.get("roi_width"))
    h_raw = roi.get("height", roi.get("roi_height"))
    w = int(w_raw) if w_raw is not None else max_wb
    h = int(h_raw) if h_raw is not None else max_hb
    ox_raw = roi.get("offset_x", roi.get("roi_offset_x"))
    oy_raw = roi.get("offset_y", roi.get("roi_offset_y"))
    ox = int(ox_raw) if ox_raw is not None else max(0, (max_wb - w) // 2)
    oy = int(oy_raw) if oy_raw is not None else max(0, (max_hb - h) // 2)
    return b, (w, h, ox, oy), (w, h, ox, oy)


class StereoReconstructor:
    """Rectifies synchronized stereo laser frames (full, binned, or sensor ROI) and triangulates 3D clouds."""

    def __init__(self, calib_npz_path: str, cfg: Optional[LaserExtractConfig] = None) -> None:
        self.calib_npz_path = os.path.abspath(calib_npz_path)
        self.cfg = cfg or LaserExtractConfig()

        with np.load(self.calib_npz_path) as d:
            self.image_size = tuple(int(v) for v in d["image_size"])  # (width, height)
            self.rotate_left = str(d["rotate_left"]) if "rotate_left" in d else "none"
            self.rotate_right = str(d["rotate_right"]) if "rotate_right" in d else "none"
            self.rectify_alpha = float(d["rectify_alpha"]) if "rectify_alpha" in d else 0.5
            self.K_left = d["K_left"].astype(np.float64)
            self.dist_left = d["dist_left"].astype(np.float64)
            self.K_right = d["K_right"].astype(np.float64)
            self.dist_right = d["dist_right"].astype(np.float64)
            self.R = d["R"].astype(np.float64)
            self.T = d["T"].astype(np.float64)
            full_bundle = self._build_rect_bundle(
                self.image_size,
                d["map_l1"],
                d["map_l2"],
                d["map_r1"],
                d["map_r2"],
                d["P1"].astype(np.float64),
                d["P2"].astype(np.float64),
                d["Q"].astype(np.float64),
                radius=self.cfg.centroid_radius,
                binning=1,
            )

        self._bundle_lock = threading.Lock()
        self._dy_full_px: float = float(self.cfg.epipolar_dy_px) if self.cfg.epipolar_dy_px is not None else 0.0
        self._bundles: Dict[Any, Dict[str, Any]] = {(self.image_size, None): full_bundle}
        # Expose full-resolution maps as default attributes for preview helpers
        self.map_l1 = full_bundle["map_l1"]
        self.map_l2 = full_bundle["map_l2"]
        self.map_r1 = full_bundle["map_r1"]
        self.map_r2 = full_bundle["map_r2"]
        self.P1 = full_bundle["P1"]
        self.P2 = full_bundle["P2"]
        self.Q = full_bundle["Q"]
        self._apply_dy_to_bundles()

    def _build_rect_bundle(
        self,
        size: Tuple[int, int],
        map_l1: np.ndarray,
        map_l2: np.ndarray,
        map_r1: np.ndarray,
        map_r2: np.ndarray,
        P1: np.ndarray,
        P2: np.ndarray,
        Q: np.ndarray,
        *,
        radius: int,
        binning: int = 1,
        scale_x: Optional[float] = None,
        scale_y: Optional[float] = None,
    ) -> Dict[str, Any]:
        w, h = size
        ones = np.full((h, w), 255, dtype=np.uint8)
        kernel = np.ones((9, 9), np.uint8)
        vl = cv2.remap(ones, map_l1, map_l2, cv2.INTER_NEAREST) > 127
        vr = cv2.remap(ones, map_r1, map_r2, cv2.INTER_NEAREST) > 127
        valid_l = cv2.erode(vl.astype(np.uint8), kernel) > 0
        valid_r = cv2.erode(vr.astype(np.uint8), kernel) > 0

        fx_b = float(Q[2, 3] / Q[3, 2])
        d1 = fx_b / self.cfg.z_min_m
        d2 = fx_b / self.cfg.z_max_m
        inv_b = 1.0 / float(2 if int(binning) == 2 else 1)
        sx = float(scale_x) if scale_x is not None else inv_b
        sy = float(scale_y) if scale_y is not None else inv_b

        raw_l_size = (h, w) if self.rotate_left.lower() in ("cw90", "ccw90") else (w, h)
        raw_r_size = (h, w) if self.rotate_right.lower() in ("cw90", "ccw90") else (w, h)
        raw_lx, raw_ly = _unrotate_maps(map_l1, map_l2, self.rotate_left, raw_l_size)
        raw_rx, raw_ry = _unrotate_maps(map_r1, map_r2, self.rotate_right, raw_r_size)
        raw_l1_fp, raw_l2_fp = cv2.convertMaps(raw_lx, raw_ly, cv2.CV_16SC2)
        raw_r1_fp, raw_r2_fp = cv2.convertMaps(raw_rx, raw_ry, cv2.CV_16SC2)
        return {
            "size": size,
            "map_l1": map_l1,
            "map_l2": map_l2,
            "map_r1": map_r1,
            "map_r2": map_r2,
            "map_r2_eff": map_r2,
            "raw_l1": np.ascontiguousarray(raw_l1_fp, dtype=np.int16),
            "raw_l2": np.ascontiguousarray(raw_l2_fp, dtype=np.uint16),
            "raw_r_size": raw_r_size,
            "raw_r1": np.ascontiguousarray(raw_r1_fp, dtype=np.int16),
            "raw_r2": np.ascontiguousarray(raw_r2_fp, dtype=np.uint16),
            "raw_r1_eff": np.ascontiguousarray(raw_r1_fp, dtype=np.int16),
            "raw_r2_eff": np.ascontiguousarray(raw_r2_fp, dtype=np.uint16),
            "P1": P1,
            "P2": P2,
            "Q": np.ascontiguousarray(Q, dtype=np.float64),
            "valid_l": valid_l,
            "valid_r": valid_r,
            "valid_l_u8": np.ascontiguousarray(valid_l, dtype=np.uint8),
            "valid_r_u8": np.ascontiguousarray(valid_r, dtype=np.uint8),
            "disp_min": min(d1, d2),
            "disp_max": max(d1, d2),
            "radius": radius,
            "binning": 2 if int(binning) == 2 else 1,
            "scale_x": sx,
            "scale_y": sy,
            "jump_tol": self.cfg.max_disparity_jump_px * sx,
            "max_slope": self.cfg.max_step_disp_per_row * sx,
        }

    def _update_bundle_dy(self, b: Dict[str, Any]) -> None:
        """Update effective right-camera maps in bundle `b` for current `_dy_full_px`."""
        dy = self._dy_full_px * b["scale_y"]
        if abs(dy) < 1e-7:
            b["valid_r_u8_eff"] = b["valid_r_u8"]
            b["map_r1_eff"] = b["map_r1"]
            b["map_r2_eff"] = b["map_r2"]
            b["raw_r1_eff"] = b["raw_r1"]
            b["raw_r2_eff"] = b["raw_r2"]
        else:
            # dy is measured on the rectified grid. Evaluate both inverse maps
            # at (x,y+dy) before undoing the sensor rotation, including lens distortion.
            h = b["map_r2"].shape[0]
            k = int(np.floor(dy))
            a = dy - k
            j = k + int(a > 0)
            start, end = max(0,-k), min(h,h-j)
            if start >= end:
                raise ValueError("dy exceeds rectified height")
            lo, hi = slice(start+k,end+k), slice(start+j,end+j)
            for name in ("map_r1", "map_r2"):
                src = b[name]
                dst = np.full_like(src, -100)
                dst[start:end] = cv2.addWeighted(src[lo], 1-a, src[hi], a, 0)
                b[name+"_eff"] = dst
            mask = b["valid_r_u8"]
            b["valid_r_u8_eff"] = np.zeros_like(mask)
            b["valid_r_u8_eff"][start:end] = mask[lo] & mask[hi]
            raw_rx, raw_ry = _unrotate_maps(b["map_r1_eff"], b["map_r2_eff"], self.rotate_right, b["raw_r_size"])
            r1_fp, r2_fp = cv2.convertMaps(raw_rx, raw_ry, cv2.CV_16SC2)
            b["raw_r1_eff"] = np.ascontiguousarray(r1_fp, dtype=np.int16)
            b["raw_r2_eff"] = np.ascontiguousarray(r2_fp, dtype=np.uint16)

    def _apply_dy_to_bundles(self) -> None:
        """Apply current vertical epipolar compensation dy_full_px to every cached bundle."""
        for b in self._bundles.values():
            self._update_bundle_dy(b)

    def set_epipolar_dy(self, dy_full_px: float) -> None:
        """Explicitly set full-resolution vertical epipolar alignment offset (R - L)."""
        with self._bundle_lock:
            self._dy_full_px = float(dy_full_px)
            self._apply_dy_to_bundles()

    def _build_native_config(self, bundle: Dict[str, Any]) -> _ReconConfigC:
        k5 = (_K1D_X.ravel()[:5]).astype(np.float32)
        return _ReconConfigC(
            float(self.cfg.min_intensity),
            float(self.cfg.min_contrast),
            int(bundle["radius"]),
            int(self.cfg.max_candidates_per_row),
            float(self.cfg.intensity_ratio_min),
            float(bundle["disp_min"]),
            float(bundle["disp_max"]),
            float(bundle["jump_tol"]),
            float(bundle["max_slope"]),
            int(self.cfg.min_segment_points),
            float(self.cfg.z_min_m),
            float(self.cfg.z_max_m),
            (ct.c_float * 5)(*[float(v) for v in k5]),
            SUBPIXEL_METHODS.index(self.cfg.subpixel_method),int(self.cfg.quality_matching),
        )

    @staticmethod
    def _ensure_u8_pair(gl: np.ndarray, gr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if gl.dtype != np.uint8 or gl.strides[1] != 1:
            gl = np.ascontiguousarray(gl, dtype=np.uint8)
        if gr.dtype != np.uint8 or gr.strides[1] != 1:
            gr = np.ascontiguousarray(gr, dtype=np.uint8)
        return gl, gr

    def estimate_epipolar_dy(
        self,
        pairs: List[Tuple[np.ndarray, np.ndarray]],
        max_shift_full: int = 40,
        roi: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        rectified_bundle: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Estimate global vertical epipolar misalignment (y_R - y_L in full-res px) across sample pairs."""
        if diagnostics is not None:
            diagnostics.update(verified=False, reason="no_pairs", valid_frames=0)
        if not pairs:
            return 0.0
        bundle = rectified_bundle
        if bundle is None:
            rot_l0 = apply_rotation(pairs[0][0], self.rotate_left)
            bundle = self.get_bundle((rot_l0.shape[1], rot_l0.shape[0]), roi=roi)
        rw, rh = bundle["size"]
        h = rh
        scale_y = bundle["scale_y"]
        max_s = max(4, int(round(max_shift_full * scale_y)))
        shifts = list(range(-max_s, max_s + 1))
        total_scores = np.zeros(len(shifts), dtype=np.float64)
        used = 0

        if use_native_recon_backend():
            try:
                lib = _load_recon_library()
                n = len(pairs)
                kept_refs = []
                items = (_ReconBatchItemC * n)()
                for i, (gl, gr) in enumerate(pairs):
                    gl_u8, gr_u8 = self._ensure_u8_pair(gl, gr)
                    kept_refs.append((gl_u8, gr_u8))
                    items[i] = _ReconBatchItemC(
                        gl_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                        gr_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                        int(gl_u8.shape[1]), int(gl_u8.shape[0]), int(gl_u8.strides[0]),
                        int(gr_u8.shape[1]), int(gr_u8.shape[0]), int(gr_u8.strides[0]),
                    )
                xl_mat = np.full((n, rh), np.nan, dtype=np.float32)
                xr_mat = np.full((n, rh), np.nan, dtype=np.float32)
                rcfg = self._build_native_config(bundle)
                # Compare stripe estimators using one fixed epipolar reference.
                rcfg.subpixel_method=rcfg.quality_matching=0
                rc = lib.stereo_recon_dy_features(
                    items, n,
                    bundle["raw_l1"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_l2"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["raw_r1"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_r2"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["valid_l_u8"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    bundle["valid_r_u8"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    rw, rh, ct.byref(rcfg), min(4, n),
                    xl_mat.ctypes.data_as(ct.POINTER(ct.c_float)),
                    xr_mat.ctypes.data_as(ct.POINTER(ct.c_float)),
                )
                if rc == 0:
                    for i in range(n):
                        if self._accumulate_dy_scores(xl_mat[i], xr_mat[i], h, shifts, total_scores):
                            used += 1
                    return self._finalize_dy_scores(total_scores, shifts, used, scale_y, diagnostics)
            except Exception:
                used = 0
                total_scores.fill(0.0)

        for gl, gr in pairs:
            rl = cv2.remap(gl, bundle["raw_l1"], bundle["raw_l2"], cv2.INTER_LINEAR)
            rr = cv2.remap(gr, bundle["raw_r1"], bundle["raw_r2"], cv2.INTER_LINEAR)
            pl = _extract_row_peaks(rl, bundle["valid_l"], self.cfg, radius=bundle["radius"])
            pr = _extract_row_peaks(rr, bundle["valid_r"], self.cfg, radius=bundle["radius"])
            if len(pl) < 20 or len(pr) < 20:
                continue

            xl_arr = np.full(h, np.nan, dtype=np.float32)
            xr_arr = np.full(h, np.nan, dtype=np.float32)
            for y, cs in pl.items():
                xl_arr[y] = cs[0][0]
            for y, cs in pr.items():
                xr_arr[y] = cs[0][0]
            if self._accumulate_dy_scores(xl_arr, xr_arr, h, shifts, total_scores):
                used += 1

        return self._finalize_dy_scores(total_scores, shifts, used, scale_y, diagnostics)

    @staticmethod
    def _accumulate_dy_scores(
        xl_arr: np.ndarray,
        xr_arr: np.ndarray,
        h: int,
        shifts: List[int],
        total_scores: np.ndarray,
    ) -> bool:
        pres_l = np.isfinite(xl_arr).astype(np.float32)
        pres_r = np.isfinite(xr_arr).astype(np.float32)
        dxl = np.zeros(h, dtype=np.float32)
        dxr = np.zeros(h, dtype=np.float32)
        ml = np.isfinite(xl_arr[1:]) & np.isfinite(xl_arr[:-1])
        mr = np.isfinite(xr_arr[1:]) & np.isfinite(xr_arr[:-1])
        dxl[1:][ml] = np.clip(np.abs(np.diff(xl_arr)[ml]), 0.0, 20.0)
        dxr[1:][mr] = np.clip(np.abs(np.diff(xr_arr)[mr]), 0.0, 20.0)
        el = np.abs(np.diff(pres_l, prepend=0.0)) * 5.0 + dxl
        er = np.abs(np.diff(pres_r, prepend=0.0)) * 5.0 + dxr
        if float(el.sum()) < 25.0 or float(er.sum()) < 25.0:
            return False
        for idx, dy in enumerate(shifts):
            if dy >= 0:
                total_scores[idx] += float(np.dot(el[: h - dy], er[dy:]))
            else:
                total_scores[idx] += float(np.dot(el[-dy:], er[: h + dy]))
        return True

    @staticmethod
    def _finalize_dy_scores(
        total_scores: np.ndarray,
        shifts: List[int],
        used: int,
        scale_y: float,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> float:
        # Preserve the legacy numeric API. V2 checks verified separately.
        info = diagnostics if diagnostics is not None else {}
        info.update(verified=False, reason="insufficient_frames", valid_frames=int(used))
        if used == 0 or (diagnostics is not None and used < 4):
            return 0.0
        if not np.isfinite(total_scores).all() or not scale_y > 0:
            info.update(reason="invalid_scores")
            return 0.0
        med = float(np.median(total_scores))
        best_i = int(np.argmax(total_scores))
        peak = float(total_scores[best_i])
        info.update(peak=peak, median=med)
        if peak < 50.0 or (med > 1e-6 and peak < med * 1.45):
            info.update(reason="weak_peak")
            return 0.0
        if diagnostics is not None:
            if best_i in (0,len(shifts)-1):
                info.update(reason="search_boundary")
                return 0.0
            others = total_scores[np.abs(np.arange(len(shifts))-best_i)>2]
            if (len(others) and float(others.max()) >= .98*peak) or np.sum(total_scores==peak)>1:
                info.update(reason="ambiguous_peak")
                return 0.0

        dy_est = float(shifts[best_i])
        if 0 < best_i < len(shifts) - 1:
            y0, y1, y2 = total_scores[best_i - 1], total_scores[best_i], total_scores[best_i + 1]
            denom = 2.0 * (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-6:
                dy_est += float(np.clip((y0 - y2) / denom, -0.5, 0.5))
        dy_full = dy_est / scale_y
        info.update(verified=True, reason="ok", raw_dy_px=float(dy_full))
        return 0.0 if abs(dy_full) <= 1.0 else dy_full

    def update_config(self, cfg: LaserExtractConfig) -> None:
        """Update extraction & depth thresholds without reloading rectification maps."""
        self.cfg = cfg
        if cfg.epipolar_dy_px is not None:
            self._dy_full_px = float(cfg.epipolar_dy_px)
        for b in self._bundles.values():
            fx_b = float(b["Q"][2, 3] / b["Q"][3, 2])
            d1 = fx_b / cfg.z_min_m
            d2 = fx_b / cfg.z_max_m
            scale_x = b["scale_x"]
            b["disp_min"] = min(d1, d2)
            b["disp_max"] = max(d1, d2)
            b["radius"] = cfg.centroid_radius if b.get("binning", 1) == 1 else max(3, cfg.centroid_radius // 2)
            b["jump_tol"] = cfg.max_disparity_jump_px * scale_x
            b["max_slope"] = cfg.max_step_disp_per_row * scale_x
        self._apply_dy_to_bundles()

    def get_bundle(
        self,
        size: Tuple[int, int],
        roi: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return (or lazily synthesize for binning/ROI) rectification maps for rotated (width, height)."""
        norm_roi = _normalize_roi_spec(roi, self.image_size, self.rotate_left, self.rotate_right)
        if (
            norm_roi is not None
            and size == self.image_size
            and norm_roi[0] == 1
            and norm_roi[1][2] == 0
            and norm_roi[1][3] == 0
            and norm_roi[2][2] == 0
            and norm_roi[2][3] == 0
        ):
            norm_roi = None

        cache_key = (size, norm_roi)
        with self._bundle_lock:
            if cache_key in self._bundles:
                return self._bundles[cache_key]

            if norm_roi is not None:
                binning, (wl, hl, oxl, oyl), (wr, hr, oxr, oyr) = norm_roi
                Kl_roi = compute_roi_intrinsics(self.K_left, self.image_size, self.rotate_left, binning, wl, hl, oxl, oyl)
                Kr_roi = compute_roi_intrinsics(self.K_right, self.image_size, self.rotate_right, binning, wr, hr, oxr, oyr)
                R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
                    Kl_roi, self.dist_left, Kr_roi, self.dist_right, size, self.R, self.T,
                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.rectify_alpha,
                )
                ml1, ml2 = cv2.initUndistortRectifyMap(Kl_roi, self.dist_left, R1, P1, size, cv2.CV_32FC1)
                mr1, mr2 = cv2.initUndistortRectifyMap(Kr_roi, self.dist_right, R2, P2, size, cv2.CV_32FC1)
                radius = self.cfg.centroid_radius if binning == 1 else max(3, self.cfg.centroid_radius // 2)
                bundle = self._build_rect_bundle(
                    size, ml1, ml2, mr1, mr2, P1, P2, Q,
                    radius=radius, binning=binning,
                )
                self._update_bundle_dy(bundle)
                self._bundles[cache_key] = bundle
                return bundle

            if size == (self.image_size[0] // 2, self.image_size[1] // 2):
                S = np.array([[0.5, 0.0, -0.25], [0.0, 0.5, -0.25], [0.0, 0.0, 1.0]], dtype=np.float64)
                Kl_b = S @ self.K_left
                Kr_b = S @ self.K_right
                R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
                    Kl_b, self.dist_left, Kr_b, self.dist_right, size, self.R, self.T,
                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.rectify_alpha,
                )
                ml1, ml2 = cv2.initUndistortRectifyMap(Kl_b, self.dist_left, R1, P1, size, cv2.CV_32FC1)
                mr1, mr2 = cv2.initUndistortRectifyMap(Kr_b, self.dist_right, R2, P2, size, cv2.CV_32FC1)
                bundle = self._build_rect_bundle(
                    size, ml1, ml2, mr1, mr2, P1, P2, Q,
                    radius=max(3, self.cfg.centroid_radius // 2),
                    binning=2,
                )
                self._update_bundle_dy(bundle)
                self._bundles[cache_key] = bundle
                return bundle
        raise ValueError(f"图像尺寸 {size} 与标定尺寸 {self.image_size}（或其 2x2 Binning / 已知 ROI）不匹配")

    def _rot_size(self, raw_img: np.ndarray) -> Tuple[int, int]:
        h_raw, w_raw = raw_img.shape[:2]
        return (h_raw, w_raw) if self.rotate_left.lower() in ("cw90", "ccw90") else (w_raw, h_raw)

    @staticmethod
    def _unpack_native_result(res: _ReconResultC) -> Tuple[np.ndarray, np.ndarray]:
        cnt = int(res.count)
        if cnt <= 0 or not res.xyz or not res.intensity:
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32)
        xyz = np.ctypeslib.as_array(res.xyz, shape=(cnt, 3)).copy()
        intens = np.ctypeslib.as_array(res.intensity, shape=(cnt,)).copy()
        return xyz, intens

    def reconstruct_pair(
        self,
        img_l_raw: np.ndarray,
        img_r_raw: np.ndarray,
        *,
        roi: Optional[Dict[str, Any]] = None,
        ws_handle: Optional[int] = None,
        pin_big_cores: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract sub-pixel laser lines and triangulate 3D points (N, 3) + intensities (N,)."""
        bundle = self.get_bundle(self._rot_size(img_l_raw), roi=roi)
        if use_native_recon_backend():
            try:
                lib = _load_recon_library()
                gl, gr = self._ensure_u8_pair(img_l_raw, img_r_raw)
                rw, rh = bundle["size"]
                rcfg = self._build_native_config(bundle)
                item = _ReconBatchItemC(
                    gl.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    gr.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    int(gl.shape[1]), int(gl.shape[0]), int(gl.strides[0]),
                    int(gr.shape[1]), int(gr.shape[0]), int(gr.strides[0]),
                )
                out = _ReconResultC()
                rc = lib.stereo_recon_pair(
                    ws_handle, ct.byref(item),
                    bundle["raw_l1"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_l2"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["raw_r1_eff"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_r2_eff"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["valid_l_u8"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    bundle["valid_r_u8_eff"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    rw, rh,
                    bundle["Q"].ctypes.data_as(ct.POINTER(ct.c_double)),
                    ct.byref(rcfg),
                    ct.byref(out),
                    1 if pin_big_cores else 0,
                )
                if rc == 0:
                    try:
                        return self._unpack_native_result(out)
                    finally:
                        lib.stereo_recon_free_results(ct.byref(out), 1)
            except Exception:
                pass

        if self.cfg.subpixel_method!="legacy" or self.cfg.quality_matching:
            raise RuntimeError("所选亚像素算法需要新版 C++ 重建库")
        # Fixed-point CV_16SC2 remap fused with sensor unrotation (zero intermediate rotate copy)
        rect_l = cv2.remap(img_l_raw, bundle["raw_l1"], bundle["raw_l2"], cv2.INTER_LINEAR)
        rect_r = cv2.remap(img_r_raw, bundle["raw_r1_eff"], bundle["raw_r2_eff"], cv2.INTER_LINEAR)

        peaks_l = _extract_row_peaks(rect_l, bundle["valid_l"], self.cfg, radius=bundle["radius"])
        peaks_r = _extract_row_peaks(rect_r, bundle["valid_r_u8_eff"].view(np.bool_), self.cfg, radius=bundle["radius"])

        rows_cands: List[Tuple[int, List[Tuple[float, float, float, float]]]] = []
        disp_min, disp_max = bundle["disp_min"], bundle["disp_max"]
        for y in sorted(peaks_l.keys() & peaks_r.keys()):
            cands_l = peaks_l[y]
            cands_r = peaks_r[y]
            row_pairs: List[Tuple[float, float, float, float]] = []  # (xl, disp, avg_i, score)
            for xl, il in cands_l:
                for xr, ir in cands_r:
                    disp = xl - xr
                    if not (disp_min <= disp <= disp_max):
                        continue
                    ratio = min(il, ir) / max(il, ir)
                    if ratio < self.cfg.intensity_ratio_min:
                        continue
                    score = min(il, ir) * ratio
                    row_pairs.append((xl, disp, 0.5 * (il + ir), score))
            if row_pairs:
                rows_cands.append((y, row_pairs))

        if not rows_cands:
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32)

        # Continuity-constrained 1D Viterbi/DP matching across active rows to suppress specular reflections
        jump_tol = float(bundle["jump_tol"])
        ref_score = max(20.0, float(np.median([max(c[3] for c in cands) for _, cands in rows_cands])))
        backptrs: List[List[int]] = []
        prev_y = rows_cands[0][0]
        prev_cands = rows_cands[0][1]
        prev_dp = [c[3] / ref_score for c in prev_cands]
        backptrs.append([-1] * len(prev_cands))

        for y, cands in rows_cands[1:]:
            dy = y - prev_y
            cur_dp: List[float] = []
            cur_bp: List[int] = []
            if dy <= 6 and jump_tol > 0:
                for _, d_c, _, sc in cands:
                    base = sc / ref_score
                    best_val = -1e9
                    best_idx = 0
                    for idx_p, p_cand in enumerate(prev_cands):
                        dd = abs(d_c - p_cand[1])
                        trans = (1.2 * (1.0 - 0.5 * dd / max(1.0, jump_tol))) if dd <= jump_tol else -2.2
                        val = prev_dp[idx_p] + trans + base
                        if val > best_val:
                            best_val = val
                            best_idx = idx_p
                    cur_dp.append(best_val)
                    cur_bp.append(best_idx)
            else:
                best_idx = int(np.argmax(prev_dp))
                best_prev = prev_dp[best_idx]
                for _, _, _, sc in cands:
                    cur_dp.append(best_prev + sc / ref_score)
                    cur_bp.append(best_idx)
            prev_y = y
            prev_cands = cands
            prev_dp = cur_dp
            backptrs.append(cur_bp)

        chosen_idx = [0] * len(rows_cands)
        chosen_idx[-1] = int(np.argmax(prev_dp))
        for i in range(len(rows_cands) - 1, 0, -1):
            chosen_idx[i - 1] = backptrs[i][chosen_idx[i]]

        matched_rows: List[Tuple[int, float, float, float]] = []
        for i, (y, cands) in enumerate(rows_cands):
            xl, disp, avg_i, _ = cands[chosen_idx[i]]
            matched_rows.append((y, xl, disp, avg_i))

        # Keep only smooth connected laser segments (>= min_segment_points) to kill isolated glints & edge bridges
        min_seg = max(1, int(self.cfg.min_segment_points))
        max_slope = float(bundle["max_slope"])
        if len(matched_rows) >= min_seg and max_slope > 0:
            kept: List[Tuple[int, float, float, float]] = []
            seg: List[Tuple[int, float, float, float]] = [matched_rows[0]]
            for item in matched_rows[1:]:
                py, _, pd, _ = seg[-1]
                cy, _, cd, _ = item
                dy_row = cy - py
                if dy_row <= 3 and abs(cd - pd) <= max_slope * max(1, dy_row):
                    seg.append(item)
                else:
                    if len(seg) >= min_seg:
                        kept.extend(seg)
                    seg = [item]
            if len(seg) >= min_seg:
                kept.extend(seg)
            matched_rows = kept
        elif len(matched_rows) < min_seg:
            matched_rows = []

        if not matched_rows:
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32)

        arr = np.array(matched_rows, dtype=np.float32)
        uvd = np.stack([arr[:, 1], arr[:, 0], arr[:, 2]], axis=1).reshape(-1, 1, 3)
        xyz = cv2.perspectiveTransform(uvd, bundle["Q"]).reshape(-1, 3).astype(np.float32)
        intens = arr[:, 3]

        valid_z = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] >= self.cfg.z_min_m) & (xyz[:, 2] <= self.cfg.z_max_m)
        return xyz[valid_z], intens[valid_z]

    def rot_size_for_dims(self, w_raw: int, h_raw: int) -> Tuple[int, int]:
        """Return rotated (width, height) given raw sensor dimensions."""
        return (int(h_raw), int(w_raw)) if self.rotate_left.lower() in ("cw90", "ccw90") else (int(w_raw), int(h_raw))

    def create_native_workspace(self, size: Tuple[int, int]) -> Optional[int]:
        """Allocate reusable C++ workspace handle for zero-GIL streaming workers."""
        if not use_native_recon_backend():
            return None
        try:
            lib = _load_recon_library()
            return int(lib.stereo_recon_ws_create(int(size[0]), int(size[1]))) or None
        except Exception:
            return None

    def destroy_native_workspace(self, handle: Optional[int]) -> None:
        """Free a previously allocated C++ workspace handle."""
        if handle:
            try:
                _load_recon_library().stereo_recon_ws_destroy(handle)
            except Exception:
                pass

    def reconstruct_pairs_batch(
        self,
        pairs: List[Tuple[np.ndarray, np.ndarray]],
        *,
        roi: Optional[Dict[str, Any]] = None,
        num_threads: Optional[int] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Reconstruct a batch of raw stereo pairs in parallel via zero-GIL C++ or Python fallback."""
        if not pairs:
            return []
        bundle = self.get_bundle(self._rot_size(pairs[0][0]), roi=roi)
        if use_native_recon_backend():
            try:
                lib = _load_recon_library()
                n = len(pairs)
                kept_refs = []
                items = (_ReconBatchItemC * n)()
                for i, (gl, gr) in enumerate(pairs):
                    gl_u8, gr_u8 = self._ensure_u8_pair(gl, gr)
                    kept_refs.append((gl_u8, gr_u8))
                    items[i] = _ReconBatchItemC(
                        gl_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                        gr_u8.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                        int(gl_u8.shape[1]), int(gl_u8.shape[0]), int(gl_u8.strides[0]),
                        int(gr_u8.shape[1]), int(gr_u8.shape[0]), int(gr_u8.strides[0]),
                    )
                res = (_ReconResultC * n)()
                rw, rh = bundle["size"]
                rcfg = self._build_native_config(bundle)
                nw = int(num_threads) if num_threads else min(8, max(1, os.cpu_count() or 4))
                rc = lib.stereo_recon_batch(
                    items, n,
                    bundle["raw_l1"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_l2"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["raw_r1_eff"].ctypes.data_as(ct.POINTER(ct.c_int16)),
                    bundle["raw_r2_eff"].ctypes.data_as(ct.POINTER(ct.c_uint16)),
                    bundle["valid_l_u8"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    bundle["valid_r_u8_eff"].ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    rw, rh,
                    bundle["Q"].ctypes.data_as(ct.POINTER(ct.c_double)),
                    ct.byref(rcfg),
                    nw,
                    res,
                )
                if rc == 0:
                    try:
                        return [self._unpack_native_result(res[i]) for i in range(n)]
                    finally:
                        lib.stereo_recon_free_results(res, n)
            except Exception:
                pass
        return [self.reconstruct_pair(gl, gr, roi=roi) for gl, gr in pairs]

    def finalize_reconstruction(
        self,
        scan_dir: str,
        all_pts: List[np.ndarray],
        all_int: List[np.ndarray],
        frame_counts: List[int],
        *,
        elapsed_s: float,
        out_ply: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merge frame point chunks, apply optional voxel filter, write PLY and summary JSON."""
        if all_pts:
            pts_merged = np.vstack(all_pts)
            int_merged = np.concatenate(all_int)
        else:
            pts_merged = np.empty((0, 3), dtype=np.float32)
            int_merged = np.empty((0,), dtype=np.float32)

        raw_count = int(len(pts_merged))
        if self.cfg.voxel_size_m > 0 and raw_count > 0:
            pts_merged, int_merged = voxel_downsample(pts_merged, int_merged, self.cfg.voxel_size_m)

        ply_path = out_ply or os.path.join(scan_dir, "pointcloud.ply")
        write_ply_xyzrgb(ply_path, pts_merged, int_merged)

        z_range = [float(pts_merged[:, 2].min()), float(pts_merged[:, 2].max())] if len(pts_merged) > 0 else [0.0, 0.0]
        summary = {
            "scan_dir": os.path.abspath(scan_dir),
            "calib_npz": self.calib_npz_path,
            "ply_path": os.path.abspath(ply_path),
            "frames_processed": len(frame_counts),
            "frames_with_laser": sum(1 for c in frame_counts if c > 0),
            "frame_point_counts": frame_counts,
            "epipolar_dy_full_px": round(self._dy_full_px, 2),
            "calib_drift_warning": (
                f"检测到右目相对标定垂直偏移 {self._dy_full_px:+.1f} px (全幅)，已自动行对齐；建议重新标定相机"
                if abs(self._dy_full_px) >= 4.0
                else None
            ),
            "raw_points": raw_count,
            "final_points": int(len(pts_merged)),
            "z_range_m": [round(v, 4) for v in z_range],
            "elapsed_s": round(float(elapsed_s), 3),
            "extract_config": asdict(self.cfg),
        }
        os.makedirs(scan_dir, exist_ok=True)
        with open(os.path.join(scan_dir, "reconstruct_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    def reconstruct_scan_dir(
        self,
        scan_dir: str,
        out_ply: Optional[str] = None,
        pairs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        roi: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Reconstruct 3D point cloud from synchronized pairs in RAM (if given) or left/right PNGs."""
        t0 = time.monotonic()
        if roi is None:
            manifest_path = os.path.join(scan_dir, "manifest.json")
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                    if isinstance(mdata.get("camera_roi"), dict):
                        roi = mdata["camera_roi"]
                    elif isinstance(mdata.get("camera_config"), dict):
                        cc = mdata["camera_config"]
                        if cc.get("roi_width") is not None or cc.get("roi_height") is not None:
                            roi = cc
                except Exception:
                    pass
        use_mem = pairs is not None and len(pairs) > 0
        if use_mem:
            assert pairs is not None
            n_frames = len(pairs)
            left_files: List[str] = []
            right_files: List[str] = []
        else:
            left_files = sorted(glob.glob(os.path.join(scan_dir, "left", "*.png")))
            right_files = sorted(glob.glob(os.path.join(scan_dir, "right", "*.png")))
            if not left_files or len(left_files) != len(right_files):
                raise RuntimeError(f"在 {scan_dir} 中未找到数量匹配的 left/*.png 与 right/*.png")
            n_frames = len(left_files)

        if self.cfg.epipolar_dy_px is None:
            sample_idxs = np.linspace(0, n_frames - 1, min(16, n_frames), dtype=int)
            sample_pairs = []
            for idx in sample_idxs:
                if use_mem:
                    assert pairs is not None
                    gl, gr = pairs[int(idx)]
                else:
                    gl = cv2.imread(left_files[int(idx)], cv2.IMREAD_GRAYSCALE)
                    gr = cv2.imread(right_files[int(idx)], cv2.IMREAD_GRAYSCALE)
                if gl is not None and gr is not None:
                    sample_pairs.append((gl, gr))
            dy_est = self.estimate_epipolar_dy(sample_pairs, roi=roi)
            self.set_epipolar_dy(dy_est)
        else:
            self.set_epipolar_dy(float(self.cfg.epipolar_dy_px))

        # Pre-warm bundle before spawning worker threads so CV_16SC2 tables are built once
        if use_mem:
            assert pairs is not None
            self.get_bundle(self._rot_size(pairs[0][0]), roi=roi)
        else:
            g0 = cv2.imread(left_files[0], cv2.IMREAD_GRAYSCALE)
            if g0 is not None:
                self.get_bundle(self._rot_size(g0), roi=roi)

        all_pts: List[np.ndarray] = []
        all_int: List[np.ndarray] = []
        frame_counts: List[int] = []

        if use_native_recon_backend():
            batch_workers = min(8, max(1, os.cpu_count() or 4))
            chunk_sz = 64
            if use_mem:
                assert pairs is not None
                for start in range(0, n_frames, chunk_sz):
                    chunk = pairs[start : start + chunk_sz]
                    res_list = self.reconstruct_pairs_batch(chunk, roi=roi, num_threads=batch_workers)
                    for pts, intens in res_list:
                        frame_counts.append(int(len(pts)))
                        if len(pts) > 0:
                            all_pts.append(pts)
                            all_int.append(intens)
            else:
                def _load_pair(paths: Tuple[str, str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
                    gl = cv2.imread(paths[0], cv2.IMREAD_GRAYSCALE)
                    gr = cv2.imread(paths[1], cv2.IMREAD_GRAYSCALE)
                    return (gl, gr) if (gl is not None and gr is not None) else None

                prev_cv_threads = cv2.getNumThreads()
                cv2.setNumThreads(1)
                try:
                    with ThreadPoolExecutor(max_workers=min(4, max(1, os.cpu_count() or 4))) as io_pool:
                        for start in range(0, n_frames, chunk_sz):
                            path_chunk = list(zip(left_files[start : start + chunk_sz], right_files[start : start + chunk_sz]))
                            loaded = [p for p in io_pool.map(_load_pair, path_chunk) if p is not None]
                            if not loaded:
                                continue
                            res_list = self.reconstruct_pairs_batch(loaded, roi=roi, num_threads=batch_workers)
                            for pts, intens in res_list:
                                frame_counts.append(int(len(pts)))
                                if len(pts) > 0:
                                    all_pts.append(pts)
                                    all_int.append(intens)
                finally:
                    cv2.setNumThreads(prev_cv_threads)
        else:
            def _process_mem(pair: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
                return self.reconstruct_pair(pair[0], pair[1], roi=roi)

            def _process_path(pair_paths: Tuple[str, str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
                lp, rp = pair_paths
                gl = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
                gr = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
                if gl is None or gr is None:
                    return None
                return self.reconstruct_pair(gl, gr, roi=roi)

            # Avoid OpenCV internal thread oversubscription across ThreadPoolExecutor workers
            prev_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            workers = min(6, max(1, os.cpu_count() or 4))
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    it = (
                        pool.map(_process_mem, pairs)  # type: ignore[arg-type]
                        if use_mem
                        else pool.map(_process_path, zip(left_files, right_files))
                    )
                    for res in it:
                        if res is None:
                            continue
                        pts, intens = res
                        frame_counts.append(int(len(pts)))
                        if len(pts) > 0:
                            all_pts.append(pts)
                            all_int.append(intens)
            finally:
                cv2.setNumThreads(prev_cv_threads)

        return self.finalize_reconstruction(
            scan_dir,
            all_pts,
            all_int,
            frame_counts,
            elapsed_s=time.monotonic() - t0,
            out_ply=out_ply,
        )
