"""ChArUco detection, hand-held capture gating, and stereo calibration engine."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CharucoSpec:
    """Physical ChArUco board definition (default: user's 8x11, 24mm/18mm DICT_4X4 legacy board)."""

    squares_x: int = 11
    squares_y: int = 8
    square_length_m: float = 0.024
    marker_length_m: float = 0.018
    dictionary_id: int = cv2.aruco.DICT_4X4_50
    legacy_pattern: bool = True


def create_charuco_detector(spec: CharucoSpec = CharucoSpec()):
    """Create (board, detector) configured for the specified ChArUco board."""
    dictionary = cv2.aruco.getPredefinedDictionary(spec.dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y),
        spec.square_length_m,
        spec.marker_length_m,
        dictionary,
    )
    if spec.legacy_pattern and hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(True)
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


@dataclass
class StereoDetection:
    """Detected ChArUco corners and pose descriptors for one synchronized pair."""

    left_corners: Optional[np.ndarray]
    left_ids: Optional[np.ndarray]
    right_corners: Optional[np.ndarray]
    right_ids: Optional[np.ndarray]
    common_ids: np.ndarray
    left_common: np.ndarray
    right_common: np.ndarray
    sharpness_left: float
    sharpness_right: float
    centroid_norm: Tuple[float, float]
    span_norm: float
    tilt_deg: float

    @property
    def num_common(self) -> int:
        return int(len(self.common_ids))


def _laplacian_sharpness(gray: np.ndarray, corners: np.ndarray) -> float:
    """Compute focus score around the detected board bounding box."""
    if corners is None or len(corners) < 4:
        return 0.0
    pts = corners.reshape(-1, 2)
    h, w = gray.shape[:2]
    x0 = max(0, int(np.min(pts[:, 0])) - 20)
    y0 = max(0, int(np.min(pts[:, 1])) - 20)
    x1 = min(w, int(np.max(pts[:, 0])) + 20)
    y1 = min(h, int(np.max(pts[:, 1])) + 20)
    roi = gray[y0:y1, x0:x1]
    if roi.size < 100:
        return 0.0
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def detect_stereo_charuco(
    gray_l: np.ndarray,
    gray_r: np.ndarray,
    detector,
) -> StereoDetection:
    """Detect ChArUco corners in both images and match common corner IDs."""
    c_l, id_l, _, _ = detector.detectBoard(gray_l)
    c_r, id_r, _, _ = detector.detectBoard(gray_r)

    if id_l is None or id_r is None or len(id_l) < 6 or len(id_r) < 6:
        return StereoDetection(
            left_corners=c_l,
            left_ids=id_l,
            right_corners=c_r,
            right_ids=id_r,
            common_ids=np.empty((0,), dtype=np.int32),
            left_common=np.empty((0, 1, 2), dtype=np.float32),
            right_common=np.empty((0, 1, 2), dtype=np.float32),
            sharpness_left=0.0,
            sharpness_right=0.0,
            centroid_norm=(0.5, 0.5),
            span_norm=0.0,
            tilt_deg=0.0,
        )

    map_l = {int(cid): c_l[idx] for idx, cid in enumerate(id_l.flatten())}
    map_r = {int(cid): c_r[idx] for idx, cid in enumerate(id_r.flatten())}
    common = sorted(set(map_l.keys()) & set(map_r.keys()))
    if not common:
        return StereoDetection(
            left_corners=c_l,
            left_ids=id_l,
            right_corners=c_r,
            right_ids=id_r,
            common_ids=np.empty((0,), dtype=np.int32),
            left_common=np.empty((0, 1, 2), dtype=np.float32),
            right_common=np.empty((0, 1, 2), dtype=np.float32),
            sharpness_left=0.0,
            sharpness_right=0.0,
            centroid_norm=(0.5, 0.5),
            span_norm=0.0,
            tilt_deg=0.0,
        )

    pts_l = np.array([map_l[i] for i in common], dtype=np.float32).reshape(-1, 1, 2)
    pts_r = np.array([map_r[i] for i in common], dtype=np.float32).reshape(-1, 1, 2)
    h, w = gray_l.shape[:2]
    flat_l = pts_l.reshape(-1, 2)
    cx = float(np.mean(flat_l[:, 0]) / w)
    cy = float(np.mean(flat_l[:, 1]) / h)
    span_x = float((np.max(flat_l[:, 0]) - np.min(flat_l[:, 0])) / w)
    span_y = float((np.max(flat_l[:, 1]) - np.min(flat_l[:, 1])) / h)
    span = math.hypot(span_x, span_y)

    # Rough board orientation/aspect proxy via PCA for pose diversity check
    centered = flat_l - np.mean(flat_l, axis=0)
    cov = np.cov(centered.T) if len(centered) >= 3 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    tilt = math.degrees(math.atan2(eigvecs[1, -1], eigvecs[0, -1]))

    return StereoDetection(
        left_corners=c_l,
        left_ids=id_l,
        right_corners=c_r,
        right_ids=id_r,
        common_ids=np.array(common, dtype=np.int32),
        left_common=pts_l,
        right_common=pts_r,
        sharpness_left=_laplacian_sharpness(gray_l, pts_l),
        sharpness_right=_laplacian_sharpness(gray_r, pts_r),
        centroid_norm=(cx, cy),
        span_norm=span,
        tilt_deg=tilt,
    )


def corner_motion_px(prev: StereoDetection, curr: StereoDetection) -> float:
    """Measure median pixel shift across shared ChArUco corners between consecutive frames."""
    common = np.intersect1d(prev.common_ids, curr.common_ids)
    if len(common) < 8:
        return 999.0
    p_map = {int(cid): prev.left_common[i, 0] for i, cid in enumerate(prev.common_ids)}
    c_map = {int(cid): curr.left_common[i, 0] for i, cid in enumerate(curr.common_ids)}
    dists = [float(np.linalg.norm(c_map[int(i)] - p_map[int(i)])) for i in common]
    return float(np.median(dists))


def is_pose_novel(det: StereoDetection, accepted: List[StereoDetection]) -> bool:
    """Check if the current board position/scale/tilt adds spatial diversity."""
    if not accepted:
        return True
    for prev in accepted:
        dc = math.hypot(det.centroid_norm[0] - prev.centroid_norm[0], det.centroid_norm[1] - prev.centroid_norm[1])
        ds = abs(det.span_norm - prev.span_norm)
        da = abs((det.tilt_deg - prev.tilt_deg + 90.0) % 180.0 - 90.0)
        if dc < 0.08 and ds < 0.06 and da < 12.0:
            return False
    return True


def _calibration_flags() -> int:
    return 0


ROTATE_CODES = {
    "none": None,
    "cw90": cv2.ROTATE_90_CLOCKWISE,
    "ccw90": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}


def apply_rotation(img: np.ndarray, rot_name: str) -> np.ndarray:
    """Apply named 90-degree multiple rotation to align camera sensor orientation."""
    code = ROTATE_CODES.get(rot_name.lower())
    return img if code is None else cv2.rotate(img, code)


def run_stereo_calibration(
    samples: List[StereoDetection],
    image_size: Tuple[int, int],
    board,
    out_dir: str,
    *,
    prune_outliers: bool = True,
    rectify_alpha: float = 0.5,
    rotate_left: str = "none",
    rotate_right: str = "none",
) -> Dict[str, Any]:
    """Compute intrinsics, stereo extrinsics, and rectification maps from captured samples."""
    os.makedirs(out_dir, exist_ok=True)
    all_obj = board.getChessboardCorners().astype(np.float32)

    # Individual intrinsic calibration uses ALL corners seen by each camera
    obj_l = [all_obj[s.left_ids.flatten()] for s in samples if s.left_ids is not None and len(s.left_ids) >= 12]
    img_l = [s.left_corners.reshape(-1, 1, 2).astype(np.float32) for s in samples if s.left_ids is not None and len(s.left_ids) >= 12]
    obj_r = [all_obj[s.right_ids.flatten()] for s in samples if s.right_ids is not None and len(s.right_ids) >= 12]
    img_r = [s.right_corners.reshape(-1, 1, 2).astype(np.float32) for s in samples if s.right_ids is not None and len(s.right_ids) >= 12]

    rms_l, K_l, dist_l, _, _ = cv2.calibrateCamera(obj_l, img_l, image_size, None, None, flags=_calibration_flags())
    rms_r, K_r, dist_r, _, _ = cv2.calibrateCamera(obj_r, img_r, image_size, None, None, flags=_calibration_flags())

    # Stereo calibration uses common IDs per pair
    used_indices = [i for i, s in enumerate(samples) if s.num_common >= 12]
    obj_s = [all_obj[samples[i].common_ids] for i in used_indices]
    pts_l = [samples[i].left_common.astype(np.float32) for i in used_indices]
    pts_r = [samples[i].right_common.astype(np.float32) for i in used_indices]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K_l, dist_l, K_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
        obj_s,
        pts_l,
        pts_r,
        K_l,
        dist_l,
        K_r,
        dist_r,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    # Optional automatic outlier pruning if a single shaky pair inflated stereo RMS
    dropped_indices: List[int] = []
    if prune_outliers and rms_s > 0.6 and len(used_indices) > 12:
        per_pair_err = []
        for idx, o, pl, pr in zip(used_indices, obj_s, pts_l, pts_r):
            ok_l, rvec_l, tvec_l = cv2.solvePnP(o, pl, K_l, dist_l)
            if not ok_l:
                per_pair_err.append((999.0, idx))
                continue
            R_l, _ = cv2.Rodrigues(rvec_l)
            R_r = R @ R_l
            t_r = R @ tvec_l + T
            rvec_r, _ = cv2.Rodrigues(R_r)
            proj_l, _ = cv2.projectPoints(o, rvec_l, tvec_l, K_l, dist_l)
            proj_r, _ = cv2.projectPoints(o, rvec_r, t_r, K_r, dist_r)
            err = float(np.sqrt(0.5 * (np.mean((proj_l - pl) ** 2) + np.mean((proj_r - pr) ** 2))))
            per_pair_err.append((err, idx))
        per_pair_err.sort(reverse=True)
        worst_err, worst_idx = per_pair_err[0]
        if worst_err > max(0.8, rms_s * 1.5):
            kept = [i for i in used_indices if i != worst_idx]
            dropped_indices.append(worst_idx)
            obj_s2 = [all_obj[samples[i].common_ids] for i in kept]
            pts_l2 = [samples[i].left_common.astype(np.float32) for i in kept]
            pts_r2 = [samples[i].right_common.astype(np.float32) for i in kept]
            rms_s2, K_l, dist_l, K_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
                obj_s2, pts_l2, pts_r2, K_l, dist_l, K_r, dist_r, image_size,
                criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
            )
            if rms_s2 < rms_s:
                rms_s = rms_s2
                used_indices = kept

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K_l, dist_l, K_r, dist_r, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=rectify_alpha
    )
    map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, dist_l, R1, P1, image_size, cv2.CV_32FC1)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, dist_r, R2, P2, image_size, cv2.CV_32FC1)

    baseline_mm = float(np.linalg.norm(T) * 1000.0)
    rmat_euler_deg = [float(x) for x in cv2.RQDecomp3x3(R)[0]]

    npz_path = os.path.join(out_dir, "stereo_calib.npz")
    np.savez(
        npz_path,
        image_size=np.array(image_size, dtype=np.int32),
        rotate_left=np.array(rotate_left),
        rotate_right=np.array(rotate_right),
        rectify_alpha=np.array(rectify_alpha, dtype=np.float64),
        K_left=K_l,
        dist_left=dist_l,
        K_right=K_r,
        dist_right=dist_r,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        map_l1=map_l1,
        map_l2=map_l2,
        map_r1=map_r1,
        map_r2=map_r2,
    )

    summary = {
        "image_size": list(image_size),
        "rotate_left": rotate_left,
        "rotate_right": rotate_right,
        "rectify_alpha": rectify_alpha,
        "pairs_used": len(used_indices),
        "pairs_dropped": dropped_indices,
        "rms_left_px": round(float(rms_l), 4),
        "rms_right_px": round(float(rms_r), 4),
        "rms_stereo_px": round(float(rms_s), 4),
        "baseline_mm": round(baseline_mm, 3),
        "T_m": [round(float(x), 6) for x in T.flatten()],
        "relative_euler_deg": [round(float(x), 3) for x in rmat_euler_deg],
        "K_left": K_l.tolist(),
        "dist_left": dist_l.flatten().tolist(),
        "K_right": K_r.tolist(),
        "dist_right": dist_r.flatten().tolist(),
        "R": R.tolist(),
        "P1": P1.tolist(),
        "P2": P2.tolist(),
        "Q": Q.tolist(),
        "npz_path": npz_path,
    }
    json_path = os.path.join(out_dir, "stereo_calib.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


CALIB_ZONES: Dict[Tuple[int, int], str] = {
    (0, 0): "左上角",
    (1, 0): "正上方",
    (2, 0): "右上角",
    (0, 1): "左侧",
    (1, 1): "正中间",
    (2, 1): "右侧",
    (0, 2): "左下角",
    (1, 2): "正下方",
    (2, 2): "右下角",
}


def compute_grid_counts(accepted: List[StereoDetection]) -> Tuple[Dict[Tuple[int, int], int], str]:
    """Compute 3x3 board coverage counts and the next placement guidance hint."""
    counts = {k: 0 for k in CALIB_ZONES}
    for s in accepted:
        gx = min(2, max(0, int(s.centroid_norm[0] * 3)))
        gy = min(2, max(0, int(s.centroid_norm[1] * 3)))
        counts[(gx, gy)] += 1
    target = min(counts, key=lambda k: counts[k])
    if len(accepted) >= 10 and min(counts.values()) >= 1:
        hint = "请倾斜角度或前后改变距离（近/远各拍几张）"
    else:
        hint = f"请移动标定板至 -> {CALIB_ZONES[target]}"
    return counts, hint


def grid_guidance(accepted: List[StereoDetection]) -> str:
    """Return user-facing guidance text for the next board placement."""
    return compute_grid_counts(accepted)[1]


def center_sharpness(gray: np.ndarray, box: int = 480) -> float:
    """Compute Laplacian variance in the central ROI as a lens-focus sharpness metric."""
    h, w = gray.shape[:2]
    bw = min(box, w)
    bh = min(box, h)
    x0, y0 = max(0, w // 2 - bw // 2), max(0, h // 2 - bh // 2)
    roi = gray[y0 : y0 + bh, x0 : x0 + bw]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def draw_charuco_safe(vis: np.ndarray, corners: Optional[np.ndarray], ids: Optional[np.ndarray]) -> None:
    """Safely draw ChArUco corners regardless of OpenCV empty/1D corner array shapes."""
    if corners is None or ids is None:
        return
    c_arr = np.asarray(corners, dtype=np.float32)
    i_arr = np.asarray(ids, dtype=np.int32)
    if c_arr.size < 2 or i_arr.size == 0:
        return
    n = min(c_arr.size // 2, i_arr.size)
    cv2.aruco.drawDetectedCornersCharuco(
        vis,
        c_arr.reshape(-1, 1, 2)[:n],
        i_arr.reshape(-1, 1)[:n],
        (0, 220, 255),
    )


def render_calib_preview_bgr(
    img_l: np.ndarray,
    img_r: np.ndarray,
    det: StereoDetection,
    accepted: List[StereoDetection],
    *,
    focus_aid: bool = False,
    flash: bool = False,
    display_width: int = 1220,
) -> np.ndarray:
    """Render side-by-side stereo preview BGR image with ChArUco corners and accepted centroids."""
    vis_l = cv2.cvtColor(img_l, cv2.COLOR_GRAY2BGR)
    vis_r = cv2.cvtColor(img_r, cv2.COLOR_GRAY2BGR)

    if focus_aid:
        for vis, raw in ((vis_l, img_l), (vis_r, img_r)):
            vis[raw >= 252] = (0, 0, 255)
            h, w = raw.shape[:2]
            cx, cy = w // 2, h // 2
            half = min(240, max(16, min(w, h) // 4))
            cv2.rectangle(vis, (cx - half, cy - half), (cx + half, cy + half), (0, 255, 180), 3)
            cv2.line(vis, (cx - 30, cy), (cx + 30, cy), (0, 255, 180), 2)
            cv2.line(vis, (cx, cy - 30), (cx, cy + 30), (0, 255, 180), 2)

    draw_charuco_safe(vis_l, det.left_corners, det.left_ids)
    draw_charuco_safe(vis_r, det.right_corners, det.right_ids)

    for pt in det.left_common.reshape(-1, 2):
        cv2.circle(vis_l, (int(round(pt[0])), int(round(pt[1]))), 8, (0, 255, 0), 2)
    for pt in det.right_common.reshape(-1, 2):
        cv2.circle(vis_r, (int(round(pt[0])), int(round(pt[1]))), 8, (0, 255, 0), 2)

    h, w = vis_l.shape[:2]
    for s in accepted:
        cv2.circle(vis_l, (int(s.centroid_norm[0] * w), int(s.centroid_norm[1] * h)), 18, (255, 160, 0), -1)

    combo = np.hstack([vis_l, vis_r])
    scale = min(1.0, float(display_width) / combo.shape[1])
    if scale < 1.0:
        combo = cv2.resize(combo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if flash:
        cv2.rectangle(combo, (0, 0), (combo.shape[1] - 1, combo.shape[0] - 1), (0, 255, 0), 10)
    return combo


def build_rectified_vis_rgb(img_l: np.ndarray, img_r: np.ndarray, npz_path: str, max_width: int = 1280) -> np.ndarray:
    """Create RGB side-by-side rectified comparison image with horizontal epipolar lines."""
    with np.load(npz_path) as data:
        rect_l = cv2.remap(img_l, data["map_l1"], data["map_l2"], cv2.INTER_LINEAR)
        rect_r = cv2.remap(img_r, data["map_r1"], data["map_r2"], cv2.INTER_LINEAR)
    vis = cv2.cvtColor(np.hstack([rect_l, rect_r]), cv2.COLOR_GRAY2RGB)
    for y in range(40, vis.shape[0], 80):
        cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 80), 2)
    scale = min(1.0, float(max_width) / vis.shape[1])
    if scale < 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return vis


def apply_calibration_files(npz_path: str, apply_target: str) -> None:
    """Back up existing calibration target and atomically copy npz + sibling json into place."""
    if not npz_path or not os.path.exists(npz_path):
        raise FileNotFoundError(f"标定文件不存在: {npz_path}")
    if not apply_target:
        raise ValueError("未指定目标标定路径")
    os.makedirs(os.path.dirname(os.path.abspath(apply_target)), exist_ok=True)
    if os.path.exists(apply_target):
        shutil.copy2(apply_target, apply_target + ".bak")
    shutil.copy2(npz_path, apply_target)
    json_src = os.path.join(os.path.dirname(os.path.abspath(npz_path)), "stereo_calib.json")
    json_dst = os.path.join(os.path.dirname(os.path.abspath(apply_target)), "stereo_calib.json")
    if os.path.exists(json_src) and os.path.abspath(json_src) != os.path.abspath(json_dst):
        shutil.copy2(json_src, json_dst)
