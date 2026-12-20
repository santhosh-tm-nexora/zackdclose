"""Deterministic local computer-vision analysis and image-only frame selection.

All metrics in this module are computed locally using OpenCV, NumPy, Pillow, and
FFprobe. No network or Gemini API calls are performed.

Disclaimer: Dense optical flow, sparse feature tracking, and 2D affine/homography
registration estimate 2D screen-space pixel motion between consecutive frames.
They do not recover exact 3D camera intrinsics, extrinsics, or world-space
3D camera coordinates.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import FFMPEG, FFPROBE  # noqa: F401 - exported for module contract
from zackdclose.media import probe

DISCLAIMER = (
    "Optical flow and 2D feature registration metrics are measured locally as "
    "2D screen-space pixel motion estimates between consecutive frames; they "
    "do not represent exact 3D camera coordinates or creator API payloads."
)

REFERENCE_NORM_WIDTH = 1080.0


def _safe_float(value: float, digits: int = 6) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return round(float(value), digits)


def _resize_work(frame_bgr: np.ndarray, work_width: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= work_width:
        return frame_bgr
    scale = work_width / float(w)
    new_h = max(2, int(round(h * scale)))
    if new_h % 2:
        new_h += 1
    return cv2.resize(frame_bgr, (int(work_width), new_h), interpolation=cv2.INTER_AREA)


def _hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute an L1-normalized 3D HSV color histogram (sum == 1.0)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 1e-9:
        hist /= total
    return hist


def _ssim_gray(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Wang et al. 11x11 Gaussian SSIM on uint8/float grayscale images."""
    x = img1.astype(np.float32)
    y = img2.astype(np.float32)
    if x.shape != y.shape or x.size == 0:
        return 0.0
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ksize = (11, 11)
    sigma = 1.5
    mu_x = cv2.GaussianBlur(x, ksize, sigma)
    mu_y = cv2.GaussianBlur(y, ksize, sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = np.maximum(0.0, cv2.GaussianBlur(x * x, ksize, sigma) - mu_x2)
    sig_y2 = np.maximum(0.0, cv2.GaussianBlur(y * y, ksize, sigma) - mu_y2)
    sig_xy = cv2.GaussianBlur(x * y, ksize, sigma) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    val = float(np.mean(num / (den + 1e-12)))
    return max(-1.0, min(1.0, val))


def _tenengrad_sharpness(gray: np.ndarray) -> float:
    """Compute Sobel gradient energy (Tenengrad) as a noise-tolerant sharpness metric."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def _analyze_overlay_clutter(frame_bgr: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    """Detect burned-in captions, top HUD counters, and synthetic graphic overlays.

    Specifically targets white/near-white text cores bordered by dark outlines
    so natural sharp terrain (desert rocks, grass) is not penalized and motion-
    blurred frames carrying burned-in captions are NOT falsely rewarded.

    Returns clutter scores in [0.0, 1.0] (LOWER = cleaner plate) and
    `cleanliness_score = 1.0 - overlay_clutter_score` (HIGHER = cleaner plate).
    """
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return {
            "overlay_clutter_score": 0.0,
            "cleanliness_score": 1.0,
            "caption_band_score": 0.0,
            "top_hud_score": 0.0,
            "graphic_overlay_score": 0.0,
            "is_scope_matte": False,
            "zones_detected": [],
        }

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Outlined white caption/HUD glyphs: bright achromatic core adjacent to dark border.
    bright_core = ((v_ch >= 205) & (s_ch <= 60)).astype(np.uint8)
    dark_border = (v_ch <= 65).astype(np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    dark_near = cv2.dilate(dark_border, k5, iterations=1)
    outlined_text = (bright_core > 0) & (dark_near > 0)

    # Bottom caption safe band (68%..88% H, 10%..90% W)
    cap_y0, cap_y1 = int(h * 0.68), max(int(h * 0.68) + 2, int(h * 0.88))
    cap_x0, cap_x1 = int(w * 0.10), max(int(w * 0.10) + 2, int(w * 0.90))
    cap_density = float(np.mean(outlined_text[cap_y0:cap_y1, cap_x0:cap_x1]))
    caption_band_score = min(1.0, cap_density * 22.0)

    # Top HUD counter band (5%..24% H, 15%..85% W)
    top_y0, top_y1 = int(h * 0.05), max(int(h * 0.05) + 2, int(h * 0.24))
    top_x0, top_x1 = int(w * 0.15), max(int(w * 0.15) + 2, int(w * 0.85))
    top_density = float(np.mean(outlined_text[top_y0:top_y1, top_x0:top_x1]))
    top_hud_score = min(1.0, top_density * 24.0)

    # Mid-screen callout text (e.g. '2.2 MILES', '20 m', 'SNIPER', 'YOU')
    mid_y0, mid_y1 = int(h * 0.30), max(int(h * 0.30) + 2, int(h * 0.68))
    mid_density = float(np.mean(outlined_text[mid_y0:mid_y1, cap_x0:cap_x1]))
    mid_text_score = min(1.0, mid_density * 26.0)

    # Synthetic graphic overlays: saturated red/coral arrows or bright yellow trajectory arcs
    red_graphic = ((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 150) & (v_ch >= 155)
    yellow_graphic = (h_ch >= 18) & (h_ch <= 34) & (s_ch >= 165) & (v_ch >= 185)
    graphic_density = float(np.mean((red_graphic | yellow_graphic)[int(h * 0.18) : int(h * 0.72), :]))
    arrow_score = min(1.0, graphic_density * 28.0) if 0.001 <= graphic_density <= 0.22 else 0.0

    # Circular black scope vignette/matte vs orbital Earth globe in space:
    # Both have 4 dark corners + bright center, but a sniper scope has dark
    # horizontal/vertical crosshair lines cutting across the bright center.
    ch_h = max(2, int(h * 0.12))
    ch_w = max(2, int(w * 0.12))
    corners = [
        gray[:ch_h, :ch_w],
        gray[:ch_h, w - ch_w :],
        gray[h - ch_h :, :ch_w],
        gray[h - ch_h :, w - ch_w :],
    ]
    corner_max_mean = max(float(np.mean(c)) for c in corners)
    center_mean = float(np.mean(gray[int(h * 0.32) : int(h * 0.68), int(w * 0.25) : int(w * 0.75)]))
    cy, cx = h // 2, w // 2
    band_x0, band_x1 = int(w * 0.12), int(w * 0.88)
    row_band = gray[max(0, cy - 3) : min(h, cy + 4), band_x0:band_x1]
    above_band = gray[max(0, cy - 22) : max(1, cy - 10), band_x0:band_x1]
    below_band = gray[min(h - 1, cy + 10) : min(h, cy + 22), band_x0:band_x1]
    min_row_in_center = float(np.min(np.mean(row_band, axis=1))) if row_band.size else 255.0
    surround_mean = 0.5 * (
        (float(np.mean(above_band)) if above_band.size else center_mean)
        + (float(np.mean(below_band)) if below_band.size else center_mean)
    )
    has_crosshair_bar = bool(surround_mean - min_row_in_center >= 32.0 and min_row_in_center < 95.0)
    is_scope_matte = bool(corner_max_mean < 14.0 and center_mean > 75.0 and has_crosshair_bar)
    scope_score = 0.55 if is_scope_matte else 0.0

    graphic_overlay_score = min(1.0, max(scope_score, 0.55 * mid_text_score + 0.45 * arrow_score))
    clutter = min(1.0, max(0.0, 0.45 * caption_band_score + 0.25 * top_hud_score + 0.30 * graphic_overlay_score))

    zones: list[str] = []
    if caption_band_score >= 0.18:
        zones.append("bottom_caption")
    if top_hud_score >= 0.18:
        zones.append("top_hud")
    if is_scope_matte:
        zones.append("scope_reticle_matte")
    if mid_text_score >= 0.18:
        zones.append("mid_callout_text")
    if arrow_score >= 0.18:
        zones.append("graphic_arrow_or_arc")

    return {
        "overlay_clutter_score": _safe_float(clutter, 5),
        "cleanliness_score": _safe_float(1.0 - clutter, 5),
        "caption_band_score": _safe_float(caption_band_score, 5),
        "top_hud_score": _safe_float(top_hud_score, 5),
        "graphic_overlay_score": _safe_float(graphic_overlay_score, 5),
        "is_scope_matte": is_scope_matte,
        "zones_detected": zones,
    }


def _overlay_score(gray: np.ndarray) -> float:
    """Legacy grayscale-only wrapper returning overlay clutter score in [0.0, 1.0]."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return float(_analyze_overlay_clutter(bgr, gray)["overlay_clutter_score"])


def _radial_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    rx = xs - cx
    ry = ys - cy
    norm = np.sqrt(rx * rx + ry * ry) + 1e-6
    return xs, ys, rx / norm, ry / norm


def _probe_meta(video_path: Path) -> dict[str, Any]:
    try:
        info = probe(video_path)
        fps = float(Fraction(info["fps"]))
        return {
            "fps": fps,
            "duration": float(info["seconds"]),
            "width": int(info["width"]),
            "height": int(info["height"]),
        }
    except Exception:
        return {}


def _robust_mad(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _zone_from_center(cx: float, cy: float) -> str:
    row = "upper" if cy < 0.36 else ("lower" if cy > 0.64 else "middle")
    col = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def _estimate_global_motion(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    orb: cv2.ORB,
    bf: cv2.BFMatcher,
) -> dict[str, Any]:
    """Separate 2D global camera motion from residual local subject motion via RANSAC.

    1. Shi-Tomasi corners + bidirectional pyramidal Lucas-Kanade tracking.
    2. ORB + BFMatcher fallback if LK yields < 6 tracks (e.g. fast whip pans).
    3. RANSAC similarity affine registration (`estimateAffinePartial2D`) +
       optional RANSAC homography check (`findHomography`).
    4. Dense optical-flow median fallback on featureless/synthetic frames.
    """
    h, w = gray.shape[:2]
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5

    good_p0: np.ndarray | None = None
    good_p1: np.ndarray | None = None
    lk_count = 0
    method = "dense_median_fallback"

    # Step 1: Shi-Tomasi + forward-backward Lucas-Kanade
    corners = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=180,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )
    if corners is not None and len(corners) >= 6:
        pts1, st_f, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray,
            corners,
            None,
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if pts1 is not None and st_f is not None:
            pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                gray,
                prev_gray,
                pts1,
                None,
                winSize=(15, 15),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if pts0_back is not None and st_b is not None:
                fb_err = np.linalg.norm((corners - pts0_back).reshape(-1, 2), axis=1)
                p1_flat = pts1.reshape(-1, 2)
                valid = (
                    (st_f.ravel() == 1)
                    & (st_b.ravel() == 1)
                    & (fb_err < 1.5)
                    & (p1_flat[:, 0] >= 0)
                    & (p1_flat[:, 0] < w)
                    & (p1_flat[:, 1] >= 0)
                    & (p1_flat[:, 1] < h)
                )
                lk_count = int(np.sum(valid))
                if lk_count >= 6:
                    good_p0 = corners[valid].reshape(-1, 1, 2).astype(np.float32)
                    good_p1 = pts1[valid].reshape(-1, 1, 2).astype(np.float32)
                    method = "lk_ransac_affine"

    # Step 2: ORB fallback for large displacements / whip pans
    if good_p0 is None:
        kp0, des0 = orb.detectAndCompute(prev_gray, None)
        kp1, des1 = orb.detectAndCompute(gray, None)
        if des0 is not None and des1 is not None and len(des0) >= 6 and len(des1) >= 6:
            knn = bf.knnMatch(des0, des1, k=2)
            matches = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            if len(matches) >= 6:
                good_p0 = np.float32([kp0[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                good_p1 = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                method = "orb_ransac_affine"

    # Step 3: RANSAC similarity affine registration (+ optional homography inlier ratio)
    affine_M: np.ndarray | None = None
    ransac_inlier_ratio = 0.0
    homography_inlier_ratio = 0.0

    if good_p0 is not None and good_p1 is not None and len(good_p0) >= 6:
        M, inliers = cv2.estimateAffinePartial2D(
            good_p0,
            good_p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=300,
            confidence=0.99,
        )
        if M is not None and inliers is not None and np.all(np.isfinite(M)):
            inlier_cnt = int(np.count_nonzero(inliers))
            sx = math.hypot(float(M[0, 0]), float(M[1, 0]))
            sy = math.hypot(float(M[0, 1]), float(M[1, 1]))
            sc = 0.5 * (sx + sy)
            if inlier_cnt >= 4 and 0.65 <= sc <= 1.55:
                affine_M = M.astype(np.float32)
                ransac_inlier_ratio = inlier_cnt / float(len(good_p0))

        if len(good_p0) >= 16:
            H, h_mask = cv2.findHomography(good_p0, good_p1, cv2.RANSAC, 3.0, maxIters=300)
            if H is not None and h_mask is not None:
                homography_inlier_ratio = int(np.count_nonzero(h_mask)) / float(len(good_p0))

    if affine_M is not None:
        a = float(affine_M[0, 0])
        b = float(affine_M[0, 1])
        tx = float(affine_M[0, 2])
        c = float(affine_M[1, 0])
        d = float(affine_M[1, 1])
        ty = float(affine_M[1, 2])
        # Evaluate global pixel displacement at image center to decouple pan/tilt from zoom/roll
        global_dx = (a - 1.0) * cx + b * cy + tx
        global_dy = c * cx + (d - 1.0) * cy + ty
        global_scale = 0.5 * (math.hypot(a, c) + math.hypot(b, d))
        global_rot_deg = math.degrees(math.atan2(c, a))
        gx = (a - 1.0) * xs + b * ys + tx
        gy = c * xs + (d - 1.0) * ys + ty
    else:
        method = "dense_median_fallback"
        global_dx = float(np.median(fx))
        global_dy = float(np.median(fy))
        global_scale = 1.0
        global_rot_deg = 0.0
        gx = np.full_like(fx, global_dx, dtype=np.float32)
        gy = np.full_like(fy, global_dy, dtype=np.float32)

    res_x = fx - gx
    res_y = fy - gy
    res_mag = np.sqrt(res_x * res_x + res_y * res_y)
    bg_mag = np.sqrt(gx * gx + gy * gy)

    res_med = float(np.median(res_mag))
    res_thr = max(0.65, res_med * 2.2 + 0.35)
    fg_mask = res_mag > res_thr
    fg_ratio = float(np.mean(fg_mask))
    if np.any(fg_mask):
        fg_speed = float(np.mean(res_mag[fg_mask]))
        fg_dx = float(np.mean(res_x[fg_mask]))
        fg_dy = float(np.mean(res_y[fg_mask]))
    else:
        fg_speed = 0.0
        fg_dx = 0.0
        fg_dy = 0.0

    # Vertical depth parallax proxy: lower-third flow speed vs upper-third flow speed
    dense_mag = np.sqrt(fx * fx + fy * fy)
    y_upper = max(1, int(h * 0.33))
    y_lower = min(h - 1, int(h * 0.67))
    upper_spd = float(np.median(dense_mag[:y_upper, :]))
    lower_spd = float(np.median(dense_mag[y_lower:, :]))
    parallax = lower_spd - upper_spd

    return {
        "registration_method": method,
        "lk_tracked_count": lk_count,
        "ransac_inlier_ratio": ransac_inlier_ratio,
        "homography_inlier_ratio": homography_inlier_ratio,
        "global_dx": global_dx,
        "global_dy": global_dy,
        "global_scale": global_scale,
        "global_rot_deg": global_rot_deg,
        "bg_speed_work": float(np.median(bg_mag)),
        "residual_fg_speed_work": fg_speed,
        "residual_fg_dx_work": fg_dx,
        "residual_fg_dy_work": fg_dy,
        "residual_fg_ratio": fg_ratio,
        "parallax_work": parallax,
        "fg_mask": fg_mask,
        "res_mag": res_mag,
    }


def _estimate_subject_region(
    frame_bgr: np.ndarray,
    gray: np.ndarray,
    fg_mask: np.ndarray | None,
    residual_fg_ratio: float,
) -> dict[str, Any]:
    """Estimate approximate foreground subject bounding box and screen zone [0..1]."""
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return {
            "subject_bbox_norm": [0.25, 0.25, 0.75, 0.75],
            "subject_center_norm": [0.5, 0.5],
            "subject_zone": "center",
            "subject_area_ratio": 0.0,
        }

    # Prefer residual motion mask when a coherent foreground object is moving independently
    mask: np.ndarray | None = None
    if fg_mask is not None and 0.008 <= residual_fg_ratio <= 0.62:
        cleaned = cv2.morphologyEx(fg_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if int(np.sum(cleaned)) >= max(12, int(h * w * 0.004)):
            mask = cleaned > 0

    # Fallback to visual saliency (color contrast vs border + edge energy, excluding caption bands)
    if mask is None:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        border = np.concatenate(
            [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        color_dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(gx * gx + gy * gy)
        sal = color_dist / (float(np.percentile(color_dist, 95)) + 1e-4) + 0.5 * (
            edge_mag / (float(np.percentile(edge_mag, 95)) + 1e-4)
        )
        # Dampen top HUD & bottom caption strips so overlays don't hijack subject center
        sal[: int(h * 0.14), :] *= 0.25
        sal[int(h * 0.74) : int(h * 0.88), :] *= 0.25
        peak = float(np.max(sal))
        if peak < 0.25:
            return {
                "subject_bbox_norm": [0.25, 0.25, 0.75, 0.75],
                "subject_center_norm": [0.5, 0.5],
                "subject_zone": "center",
                "subject_area_ratio": 0.0,
            }
        thr = max(float(np.percentile(sal, 82)), peak * 0.45)
        mask = sal >= thr

    ys_idx, xs_idx = np.where(mask)
    if len(xs_idx) < 8:
        return {
            "subject_bbox_norm": [0.25, 0.25, 0.75, 0.75],
            "subject_center_norm": [0.5, 0.5],
            "subject_zone": "center",
            "subject_area_ratio": 0.0,
        }

    x0 = float(np.percentile(xs_idx, 10)) / float(w)
    x1 = float(np.percentile(xs_idx, 90)) / float(w)
    y0 = float(np.percentile(ys_idx, 10)) / float(h)
    y1 = float(np.percentile(ys_idx, 90)) / float(h)
    cx = float(np.median(xs_idx)) / float(w)
    cy = float(np.median(ys_idx)) / float(h)
    area = max(0.0, (x1 - x0) * (y1 - y0))

    return {
        "subject_bbox_norm": [_safe_float(x0, 3), _safe_float(y0, 3), _safe_float(x1, 3), _safe_float(y1, 3)],
        "subject_center_norm": [_safe_float(cx, 3), _safe_float(cy, 3)],
        "subject_zone": _zone_from_center(cx, cy),
        "subject_area_ratio": _safe_float(area, 4),
    }


def _detect_hard_cuts(frames: list[dict[str, Any]], fps: float) -> list[dict[str, Any]]:
    """Detect candidate hard cuts using pixel diff + fixed HSV hist delta + SSIM drop."""
    n = len(frames)
    if n < 3:
        return []

    pix = np.array([f["pixel_diff"] for f in frames], dtype=np.float64)
    hst = np.array([f["hist_delta"] for f in frames], dtype=np.float64)
    ssm = np.array([f["ssim_drop"] for f in frames], dtype=np.float64)
    comb = 0.38 * pix + 0.34 * hst + 0.28 * ssm

    med = float(np.median(comb[1:]))
    mad = max(_robust_mad(comb[1:]), 1e-4)
    robust_sigma = 1.4826 * mad

    dynamic_thr = max(0.24, med + 4.5 * robust_sigma)
    debounce = max(4, int(round(fps * 0.22)))

    raw_candidates: list[tuple[int, float]] = []
    for i in range(1, n):
        lo = max(1, i - 8)
        hi = min(n, i + 9)
        neighbors = np.concatenate([comb[lo:i], comb[i + 1 : hi]])
        local_med = float(np.median(neighbors)) if len(neighbors) else med
        local_ratio = comb[i] / (local_med + 1e-3)

        is_strong_abs = (
            (pix[i] >= 0.14 and (hst[i] >= 0.24 or ssm[i] >= 0.45) and local_ratio >= 1.8)
            or (pix[i] >= 0.25 and local_ratio >= 1.6)
            or (hst[i] >= 0.48 and ssm[i] >= 0.42 and local_ratio >= 1.8)
            or (hst[i] >= 0.55 and local_ratio >= 2.2)
        )
        is_dynamic_spike = (
            comb[i] >= dynamic_thr
            and local_ratio >= 2.1
            and (pix[i] >= 0.10 or hst[i] >= 0.28)
            and ssm[i] >= 0.28
        )
        if is_strong_abs or is_dynamic_spike:
            w_lo = max(1, i - 2)
            w_hi = min(n, i + 3)
            if comb[i] >= float(np.max(comb[w_lo:w_hi])) - 1e-9:
                raw_candidates.append((i, float(comb[i])))

    selected: list[tuple[int, float]] = []
    for idx, score in raw_candidates:
        if not selected or idx - selected[-1][0] >= debounce:
            selected.append((idx, score))
        elif score > selected[-1][1]:
            selected[-1] = (idx, score)

    cuts: list[dict[str, Any]] = []
    for idx, score in selected:
        conf = min(0.99, max(0.40, 0.40 + (score - 0.18) * 1.4))
        cuts.append(
            {
                "frame": int(idx),
                "timestamp": _safe_float(frames[idx]["timestamp"], 4),
                "pixel_diff": _safe_float(pix[idx], 4),
                "hist_delta": _safe_float(hst[idx], 4),
                "ssim_drop": _safe_float(ssm[idx], 4),
                "cut_score": _safe_float(score, 4),
                "confidence": _safe_float(conf, 3),
                "type": "hard_cut",
            }
        )
    return cuts


def _smooth_array_in_shots(values: np.ndarray, cut_indices: list[int]) -> np.ndarray:
    """Apply 5-point triangular smoothing strictly inside each continuous shot."""
    n = len(values)
    out = values.copy()
    if n < 3:
        return out
    bounds = sorted({0, n} | {c for c in cut_indices if 0 < c < n})
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        span = hi - lo
        if span < 3:
            continue
        seg = values[lo:hi]
        if span < 5:
            k3 = np.array([0.25, 0.5, 0.25], dtype=np.float64)
            padded = np.pad(seg, (1, 1), mode="edge")
            out[lo:hi] = np.convolve(padded, k3, mode="valid")
        else:
            padded = np.pad(seg, (2, 2), mode="edge")
            out[lo:hi] = np.convolve(padded, kernel, mode="valid")
    return out


def _apply_cut_aware_postprocessing(
    frames: list[dict[str, Any]],
    hard_cuts: list[dict[str, Any]],
    fps: float,
) -> None:
    """Flag cut/bleed frames, smooth kinematics inside shots, zero cut-impulse accel."""
    n = len(frames)
    if n == 0:
        return
    cut_frames = sorted({int(c["frame"]) for c in hard_cuts if 0 < int(c["frame"]) < n})
    cut_set = set(cut_frames)
    bleed_margin = max(1, int(round(fps * 0.08)))

    bleed_set: set[int] = set()
    for cf in cut_frames:
        for k in range(max(0, cf - bleed_margin), min(n, cf + bleed_margin + 1)):
            bleed_set.add(k)

    raw_pan = np.array([f["camera_pan_px_s"] for f in frames], dtype=np.float64)
    raw_tilt = np.array([f["camera_tilt_up_px_s"] for f in frames], dtype=np.float64)
    raw_zoom = np.array([f["camera_zoom_pct_s"] for f in frames], dtype=np.float64)
    raw_spd = np.array([f["flow_speed_px_s"] for f in frames], dtype=np.float64)

    # Zero out single-frame cut jumps before smoothing so cut spikes never bleed into neighbors
    for cf in cut_frames:
        raw_pan[cf] = raw_pan[cf + 1] if cf + 1 < n else 0.0
        raw_tilt[cf] = raw_tilt[cf + 1] if cf + 1 < n else 0.0
        raw_zoom[cf] = raw_zoom[cf + 1] if cf + 1 < n else 0.0
        raw_spd[cf] = raw_spd[cf + 1] if cf + 1 < n else 0.0

    sm_pan = _smooth_array_in_shots(raw_pan, cut_frames)
    sm_tilt = _smooth_array_in_shots(raw_tilt, cut_frames)
    sm_zoom = _smooth_array_in_shots(raw_zoom, cut_frames)
    sm_spd = _smooth_array_in_shots(raw_spd, cut_frames)

    # Blur/washout detector relative to clip distribution
    blurs = np.array([f["blur_score"] for f in frames], dtype=np.float64)
    luma_stds = np.array([f["luma_std"] for f in frames], dtype=np.float64)
    med_blur = float(np.median(blurs)) if n else 0.0

    for i, f in enumerate(frames):
        is_cut = i in cut_set
        f["is_cut_frame"] = is_cut
        f["is_cut_bleed"] = i in bleed_set
        f["smoothed_camera_pan_px_s"] = _safe_float(sm_pan[i], 3)
        f["smoothed_camera_tilt_up_px_s"] = _safe_float(sm_tilt[i], 3)
        f["smoothed_camera_zoom_pct_s"] = _safe_float(sm_zoom[i], 3)
        f["smoothed_flow_speed"] = _safe_float(sm_spd[i], 3)

        shake = 0.0 if is_cut else math.hypot(raw_pan[i] - sm_pan[i], raw_tilt[i] - sm_tilt[i])
        f["camera_shake_px_s"] = _safe_float(shake, 3)

        if i == 0 or is_cut:
            f["flow_accel"] = 0.0
            f["flow_accel_signed_px_s2"] = 0.0
        else:
            signed_acc = (sm_spd[i] - sm_spd[i - 1]) * fps
            f["flow_accel_signed_px_s2"] = _safe_float(signed_acc, 3)

        # Flag severe blur/cloud-washout (low contrast + sharp drop in sharpness, ignoring solid test clips)
        is_washout = bool(med_blur > 50.0 and blurs[i] < med_blur * 0.42 and luma_stds[i] < 24.0)
        f["is_blur_washout"] = is_washout


def _speed_class(speed_px_s: float) -> str:
    if speed_px_s >= 950.0:
        return "very_fast_whip"
    if speed_px_s >= 420.0:
        return "fast"
    if speed_px_s >= 150.0:
        return "moderate"
    if speed_px_s >= 35.0:
        return "slow"
    return "near_static"


def _infer_visual_domain(seg: list[dict[str, Any]]) -> str:
    if not seg:
        return "unknown"
    scope_ratio = float(np.mean([1.0 if f.get("is_scope_matte") else 0.0 for f in seg]))
    if scope_ratio >= 0.4:
        return "scope_pov"
    mean_luma = float(np.mean([f.get("luma_mean", 100.0) for f in seg]))
    mean_std = float(np.mean([f.get("luma_std", 40.0) for f in seg]))
    dark_corner_ratio = float(np.mean([1.0 if f.get("dark_border_ratio", 0.0) >= 0.65 else 0.0 for f in seg]))
    if dark_corner_ratio >= 0.5 and mean_luma < 80.0 and mean_std > 35.0:
        return "orbital_globe"
    mean_bg = float(np.mean([f.get("bg_motion_speed_px_s", 0.0) for f in seg]))
    mean_res = float(np.mean([f.get("residual_fg_ratio", 0.0) for f in seg]))
    if mean_bg >= 320.0 and mean_res >= 0.14:
        return "dynamic_tracking"
    if mean_bg >= 260.0:
        return "aerial_or_sweeping"
    return "grounded_scene"


def _summarize_segment_cinematics(seg: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate 2D local CV measurements into physically clear cinematic directions.

    Strictly uses sign-correct physical camera conventions:
      - `camera_pan_px_s > 0`: camera pans RIGHT (image texture flows left)
      - `camera_tilt_up_px_s > 0`: camera tilts UP (image texture flows down)
      - `camera_zoom_pct_s > 0`: camera pushes/zooms IN (apparent outward expansion)
      - `camera_roll_deg_s > 0`: camera rolls clockwise
    """
    valid = [f for f in seg if not f.get("is_cut_frame")]
    if not valid:
        valid = seg
    if not valid:
        return {
            "tag": "static",
            "camera_summary": "locked static frame",
            "cinematic_direction": "Hold a locked, stable composition.",
            "camera_motion": {},
            "residual_subject_motion": {},
            "subject_region": {},
            "background_movement": "stationary background",
        }

    mean_pan = float(np.mean([f["smoothed_camera_pan_px_s"] for f in valid]))
    mean_tilt = float(np.mean([f["smoothed_camera_tilt_up_px_s"] for f in valid]))
    mean_zoom = float(np.mean([f["smoothed_camera_zoom_pct_s"] for f in valid]))
    mean_roll = float(np.mean([f["camera_roll_deg_s"] for f in valid]))
    mean_shake = float(np.mean([f["camera_shake_px_s"] for f in valid]))
    mean_bg_spd = float(np.mean([f["bg_motion_speed_px_s"] for f in valid]))
    sm_speeds = [f["smoothed_flow_speed"] for f in valid]
    mean_spd = float(np.mean(sm_speeds))
    p90_spd = float(np.percentile(sm_speeds, 90))
    peak_spd = float(np.max([f["flow_speed_px_s"] for f in valid]))
    mean_res_spd = float(np.mean([f["residual_fg_speed_px_s"] for f in valid]))
    mean_res_ratio = float(np.mean([f["residual_fg_ratio"] for f in valid]))
    mean_res_dx = float(np.mean([f["residual_fg_dx_px_s"] for f in valid]))
    mean_res_dy = float(np.mean([f["residual_fg_dy_px_s"] for f in valid]))
    mean_parallax = float(np.mean([f["parallax_px_s"] for f in valid]))

    # Acceleration profile: compare first half vs second half smoothed speed
    half = max(1, len(valid) // 2)
    early_spd = float(np.mean(sm_speeds[:half]))
    late_spd = float(np.mean(sm_speeds[half:])) if len(sm_speeds) > half else early_spd
    spd_delta = late_spd - early_spd
    if spd_delta >= max(90.0, early_spd * 0.35):
        accel_profile = "accelerating"
    elif spd_delta <= -max(90.0, late_spd * 0.35):
        accel_profile = "decelerating_to_settle"
    elif peak_spd >= max(650.0, mean_spd * 1.9):
        accel_profile = "burst_surge"
    else:
        accel_profile = "steady_pace"

    pan_dir = "pan_right" if mean_pan >= 70.0 else ("pan_left" if mean_pan <= -70.0 else "none")
    tilt_dir = "tilt_up" if mean_tilt >= 70.0 else ("tilt_down" if mean_tilt <= -70.0 else "none")
    zoom_dir = "push_in" if mean_zoom >= 6.0 else ("pull_out" if mean_zoom <= -6.0 else "none")
    roll_dir = "roll_cw" if mean_roll >= 6.0 else ("roll_ccw" if mean_roll <= -6.0 else "none")
    spd_cls = _speed_class(max(mean_spd, mean_bg_spd))
    shake_lvl = "high" if mean_shake >= 140.0 else ("moderate" if mean_shake >= 55.0 else "low")

    # Build physically clear camera move phrases (use P90 smoothed speed so 1-frame transients don't mislabel holds)
    cam_phrases: list[str] = []
    if p90_spd >= 1100.0 or mean_spd >= 780.0:
        if abs(mean_pan) > abs(mean_tilt) * 1.25:
            cam_phrases.append("rapid whip-pan right" if mean_pan > 0 else "rapid whip-pan left")
        elif abs(mean_tilt) > abs(mean_pan) * 1.25:
            cam_phrases.append("rapid vertical sweep upward" if mean_tilt > 0 else "rapid vertical dive downward")
        else:
            cam_phrases.append("rapid high-speed camera sweep")
    else:
        if pan_dir == "pan_right":
            cam_phrases.append("camera pans right")
        elif pan_dir == "pan_left":
            cam_phrases.append("camera pans left")
        if tilt_dir == "tilt_up":
            cam_phrases.append("tilts upward")
        elif tilt_dir == "tilt_down":
            cam_phrases.append("tilts downward")

    if zoom_dir == "push_in":
        cam_phrases.append("pushes/zooms inward")
    elif zoom_dir == "pull_out":
        cam_phrases.append("pulls/zooms outward")
    if roll_dir == "roll_cw":
        cam_phrases.append("with slight clockwise roll")
    elif roll_dir == "roll_ccw":
        cam_phrases.append("with slight counter-clockwise roll")

    if not cam_phrases:
        if spd_cls == "near_static":
            cam_phrases.append("near-locked static camera")
        elif mean_res_ratio >= 0.12:
            cam_phrases.append("steady camera following local subject motion")
        else:
            cam_phrases.append("subtle smooth camera drift")

    # Background & parallax translation
    bg_parts: list[str] = []
    if abs(mean_pan) >= 80.0:
        bg_parts.append(
            "background terrain scrolls right-to-left"
            if mean_pan > 0
            else "background terrain scrolls left-to-right"
        )
    if abs(mean_tilt) >= 80.0:
        bg_parts.append("background shifts downward" if mean_tilt > 0 else "background rises upward")
    if mean_parallax >= 160.0:
        bg_parts.append("strong foreground-ground parallax rushing faster than the distant horizon")
    elif mean_parallax <= -160.0:
        bg_parts.append("upper sky/backdrop sweeping faster than lower foreground")
    background_movement = "; ".join(bg_parts) if bg_parts else (
        "stable background with minimal perspective shift" if spd_cls in ("near_static", "slow")
        else "continuous background motion matching camera travel"
    )

    # Residual local subject motion
    if mean_res_ratio >= 0.06 and mean_res_spd >= 80.0:
        subj_dirs: list[str] = []
        if abs(mean_res_dx) >= 45.0:
            subj_dirs.append("moving rightward" if mean_res_dx > 0 else "moving leftward")
        if abs(mean_res_dy) >= 45.0:
            subj_dirs.append("moving downward" if mean_res_dy > 0 else "moving upward")
        subj_dir_str = " and ".join(subj_dirs) if subj_dirs else "active internal motion"
        subj_desc = f"Foreground subject shows {subj_dir_str} ({_speed_class(mean_res_spd).replace('_', ' ')})"
    else:
        subj_dir_str = "minimal_relative_motion"
        subj_desc = "Foreground subject holds relatively steady relative to the frame"

    # Subject bounding region progression (start -> mid -> end)
    f_start = valid[0]
    f_mid = valid[len(valid) // 2]
    f_end = valid[-1]
    start_area = float(f_start.get("subject_area_ratio", 0.0))
    end_area = float(f_end.get("subject_area_ratio", 0.0))
    if start_area > 0.01 and end_area > 0.01:
        area_ratio = end_area / start_area
        scale_change = (
            "subject grows larger in frame"
            if area_ratio >= 1.25
            else ("subject shrinks smaller in frame" if area_ratio <= 0.78 else "subject scale stays consistent")
        )
    else:
        scale_change = "subject scale stays consistent"

    s_zone = f_start.get("subject_zone", "center")
    e_zone = f_end.get("subject_zone", "center")
    pos_move = (
        f"stays in {s_zone} frame"
        if s_zone == e_zone
        else f"shifts from {s_zone} to {e_zone} frame"
    )

    # Dominant move tag
    if peak_spd >= 1100.0:
        tag = "whip_pan"
        dominant_move = "whip_pan"
    elif zoom_dir != "none" and abs(mean_zoom) >= 12.0:
        tag = "zoom_change"
        dominant_move = zoom_dir
    elif pan_dir != "none":
        tag = "motion_shift"
        dominant_move = pan_dir
    elif tilt_dir != "none":
        tag = "motion_shift"
        dominant_move = tilt_dir
    else:
        tag = "continuous"
        dominant_move = "static_hold" if spd_cls == "near_static" else "gentle_drift"

    accel_phrase = {
        "accelerating": "accelerating through the beat",
        "decelerating_to_settle": "decelerating smoothly into a hold",
        "burst_surge": "with a rapid mid-beat velocity surge",
        "steady_pace": "at a steady pace",
    }[accel_profile]

    camera_summary = f"{', '.join(cam_phrases)} ({spd_cls.replace('_', ' ')}, {accel_phrase})"
    cinematic_direction = (
        f"{camera_summary[0].upper() + camera_summary[1:]}; {background_movement}. "
        f"Subject {pos_move} ({scale_change}); {subj_desc.lower()}."
    )

    return {
        "tag": tag,
        "camera_summary": camera_summary,
        "cinematic_direction": cinematic_direction,
        "camera_motion": {
            "dominant_move": dominant_move,
            "cinematic_direction": camera_summary,
            "pan_direction": pan_dir,
            "tilt_direction": tilt_dir,
            "zoom_direction": zoom_dir,
            "roll_direction": roll_dir,
            "speed_class": spd_cls,
            "acceleration_profile": accel_profile,
            "shake_level": shake_lvl,
            "pan_px_s": _safe_float(mean_pan, 2),
            "tilt_up_px_s": _safe_float(mean_tilt, 2),
            "zoom_pct_s": _safe_float(mean_zoom, 2),
            "roll_deg_s": _safe_float(mean_roll, 2),
            "bg_speed_px_s": _safe_float(mean_bg_spd, 2),
            "peak_speed_px_s": _safe_float(peak_spd, 2),
            "parallax_score": _safe_float(mean_parallax, 2),
        },
        "residual_subject_motion": {
            "direction": subj_dir_str,
            "speed_class": _speed_class(mean_res_spd),
            "activity_ratio": _safe_float(mean_res_ratio, 4),
            "residual_speed_px_s": _safe_float(mean_res_spd, 2),
            "description": subj_desc,
        },
        "subject_region": {
            "start_bbox_norm": f_start.get("subject_bbox_norm", [0.25, 0.25, 0.75, 0.75]),
            "mid_bbox_norm": f_mid.get("subject_bbox_norm", [0.25, 0.25, 0.75, 0.75]),
            "end_bbox_norm": f_end.get("subject_bbox_norm", [0.25, 0.25, 0.75, 0.75]),
            "start_center_norm": f_start.get("subject_center_norm", [0.5, 0.5]),
            "end_center_norm": f_end.get("subject_center_norm", [0.5, 0.5]),
            "screen_position": f_mid.get("subject_zone", "center"),
            "scale_change": scale_change,
            "movement_description": pos_move,
        },
        "background_movement": background_movement,
    }


def _build_half_second_segments(
    seg: list[dict[str, Any]],
    beat_start_time: float,
    beat_end_time: float,
    step_s: float = 0.5,
) -> list[dict[str, Any]]:
    """Quantize a beat into 0.5s sub-beat motion descriptors for timestamped prompts."""
    if not seg:
        return []
    duration = max(0.0, beat_end_time - beat_start_time)
    if duration <= 0.01:
        return []

    sub_beats: list[dict[str, Any]] = []
    cursor = 0.0
    while cursor < duration - 1e-4:
        rel_end = min(duration, cursor + step_s)
        abs_start = beat_start_time + cursor
        abs_end = beat_start_time + rel_end
        sub_frames = [f for f in seg if abs_start - 1e-4 <= f["timestamp"] < abs_end + 1e-4]
        if not sub_frames:
            # Find nearest frame inside beat
            mid_t = 0.5 * (abs_start + abs_end)
            nearest = min(seg, key=lambda f: abs(f["timestamp"] - mid_t))
            sub_frames = [nearest]
        cin = _summarize_segment_cinematics(sub_frames)
        cm = cin["camera_motion"]
        sm = cin["residual_subject_motion"]
        cinematic_line = (
            f"[{cursor:.1f}s-{rel_end:.1f}s] {cm.get('cinematic_direction', 'steady camera')}; "
            f"{sm.get('description', 'subject holds steady')}."
        )
        sub_beats.append(
            {
                "rel_start_s": _safe_float(cursor, 2),
                "rel_end_s": _safe_float(rel_end, 2),
                "abs_start_s": _safe_float(abs_start, 3),
                "abs_end_s": _safe_float(abs_end, 3),
                "start_frame": int(sub_frames[0]["index"]),
                "end_frame": int(sub_frames[-1]["index"]) + 1,
                "camera_cue": cm.get("cinematic_direction", ""),
                "subject_cue": sm.get("description", ""),
                "speed_class": cm.get("speed_class", "near_static"),
                "accel_cue": cm.get("acceleration_profile", "steady_pace"),
                "cinematic_line": cinematic_line,
            }
        )
        cursor = rel_end
    return sub_beats


def _extract_beat_pose_states(seg: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify opening, closing, and up to 2 significant intermediate state frames."""
    if not seg:
        return {"opening_frame": 0, "opening_time": 0.0, "intermediate_states": [], "closing_frame": 0, "closing_time": 0.0}

    non_bleed = [f for f in seg if not f.get("is_cut_bleed")] or seg
    opening = non_bleed[0]
    closing = non_bleed[-1]

    intermediates: list[dict[str, Any]] = []
    if len(non_bleed) >= 8:
        inner = non_bleed[len(non_bleed) // 5 : max(len(non_bleed) // 5 + 1, (len(non_bleed) * 4) // 5)]
        # Peak local sharpness + subject activity frame
        if inner:
            max_blur = max(max(f["blur_score"] for f in inner), 1e-6)
            best_pose = max(
                inner,
                key=lambda f: 0.45 * (f["blur_score"] / max_blur)
                + 0.35 * f["cleanliness_score"]
                + 0.20 * min(1.0, f["residual_fg_ratio"] * 4.0),
            )
            intermediates.append(
                {
                    "frame": int(best_pose["index"]),
                    "time": _safe_float(best_pose["timestamp"], 4),
                    "label": "key_pose_sharp",
                    "subject_center_norm": best_pose.get("subject_center_norm", [0.5, 0.5]),
                    "subject_zone": best_pose.get("subject_zone", "center"),
                }
            )
            # Peak motion inflection if distinct from best_pose
            peak_motion = max(inner, key=lambda f: f["smoothed_flow_speed"])
            if abs(int(peak_motion["index"]) - int(best_pose["index"])) >= 4:
                intermediates.append(
                    {
                        "frame": int(peak_motion["index"]),
                        "time": _safe_float(peak_motion["timestamp"], 4),
                        "label": "peak_motion_state",
                        "subject_center_norm": peak_motion.get("subject_center_norm", [0.5, 0.5]),
                        "subject_zone": peak_motion.get("subject_zone", "center"),
                    }
                )
            intermediates.sort(key=lambda item: item["frame"])

    return {
        "opening_frame": int(opening["index"]),
        "opening_time": _safe_float(opening["timestamp"], 4),
        "intermediate_states": intermediates,
        "closing_frame": int(closing["index"]),
        "closing_time": _safe_float(closing["timestamp"], 4),
    }


def _detect_action_beats(
    frames: list[dict[str, Any]],
    hard_cuts: list[dict[str, Any]],
    fps: float,
    duration: float,
) -> list[dict[str, Any]]:
    """Segment timeline into half-open [start_frame, end_frame) rich action beats."""
    n = len(frames)
    if n == 0:
        return []

    cut_frames = sorted({int(c["frame"]) for c in hard_cuts if 0 < int(c["frame"]) < n})
    cut_map = {int(c["frame"]): c for c in hard_cuts}

    boundaries: list[tuple[int, str, float]] = [(0, "opening", 0.95)]
    for cf in cut_frames:
        boundaries.append((cf, "hard_cut", float(cut_map[cf]["confidence"])))

    # Support sub-1s action beats (e.g. 0.5-0.8s whip launches & plunges)
    min_beat_frames = max(6, int(round(fps * 0.48)))
    max_split_span = max(16, int(round(fps * 1.45)))

    speeds = np.array([f["smoothed_flow_speed"] for f in frames], dtype=np.float64)
    accels = np.array([abs(f["flow_accel_signed_px_s2"]) for f in frames], dtype=np.float64)
    pans = np.array([f["smoothed_camera_pan_px_s"] for f in frames], dtype=np.float64)
    zooms = np.array([f["smoothed_camera_zoom_pct_s"] for f in frames], dtype=np.float64)

    speed_med = float(np.median(speeds[1:])) if n > 1 else 0.0
    speed_mad = max(_robust_mad(speeds[1:]) if n > 1 else 0.0, 1.0)
    accel_med = float(np.median(accels[1:])) if n > 1 else 0.0
    accel_mad = max(_robust_mad(accels[1:]) if n > 1 else 0.0, 1.0)

    # Resolution- & FPS-invariant normalized thresholds (px/s @ 1080px width)
    whip_thr = max(920.0, speed_med + 3.8 * 1.4826 * speed_mad)
    accel_thr = max(1450.0, accel_med + 4.2 * 1.4826 * accel_mad)

    base_points = [b[0] for b in boundaries] + [n]
    extra_splits: list[tuple[int, str, float]] = []

    for seg_start, seg_end in zip(base_points[:-1], base_points[1:]):
        if seg_end - seg_start < max_split_span:
            continue
        last_split = seg_start
        win = max(4, int(round(fps * 0.22)))
        for i in range(seg_start + min_beat_frames, seg_end - min_beat_frames + 1):
            if i - last_split < min_beat_frames:
                continue
            prev_zoom = float(np.mean(zooms[max(seg_start, i - win) : i]))
            next_zoom = float(np.mean(zooms[i : min(seg_end, i + win)]))
            zoom_flip = abs(prev_zoom) >= 14.0 and abs(next_zoom) >= 14.0 and (prev_zoom * next_zoom < 0)

            prev_pan = float(np.mean(pans[max(seg_start, i - win) : i]))
            next_pan = float(np.mean(pans[i : min(seg_end, i + win)]))
            pan_flip = abs(prev_pan) >= 240.0 and abs(next_pan) >= 240.0 and (prev_pan * next_pan < 0)

            local_spd_max = float(np.max(speeds[max(seg_start, i - 4) : min(seg_end, i + 5)]))
            is_whip = speeds[i] >= whip_thr and speeds[i] >= local_spd_max - 1e-6

            local_acc_max = float(np.max(accels[max(seg_start, i - 4) : min(seg_end, i + 5)]))
            is_accel = accels[i] >= accel_thr and accels[i] >= local_acc_max - 1e-6

            if is_whip:
                conf = min(0.92, 0.58 + (speeds[i] - whip_thr) / 3000.0)
                extra_splits.append((i, "whip_pan", conf))
                last_split = i
            elif zoom_flip:
                conf = min(0.86, 0.52 + abs(next_zoom - prev_zoom) / 160.0)
                extra_splits.append((i, "zoom_change", conf))
                last_split = i
            elif pan_flip:
                conf = min(0.84, 0.50 + abs(next_pan - prev_pan) / 1800.0)
                extra_splits.append((i, "direction_shift", conf))
                last_split = i
            elif is_accel:
                conf = min(0.82, 0.46 + (accels[i] - accel_thr) / 6000.0)
                extra_splits.append((i, "motion_shift", conf))
                last_split = i

    all_bounds = sorted(boundaries + extra_splits, key=lambda x: x[0])
    priority = {
        "opening": 6,
        "hard_cut": 5,
        "whip_pan": 4,
        "zoom_change": 3,
        "direction_shift": 2,
        "motion_shift": 1,
        "continuous": 0,
    }
    deduped: list[tuple[int, str, float]] = []
    for frame_idx, trans, conf in all_bounds:
        if not deduped or deduped[-1][0] != frame_idx:
            deduped.append((frame_idx, trans, conf))
        elif priority.get(trans, 0) > priority.get(deduped[-1][1], 0):
            deduped[-1] = (frame_idx, trans, conf)

    beats: list[dict[str, Any]] = []
    for b_idx, (start_f, transition, conf) in enumerate(deduped):
        end_f = deduped[b_idx + 1][0] if b_idx + 1 < len(deduped) else n
        if end_f <= start_f:
            continue
        seg = frames[start_f:end_f]
        valid_seg = [f for f in seg if not f.get("is_cut_frame")] or seg
        start_t = float(frames[start_f]["timestamp"])
        end_t = float(frames[end_f]["timestamp"]) if end_f < n else float(duration)

        # Honest cut-excluded motion energy (normalized, no bogus +6.0 floor!)
        motion_energy = float(
            np.mean(
                [
                    (f["smoothed_flow_speed"] / 180.0)
                    + f["pixel_diff"] * 12.0
                    + f["hist_delta"] * 5.0
                    + f["residual_fg_ratio"] * 3.0
                    for f in valid_seg
                ]
            )
        )
        cin = _summarize_segment_cinematics(seg)
        domain = _infer_visual_domain(seg)
        pose_states = _extract_beat_pose_states(seg)
        half_sec = _build_half_second_segments(seg, start_t, end_t, step_s=0.5)

        hud_zones = sorted({z for f in seg for z in f.get("overlay_zones_detected", [])})
        caption_ratio = float(np.mean([1.0 if f.get("caption_band_score", 0.0) >= 0.18 else 0.0 for f in seg]))
        blur_ratio = float(np.mean([1.0 if f.get("is_blur_washout") else 0.0 for f in seg]))

        beats.append(
            {
                "beat_index": len(beats),
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "source_frame_range": [int(start_f), int(end_f)],
                "start_time": _safe_float(start_t, 4),
                "end_time": _safe_float(end_t, 4),
                "duration": _safe_float(max(0.0, end_t - start_t), 4),
                "transition": transition,
                "domain": domain,
                "camera_summary": cin["camera_summary"],
                "cinematic_direction": cin["cinematic_direction"],
                "camera_motion": cin["camera_motion"],
                "residual_subject_motion": cin["residual_subject_motion"],
                "subject_region": cin["subject_region"],
                "background_movement": cin["background_movement"],
                "pose_states": pose_states,
                "half_second_segments": half_sec,
                "quality_summary": {
                    "avg_sharpness": _safe_float(float(np.mean([f["blur_score"] for f in seg])), 2),
                    "median_sharpness": _safe_float(float(np.median([f["blur_score"] for f in seg])), 2),
                    "avg_overlay_clutter": _safe_float(float(np.mean([f["overlay_clutter_score"] for f in seg])), 4),
                    "min_overlay_clutter": _safe_float(float(np.min([f["overlay_clutter_score"] for f in seg])), 4),
                    "caption_present_ratio": _safe_float(caption_ratio, 3),
                    "hud_zones_detected": hud_zones,
                    "blur_frame_ratio": _safe_float(blur_ratio, 3),
                },
                "motion_energy": _safe_float(motion_energy, 4),
                "confidence": _safe_float(conf, 3),
            }
        )
    return beats


def analyze_video_frames(video_path: Path, work_width: int = 180) -> dict[str, Any]:
    """Decode ALL frames locally and compute full 2D CV & kinematic metrics.

    Combines dense Farneback optical flow, Shi-Tomasi/ORB + Lucas-Kanade sparse
    tracking, RANSAC affine/homography registration, SSIM, fixed L1-normalized
    HSV color histograms, cut-aware temporal smoothing, sharpness/blur scoring,
    and white-on-black-outline HUD/caption clutter scoring.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if work_width < 32:
        raise ValueError("work_width must be >= 32")

    meta = _probe_meta(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = float(meta.get("fps") or (cap_fps if cap_fps > 0 else 24.0))
    orig_w = int(meta.get("width") or cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(meta.get("height") or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    prev_flow_speed = 0.0
    prev_flow_dx = 0.0
    prev_flow_dy = 0.0
    xs: np.ndarray | None = None
    ys: np.ndarray | None = None
    rx_unit: np.ndarray | None = None
    ry_unit: np.ndarray | None = None

    orb = cv2.ORB_create(nfeatures=250)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    idx = 0
    work_w = 0
    work_h = 0
    scale_1080 = 1.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx == 0 and (orig_w == 0 or orig_h == 0):
                orig_h, orig_w = bgr.shape[:2]

            small = _resize_work(bgr, work_width)
            if idx == 0:
                work_h, work_w = small.shape[:2]
                xs, ys, rx_unit, ry_unit = _radial_grid(work_h, work_w)
                scale_1080 = fps * (REFERENCE_NORM_WIDTH / max(float(work_w), 1.0))

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = _hsv_hist(small)
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            tenengrad = _tenengrad_sharpness(gray)
            luma_mean = float(np.mean(gray))
            luma_std = float(np.std(gray))
            sat_mean = float(np.mean(hsv_small[:, :, 1]))

            # Dark border ratio helps distinguish orbital space shots from daytime scenes
            border_pixels = np.concatenate([gray[:8, :].ravel(), gray[-8:, :].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()])
            dark_border_ratio = float(np.mean(border_pixels < 18))

            ov = _analyze_overlay_clutter(small, gray)

            if prev_gray is None or prev_hist is None or rx_unit is None or ry_unit is None or xs is None or ys is None:
                pixel_diff = 0.0
                hist_delta = 0.0
                color_hist_corr = 1.0
                ssim_prev = 1.0
                ssim_drop = 0.0
                flow_dx = 0.0
                flow_dy = 0.0
                flow_speed = 0.0
                flow_div = 0.0
                flow_accel = 0.0
                fg_motion_ratio = 0.0
                reg = {
                    "registration_method": "opening_frame",
                    "lk_tracked_count": 0,
                    "ransac_inlier_ratio": 1.0,
                    "homography_inlier_ratio": 1.0,
                    "global_dx": 0.0,
                    "global_dy": 0.0,
                    "global_scale": 1.0,
                    "global_rot_deg": 0.0,
                    "bg_speed_work": 0.0,
                    "residual_fg_speed_work": 0.0,
                    "residual_fg_dx_work": 0.0,
                    "residual_fg_dy_work": 0.0,
                    "residual_fg_ratio": 0.0,
                    "parallax_work": 0.0,
                    "fg_mask": None,
                }
            else:
                pixel_diff = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
                hist_delta = float(max(0.0, min(1.0, cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))))
                color_hist_corr = float(max(-1.0, min(1.0, cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))))
                ssim_prev = _ssim_gray(prev_gray, gray)
                ssim_drop = max(0.0, min(1.0, 1.0 - ssim_prev))

                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray,
                    gray,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                fx = flow[..., 0]
                fy = flow[..., 1]
                mag = np.sqrt(fx * fx + fy * fy)
                flow_dx = float(np.mean(fx))
                flow_dy = float(np.mean(fy))
                flow_speed = float(np.mean(mag))
                flow_div = float(np.mean(fx * rx_unit + fy * ry_unit))
                dvx = flow_dx - prev_flow_dx
                dvy = flow_dy - prev_flow_dy
                flow_accel = float(math.sqrt(dvx * dvx + dvy * dvy) + abs(flow_speed - prev_flow_speed)) * 0.5
                med_mag = float(np.median(mag))
                fg_thr = max(1.0, med_mag * 2.0 + 0.75)
                fg_motion_ratio = float(np.mean(mag > fg_thr))

                reg = _estimate_global_motion(prev_gray, gray, fx, fy, xs, ys, orb, bf)

            subj = _estimate_subject_region(small, gray, reg["fg_mask"], reg["residual_fg_ratio"])

            # Sign-correct physical camera velocity in normalized px/s @ 1080px width:
            #   camera_pan_px_s > 0      => camera pans RIGHT (image pixels move left)
            #   camera_tilt_up_px_s > 0  => camera tilts UP (image pixels move down)
            #   camera_zoom_pct_s > 0    => camera pushes/zooms IN (scale > 1)
            camera_pan_px_s = -reg["global_dx"] * scale_1080
            camera_tilt_up_px_s = reg["global_dy"] * scale_1080
            camera_zoom_pct_s = (reg["global_scale"] - 1.0) * 100.0 * fps
            camera_roll_deg_s = -reg["global_rot_deg"] * fps

            frames.append(
                {
                    "index": idx,
                    "timestamp": _safe_float(idx / fps, 4),
                    # Legacy PER_FRAME_KEYS (strict backward compatibility)
                    "pixel_diff": _safe_float(pixel_diff, 5),
                    "hist_delta": _safe_float(hist_delta, 5),
                    "flow_dx": _safe_float(flow_dx, 5),
                    "flow_dy": _safe_float(flow_dy, 5),
                    "flow_speed": _safe_float(flow_speed, 5),
                    "flow_div": _safe_float(flow_div, 5),
                    "flow_accel": _safe_float(flow_accel, 5),
                    "fg_motion_ratio": _safe_float(fg_motion_ratio, 5),
                    "blur_score": _safe_float(blur_score, 3),
                    "overlay_score": ov["overlay_clutter_score"],
                    # Upgraded structural, color, registration & residual metrics
                    "ssim_prev": _safe_float(ssim_prev, 5),
                    "ssim_drop": _safe_float(ssim_drop, 5),
                    "color_hist_corr": _safe_float(color_hist_corr, 5),
                    "tenengrad_sharpness": _safe_float(tenengrad, 2),
                    "luma_mean": _safe_float(luma_mean, 2),
                    "luma_std": _safe_float(luma_std, 2),
                    "sat_mean": _safe_float(sat_mean, 2),
                    "dark_border_ratio": _safe_float(dark_border_ratio, 4),
                    "overlay_clutter_score": ov["overlay_clutter_score"],
                    "cleanliness_score": ov["cleanliness_score"],
                    "caption_band_score": ov["caption_band_score"],
                    "top_hud_score": ov["top_hud_score"],
                    "graphic_overlay_score": ov["graphic_overlay_score"],
                    "is_scope_matte": ov["is_scope_matte"],
                    "overlay_zones_detected": ov["zones_detected"],
                    "registration_method": reg["registration_method"],
                    "lk_tracked_count": int(reg["lk_tracked_count"]),
                    "ransac_inlier_ratio": _safe_float(reg["ransac_inlier_ratio"], 4),
                    "homography_inlier_ratio": _safe_float(reg["homography_inlier_ratio"], 4),
                    "global_dx": _safe_float(reg["global_dx"], 5),
                    "global_dy": _safe_float(reg["global_dy"], 5),
                    "global_scale": _safe_float(reg["global_scale"], 6),
                    "global_rot_deg": _safe_float(reg["global_rot_deg"], 4),
                    "flow_speed_px_s": _safe_float(flow_speed * scale_1080, 2),
                    "camera_pan_px_s": _safe_float(camera_pan_px_s, 2),
                    "camera_tilt_up_px_s": _safe_float(camera_tilt_up_px_s, 2),
                    "camera_zoom_pct_s": _safe_float(camera_zoom_pct_s, 2),
                    "camera_roll_deg_s": _safe_float(camera_roll_deg_s, 2),
                    "bg_motion_speed_px_s": _safe_float(reg["bg_speed_work"] * scale_1080, 2),
                    "residual_fg_speed_px_s": _safe_float(reg["residual_fg_speed_work"] * scale_1080, 2),
                    "residual_fg_dx_px_s": _safe_float(reg["residual_fg_dx_work"] * scale_1080, 2),
                    "residual_fg_dy_px_s": _safe_float(reg["residual_fg_dy_work"] * scale_1080, 2),
                    "residual_fg_ratio": _safe_float(reg["residual_fg_ratio"], 5),
                    "parallax_px_s": _safe_float(reg["parallax_work"] * scale_1080, 2),
                    "subject_bbox_norm": subj["subject_bbox_norm"],
                    "subject_center_norm": subj["subject_center_norm"],
                    "subject_zone": subj["subject_zone"],
                    "subject_area_ratio": subj["subject_area_ratio"],
                }
            )

            prev_gray = gray
            prev_hist = hist
            prev_flow_speed = flow_speed
            prev_flow_dx = flow_dx
            prev_flow_dy = flow_dy
            idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Zero frames decoded from video: {path}")

    duration = float(meta.get("duration") or (len(frames) / fps))
    hard_cuts = _detect_hard_cuts(frames, fps)
    _apply_cut_aware_postprocessing(frames, hard_cuts, fps)
    action_beats = _detect_action_beats(frames, hard_cuts, fps, duration)

    return {
        "video_path": str(path),
        "source": "measured_locally",
        "disclaimer": DISCLAIMER,
        "camera_sign_convention": {
            "camera_pan_px_s": "positive = camera pans right (image pixels flow left)",
            "camera_tilt_up_px_s": "positive = camera tilts up (image pixels flow down)",
            "camera_zoom_pct_s": "positive = push/zoom in (apparent outward expansion)",
            "camera_roll_deg_s": "positive = clockwise camera roll",
            "reference_width_px": REFERENCE_NORM_WIDTH,
        },
        "beat_indexing": "half_open [start_frame, end_frame)",
        "work_width": work_w,
        "work_height": work_h,
        "frame_count": len(frames),
        "fps": _safe_float(fps, 6),
        "duration": _safe_float(duration, 6),
        "width": orig_w,
        "height": orig_h,
        "frames": frames,
        "hard_cuts": hard_cuts,
        "action_beats": action_beats,
    }


def _uniform_indices(frame_count: int, fps: float, sample_fps: float) -> list[int]:
    if frame_count <= 0:
        return []
    duration = frame_count / max(fps, 1e-6)
    n_samples = max(1, int(round(duration * sample_fps)))
    if n_samples >= frame_count:
        return list(range(frame_count))
    step = frame_count / float(n_samples)
    indices = {min(frame_count - 1, int(round(i * step))) for i in range(n_samples)}
    indices.add(0)
    indices.add(frame_count - 1)
    return sorted(indices)


def _adaptive_indices(frame_metrics: dict[str, Any], max_frames: int = 48) -> list[int]:
    """Select chronological adaptive frames without ever dropping opening/closing frames."""
    frames = frame_metrics["frames"]
    n = len(frames)
    if n == 0 or max_frames <= 0:
        return []
    if n <= max_frames:
        return list(range(n))

    fps = float(frame_metrics["fps"])
    min_gap = max(2, int(round(fps * 0.25)))
    selected: set[int] = {0, n - 1} if max_frames >= 2 else {0}

    def _try_add(fi: int) -> bool:
        if len(selected) >= max_frames:
            return False
        if 0 <= fi < n and fi not in selected:
            selected.add(fi)
            return True
        return False

    # 1. Prioritize strongest hard cuts first (avoiding overflow truncation)
    cuts_sorted = sorted(
        frame_metrics.get("hard_cuts", []),
        key=lambda c: float(c.get("cut_score", 0.0)),
        reverse=True,
    )
    for cut in cuts_sorted:
        cf = int(cut["frame"])
        _try_add(cf)
    # Add pre-cut anchor only if budget has ample room
    for cut in cuts_sorted:
        if len(selected) >= max(2, int(max_frames * 0.65)):
            break
        _try_add(int(cut["frame"]) - 1)

    # 2. Anchor action beat starts (ordered by confidence / motion energy)
    beats_sorted = sorted(
        frame_metrics.get("action_beats", []),
        key=lambda b: (float(b.get("confidence", 0.0)), float(b.get("motion_energy", 0.0))),
        reverse=True,
    )
    for beat in beats_sorted:
        if len(selected) >= max(2, int(max_frames * 0.75)):
            break
        _try_add(int(beat["start_frame"]))

    # 3. Informativeness + visual quality score (penalizes washout blur & clutter)
    pix = np.array([f["pixel_diff"] for f in frames], dtype=np.float64)
    hst = np.array([f["hist_delta"] for f in frames], dtype=np.float64)
    ssm = np.array([f.get("ssim_drop", 0.0) for f in frames], dtype=np.float64)
    spd = np.array([f.get("smoothed_flow_speed", f["flow_speed"]) for f in frames], dtype=np.float64)
    acc = np.array([abs(f.get("flow_accel_signed_px_s2", f["flow_accel"])) for f in frames], dtype=np.float64)
    cln = np.array([f.get("cleanliness_score", 1.0 - f["overlay_score"]) for f in frames], dtype=np.float64)
    blr = np.array([f["blur_score"] for f in frames], dtype=np.float64)
    wash = np.array([1.0 if f.get("is_blur_washout") else 0.0 for f in frames], dtype=np.float64)

    def _norm(arr: np.ndarray) -> np.ndarray:
        peak = float(np.max(arr))
        return arr / peak if peak > 1e-9 else np.zeros_like(arr)

    scores = (
        0.22 * _norm(pix)
        + 0.18 * _norm(hst)
        + 0.16 * _norm(ssm)
        + 0.16 * _norm(spd)
        + 0.12 * _norm(acc)
        + 0.09 * np.clip(cln, 0.0, 1.0)
        + 0.07 * _norm(blr)
        - 0.25 * wash
    )

    # 4. Ensure temporal bucket coverage across the full duration
    remaining = max_frames - len(selected)
    buckets = min(max(4, max_frames // 3), remaining)
    if buckets > 0:
        edges = np.linspace(0, n, buckets + 1, dtype=int)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi <= lo or len(selected) >= max_frames:
                continue
            if any(lo <= s < hi for s in selected):
                continue
            best = lo + int(np.argmax(scores[lo:hi]))
            _try_add(best)

    # 5. Fill remaining slots with highest-scoring well-spaced frames
    ranked = np.argsort(-scores)
    for cand in ranked:
        if len(selected) >= max_frames:
            break
        ci = int(cand)
        if ci in selected or any(abs(ci - s) < min_gap for s in selected):
            continue
        _try_add(ci)

    # 6. Relax spacing if slots remain
    if len(selected) < max_frames:
        for cand in ranked:
            if len(selected) >= max_frames:
                break
            _try_add(int(cand))

    return sorted(selected)


def _change_point_indices(frame_metrics: dict[str, Any], max_frames: int = 48) -> list[int]:
    """Select hard-cut boundaries + safe post-cut settles + motion/direction change points."""
    frames = frame_metrics["frames"]
    n = len(frames)
    if n == 0 or max_frames <= 0:
        return []
    fps = float(frame_metrics["fps"])
    settle = max(1, int(round(fps * 0.10)))
    selected: set[int] = {0, n - 1} if max_frames >= 2 else {0}

    def _add(fi: int) -> None:
        if len(selected) < max_frames and 0 <= fi < n:
            selected.add(fi)

    for cut in frame_metrics.get("hard_cuts", []):
        cf = int(cut["frame"])
        _add(cf)
        _add(min(n - 1, cf + settle))
        _add(max(0, cf - settle))

    for beat in frame_metrics.get("action_beats", []):
        sf = int(beat["start_frame"])
        ef = max(sf, int(beat["end_frame"]) - 1)
        _add(sf)
        _add(ef)

    return sorted(selected)


def _key_pose_indices(frame_metrics: dict[str, Any], max_frames: int = 48) -> list[int]:
    """Select sharpest, cleanest high-saliency pose states per beat."""
    frames = frame_metrics["frames"]
    n = len(frames)
    if n == 0 or max_frames <= 0:
        return []
    beats = frame_metrics.get("action_beats") or [{"start_frame": 0, "end_frame": n}]
    selected: set[int] = set()
    max_blur = max(max(f["blur_score"] for f in frames), 1e-6)

    for beat in beats:
        sf = max(0, int(beat["start_frame"]))
        ef = min(n, int(beat["end_frame"]))
        if ef <= sf:
            continue
        cands = [i for i in range(sf, ef) if not frames[i].get("is_cut_bleed") and not frames[i].get("is_blur_washout")]
        if not cands:
            cands = list(range(sf, ef))
        best_i = max(
            cands,
            key=lambda i: 0.45 * (frames[i]["blur_score"] / max_blur)
            + 0.35 * frames[i].get("cleanliness_score", 1.0 - frames[i]["overlay_score"])
            + 0.20 * min(1.0, frames[i].get("residual_fg_ratio", 0.0) * 4.0),
        )
        selected.add(best_i)
        if len(selected) >= max_frames:
            break

    if 0 not in selected and len(selected) < max_frames:
        selected.add(0)
    if (n - 1) not in selected and len(selected) < max_frames:
        selected.add(n - 1)
    return sorted(selected)


def _boundary_opening_closing_indices(frame_metrics: dict[str, Any], max_frames: int = 64) -> list[int]:
    """Select cut-bleed-safe opening & closing frames for every beat (boundary interpolation)."""
    frames = frame_metrics["frames"]
    n = len(frames)
    if n == 0 or max_frames <= 0:
        return []
    beats = frame_metrics.get("action_beats") or [{"start_frame": 0, "end_frame": n}]
    selected: set[int] = set()
    for beat in beats:
        sf = max(0, int(beat["start_frame"]))
        ef = min(n, int(beat["end_frame"]))
        if ef <= sf:
            continue
        safe = [i for i in range(sf, ef) if not frames[i].get("is_cut_bleed")] or list(range(sf, ef))
        if len(selected) < max_frames:
            selected.add(safe[0])
        if len(selected) < max_frames:
            selected.add(safe[-1])
    return sorted(selected)


def _intermediate_action_indices(frame_metrics: dict[str, Any], max_frames: int = 64) -> list[int]:
    """Select safe opening + sharpest intermediate key state + closing per beat."""
    frames = frame_metrics["frames"]
    n = len(frames)
    if n == 0 or max_frames <= 0:
        return []
    beats = frame_metrics.get("action_beats") or [{"start_frame": 0, "end_frame": n}]
    fps = float(frame_metrics["fps"])
    min_sep = max(2, int(round(fps * 0.20)))
    max_blur = max(max(f["blur_score"] for f in frames), 1e-6)
    selected: set[int] = set()

    for beat in beats:
        sf = max(0, int(beat["start_frame"]))
        ef = min(n, int(beat["end_frame"]))
        if ef <= sf:
            continue
        safe = [i for i in range(sf, ef) if not frames[i].get("is_cut_bleed") and not frames[i].get("is_blur_washout")]
        if not safe:
            safe = list(range(sf, ef))
        picks = [safe[0]]
        if safe[-1] - safe[0] >= min_sep:
            picks.append(safe[-1])
        mid_cands = [i for i in safe if i - safe[0] >= min_sep and safe[-1] - i >= min_sep]
        if mid_cands:
            best_mid = max(
                mid_cands,
                key=lambda i: 0.45 * (frames[i]["blur_score"] / max_blur)
                + 0.35 * frames[i].get("cleanliness_score", 1.0 - frames[i]["overlay_score"])
                + 0.20 * min(1.0, frames[i].get("smoothed_flow_speed", 0.0) / 800.0),
            )
            picks.append(best_mid)
        for p in sorted(set(picks)):
            if len(selected) < max_frames:
                selected.add(p)
    return sorted(selected)


def _evaluate_strategy(
    name: str,
    label: str,
    selected_indices: list[int],
    frame_metrics: dict[str, Any],
    token_per_image: int,
    input_rate_per_m: float,
    fx_inr: float,
) -> dict[str, Any]:
    frames = frame_metrics["frames"]
    n = len(frames)
    fps = float(frame_metrics["fps"])
    cuts = frame_metrics.get("hard_cuts", [])
    beats = frame_metrics.get("action_beats", [])

    idxs = sorted({int(i) for i in selected_indices if 0 <= int(i) < n})
    count = len(idxs)

    energy = np.array(
        [
            0.0 if f.get("is_cut_frame") else (
                (f.get("smoothed_flow_speed", f["flow_speed"]) / 180.0)
                + f["pixel_diff"] * 10.0
                + f["hist_delta"] * 5.0
                + f.get("ssim_drop", 0.0) * 4.0
            )
            for f in frames
        ],
        dtype=np.float64,
    )
    total_energy = float(np.sum(energy))

    half_win = max(1, int(round(fps * 0.18)))
    covered = np.zeros(n, dtype=bool)
    for idx in idxs:
        covered[max(0, idx - half_win) : min(n, idx + half_win + 1)] = True
    captured_energy = float(np.sum(energy[covered]))
    energy_capture_pct = (100.0 * captured_energy / total_energy) if total_energy > 1e-9 else 100.0

    cut_tol = max(2, int(round(fps * 0.25)))
    if not cuts:
        cut_coverage_pct = 100.0
    else:
        hit = sum(1 for c in cuts if any(abs(idx - int(c["frame"])) <= cut_tol for idx in idxs))
        cut_coverage_pct = 100.0 * hit / len(cuts)

    if not beats:
        beat_coverage_pct = 100.0
    else:
        b_hit = sum(
            1 for b in beats if any(int(b["start_frame"]) <= idx < int(b["end_frame"]) for idx in idxs)
        )
        beat_coverage_pct = 100.0 * b_hit / len(beats)

    if count < 2:
        redundancy_score = 0.0
        duplicate_pairs = 0
    else:
        low_change = 0
        for a, b in zip(idxs[:-1], idxs[1:]):
            avg_pix = float(np.mean([frames[k]["pixel_diff"] for k in range(a + 1, b + 1)])) if b > a else 0.0
            sum_pix = float(np.sum([frames[k]["pixel_diff"] for k in range(a + 1, b + 1)])) if b > a else 0.0
            if (b - a) <= 2 or sum_pix < 0.08 or avg_pix < 0.015:
                low_change += 1
        duplicate_pairs = low_change
        redundancy_score = low_change / float(count - 1)

    avg_sharpness = float(np.mean([frames[i]["blur_score"] for i in idxs])) if count else 0.0
    avg_clutter = float(np.mean([frames[i].get("overlay_clutter_score", frames[i]["overlay_score"]) for i in idxs])) if count else 0.0
    cut_bleed_count = sum(1 for i in idxs if frames[i].get("is_cut_bleed"))
    blur_frame_count = sum(1 for i in idxs if frames[i].get("is_blur_washout"))

    est_tokens = count * int(token_per_image)
    est_usd = (Decimal(est_tokens) * Decimal(str(input_rate_per_m))) / Decimal("1000000")
    est_inr = est_usd * Decimal(str(fx_inr))

    return {
        "strategy": name,
        "label": label,
        "selected_indices": idxs,
        "frame_count": count,
        "motion_energy_capture_pct": _safe_float(energy_capture_pct, 2),
        "cut_coverage_pct": _safe_float(cut_coverage_pct, 2),
        "beat_coverage_pct": _safe_float(beat_coverage_pct, 2),
        "redundancy_score": _safe_float(redundancy_score, 4),
        "duplicate_pairs": int(duplicate_pairs),
        "avg_sharpness": _safe_float(avg_sharpness, 2),
        "avg_overlay_clutter": _safe_float(avg_clutter, 4),
        "cut_bleed_count": int(cut_bleed_count),
        "blur_frame_count": int(blur_frame_count),
        "estimated_input_tokens": est_tokens,
        "estimated_usd": float(est_usd.quantize(Decimal("0.00001"))),
        "estimated_inr": float(est_inr.quantize(Decimal("0.01"))),
    }


def compare_sampling_strategies(
    frame_metrics: dict[str, Any],
    token_per_image: int = 1120,
    input_rate_per_m: float = 1.50,
    fx_inr: float = 92.295,
) -> dict[str, Any]:
    """Compare uniform, adaptive, change-point, key-pose, boundary, and intermediate sampling."""
    n = int(frame_metrics["frame_count"])
    fps = float(frame_metrics["fps"])
    cap_frames = min(48, max(12, n))
    cap_beat_frames = min(64, max(12, n))

    strategies = {
        "uniform_2fps": _evaluate_strategy(
            "uniform_2fps",
            "Strategy A: Uniform 2 fps",
            _uniform_indices(n, fps, 2.0),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "uniform_4fps": _evaluate_strategy(
            "uniform_4fps",
            "Strategy B: Uniform 4 fps",
            _uniform_indices(n, fps, 4.0),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "uniform_6fps": _evaluate_strategy(
            "uniform_6fps",
            "Strategy C: Uniform 6 fps",
            _uniform_indices(n, fps, 6.0),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "adaptive_motion": _evaluate_strategy(
            "adaptive_motion",
            "Strategy D: Adaptive Motion + Boundaries",
            _adaptive_indices(frame_metrics, max_frames=cap_frames),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "change_point": _evaluate_strategy(
            "change_point",
            "Strategy E: Change-Point & Cut-Settle Sampling",
            _change_point_indices(frame_metrics, max_frames=cap_frames),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "key_pose": _evaluate_strategy(
            "key_pose",
            "Strategy F: Per-Beat Sharp Key-Pose Extraction",
            _key_pose_indices(frame_metrics, max_frames=cap_frames),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "boundary_opening_closing": _evaluate_strategy(
            "boundary_opening_closing",
            "Strategy G: Cut-Safe Opening & Closing Frames",
            _boundary_opening_closing_indices(frame_metrics, max_frames=cap_beat_frames),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
        "intermediate_action": _evaluate_strategy(
            "intermediate_action",
            "Strategy H: Opening + Key Intermediate + Closing",
            _intermediate_action_indices(frame_metrics, max_frames=cap_beat_frames),
            frame_metrics,
            token_per_image,
            input_rate_per_m,
            fx_inr,
        ),
    }

    adap = strategies["adaptive_motion"]
    inter = strategies["intermediate_action"]
    u2 = strategies["uniform_2fps"]

    rationale = (
        f"adaptive_motion selects {adap['frame_count']} analysis frames "
        f"(USD {adap['estimated_usd']:.5f} / INR {adap['estimated_inr']:.2f}), "
        f"achieving {adap['cut_coverage_pct']:.1f}% cut coverage, {adap['beat_coverage_pct']:.1f}% beat coverage, "
        f"and {adap['motion_energy_capture_pct']:.1f}% motion-energy capture with low redundancy ({adap['redundancy_score']:.3f}) "
        f"vs uniform_2fps ({u2['frame_count']} frames, redundancy {u2['redundancy_score']:.3f}); "
        f"pair with intermediate_action ({inter['frame_count']} cut-safe sharp refs, clutter={inter['avg_overlay_clutter']:.3f}) "
        f"for generation conditioning."
    )

    return {
        "pricing_assumptions": {
            "token_per_image": int(token_per_image),
            "input_rate_per_m_usd": float(input_rate_per_m),
            "fx_inr": float(fx_inr),
            "token_basis": "estimated_locally_not_provider_reported",
            "note": "Offline estimate based on assumed per-image tokens; actual billed tokens may differ.",
        },
        "strategies": strategies,
        "recommended": {
            "strategy": "adaptive_motion",
            "conditioning_strategy": "intermediate_action",
            "rationale": rationale,
        },
    }


def _save_bgr_png(bgr: np.ndarray, path: Path) -> str:
    """Unicode-safe PNG writer on Windows using PIL; returns SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_beat_index(frame_idx: int, beats: list[dict[str, Any]]) -> int | None:
    for i, b in enumerate(beats):
        if int(b["start_frame"]) <= frame_idx < int(b["end_frame"]):
            return int(b.get("beat_index", i))
    return None


def _select_clean_gen_refs(
    frames: list[dict[str, Any]],
    beats: list[dict[str, Any]],
    max_per_beat: int,
    fps: float = 24.0,
) -> list[tuple[int, int, str, str, float, str]]:
    """Select clean, sharp, non-duplicate, cut-bleed-free generation conditioning refs.

    Returns tuples of:
      (frame_idx, beat_index, reason, selection_purpose, confidence, role_hint)
    """
    if not frames or not beats or max_per_beat <= 0:
        return []

    max_blur = max(max(f["blur_score"] for f in frames), 1e-6)
    picks: list[tuple[int, int, str, str, float, str]] = []
    global_min_gap = max(2, int(round(fps * 0.22)))

    for b_pos, beat in enumerate(beats):
        b_idx = int(beat.get("beat_index", b_pos))
        sf = max(0, int(beat["start_frame"]))
        ef = min(len(frames), int(beat["end_frame"]))
        if ef <= sf:
            continue
        span = ef - sf
        k = min(max_per_beat, span)

        beat_blurs = [frames[i]["blur_score"] for i in range(sf, ef)]
        beat_med_blur = float(np.median(beat_blurs)) if beat_blurs else 0.0
        beat_blur_floor = beat_med_blur * 0.50 if beat_med_blur > 40.0 else 0.0

        # Adaptive minimum spacing inside beat prevents 1-frame-apart duplicates
        min_gap = min(global_min_gap, max(2, span // max(k + 1, 2))) if span >= 4 else 1

        edges = np.linspace(sf, ef, k + 1, dtype=int)
        used: list[int] = []
        for slot, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            if hi <= lo:
                continue
            window = list(range(lo, hi))
            # Filter out cut bleed & severe blur washout if clean candidates exist
            clean_pool = [
                i for i in window
                if not frames[i].get("is_cut_bleed")
                and not frames[i].get("is_blur_washout")
                and frames[i]["blur_score"] >= beat_blur_floor
                and all(abs(i - u) >= min_gap for u in used)
            ]
            if not clean_pool:
                clean_pool = [
                    i for i in window
                    if not frames[i].get("is_cut_bleed")
                    and all(abs(i - u) >= min_gap for u in used)
                ]
            if not clean_pool:
                clean_pool = [i for i in window if all(abs(i - u) >= max(1, min_gap // 2) for u in used)]
            if not clean_pool:
                clean_pool = [i for i in window if i not in used]
            if not clean_pool:
                continue

            best_i = clean_pool[0]
            best_score = -1e9
            for i in clean_pool:
                f = frames[i]
                clean = float(f.get("cleanliness_score", 1.0 - min(1.0, max(0.0, f["overlay_score"]))))
                sharp = min(1.0, f["blur_score"] / max_blur)
                motion_pen = min(0.35, float(f.get("flow_speed_px_s", 0.0)) / 3500.0)
                score = 0.50 * clean + 0.42 * sharp + 0.08 * (1.0 - motion_pen)
                if score > best_score:
                    best_score = score
                    best_i = i

            used.append(best_i)
            slot_label = ("opening", "intermediate", "closing")[slot] if k == 3 else (
                ("opening", "closing")[slot] if k == 2 else f"anchor_{slot + 1}"
            )
            role_hint = (
                "opening_frame" if slot == 0 else ("closing_frame" if slot == k - 1 and k > 1 else "intermediate_pose_ref")
            )
            purpose = f"generation_ref_{slot_label}"
            clutter = float(frames[best_i].get("overlay_clutter_score", frames[best_i]["overlay_score"]))
            conf = max(0.25, min(0.98, best_score))
            reason = f"clean_gen_ref_{slot_label} (clutter={clutter:.2f}, blur={frames[best_i]['blur_score']:.0f})"
            picks.append((best_i, b_idx, reason, purpose, _safe_float(conf, 3), role_hint))

    return picks


def _select_continuity_anchors(
    frames: list[dict[str, Any]],
    beats: list[dict[str, Any]],
    max_anchors: int = 8,
) -> list[tuple[int, int | None, str, str, float, str]]:
    """Select cleanest, sharpest shared character/environment continuity anchors across domains."""
    if not frames or max_anchors <= 0:
        return []

    max_blur = max(max(f["blur_score"] for f in frames), 1e-6)
    domain_groups: dict[str, list[dict[str, Any]]] = {}
    for b_pos, beat in enumerate(beats):
        dom = str(beat.get("domain") or "grounded_scene")
        domain_groups.setdefault(dom, []).append(beat)

    anchors: list[tuple[int, int | None, str, str, float, str]] = []
    used_frames: set[int] = set()

    # Pick top cleanest/sharpest frame from each distinct visual domain first
    for dom, dom_beats in sorted(domain_groups.items()):
        candidates: list[tuple[float, int, int]] = []
        for beat in dom_beats:
            b_idx = int(beat.get("beat_index", 0))
            sf = max(0, int(beat["start_frame"]))
            ef = min(len(frames), int(beat["end_frame"]))
            for i in range(sf, ef):
                f = frames[i]
                if f.get("is_cut_bleed") or f.get("is_blur_washout"):
                    continue
                clean = float(f.get("cleanliness_score", 1.0 - f["overlay_score"]))
                sharp = min(1.0, f["blur_score"] / max_blur)
                still = max(0.0, 1.0 - float(f.get("flow_speed_px_s", 0.0)) / 1400.0)
                score = 0.45 * clean + 0.40 * sharp + 0.15 * still
                candidates.append((score, i, b_idx))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0], reverse=True)
        # Take up to 2 well-separated anchors per domain (respecting max_anchors)
        per_dom_cap = max(1, min(2, max_anchors - len(anchors)))
        picked_dom = 0
        for score, fi, b_idx in candidates:
            if len(anchors) >= max_anchors or picked_dom >= per_dom_cap:
                break
            if any(abs(fi - u) < 15 for u in used_frames):
                continue
            used_frames.add(fi)
            picked_dom += 1
            reason = f"continuity_anchor_{dom} (clean={frames[fi].get('cleanliness_score', 0.0):.2f})"
            anchors.append(
                (
                    fi,
                    b_idx,
                    reason,
                    f"continuity_{dom}",
                    _safe_float(max(0.3, min(0.99, score)), 3),
                    f"shared_continuity_anchor_{dom}",
                )
            )

    # Fallback if all frames were bleed/washout on a tiny synthetic clip
    if not anchors:
        best_i = max(range(len(frames)), key=lambda i: frames[i]["blur_score"])
        b_idx = _find_beat_index(best_i, beats)
        anchors.append(
            (best_i, b_idx, "continuity_anchor_fallback", "continuity_primary", 0.7, "shared_continuity_anchor")
        )

    anchors.sort(key=lambda item: item[0])
    return anchors


def _quality_flags_for_frame(f: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if f.get("is_cut_bleed"):
        flags.append("cut_bleed_zone")
    if f.get("is_blur_washout"):
        flags.append("blur_washout")
    for z in f.get("overlay_zones_detected", []):
        flags.append(f"overlay:{z}")
    if not flags:
        flags.append("clean_plate")
    return flags


def select_frame_sets(
    video_path: Path,
    frame_metrics: dict[str, Any],
    beats: list[dict[str, Any]],
    out_dir: Path,
    max_analysis_frames: int = 48,
    max_gen_refs_per_beat: int = 3,
    max_continuity_anchors: int = 8,
    continuity_subdir: str = "refs/continuity",
) -> dict[str, Any]:
    """Extract FOUR distinct clean PNG collections (ZERO .mp4 outputs).

    Collections returned:
      1. `analysis_images` (`out_dir/analysis/`): chronological adaptive frames for multimodal analysis
      2. `generation_ref_images` (`out_dir/refs/`): cleanest sharp non-duplicate conditioning refs per beat
      3. `continuity_images` (`out_dir/refs/continuity/`): shared character/environment continuity anchors
         (nested under `refs/` so `pipeline.validate()` accepts them as valid generation refs!)
      4. `qa_images` (`out_dir/qa/`): cut-safe boundary start/mid/end frames per beat for QA
    """
    src = Path(video_path)
    out = Path(out_dir)
    analysis_dir = out / "analysis"
    refs_dir = out / "refs"
    continuity_dir = out / Path(continuity_subdir)
    qa_dir = out / "qa"
    for d in (analysis_dir, refs_dir, continuity_dir, qa_dir):
        d.mkdir(parents=True, exist_ok=True)

    frames = frame_metrics["frames"]
    n = len(frames)
    fps = float(frame_metrics.get("fps") or 24.0)
    if n == 0:
        raise ValueError("frame_metrics contains zero frames.")

    # 1. Analysis set (chronological adaptive)
    analysis_plan: list[tuple[int, int | None, str, str, float, str]] = []
    cut_set = {int(c["frame"]) for c in frame_metrics.get("hard_cuts", [])}
    beat_start_set = {int(b["start_frame"]) for b in beats}
    for fi in _adaptive_indices(frame_metrics, max_frames=max(1, max_analysis_frames)):
        if fi == 0:
            reason, purpose, conf, role = "opening", "analysis_opening", 0.98, "opening_context"
        elif fi == n - 1:
            reason, purpose, conf, role = "closing", "analysis_closing", 0.98, "closing_context"
        elif fi in cut_set:
            reason, purpose, conf, role = "hard_cut", "analysis_cut_boundary", 0.95, "cut_boundary"
        elif fi in beat_start_set:
            reason, purpose, conf, role = "beat_boundary", "analysis_beat_boundary", 0.88, "beat_start"
        else:
            reason, purpose, conf, role = "adaptive_motion_peak", "analysis_motion_sample", 0.82, "motion_sample"
        analysis_plan.append((fi, _find_beat_index(fi, beats), reason, purpose, conf, role))

    # 2. Generation reference set (cleanest low-clutter sharp non-duplicate frames per beat)
    gen_plan = _select_clean_gen_refs(frames, beats, max_gen_refs_per_beat, fps=fps)

    # 3. Shared continuity anchor set (character/environment anchors across visual domains)
    continuity_plan = _select_continuity_anchors(frames, beats, max_anchors=max_continuity_anchors)

    # 4. QA boundary set (cut-bleed-safe start / mid / end per beat)
    qa_plan: list[tuple[int, int | None, str, str, float, str]] = []
    for b_pos, beat in enumerate(beats):
        b_idx = int(beat.get("beat_index", b_pos))
        sf = max(0, min(n - 1, int(beat["start_frame"])))
        ef = max(sf, min(n - 1, int(beat["end_frame"]) - 1))
        safe = [i for i in range(sf, ef + 1) if not frames[i].get("is_cut_bleed")]
        qa_s = safe[0] if safe else sf
        qa_e = safe[-1] if safe else ef
        qa_m = (qa_s + qa_e) // 2
        seen: set[int] = set()
        for label, fi in (("start", qa_s), ("mid", qa_m), ("end", qa_e)):
            if fi in seen:
                continue
            seen.add(fi)
            qa_plan.append((fi, b_idx, f"qa_{label}", f"qa_boundary_{label}", 0.92, f"qa_{label}_reference"))

    # Decode ONLY the required frames in a single streaming pass
    needed = sorted(
        {item[0] for item in analysis_plan}
        | {item[0] for item in gen_plan}
        | {item[0] for item in continuity_plan}
        | {item[0] for item in qa_plan}
    )
    decoded: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {src}")
    try:
        target_pos = 0
        frame_idx = 0
        total_targets = len(needed)
        while target_pos < total_targets:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx == needed[target_pos]:
                decoded[frame_idx] = bgr
                target_pos += 1
            frame_idx += 1
    finally:
        cap.release()

    def _emit_set(
        plan_rows: list[tuple[int, int | None, str, str, float, str]],
        target_dir: Path,
        prefix: str,
        collection: str,
        intended_use: str,
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for rank, (fi, b_idx, reason, purpose, conf, role_hint) in enumerate(plan_rows):
            if fi not in decoded:
                raise ValueError(f"Failed to decode required frame index {fi} from {src}")
            b_tag = f"b{b_idx:02d}_" if b_idx is not None else ""
            out_path = target_dir / f"{prefix}_{b_tag}{rank:03d}_f{fi:05d}.png"
            sha = _save_bgr_png(decoded[fi], out_path)
            f = frames[fi]
            clutter = float(f.get("overlay_clutter_score", f["overlay_score"]))
            cleanliness = float(f.get("cleanliness_score", 1.0 - clutter))
            entries.append(
                {
                    "path": out_path.resolve().as_posix(),
                    "rel_path": out_path.resolve().relative_to(out.resolve()).as_posix(),
                    "collection": collection,
                    "source_frame": int(fi),
                    "timestamp": _safe_float(f["timestamp"], 4),
                    "beat_index": b_idx,
                    "reason": reason,
                    "selection_purpose": purpose,
                    "selection_confidence": _safe_float(conf, 3),
                    "sha256": sha,
                    "intended_use": intended_use,
                    "role_hint": role_hint,
                    "overlay_clutter_score": _safe_float(clutter, 5),
                    "cleanliness_score": _safe_float(cleanliness, 5),
                    # Backward-compatible aliases
                    "clean_overlay_score": _safe_float(clutter, 5),
                    "overlay_score": _safe_float(clutter, 5),
                    "blur_score": _safe_float(f["blur_score"], 3),
                    "is_cut_bleed": bool(f.get("is_cut_bleed", False)),
                    "quality_flags": _quality_flags_for_frame(f),
                }
            )
        return entries

    analysis_images = _emit_set(
        analysis_plan,
        analysis_dir,
        "analysis",
        collection="analysis",
        intended_use="multimodal_visual_analysis",
    )
    generation_ref_images = _emit_set(
        gen_plan,
        refs_dir,
        "gen",
        collection="refs",
        intended_use="generation_conditioning",
    )
    continuity_images = _emit_set(
        continuity_plan,
        continuity_dir,
        "cont",
        collection="continuity",
        intended_use="shared_character_environment_continuity",
    )
    qa_images = _emit_set(
        qa_plan,
        qa_dir,
        "qa",
        collection="qa",
        intended_use="independent_quality_assessment",
    )

    return {
        "out_dir": out.resolve().as_posix(),
        "video_path": str(src),
        "collections": {
            "analysis": "analysis/",
            "refs": "refs/",
            "continuity": Path(continuity_subdir).as_posix() + "/",
            "qa": "qa/",
        },
        "analysis_images": analysis_images,
        "generation_ref_images": generation_ref_images,
        "continuity_images": continuity_images,
        "qa_images": qa_images,
        "counts": {
            "analysis_images": len(analysis_images),
            "generation_ref_images": len(generation_ref_images),
            "continuity_images": len(continuity_images),
            "qa_images": len(qa_images),
        },
        "mp4_outputs": 0,
    }


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 3)] + "..."


def _load_sheet_font(size: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_contact_sheet(
    images: list[dict[str, Any]],
    output_path: Path,
    cols: int = 3,
    tile_width: int = 240,
    title: str | None = None,
    show_quality_badges: bool = True,
) -> Path:
    """Render a high-clarity annotated chronological PIL contact sheet from PNG records."""
    if not images:
        raise ValueError("images must be non-empty to build a contact sheet.")
    cols = max(1, int(cols))
    tile_width = max(80, int(tile_width))

    ordered = sorted(images, key=lambda item: (int(item.get("source_frame", 0)), float(item.get("timestamp", 0.0))))
    sample_path = Path(ordered[0]["path"])
    with Image.open(sample_path) as sample_img:
        sw, sh = sample_img.size
    tile_height = max(60, int(round(tile_width * (sh / max(sw, 1)))))
    label_h = 58 if show_quality_badges else 44
    header_h = 34 if title else 0
    pad = 8

    rows = math.ceil(len(ordered) / cols)
    canvas_w = cols * tile_width + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_height + label_h) + (rows + 1) * pad

    sheet = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_sheet_font(15)
    font_main = _load_sheet_font(12)
    font_sub = _load_sheet_font(11)

    if title:
        draw.rectangle([0, 0, canvas_w, header_h], fill=(24, 28, 38))
        draw.text((pad, 8), f"{title}  ({len(ordered)} frames)", fill=(240, 244, 252), font=font_hdr)

    max_chars = max(16, tile_width // 7)
    for i, item in enumerate(ordered):
        r, c = divmod(i, cols)
        x = pad + c * (tile_width + pad)
        y = header_h + pad + r * (tile_height + label_h + pad)

        with Image.open(Path(item["path"])) as im:
            tile = im.convert("RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))

        # Status accent bar along top of label strip (green=clean, amber=caption/hud, red=cut-bleed)
        clutter = float(item.get("overlay_clutter_score", item.get("overlay_score", 0.0)))
        is_bleed = bool(item.get("is_cut_bleed", False))
        accent = (230, 82, 72) if is_bleed else ((238, 182, 68) if clutter >= 0.22 else (78, 204, 132))

        draw.rectangle([x, y + tile_height, x + tile_width, y + tile_height + label_h], fill=(26, 30, 38))
        draw.rectangle([x, y + tile_height, x + tile_width, y + tile_height + 3], fill=accent)

        b_idx = item.get("beat_index")
        b_txt = f" b{int(b_idx):02d}" if b_idx is not None else ""
        line1 = f"f{int(item.get('source_frame', 0)):05d} | {float(item.get('timestamp', 0.0)):.2f}s{b_txt}"
        purpose = str(item.get("selection_purpose") or item.get("reason", ""))
        line2 = _truncate_text(purpose, max_chars)
        draw.text((x + 6, y + tile_height + 6), line1, fill=(238, 242, 250), font=font_main)
        draw.text((x + 6, y + tile_height + 22), line2, fill=(168, 192, 220), font=font_sub)

        if show_quality_badges:
            sharp = float(item.get("blur_score", 0.0))
            sha_short = str(item.get("sha256", ""))[:7]
            sha_tag = f" #{sha_short}" if sha_short else ""
            line3 = _truncate_text(f"clut={clutter:.2f} shp={sharp:.0f}{sha_tag}", max_chars)
            draw.text((x + 6, y + tile_height + 38), line3, fill=accent, font=font_sub)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def build_scene_breakdown(
    frame_metrics: dict[str, Any],
    beats: list[dict[str, Any]] | None = None,
    frame_sets: dict[str, Any] | None = None,
    title: str | None = None,
) -> str:
    """Produce a human-readable Markdown scene & beat breakdown from local CV analysis."""
    beat_list = beats if beats is not None else list(frame_metrics.get("action_beats", []))
    cuts = list(frame_metrics.get("hard_cuts", []))
    header = title or f"Scene & Beat Breakdown: {Path(str(frame_metrics.get('video_path', 'video'))).name}"

    lines = [
        f"# {header}",
        "",
        f"- **Source:** `{frame_metrics.get('video_path', '')}`",
        f"- **Resolution / FPS / Frames / Duration:** "
        f"{frame_metrics.get('width', 0)}x{frame_metrics.get('height', 0)} @ "
        f"{float(frame_metrics.get('fps', 0.0)):.5f} fps, "
        f"{frame_metrics.get('frame_count', 0)} frames ({float(frame_metrics.get('duration', 0.0)):.4f}s)",
        f"- **Detected Hard Cuts:** {len(cuts)} | **Detected Action Beats:** {len(beat_list)}",
        f"- **Measurement Basis:** `{frame_metrics.get('source', 'measured_locally')}` — {frame_metrics.get('disclaimer', DISCLAIMER)}",
        "",
        "## Detected Hard Cuts",
        "",
    ]

    if cuts:
        lines.append("| Frame | Time (s) | Pixel Diff | Hist Delta | SSIM Drop | Cut Score | Confidence |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for c in cuts:
            lines.append(
                f"| f{int(c['frame']):05d} | {float(c['timestamp']):.3f} | "
                f"{float(c.get('pixel_diff', 0.0)):.4f} | {float(c.get('hist_delta', 0.0)):.4f} | "
                f"{float(c.get('ssim_drop', 0.0)):.4f} | {float(c.get('cut_score', 0.0)):.4f} | "
                f"{float(c.get('confidence', 0.0)):.3f} |"
            )
    else:
        lines.append("_No hard cuts detected._")

    lines.extend(["", "## Beat-by-Beat Visual & Motion Breakdown", ""])
    for b in beat_list:
        b_idx = int(b.get("beat_index", 0))
        cm = b.get("camera_motion") or {}
        sm = b.get("residual_subject_motion") or {}
        sr = b.get("subject_region") or {}
        qs = b.get("quality_summary") or {}
        hud_list = ", ".join(qs.get("hud_zones_detected") or []) or "none"
        lines.extend(
            [
                f"### Beat {b_idx:02d} — {float(b.get('start_time', 0.0)):.2f}s to {float(b.get('end_time', 0.0)):.2f}s "
                f"(f{int(b.get('start_frame', 0)):05d}–f{int(b.get('end_frame', 0)):05d}, "
                f"{float(b.get('duration', 0.0)):.2f}s, `{b.get('transition', 'continuous')}`, domain `{b.get('domain', 'unknown')}`)",
                f"- **Cinematic Direction:** {b.get('cinematic_direction') or b.get('camera_summary', '')}",
                f"- **Camera Motion:** {cm.get('cinematic_direction', b.get('camera_summary', ''))} "
                f"[speed=`{cm.get('speed_class', 'n/a')}`, accel=`{cm.get('acceleration_profile', 'n/a')}`, shake=`{cm.get('shake_level', 'low')}`]",
                f"- **Subject Position & Motion:** {sr.get('screen_position', 'center')} ({sr.get('movement_description', 'steady')}, "
                f"{sr.get('scale_change', 'consistent')}); {sm.get('description', 'minimal relative motion')}",
                f"- **Background / Parallax:** {b.get('background_movement', 'stable')}",
                f"- **Plate Quality & Overlays:** median sharpness `{qs.get('median_sharpness', 0.0):.1f}`, "
                f"avg clutter `{qs.get('avg_overlay_clutter', 0.0):.3f}`, detected overlays: `{hud_list}`",
            ]
        )
        half_segs = b.get("half_second_segments") or []
        if half_segs:
            lines.append("- **Half-Second Motion Cadence:**")
            for seg_item in half_segs:
                lines.append(f"  - {seg_item.get('cinematic_line', '')}")
        lines.append("")

    if frame_sets:
        counts = frame_sets.get("counts") or {}
        lines.extend(
            [
                "## Extracted Image Collections (Zero `.mp4` References)",
                "",
                f"- `analysis/`: {counts.get('analysis_images', 0)} frames (multimodal visual understanding)",
                f"- `refs/`: {counts.get('generation_ref_images', 0)} frames (clean generation conditioning)",
                f"- `refs/continuity/`: {counts.get('continuity_images', 0)} frames (shared character & environment anchors)",
                f"- `qa/`: {counts.get('qa_images', 0)} frames (independent quality assessment)",
                "",
            ]
        )
        cont = frame_sets.get("continuity_images") or []
        if cont:
            lines.append("### Continuity Anchors")
            for c_img in cont:
                lines.append(
                    f"- `{c_img.get('rel_path', '')}` (f{int(c_img.get('source_frame', 0)):05d}, "
                    f"{float(c_img.get('timestamp', 0.0)):.2f}s, role=`{c_img.get('role_hint', '')}`, "
                    f"clutter=`{float(c_img.get('overlay_clutter_score', 0.0)):.3f}`, sha256=`{str(c_img.get('sha256', ''))[:12]}`)"
                )
            lines.append("")

    return "\n".join(lines) + "\n"
