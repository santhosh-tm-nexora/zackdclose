"""Independent multi-metric generation quality evaluation system (100% offline/local).

Compares generated takes or assembled videos against reference footage across 10
independent dimensions — NEVER relying solely on SSIM or raw pixel differences:
  1. Temporal alignment (duration/FPS delta + best-lag envelope cross-correlation)
  2. Composition similarity (3x3 edge-density grid + dilated Canny IoU + Sobel + aux SSIM)
  3. Subject position / region tracking (foreground saliency/motion centroid & bbox IoU)
  4. Camera motion direction & relative speed agreement (Farneback flow + RANSAC affine,
     excluding cut frames, physical camera sign convention: +pan_x=right, +tilt_up=up)
  5. Motion energy & consistency (energy ratio, late-clip collapse detector, sharpness, flicker)
  6. Environmental & lighting consistency (luma shift, contrast ratio, exposure stability)
  7. Color distribution (properly L1-normalized HSV & CIE Lab histogram + perceptual dE)
  8. Transition / cut timing offset & hallucinated-cut detection
  9. Narration completeness & audio sync (FFprobe + PCM RMS/peak/silence/bleed + loudnorm)
 10. Caption timing alignment (retained-window bounds, wps, overlaps, safe-zone check)

Severity classification (`Critical`, `Major`, `Minor`, `Acceptable`):
  - ANY `Critical` finding strictly blocks automatic approval (`approval_blocked=True`).
  - Uncertain semantic/creative decisions (character likeness, exact spoken pronunciation,
    narrator voice timbre, artistic staging) ALWAYS require human approval
    (`human_approval_required=True`, `auto_approval_allowed=False`).
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import FFMPEG, FFPROBE
from .media import probe, run, scale_and_pad
from .planning import read_json, write_json

SEVERITIES = ("Critical", "Major", "Minor", "Acceptable")
OPTICAL_FLOW_DISCLAIMER = (
    "Optical flow and RANSAC affine metrics are local 2D screen-space estimates "
    "(normalized to px/s @ 1080px width), not recovered 3D camera coordinates."
)

# Measurable, documented classification thresholds (calibrated against tornado RE & production gates).
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "temporal": {
        "duration_delta_critical_s": 0.25,
        "duration_delta_major_s": 0.10,
        "duration_delta_minor_s": 0.04,
        "fps_tolerance": 0.25,
        "lag_major_s": 0.35,
        "lag_minor_s": 0.15,
    },
    "composition": {
        "edge_grid_cos_critical": 0.30,
        "edge_grid_cos_major": 0.50,
        "edge_grid_cos_minor": 0.70,
        "edge_iou_major": 0.12,
        "ssim_aux_critical": 0.12,
        "ssim_aux_major": 0.25,
    },
    "subject_region": {
        "centroid_dist_major": 0.32,
        "centroid_dist_minor": 0.18,
        "bbox_iou_major": 0.15,
    },
    "camera_motion": {
        "direction_cos_major": 0.10,
        "direction_cos_minor": 0.40,
        "speed_ratio_low_major": 0.40,
        "speed_ratio_low_minor": 0.65,
        "speed_ratio_high_major": 2.20,
        "speed_ratio_high_minor": 1.55,
        "min_moving_speed_px_s": 25.0,
    },
    "motion_energy": {
        "late_clip_collapse_critical": 0.22,
        "late_clip_collapse_major": 0.40,
        "sharpness_ratio_major": 0.35,
        "sharpness_ratio_minor": 0.60,
        "flicker_luma_std_major": 14.0,
    },
    "lighting": {
        "luma_shift_critical": 45.0,
        "luma_shift_major": 22.0,
        "luma_shift_minor": 10.0,
        "contrast_ratio_low_major": 0.50,
        "contrast_ratio_high_major": 1.85,
        "exposure_jump_major": 28.0,
    },
    "color": {
        "hsv_bhattacharyya_critical": 0.75,
        "hsv_bhattacharyya_major": 0.50,
        "hsv_bhattacharyya_minor": 0.30,
        "lab_delta_e_critical": 32.0,
        "lab_delta_e_major": 18.0,
        "lab_delta_e_minor": 9.0,
    },
    "transitions": {
        "cut_match_tolerance_s": 0.25,
        "cut_offset_major_s": 0.20,
        "cut_offset_minor_s": 0.09,
        "unexpected_extra_cuts_critical": 3,
        "unexpected_extra_cuts_major": 1,
    },
    "audio": {
        "av_sync_critical_s": 0.12,
        "av_sync_major_s": 0.06,
        "true_peak_critical_dbtp": -0.3,
        "true_peak_major_dbtp": -1.0,
        "missing_speech_silence_critical_pct": 85.0,
        "excessive_silence_major_pct": 55.0,
        "trim_bleed_rms_major_dbfs": -30.0,
        "cut_edge_rms_minor_dbfs": -16.0,
        "loudness_target_lufs": -14.0,
        "loudness_tolerance_lu": 2.5,
    },
    "captions": {
        "max_wps_major": 3.2,
        "max_wps_minor": 2.8,
        "overflow_critical_s": 0.15,
        "safe_zone_y_min": 0.76,
        "safe_zone_y_max": 0.86,
    },
}


def _sf(value: float | int | np.floating | None, digits: int = 4) -> float:
    if value is None:
        return 0.0
    v = float(value)
    if not math.isfinite(v):
        return 0.0
    return round(v, digits)


def _resize_work(bgr: np.ndarray, work_width: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= work_width:
        return bgr
    scale = work_width / float(w)
    new_h = max(2, int(round(h * scale)))
    if new_h % 2:
        new_h += 1
    return cv2.resize(bgr, (int(work_width), new_h), interpolation=cv2.INTER_AREA)


def _load_video_frames(
    video_path: Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    work_width: int = 180,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    """Decode video frames in [start_s, end_s] at work_width with accurate timestamps."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    try:
        meta = probe(path)
        fps = float(Fraction(meta["fps"]))
    except Exception:
        meta = {}
        fps = 0.0

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps if fps > 0 else (cap_fps if cap_fps > 0 else 24.0)
    orig_w = int(meta.get("width") or cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(meta.get("height") or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = idx / fps
            if idx == 0 and (orig_w == 0 or orig_h == 0):
                orig_h, orig_w = bgr.shape[:2]
            if t + 1e-6 >= start_s and (end_s is None or t <= end_s + 1e-6):
                frames.append(_resize_work(bgr, work_width))
                timestamps.append(round(t - start_s, 6))
            elif end_s is not None and t > end_s + 1.0 / fps:
                break
            idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Zero frames decoded from {path} in range [{start_s}, {end_s}].")

    full_dur = float(meta.get("seconds") or (idx / fps))
    clip_dur = (end_s - start_s) if end_s is not None else full_dur
    info = {
        "path": str(path),
        "fps": _sf(fps, 6),
        "width": orig_w,
        "height": orig_h,
        "decoded_frames": len(frames),
        "duration_s": _sf(min(clip_dur, len(frames) / fps) if end_s is not None else full_dur, 4),
        "audio": bool(meta.get("audio", False)),
    }
    return frames, timestamps, info


def _load_frame_list(paths_or_arrays: list[Any], fps: float = 24.0, work_width: int = 180) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    orig_w, orig_h = 0, 0
    for i, item in enumerate(paths_or_arrays):
        if isinstance(item, np.ndarray):
            bgr = item
        else:
            p = Path(item)
            if not p.is_file():
                raise FileNotFoundError(f"Reference image not found: {p}")
            rgb = np.array(Image.open(p).convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if i == 0:
            orig_h, orig_w = bgr.shape[:2]
        frames.append(_resize_work(bgr, work_width))
        timestamps.append(round(i / max(fps, 1.0), 6))
    if not frames:
        raise ValueError("Empty frame list supplied for evaluation.")
    info = {
        "path": "<frame_list>",
        "fps": _sf(fps, 4),
        "width": orig_w,
        "height": orig_h,
        "decoded_frames": len(frames),
        "duration_s": _sf(len(frames) / max(fps, 1.0), 4),
        "audio": False,
    }
    return frames, timestamps, info


def _align_frames_by_time(
    ref_frames: list[np.ndarray],
    ref_ts: list[float],
    gen_frames: list[np.ndarray],
    gen_ts: list[float],
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Align generated frames to nearest-timestamp reference frames."""
    if not ref_frames or not gen_frames:
        return [], [], []
    ref_arr = np.asarray(ref_ts, dtype=np.float64)
    aligned_ref: list[np.ndarray] = []
    aligned_gen: list[np.ndarray] = []
    aligned_t: list[float] = []
    target_h, target_w = ref_frames[0].shape[:2]
    for g_frame, gt in zip(gen_frames, gen_ts):
        idx = int(np.argmin(np.abs(ref_arr - gt)))
        rf = ref_frames[idx]
        gf = g_frame
        if gf.shape[:2] != (target_h, target_w):
            gf = cv2.resize(gf, (target_w, target_h), interpolation=cv2.INTER_AREA)
        aligned_ref.append(rf)
        aligned_gen.append(gf)
        aligned_t.append(gt)
    return aligned_ref, aligned_gen, aligned_t


def _ssim_gray(g1: np.ndarray, g2: np.ndarray) -> float:
    """Fast local Gaussian-windowed SSIM on float32 grayscale images [0..255]."""
    x = g1.astype(np.float32)
    y = g2.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (np.maximum(sigma_x2, 0.0) + np.maximum(sigma_y2, 0.0) + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def _normalized_hsv_hist(bgr: np.ndarray) -> np.ndarray:
    """Properly L1-normalized 3D HSV histogram (alpha=1.0, never zeroed)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 1e-9:
        hist /= total
    return hist


def _normalized_lab_hist(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 1e-9:
        hist /= total
    return hist


def _edge_grid_vector(edges: np.ndarray, grid: int = 3) -> np.ndarray:
    h, w = edges.shape[:2]
    vec = []
    for r in range(grid):
        r0, r1 = int(r * h / grid), int((r + 1) * h / grid)
        for c in range(grid):
            c0, c1 = int(c * w / grid), int((c + 1) * w / grid)
            cell = edges[r0:max(r0 + 1, r1), c0:max(c0 + 1, c1)]
            vec.append(float(np.mean(cell > 0)))
    return np.asarray(vec, dtype=np.float64)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 and nb < 1e-9:
        return 1.0
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _radial_unit_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = xs - (w - 1) * 0.5
    ry = ys - (h - 1) * 0.5
    norm = np.sqrt(rx * rx + ry * ry) + 1e-6
    return rx / norm, ry / norm


def _compute_sequence_signals(
    frames: list[np.ndarray],
    fps: float,
) -> dict[str, Any]:
    """Compute per-frame optical flow (physical camera sign), cuts, luma, sharpness, and subject regions."""
    n = len(frames)
    if n == 0:
        return {}
    h, w = frames[0].shape[:2]
    rx_u, ry_u = _radial_unit_grid(h, w)
    scale_1080_s = (1080.0 / max(w, 1)) * max(fps, 1.0)

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    hists = [_normalized_hsv_hist(f) for f in frames]
    lumas = [float(np.mean(g)) for g in grays]
    luma_stds = [float(np.std(g)) for g in grays]
    sharpness = [float(cv2.Laplacian(g, cv2.CV_64F).var()) for g in grays]

    pixel_diffs = [0.0]
    hist_deltas = [0.0]
    ssim_drops = [0.0]
    cam_pan_px_s = [0.0]   # + = camera pans RIGHT (pixels move left: -global_dx)
    cam_tilt_px_s = [0.0]  # + = camera tilts UP (pixels move down: +global_dy)
    cam_div_px_s = [0.0]   # + = push/zoom in
    flow_speed_px_s = [0.0]
    subject_boxes: list[tuple[float, float, float, float]] = []
    subject_centers: list[tuple[float, float]] = []

    for i in range(n):
        g = grays[i]
        # Default saliency from Sobel gradient magnitude weighted toward interior
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        sal = cv2.magnitude(gx, gy)

        if i > 0:
            prev_g = grays[i - 1]
            pdiff = float(np.mean(cv2.absdiff(g, prev_g))) / 255.0
            hdelta = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
            sdrop = max(0.0, 1.0 - _ssim_gray(prev_g, g))
            pixel_diffs.append(pdiff)
            hist_deltas.append(hdelta)
            ssim_drops.append(sdrop)

            flow = cv2.calcOpticalFlowFarneback(
                prev_g, g, None,
                pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            fx, fy = flow[..., 0], flow[..., 1]
            mag = np.sqrt(fx * fx + fy * fy)

            # Robust global motion via RANSAC partial affine on tracked LK corners, with median flow fallback.
            global_dx = float(np.median(fx))
            global_dy = float(np.median(fy))
            pts0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=80, qualityLevel=0.05, minDistance=8)
            if pts0 is not None and len(pts0) >= 8:
                pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, pts0, None)
                if pts1 is not None and status is not None:
                    good0 = pts0[status.ravel() == 1]
                    good1 = pts1[status.ravel() == 1]
                    if len(good0) >= 6:
                        mat, inliers = cv2.estimateAffinePartial2D(
                            good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0
                        )
                        if mat is not None and inliers is not None and int(inliers.sum()) >= 5:
                            global_dx = float(mat[0, 2])
                            global_dy = float(mat[1, 2])

            # Physical camera direction convention (matches vision.py):
            # camera pan right -> pixels move left (dx < 0) -> cam_pan = -global_dx
            # camera tilt up   -> pixels move down (dy > 0) -> cam_tilt_up = +global_dy
            cam_pan_px_s.append(-global_dx * scale_1080_s)
            cam_tilt_px_s.append(global_dy * scale_1080_s)
            cam_div_px_s.append(float(np.mean(fx * rx_u + fy * ry_u)) * scale_1080_s)
            flow_speed_px_s.append(float(np.mean(mag)) * scale_1080_s)

            # Combine residual foreground motion with gradient saliency for subject region tracking.
            res_mag = np.sqrt((fx - global_dx) ** 2 + (fy - global_dy) ** 2)
            sal = sal / (float(np.max(sal)) + 1e-6) + 1.5 * (res_mag / (float(np.max(res_mag)) + 1e-6))

        thr = float(np.percentile(sal, 82))
        mask = sal >= max(thr, 1e-4)
        ys, xs = np.where(mask)
        if len(xs) >= 4:
            x0, x1 = float(xs.min()) / max(w - 1, 1), float(xs.max()) / max(w - 1, 1)
            y0, y1 = float(ys.min()) / max(h - 1, 1), float(ys.max()) / max(h - 1, 1)
            cx = float(np.mean(xs)) / max(w - 1, 1)
            cy = float(np.mean(ys)) / max(h - 1, 1)
        else:
            x0, y0, x1, y1, cx, cy = 0.25, 0.25, 0.75, 0.75, 0.5, 0.5
        subject_boxes.append((x0, y0, x1, y1))
        subject_centers.append((cx, cy))

    # Detect hard cuts using combined pixel_diff + L1-normalized HSV hist_delta + SSIM drop.
    cuts_detected: list[dict[str, Any]] = []
    cut_mask = [False] * n
    if n >= 3:
        comb = np.array(
            [0.40 * p + 0.35 * h_d + 0.25 * s_d for p, h_d, s_d in zip(pixel_diffs, hist_deltas, ssim_drops)],
            dtype=np.float64,
        )
        med = float(np.median(comb[1:]))
        mad = max(float(np.median(np.abs(comb[1:] - med))), 1e-4)
        dyn_thr = max(0.28, med + 4.5 * 1.4826 * mad)
        debounce = max(3, int(round(fps * 0.22)))
        raw_cuts: list[tuple[int, float]] = []
        for i in range(1, n):
            strong = (pixel_diffs[i] >= 0.16 and hist_deltas[i] >= 0.25) or (
                pixel_diffs[i] >= 0.28 and ssim_drops[i] >= 0.45
            )
            if comb[i] >= dyn_thr or strong:
                lo, hi = max(1, i - 2), min(n, i + 3)
                if comb[i] >= float(np.max(comb[lo:hi])) - 1e-9:
                    raw_cuts.append((i, float(comb[i])))
        picked: list[tuple[int, float]] = []
        for idx_c, sc in raw_cuts:
            if not picked or idx_c - picked[-1][0] >= debounce:
                picked.append((idx_c, sc))
            elif sc > picked[-1][1]:
                picked[-1] = (idx_c, sc)
        for idx_c, sc in picked:
            cut_mask[idx_c] = True
            cuts_detected.append({
                "frame": idx_c,
                "time_s": _sf(idx_c / max(fps, 1.0), 4),
                "cut_score": _sf(sc, 4),
                "pixel_diff": _sf(pixel_diffs[idx_c], 4),
                "hist_delta": _sf(hist_deltas[idx_c], 4),
                "ssim_drop": _sf(ssim_drops[idx_c], 4),
            })

    return {
        "grays": grays,
        "hists": hists,
        "lumas": lumas,
        "luma_stds": luma_stds,
        "sharpness": sharpness,
        "cam_pan_px_s": cam_pan_px_s,
        "cam_tilt_px_s": cam_tilt_px_s,
        "cam_div_px_s": cam_div_px_s,
        "flow_speed_px_s": flow_speed_px_s,
        "subject_boxes": subject_boxes,
        "subject_centers": subject_centers,
        "cuts": cuts_detected,
        "cut_mask": cut_mask,
    }


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _best_lag_correlation(sig_a: list[float], sig_b: list[float], fps: float, max_lag_s: float = 1.0) -> tuple[float, float, float]:
    """Return (lag0_corr, best_lag_s, best_corr). Positive lag means sig_b trails sig_a."""
    a = np.asarray(sig_a, dtype=np.float64)
    b = np.asarray(sig_b, dtype=np.float64)
    n = min(len(a), len(b))
    if n < 4:
        return 0.0, 0.0, 0.0
    a, b = a[:n], b[:n]
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 1.0 if np.allclose(a, b, atol=1e-4) else 0.0, 0.0, 1.0 if np.allclose(a, b, atol=1e-4) else 0.0

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) < 3 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    lag0 = _corr(a, b)
    max_lag = min(n // 3, max(1, int(round(max_lag_s * fps))))
    best_lag = 0
    best_c = lag0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            continue
        if lag > 0:
            c = _corr(a[:-lag], b[lag:])
        else:
            c = _corr(a[-lag:], b[:lag])
        if c > best_c:
            best_c = c
            best_lag = lag
    return _sf(lag0, 4), _sf(best_lag / max(fps, 1.0), 4), _sf(best_c, 4)


def inspect_audio_locally(
    media_path: Path,
    *,
    retained_duration_s: float | None = None,
    expect_speech: bool = True,
) -> dict[str, Any]:
    """Offline audio inspection via FFprobe + 16kHz PCM RMS envelope + loudnorm Pass 1."""
    path = Path(media_path)
    if not path.is_file():
        return {"available": False, "error": f"File not found: {path}"}

    try:
        raw_meta = json.loads(
            run(FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path)
        )
    except Exception as exc:
        return {"available": False, "error": f"ffprobe failed: {exc}"}

    streams = raw_meta.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    v_dur = float(v_stream.get("duration") or raw_meta.get("format", {}).get("duration") or 0.0) if v_stream else 0.0
    v_start = float(v_stream.get("start_time") or 0.0) if v_stream else 0.0

    if a_stream is None:
        return {
            "available": True,
            "has_audio": False,
            "video_duration_s": _sf(v_dur, 4),
            "audio_duration_s": 0.0,
            "av_duration_diff_s": _sf(v_dur, 4),
            "av_start_offset_s": 0.0,
            "expect_speech": expect_speech,
            "missing_audio_stream": True,
            "human_audio_review_required": True,
            "offline_vs_live_boundary": "Audio stream absent; speech completeness and narrator voice cannot pass.",
        }

    a_dur = float(a_stream.get("duration") or raw_meta.get("format", {}).get("duration") or 0.0)
    a_start = float(a_stream.get("start_time") or 0.0)

    # Extract 16kHz mono s16le PCM locally for RMS, silence, trim-bleed, and cut-edge analysis.
    sr = 16000
    pcm_bytes = run(FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-")
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    if len(samples) == 0:
        peak_dbfs = -120.0
        mean_rms_dbfs = -120.0
        silence_pct = 100.0
        trim_bleed_dbfs = -120.0
        start_edge_dbfs = -120.0
        end_edge_dbfs = -120.0
        bg_floor_dbfs = -120.0
        speech_active_bins: list[bool] = []
    else:
        peak_lin = float(np.max(np.abs(samples)))
        peak_dbfs = 20.0 * math.log10(max(peak_lin, 1e-6))
        win = max(1, int(sr * 0.1))  # 100ms bins
        n_bins = max(1, len(samples) // win)
        trimmed = samples[: n_bins * win].reshape(n_bins, win)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
        mean_rms_dbfs = float(np.mean(rms_db))
        silence_pct = float(np.mean(rms_db < -45.0) * 100.0)
        bg_floor_dbfs = float(np.percentile(rms_db, 15))
        speech_active_bins = [bool(v >= -38.0) for v in rms_db]

        # Check cut-edge boundary energy (first and last 60ms of retained audio)
        ret_samples = (
            samples[: min(len(samples), int(retained_duration_s * sr))]
            if retained_duration_s and retained_duration_s > 0
            else samples
        )
        if len(ret_samples) > 0:
            edge_n = min(len(ret_samples), max(1, int(sr * 0.06)))
            start_edge_rms = float(np.sqrt(np.mean(ret_samples[:edge_n] ** 2) + 1e-12))
            end_edge_rms = float(np.sqrt(np.mean(ret_samples[-edge_n:] ** 2) + 1e-12))
            start_edge_dbfs = 20.0 * math.log10(max(start_edge_rms, 1e-6))
            end_edge_dbfs = 20.0 * math.log10(max(end_edge_rms, 1e-6))
        else:
            start_edge_dbfs = -120.0
            end_edge_dbfs = -120.0

        # Check trimmed tail region for unintended speech bleed!
        if retained_duration_s and a_dur > retained_duration_s + 0.12:
            tail_start = int(retained_duration_s * sr)
            tail = samples[tail_start:]
            if len(tail) >= int(sr * 0.08):
                tail_rms = float(np.sqrt(np.mean(tail * tail) + 1e-12))
                trim_bleed_dbfs = 20.0 * math.log10(max(tail_rms, 1e-6))
            else:
                trim_bleed_dbfs = -120.0
        else:
            trim_bleed_dbfs = -120.0

    # Measure EBU R128 loudness (I, TP, LRA) via FFmpeg loudnorm Pass 1.
    loudnorm_metrics: dict[str, float | None] = {"input_i": None, "input_tp": None, "input_lra": None}
    proc = subprocess.run(
        [
            FFMPEG, "-hide_banner", "-i", str(path), "-vn",
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr or "", re.S)
    if match:
        try:
            ln = json.loads(match.group(0))
            for k in ("input_i", "input_tp", "input_lra"):
                val = ln.get(k)
                if val is not None and str(val).lower() not in ("-inf", "inf", "nan"):
                    loudnorm_metrics[k] = _sf(float(val), 2)
        except Exception:
            pass

    true_peak_dbtp = loudnorm_metrics["input_tp"] if loudnorm_metrics["input_tp"] is not None else _sf(peak_dbfs, 2)

    return {
        "available": True,
        "has_audio": True,
        "video_duration_s": _sf(v_dur, 4),
        "audio_duration_s": _sf(a_dur, 4),
        "av_duration_diff_s": _sf(abs(a_dur - v_dur), 4),
        "av_start_offset_s": _sf(abs(a_start - v_start), 4),
        "peak_dbfs": _sf(peak_dbfs, 2),
        "true_peak_dbtp": true_peak_dbtp,
        "mean_rms_dbfs": _sf(mean_rms_dbfs, 2),
        "silence_pct": _sf(silence_pct, 2),
        "background_floor_p15_dbfs": _sf(bg_floor_dbfs, 2),
        "unintended_music_floor_indicator": bool(bg_floor_dbfs > -32.0 and silence_pct < 5.0),
        "trimmed_tail_bleed_dbfs": _sf(trim_bleed_dbfs, 2),
        "start_edge_rms_dbfs": _sf(start_edge_dbfs, 2),
        "end_edge_rms_dbfs": _sf(end_edge_dbfs, 2),
        "loudnorm_i_lufs": loudnorm_metrics["input_i"],
        "loudnorm_lra_lu": loudnorm_metrics["input_lra"],
        "speech_active_100ms_bins": speech_active_bins,
        "expect_speech": expect_speech,
        "human_audio_review_required": True,
        "offline_vs_live_boundary": (
            "Offline PCM/FFprobe verifies stream presence, sync, loudness, clipping, silence, and trimmed-tail energy; "
            "word-for-word pronunciation accuracy and cross-take narrator voice timbre require human/live audio review."
        ),
    }


def _parse_srt_cues(srt_text: str) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = ts_re.search(lines[1]) or ts_re.search(lines[0])
        if not m:
            continue
        s0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        s1 = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        txt = " ".join(lines[2:]) if ts_re.search(lines[1]) else " ".join(lines[1:])
        cues.append({"start": round(s0, 3), "end": round(s1, 3), "text": txt})
    return cues


def evaluate_caption_alignment(
    captions: dict[str, Any] | list[dict[str, Any]] | Path | str | None,
    *,
    retained_start_s: float = 0.0,
    retained_end_s: float | None = None,
    expected_lines: str = "",
    speech_active_bins: list[bool] | None = None,
    timing_method: str = "estimated_word_proportional",
) -> dict[str, Any]:
    """Evaluate caption timing alignment, pacing, overlaps, safe-zone placement, and audio overlap."""
    cues: list[dict[str, Any]] = []
    safe_zone_y: float | None = None
    detected_method = timing_method

    if isinstance(captions, (str, Path)):
        p = Path(captions)
        if p.is_file():
            if p.suffix.lower() == ".json":
                data = read_json(p)
                cues = list(data.get("cues") or [])
                detected_method = str(data.get("timing_method") or detected_method)
                safe_zone_y = data.get("vertical_position_norm") or (data.get("placement") or {}).get("y_norm")
            elif p.suffix.lower() == ".srt":
                cues = _parse_srt_cues(p.read_text(encoding="utf-8-sig"))
    elif isinstance(captions, dict):
        cues = list(captions.get("cues") or [])
        detected_method = str(captions.get("timing_method") or detected_method)
        safe_zone_y = captions.get("vertical_position_norm") or (captions.get("placement") or {}).get("y_norm")
    elif isinstance(captions, list):
        cues = list(captions)

    # Filter cues to take window when retained_end_s is specified
    if retained_end_s is not None:
        win_cues = [
            c for c in cues
            if float(c.get("end", 0.0)) > retained_start_s + 1e-4 and float(c.get("start", 0.0)) < retained_end_s + 2.0
        ]
    else:
        win_cues = cues

    overlaps = 0
    max_overflow_s = 0.0
    max_words_per_cue = 0
    total_words = 0
    for idx, cue in enumerate(win_cues):
        s0 = float(cue.get("start", 0.0))
        s1 = float(cue.get("end", 0.0))
        words = str(cue.get("text") or "").split()
        total_words += len(words)
        max_words_per_cue = max(max_words_per_cue, len(words))
        if retained_end_s is not None and s1 > retained_end_s:
            max_overflow_s = max(max_overflow_s, s1 - retained_end_s)
        if idx > 0 and s0 < float(win_cues[idx - 1].get("end", 0.0)) - 0.005:
            overlaps += 1

    span = (retained_end_s - retained_start_s) if (retained_end_s is not None and retained_end_s > retained_start_s) else 0.0
    if total_words == 0 and expected_lines.strip():
        total_words = len(expected_lines.split())
    wps = (total_words / span) if span > 0 else 0.0

    # Audio speech-envelope overlap when 100ms PCM bins are available
    audio_overlap_pct: float | None = None
    if speech_active_bins and win_cues:
        covered_active = 0
        covered_total = 0
        for cue in win_cues:
            b0 = max(0, int(round((float(cue["start"]) - retained_start_s) * 10)))
            b1 = min(len(speech_active_bins), int(round((float(cue["end"]) - retained_start_s) * 10)))
            for b in range(b0, b1):
                covered_total += 1
                if speech_active_bins[b]:
                    covered_active += 1
        if covered_total > 0:
            audio_overlap_pct = _sf(100.0 * covered_active / covered_total, 2)

    return {
        "evaluated": bool(win_cues or expected_lines.strip()),
        "timing_method": detected_method,
        "cue_count": len(win_cues),
        "word_count": total_words,
        "words_per_second": _sf(wps, 3),
        "max_words_per_cue": max_words_per_cue,
        "overlapping_cues": overlaps,
        "max_retained_overflow_s": _sf(max_overflow_s, 4),
        "vertical_position_norm": safe_zone_y,
        "audio_speech_overlap_pct": audio_overlap_pct,
    }


def classify_findings(
    metrics: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify multi-metric evaluation findings into Critical / Major / Minor / Acceptable.

    Policy:
      - ANY Critical finding strictly blocks approval (`approval_blocked=True`, `auto_approval_allowed=False`).
      - Uncertain semantic/creative checks ALWAYS set `human_approval_required=True` and
        `auto_approval_allowed=False` so automated CV never rubber-stamps creative output.
    """
    thr = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    findings: list[dict[str, Any]] = []

    def _add(severity: str, dimension: str, code: str, message: str, measured: Any = None, limit: Any = None) -> None:
        if severity not in SEVERITIES:
            raise ValueError(f"Invalid severity: {severity}")
        findings.append({
            "severity": severity,
            "dimension": dimension,
            "code": code,
            "message": message,
            "measured": measured,
            "threshold": limit,
        })

    # 1. Temporal alignment
    temp = metrics.get("temporal_alignment") or {}
    t_thr = thr["temporal"]
    dur_delta = abs(float(temp.get("duration_delta_s") or 0.0))
    if dur_delta > t_thr["duration_delta_critical_s"]:
        _add("Critical", "temporal_alignment", "duration_mismatch_critical",
             f"Duration delta {dur_delta:.3f}s exceeds critical limit {t_thr['duration_delta_critical_s']}s.",
             dur_delta, t_thr["duration_delta_critical_s"])
    elif dur_delta > t_thr["duration_delta_major_s"]:
        _add("Major", "temporal_alignment", "duration_mismatch_major",
             f"Duration delta {dur_delta:.3f}s exceeds major limit {t_thr['duration_delta_major_s']}s.",
             dur_delta, t_thr["duration_delta_major_s"])
    elif dur_delta > t_thr["duration_delta_minor_s"]:
        _add("Minor", "temporal_alignment", "duration_mismatch_minor",
             f"Duration delta {dur_delta:.3f}s slightly exceeds {t_thr['duration_delta_minor_s']}s.",
             dur_delta, t_thr["duration_delta_minor_s"])
    else:
        _add("Acceptable", "temporal_alignment", "duration_aligned",
             f"Duration aligned within {dur_delta:.3f}s.", dur_delta, t_thr["duration_delta_minor_s"])

    gen_fps = float(temp.get("gen_fps") or 24.0)
    if abs(gen_fps - 24.0) > t_thr["fps_tolerance"]:
        _add("Critical", "temporal_alignment", "fps_non_24",
             f"Generated FPS {gen_fps:.3f} deviates from required 24.0 fps.", gen_fps, 24.0)

    best_lag = abs(float(temp.get("motion_best_lag_s") or 0.0))
    if best_lag > t_thr["lag_major_s"]:
        _add("Major", "temporal_alignment", "temporal_lag_drift",
             f"Motion envelope lags/leads reference by {best_lag:.3f}s.", best_lag, t_thr["lag_major_s"])
    elif best_lag > t_thr["lag_minor_s"]:
        _add("Minor", "temporal_alignment", "temporal_lag_minor",
             f"Minor motion envelope offset ({best_lag:.3f}s).", best_lag, t_thr["lag_minor_s"])

    # 2. Composition similarity (structural grid + edge IoU + aux SSIM)
    comp = metrics.get("composition_similarity") or {}
    c_thr = thr["composition"]
    grid_cos = float(comp.get("edge_grid_cosine_mean") or 0.0)
    if grid_cos < c_thr["edge_grid_cos_critical"]:
        _add("Critical", "composition_similarity", "structural_layout_broken",
             f"3x3 edge-layout cosine {grid_cos:.3f} below critical threshold {c_thr['edge_grid_cos_critical']}.",
             grid_cos, c_thr["edge_grid_cos_critical"])
    elif grid_cos < c_thr["edge_grid_cos_major"]:
        _add("Major", "composition_similarity", "structural_layout_drift",
             f"3x3 edge-layout cosine {grid_cos:.3f} indicates substantial framing/layout mismatch.",
             grid_cos, c_thr["edge_grid_cos_major"])
    elif grid_cos < c_thr["edge_grid_cos_minor"]:
        _add("Minor", "composition_similarity", "structural_layout_minor_shift",
             f"3x3 edge-layout cosine {grid_cos:.3f} shows moderate framing variation.",
             grid_cos, c_thr["edge_grid_cos_minor"])
    else:
        _add("Acceptable", "composition_similarity", "structural_layout_aligned",
             f"3x3 edge-layout cosine {grid_cos:.3f} matches reference composition.", grid_cos, c_thr["edge_grid_cos_minor"])

    ssim_aux = float(comp.get("ssim_aux_mean") or 0.0)
    if ssim_aux < c_thr["ssim_aux_critical"]:
        _add("Critical", "composition_similarity", "ssim_aux_collapse",
             f"Auxiliary SSIM {ssim_aux:.3f} collapsed below {c_thr['ssim_aux_critical']} (likely wrong scene or corrupted frame).",
             ssim_aux, c_thr["ssim_aux_critical"])
    elif ssim_aux < c_thr["ssim_aux_major"]:
        _add("Major", "composition_similarity", "ssim_aux_low",
             f"Auxiliary SSIM {ssim_aux:.3f} below {c_thr['ssim_aux_major']}.", ssim_aux, c_thr["ssim_aux_major"])

    # 3. Subject position / region tracking
    subj = metrics.get("subject_region_tracking") or {}
    s_thr = thr["subject_region"]
    c_dist = float(subj.get("centroid_distance_mean_norm") or 0.0)
    if c_dist > s_thr["centroid_dist_major"]:
        _add("Major", "subject_region_tracking", "subject_position_drift",
             f"Foreground saliency centroid drifted {c_dist:.3f} (normalized frame units) from reference.",
             c_dist, s_thr["centroid_dist_major"])
    elif c_dist > s_thr["centroid_dist_minor"]:
        _add("Minor", "subject_region_tracking", "subject_position_minor_offset",
             f"Foreground saliency centroid offset {c_dist:.3f}.", c_dist, s_thr["centroid_dist_minor"])
    else:
        _add("Acceptable", "subject_region_tracking", "subject_region_aligned",
             f"Foreground subject region aligned (centroid dist {c_dist:.3f}).", c_dist, s_thr["centroid_dist_minor"])

    # 4. Camera motion direction & relative speed
    cam = metrics.get("camera_motion_agreement") or {}
    cm_thr = thr["camera_motion"]
    if int(cam.get("moving_frame_pairs") or 0) >= 3:
        dir_cos = float(cam.get("direction_cosine_mean") or 0.0)
        if dir_cos < cm_thr["direction_cos_major"]:
            _add("Major", "camera_motion_agreement", "camera_direction_mismatch",
                 f"2D optical-flow camera direction cosine {dir_cos:.3f} disagrees with reference motion.",
                 dir_cos, cm_thr["direction_cos_major"])
        elif dir_cos < cm_thr["direction_cos_minor"]:
            _add("Minor", "camera_motion_agreement", "camera_direction_partial",
                 f"2D optical-flow direction cosine {dir_cos:.3f} shows partial direction drift.",
                 dir_cos, cm_thr["direction_cos_minor"])
        else:
            _add("Acceptable", "camera_motion_agreement", "camera_direction_aligned",
                 f"2D optical-flow direction cosine {dir_cos:.3f} agrees with reference.", dir_cos, cm_thr["direction_cos_minor"])

        spd_ratio = float(cam.get("relative_speed_ratio") or 1.0)
        if spd_ratio < cm_thr["speed_ratio_low_major"] or spd_ratio > cm_thr["speed_ratio_high_major"]:
            _add("Major", "camera_motion_agreement", "camera_speed_mismatch",
                 f"Relative motion speed ratio {spd_ratio:.2f}x outside [{cm_thr['speed_ratio_low_major']}, {cm_thr['speed_ratio_high_major']}].",
                 spd_ratio, [cm_thr["speed_ratio_low_major"], cm_thr["speed_ratio_high_major"]])
        elif spd_ratio < cm_thr["speed_ratio_low_minor"] or spd_ratio > cm_thr["speed_ratio_high_minor"]:
            _add("Minor", "camera_motion_agreement", "camera_speed_variance",
                 f"Relative motion speed ratio {spd_ratio:.2f}x shows moderate pacing difference.",
                 spd_ratio, [cm_thr["speed_ratio_low_minor"], cm_thr["speed_ratio_high_minor"]])

    # 5. Motion energy & late-clip collapse
    me = metrics.get("motion_energy_consistency") or {}
    me_thr = thr["motion_energy"]
    late_ratio = me.get("late_clip_retention_ratio")
    if isinstance(late_ratio, (int, float)):
        if late_ratio < me_thr["late_clip_collapse_critical"]:
            _add("Critical", "motion_energy_consistency", "late_clip_motion_collapse",
                 f"Severe late-clip motion collapse ({late_ratio:.2f}x of reference tail energy).",
                 late_ratio, me_thr["late_clip_collapse_critical"])
        elif late_ratio < me_thr["late_clip_collapse_major"]:
            _add("Major", "motion_energy_consistency", "late_clip_motion_damping",
                 f"Significant late-clip motion damping ({late_ratio:.2f}x of reference tail energy).",
                 late_ratio, me_thr["late_clip_collapse_major"])

    sharp_ratio = float(me.get("sharpness_ratio_gen_div_ref") or 1.0)
    if sharp_ratio < me_thr["sharpness_ratio_major"]:
        _add("Major", "motion_energy_consistency", "excessive_blur_or_smoothing",
             f"Sharpness ratio {sharp_ratio:.2f}x indicates heavy blur/generative over-smoothing.",
             sharp_ratio, me_thr["sharpness_ratio_major"])
    elif sharp_ratio < me_thr["sharpness_ratio_minor"]:
        _add("Minor", "motion_energy_consistency", "moderate_softness",
             f"Sharpness ratio {sharp_ratio:.2f}x is softer than reference.", sharp_ratio, me_thr["sharpness_ratio_minor"])

    # 6. Lighting & environment consistency
    light = metrics.get("lighting_environment_consistency") or {}
    l_thr = thr["lighting"]
    luma_shift = abs(float(light.get("luma_shift_gen_minus_ref") or 0.0))
    if luma_shift > l_thr["luma_shift_critical"]:
        _add("Critical", "lighting_environment_consistency", "exposure_shift_critical",
             f"Mean luminance shifted by {luma_shift:.1f} (0-255 scale), breaking environment lighting.",
             luma_shift, l_thr["luma_shift_critical"])
    elif luma_shift > l_thr["luma_shift_major"]:
        _add("Major", "lighting_environment_consistency", "exposure_shift_major",
             f"Mean luminance shifted by {luma_shift:.1f} (0-255 scale).", luma_shift, l_thr["luma_shift_major"])
    elif luma_shift > l_thr["luma_shift_minor"]:
        _add("Minor", "lighting_environment_consistency", "exposure_shift_minor",
             f"Minor luminance shift of {luma_shift:.1f}.", luma_shift, l_thr["luma_shift_minor"])
    else:
        _add("Acceptable", "lighting_environment_consistency", "lighting_consistent",
             f"Luminance consistent within {luma_shift:.1f}.", luma_shift, l_thr["luma_shift_minor"])

    # 7. Color distribution (HSV + Lab)
    col = metrics.get("color_distribution") or {}
    col_thr = thr["color"]
    hsv_dist = float(col.get("hsv_bhattacharyya_mean") or 0.0)
    lab_de = float(col.get("lab_delta_e_mean") or 0.0)
    if hsv_dist > col_thr["hsv_bhattacharyya_critical"] or lab_de > col_thr["lab_delta_e_critical"]:
        _add("Critical", "color_distribution", "color_palette_broken",
             f"Color distribution diverges severely (HSV Bhattacharyya={hsv_dist:.3f}, Lab dE={lab_de:.1f}).",
             {"hsv_bhattacharyya": hsv_dist, "lab_delta_e": lab_de},
             {"hsv": col_thr["hsv_bhattacharyya_critical"], "lab_de": col_thr["lab_delta_e_critical"]})
    elif hsv_dist > col_thr["hsv_bhattacharyya_major"] or lab_de > col_thr["lab_delta_e_major"]:
        _add("Major", "color_distribution", "color_tint_shift",
             f"Notable color palette shift (HSV Bhattacharyya={hsv_dist:.3f}, Lab dE={lab_de:.1f}).",
             {"hsv_bhattacharyya": hsv_dist, "lab_delta_e": lab_de},
             {"hsv": col_thr["hsv_bhattacharyya_major"], "lab_de": col_thr["lab_delta_e_major"]})
    elif hsv_dist > col_thr["hsv_bhattacharyya_minor"] or lab_de > col_thr["lab_delta_e_minor"]:
        _add("Minor", "color_distribution", "color_tint_minor",
             f"Minor color grading shift (HSV={hsv_dist:.3f}, Lab dE={lab_de:.1f}).",
             {"hsv_bhattacharyya": hsv_dist, "lab_delta_e": lab_de},
             {"hsv": col_thr["hsv_bhattacharyya_minor"], "lab_de": col_thr["lab_delta_e_minor"]})
    else:
        _add("Acceptable", "color_distribution", "color_palette_aligned",
             f"Color distribution matches reference (HSV={hsv_dist:.3f}, Lab dE={lab_de:.1f}).",
             {"hsv_bhattacharyya": hsv_dist, "lab_delta_e": lab_de}, col_thr["hsv_bhattacharyya_minor"])

    # 8. Transition / cut timing offset & hallucinated cuts
    tr = metrics.get("transition_cut_alignment") or {}
    tr_thr = thr["transitions"]
    extra_cuts = int(tr.get("unexpected_extra_cuts") or 0)
    if extra_cuts >= tr_thr["unexpected_extra_cuts_critical"]:
        _add("Critical", "transition_cut_alignment", "hallucinated_cuts_critical",
             f"Detected {extra_cuts} unintended internal hard cuts not present in reference.",
             extra_cuts, tr_thr["unexpected_extra_cuts_critical"])
    elif extra_cuts >= tr_thr["unexpected_extra_cuts_major"]:
        _add("Major", "transition_cut_alignment", "hallucinated_cuts_major",
             f"Detected {extra_cuts} unexpected internal jump cut(s).", extra_cuts, tr_thr["unexpected_extra_cuts_major"])

    max_cut_off = float(tr.get("max_matched_cut_offset_s") or 0.0)
    if max_cut_off > tr_thr["cut_offset_major_s"]:
        _add("Major", "transition_cut_alignment", "cut_timing_offset_major",
             f"Matched cut timing offset {max_cut_off:.3f}s exceeds {tr_thr['cut_offset_major_s']}s.",
             max_cut_off, tr_thr["cut_offset_major_s"])
    elif max_cut_off > tr_thr["cut_offset_minor_s"]:
        _add("Minor", "transition_cut_alignment", "cut_timing_offset_minor",
             f"Minor cut timing offset ({max_cut_off:.3f}s).", max_cut_off, tr_thr["cut_offset_minor_s"])

    # 9. Narration completeness & audio sync
    aud = metrics.get("narration_audio_checks") or {}
    a_thr = thr["audio"]
    if aud.get("available"):
        if aud.get("missing_audio_stream") and aud.get("expect_speech", True):
            _add("Critical", "narration_audio_checks", "missing_audio_stream",
                 "Generated clip has no audio stream despite required narration/SFX.", False, True)
        elif aud.get("has_audio"):
            av_diff = float(aud.get("av_duration_diff_s") or 0.0)
            if av_diff > a_thr["av_sync_critical_s"]:
                _add("Critical", "narration_audio_checks", "av_sync_critical",
                     f"Audio/video duration mismatch {av_diff:.3f}s exceeds {a_thr['av_sync_critical_s']}s.",
                     av_diff, a_thr["av_sync_critical_s"])
            elif av_diff > a_thr["av_sync_major_s"]:
                _add("Major", "narration_audio_checks", "av_sync_major",
                     f"Audio/video duration mismatch {av_diff:.3f}s.", av_diff, a_thr["av_sync_major_s"])

            tp = aud.get("true_peak_dbtp")
            if isinstance(tp, (int, float)):
                if tp > a_thr["true_peak_critical_dbtp"]:
                    _add("Critical", "narration_audio_checks", "audio_clipping_critical",
                         f"Audio true peak {tp:.2f} dBTP clips above {a_thr['true_peak_critical_dbtp']} dBTP.",
                         tp, a_thr["true_peak_critical_dbtp"])
                elif tp > a_thr["true_peak_major_dbtp"]:
                    _add("Major", "narration_audio_checks", "audio_peak_hot",
                         f"Audio true peak {tp:.2f} dBTP exceeds -1.0 dBTP headroom limit.",
                         tp, a_thr["true_peak_major_dbtp"])

            sil = float(aud.get("silence_pct") or 0.0)
            if aud.get("expect_speech") and sil >= a_thr["missing_speech_silence_critical_pct"]:
                _add("Critical", "narration_audio_checks", "missing_narration_silence",
                     f"Narrated clip is {sil:.1f}% silent (<-45 dBFS); narration appears missing.",
                     sil, a_thr["missing_speech_silence_critical_pct"])
            elif aud.get("expect_speech") and sil >= a_thr["excessive_silence_major_pct"]:
                _add("Major", "narration_audio_checks", "excessive_silence",
                     f"Narrated clip has {sil:.1f}% silence.", sil, a_thr["excessive_silence_major_pct"])

            bleed = float(aud.get("trimmed_tail_bleed_dbfs") or -120.0)
            if bleed > a_thr["trim_bleed_rms_major_dbfs"]:
                _add("Major", "narration_audio_checks", "trimmed_tail_speech_bleed",
                     f"Detected high audio energy ({bleed:.1f} dBFS) inside trimmed trailing region.",
                     bleed, a_thr["trim_bleed_rms_major_dbfs"])

            if aud.get("unintended_music_floor_indicator"):
                _add("Minor", "narration_audio_checks", "elevated_background_floor",
                     "Continuous elevated audio floor detected; verify no unintended background music was generated.",
                     aud.get("background_floor_p15_dbfs"), -32.0)

    # 10. Caption timing alignment
    cap = metrics.get("caption_timing_alignment") or {}
    cap_thr = thr["captions"]
    if cap.get("evaluated"):
        ovf = float(cap.get("max_retained_overflow_s") or 0.0)
        if ovf > cap_thr["overflow_critical_s"]:
            _add("Critical", "caption_timing_alignment", "caption_overflows_retained_window",
                 f"Caption cue overflows retained take duration by {ovf:.3f}s.", ovf, cap_thr["overflow_critical_s"])
        if int(cap.get("overlapping_cues") or 0) > 0:
            _add("Major", "caption_timing_alignment", "overlapping_caption_cues",
                 f"Found {cap['overlapping_cues']} overlapping caption cue(s).", cap["overlapping_cues"], 0)
        wps = float(cap.get("words_per_second") or 0.0)
        if wps > cap_thr["max_wps_major"]:
            _add("Major", "caption_timing_alignment", "caption_pacing_too_fast",
                 f"Speaking/caption rate {wps:.2f} wps exceeds {cap_thr['max_wps_major']} wps.", wps, cap_thr["max_wps_major"])
        elif wps > cap_thr["max_wps_minor"]:
            _add("Minor", "caption_timing_alignment", "caption_pacing_tight",
                 f"Speaking/caption rate {wps:.2f} wps slightly exceeds {cap_thr['max_wps_minor']} wps.", wps, cap_thr["max_wps_minor"])
        y_pos = cap.get("vertical_position_norm")
        if isinstance(y_pos, (int, float)):
            if y_pos < cap_thr["safe_zone_y_min"] or y_pos > cap_thr["safe_zone_y_max"]:
                _add("Major", "caption_timing_alignment", "caption_outside_safe_zone",
                     f"Caption vertical position {y_pos:.3f} outside safe zone [{cap_thr['safe_zone_y_min']}, {cap_thr['safe_zone_y_max']}].",
                     y_pos, [cap_thr["safe_zone_y_min"], cap_thr["safe_zone_y_max"]])

    counts = {sev: sum(1 for f in findings if f["severity"] == sev) for sev in SEVERITIES}
    approval_blocked = counts["Critical"] > 0

    human_review_items = [
        "Character & prop identity likeness (helmet, goggles, uniform/ghillie suit, rifle geometry) against clean reference plates.",
        "Clean-plate compliance audit: confirm zero hallucinated AI text, numbers, reticles, or watermarks.",
        "Narrator voice timbre, exact scripted wording, ballistic term pronunciation, and cross-take voice continuity.",
        "Physical plausibility of camera motion, projectile/terrain parallax, and artistic transition feel.",
    ]

    if approval_blocked:
        overall_status = "BLOCKED_CRITICAL"
    elif counts["Major"] > 0:
        overall_status = "NEEDS_CORRECTION_OR_HUMAN_REVIEW"
    else:
        overall_status = "PENDING_HUMAN_APPROVAL"

    return {
        "overall_status": overall_status,
        "approval_blocked": approval_blocked,
        "auto_approval_allowed": False,  # Semantic/creative decisions ALWAYS require human approval.
        "human_approval_required": True,
        "severity_counts": counts,
        "findings": findings,
        "human_review_items": human_review_items,
    }


def _load_pil_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_comparison_sheet(
    ref_frames_bgr: list[np.ndarray],
    gen_frames_bgr: list[np.ndarray],
    timestamps_s: list[float],
    out_path: Path,
    *,
    take_id: str = "",
    status_label: str = "",
    metric_badges: list[str] | None = None,
    max_pairs: int = 6,
    tile_width: int = 200,
) -> Path:
    """Render an aligned Reference (top) vs Generated (bottom) visual comparison sheet PNG."""
    n = min(len(ref_frames_bgr), len(gen_frames_bgr), len(timestamps_s))
    if n == 0:
        raise ValueError("Cannot render comparison sheet from empty frame lists.")

    indices = (
        list(range(n))
        if n <= max_pairs
        else [round(i * (n - 1) / max(1, max_pairs - 1)) for i in range(max_pairs)]
    )
    sample_h, sample_w = ref_frames_bgr[0].shape[:2]
    tile_h = max(40, int(round(tile_width * sample_h / max(sample_w, 1))))
    pad = 12
    header_h = 64
    label_h = 24
    cols = len(indices)

    canvas_w = pad + cols * (tile_width + pad)
    canvas_h = header_h + 2 * (tile_h + label_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    title_font = _load_pil_font(16)
    small_font = _load_pil_font(12)

    title = f"Reference vs Generated Comparison — {take_id or 'clip'}"
    if status_label:
        title += f"  [{status_label}]"
    draw.text((pad, 10), title, fill=(245, 248, 252), font=title_font)
    if metric_badges:
        draw.text((pad, 36), " | ".join(metric_badges[:5]), fill=(180, 210, 240), font=small_font)

    for col, idx in enumerate(indices):
        x = pad + col * (tile_width + pad)
        y_ref = header_h
        y_gen = header_h + tile_h + label_h + pad

        ref_rgb = cv2.cvtColor(ref_frames_bgr[idx], cv2.COLOR_BGR2RGB)
        gen_rgb = cv2.cvtColor(gen_frames_bgr[idx], cv2.COLOR_BGR2RGB)
        ref_pil = Image.fromarray(ref_rgb).resize((tile_width, tile_h), Image.Resampling.LANCZOS)
        gen_pil = Image.fromarray(gen_rgb).resize((tile_width, tile_h), Image.Resampling.LANCZOS)

        sheet.paste(ref_pil, (x, y_ref + label_h))
        sheet.paste(gen_pil, (x, y_gen + label_h))

        t_str = f"t={timestamps_s[idx]:.2f}s"
        draw.text((x + 2, y_ref + 4), f"REF  {t_str}", fill=(120, 225, 165), font=small_font)
        draw.text((x + 2, y_gen + 4), f"GEN  {t_str}", fill=(255, 200, 95), font=small_font)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def build_side_by_side_preview(
    ref_video: Path,
    gen_video: Path,
    out_path: Path,
    *,
    ref_start_s: float = 0.0,
    ref_duration_s: float | None = None,
    target_width: int = 360,
    target_height: int = 640,
    fps: int = 24,
) -> Path:
    """Create a synchronized side-by-side MP4 preview (Left=Reference, Right=Generated) via FFmpeg."""
    ref_p = Path(ref_video)
    gen_p = Path(gen_video)
    out_p = Path(out_path)
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference video not found: {ref_p}")
    if not gen_p.is_file():
        raise FileNotFoundError(f"Generated video not found: {gen_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ref_args: list[Any] = []
    if ref_start_s > 0:
        ref_args.extend(["-ss", f"{ref_start_s:.4f}"])
    if ref_duration_s is not None and ref_duration_s > 0:
        ref_args.extend(["-t", f"{ref_duration_s:.4f}"])
    ref_args.extend(["-i", ref_p])

    filter_graph = (
        f"[0:v]{scale_and_pad(target_width, target_height)},fps={fps}[left];"
        f"[1:v]{scale_and_pad(target_width, target_height)},fps={fps}[right];"
        "[left][right]hstack=inputs=2:shortest=1[v]"
    )
    run(
        FFMPEG, "-v", "error", "-y",
        *ref_args,
        "-i", gen_p,
        "-filter_complex", filter_graph,
        "-map", "[v]", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        out_p,
    )
    return out_p


def evaluate_take(
    ref_source: Path | list[Any],
    gen_video_path: Path,
    take: dict[str, Any] | None = None,
    *,
    ref_start_s: float | None = None,
    ref_end_s: float | None = None,
    captions: dict[str, Any] | list[dict[str, Any]] | Path | str | None = None,
    out_dir: Path | None = None,
    work_width: int = 180,
    thresholds: dict[str, Any] | None = None,
    build_preview_mp4: bool = False,
) -> dict[str, Any]:
    """Run full 10-dimension offline evaluation of one generated take against reference footage."""
    take = take or {}
    take_id = str(take.get("id") or take.get("take_id") or Path(gen_video_path).stem)
    fps_edit = float(take.get("fps") or 24.0)
    retained_s = (
        (int(take["end"]) - int(take["start"])) / fps_edit
        if ("start" in take and "end" in take and int(take["end"]) > int(take["start"]))
        else None
    )
    expected_dur = float(take.get("seconds") or retained_s or 0.0)
    expected_lines = str(take.get("lines") or "").strip()
    expect_speech = bool(expected_lines) or not bool(take.get("sfx_only", False))

    gen_frames, gen_ts, gen_info = _load_video_frames(Path(gen_video_path), work_width=work_width)
    if isinstance(ref_source, list):
        ref_frames, ref_ts, ref_info = _load_frame_list(ref_source, fps=fps_edit, work_width=work_width)
        ref_is_video = False
    else:
        r_start = ref_start_s if ref_start_s is not None else (int(take.get("start", 0)) / fps_edit if "start" in take else 0.0)
        r_end = ref_end_s if ref_end_s is not None else (
            r_start + retained_s if retained_s is not None else None
        )
        ref_frames, ref_ts, ref_info = _load_video_frames(
            Path(ref_source), start_s=r_start, end_s=r_end, work_width=work_width
        )
        ref_is_video = True

    aligned_ref, aligned_gen, aligned_t = _align_frames_by_time(ref_frames, ref_ts, gen_frames, gen_ts)
    ref_sig = _compute_sequence_signals(aligned_ref, fps=gen_info["fps"])
    gen_sig = _compute_sequence_signals(aligned_gen, fps=gen_info["fps"])

    n = len(aligned_ref)
    # 1. Temporal alignment
    target_ref_dur = retained_s if retained_s is not None else ref_info["duration_s"]
    compare_dur = expected_dur if expected_dur > 0 else target_ref_dur
    dur_delta_s = abs(gen_info["duration_s"] - compare_dur)
    luma_lag0, luma_best_lag, luma_best_r = _best_lag_correlation(ref_sig["lumas"], gen_sig["lumas"], gen_info["fps"])
    mot_lag0, mot_best_lag, mot_best_r = _best_lag_correlation(
        ref_sig["flow_speed_px_s"], gen_sig["flow_speed_px_s"], gen_info["fps"]
    )
    temporal_alignment = {
        "ref_duration_s": _sf(target_ref_dur, 4),
        "gen_duration_s": _sf(gen_info["duration_s"], 4),
        "expected_duration_s": _sf(compare_dur, 4),
        "duration_delta_s": _sf(dur_delta_s, 4),
        "ref_frames": ref_info["decoded_frames"],
        "gen_frames": gen_info["decoded_frames"],
        "gen_fps": gen_info["fps"],
        "luma_lag0_corr": luma_lag0,
        "luma_best_lag_s": luma_best_lag,
        "luma_best_corr": luma_best_r,
        "motion_lag0_corr": mot_lag0,
        "motion_best_lag_s": mot_best_lag,
        "motion_best_corr": mot_best_r,
    }

    # 2. Composition similarity (structural 3x3 edge grid + dilated Canny IoU + Sobel + aux SSIM)
    edge_grid_sims: list[float] = []
    edge_ious: list[float] = []
    sobel_corrs: list[float] = []
    ssims: list[float] = []
    maes: list[float] = []
    kernel3 = np.ones((3, 3), dtype=np.uint8)

    for rf, gf, rg, gg in zip(aligned_ref, aligned_gen, ref_sig["grays"], gen_sig["grays"]):
        re_map = cv2.Canny(rg, 80, 180)
        ge_map = cv2.Canny(gg, 80, 180)
        edge_grid_sims.append(_cosine_sim(_edge_grid_vector(re_map, 3), _edge_grid_vector(ge_map, 3)))
        rd = cv2.dilate(re_map, kernel3) > 0
        gd = cv2.dilate(ge_map, kernel3) > 0
        union = int(np.sum(rd | gd))
        inter = int(np.sum(rd & gd))
        edge_ious.append(float(inter / union) if union > 0 else 1.0)

        rs = cv2.magnitude(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3)).ravel()
        gs = cv2.magnitude(cv2.Sobel(gg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gg, cv2.CV_32F, 0, 1, ksize=3)).ravel()
        sobel_corrs.append(_cosine_sim(rs, gs))

        ssims.append(_ssim_gray(rg, gg))
        maes.append(float(np.mean(cv2.absdiff(rf, gf))) / 255.0)

    composition_similarity = {
        "edge_grid_cosine_mean": _sf(float(np.mean(edge_grid_sims)), 4),
        "edge_grid_cosine_p10": _sf(float(np.percentile(edge_grid_sims, 10)), 4),
        "edge_iou_dilated_mean": _sf(float(np.mean(edge_ious)), 4),
        "sobel_structure_cosine_mean": _sf(float(np.mean(sobel_corrs)), 4),
        "ssim_aux_mean": _sf(float(np.mean(ssims)), 4),
        "ssim_aux_min": _sf(float(np.min(ssims)), 4),
        "mae_aux_mean": _sf(float(np.mean(maes)), 4),
        "note": "Multi-structural score (3x3 edge layout + dilated Canny IoU + Sobel); SSIM/MAE are auxiliary only.",
    }

    # 3. Subject position / region tracking
    c_dists = [
        math.hypot(rc[0] - gc[0], rc[1] - gc[1])
        for rc, gc in zip(ref_sig["subject_centers"], gen_sig["subject_centers"])
    ]
    b_ious = [
        _bbox_iou(rb, gb) for rb, gb in zip(ref_sig["subject_boxes"], gen_sig["subject_boxes"])
    ]
    subject_region_tracking = {
        "centroid_distance_mean_norm": _sf(float(np.mean(c_dists)), 4),
        "centroid_distance_p90_norm": _sf(float(np.percentile(c_dists, 90)), 4),
        "region_bbox_iou_mean": _sf(float(np.mean(b_ious)), 4),
        "ref_mean_center": [_sf(float(np.mean([c[0] for c in ref_sig["subject_centers"]])), 3),
                            _sf(float(np.mean([c[1] for c in ref_sig["subject_centers"]])), 3)],
        "gen_mean_center": [_sf(float(np.mean([c[0] for c in gen_sig["subject_centers"]])), 3),
                            _sf(float(np.mean([c[1] for c in gen_sig["subject_centers"]])), 3)],
    }

    # 4. Camera motion direction & relative speed agreement (EXCLUDE cut frames!)
    min_move = (thresholds or DEFAULT_THRESHOLDS)["camera_motion"]["min_moving_speed_px_s"]
    valid_motion_idx = [
        i for i in range(1, n)
        if not ref_sig["cut_mask"][i] and not gen_sig["cut_mask"][i]
    ]
    dir_cosines: list[float] = []
    ref_speeds_v: list[float] = []
    gen_speeds_v: list[float] = []
    for i in valid_motion_idx:
        rs = ref_sig["flow_speed_px_s"][i]
        gs = gen_sig["flow_speed_px_s"][i]
        ref_speeds_v.append(rs)
        gen_speeds_v.append(gs)
        if rs >= min_move and gs >= min_move:
            rv = np.array([ref_sig["cam_pan_px_s"][i], ref_sig["cam_tilt_px_s"][i]], dtype=np.float64)
            gv = np.array([gen_sig["cam_pan_px_s"][i], gen_sig["cam_tilt_px_s"][i]], dtype=np.float64)
            if np.linalg.norm(rv) > 5.0 and np.linalg.norm(gv) > 5.0:
                dir_cosines.append(_cosine_sim(rv, gv))

    ref_mean_spd = float(np.mean(ref_speeds_v)) if ref_speeds_v else 0.0
    gen_mean_spd = float(np.mean(gen_speeds_v)) if gen_speeds_v else 0.0
    rel_speed_ratio = (gen_mean_spd / ref_mean_spd) if ref_mean_spd > 5.0 else (1.0 if gen_mean_spd <= 15.0 else 2.0)

    pan_r, _, _ = _best_lag_correlation(
        [ref_sig["cam_pan_px_s"][i] for i in valid_motion_idx],
        [gen_sig["cam_pan_px_s"][i] for i in valid_motion_idx],
        gen_info["fps"], max_lag_s=0.5,
    )
    tilt_r, _, _ = _best_lag_correlation(
        [ref_sig["cam_tilt_px_s"][i] for i in valid_motion_idx],
        [gen_sig["cam_tilt_px_s"][i] for i in valid_motion_idx],
        gen_info["fps"], max_lag_s=0.5,
    )
    zoom_r, _, _ = _best_lag_correlation(
        [ref_sig["cam_div_px_s"][i] for i in valid_motion_idx],
        [gen_sig["cam_div_px_s"][i] for i in valid_motion_idx],
        gen_info["fps"], max_lag_s=0.5,
    )

    camera_motion_agreement = {
        "disclaimer": OPTICAL_FLOW_DISCLAIMER,
        "sign_convention": "+pan_px_s = camera pan right; +tilt_up_px_s = camera tilt up; +div_px_s = zoom in",
        "excluded_cut_frames": sum(1 for i in range(1, n) if ref_sig["cut_mask"][i] or gen_sig["cut_mask"][i]),
        "moving_frame_pairs": len(dir_cosines),
        "direction_cosine_mean": _sf(float(np.mean(dir_cosines)), 4) if dir_cosines else 1.0,
        "positive_direction_agreement_pct": _sf(
            100.0 * sum(1 for c in dir_cosines if c > 0) / len(dir_cosines), 2
        ) if dir_cosines else 100.0,
        "ref_mean_speed_px_s": _sf(ref_mean_spd, 2),
        "gen_mean_speed_px_s": _sf(gen_mean_spd, 2),
        "relative_speed_ratio": _sf(rel_speed_ratio, 3),
        "pan_corr": pan_r,
        "tilt_corr": tilt_r,
        "zoom_div_corr": zoom_r,
    }

    # 5. Motion energy & late-clip collapse + sharpness + flicker
    late_retention: float | None = None
    if len(valid_motion_idx) >= 8:
        q_start = int(len(valid_motion_idx) * 0.75)
        tail_idx = valid_motion_idx[q_start:]
        ref_tail = float(np.mean([ref_sig["flow_speed_px_s"][i] for i in tail_idx]))
        gen_tail = float(np.mean([gen_sig["flow_speed_px_s"][i] for i in tail_idx]))
        if ref_tail >= 35.0:
            late_retention = _sf(gen_tail / ref_tail, 3)

    ref_sharp_med = float(np.median(ref_sig["sharpness"])) if ref_sig["sharpness"] else 1.0
    gen_sharp_med = float(np.median(gen_sig["sharpness"])) if gen_sig["sharpness"] else 1.0
    sharp_ratio = (gen_sharp_med / ref_sharp_med) if ref_sharp_med > 1e-3 else 1.0

    # Frame-to-frame luma flicker on non-cut frames
    non_cut_luma_steps = [
        abs(gen_sig["lumas"][i] - gen_sig["lumas"][i - 1])
        for i in range(1, n)
        if not gen_sig["cut_mask"][i]
    ]
    motion_energy_consistency = {
        "mean_energy_ratio": _sf(rel_speed_ratio, 3),
        "late_clip_retention_ratio": late_retention,
        "ref_median_sharpness": _sf(ref_sharp_med, 2),
        "gen_median_sharpness": _sf(gen_sharp_med, 2),
        "sharpness_ratio_gen_div_ref": _sf(sharp_ratio, 3),
        "gen_non_cut_luma_flicker_std": _sf(float(np.std(non_cut_luma_steps)), 3) if non_cut_luma_steps else 0.0,
    }

    # 6. Environmental & lighting consistency
    ref_luma_mean = float(np.mean(ref_sig["lumas"]))
    gen_luma_mean = float(np.mean(gen_sig["lumas"]))
    ref_con_mean = float(np.mean(ref_sig["luma_stds"]))
    gen_con_mean = float(np.mean(gen_sig["luma_stds"]))
    max_exp_jump = max(non_cut_luma_steps) if non_cut_luma_steps else 0.0
    shadow_clip = float(np.mean([np.mean(g < 8) for g in gen_sig["grays"]]) * 100.0)
    highlight_clip = float(np.mean([np.mean(g > 247) for g in gen_sig["grays"]]) * 100.0)

    lighting_environment_consistency = {
        "ref_luma_mean": _sf(ref_luma_mean, 2),
        "gen_luma_mean": _sf(gen_luma_mean, 2),
        "luma_shift_gen_minus_ref": _sf(gen_luma_mean - ref_luma_mean, 2),
        "contrast_ratio_gen_div_ref": _sf(gen_con_mean / max(ref_con_mean, 1.0), 3),
        "max_non_cut_exposure_jump": _sf(max_exp_jump, 2),
        "gen_shadow_clip_pct": _sf(shadow_clip, 2),
        "gen_highlight_clip_pct": _sf(highlight_clip, 2),
    }

    # 7. Color distribution (HSV + CIE Lab)
    hsv_dists: list[float] = []
    lab_dists: list[float] = []
    lab_dL: list[float] = []
    lab_da: list[float] = []
    lab_db: list[float] = []
    lab_des: list[float] = []
    for rf, gf, rh, gh in zip(aligned_ref, aligned_gen, ref_sig["hists"], gen_sig["hists"]):
        hsv_dists.append(float(cv2.compareHist(rh, gh, cv2.HISTCMP_BHATTACHARYYA)))
        rlh = _normalized_lab_hist(rf)
        glh = _normalized_lab_hist(gf)
        lab_dists.append(float(cv2.compareHist(rlh, glh, cv2.HISTCMP_BHATTACHARYYA)))
        rl = cv2.cvtColor(rf, cv2.COLOR_BGR2LAB).astype(np.float32)
        gl = cv2.cvtColor(gf, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Scale OpenCV Lab [0..255] to standard CIE L*[0..100], a*, b*[-128..127]
        dl = float(np.mean(gl[..., 0] - rl[..., 0])) * (100.0 / 255.0)
        da = float(np.mean(gl[..., 1] - rl[..., 1]))
        db = float(np.mean(gl[..., 2] - rl[..., 2]))
        lab_dL.append(dl)
        lab_da.append(da)
        lab_db.append(db)
        lab_des.append(math.sqrt(dl * dl + da * da + db * db))

    color_distribution = {
        "hsv_bhattacharyya_mean": _sf(float(np.mean(hsv_dists)), 4),
        "hsv_bhattacharyya_p90": _sf(float(np.percentile(hsv_dists, 90)), 4),
        "lab_bhattacharyya_mean": _sf(float(np.mean(lab_dists)), 4),
        "lab_delta_L_mean": _sf(float(np.mean(lab_dL)), 2),
        "lab_delta_a_mean": _sf(float(np.mean(lab_da)), 2),
        "lab_delta_b_mean": _sf(float(np.mean(lab_db)), 2),
        "lab_delta_e_mean": _sf(float(np.mean(lab_des)), 2),
    }

    # 8. Transition / cut timing offset & unexpected hallucinated cuts
    cut_tol = (thresholds or DEFAULT_THRESHOLDS)["transitions"]["cut_match_tolerance_s"]
    ref_cuts = ref_sig["cuts"]
    gen_cuts = gen_sig["cuts"]
    matched_cuts: list[dict[str, Any]] = []
    used_gen: set[int] = set()
    for rc in ref_cuts:
        best_j = None
        best_dt = 1e9
        for j, gc in enumerate(gen_cuts):
            if j in used_gen:
                continue
            dt = abs(gc["time_s"] - rc["time_s"])
            if dt <= cut_tol and dt < best_dt:
                best_dt = dt
                best_j = j
        if best_j is not None:
            used_gen.add(best_j)
            matched_cuts.append({
                "ref_time_s": rc["time_s"],
                "gen_time_s": gen_cuts[best_j]["time_s"],
                "offset_s": _sf(gen_cuts[best_j]["time_s"] - rc["time_s"], 4),
            })

    extra_gen_cuts = [gc for j, gc in enumerate(gen_cuts) if j not in used_gen]
    quant_0p5 = sum(1 for gc in gen_cuts if (gc["frame"] % max(1, round(gen_info["fps"] * 0.5))) == 0)
    transition_cut_alignment = {
        "ref_cut_count": len(ref_cuts),
        "gen_cut_count": len(gen_cuts),
        "matched_cut_count": len(matched_cuts),
        "missed_ref_cuts": len(ref_cuts) - len(matched_cuts),
        "unexpected_extra_cuts": len(extra_gen_cuts),
        "max_matched_cut_offset_s": _sf(
            max((abs(m["offset_s"]) for m in matched_cuts), default=0.0), 4
        ),
        "mean_matched_cut_offset_s": _sf(
            float(np.mean([abs(m["offset_s"]) for m in matched_cuts])), 4
        ) if matched_cuts else 0.0,
        "gen_cuts_on_0p5s_grid": quant_0p5,
        "matched_cuts": matched_cuts,
        "extra_gen_cuts": extra_gen_cuts,
    }

    # 9. Narration completeness & audio sync checks
    narration_audio_checks = inspect_audio_locally(
        Path(gen_video_path),
        retained_duration_s=retained_s,
        expect_speech=expect_speech,
    )

    # 10. Caption timing alignment
    take_start_s = int(take.get("start", 0)) / fps_edit if "start" in take else 0.0
    take_end_s = (
        int(take["end"]) / fps_edit
        if ("end" in take and int(take["end"]) > int(take.get("start", 0)))
        else gen_info["duration_s"]
    )
    caption_timing_alignment = evaluate_caption_alignment(
        captions,
        retained_start_s=take_start_s,
        retained_end_s=take_end_s,
        expected_lines=expected_lines,
        speech_active_bins=narration_audio_checks.get("speech_active_100ms_bins"),
    )
    # Strip raw per-bin array from report payload for compact JSON
    narration_audio_checks.pop("speech_active_100ms_bins", None)

    metrics_bundle = {
        "temporal_alignment": temporal_alignment,
        "composition_similarity": composition_similarity,
        "subject_region_tracking": subject_region_tracking,
        "camera_motion_agreement": camera_motion_agreement,
        "motion_energy_consistency": motion_energy_consistency,
        "lighting_environment_consistency": lighting_environment_consistency,
        "color_distribution": color_distribution,
        "transition_cut_alignment": transition_cut_alignment,
        "narration_audio_checks": narration_audio_checks,
        "caption_timing_alignment": caption_timing_alignment,
    }
    classification = classify_findings(metrics_bundle, thresholds=thresholds)

    artifacts: dict[str, str | None] = {"comparison_sheet": None, "side_by_side_preview": None}
    if out_dir is not None:
        out_path_dir = Path(out_dir)
        out_path_dir.mkdir(parents=True, exist_ok=True)
        badges = [
            f"EdgeGrid:{composition_similarity['edge_grid_cosine_mean']:.2f}",
            f"SSIM(aux):{composition_similarity['ssim_aux_mean']:.2f}",
            f"Lab dE:{color_distribution['lab_delta_e_mean']:.1f}",
            f"CamDir:{camera_motion_agreement['direction_cosine_mean']:.2f}",
            f"SpdRatio:{camera_motion_agreement['relative_speed_ratio']:.2f}x",
        ]
        sheet = render_comparison_sheet(
            aligned_ref,
            aligned_gen,
            aligned_t,
            out_path_dir / f"{take_id}_comparison_sheet.png",
            take_id=take_id,
            status_label=classification["overall_status"],
            metric_badges=badges,
        )
        artifacts["comparison_sheet"] = str(sheet)
        if build_preview_mp4 and ref_is_video:
            r_start = ref_start_s if ref_start_s is not None else take_start_s
            sbs = build_side_by_side_preview(
                Path(ref_source),
                Path(gen_video_path),
                out_path_dir / f"{take_id}_side_by_side.mp4",
                ref_start_s=r_start,
                ref_duration_s=retained_s or gen_info["duration_s"],
            )
            artifacts["side_by_side_preview"] = str(sbs)

    return {
        "schema_version": "2.0",
        "take_id": take_id,
        "ref_info": ref_info,
        "gen_info": gen_info,
        "metrics": metrics_bundle,
        "classification": classification,
        "artifacts": artifacts,
    }


def evaluate_against_reference(
    source_path: Path,
    candidate_path: Path,
    out_dir: Path,
    plan: dict[str, Any] | None = None,
    *,
    captions: dict[str, Any] | list[dict[str, Any]] | Path | str | None = None,
    work_width: int = 180,
    thresholds: dict[str, Any] | None = None,
    build_preview_mp4: bool = False,
) -> dict[str, Any]:
    """Full post-assembly evaluation comparing assembled candidate MP4 against reference video.

    Compatible with pipeline.py Workflow G (`--evaluate` / post-assembly).
    Writes `evaluation_report.json` and aligned comparison sheet(s) into `out_dir`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fps = float((plan or {}).get("fps") or 24.0)

    full_take = {
        "id": "full_assembly",
        "start": 0,
        "end": int((plan or {}).get("frames") or 0),
        "fps": fps,
        "lines": str((plan or {}).get("narration") or ""),
    }
    full_eval = evaluate_take(
        Path(source_path),
        Path(candidate_path),
        take=full_take,
        ref_start_s=0.0,
        ref_end_s=None,
        captions=captions,
        out_dir=out,
        work_width=work_width,
        thresholds=thresholds,
        build_preview_mp4=build_preview_mp4,
    )

    report = {
        "schema_version": "2.0",
        "source_video": str(Path(source_path)),
        "candidate_video": str(Path(candidate_path)),
        "overall_status": full_eval["classification"]["overall_status"],
        "approval_blocked": full_eval["classification"]["approval_blocked"],
        "auto_approval_allowed": False,
        "human_approval_required": True,
        "severity_counts": full_eval["classification"]["severity_counts"],
        "full_video_evaluation": full_eval,
        "thresholds_used": thresholds or DEFAULT_THRESHOLDS,
    }
    write_json(out / "evaluation_report.json", report)
    return report


def build_evaluation_plan(
    plan: dict[str, Any],
    folder: Path | None = None,
    *,
    source_edit: dict[str, Any] | None = None,
    conditioning_strategy: dict[str, Any] | None = None,
    motion_analysis: dict[str, Any] | None = None,
    caption_plan: dict[str, Any] | None = None,
    overlay_plan: dict[str, Any] | None = None,
    pilot_plan: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate `evaluation_plan.json` offline defining exact per-take acceptance criteria before live gen."""
    takes = plan.get("takes") or []
    shots = plan.get("shots") or []
    fps = int(plan.get("fps") or 24)
    cond_map = (
        conditioning_strategy.get("by_take_id")
        if isinstance(conditioning_strategy, dict) and isinstance(conditioning_strategy.get("by_take_id"), dict)
        else {}
    )
    motion_takes = (motion_analysis or {}).get("takes") if isinstance(motion_analysis, dict) else {}
    if not isinstance(motion_takes, dict):
        motion_takes = {}
    pilot_ids = set((pilot_plan or {}).get("selected_pair") or [])

    # Overlay exclusion windows by time range (from overlay_plan.json if provided)
    overlay_items = (overlay_plan or {}).get("overlays") if isinstance(overlay_plan, dict) else []
    if not isinstance(overlay_items, list):
        overlay_items = []

    per_take_plans: list[dict[str, Any]] = []
    for take in takes:
        tid = str(take["id"])
        start_f = int(take.get("start", 0))
        end_f = int(take.get("end", 0))
        start_s = start_f / fps
        end_s = end_f / fps
        retained_s = max(0.0, end_s - start_s)
        req_s = int(take.get("seconds") or max(3, math.ceil(retained_s)))
        trimmed_s = max(0.0, req_s - retained_s)

        take_beats = [s for s in shots if start_f <= int(s.get("start", -1)) < end_f]
        expected_internal_cuts = sum(
            1 for b in take_beats[1:]
            if "cut" in str(b.get("transition") or "").lower()
        )
        cond_spec = cond_map.get(tid) or {}
        method = cond_spec.get("conditioning_method") or take.get("conditioning_method") or take.get("operation", "reference_images")
        domain = cond_spec.get("domain") or "desert_terrain"
        lines = str(take.get("lines") or "").strip()
        word_count = len(lines.split())
        wps = word_count / retained_s if retained_s > 0 else 0.0

        overlapping_overlays = [
            str(ov.get("id") or ov.get("name") or ov.get("type") or "overlay")
            for ov in overlay_items
            if isinstance(ov, dict)
            and float(ov.get("end", 0.0)) > start_s
            and float(ov.get("start", 0.0)) < end_s
        ]

        t_motion = motion_takes.get(tid) if isinstance(motion_takes.get(tid), dict) else {}
        ref_motion_baseline = {
            "camera_summary": t_motion.get("camera_summary") or take.get("camera", ""),
            "flow_speed": t_motion.get("flow_speed"),
            "flow_accel": t_motion.get("flow_accel"),
            "flow_div": t_motion.get("flow_div"),
            "disclaimer": OPTICAL_FLOW_DISCLAIMER,
        }

        per_take_plans.append({
            "take_id": tid,
            "is_pilot_take": tid in pilot_ids,
            "domain": domain,
            "conditioning_method": method,
            "api_operation": cond_spec.get("api_operation") or take.get("operation", "reference_images"),
            "reference_png_count": len(take.get("assets") or []),
            "edit_window_s": [round(start_s, 4), round(end_s, 4)],
            "retained_duration_s": round(retained_s, 4),
            "requested_duration_s": req_s,
            "expected_trimmed_tail_s": round(trimmed_s, 4),
            "expected_internal_hard_cuts": expected_internal_cuts,
            "expected_narration": {
                "has_speech": bool(lines),
                "word_count": word_count,
                "estimated_wps": round(wps, 3),
                "must_finish_before_s": round(max(0.0, retained_s - 0.12), 3),
                "monitor_trimmed_tail_bleed": trimmed_s > 0.12,
            },
            "clean_plate_exclusions_to_verify": overlapping_overlays or ["captions", "hud_numbers", "watermarks"],
            "reference_motion_baseline": ref_motion_baseline,
            "required_checks": [
                "temporal_alignment",
                "composition_similarity",
                "subject_region_tracking",
                "camera_motion_agreement",
                "motion_energy_consistency",
                "lighting_environment_consistency",
                "color_distribution",
                "transition_cut_alignment",
                "narration_audio_checks",
                "caption_timing_alignment",
            ],
            "planned_review_artifacts": {
                "comparison_sheet": f"review/{tid}_comparison_sheet.png",
                "side_by_side_preview": f"review/{tid}_side_by_side.mp4",
            },
            "human_gate_focus": [
                f"Verify {domain} visual continuity and zero AI-rendered overlays ({', '.join(overlapping_overlays) if overlapping_overlays else 'captions/HUD'}).",
                "Verify narrator voice match and exact spoken wording inside retained duration." if lines else "Verify clean diegetic SFX with zero unintended speech or BGM.",
            ],
        })

    result = {
        "schema_version": "2.0",
        "mode": "offline_evaluation_plan_pre_generation",
        "title": plan.get("title", ""),
        "source_video": plan.get("source"),
        "fps": fps,
        "total_frames": int(plan.get("frames") or 0),
        "take_count": len(per_take_plans),
        "pilot_takes": sorted(pilot_ids),
        "evaluation_policy": {
            "multi_metric_required": True,
            "never_ssim_only": True,
            "critical_blocks_approval": True,
            "auto_approval_allowed": False,
            "human_approval_required_for_semantic_creative_checks": True,
            "severity_levels": list(SEVERITIES),
        },
        "metric_dimensions": [
            {"id": "temporal_alignment", "description": "Duration/FPS match + luma/motion envelope best-lag correlation"},
            {"id": "composition_similarity", "description": "3x3 edge-density layout cosine + dilated Canny IoU + Sobel + aux SSIM"},
            {"id": "subject_region_tracking", "description": "Foreground saliency/motion centroid distance and bounding-box IoU"},
            {"id": "camera_motion_agreement", "description": "Farneback + RANSAC affine 2D camera pan/tilt/zoom direction & speed ratio (cut frames excluded)"},
            {"id": "motion_energy_consistency", "description": "Motion energy ratio, late-clip collapse detector, sharpness ratio, non-cut flicker"},
            {"id": "lighting_environment_consistency", "description": "Mean luma shift, contrast ratio, non-cut exposure jump, shadow/highlight clipping"},
            {"id": "color_distribution", "description": "L1-normalized HSV & CIE Lab histogram distance + perceptual Lab dE"},
            {"id": "transition_cut_alignment", "description": "Hard-cut timing offset and unintended hallucinated internal cut detection"},
            {"id": "narration_audio_checks", "description": "FFprobe + 16kHz PCM sync, true peak, loudnorm I/LRA, silence %, trimmed-tail bleed, music floor"},
            {"id": "caption_timing_alignment", "description": "Retained-window bounds, cue overlaps, wps pacing, safe-zone placement, speech overlap"},
        ],
        "thresholds": DEFAULT_THRESHOLDS,
        "caption_timing_provenance": (
            (caption_plan or {}).get("timing_method")
            if isinstance(caption_plan, dict)
            else "estimated_word_proportional"
        ),
        "takes": per_take_plans,
    }

    target_out = out_path or (Path(folder) / "evaluation_plan.json" if folder is not None else None)
    if target_out is not None:
        write_json(Path(target_out), result)
    return result
