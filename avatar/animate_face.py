"""
animate_face.py
===============
Animate a static face image to look like it is speaking over an audio file.

Algorithm:
  1. Detect face mesh landmarks (MediaPipe Tasks API) on the static image.
  2. Extract per-frame RMS amplitude + zero-crossing rate from audio (librosa).
  3. For every video frame:
       a. Warp upper lip UP (35 %) and lower lip DOWN (65 %) independently,
          driven by RMS amplitude with gamma boost.
       b. Add ZCR-driven horizontal shape variation (narrow ↔ wide).
       c. Add per-frame asymmetry (smooth random tilt, ±12 %).
       d. Fill the revealed gap with a dark mouth-interior colour.
       e. Apply subtle jaw / chin drop (15 % of lower-lip travel).
       f. Add optional blinks and Perlin-noise micro head-jitter.
  4. Write frames to a silent MP4, then mux the audio via moviepy.

Usage:
  python animate_face.py --image face.jpg --audio speech.mp3 --output out.mp4

Public API:
  animate(image_path, audio_path, output_path, fps, max_open_px,
          enable_blink, enable_jitter) -> str
"""

from __future__ import annotations

import argparse
import math
import os
import random
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

import cv2
import librosa
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
import numpy as np
from scipy.ndimage import gaussian_filter1d

# ---------------------------------------------------------------------------
# MediaPipe landmark indices
# ---------------------------------------------------------------------------
MOUTH_LEFT_CORNER   = 61
MOUTH_RIGHT_CORNER  = 291
MOUTH_TOP_CENTER    = 13
MOUTH_BOTTOM_CENTER = 14
CHIN_CENTER         = 152

# Full upper-lip polygon  (outer top edge → inner bottom edge, closed ring)
UPPER_LIP_POLY = [
    61, 185,  40,  39,  37,   0, 267, 269, 270, 409, 291,  # outer top
    308, 415, 310, 311, 312,  13,  82,  81,  80, 191,  78,  # inner bottom
]

# Full lower-lip polygon  (outer bottom edge → inner top edge, closed ring)
LOWER_LIP_POLY = [
     61, 146,  91, 181,  84,  17, 314, 405, 321, 375, 291,  # outer bottom
    308, 324, 318, 402, 317,  14,  87, 178,  88,  95,  78,  # inner top
]

# Eye landmarks for blink
LEFT_EYE_UPPER  = [159, 158, 157, 173]
LEFT_EYE_LOWER  = [145, 144, 163,   7]
RIGHT_EYE_UPPER = [386, 385, 384, 398]
RIGHT_EYE_LOWER = [374, 373, 390, 249]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lm_px(lm, w: int, h: int) -> Tuple[int, int]:
    """Convert normalised landmark to pixel coordinates."""
    return int(lm.x * w), int(lm.y * h)


def _make_poly_mask(
    bh: int, bw: int,
    idx_list: list,
    landmarks,
    w: int, h: int,
    bx1: int, by1: int,
) -> np.ndarray:
    """Rasterise a landmark-polygon into a uint8 mask (255 = inside)."""
    pts = np.array(
        [
            [
                int(np.clip(_lm_px(landmarks[i], w, h)[0] - bx1, 0, bw - 1)),
                int(np.clip(_lm_px(landmarks[i], w, h)[1] - by1, 0, bh - 1)),
            ]
            for i in idx_list
        ],
        dtype=np.int32,
    )
    m = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


# ---------------------------------------------------------------------------
# MediaPipe Tasks model — auto-downloaded on first use
# ---------------------------------------------------------------------------
_MODEL_FILENAME = "face_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_model() -> str:
    model_path = Path(__file__).parent / _MODEL_FILENAME
    if not model_path.exists():
        print(f"[animate] Downloading Face Landmarker model ...")
        urllib.request.urlretrieve(_MODEL_URL, model_path)
        print(f"[animate] Model saved to {model_path}")
    return str(model_path)


def _detect_landmarks(image: np.ndarray):
    """Run MediaPipe Face Landmarker and return landmark list."""
    model_path = _ensure_model()
    base_options = _mp_python.BaseOptions(model_asset_path=model_path)
    options = _mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with _mp_vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)
    if not result.face_landmarks:
        raise RuntimeError(
            "No face detected in the image. "
            "Please use a clear, front-facing photo."
        )
    return result.face_landmarks[0]


# ---------------------------------------------------------------------------
# Audio analysis — multiple control curves
# ---------------------------------------------------------------------------

def _extract_audio_features(
    audio_path: str, fps: int, n_frames: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    open_curve  : float32 [0, 1] — mouth opening (RMS-driven, gamma-boosted).
    shape_curve : float32 [0, 1] — shape variation (ZCR-driven).
                  0 = neutral/round, 1 = slightly wide/stretched.
    """
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    hop = max(1, int(sr / fps))

    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop)[0]

    def _process(arr: np.ndarray, sigma: float, gamma: float) -> np.ndarray:
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, n_frames)
        arr_i = np.interp(x_new, x_old, arr)
        arr_s = gaussian_filter1d(arr_i, sigma=sigma)
        peak = arr_s.max()
        if peak > 0:
            arr_s /= peak
        return np.power(np.clip(arr_s, 0.0, 1.0), gamma).astype(np.float32)

    # RMS: sigma=2.5 keeps speech detail; gamma=0.65 boosts quieter frames
    open_curve  = _process(rms, sigma=2.5, gamma=0.65)
    # ZCR: heavier smoothing; drives subtle shape variety (not loudness)
    shape_curve = _process(zcr, sigma=6.0, gamma=0.9)
    return open_curve, shape_curve


# ---------------------------------------------------------------------------
# Blink schedule
# ---------------------------------------------------------------------------

def _build_blink_schedule(n_frames: int, fps: int) -> np.ndarray:
    """Per-frame eyelid-close ratio; blinks every 3-6 s, ~150 ms each."""
    schedule = np.zeros(n_frames, dtype=np.float32)
    blink_dur = max(4, int(0.15 * fps))
    min_gap   = int(3 * fps)
    max_gap   = int(6 * fps)
    frame = random.randint(min_gap, max_gap)
    while frame + blink_dur < n_frames:
        half = blink_dur // 2
        for i in range(half):
            schedule[frame + i]        = math.sin(math.pi * i / (2 * half))
        for i in range(half):
            schedule[frame + half + i] = math.sin(math.pi * (half - i) / (2 * half))
        frame += blink_dur + random.randint(min_gap, max_gap)
    return schedule


# ---------------------------------------------------------------------------
# Head micro-jitter
# ---------------------------------------------------------------------------

def _build_jitter_curve(n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Perlin (or band-limited random) micro-motion, max ±2 px."""
    try:
        import noise  # pylint: disable=import-outside-toplevel
        scale = 0.008
        dx = np.array([noise.pnoise1(i * scale,        octaves=2) for i in range(n_frames)], np.float32)
        dy = np.array([noise.pnoise1(i * scale + 1000, octaves=2) for i in range(n_frames)], np.float32)
    except ImportError:
        rng = np.random.default_rng(42)
        dx = gaussian_filter1d(rng.standard_normal(n_frames), sigma=30).astype(np.float32)
        dy = gaussian_filter1d(rng.standard_normal(n_frames), sigma=30).astype(np.float32)
    dx = (dx / (np.abs(dx).max() + 1e-8)) * 2.0
    dy = (dy / (np.abs(dy).max() + 1e-8)) * 2.0
    return dx, dy


# ---------------------------------------------------------------------------
# Asymmetry curve — smooth random per-frame lip tilt
# ---------------------------------------------------------------------------

def _build_asymmetry_curve(n_frames: int) -> np.ndarray:
    """Returns a smooth curve in [-0.12, +0.12] for subtle left/right asymmetry."""
    rng = np.random.default_rng(7)
    raw = rng.standard_normal(n_frames)
    smooth = gaussian_filter1d(raw, sigma=25).astype(np.float32)
    peak = np.abs(smooth).max() + 1e-8
    return (smooth / peak) * 0.12


# ---------------------------------------------------------------------------
# Per-frame rendering — mouth warp (core)
# ---------------------------------------------------------------------------

def _warp_mouth(
    frame: np.ndarray,
    landmarks,
    h: int,
    w: int,
    open_ratio: float,
    shape_ratio: float,
    asymmetry: float,
    max_open_px: int,
) -> np.ndarray:
    """
    Independently move upper and lower lips using polygon masks.

    Parameters
    ----------
    open_ratio  : 0-1 loudness-driven opening.
    shape_ratio : 0-1 spectral "sharpness" (adds horizontal width variety).
    asymmetry   : ±0.12 per-frame tilt (left vs right side opens differently).
    max_open_px : maximum lower-lip travel in pixels.

    Biomechanical split
    -------------------
    Lower lip  → 65 % of max_open_px  (more mobile)
    Upper lip  → 35 % of max_open_px  (subtler)
    Jaw drop   → 15 % of max_open_px  (handled separately)
    """
    if open_ratio < 0.02:
        return frame

    lower_disp = max(1, int(round(open_ratio * max_open_px * 0.65)))
    upper_disp = max(1, int(round(open_ratio * max_open_px * 0.35)))

    # ── Key landmarks ──────────────────────────────────────────────────
    top_y  = _lm_px(landmarks[MOUTH_TOP_CENTER],    w, h)[1]
    bot_y  = _lm_px(landmarks[MOUTH_BOTTOM_CENTER], w, h)[1]
    left_x = _lm_px(landmarks[MOUTH_LEFT_CORNER],   w, h)[0]
    right_x= _lm_px(landmarks[MOUTH_RIGHT_CORNER],  w, h)[0]
    mid_y  = (top_y + bot_y) // 2
    cx     = (left_x + right_x) // 2
    mouth_w = max(4, right_x - left_x)

    # ── Working patch ──────────────────────────────────────────────────
    pad_h = mouth_w // 3 + 12
    pad_v = max_open_px + lower_disp + 16
    bx1 = max(0, left_x - pad_h)
    by1 = max(0, top_y  - pad_v)
    bx2 = min(w, right_x + pad_h)
    by2 = min(h, bot_y  + pad_v)
    if bx2 <= bx1 or by2 <= by1:
        return frame

    bh, bw = by2 - by1, bx2 - bx1
    orig = frame[by1:by2, bx1:bx2].copy()

    rel_top = int(np.clip(top_y  - by1, 0, bh - 1))
    rel_bot = int(np.clip(bot_y  - by1, 0, bh - 1))
    rel_mid = int(np.clip(mid_y  - by1, 0, bh - 1))
    rel_lx  = int(np.clip(left_x - bx1, 0, bw - 1))
    rel_rx  = int(np.clip(right_x- bx1, 0, bw - 1))
    rel_cx  = int(np.clip(cx     - bx1, 0, bw - 1))

    # ── Horizontal influence: cosine bell within mouth width ───────────
    cols    = np.arange(bw, dtype=np.float32)
    half_mw = (rel_rx - rel_lx) / 2.0 + 5.0
    h_inf   = np.clip(1.0 - np.abs(cols - rel_cx) / (half_mw + 1e-5), 0.0, 1.0) ** 1.2

    # Asymmetry: tilt influence — positive asymmetry opens left side more
    asym_tilt = np.linspace(1.0 + asymmetry, 1.0 - asymmetry, bw, dtype=np.float32)
    asym_tilt = np.clip(asym_tilt, 0.6, 1.4)
    h_inf_asym = np.clip(h_inf * asym_tilt, 0.0, 1.0)

    # Shape variation: slight horizontal X stretch/narrow from ZCR
    # shape_ratio → 1 stretches corners outward slightly (like "ee" sound)
    h_shape_dx = (cols - rel_cx) * shape_ratio * 0.035

    # ── Vertical displacement ramps per lip half ──────────────────────
    rows = np.arange(bh, dtype=np.float32)
    upper_span = max(1.0, float(rel_mid - rel_top))
    lower_span = max(1.0, float(rel_bot  - rel_mid))

    # Upper lip: 0 at outer border → 1 at inner border (samples from below → rises)
    v_up = np.where(
        (rows >= rel_top) & (rows < rel_mid),
        np.clip((rows - rel_top) / upper_span, 0.0, 1.0) ** 0.85,
        0.0,
    ).astype(np.float32)

    # Lower lip: 1 at inner border → 0 at outer border (samples from above → drops)
    v_dn = np.where(
        (rows > rel_mid) & (rows <= rel_bot),
        np.clip((rel_bot - rows) / lower_span, 0.0, 1.0) ** 0.85,
        0.0,
    ).astype(np.float32)

    # cv2.remap inverse-map convention:
    #   dy > 0  →  output[r] = source[r+dy]  →  content appears higher (upper lip goes UP)
    #   dy < 0  →  output[r] = source[r+dy]  →  content appears lower  (lower lip goes DOWN)
    dy_field = (
        v_up[:, None] * h_inf_asym[None, :] * float(upper_disp)
      - v_dn[:, None] * h_inf_asym[None, :] * float(lower_disp)
    )
    dx_field = np.tile(h_shape_dx, (bh, 1))

    map_x = np.tile(cols, (bh, 1)) + dx_field
    map_y = np.tile(rows[:, None], (1, bw)) + dy_field

    warped = cv2.remap(
        orig,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # ── Polygon masks: precise upper / lower lip regions ──────────────
    upper_poly = _make_poly_mask(bh, bw, UPPER_LIP_POLY, landmarks, w, h, bx1, by1)
    lower_poly = _make_poly_mask(bh, bw, LOWER_LIP_POLY, landmarks, w, h, bx1, by1)

    upper_poly[rel_mid:, :] = 0          # keep only above midline
    lower_poly[:rel_mid + 1, :] = 0      # keep only below midline

    upper_mask_f = (cv2.GaussianBlur(upper_poly.astype(np.float32), (0, 0), 2)
                    / 255.0)[:, :, None]
    lower_mask_f = (cv2.GaussianBlur(lower_poly.astype(np.float32), (0, 0), 2)
                    / 255.0)[:, :, None]

    # ── Dark mouth interior: fill the opening gap ─────────────────────
    sy = slice(max(0, mid_y - 5), min(h, mid_y + 5))
    sx = slice(max(0, cx   - 10), min(w, cx   + 10))
    samp = frame[sy, sx]
    interior_col = ((samp.mean(axis=(0, 1)) * 0.28).astype(np.float32)
                    if samp.size else np.array([18., 12., 12.], dtype=np.float32))

    total_disp = upper_disp + lower_disp
    gap_mask   = np.zeros((bh, bw), dtype=np.float32)
    gap_rx     = max(3, (rel_rx - rel_lx) // 2 - 5)
    gap_ry     = max(2, total_disp // 2)
    cv2.ellipse(gap_mask, (rel_cx, rel_mid), (gap_rx, gap_ry), 0, 0, 360, 1.0, -1)
    gap_sigma  = max(1, min(5, total_disp // 6))
    gap_mask   = cv2.GaussianBlur(gap_mask, (0, 0), gap_sigma)
    gap3       = gap_mask[:, :, None]
    interior   = np.full((bh, bw, 3), interior_col, dtype=np.float32)

    # ── Composite: orig → warped-upper → warped-lower → gap ───────────
    comp  = orig.astype(np.float32)
    warped_f = warped.astype(np.float32)
    comp  = comp   * (1.0 - upper_mask_f) + warped_f * upper_mask_f
    comp  = comp   * (1.0 - lower_mask_f) + warped_f * lower_mask_f
    comp  = comp   * (1.0 - gap3)         + interior  * gap3

    # ── Outer feathered blend: smoothly integrate edit into frame ─────
    out_mask = np.zeros((bh, bw), dtype=np.float32)
    om_rx    = max(4, (rel_rx - rel_lx) // 2 + pad_h // 2)
    om_ry    = max(4, (rel_bot - rel_top) // 2 + total_disp + 10)
    cv2.ellipse(out_mask, (rel_cx, rel_mid), (om_rx, om_ry), 0, 0, 360, 1.0, -1)
    sigma    = max(3, pad_v // 5)
    out_mask = cv2.GaussianBlur(out_mask, (0, 0), sigma)
    out_mask = np.clip(out_mask, 0.0, 1.0)[:, :, None]

    final  = orig.astype(np.float32) * (1.0 - out_mask) + comp * out_mask
    result = frame.copy()
    result[by1:by2, bx1:bx2] = np.clip(final, 0, 255).astype(np.uint8)
    return result


# ---------------------------------------------------------------------------
# Jaw / chin drop — subtle downward drift of chin band
# ---------------------------------------------------------------------------

def _apply_jaw_drop(
    frame: np.ndarray,
    landmarks,
    h: int,
    w: int,
    open_ratio: float,
    max_open_px: int,
) -> np.ndarray:
    """Translate the chin band downward by 15 % of lower-lip travel."""
    jaw_disp = int(round(open_ratio * max_open_px * 0.15))
    if jaw_disp < 1:
        return frame

    bot_y  = _lm_px(landmarks[MOUTH_BOTTOM_CENTER], w, h)[1]
    left_x = _lm_px(landmarks[MOUTH_LEFT_CORNER],   w, h)[0]
    right_x= _lm_px(landmarks[MOUTH_RIGHT_CORNER],  w, h)[0]
    chin_y = _lm_px(landmarks[CHIN_CENTER], w, h)[1]
    cx     = (left_x + right_x) // 2
    mouth_w = max(4, right_x - left_x)

    band_top = bot_y + 2
    band_bot = min(h, chin_y + jaw_disp + 6)
    pad_h    = mouth_w // 2 + 10
    bx1 = max(0, left_x - pad_h)
    bx2 = min(w, right_x + pad_h)
    if band_bot <= band_top or bx2 <= bx1:
        return frame

    bh, bw   = band_bot - band_top, bx2 - bx1
    orig_band = frame[band_top:band_bot, bx1:bx2].copy()
    rel_cx    = cx - bx1

    rows   = np.arange(bh, dtype=np.float32)
    cols   = np.arange(bw, dtype=np.float32)
    # Vertical: full movement at top of band, zero at bottom (natural falloff)
    v_fall = np.clip(1.0 - rows / (bh + 1.0), 0.0, 1.0).astype(np.float32)
    # Horizontal: cosine bell centred on mouth
    half_w = bw / 2.0
    h_inf  = np.clip(1.0 - np.abs(cols - rel_cx) / (half_w + 1e-5), 0.0, 1.0) ** 1.5

    # Negative dy → sample from above → content moves downward
    dy_field = -(v_fall[:, None] * h_inf[None, :]) * float(jaw_disp)
    map_x = np.tile(cols, (bh, 1))
    map_y = np.tile(rows[:, None], (1, bw)) + dy_field

    warped_band = cv2.remap(
        orig_band,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    mix_mask = np.zeros((bh, bw), dtype=np.float32)
    cv2.ellipse(mix_mask, (rel_cx, bh // 2), (bw // 2, bh // 2), 0, 0, 360, 1.0, -1)
    mix_mask = cv2.GaussianBlur(mix_mask, (0, 0), max(3, bh // 4))
    mix_mask = np.clip(mix_mask, 0.0, 1.0)[:, :, None]

    blended = (orig_band.astype(np.float32) * (1.0 - mix_mask)
               + warped_band.astype(np.float32) * mix_mask)
    result = frame.copy()
    result[band_top:band_bot, bx1:bx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return result


# ---------------------------------------------------------------------------
# Blink
# ---------------------------------------------------------------------------

def _apply_blink(
    frame: np.ndarray,
    landmarks,
    h: int,
    w: int,
    close_ratio: float,
) -> np.ndarray:
    if close_ratio < 0.01:
        return frame
    result = frame.copy()
    for upper_idx, lower_idx in [
        (LEFT_EYE_UPPER, LEFT_EYE_LOWER),
        (RIGHT_EYE_UPPER, RIGHT_EYE_LOWER),
    ]:
        u_pts = [_lm_px(landmarks[i], w, h) for i in upper_idx]
        l_pts = [_lm_px(landmarks[i], w, h) for i in lower_idx]
        all_pts = u_pts + l_pts
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        ex1, ex2 = max(0, min(xs) - 2), min(w, max(xs) + 2)
        ey_top   = max(0, min(ys))
        ey_bot   = min(h, max(ys))
        eye_h    = ey_bot - ey_top
        if eye_h <= 0:
            continue
        sample_y   = max(0, ey_top - 3)
        skin_patch = frame[sample_y:sample_y + 3, ex1:ex2]
        if skin_patch.size == 0:
            continue
        skin_color = skin_patch.mean(axis=(0, 1)).astype(np.uint8)
        cover_h    = int(eye_h * close_ratio)
        y_start    = ey_bot - cover_h
        if cover_h > 0:
            result[y_start:ey_bot, ex1:ex2] = skin_color
        blur_top = max(0, y_start - 2)
        blur_bot = min(h, ey_bot + 2)
        region   = result[blur_top:blur_bot, ex1:ex2]
        if region.shape[0] > 2 and region.shape[1] > 2:
            result[blur_top:blur_bot, ex1:ex2] = cv2.GaussianBlur(region, (3, 3), 0)
    return result


# ---------------------------------------------------------------------------
# Head micro-jitter
# ---------------------------------------------------------------------------

def _apply_jitter(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if abs(dx) < 0.5 and abs(dy) < 0.5:
        return frame
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h2, w2 = frame.shape[:2]
    return cv2.warpAffine(frame, M, (w2, h2), borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

def animate(
    image_path: str,
    audio_path: str,
    output_path: str = "output.mp4",
    fps: int = 30,
    max_open_px: int | None = None,
    enable_blink: bool = True,
    enable_jitter: bool = True,
) -> str:
    """
    Generate a talking-head animation.

    Parameters
    ----------
    image_path   : Path to input face image (JPEG/PNG).
    audio_path   : Path to audio file (MP3/WAV).
    output_path  : Destination MP4 path.
    fps          : Frames per second of the output video.
    max_open_px  : Max pixel distance the lower mouth opens (auto if None).
    enable_blink : Include subtle random blinks.
    enable_jitter: Include micro head-jitter.

    Returns
    -------
    Absolute path of the generated MP4.
    """
    t0 = time.time()

    # ── Load image (handles filenames with spaces on Windows) ────────────
    _img_buf = np.fromfile(image_path, dtype=np.uint8)
    image    = cv2.imdecode(_img_buf, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    h, w = image.shape[:2]

    # ── Face landmarks ────────────────────────────────────────────────────
    print("[animate] Detecting face landmarks ...")
    landmarks = _detect_landmarks(image)

    if max_open_px is None:
        left_x  = _lm_px(landmarks[MOUTH_LEFT_CORNER],  w, h)[0]
        right_x = _lm_px(landmarks[MOUTH_RIGHT_CORNER], w, h)[0]
        mouth_w = abs(right_x - left_x)
        # 38 % of mouth width = natural-looking opening; floor at 18 px
        max_open_px = max(18, int(mouth_w * 0.38))

    print(f"[animate] max_open_px = {max_open_px}")

    # ── Audio analysis ────────────────────────────────────────────────────
    print("[animate] Analysing audio ...")
    audio_duration     = librosa.get_duration(path=audio_path)
    n_frames           = int(math.ceil(audio_duration * fps))
    open_curve, shape_curve = _extract_audio_features(audio_path, fps, n_frames)

    # ── Pre-compute animation helpers ─────────────────────────────────────
    blink_schedule = (
        _build_blink_schedule(n_frames, fps) if enable_blink
        else np.zeros(n_frames, dtype=np.float32)
    )
    if enable_jitter:
        jitter_dx, jitter_dy = _build_jitter_curve(n_frames)
    else:
        jitter_dx = jitter_dy = np.zeros(n_frames, dtype=np.float32)

    asymmetry_curve = _build_asymmetry_curve(n_frames)

    # ── Render frames ─────────────────────────────────────────────────────
    tmp_video = tempfile.mktemp(suffix="_silent.mp4")
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    writer    = cv2.VideoWriter(tmp_video, fourcc, fps, (w, h))

    print(f"[animate] Rendering {n_frames} frames ...")

    prev_open  = 0.0   # EMA state for temporal smoothing
    ema_alpha  = 0.75  # weight on current frame (higher = more responsive)

    for idx in range(n_frames):
        frame = image.copy()

        # Temporal smoothing via exponential moving average
        cur_open  = float(open_curve[idx])
        cur_open  = ema_alpha * cur_open + (1.0 - ema_alpha) * prev_open
        prev_open = cur_open

        # Mouth warp (upper + lower lips independently)
        frame = _warp_mouth(
            frame, landmarks, h, w,
            open_ratio  = cur_open,
            shape_ratio = float(shape_curve[idx]),
            asymmetry   = float(asymmetry_curve[idx]),
            max_open_px = max_open_px,
        )

        # Jaw / chin drop
        frame = _apply_jaw_drop(frame, landmarks, h, w, cur_open, max_open_px)

        # Blink
        if enable_blink:
            frame = _apply_blink(frame, landmarks, h, w, float(blink_schedule[idx]))

        # Head micro-jitter
        if enable_jitter:
            frame = _apply_jitter(frame, float(jitter_dx[idx]), float(jitter_dy[idx]))

        writer.write(frame)

        if idx % 60 == 0:
            pct = idx / n_frames * 100
            print(f"[animate]   {pct:.0f}% - frame {idx}/{n_frames}")

    writer.release()

    # ── Mux audio ─────────────────────────────────────────────────────────
    print("[animate] Muxing audio ...")
    try:
        from moviepy import VideoFileClip, AudioFileClip  # moviepy >= 2.x
        video_clip = VideoFileClip(tmp_video)
        audio_clip = AudioFileClip(audio_path).with_end(audio_duration)
        final_clip = video_clip.with_audio(audio_clip)
        out_abs    = str(Path(output_path).resolve())
        final_clip.write_videofile(
            out_abs,
            codec       = "libx264",
            audio_codec = "aac",
            fps         = fps,
            logger      = None,
        )
        video_clip.close()
        audio_clip.close()
    finally:
        if os.path.exists(tmp_video):
            os.remove(tmp_video)

    elapsed = time.time() - t0
    print(f"[animate] Done in {elapsed:.1f}s -> {out_abs}")
    return out_abs


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Animate a face image to speak over audio."
    )
    parser.add_argument("--image",       required=True,  help="Input face image (JPEG/PNG)")
    parser.add_argument("--audio",       required=True,  help="Input audio file (MP3/WAV)")
    parser.add_argument("--output",      default="output.mp4", help="Output MP4 path")
    parser.add_argument("--fps",         type=int, default=30, help="Frames per second")
    parser.add_argument("--max-open-px", type=int, default=None,
                        help="Max pixels the lower lip opens (auto-computed if omitted)")
    parser.add_argument("--no-blink",    action="store_true", help="Disable blink animation")
    parser.add_argument("--no-jitter",   action="store_true", help="Disable head micro-jitter")
    args = parser.parse_args()

    animate(
        image_path  = args.image,
        audio_path  = args.audio,
        output_path = args.output,
        fps         = args.fps,
        max_open_px = args.max_open_px,
        enable_blink   = not args.no_blink,
        enable_jitter  = not args.no_jitter,
    )
