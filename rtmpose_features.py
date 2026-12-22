"""Compact 207-dim RTMPose whole-body keypoint features for ASL translation.

Matches the 69-point COCO-WholeBody representation used by Uni-Sign and
MoGloss (MIT, Hong & Košecká, arXiv:2611.25333):

* 9 body points: nose (0) + upper body/arms (3..10) -> 27 dims
* 21 left-hand points (91..111), wrist-relative -> 63 dims
* 21 right-hand points (112..132), wrist-relative -> 63 dims
* 18 face points: jawline/contour (23, 25, ..., 39), mouth (83..90), nose tip (53),
  nose-relative -> 54 dims

Body coordinates are mapped into ``[-1, 1]`` by the square bounding box around
confident points; hands and face are normalized by that same body scale.  Points
with confidence ``<= thr`` are zeroed.  Every frame yields ``(x, y, score)`` per
point, totaling ``27 + 63 + 63 + 54 = 207`` float32 values.
"""

from __future__ import annotations

import numpy as np

FRAME_DIM = 207
NUM_WHOLEBODY_POINTS = 133
PARTS = ("body", "left", "right", "face")
SELECT = {
    "body": [0] + list(range(3, 11)),
    "left": list(range(91, 112)),
    "right": list(range(112, 133)),
    "face": list(range(23, 40))[::2] + list(range(83, 91)) + [53],
}
DEFAULT_CONF_THRESHOLD = 0.3


def select_primary_person(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the highest-mean-confidence person from one RTMPose frame output.

    Accepts either ``(133, 2) / (133,)`` (single person) or
    ``(N, 133, 2) / (N, 133)`` (multi-person).
    """
    kp = np.asarray(keypoints, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float32)
    if kp.ndim == 2 and sc.ndim == 1:
        return kp, sc
    if kp.ndim == 3 and sc.ndim == 2:
        if kp.shape[0] == 0:
            return (
                np.zeros((NUM_WHOLEBODY_POINTS, 2), dtype=np.float32),
                np.zeros((NUM_WHOLEBODY_POINTS,), dtype=np.float32),
            )
        best = int(np.argmax(np.nanmean(sc, axis=1)))
        return kp[best], sc[best]
    raise ValueError(f"unexpected RTMPose frame shapes: keypoints={kp.shape}, scores={sc.shape}")


def crop_scale(motion: np.ndarray, thr: float = DEFAULT_CONF_THRESHOLD) -> tuple[np.ndarray, float]:
    """Map confident 2D points into ``[-1, 1]`` using a square bounding box."""
    result = np.array(motion, dtype=np.float64, copy=True)
    valid = result[result[..., 2] > thr][:, :2]
    if len(valid) < 4:
        return np.zeros(result.shape, dtype=np.float64), 0.0
    xmin, xmax = float(valid[:, 0].min()), float(valid[:, 0].max())
    ymin, ymax = float(valid[:, 1].min()), float(valid[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 0.0 or not np.isfinite(scale):
        return np.zeros(result.shape, dtype=np.float64), 0.0
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = (result[..., :2] - np.array([xs, ys], dtype=np.float64)) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result, float(scale)


def frame_features(
    keypoints: np.ndarray,
    scores: np.ndarray,
    thr: float = DEFAULT_CONF_THRESHOLD,
) -> np.ndarray:
    """Convert ``keypoints (T, 133, 2)`` and ``scores (T, 133)`` into ``(T, 207)`` float32."""
    kp_all = np.asarray(keypoints, dtype=np.float32)
    sc_all = np.asarray(scores, dtype=np.float32)
    if kp_all.ndim != 3 or kp_all.shape[1:] != (NUM_WHOLEBODY_POINTS, 2):
        raise ValueError(
            f"expected keypoints (T, {NUM_WHOLEBODY_POINTS}, 2), got {kp_all.shape}"
        )
    if sc_all.ndim != 2 or sc_all.shape != kp_all.shape[:2]:
        raise ValueError(f"expected scores ({kp_all.shape[0]}, {NUM_WHOLEBODY_POINTS}), got {sc_all.shape}")

    kp_all = np.nan_to_num(kp_all, nan=0.0, posinf=0.0, neginf=0.0)
    sc_all = np.nan_to_num(sc_all, nan=0.0, posinf=0.0, neginf=0.0)

    n_frames = kp_all.shape[0]
    if n_frames == 0:
        return np.zeros((0, FRAME_DIM), dtype=np.float32)

    out: list[np.ndarray] = []
    scale = 0.0
    for part in PARTS:
        kp = kp_all[:, SELECT[part]].astype(np.float64)
        cf = sc_all[:, SELECT[part]].astype(np.float64)
        if part in ("left", "right"):
            kp = kp - kp[:, :1]
        elif part == "face":
            kp = kp - kp[:, -1:]
        region = np.concatenate([kp, cf[..., None]], axis=-1)
        if part == "body":
            region, scale = crop_scale(region, thr)
        elif scale <= 0.0:
            region = np.zeros(region.shape, dtype=np.float64)
        else:
            region[..., :2] = region[..., :2] / scale
            region = np.clip(region, -1.0, 1.0)
            region[region[..., 2] <= thr] = 0.0
        out.append(region.astype(np.float32).reshape(n_frames, -1))
    return np.ascontiguousarray(np.concatenate(out, axis=-1), dtype=np.float32)


def hand_span(
    scores: np.ndarray,
    thr: float = DEFAULT_CONF_THRESHOLD,
    margin: int = 2,
) -> tuple[int, int]:
    """Return ``(start, end)`` frame span where either hand is confidently visible."""
    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim != 2 or sc.shape[1] < NUM_WHOLEBODY_POINTS:
        raise ValueError(f"expected scores (T, {NUM_WHOLEBODY_POINTS}), got {sc.shape}")
    if len(sc) == 0:
        return 0, 0
    hand = (sc[:, 91:112].mean(axis=1) > thr) | (sc[:, 112:133].mean(axis=1) > thr)
    detected = np.where(hand)[0]
    if len(detected) == 0:
        return 0, len(sc)
    return max(0, int(detected[0]) - margin), min(len(sc), int(detected[-1]) + 1 + margin)
