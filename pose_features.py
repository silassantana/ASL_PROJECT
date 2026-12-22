"""Canonical signer-normalized landmark features for ASL pose sequences.

Transforms raw MediaPipe Holistic frames (``[T, 426]``, ``[T, 543]``, or
``[T, 1629]`` where columns ``0:426`` hold the 142 real 3D coordinates) into
a compact, zero-pad-free, dropout-spike-free representation:

* **Body-relative coordinates (426 dims):** Pose (33), left hand (21), right
  hand (21), and face (67) landmarks translated to the per-frame shoulder
  midpoint and scaled by the clip-median 2D shoulder width.  Undetected
  regions stay at exactly ``0.0`` rather than jumping to ``-center / scale``.
* **Hand-shape coordinates (126 dims, optional):** Left and right hands
  translated to their own wrist and scaled by palm size
  (``||wrist - middle_mcp||``), preserving fine finger configuration regardless
  of arm position or camera framing.
* **Clean velocity (426 dims) & acceleration (426 dims, optional):** Finite
  differences computed *only* across consecutive frames where that body region
  is detected, eliminating the huge artificial spikes when MediaPipe briefly
  drops a hand.
* **Presence flags (4 dims):** Binary indicators for
  ``[pose, left_hand, right_hand, face]`` detection.

The output drops the 117 always-zero padding columns per stream (351 dead
dims in the legacy 1629-dim layout) and is computed on-the-fly directly from
existing cached H5 files without re-extracting video.
"""

from __future__ import annotations

import numpy as np

REAL_LANDMARK_DIM = 426  # 142 landmarks * 3 coords
POSE_SLICE = slice(0, 99)  # 33 * 3
LH_SLICE = slice(99, 162)  # 21 * 3
RH_SLICE = slice(162, 225)  # 21 * 3
FACE_SLICE = slice(225, 426)  # 67 * 3
REGION_SLICES = (POSE_SLICE, LH_SLICE, RH_SLICE, FACE_SLICE)

# MediaPipe Pose landmark indices within POSE_SLICE
_LEFT_SHOULDER = slice(11 * 3, 12 * 3)
_RIGHT_SHOULDER = slice(12 * 3, 13 * 3)
# MediaPipe Hand landmark indices within LH_SLICE / RH_SLICE (wrist=0, middle_mcp=9)
_HAND_WRIST = 0
_HAND_MIDDLE_MCP = 9


def canonical_feature_dim(
    *,
    include_hand_shape: bool = True,
    include_acc: bool = True,
) -> int:
    """Return the feature width produced by :func:`canonicalize_poses`."""
    dim = REAL_LANDMARK_DIM * 2  # pos + vel
    if include_acc:
        dim += REAL_LANDMARK_DIM
    if include_hand_shape:
        dim += 63 * 2
    dim += len(REGION_SLICES)
    return dim


def _region_present(pos: np.ndarray, sl: slice, eps: float = 1e-6) -> np.ndarray:
    return np.abs(pos[:, sl]).sum(axis=1) > eps


def _hand_wrist_relative(hand_xyz: np.ndarray, present: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Normalize a ``[T, 21, 3]`` hand relative to its wrist and palm size."""
    out = np.zeros_like(hand_xyz, dtype=np.float32)
    if not present.any():
        return out
    wrist = hand_xyz[present, _HAND_WRIST : _HAND_WRIST + 1, :]
    mid_mcp = hand_xyz[present, _HAND_MIDDLE_MCP, :]
    palm = np.linalg.norm(mid_mcp[:, :2] - wrist[:, 0, :2], axis=-1, keepdims=True)
    # Fallback to clip-median palm size when a single frame is foreshortened.
    valid_palms = palm[palm > eps]
    fallback = float(np.median(valid_palms)) if valid_palms.size else 1.0
    scale = np.where(palm > eps, palm, fallback)[..., None]
    out[present] = (hand_xyz[present] - wrist) / np.maximum(scale, eps)
    return out


def canonicalize_poses(
    raw_poses: np.ndarray,
    *,
    include_hand_shape: bool = True,
    include_acc: bool = True,
    clip_value: float = 10.0,
) -> np.ndarray:
    """Convert raw ``[T, >=426]`` landmarks to signer-normalized features.

    Parameters
    ----------
    raw_poses:
        Array shaped ``[T, D]`` with ``D >= 426`` (426 real coords, 543 padded,
        or 1629 pos+vel+acc).  Only columns ``0:426`` are read; motion streams
        are recomputed cleanly across detected frames.
    include_hand_shape:
        Append wrist-centered, palm-scaled hand coordinates (126 dims).
    include_acc:
        Append dropout-safe acceleration features (426 dims).
    clip_value:
        Symmetric clipping applied to coordinate/motion channels (0 disables).
    """
    arr = np.asarray(raw_poses, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < REAL_LANDMARK_DIM:
        raise ValueError(
            f"expected [T, D] with D >= {REAL_LANDMARK_DIM}, got shape {arr.shape}"
        )
    T = arr.shape[0]
    pos = np.nan_to_num(arr[:, :REAL_LANDMARK_DIM], nan=0.0, posinf=0.0, neginf=0.0).copy()

    # Region presence flags before centering
    presence = np.stack([_region_present(pos, sl) for sl in REGION_SLICES], axis=1)
    pose_present = presence[:, 0]
    lh_present = presence[:, 1]
    rh_present = presence[:, 2]

    # Shoulder midpoint (per-frame) and 2D shoulder width (clip median)
    ls = pos[:, _LEFT_SHOULDER]
    rs = pos[:, _RIGHT_SHOULDER]
    ls_ok = np.abs(ls).sum(axis=1) > 1e-6
    rs_ok = np.abs(rs).sum(axis=1) > 1e-6
    sh_ok = pose_present & ls_ok & rs_ok

    if sh_ok.any():
        centers_valid = 0.5 * (ls[sh_ok] + rs[sh_ok])
        fallback_center = np.median(centers_valid, axis=0)
        widths_valid = np.linalg.norm(ls[sh_ok, :2] - rs[sh_ok, :2], axis=1)
        widths_valid = widths_valid[widths_valid > 1e-2]
        scale = float(np.median(widths_valid)) if widths_valid.size else 1.0
        center = np.broadcast_to(fallback_center, (T, 3)).copy()
        center[sh_ok] = centers_valid
    else:
        center = np.zeros((T, 3), dtype=np.float32)
        scale = 1.0

    # Hand-local shape BEFORE subtracting shoulder midpoint (equivalent either way)
    extra_parts: list[np.ndarray] = []
    if include_hand_shape:
        lh_xyz = pos[:, LH_SLICE].reshape(T, 21, 3)
        rh_xyz = pos[:, RH_SLICE].reshape(T, 21, 3)
        lh_shape = _hand_wrist_relative(lh_xyz, lh_present).reshape(T, 63)
        rh_shape = _hand_wrist_relative(rh_xyz, rh_present).reshape(T, 63)
        extra_parts.extend([lh_shape, rh_shape])

    # Normalize detected regions to shoulder-centered, shoulder-width units
    norm_pos = np.zeros_like(pos, dtype=np.float32)
    inv_scale = 1.0 / max(scale, 1e-3)
    for region_idx, sl in enumerate(REGION_SLICES):
        mask = presence[:, region_idx]
        if not mask.any():
            continue
        pts = pos[mask, sl].reshape(-1, sl.stop - sl.start)
        n_pts = pts.shape[1] // 3
        pts3 = pts.reshape(-1, n_pts, 3)
        pt_ok = np.abs(pts3).sum(axis=-1) > 1e-6
        centered = (pts3 - center[mask, None, :]) * inv_scale
        pts3 = np.where(pt_ok[..., None], centered, 0.0)
        norm_pos[mask, sl] = pts3.reshape(-1, n_pts * 3)

    # Clean velocity: zero across any missing-region frame boundary
    vel = np.zeros_like(norm_pos, dtype=np.float32)
    if T > 1:
        for region_idx, sl in enumerate(REGION_SLICES):
            mask = presence[:, region_idx]
            valid_v = mask[1:] & mask[:-1]
            if valid_v.any():
                diff = norm_pos[1:, sl] - norm_pos[:-1, sl]
                vel[1:, sl][valid_v] = diff[valid_v]

    parts: list[np.ndarray] = [norm_pos, vel]
    if include_acc:
        acc = np.zeros_like(norm_pos, dtype=np.float32)
        if T > 2:
            for region_idx, sl in enumerate(REGION_SLICES):
                mask = presence[:, region_idx]
                valid_a = mask[2:] & mask[1:-1] & mask[:-2]
                if valid_a.any():
                    diff = vel[2:, sl] - vel[1:-1, sl]
                    acc[2:, sl][valid_a] = diff[valid_a]
        parts.append(acc)

    parts.extend(extra_parts)
    features = np.concatenate(parts, axis=1)
    if clip_value > 0:
        features = np.clip(features, -clip_value, clip_value)

    flags = presence.astype(np.float32)
    return np.ascontiguousarray(np.concatenate([features, flags], axis=1), dtype=np.float32)
