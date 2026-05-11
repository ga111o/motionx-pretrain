"""
Data preprocessing pipeline:
1. JSON → tensor conversion
2. Cubic spline interpolation for missing/outlier frames
3. Anatomical normalization (reference joint centering, skeleton scaling)
4. 4D bone representation (3D direction + 1D distance)
"""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from utils.skeleton import (
    UPPER_BODY_INDICES,
    FACE_LANDMARK_INDICES,
    NUM_UPPER_BODY,
    NUM_HAND,
    NUM_FACE,
    NUM_TOTAL_JOINTS,
    get_all_bone_connections,
)


# ──────────────────────────────────────────────
# 1. JSON → Tensor
# ──────────────────────────────────────────────

def load_keypoint_frames(sample_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Load all frame JSONs from a sample directory.

    Returns:
        coords: [T, J, 3] — 3D coordinates for selected joints
        confs:  [T, J]    — confidence values
    """
    frame_files = sorted(
        [f for f in os.listdir(sample_dir) if f.endswith("_keypoints.json")]
    )
    if not frame_files:
        raise FileNotFoundError(f"No keypoint files in {sample_dir}")

    all_coords = []
    all_confs = []

    for fname in frame_files:
        with open(os.path.join(sample_dir, fname), "r") as f:
            data = json.load(f)

        people = data["people"]
        coords, confs = _extract_joints(people)
        all_coords.append(coords)
        all_confs.append(confs)

    return np.stack(all_coords, axis=0), np.stack(all_confs, axis=0)


def _extract_joints(people: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract selected joints from a single frame.

    Returns:
        coords: [J, 3]
        confs:  [J]
    """
    # Pose 3D: 25 joints × 4 (x,y,z,conf) = 100
    pose_3d = np.array(people["pose_keypoints_3d"]).reshape(25, 4)
    upper_body = pose_3d[UPPER_BODY_INDICES]  # [13, 4]

    # Hands 3D: 21 joints × 4 each
    hand_left = np.array(people["hand_left_keypoints_3d"]).reshape(21, 4)
    hand_right = np.array(people["hand_right_keypoints_3d"]).reshape(21, 4)

    # Face 3D: 70 landmarks × 4
    face_3d = np.array(people["face_keypoints_3d"]).reshape(70, 4)
    face_selected = face_3d[FACE_LANDMARK_INDICES]  # [20, 4]

    # Concatenate: upper_body(13) + left_hand(21) + right_hand(21) + face(20) = 75
    all_joints = np.concatenate([upper_body, hand_left, hand_right, face_selected], axis=0)

    coords = all_joints[:, :3]  # [75, 3]
    confs = all_joints[:, 3]    # [75]

    return coords, confs


# ──────────────────────────────────────────────
# 2. Cubic Spline Interpolation
# ──────────────────────────────────────────────

def interpolate_missing(coords: np.ndarray, confs: np.ndarray,
                        conf_threshold: float = 0.1,
                        method: str = "cubic_spline") -> np.ndarray:
    """Interpolate frames where confidence is below threshold.

    Args:
        coords: [T, J, 3]
        confs:  [T, J]
        conf_threshold: minimum confidence to consider valid
        method: "cubic_spline" or "linear"

    Returns:
        interpolated coords [T, J, 3]
    """
    if method not in ("cubic_spline", "linear"):
        raise ValueError(f"Unknown interp_method: {method}")

    T, J, _ = coords.shape
    result = coords.copy()
    t_indices = np.arange(T)

    for j in range(J):
        valid_mask = confs[:, j] >= conf_threshold

        if valid_mask.sum() < 2:
            continue
        if valid_mask.all():
            continue

        valid_t = t_indices[valid_mask]
        invalid_t = t_indices[~valid_mask]

        for dim in range(3):
            valid_vals = coords[valid_mask, j, dim]
            use_spline = method == "cubic_spline" and len(valid_t) >= 4
            if use_spline:
                cs = CubicSpline(valid_t, valid_vals, bc_type="natural")
                result[invalid_t, j, dim] = cs(invalid_t)
            else:
                result[invalid_t, j, dim] = np.interp(invalid_t, valid_t, valid_vals)

    return result


# ──────────────────────────────────────────────
# 3. Anatomical Normalization
# ──────────────────────────────────────────────

def _face_idx_from_original(original_idx: int) -> int:
    """Translate an original 70-point face landmark index into our
    selected face slot (FACE_LANDMARK_INDICES). Falls back to nose-tip
    slot (13) if not in the selection."""
    if original_idx in FACE_LANDMARK_INDICES:
        return FACE_LANDMARK_INDICES.index(original_idx)
    return 13  # nose tip (original 30)


def normalize_skeleton(coords: np.ndarray,
                       ref_joint: int = 8,
                       face_ref: int = 30,
                       scale_ref: str = "shoulder_width") -> np.ndarray:
    """Apply anatomical normalization with a dual coordinate system
    (design.md §1): body centered on a pelvic/torso joint, face re-centered
    on a facial landmark.

    Args:
        coords: [T, J, 3]
        ref_joint: upper-body joint index used as body origin
            (default 8 = MidHip; set to 1 for Neck).
        face_ref: face landmark index in the ORIGINAL 70-point scheme
            that acts as face origin (default 30 = nose tip).
        scale_ref: "shoulder_width" or "spine_length".
    """
    result = coords.copy()

    # Body origin
    body_origin = result[:, ref_joint:ref_joint + 1, :]  # [T, 1, 3]
    result = result - body_origin

    # Face origin (independent from body origin — dual coordinate system)
    face_start = NUM_UPPER_BODY + NUM_HAND * 2
    nose_idx = face_start + _face_idx_from_original(face_ref)
    face_origin = result[:, nose_idx:nose_idx + 1, :]
    result[:, face_start:, :] = result[:, face_start:, :] - face_origin

    # Scale
    if scale_ref == "shoulder_width":
        r_shoulder = result[:, 2, :]
        l_shoulder = result[:, 5, :]
        ref_len = np.linalg.norm(r_shoulder - l_shoulder, axis=1).mean()
    elif scale_ref == "spine_length":
        # Neck(1) → MidHip(8)
        neck = result[:, 1, :]
        mid_hip = result[:, 8, :]
        ref_len = np.linalg.norm(neck - mid_hip, axis=1).mean()
    else:
        raise ValueError(f"Unknown scale_reference: {scale_ref}")

    if ref_len > 1e-6:
        result = result / ref_len

    return result


def align_face_frontal(coords: np.ndarray) -> np.ndarray:
    """Align the skeleton to a face-frontal camera frame using full 3D
    rotation (design.md §1 §1-A).

    Constructs an SO(3) rotation from two anatomical axes via
    Gram-Schmidt:
        x_world = LEye(10) - REye(9)       — inter-ocular axis
        y_world = NoseTip(face) - Neck(1)  — head-up axis

    These are orthonormalized to yield a basis (x', y', z'). Letting R be
    the matrix whose *rows* are those new basis vectors expressed in the
    world frame, the new-frame coordinates are `p_new = R @ p_world`,
    i.e. `coords_new = coords @ R.T`.
    """
    result = coords.copy()
    T = result.shape[0]

    r_eye = result[:, 9, :].mean(axis=0)
    l_eye = result[:, 10, :].mean(axis=0)
    neck = result[:, 1, :].mean(axis=0)

    face_start = NUM_UPPER_BODY + NUM_HAND * 2
    nose_idx = face_start + 13  # nose tip (original face landmark 30)
    nose = result[:, nose_idx, :].mean(axis=0)

    x_raw = l_eye - r_eye
    y_raw = nose - neck

    # Degenerate cases → leave unchanged
    if np.linalg.norm(x_raw) < 1e-6 or np.linalg.norm(y_raw) < 1e-6:
        return result

    # Gram-Schmidt: x' ⟂ y' ⟂ z'
    x_ax = x_raw / np.linalg.norm(x_raw)
    y_tmp = y_raw - np.dot(y_raw, x_ax) * x_ax
    if np.linalg.norm(y_tmp) < 1e-6:
        return result
    y_ax = y_tmp / np.linalg.norm(y_tmp)
    z_ax = np.cross(x_ax, y_ax)
    z_ax = z_ax / (np.linalg.norm(z_ax) + 1e-12)

    R = np.stack([x_ax, y_ax, z_ax], axis=0)  # rows = new basis
    # Vectorised: [T, J, 3] @ [3, 3] → rotates every joint in every frame
    result = result @ R.T
    return result


# ──────────────────────────────────────────────
# 4. 4D Bone Representation (Sign-IDD)
# ──────────────────────────────────────────────

def to_bone_representation(coords: np.ndarray) -> np.ndarray:
    """Convert 3D joint coordinates to 4D bone representation.

    For each joint, compute relative to its parent:
    - 3D direction vector (unit vector from parent to child)
    - 1D distance (bone length)

    Joints without a parent (roots) use absolute position + 0 distance.

    Args:
        coords: [T, J, 3]
    Returns:
        bone_repr: [T, J, 4] — (dir_x, dir_y, dir_z, distance)
    """
    T, J, _ = coords.shape
    bone_repr = np.zeros((T, J, 4), dtype=np.float32)

    # Build parent lookup from bone connections
    connections = get_all_bone_connections()
    parent_map = {}
    for parent, child in connections:
        if child < J and parent < J:
            if child not in parent_map:
                parent_map[child] = parent

    for j in range(J):
        if j in parent_map:
            parent = parent_map[j]
            diff = coords[:, j, :] - coords[:, parent, :]  # [T, 3]
            dist = np.linalg.norm(diff, axis=1, keepdims=True)  # [T, 1]
            dist_safe = np.maximum(dist, 1e-8)
            direction = diff / dist_safe  # [T, 3]
            bone_repr[:, j, :3] = direction
            bone_repr[:, j, 3:4] = dist
        else:
            # Root joint: store absolute position and 0 distance
            bone_repr[:, j, :3] = coords[:, j, :]
            bone_repr[:, j, 3] = 0.0

    return bone_repr


def from_bone_representation(bone_repr: np.ndarray) -> np.ndarray:
    """Reconstruct 3D coordinates from 4D bone representation.

    Args:
        bone_repr: [T, J, 4]
    Returns:
        coords: [T, J, 3]
    """
    T, J, _ = bone_repr.shape
    coords = np.zeros((T, J, 3), dtype=np.float32)

    connections = get_all_bone_connections()
    parent_map = {}
    for parent, child in connections:
        if child < J and parent < J:
            if child not in parent_map:
                parent_map[child] = parent

    # Build processing order (BFS from roots)
    processed = set()
    roots = [j for j in range(J) if j not in parent_map]
    queue = list(roots)

    # Root joints: position is directly stored
    for j in roots:
        coords[:, j, :] = bone_repr[:, j, :3]
        processed.add(j)

    # Build children map
    children_map = {}
    for parent, child in connections:
        if parent < J and child < J:
            children_map.setdefault(parent, []).append(child)

    # BFS
    while queue:
        current = queue.pop(0)
        for child in children_map.get(current, []):
            if child not in processed:
                direction = bone_repr[:, child, :3]
                distance = bone_repr[:, child, 3:4]
                coords[:, child, :] = coords[:, current, :] + direction * distance
                processed.add(child)
                queue.append(child)

    return coords


# ──────────────────────────────────────────────
# Full Preprocessing Pipeline
# ──────────────────────────────────────────────

def preprocess_sample(sample_dir: str,
                      conf_threshold: float = 0.1,
                      ref_joint: int = 8,
                      face_ref: int = 30,
                      scale_ref: str = "shoulder_width",
                      interp_method: str = "cubic_spline") -> np.ndarray:
    """Full preprocessing pipeline for a single sample."""
    # 1. Load
    coords, confs = load_keypoint_frames(sample_dir)

    # 2. Interpolate missing frames
    coords = interpolate_missing(coords, confs, conf_threshold,
                                 method=interp_method)

    # 3. Normalize (dual coordinate system + 3D face-frontal rotation)
    coords = normalize_skeleton(coords, ref_joint=ref_joint,
                                face_ref=face_ref, scale_ref=scale_ref)
    coords = align_face_frontal(coords)

    # 4. Convert to 4D bone representation
    bone_repr = to_bone_representation(coords)

    return bone_repr


def load_morpheme(morpheme_path: str) -> dict:
    """Load morpheme annotation.

    Returns:
        {
            "duration": float,
            "segments": [{"start": float, "end": float, "text": str}, ...]
        }
    """
    with open(morpheme_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    duration = data["metaData"]["duration"]
    segments = []
    for seg in data["data"]:
        text = seg["attributes"][0]["name"] if seg["attributes"] else ""
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": text,
        })

    return {"duration": duration, "segments": segments}


def morpheme_to_frame_spans(morpheme: dict, num_frames: int) -> list[dict]:
    """Convert morpheme time spans to frame indices.

    Args:
        morpheme: output of load_morpheme
        num_frames: total number of frames in the sample

    Returns:
        list of {"start_frame": int, "end_frame": int, "text": str}
    """
    duration = morpheme["duration"]
    fps = num_frames / duration if duration > 0 else 30.0

    spans = []
    for seg in morpheme["segments"]:
        start_frame = int(round(seg["start"] * fps))
        end_frame = int(round(seg["end"] * fps))
        start_frame = max(0, min(start_frame, num_frames - 1))
        end_frame = max(0, min(end_frame, num_frames - 1))
        spans.append({
            "start_frame": start_frame,
            "end_frame": end_frame,
            "text": seg["text"],
        })

    return spans


def build_cross_attention_mask(spans: list[dict], num_frames: int,
                               num_tokens: int,
                               subword_counts: list[int] | None = None) -> np.ndarray:
    """Build cross-attention mask from morpheme spans.

    The mask allows each frame to attend only to the text token
    corresponding to the morpheme active during that frame.

    Args:
        spans: output of morpheme_to_frame_spans
        num_frames: T
        num_tokens: number of morpheme segments
        subword_counts: if provided, expand the mask from morpheme-level
            [T, M] to subword-level [T, sum(counts)] by repeating each
            morpheme column by its subword count. Each subword inherits
            its parent morpheme's frame span.

    Returns:
        mask: [T, S] — 1 = attend, 0 = block. S = num_tokens when
        subword_counts is None, else sum(subword_counts).
    """
    mask = np.zeros((num_frames, num_tokens), dtype=np.float32)

    for token_idx, span in enumerate(spans):
        if token_idx >= num_tokens:
            break
        start = span["start_frame"]
        end = span["end_frame"]
        mask[start:end + 1, token_idx] = 1.0

    # Uncovered frames (no morpheme span) are left all-zero on purpose.
    # The model must detect these rows and gate their cross-attention
    # contribution (see MotionDiffusionTransformer.forward). Filling with
    # 1.0 as a NaN-safety fallback would softly condition uncovered /
    # padding frames on every token, violating span-based masking.

    if subword_counts is not None:
        if len(subword_counts) != num_tokens:
            raise ValueError(
                f"subword_counts length ({len(subword_counts)}) must match "
                f"num_tokens ({num_tokens})"
            )
        mask = np.repeat(mask, np.asarray(subword_counts, dtype=np.int64), axis=1)

    return mask
