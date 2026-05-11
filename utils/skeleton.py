"""
Skeleton definitions: joint indices, bone connections, body part grouping.
Based on OpenPose 25-joint body + 21-joint hand + 70-point face.
"""

import torch

# ──────────────────────────────────────────────
# Pose (OpenPose 25 joints) — upper body subset
# ──────────────────────────────────────────────
UPPER_BODY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18]  # 13 joints
UPPER_BODY_NAMES = [
    "Nose", "Neck", "RShoulder", "RElbow", "RWrist",
    "LShoulder", "LElbow", "LWrist", "MidHip",
    "REye", "LEye", "REar", "LEar",
]

# Remapped connections after selecting upper body joints (new local indices)
# Original: 0=Nose,1=Neck,2=RShoulder,...,8=MidHip,15=REye(→9),16=LEye(→10),17=REar(→11),18=LEar(→12)
UPPER_BODY_CONNECTIONS = [
    (0, 1),   # Nose → Neck
    (0, 9),   # Nose → REye
    (0, 10),  # Nose → LEye
    (1, 2),   # Neck → RShoulder
    (1, 5),   # Neck → LShoulder
    (1, 8),   # Neck → MidHip
    (2, 3),   # RShoulder → RElbow
    (3, 4),   # RElbow → RWrist
    (5, 6),   # LShoulder → LElbow
    (6, 7),   # LElbow → LWrist
    (9, 11),  # REye → REar
    (10, 12), # LEye → LEar
]

# ──────────────────────────────────────────────
# Hand (21 joints, same for left and right)
# ──────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm cross
]

# ──────────────────────────────────────────────
# Face landmarks — selected 20 from 70
# Jaw contour: 0,4,8,12,16 (5) | Eyebrows: 17,19,22,24 (4)
# Eyes: 36,39,42,45 (4) | Nose: 27,30,31,35 (4) | Mouth: 48,51,54,57 (4) → 21, trim to 20
# ──────────────────────────────────────────────
FACE_LANDMARK_INDICES = [
    0, 4, 8, 12, 16,     # Jaw contour (5)
    17, 19, 22, 24,       # Eyebrows (4)
    36, 39, 42, 45,       # Eyes (4)
    27, 30, 31, 35,       # Nose (4)
    48, 51, 54,           # Mouth (3)
]  # 20 landmarks

NUM_UPPER_BODY = 13
NUM_HAND = 21
NUM_FACE = 20
NUM_TOTAL_JOINTS = NUM_UPPER_BODY + NUM_HAND * 2 + NUM_FACE  # 75

# ──────────────────────────────────────────────
# Body part slicing (in the concatenated joint tensor)
# Order: upper_body | left_hand | right_hand | face
# ──────────────────────────────────────────────
PART_SLICES = {
    "upper_body": (0, NUM_UPPER_BODY),
    "left_hand": (NUM_UPPER_BODY, NUM_UPPER_BODY + NUM_HAND),
    "right_hand": (NUM_UPPER_BODY + NUM_HAND, NUM_UPPER_BODY + NUM_HAND * 2),
    "face": (NUM_UPPER_BODY + NUM_HAND * 2, NUM_TOTAL_JOINTS),
}

# Bone connections for each body part, with offsets applied to the global joint index
BONE_CONNECTIONS_BY_PART = {
    "upper_body": UPPER_BODY_CONNECTIONS,
    "left_hand": [(a + NUM_UPPER_BODY, b + NUM_UPPER_BODY) for a, b in HAND_CONNECTIONS],
    "right_hand": [(a + NUM_UPPER_BODY + NUM_HAND, b + NUM_UPPER_BODY + NUM_HAND)
                   for a, b in HAND_CONNECTIONS],
}

# Cross-part connections (wrist to hand root)
CROSS_PART_CONNECTIONS = [
    (4, NUM_UPPER_BODY),                       # RWrist → RHand root (left_hand[0] is actually right? no)
    # RWrist(index 4 in upper_body) → right_hand root
    (4, NUM_UPPER_BODY + NUM_HAND),            # RWrist → right_hand[0]
    (7, NUM_UPPER_BODY),                       # LWrist → left_hand[0]
]


def get_all_bone_connections():
    """Return all bone connections as list of (parent, child) tuples in global joint space."""
    connections = []
    for part, conns in BONE_CONNECTIONS_BY_PART.items():
        connections.extend(conns)
    connections.extend(CROSS_PART_CONNECTIONS)
    return connections


def build_adjacency_matrix(num_joints: int = NUM_TOTAL_JOINTS,
                           include_self_loops: bool = True) -> torch.Tensor:
    """Build symmetric adjacency matrix for the skeleton graph.

    Returns:
        [num_joints, num_joints] binary adjacency matrix.
    """
    adj = torch.zeros(num_joints, num_joints)
    for i, j in get_all_bone_connections():
        if i < num_joints and j < num_joints:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    if include_self_loops:
        adj += torch.eye(num_joints)
        adj = adj.clamp(max=1.0)
    return adj


# ──────────────────────────────────────────────
# SMPL-X 55-joint → Our 75-joint mapping (for Motion-X pretraining)
# ──────────────────────────────────────────────
# SMPL-X FK produces 55 joints:
#   Body (22): 0:Pelvis 1:L_Hip 2:R_Hip 3:Spine1 4:L_Knee 5:R_Knee
#     6:Spine2 7:L_Ankle 8:R_Ankle 9:Spine3 10:L_Foot 11:R_Foot
#     12:Neck 13:L_Collar 14:R_Collar 15:Head 16:L_Shoulder
#     17:R_Shoulder 18:L_Elbow 19:R_Elbow 20:L_Wrist 21:R_Wrist
#   Left hand (15): 22:L_Index1 23:L_Index2 24:L_Index3
#     25:L_Middle1 26:L_Middle2 27:L_Middle3
#     28:L_Pinky1 29:L_Pinky2 30:L_Pinky3
#     31:L_Ring1 32:L_Ring2 33:L_Ring3
#     34:L_Thumb1 35:L_Thumb2 36:L_Thumb3
#   Right hand (15): 37:R_Index1 38:R_Index2 39:R_Index3
#     40:R_Middle1 41:R_Middle2 42:R_Middle3
#     43:R_Pinky1 44:R_Pinky2 45:R_Pinky3
#     46:R_Ring1 47:R_Ring2 48:R_Ring3
#     49:R_Thumb1 50:R_Thumb2 51:R_Thumb3
#   Face (3): 52:Jaw 53:L_Eye 54:R_Eye

# --- Upper body mapping (our 13 joints) ---
SMPLX_TO_UPPER_BODY = {
    0: 15,   # Nose ← Head
    1: 12,   # Neck ← Neck
    2: 17,   # RShoulder ← R_Shoulder
    3: 19,   # RElbow ← R_Elbow
    4: 21,   # RWrist ← R_Wrist
    5: 16,   # LShoulder ← L_Shoulder
    6: 18,   # LElbow ← L_Elbow
    7: 20,   # LWrist ← L_Wrist
    8: 0,    # MidHip ← Pelvis
    # 9(REye)←54, 10(LEye)←53: from SMPL-X eye joints
    9: 54,   # REye ← R_Eye
    10: 53,  # LEye ← L_Eye
    # 11(REar), 12(LEar): no SMPL-X equivalent
}

# --- Left hand mapping (our indices 13..33, OpenPose 21 joints) ---
# OpenPose hand: 0=Wrist, then per finger: MCP, PIP, DIP, Tip (×5)
# SMPL-X hand: per finger: 1(MCP), 2(PIP), 3(DIP) — no wrist, no fingertip
# Our left hand offset = NUM_UPPER_BODY = 13
_LH = NUM_UPPER_BODY  # 13
SMPLX_TO_LEFT_HAND = {
    # Wrist (OpenPose hand 0) ← SMPL-X body 20 (L_Wrist)
    _LH + 0: 20,
    # Thumb: CMC(1), MCP(2), IP(3) — Tip(4) unmapped
    _LH + 1: 34,  _LH + 2: 35,  _LH + 3: 36,
    # Index: MCP(5), PIP(6), DIP(7) — Tip(8) unmapped
    _LH + 5: 22,  _LH + 6: 23,  _LH + 7: 24,
    # Middle: MCP(9), PIP(10), DIP(11) — Tip(12) unmapped
    _LH + 9: 25,  _LH + 10: 26, _LH + 11: 27,
    # Ring: MCP(13), PIP(14), DIP(15) — Tip(16) unmapped
    _LH + 13: 31, _LH + 14: 32, _LH + 15: 33,
    # Pinky: MCP(17), PIP(18), DIP(19) — Tip(20) unmapped
    _LH + 17: 28, _LH + 18: 29, _LH + 19: 30,
}

# --- Right hand mapping (our indices 34..54) ---
_RH = NUM_UPPER_BODY + NUM_HAND  # 34
SMPLX_TO_RIGHT_HAND = {
    _RH + 0: 21,  # Wrist ← R_Wrist
    _RH + 1: 49,  _RH + 2: 50,  _RH + 3: 51,   # Thumb
    _RH + 5: 37,  _RH + 6: 38,  _RH + 7: 39,   # Index
    _RH + 9: 40,  _RH + 10: 41, _RH + 11: 42,   # Middle
    _RH + 13: 46, _RH + 14: 47, _RH + 15: 48,   # Ring
    _RH + 17: 43, _RH + 18: 44, _RH + 19: 45,   # Pinky
}

# --- Face mapping (our indices 55..74) ---
# SMPL-X only has 3 face joints (jaw, L_eye, R_eye) vs our 20 landmarks.
# Map what we can; the rest stay zero.
_FC = NUM_UPPER_BODY + NUM_HAND * 2  # 55
SMPLX_TO_FACE = {
    # Jaw → our face landmark index 13 (nose tip / closest approximation)
    _FC + 13: 52,
}

# Combined mapping: our_joint_idx → smplx_joint_idx
SMPLX_TO_OUR_JOINTS = {
    **SMPLX_TO_UPPER_BODY,
    **SMPLX_TO_LEFT_HAND,
    **SMPLX_TO_RIGHT_HAND,
    **SMPLX_TO_FACE,
}

PRETRAIN_VALID_JOINTS = sorted(SMPLX_TO_OUR_JOINTS.keys())


def map_smplx_to_our_joints(smplx_joints):
    """Map SMPL-X 55-joint positions [T, 55, 3] to our 75-joint format.

    Returns:
        coords: [T, 75, 3] — zero for unmapped joints
        joint_mask: [75] — 1.0 for mapped joints, 0.0 otherwise
    """
    import numpy as np
    T = smplx_joints.shape[0]
    coords = np.zeros((T, NUM_TOTAL_JOINTS, 3), dtype=np.float32)
    joint_mask = np.zeros(NUM_TOTAL_JOINTS, dtype=np.float32)

    for our_idx, smplx_idx in SMPLX_TO_OUR_JOINTS.items():
        coords[:, our_idx, :] = smplx_joints[:, smplx_idx, :]
        joint_mask[our_idx] = 1.0

    return coords, joint_mask


def build_temporal_adjacency(num_frames: int, window: int = 1,
                             include_self_loops: bool = True) -> torch.Tensor:
    """Band adjacency on the time axis.

    Returns [T, T] with 1.0 on the diagonal band |i-j| <= window.
    """
    idx = torch.arange(num_frames)
    diff = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    adj = (diff <= window).float()
    if not include_self_loops:
        adj -= torch.eye(num_frames)
        adj = adj.clamp(min=0.0)
    return adj


def build_edge_index(num_joints: int = NUM_TOTAL_JOINTS) -> torch.Tensor:
    """Build edge_index tensor [2, num_edges] for PyG-style GNN (bidirectional)."""
    edges = []
    for i, j in get_all_bone_connections():
        if i < num_joints and j < num_joints:
            edges.append([i, j])
            edges.append([j, i])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()
