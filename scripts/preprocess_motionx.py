"""
Preprocess Motion-X smplx_322 parameter files into 3D joint positions.

Motion-X stores SMPL-X parameters (axis-angle rotations + shape + expression),
NOT joint positions. This script runs SMPL-X forward kinematics to extract
55-joint 3D positions and saves them as .npy files for fast training loading.

Requirements:
    pip install smplx

Usage (defaults assume the fixed project layout):
    python -m scripts.preprocess_motionx \
        [--motionx_root pretrained_model/motionx_dataset] \
        [--smplx_model pretrained_model/smplx/SMPLX_NEUTRAL.npz] \
        [--output_dir <motionx_root>/joints_55] \
        [--batch_size 256] [--device cuda]

Input:  <motionx_root>/motion/motion_generation/smplx322/<subset>/*.npy  (shape [T, 322])
Output: <output_dir>/<subset>/*.npy                                      (shape [T, 55, 3])
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch


def parse_smplx_322(motion: np.ndarray) -> dict:
    """Parse smplx_322 format into named parameter groups.

    Args:
        motion: [T, 322] raw Motion-X data

    Returns:
        dict with keys: root_orient, pose_body, pose_hand, pose_jaw,
                        face_expr, face_shape, trans, betas
    """
    return {
        "root_orient": motion[:, 0:3],       # [T, 3]
        "pose_body": motion[:, 3:66],         # [T, 63]  (21 joints × 3)
        "pose_hand": motion[:, 66:156],       # [T, 90]  (30 joints × 3)
        "pose_jaw": motion[:, 156:159],       # [T, 3]
        "face_expr": motion[:, 159:209],      # [T, 50]
        "face_shape": motion[:, 209:309],     # [T, 100]
        "trans": motion[:, 309:312],          # [T, 3]
        "betas": motion[:, 312:322],          # [T, 10]
    }


def smplx_fk_batch(smplx_model, params: dict, device: str, batch_size: int = 256):
    """Run SMPL-X forward kinematics in batches.

    Args:
        smplx_model: smplx.SMPLX model instance
        params: dict from parse_smplx_322
        device: "cuda" or "cpu"
        batch_size: number of frames per batch

    Returns:
        joints: [T, 55, 3] numpy array of joint positions
    """
    T = params["root_orient"].shape[0]
    all_joints = []

    # Body shape is static — use mean across frames
    betas = torch.tensor(params["betas"][:1], dtype=torch.float32, device=device)

    # Split hand pose into left and right
    left_hand = params["pose_hand"][:, :45]   # [T, 45]
    right_hand = params["pose_hand"][:, 45:]  # [T, 45]

    def _to_batch(arr_slice: np.ndarray, dim: int) -> torch.Tensor:
        t = torch.zeros((batch_size, dim), dtype=torch.float32, device=device)
        b = arr_slice.shape[0]
        t[:b] = torch.from_numpy(arr_slice).to(device=device, dtype=torch.float32)
        return t

    for start in range(0, T, batch_size):
        end = min(start + batch_size, T)
        B = end - start

        with torch.no_grad():
            output = smplx_model(
                global_orient=_to_batch(params["root_orient"][start:end], 3),
                body_pose=_to_batch(params["pose_body"][start:end], 63),
                left_hand_pose=_to_batch(left_hand[start:end], 45),
                right_hand_pose=_to_batch(right_hand[start:end], 45),
                jaw_pose=_to_batch(params["pose_jaw"][start:end], 3),
                expression=_to_batch(params["face_expr"][start:end], 50),
                transl=_to_batch(params["trans"][start:end], 3),
                betas=betas.expand(batch_size, -1),
                return_verts=False,
            )

        # output.joints: [batch_size, num_joints, 3]; keep only valid B frames,
        # first 55 joints (body 22 + hands 30 + face 3).
        joints = output.joints[:B, :55, :].cpu().numpy()
        all_joints.append(joints)

    return np.concatenate(all_joints, axis=0)  # [T, 55, 3]


def process_subset(
    smplx_model,
    input_dir: Path,
    output_dir: Path,
    device: str,
    batch_size: int,
):
    """Process all .npy files in a Motion-X subset directory."""
    npy_files = sorted(input_dir.glob("*.npy"))
    if not npy_files:
        print(f"  No .npy files in {input_dir}, skipping.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    processed = 0

    for npy_path in npy_files:
        out_path = output_dir / npy_path.name

        if out_path.exists():
            processed += 1
            continue

        try:
            motion = np.load(str(npy_path)).astype(np.float32)
            if motion.ndim != 2 or motion.shape[1] < 322:
                print(f"  Skip {npy_path.name}: unexpected shape {motion.shape}")
                continue

            params = parse_smplx_322(motion)
            joints = smplx_fk_batch(smplx_model, params, device, batch_size)
            np.save(str(out_path), joints.astype(np.float32))
            processed += 1

        except Exception as e:
            print(f"  Error processing {npy_path.name}: {e}")

    return processed


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Motion-X smplx_322 → joint positions"
    )
    project_root = Path(__file__).resolve().parent.parent
    default_motionx = project_root / "pretrained_model" / "motionx_dataset"
    default_smplx = project_root / "pretrained_model" / "smplx" / "SMPLX_NEUTRAL.npz"

    parser.add_argument("--motionx_root", type=str, default=str(default_motionx),
                        help="Root of Motion-X dataset "
                             "(default: pretrained_model/motionx_dataset)")
    parser.add_argument("--smplx_model", type=str, default=str(default_smplx),
                        help="Path to SMPL-X model file "
                             "(default: pretrained_model/smplx/SMPLX_NEUTRAL.npz)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: <motionx_root>/joints_55)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    motionx_root = Path(args.motionx_root)
    smplx_dir = motionx_root / "motion" / "motion_generation" / "smplx322"
    output_root = Path(args.output_dir) if args.output_dir else motionx_root / "joints_55"

    if not smplx_dir.exists():
        print(f"Error: smplx parameter directory not found at {smplx_dir}")
        return

    # Load SMPL-X model
    try:
        import smplx as smplx_lib
    except ImportError:
        print("Error: smplx library not installed. Run: pip install smplx")
        return

    print(f"Loading SMPL-X model from {args.smplx_model}...")
    model = smplx_lib.create(
        model_path=args.smplx_model,
        model_type="smplx",
        gender="neutral",
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=50,
        use_pca=False,
        flat_hand_mean=True,
        batch_size=args.batch_size,
    ).to(args.device)
    model.eval()
    print("SMPL-X model loaded.")

    # Discover subsets (subdirectories under smplx_322)
    subsets = sorted([d for d in smplx_dir.iterdir() if d.is_dir()])

    if not subsets:
        # Flat structure: .npy files directly in smplx_322/
        print(f"Processing flat directory: {smplx_dir}")
        n = process_subset(model, smplx_dir, output_root, args.device, args.batch_size)
        print(f"  Processed {n} files → {output_root}")
    else:
        total = 0
        for subset_dir in subsets:
            out_dir = output_root / subset_dir.name
            print(f"Processing subset: {subset_dir.name}")
            n = process_subset(model, subset_dir, out_dir, args.device, args.batch_size)
            print(f"  Processed {n} files → {out_dir}")
            total += n
        print(f"\nTotal: {total} files processed.")

    print("Done. Joint positions saved to:", output_root)


if __name__ == "__main__":
    main()
