"""
Dataset for general-purpose motion pretraining using Motion-X.

Motion-X provides whole-body SMPL-X motions (body + hands + face) with text.
Joint positions must be pre-extracted via scripts/preprocess_motionx.py:
    smplx_322 (.npy, [T,322] params) → joints_55 (.npy, [T,55,3] positions)

This dataset maps SMPL-X 55 joints to our 75-joint format:
  - Body (9 of 13 upper body joints mapped)
  - Left/right hand (15 of 21 per hand; fingertips unmapped)
  - Face (minimal: jaw, eyes)
  - joint_mask indicates which joints have valid data

Directory structure expected BEFORE preprocessing (local Motion-X layout):
    <motionx_root>/
    ├── motion/
    │   └── motion_generation/
    │       └── smplx322/              # SMPL-X 322-dim parameters (INPUT to preprocessing)
    │           ├── <subset>/          # animation, haa500, humman, idea400, Kungfu, music, perform
    │           │   └── *.npy          # [T, 322]
    │           └── ...
    └── text/
        └── semantic_label/            # text descriptions
            ├── <subset>/
            │   └── *.txt
            └── ...

Directory structure expected AFTER preprocessing (scripts/preprocess_motionx.py):
    <motionx_root>/
    ├── joints_55/                      # GENERATED: [T, 55, 3] joint positions
    │   ├── <subset>/
    │   │   └── *.npy
    │   └── ...
    ├── text/sementic_label/            # (unchanged — read as-is)
    │   └── ...
    └── splits/                         # OPTIONAL: if absent, auto 90/5/5 hash split
        ├── train.txt                   # one "<subset>/<filename_stem>" per line
        ├── val.txt
        └── test.txt

File-name correspondence across modalities (shared stem per clip):
    smplx322/<subset>/Foo_clip1.npy  ↔  sementic_label/<subset>/Foo_clip1.txt
      → after preprocessing → joints_55/<subset>/Foo_clip1.npy
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocessing import (
    normalize_skeleton,
    to_bone_representation,
)
from utils.skeleton import map_smplx_to_our_joints


class PretrainMotionDataset(Dataset):
    """Dataset for text-conditioned motion pretraining on Motion-X.

    Each sample yields the same dict format as SignMotionDataset so the
    Trainer can be reused with minimal changes:
        - motion: [max_T, J, 4] 4D bone representation
        - text_tokens: list[str] (single sentence, no morpheme segmentation)
        - cross_attn_mask: [max_T, 1] all-ones (sentence-level)
        - padding_mask: [max_T]
        - joint_mask: [J] — 1.0 for valid joints, 0.0 for zero-padded
        - num_frames: int
        - sample_id: str
        - full_text: str
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        max_frames: int = 200,
        ref_joint: int = 8,
        face_ref: int = 30,
        scale_ref: str = "shoulder_width",
    ):
        """
        Args:
            data_root: path to Motion-X root directory
            split: "train", "val", or "test"
            max_frames: maximum sequence length (pad/truncate)
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.max_frames = max_frames
        self.ref_joint = ref_joint
        self.face_ref = face_ref
        self.scale_ref = scale_ref
        self.joints_dir = self.data_root / "joints_55"
        self.texts_dir = self.data_root / "text" / "semantic_label"

        if not self.joints_dir.exists():
            raise FileNotFoundError(
                f"Pre-extracted joints not found at {self.joints_dir}. "
                f"Run: python -m scripts.preprocess_motionx "
                f"--motionx_root {data_root} "
                f"--smplx_model pretrained_model/smplx/SMPLX_NEUTRAL.npz"
            )

        # Load split file or auto-discover
        split_file = self.data_root / "splits" / f"{split}.txt"
        if split_file.exists():
            self.samples = self._load_split(split_file)
        else:
            print(f"Split file {split_file} not found, auto-discovering samples...")
            self.samples = self._auto_discover(split)

        print(f"PretrainMotionDataset [{split}]: {len(self.samples)} samples")

    def _load_split(self, split_file: Path):
        """Load samples from split file. Each line: '<subset>/<stem>' or '<stem>'."""
        samples = []
        with open(split_file, "r") as f:
            for line in f:
                sid = line.strip()
                if not sid:
                    continue
                joint_path = self.joints_dir / f"{sid}.npy"
                if joint_path.exists():
                    text_path = self._find_text(sid)
                    samples.append({"id": sid, "joints": joint_path, "text": text_path})
        return samples

    def _auto_discover(self, split: str):
        """Auto-discover all samples from joints_55 directory.
        Uses 90/5/5 split by hashing sample id for determinism.
        """
        import hashlib
        all_npy = sorted(self.joints_dir.rglob("*.npy"))
        samples = []
        for npy_path in all_npy:
            sid = str(npy_path.relative_to(self.joints_dir)).replace(".npy", "")
            # Deterministic split by hash
            h = int(hashlib.md5(sid.encode()).hexdigest(), 16) % 100
            if split == "train" and h >= 10:
                pass  # 90%
            elif split == "val" and 5 <= h < 10:
                pass  # 5%
            elif split == "test" and h < 5:
                pass  # 5%
            else:
                continue
            text_path = self._find_text(sid)
            samples.append({"id": sid, "joints": npy_path, "text": text_path})
        return samples

    def _find_text(self, sid: str):
        """Find text file for a sample. Returns path or None."""
        txt = self.texts_dir / f"{sid}.txt"
        return txt if txt.exists() else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sid = sample["id"]

        # Load pre-extracted joint positions [T, 55, 3]
        smplx_joints = np.load(str(sample["joints"])).astype(np.float32)

        # Map SMPL-X 55 joints → our 75-joint format
        coords, joint_mask = map_smplx_to_our_joints(smplx_joints)

        # Normalize (reference joint centering + shoulder scaling)
        coords = normalize_skeleton(
            coords,
            ref_joint=self.ref_joint,
            face_ref=self.face_ref,
            scale_ref=self.scale_ref,
        )

        # Convert to 4D bone representation
        bone_repr = to_bone_representation(coords)  # [T, 75, 4]

        num_frames = bone_repr.shape[0]

        # Load text description
        text = self._load_text(sample["text"]) if sample["text"] else ""

        # Cross-attention mask: sentence-level (all frames attend to one token)
        cross_attn_mask = np.ones((num_frames, 1), dtype=np.float32)

        # Pad or truncate
        bone_repr, cross_attn_mask, padding_mask = self._pad_or_truncate(
            bone_repr, cross_attn_mask, num_frames
        )

        return {
            "motion": torch.from_numpy(bone_repr).float(),
            "text_tokens": [text] if text else ["motion"],
            "cross_attn_mask": torch.from_numpy(cross_attn_mask).float(),
            "padding_mask": torch.from_numpy(padding_mask).float(),
            "joint_mask": torch.from_numpy(joint_mask).float(),
            "num_frames": min(num_frames, self.max_frames),
            "sample_id": sid,
            "full_text": text if text else "motion",
        }

    def _load_text(self, text_path: Path) -> str:
        """Load text description. Handles both Motion-X and HumanML3D formats."""
        with open(text_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # HumanML3D format: "caption#tokens#start#end"
                # Motion-X format: plain text description
                parts = line.split("#")
                return parts[0].strip()
        return ""

    def _pad_or_truncate(self, bone_repr, cross_attn_mask, num_frames):
        T = bone_repr.shape[0]

        if T > self.max_frames:
            bone_repr = bone_repr[:self.max_frames]
            cross_attn_mask = cross_attn_mask[:self.max_frames]
            padding_mask = np.ones(self.max_frames, dtype=np.float32)
        elif T < self.max_frames:
            pad_len = self.max_frames - T
            bone_repr = np.pad(bone_repr, ((0, pad_len), (0, 0), (0, 0)), mode="constant")
            cross_attn_mask = np.pad(cross_attn_mask, ((0, pad_len), (0, 0)), mode="constant")
            padding_mask = np.zeros(self.max_frames, dtype=np.float32)
            padding_mask[:T] = 1.0
        else:
            padding_mask = np.ones(self.max_frames, dtype=np.float32)

        return bone_repr, cross_attn_mask, padding_mask


def pretrain_collate_fn(batch):
    """Collate function for pretrain dataset. Same structure as collate_fn."""
    motions = torch.stack([b["motion"] for b in batch])
    padding_masks = torch.stack([b["padding_mask"] for b in batch])
    joint_masks = torch.stack([b["joint_mask"] for b in batch])
    num_frames = [b["num_frames"] for b in batch]
    sample_ids = [b["sample_id"] for b in batch]
    full_texts = [b["full_text"] for b in batch]
    text_tokens_list = [b["text_tokens"] for b in batch]

    # Pad cross_attn_mask to max tokens in batch
    max_tokens = max(b["cross_attn_mask"].shape[1] for b in batch)
    max_T = motions.shape[1]

    cross_attn_masks = torch.zeros(len(batch), max_T, max_tokens)
    for i, b in enumerate(batch):
        m = b["cross_attn_mask"]
        cross_attn_masks[i, :, :m.shape[1]] = m

    return {
        "motion": motions,
        "cross_attn_mask": cross_attn_masks,
        "padding_mask": padding_masks,
        "joint_mask": joint_masks,
        "num_frames": num_frames,
        "sample_ids": sample_ids,
        "full_texts": full_texts,
        "text_tokens": text_tokens_list,
    }
