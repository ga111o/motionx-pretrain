"""
Loss functions for the diffusion model training.
"""

import torch
import torch.nn as nn

from .skeleton import get_all_bone_connections, PART_SLICES


class MotionReconstructionLoss(nn.Module):
    """Combined loss for motion reconstruction with anatomical constraints."""

    def __init__(self, w_recon=1.0, w_vel=0.5, w_bone=0.2, w_pos=1.0):
        super().__init__()
        self.w_recon = w_recon
        self.w_vel = w_vel
        self.w_bone = w_bone
        self.w_pos = w_pos
        self.bone_connections = get_all_bone_connections()

    def forward(self, pred, target, mask=None):
        """
        Args:
            pred: [B, T, J, 4] predicted 4D bone representation
            target: [B, T, J, 4] ground truth
            mask: [B, T] optional padding mask (1 = valid, 0 = pad)
        Returns:
            total_loss, loss_dict
        """
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1]
            mask_bool = mask_expanded.bool()
        else:
            mask_expanded = torch.ones(pred.shape[0], pred.shape[1], 1, 1,
                                       device=pred.device)
            mask_bool = mask_expanded.bool()

        _zero = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        num_valid = mask_expanded.sum().clamp(min=1.0)

        # 1. Reconstruction loss (L1)
        # Use torch.where to avoid NaN * 0 = NaN at padded positions
        recon_diff = torch.abs(pred - target)
        recon_loss = torch.where(mask_bool, recon_diff, _zero).sum() / num_valid / pred.shape[2] / pred.shape[3]

        # 2. Velocity loss — temporal smoothness
        pred_vel = pred[:, 1:] - pred[:, :-1]
        tgt_vel = target[:, 1:] - target[:, :-1]
        if mask is not None:
            vel_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1).unsqueeze(-1)
        else:
            vel_mask = torch.ones_like(pred_vel[:, :, :1, :1])
        vel_mask_bool = vel_mask.bool()
        num_valid_vel = vel_mask.sum().clamp(min=1.0)
        vel_diff = torch.abs(pred_vel - tgt_vel)
        vel_loss = torch.where(vel_mask_bool, vel_diff, _zero).sum() / num_valid_vel / pred.shape[2] / pred.shape[3]

        # 3. Bone length consistency loss
        bone_loss = self._bone_length_loss(pred, target, mask_bool, mask_expanded)

        # 4. Position loss (direct coordinate matching for the 3D direction part)
        pos_pred = pred[..., :3]
        pos_tgt = target[..., :3]
        pos_mask_bool = mask_bool[..., :1].expand_as(pos_pred)
        pos_diff = torch.abs(pos_pred - pos_tgt)
        pos_loss = torch.where(pos_mask_bool, pos_diff, _zero).sum() / num_valid / pred.shape[2] / 3

        total = (self.w_recon * recon_loss + self.w_vel * vel_loss +
                 self.w_bone * bone_loss + self.w_pos * pos_loss)

        return total, {
            "recon": recon_loss.item(),
            "velocity": vel_loss.item(),
            "bone_length": bone_loss.item(),
            "position": pos_loss.item(),
            "total": total.item(),
        }

    def _bone_length_loss(self, pred, target, mask_bool, mask_expanded):
        """Penalize bone length deviation between pred and target."""
        loss = torch.tensor(0.0, device=pred.device)
        count = 0
        _zero = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        bone_mask_bool = mask_bool[:, :, 0, :1]  # [B, T, 1]
        num_valid = mask_expanded[:, :, 0, :1].sum().clamp(min=1.0)
        # Use 3D direction component (first 3 dims) and distance (4th dim)
        for i, j in self.bone_connections:
            if i >= pred.shape[2] or j >= pred.shape[2]:
                continue
            # bone length from 4D representation: the distance component
            pred_dist_i = pred[:, :, i, 3:4]
            pred_dist_j = pred[:, :, j, 3:4]
            tgt_dist_i = target[:, :, i, 3:4]
            tgt_dist_j = target[:, :, j, 3:4]

            pred_bone = torch.abs(pred_dist_i - pred_dist_j)
            tgt_bone = torch.abs(tgt_dist_i - tgt_dist_j)
            diff = torch.abs(pred_bone - tgt_bone)
            loss = loss + torch.where(bone_mask_bool, diff, _zero).sum() / num_valid
            count += 1

        return loss / max(count, 1)


class PartAwareLoss(nn.Module):
    """Compute separate losses per body part and weight them differently.
    Gives higher weight to hands to preserve fine-grained finger motion."""

    def __init__(self, hand_weight=2.0, face_weight=1.5, **kwargs):
        super().__init__()
        self.hand_weight = hand_weight
        self.face_weight = face_weight
        self.base_loss = MotionReconstructionLoss(**kwargs)

    def forward(self, pred, target, mask=None, joint_mask=None):
        """
        Args:
            pred: [B, T, J, 4]
            target: [B, T, J, 4]
            mask: [B, T] padding mask (1=valid, 0=pad)
            joint_mask: [B, J] or [J] optional — 1.0 for valid joints, 0.0 for
                        zero-padded joints (used during pretraining when only
                        upper body joints have data). If None, all joints are valid.
        """
        total_loss = torch.tensor(0.0, device=pred.device)
        all_losses = {}

        weights = {
            "upper_body": 1.0,
            "left_hand": self.hand_weight,
            "right_hand": self.hand_weight,
            "face": self.face_weight,
        }

        for part_name, (start, end) in PART_SLICES.items():
            # Check if this part has any valid joints
            if joint_mask is not None:
                jm = joint_mask if joint_mask.dim() == 1 else joint_mask[0]
                part_valid = jm[start:end].sum().item()
                if part_valid == 0:
                    # Skip this body part entirely (no valid joints)
                    for k in ["recon", "velocity", "bone_length", "position", "total"]:
                        all_losses[f"{part_name}/{k}"] = 0.0
                    continue

            p = pred[:, :, start:end]
            t = target[:, :, start:end]
            loss, loss_dict = self.base_loss(p, t, mask)
            w = weights[part_name]
            total_loss = total_loss + w * loss
            for k, v in loss_dict.items():
                all_losses[f"{part_name}/{k}"] = v

        all_losses["total"] = total_loss.item()
        return total_loss, all_losses
