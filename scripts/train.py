"""
Standalone pretrain training script for the 3D sign language motion diffusion model.

Pretrains the MotionDiffusionTransformer on general-purpose motion data
(Motion-X / HumanML3D) before sign-language fine-tuning. Mirrors the
behaviour of `--stage pretrain` from the full pipeline's train.py so
checkpoints produced here are drop-in replacements.

Usage:
    python -m scripts.train [--config configs/default.yaml]
                            [--resume <ckpt>]
                            [--save_dir <dir>]
                            [--pretrain_data <motionx_root>]
"""

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml
from dotenv import load_dotenv
from clearml import Task

# Add project root to path so `data.*`, `models.*`, `utils.*` resolve.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.losses import PartAwareLoss
from models.text_encoder import MorphemeTextEncoder
from models.diffusion import GaussianDiffusion
from models.transformer import MotionDiffusionTransformer
from data.pretrain_dataset import PretrainMotionDataset, pretrain_collate_fn

from scripts._common import set_seed, build_run_dir, format_ckpt_name


def load_config(config_path: str) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    requested = Path(config_path)

    candidates = []
    if requested.is_absolute():
        candidates.append(requested)
    else:
        candidates.append((Path.cwd() / requested).resolve())
        candidates.append((project_root / requested).resolve())
        candidates.append(
            (project_root / "configs" / requested.name).resolve())

    resolved = next((p for p in candidates if p.exists()), None)
    if resolved is None:
        checked = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Checked: {checked}"
        )

    with open(resolved, "r") as f:
        return yaml.safe_load(f)


class PretrainTrainer:
    """Pretrain diffusion model on general-purpose motion data (HumanML3D/AMASS).

    Trains the same MotionDiffusionTransformer architecture on large-scale
    general motion data so the model internalizes body kinematics priors
    (joint limits, gravity, rotation constraints) before fine-tuning on the
    small sign language dataset.

    Only upper body joints have valid data from SMPL; hand/face joints are
    zero-padded and excluded from the loss via joint_mask.
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(config.get("device", "cuda"))
        set_seed(config.get("seed", 42))

        pcfg = config["pretrain"]

        # ClearML — initialized before save_dir so the run folder embeds task id.
        self.task = Task.current_task()
        self.logger = self.task.get_logger() if self.task else None
        if self.task:
            self.task.connect(config, name="config")

        # Paths
        self.save_dir = build_run_dir(config.get("save_dir", "checkpoints"), "pretrain")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Build dataset
        self._build_dataset(pcfg)

        # Build models (same architecture as fine-tuning)
        self._build_models()
        self._build_optimizer(pcfg)

        # Mixed precision
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        self.global_step = 0
        self.log_every = pcfg.get("log_every", 10)
        self.accumulation_steps = max(1, pcfg.get("accumulation_steps", 1))

        # Diagnostic metric config
        self.num_t_buckets = pcfg.get("num_t_buckets", 10)
        self.nan_skip_count = 0

    def _build_dataset(self, pcfg):
        data_root = pcfg["data_root"]
        if not data_root:
            raise ValueError(
                "pretrain.data_root must be set in config "
                "(path to Motion-X directory with pre-extracted joints_55/)"
            )
        # Resolve relative paths against project root for consistency.
        data_root_path = Path(data_root)
        if not data_root_path.is_absolute():
            data_root_path = Path(__file__).resolve().parent.parent / data_root_path
        data_root = str(data_root_path)

        train_dataset = PretrainMotionDataset(
            data_root=data_root,
            split="train",
            max_frames=pcfg.get("max_frames", 200),
        )
        val_dataset = PretrainMotionDataset(
            data_root=data_root,
            split="val",
            max_frames=pcfg.get("max_frames", 200),
        )

        batch_size = pcfg.get("batch_size", 64)
        num_workers = self.config.get("num_workers", 4)
        prefetch_factor = pcfg.get("prefetch_factor", 4)

        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size,
            shuffle=True, num_workers=num_workers,
            collate_fn=pretrain_collate_fn, pin_memory=True, drop_last=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers,
            collate_fn=pretrain_collate_fn, pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )

        print(f"Pretrain dataset: train={len(train_dataset)}, val={len(val_dataset)}")

    def _build_models(self):
        mcfg = self.config["model"]
        tcfg = mcfg["text_encoder"]
        tfcfg = mcfg["transformer"]
        gcfg = mcfg["gnn"]
        dcfg = mcfg["decoder"]

        # For pretraining, use the full text encoder (no cached embeddings)
        self.text_encoder = MorphemeTextEncoder(
            clip_model_name=tcfg["clip_model"],
            xlmr_model_name=tcfg["xlmr_model"],
            output_dim=tcfg["text_dim"],
            freeze_clip=tcfg["freeze_clip"],
            freeze_xlmr=tcfg["freeze_xlmr"],
        ).to(self.device)

        self.motion_model = MotionDiffusionTransformer(
            d_model=tfcfg["d_model"],
            nhead=tfcfg["nhead"],
            num_decoder_layers=tfcfg["num_decoder_layers"],
            dim_feedforward=tfcfg["dim_feedforward"],
            dropout=tfcfg["dropout"],
            num_joints=self.config["data"]["total_joints"],
            bone_dim=self.config["data"]["bone_repr_dim"],
            gnn_hidden=gcfg["hidden_dim"],
            gnn_layers=gcfg["num_layers"],
            text_dim=tcfg["text_dim"],
            decoder_head_dim=dcfg["head_dim"],
        ).to(self.device)

        diff_cfg = mcfg["diffusion"]
        self.diffusion = GaussianDiffusion(
            num_timesteps=diff_cfg["num_timesteps"],
            beta_schedule=diff_cfg["beta_schedule"],
            prediction_type=diff_cfg["prediction_type"],
            cfg_dropout=diff_cfg["cfg_dropout"],
            pred_x0_clamp=diff_cfg.get("pred_x0_clamp", 5.0),
            cosine_s=diff_cfg.get("cosine_s", 0.008),
        ).to(self.device)

        loss_cfg = self.config["training"]["loss"]
        self.loss_fn = PartAwareLoss(
            w_recon=loss_cfg["reconstruction"],
            w_vel=loss_cfg["velocity"],
            w_bone=loss_cfg["bone_length"],
            w_pos=loss_cfg["position"],
            hand_weight=loss_cfg.get("hand_weight", 2.0),
            face_weight=loss_cfg.get("face_weight", 1.5),
        )

        # EMA
        self.ema_decay = self.config["pretrain"].get("ema_decay", 0.9999)
        self.ema_model = copy.deepcopy(self.motion_model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False

        total_params = sum(p.numel() for p in self.motion_model.parameters())
        trainable = sum(p.numel() for p in self.motion_model.parameters() if p.requires_grad)
        print(f"Motion model: {total_params:,} params ({trainable:,} trainable)")

    def _build_optimizer(self, pcfg):
        params = list(self.motion_model.parameters()) + \
            [p for p in self.text_encoder.parameters() if p.requires_grad]

        self.optimizer = AdamW(
            params,
            lr=pcfg.get("learning_rate", 1e-4),
            weight_decay=pcfg.get("weight_decay", 1e-4),
        )
        self.num_epochs = pcfg.get("num_epochs", 500)
        self.warmup_epochs = pcfg.get("warmup_epochs", 10)
        self.grad_clip = pcfg.get("grad_clip", 1.0)
        self.lr = pcfg.get("learning_rate", 1e-4)

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs - self.warmup_epochs,
            eta_min=pcfg.get("lr_eta_min", 1e-6),
        )

    def _compute_param_norm(self):
        """L2 norm of trainable parameters across motion_model + text_encoder."""
        sq = 0.0
        for model in (self.motion_model, self.text_encoder):
            for p in model.parameters():
                if p.requires_grad:
                    sq += p.data.norm(2).item() ** 2
        return sq ** 0.5

    def _compute_grad_norm_components(self):
        """Per-component grad L2 norm (pre-clipping). Returns GPU tensors for deferred sync."""
        norms = {}
        for name, model in [("motion_model", self.motion_model),
                            ("text_encoder", self.text_encoder)]:
            sq = None
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    val = p.grad.data.pow(2).sum()
                    sq = val if sq is None else sq + val
            norms[name] = sq
        return norms

    def _compute_ema_divergence(self):
        """Relative L2 distance between live and EMA motion_model params."""
        total_diff = 0.0
        total_norm = 0.0
        for ema_p, model_p in zip(self.ema_model.parameters(),
                                  self.motion_model.parameters()):
            total_diff += (ema_p.data - model_p.data).norm(2).item() ** 2
            total_norm += model_p.data.norm(2).item() ** 2
        return (total_diff ** 0.5) / max(total_norm ** 0.5, 1e-8)

    @torch.no_grad()
    def _timestep_bucketed_val(self):
        """Compute EMA val loss bucketed by diffusion timestep.

        Diagnoses whether the model struggles at specific noise levels
        (e.g. high-t = denoising from near-pure-noise, low-t = fine detail).
        """
        self.ema_model.eval()
        self.text_encoder.eval()

        num_buckets = self.num_t_buckets
        T = self.diffusion.num_timesteps
        bucket_edges = torch.linspace(0, T, num_buckets + 1, dtype=torch.long)

        bucket_loss = [0.0] * num_buckets
        bucket_count = [0] * num_buckets

        b_idx = 0
        for batch in self.val_loader:
            motion = batch["motion"].to(self.device, non_blocking=True)
            padding_mask = batch["padding_mask"].to(self.device, non_blocking=True)
            cross_attn_mask = batch["cross_attn_mask"].to(self.device, non_blocking=True)
            joint_mask = batch["joint_mask"].to(self.device, non_blocking=True)

            morpheme_embs, sentence_emb, text_mask = self._encode_text(batch)
            cond = {
                "text_emb": morpheme_embs,
                "sentence_emb": sentence_emb,
                "cross_attn_mask": cross_attn_mask,
                "padding_mask": padding_mask,
                "text_mask": text_mask,
            }

            B = motion.shape[0]
            bk = b_idx % num_buckets
            lo, hi = int(bucket_edges[bk].item()), int(bucket_edges[bk + 1].item())
            hi = max(hi, lo + 1)
            t = torch.randint(lo, hi, (B,), device=self.device)

            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                _, loss_dict = self.diffusion.training_loss(
                    self.ema_model, motion, cond,
                    loss_fn=lambda pred, tgt, mask: self.loss_fn(pred, tgt, mask, joint_mask),
                    t_override=t,
                )

            bucket_loss[bk] += loss_dict.get("total", 0.0)
            bucket_count[bk] += 1
            b_idx += 1

        return {
            f"t_bucket_{i:02d}_[{int(bucket_edges[i])}-{int(bucket_edges[i+1])})":
                bucket_loss[i] / max(bucket_count[i], 1)
            for i in range(num_buckets) if bucket_count[i] > 0
        }

    def _warmup_lr(self, epoch):
        if epoch < self.warmup_epochs:
            lr_scale = (epoch + 1) / self.warmup_epochs
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr * lr_scale

    def _update_ema(self):
        for ema_p, model_p in zip(self.ema_model.parameters(),
                                  self.motion_model.parameters()):
            ema_p.data.mul_(self.ema_decay).add_(model_p.data, alpha=1.0 - self.ema_decay)

    def _encode_text(self, batch):
        """Encode text using the full text encoder."""
        text_tokens = batch["text_tokens"]
        full_texts = batch["full_texts"]
        morpheme_embs, sentence_emb, text_mask = self.text_encoder(
            text_tokens, full_texts, self.device
        )
        return morpheme_embs, sentence_emb, text_mask

    def train_epoch(self, epoch):
        self.motion_model.train()
        self.text_encoder.train()

        epoch_losses = {}
        num_batches = 0
        num_samples = 0
        micro_step = 0
        grad_norm_accum = {"motion_model": None, "text_encoder": None}
        clipped_grad_sq_sum = None
        num_optim_steps = 0
        nan_count = 0
        self.optimizer.zero_grad(set_to_none=True)

        for batch in self.train_loader:
            motion = batch["motion"].to(self.device, non_blocking=True)
            padding_mask = batch["padding_mask"].to(self.device, non_blocking=True)
            cross_attn_mask = batch["cross_attn_mask"].to(self.device, non_blocking=True)
            joint_mask = batch["joint_mask"].to(self.device, non_blocking=True)

            morpheme_embs, sentence_emb, text_mask = self._encode_text(batch)

            cond = {
                "text_emb": morpheme_embs,
                "sentence_emb": sentence_emb,
                "cross_attn_mask": cross_attn_mask,
                "padding_mask": padding_mask,
                "text_mask": text_mask,
            }

            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                loss, loss_dict = self.diffusion.training_loss(
                    self.motion_model, motion, cond,
                    loss_fn=lambda pred, tgt, mask: self.loss_fn(pred, tgt, mask, joint_mask),
                )
                loss = loss / self.accumulation_steps

            # NaN/Inf guard — skip this micro-step if loss is corrupt
            if not torch.isfinite(loss):
                nan_count += 1
                self.optimizer.zero_grad(set_to_none=True)
                micro_step = 0  # reset accumulation
                continue

            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            micro_step += 1
            is_step = (micro_step % self.accumulation_steps == 0)

            if is_step:
                grad_norm_clipped = None
                if self.use_amp:
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        for k, v in self._compute_grad_norm_components().items():
                            if v is None:
                                continue
                            grad_norm_accum[k] = v if grad_norm_accum[k] is None else grad_norm_accum[k] + v
                        grad_norm_clipped = nn.utils.clip_grad_norm_(
                            self.motion_model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip > 0:
                        for k, v in self._compute_grad_norm_components().items():
                            if v is None:
                                continue
                            grad_norm_accum[k] = v if grad_norm_accum[k] is None else grad_norm_accum[k] + v
                        grad_norm_clipped = nn.utils.clip_grad_norm_(
                            self.motion_model.parameters(), self.grad_clip)
                    self.optimizer.step()

                if grad_norm_clipped is not None:
                    gn_sq = grad_norm_clipped.detach() ** 2
                    clipped_grad_sq_sum = gn_sq if clipped_grad_sq_sum is None else clipped_grad_sq_sum + gn_sq
                    num_optim_steps += 1

                self.optimizer.zero_grad(set_to_none=True)
                self._update_ema()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0) + v
            num_batches += 1
            num_samples += motion.shape[0]

            if self.logger and self.global_step % self.log_every == 0:
                for k, v in loss_dict.items():
                    self.logger.report_scalar(
                        "pretrain_step", k, v, iteration=self.global_step)
                self.logger.report_scalar(
                    "pretrain_step", "lr",
                    self.optimizer.param_groups[0]["lr"],
                    iteration=self.global_step)
                self.logger.report_scalar(
                    "pretrain_step", "epoch", epoch, iteration=self.global_step)
            self.global_step += 1

        for k in epoch_losses:
            epoch_losses[k] /= max(num_batches, 1)

        denom = max(num_optim_steps, 1)
        grad_norms_final = {}
        for k, sq_sum in grad_norm_accum.items():
            grad_norms_final[k] = (sq_sum / denom).sqrt().item() if sq_sum is not None else 0.0
        if clipped_grad_sq_sum is not None:
            epoch_losses["grad_norm_clipped_total"] = (clipped_grad_sq_sum / denom).sqrt().item()

        epoch_losses["_grad_norms"] = grad_norms_final
        epoch_losses["_num_samples"] = num_samples
        epoch_losses["_nan_count"] = nan_count
        self.nan_skip_count += nan_count
        return epoch_losses

    @torch.no_grad()
    def validate(self):
        self.ema_model.eval()
        self.text_encoder.eval()

        val_losses = {}
        num_batches = 0

        for batch in self.val_loader:
            motion = batch["motion"].to(self.device, non_blocking=True)
            padding_mask = batch["padding_mask"].to(self.device, non_blocking=True)
            cross_attn_mask = batch["cross_attn_mask"].to(self.device, non_blocking=True)
            joint_mask = batch["joint_mask"].to(self.device, non_blocking=True)

            morpheme_embs, sentence_emb, text_mask = self._encode_text(batch)

            cond = {
                "text_emb": morpheme_embs,
                "sentence_emb": sentence_emb,
                "cross_attn_mask": cross_attn_mask,
                "padding_mask": padding_mask,
                "text_mask": text_mask,
            }

            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                loss, loss_dict = self.diffusion.training_loss(
                    self.ema_model, motion, cond,
                    loss_fn=lambda pred, tgt, mask: self.loss_fn(pred, tgt, mask, joint_mask),
                )

            for k, v in loss_dict.items():
                val_losses[k] = val_losses.get(k, 0) + v
            num_batches += 1

        for k in val_losses:
            val_losses[k] /= max(num_batches, 1)
        return val_losses

    def train(self):
        best_val_loss = float("inf")
        train_start_time = time.time()

        print(f"[Pretrain] Starting training for {self.num_epochs} epochs")

        for epoch in range(self.num_epochs):
            self._warmup_lr(epoch)
            epoch_start = time.time()

            train_losses = self.train_epoch(epoch)
            grad_norms = train_losses.pop("_grad_norms", {})
            num_samples = train_losses.pop("_num_samples", 0)
            nan_count = train_losses.pop("_nan_count", 0)

            val_losses = self.validate()
            t_bucket_losses = self._timestep_bucketed_val()
            epoch_time = time.time() - epoch_start

            if epoch >= self.warmup_epochs:
                self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            train_total = train_losses.get("total", 0)
            val_total = val_losses.get("total", float("inf"))
            print(
                f"[Pretrain] Epoch {epoch + 1}/{self.num_epochs} | "
                f"lr={lr:.2e} | train_loss={train_total:.4f} | val_loss={val_total:.4f} | "
                f"time={epoch_time:.1f}s"
            )

            if self.logger:
                self.logger.report_scalar("lr", "learning_rate", lr, iteration=epoch)
                for k, v in train_losses.items():
                    self.logger.report_scalar("pretrain_train", k, v, iteration=epoch)
                for k, v in val_losses.items():
                    self.logger.report_scalar("pretrain_val", k, v, iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_gap", "train_val_total",
                    train_total - val_total, iteration=epoch)

                for component, norm_val in grad_norms.items():
                    self.logger.report_scalar(
                        "pretrain_grad_norm", component, norm_val, iteration=epoch)
                if "grad_norm_clipped_total" in train_losses:
                    self.logger.report_scalar(
                        "pretrain_grad_norm", "clipped_total",
                        train_losses["grad_norm_clipped_total"], iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_param_norm", "total",
                    self._compute_param_norm(), iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_ema", "divergence",
                    self._compute_ema_divergence(), iteration=epoch)

                for bucket_name, bucket_val in t_bucket_losses.items():
                    self.logger.report_scalar(
                        "pretrain_val_t_bucket", bucket_name, bucket_val, iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_throughput", "samples_per_sec",
                    num_samples / max(epoch_time, 1e-6), iteration=epoch)
                self.logger.report_scalar(
                    "pretrain_time", "epoch_seconds", epoch_time, iteration=epoch)

                if self.scaler is not None:
                    self.logger.report_scalar(
                        "pretrain_amp", "scaler_scale",
                        self.scaler.get_scale(), iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_stability", "nan_batches_epoch", nan_count, iteration=epoch)
                self.logger.report_scalar(
                    "pretrain_stability", "nan_batches_cumulative",
                    self.nan_skip_count, iteration=epoch)

                self.logger.report_scalar(
                    "pretrain_best", "val_loss",
                    min(best_val_loss, val_total), iteration=epoch)
                elapsed = time.time() - train_start_time
                self.logger.report_scalar(
                    "pretrain_time", "elapsed_minutes", elapsed / 60, iteration=epoch)
                if epoch > 0:
                    eta = (elapsed / (epoch + 1)) * (self.num_epochs - epoch - 1) / 60
                    self.logger.report_scalar(
                        "pretrain_time", "eta_minutes", eta, iteration=epoch)

            if val_total < best_val_loss:
                best_val_loss = val_total
                self._save_checkpoint(epoch, {"val_loss": val_total})
                print(f"  -> Best model saved (val_loss={val_total:.4f})")

            if (epoch + 1) % 50 == 0:
                self._save_checkpoint(epoch, {"val_loss": val_total})

        self._save_checkpoint(self.num_epochs - 1, {"val_loss": val_total})
        print(f"Pretraining complete. Best val_loss: {best_val_loss:.4f}")
        print(f"Checkpoints saved to {self.save_dir}")

    def _save_checkpoint(self, epoch, metrics):
        path = self.save_dir / format_ckpt_name(epoch, self.global_step, metrics)
        torch.save({
            "epoch": epoch,
            "global_step": self.global_step,
            "motion_model": self.motion_model.state_dict(),
            "ema_model": self.ema_model.state_dict(),
            "text_encoder": self.text_encoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "config": self.config,
            "use_cached_text": False,
            "stage": "pretrain",
        }, path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.motion_model.load_state_dict(ckpt["motion_model"], strict=False)
        self.ema_model.load_state_dict(ckpt["ema_model"], strict=False)
        self.text_encoder.load_state_dict(ckpt["text_encoder"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt["scaler"] and self.scaler:
            self.scaler.load_state_dict(ckpt["scaler"])
        print(f"Loaded pretrain checkpoint from {path} (epoch {ckpt['epoch'] + 1})")


def main():
    # Load ClearML credentials from .env (located at project root for this codebase).
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path)

    parser = argparse.ArgumentParser(
        description="Pretrain 3D Sign Language Motion Diffusion on Motion-X")
    parser.add_argument("--config", type=str,
                        default=str(Path(__file__).parent.parent / "configs" / "default.yaml"))
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint to resume from")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--pretrain_data", type=str, default=None,
                        help="Path to Motion-X root (overrides config pretrain.data_root)")
    args = parser.parse_args()

    # Initialize ClearML task
    task = Task.init(
        project_name="sign-language-motion-generation",
        task_name="train_pretrain",
        reuse_last_task_id=False,
        auto_connect_frameworks={"pytorch": False},
    )

    config = load_config(args.config)
    config["_config_path"] = args.config
    if args.save_dir:
        config["save_dir"] = args.save_dir

    # Joint-count invariant (single source of truth lives under model.decoder.*).
    _dec = config["model"]["decoder"]
    _expected_total = (
        _dec["upper_body_joints"] + _dec["left_hand_joints"]
        + _dec["right_hand_joints"] + _dec["face_joints"]
    )
    assert config["data"]["total_joints"] == _expected_total, (
        f"data.total_joints ({config['data']['total_joints']}) != "
        f"sum(model.decoder.*) ({_expected_total}). Update yaml so they match."
    )

    if args.pretrain_data:
        config["pretrain"]["data_root"] = args.pretrain_data
    if not config["pretrain"].get("data_root"):
        print(
            "Error: pretrain.data_root must be set in config or via --pretrain_data "
            "(path to Motion-X directory)"
        )
        return

    trainer = PretrainTrainer(config)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
