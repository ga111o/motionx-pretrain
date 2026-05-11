"""
Multi-Head Graph-Conditioned Transformer Diffusion Model.

Core architecture combining:
- Skeletal GNN for spatial modeling
- Transformer encoder-decoder for temporal modeling
- Span-based cross-attention masking for text-frame alignment
- Multi-Head Decoding for body part specialization
- x0 direct prediction with timestep conditioning
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .graph_attention import SkeletalGNN, SpatioTemporalGraphAttention
from utils.skeleton import NUM_TOTAL_JOINTS, PART_SLICES


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding for diffusion."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [B] integer timesteps
        Returns:
            [B, dim] embeddings
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class MotionTransformerDecoderLayer(nn.Module):
    """Custom Transformer decoder layer with graph-conditioned self-attention
    and span-based cross-attention masking."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1, gnn_dim: int = 256):
        super().__init__()

        # Graph-conditioned self-attention
        self.self_attn = SpatioTemporalGraphAttention(
            d_model, nhead, gnn_dim=gnn_dim, dropout=dropout
        )

        # Cross-attention to text
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                gnn_features: torch.Tensor,
                cross_attn_mask: torch.Tensor | None = None,
                key_padding_mask: torch.Tensor | None = None,
                memory_key_padding_mask: torch.Tensor | None = None,
                cross_attn_gate: torch.Tensor | None = None):
        """
        Args:
            x: [B, T*J, D] motion sequence
            memory: [B, S, D] text encoder output
            gnn_features: [B, T, J, gnn_dim] graph features
            cross_attn_mask: [B*nhead, T*J, S] span-based mask
            key_padding_mask: [B, T*J] self-attention padding mask
            memory_key_padding_mask: [B, S] text padding mask
            cross_attn_gate: [B, T*J, 1] per-row gate. 0 = frame has no
                morpheme coverage (or is padded) → its cross-attn output
                is zeroed so it contributes nothing to the residual.
        """
        # 1. Graph-conditioned self-attention
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, gnn_features, key_padding_mask) + residual

        # 2. Cross-attention to text (with span-based masking)
        residual = x
        x = self.norm2(x)
        x, _ = self.cross_attn(
            x, memory, memory,
            attn_mask=cross_attn_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        if cross_attn_gate is not None:
            x = x * cross_attn_gate
        x = self.dropout(x) + residual

        # 3. Feed-forward
        residual = x
        x = self.norm3(x)
        x = self.ff(x) + residual

        return x


class MultiHeadDecoder(nn.Module):
    """Body-part-specific decoding heads (SOKE-style).

    Separate heads for upper body, left hand, right hand, and face
    to prevent fine-grained finger motion from being diluted by
    large upper body movements.
    """

    def __init__(self, d_model: int, bone_dim: int = 4, head_dim: int = 256):
        super().__init__()

        self.heads = nn.ModuleDict()
        for part_name, (start, end) in PART_SLICES.items():
            num_joints = end - start
            self.heads[part_name] = nn.Sequential(
                nn.Linear(d_model, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, num_joints * bone_dim),
            )

        self.part_slices = PART_SLICES
        self.bone_dim = bone_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, J, D] per-joint features (post decoder + final norm).

        Returns:
            [B, T, J, bone_dim] reconstructed motion.

        Per body part the corresponding joint slice is selected from J, mean-pooled
        along the part's joint axis, and fed to that part's head. This keeps
        fine-grained hand/face signals from being washed out by an all-joint pool.
        """
        B, T, J, D = x.shape
        total_joints = sum(e - s for s, e in self.part_slices.values())
        output = torch.zeros(B, T, total_joints, self.bone_dim, device=x.device, dtype=x.dtype)

        for part_name, (start, end) in self.part_slices.items():
            num_joints = end - start
            part_feat = x[:, :, start:end, :].mean(dim=2)  # [B, T, D]
            part_out = self.heads[part_name](part_feat)  # [B, T, num_joints * bone_dim]
            part_out = part_out.view(B, T, num_joints, self.bone_dim)
            output[:, :, start:end, :] = part_out

        return output


class MotionDiffusionTransformer(nn.Module):
    """Full Multi-Head Graph-Conditioned Transformer Diffusion model.

    Architecture:
    1. Input projection: [B, T, J, 4] → [B, T*J, D]
    2. Skeletal GNN: spatial feature extraction
    3. Timestep + text conditioning injection
    4. Transformer decoder layers with graph self-attention + span cross-attention
    5. Multi-head decoding: per-body-part output heads
    """

    def __init__(self, d_model: int = 512, nhead: int = 8,
                 num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 num_joints: int = NUM_TOTAL_JOINTS,
                 bone_dim: int = 4,
                 gnn_hidden: int = 256,
                 gnn_layers: int = 2,
                 text_dim: int = 512,
                 decoder_head_dim: int = 256):
        super().__init__()

        self.d_model = d_model
        self.num_joints = num_joints
        self.bone_dim = bone_dim
        self.nhead = nhead

        # Input projection: per-joint features to d_model
        self.input_proj = nn.Linear(bone_dim, d_model)

        # Joint embedding (learnable per-joint identity)
        self.joint_embed = nn.Embedding(num_joints, d_model)

        # Positional encoding for time dimension
        self.time_pos_enc = nn.Embedding(512, d_model)  # max 512 frames

        # Timestep embedding
        self.timestep_embed = SinusoidalTimestepEmbedding(d_model)

        # Sentence-level conditioning projection
        self.sentence_cond_proj = nn.Sequential(
            nn.Linear(text_dim, d_model),
            nn.GELU(),
        )

        # Skeletal GNN
        self.gnn = SkeletalGNN(
            input_dim=d_model,
            hidden_dim=gnn_hidden,
            num_layers=gnn_layers,
            num_joints=num_joints,
        )

        # Transformer decoder layers
        self.decoder_layers = nn.ModuleList([
            MotionTransformerDecoderLayer(
                d_model, nhead, dim_feedforward, dropout, gnn_hidden
            )
            for _ in range(num_decoder_layers)
        ])

        # Final LayerNorm
        self.final_norm = nn.LayerNorm(d_model)

        # Learnable null conditioning (replaces zero-vector multiplication for CFG).
        # Shape [1, 1, text_dim] so it broadcasts across (B, S) for arbitrary S —
        # both morpheme-level and subword-level memory tensors are supported.
        self.null_text_token = nn.Parameter(torch.zeros(1, 1, text_dim))
        self.null_sent_emb = nn.Parameter(torch.zeros(1, text_dim))
        nn.init.normal_(self.null_text_token, std=0.02)
        nn.init.normal_(self.null_sent_emb, std=0.02)

        # Multi-Head Decoder (per-joint routing via PART_SLICES)
        self.multi_head_decoder = MultiHeadDecoder(
            d_model, bone_dim, decoder_head_dim
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                text_emb: torch.Tensor,
                sentence_emb: torch.Tensor,
                cross_attn_mask: torch.Tensor | None = None,
                padding_mask: torch.Tensor | None = None,
                text_mask: torch.Tensor | None = None,
                cfg_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x_t: [B, T, J, 4] noisy motion at timestep t
            t: [B] diffusion timesteps
            text_emb: [B, S, text_dim] per-morpheme text embeddings
            sentence_emb: [B, text_dim] sentence embedding
            cross_attn_mask: [B, T, S] span-based attention mask
            padding_mask: [B, T] frame padding mask (1=valid)
            text_mask: [B, S] text token mask (1=valid)
            cfg_mask: [B] CFG conditioning mask (1=use cond, 0=drop)

        Returns:
            pred_x0: [B, T, J, 4] predicted clean motion
        """
        B, T, J, D_in = x_t.shape

        # Input projection
        h = self.input_proj(x_t)  # [B, T, J, d_model]

        # Add joint identity embeddings
        joint_ids = torch.arange(J, device=x_t.device)
        h = h + self.joint_embed(joint_ids).unsqueeze(0).unsqueeze(0)

        # Add temporal positional encoding
        time_ids = torch.arange(T, device=x_t.device).clamp(max=511)
        h = h + self.time_pos_enc(time_ids).unsqueeze(0).unsqueeze(2)

        # Timestep conditioning
        t_emb = self.timestep_embed(t)  # [B, d_model]
        h = h + t_emb.unsqueeze(1).unsqueeze(2)

        # CFG: replace dropped samples' conditioning with *learnable* null
        # embeddings (not zero vectors) so the unconditional branch has a
        # well-defined prior rather than the origin of feature space.
        if cfg_mask is not None:
            c_s = cfg_mask.view(B, 1)  # for [B, text_dim]
            sentence_emb = sentence_emb * c_s + self.null_sent_emb.expand_as(sentence_emb) * (1.0 - c_s)
            c_t = cfg_mask.view(B, 1, 1)  # for [B, S, text_dim]
            text_emb = text_emb * c_t + self.null_text_token.expand_as(text_emb) * (1.0 - c_t)

        # Sentence-level conditioning (global)
        sent_cond = self.sentence_cond_proj(sentence_emb)  # [B, d_model]
        h = h + sent_cond.unsqueeze(1).unsqueeze(2)

        # GNN features
        gnn_features = self.gnn(h)  # [B, T, J, gnn_hidden]

        # Flatten spatial-temporal: [B, T*J, d_model]
        h_flat = h.view(B, T * J, self.d_model)

        # Build key_padding_mask for self-attention [B, T*J]
        if padding_mask is not None:
            # Expand frame mask to joints: [B, T] → [B, T*J]
            self_kp_mask = padding_mask.unsqueeze(-1).expand(B, T, J).reshape(B, T * J)
            self_kp_mask = (1.0 - self_kp_mask).bool()  # True = masked
        else:
            self_kp_mask = None

        # Build cross-attention mask for span-based masking.
        # cross_attn_mask: [B, T, S] (1=attend, 0=block) → bool [B*nhead, T*J, S]
        # (True = masked). Bool form matches `key_padding_mask` dtype, avoids
        # the deprecated float/bool mix in nn.MultiheadAttention, and keeps
        # memory ~4× smaller than float additive form on the materialized
        # [B*nhead, T*J, S] tensor.
        expanded_cross_mask = None
        cross_attn_gate = None
        if cross_attn_mask is not None:
            # Expand from [B, T, S] to [B, T, J, S] (same mask for all joints in a frame)
            ca_mask = cross_attn_mask.unsqueeze(2).expand(B, T, J, -1)
            ca_mask = ca_mask.reshape(B, T * J, -1)  # [B, T*J, S]
            ca_mask = ca_mask == 0  # True = masked
            # Detect all-masked rows: uncovered frames (no morpheme span) and
            # padded frames. Unmask those rows (set to False) to prevent
            # softmax NaN, then propagate a gate that zeros the cross-attn
            # contribution for those rows so they do not receive softly-
            # uniform text signal.
            all_masked = ca_mask.all(dim=-1, keepdim=True)  # [B, T*J, 1]
            ca_mask = ca_mask & ~all_masked
            cross_attn_gate = (~all_masked).float()  # [B, T*J, 1]
            # Expand for multi-head: [B, T*J, S] → [B*nhead, T*J, S]
            expanded_cross_mask = ca_mask.unsqueeze(1).expand(B, self.nhead, T * J, -1)
            expanded_cross_mask = expanded_cross_mask.reshape(B * self.nhead, T * J, -1)

        # Text memory key padding mask [B, S] — bool (True = masked) to match
        # the bool `attn_mask` above.
        mem_kp_mask = None
        if text_mask is not None:
            mem_kp_mask = (1.0 - text_mask).bool()

        # Decoder layers (with gradient checkpointing during training)
        for layer in self.decoder_layers:
            if self.training:
                h_flat = checkpoint(
                    layer,
                    h_flat, text_emb, gnn_features,
                    expanded_cross_mask,
                    self_kp_mask,
                    mem_kp_mask,
                    cross_attn_gate,
                    use_reentrant=False,
                )
            else:
                h_flat = layer(
                    h_flat, text_emb, gnn_features,
                    cross_attn_mask=expanded_cross_mask,
                    key_padding_mask=self_kp_mask,
                    memory_key_padding_mask=mem_kp_mask,
                    cross_attn_gate=cross_attn_gate,
                )

        h_flat = self.final_norm(h_flat)

        # Reshape back to [B, T, J, d_model] — per-joint features feed the
        # multi-head decoder directly so fine-grained joint signals are retained.
        h = h_flat.view(B, T, J, self.d_model)

        # Multi-head decoding: per-part joint slice → part-mean → head → [B,T,J,4]
        pred_x0 = self.multi_head_decoder(h)

        return pred_x0
