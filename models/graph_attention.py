"""
Graph-Conditioned Attention for skeletal structure.

Implements a GNN that models anatomical constraints between joints,
producing spatially-aware features that are combined with the
Transformer's self-attention via a spatio-temporal adjacency matrix.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.skeleton import (
    build_adjacency_matrix,
    build_temporal_adjacency,
    NUM_TOTAL_JOINTS,
)


class GraphConvLayer(nn.Module):
    """Single graph convolution layer with adjacency-weighted message passing."""

    def __init__(self, in_dim: int, out_dim: int, num_joints: int = NUM_TOTAL_JOINTS):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.b = nn.Parameter(torch.zeros(out_dim))

        # Learnable edge weights on top of the fixed adjacency
        self.edge_weight = nn.Parameter(torch.ones(num_joints, num_joints) * 0.5)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, J, D]
            adj: [J, J] adjacency matrix

        Returns:
            [B, T, J, out_dim]
        """
        # Learnable adjacency
        A = adj * torch.sigmoid(self.edge_weight)
        # Degree normalization: D^{-1/2} A D^{-1/2}
        D = A.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        D_inv_sqrt = D.pow(-0.5)
        A_norm = D_inv_sqrt * A * D_inv_sqrt.transpose(-1, -2)

        # Message passing: x' = A_norm @ x @ W + b
        # x: [B, T, J, D], A_norm: [J, J]
        h = torch.einsum("ij,btjd->btid", A_norm, x)
        h = self.W(h) + self.b
        h = self.norm(h)
        return F.gelu(h)


class SkeletalGNN(nn.Module):
    """Multi-layer GNN for skeleton graph encoding.

    Processes per-joint features through graph convolutions that respect
    the anatomical connectivity of the human skeleton.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 num_layers: int = 2, num_joints: int = NUM_TOTAL_JOINTS):
        super().__init__()

        self.num_joints = num_joints
        # Register fixed adjacency as buffer
        self.register_buffer("adj", build_adjacency_matrix(num_joints))

        layers = []
        in_d = input_dim
        for _ in range(num_layers):
            layers.append(GraphConvLayer(in_d, hidden_dim, num_joints))
            in_d = hidden_dim
        self.layers = nn.ModuleList(layers)

        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, J, D] joint features

        Returns:
            [B, T, J, hidden_dim] graph-enhanced features
        """
        h = x
        for layer in self.layers:
            h = layer(h, self.adj) + (h if h.shape[-1] == layer.W.out_features else 0)
        return h


class SpatioTemporalGraphAttention(nn.Module):
    """Factorized spatio-temporal attention for skeletal motion.

    Instead of full O((T*J)^2) attention, decomposes into:
    - Spatial attention: joints within each frame  → O(T * J^2)
    - Temporal attention: frames for each joint    → O(J * T^2)

    GNN bias is applied only to spatial attention where it captures
    anatomical joint relationships.
    """

    def __init__(self, d_model: int, nhead: int, gnn_dim: int = 256,
                 num_joints: int = NUM_TOTAL_JOINTS, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # --- Spatial attention (joints within a frame) ---
        self.sq_proj = nn.Linear(d_model, d_model)
        self.sk_proj = nn.Linear(d_model, d_model)
        self.sv_proj = nn.Linear(d_model, d_model)
        self.s_out_proj = nn.Linear(d_model, d_model)

        # --- Temporal attention (frames for a joint) ---
        self.tq_proj = nn.Linear(d_model, d_model)
        self.tk_proj = nn.Linear(d_model, d_model)
        self.tv_proj = nn.Linear(d_model, d_model)
        self.t_out_proj = nn.Linear(d_model, d_model)

        # GNN bias: project GNN features to spatial attention bias
        self.gnn_to_bias = nn.Linear(gnn_dim, nhead)
        # Temporal GNN bias: same projection signature for the temporal branch
        self.gnn_to_temporal_bias = nn.Linear(gnn_dim, nhead)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

        self.num_joints = num_joints

        # Temporal band adjacency (built lazily and cached per T on the right device)
        self.temporal_window = 1
        self._temporal_adj_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _temporal_adjacency(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, device)
        adj = self._temporal_adj_cache.get(key)
        if adj is None:
            adj = build_temporal_adjacency(T, window=self.temporal_window).to(device)
            self._temporal_adj_cache[key] = adj
        return adj

    def forward(self, x: torch.Tensor, gnn_features: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, T*J, D] flattened spatio-temporal sequence
            gnn_features: [B, T, J, gnn_dim] graph features
            key_padding_mask: [B, T*J] padding mask (True = masked)

        Returns:
            [B, T*J, D] attended features
        """
        B, L, D = x.shape
        T = gnn_features.shape[1]
        J = self.num_joints

        # Reshape to [B, T, J, D] for factorized processing
        x_4d = x.view(B, T, J, D)

        # Pre-compute frame mask for both spatial and temporal attention
        frame_mask = None
        if key_padding_mask is not None:
            frame_mask = key_padding_mask.view(B, T, J)  # [B, T, J] (True=masked)

        # ---- Spatial attention: each frame independently ----
        # [B, T, J, D] → [B*T, J, D]
        x_s = x_4d.reshape(B * T, J, D)

        sQ = self.sq_proj(x_s).view(B * T, J, self.nhead, self.head_dim).transpose(1, 2)
        sK = self.sk_proj(x_s).view(B * T, J, self.nhead, self.head_dim).transpose(1, 2)
        sV = self.sv_proj(x_s).view(B * T, J, self.nhead, self.head_dim).transpose(1, 2)
        # [B*T, nhead, J, head_dim]

        s_attn = (sQ @ sK.transpose(-2, -1)) / self.scale  # [B*T, nhead, J, J]

        # Add GNN spatial bias
        gnn_bias = self.gnn_to_bias(gnn_features)  # [B, T, J, nhead]
        gnn_bias = gnn_bias.reshape(B * T, J, self.nhead).permute(0, 2, 1)  # [B*T, nhead, J]
        spatial_bias = gnn_bias.unsqueeze(-1) + gnn_bias.unsqueeze(-2)  # [B*T, nhead, J, J]
        s_attn = s_attn + spatial_bias * 0.1

        # Spatial padding mask: if a frame is padded, mask all its joints
        if frame_mask is not None:
            # [B*T, J] → [B*T, 1, 1, J] for broadcasting
            s_pad = frame_mask.reshape(B * T, J).unsqueeze(1).unsqueeze(2)
            s_attn = s_attn.masked_fill(s_pad, float("-inf"))

        s_attn = F.softmax(s_attn, dim=-1)
        s_attn = torch.nan_to_num(s_attn, nan=0.0)
        s_attn = self.dropout(s_attn)

        s_out = (s_attn @ sV).transpose(1, 2).contiguous().view(B * T, J, D)
        s_out = self.s_out_proj(s_out).view(B, T, J, D)

        # ---- Temporal attention: each joint independently ----
        # [B, T, J, D] → [B, J, T, D] → [B*J, T, D]
        x_t = x_4d.permute(0, 2, 1, 3).reshape(B * J, T, D)

        tQ = self.tq_proj(x_t).view(B * J, T, self.nhead, self.head_dim).transpose(1, 2)
        tK = self.tk_proj(x_t).view(B * J, T, self.nhead, self.head_dim).transpose(1, 2)
        tV = self.tv_proj(x_t).view(B * J, T, self.nhead, self.head_dim).transpose(1, 2)
        # [B*J, nhead, T, head_dim]

        t_attn = (tQ @ tK.transpose(-2, -1)) / self.scale  # [B*J, nhead, T, T]

        # Temporal GNN bias (analogous to spatial branch).
        # Project GNN features to per-(frame, joint) per-head scalars, then form
        # a [B*J, nhead, T, T] additive bias masked by the temporal band adjacency
        # so neighbouring frames contribute structural signal.
        t_gnn_bias = self.gnn_to_temporal_bias(gnn_features)  # [B, T, J, nhead]
        t_gnn_bias = t_gnn_bias.permute(0, 2, 3, 1).reshape(
            B * J, self.nhead, T
        )  # [B*J, nhead, T]
        temporal_bias = t_gnn_bias.unsqueeze(-1) + t_gnn_bias.unsqueeze(-2)  # [B*J, nhead, T, T]
        temporal_adj = self._temporal_adjacency(T, x.device)  # [T, T]
        temporal_bias = temporal_bias * temporal_adj.unsqueeze(0).unsqueeze(0)
        t_attn = t_attn + temporal_bias * 0.1

        # Temporal padding mask
        if frame_mask is not None:
            # frame_mask: [B, T, J] → per-joint temporal mask [B, J, T]
            joint_mask = frame_mask.permute(0, 2, 1)  # [B, J, T]
            # [B*J, T] → [B*J, 1, 1, T]
            t_pad = joint_mask.reshape(B * J, T).unsqueeze(1).unsqueeze(2)
            t_attn = t_attn.masked_fill(t_pad, float("-inf"))

        t_attn = F.softmax(t_attn, dim=-1)
        t_attn = torch.nan_to_num(t_attn, nan=0.0)
        t_attn = self.dropout(t_attn)

        t_out = (t_attn @ tV).transpose(1, 2).contiguous().view(B * J, T, D)
        t_out = self.t_out_proj(t_out).view(B, J, T, D).permute(0, 2, 1, 3)  # [B, T, J, D]

        # Combine spatial and temporal: sum and flatten back
        out = (s_out + t_out).view(B, T * J, D)
        return out
