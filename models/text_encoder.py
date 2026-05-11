"""
Text Encoder: CLIP + XLM-RoBERTa dual encoder for Korean sign language text.

- CLIP: zero-shot generalization, synonym robustness
- XLM-R: multilingual (Korean) contextual embeddings
- Both frozen/partially-frozen to prevent overfitting on ~4000 samples
"""

import torch
import torch.nn as nn
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
    XLMRobertaModel,
    XLMRobertaTokenizer,
)


class DualTextEncoder(nn.Module):
    """Dual text encoder combining CLIP and XLM-RoBERTa.

    Produces per-token embeddings (for cross-attention) and
    a sentence-level embedding (for global conditioning).
    """

    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32",
                 xlmr_model_name: str = "xlm-roberta-base",
                 output_dim: int = 512,
                 freeze_clip: bool = True,
                 freeze_xlmr: bool = False):
        super().__init__()

        # CLIP text encoder
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
        self.clip_model = CLIPTextModel.from_pretrained(clip_model_name)
        clip_dim = self.clip_model.config.hidden_size  # 512

        if freeze_clip:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        # XLM-RoBERTa
        self.xlmr_tokenizer = XLMRobertaTokenizer.from_pretrained(xlmr_model_name)
        self.xlmr_model = XLMRobertaModel.from_pretrained(xlmr_model_name)
        xlmr_dim = self.xlmr_model.config.hidden_size  # 768

        if freeze_xlmr:
            for param in self.xlmr_model.parameters():
                param.requires_grad = False
        else:
            self.xlmr_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.xlmr_model.enable_input_require_grads()

        # Projection layers
        self.clip_proj = nn.Linear(clip_dim, output_dim)
        self.xlmr_proj = nn.Linear(xlmr_dim, output_dim)

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

        # Sentence-level projection
        self.sentence_proj = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

        self.output_dim = output_dim

    def forward(self, texts: list[str], device: torch.device | None = None):
        """
        Args:
            texts: list of text strings (full sentences)
            device: target device

        Returns:
            token_emb: [B, max_tokens, output_dim] — per-token embeddings
            sentence_emb: [B, output_dim] — sentence-level embedding
            token_mask: [B, max_tokens] — attention mask for tokens
        """
        if device is None:
            device = next(self.parameters()).device

        # CLIP encoding
        clip_inputs = self.clip_tokenizer(
            texts, padding=True, truncation=True, max_length=77,
            return_tensors="pt"
        ).to(device)
        clip_out = self.clip_model(**clip_inputs)
        clip_hidden = clip_out.last_hidden_state  # [B, seq_len_clip, clip_dim]
        clip_pooled = clip_out.pooler_output       # [B, clip_dim]

        # XLM-R encoding
        xlmr_inputs = self.xlmr_tokenizer(
            texts, padding=True, truncation=True, max_length=128,
            return_tensors="pt"
        ).to(device)
        xlmr_out = self.xlmr_model(**xlmr_inputs)
        xlmr_hidden = xlmr_out.last_hidden_state  # [B, seq_len_xlmr, xlmr_dim]
        xlmr_pooled = xlmr_hidden[:, 0, :]         # [CLS] token

        # Project both to same dim
        clip_proj = self.clip_proj(clip_hidden)    # [B, seq_clip, output_dim]
        xlmr_proj = self.xlmr_proj(xlmr_hidden)   # [B, seq_xlmr, output_dim]

        # For token-level: use XLM-R (better for Korean morpheme-level tokens)
        # Concatenate clip CLS as global context
        clip_global = self.clip_proj(clip_pooled).unsqueeze(1)  # [B, 1, output_dim]
        clip_expanded = clip_global.expand(-1, xlmr_proj.shape[1], -1)
        fused_tokens = self.fusion(torch.cat([xlmr_proj, clip_expanded], dim=-1))
        # [B, seq_xlmr, output_dim]

        # Sentence embedding: fuse both pooled outputs
        clip_sent = self.clip_proj(clip_pooled)     # [B, output_dim]
        xlmr_sent = self.xlmr_proj(xlmr_pooled)     # [B, output_dim]
        sentence_emb = self.sentence_proj(torch.cat([clip_sent, xlmr_sent], dim=-1))

        token_mask = xlmr_inputs["attention_mask"].float()

        return fused_tokens, sentence_emb, token_mask


class TextProjectionHead(nn.Module):
    """Lightweight projection head that operates on pre-cached CLIP/XLM-R outputs.

    Replaces MorphemeTextEncoder during training so that the large pretrained
    models (CLIP ~0.5GB, XLM-R ~1GB) don't need to reside on the GPU.
    Only the small projection layers are kept on GPU and trained.
    """

    def __init__(self, clip_dim: int = 512, xlmr_dim: int = 768,
                 output_dim: int = 512):
        super().__init__()
        self.clip_proj = nn.Linear(clip_dim, output_dim)
        self.xlmr_proj = nn.Linear(xlmr_dim, output_dim)
        # Token-level fusion (subword xlmr_hidden + broadcast CLIP pooled).
        # Mirrors DualTextEncoder.fusion so checkpoint weights transfer directly.
        self.fusion = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        # Sentence-level fusion.
        self.sentence_proj = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        self.output_dim = output_dim

    def forward(self,
                sentence_clip_pooled: torch.Tensor,
                sentence_xlmr_cls: torch.Tensor,
                morpheme_clip_pooled: torch.Tensor | None = None,
                morpheme_xlmr_cls: torch.Tensor | None = None,
                morpheme_mask: torch.Tensor | None = None,
                subword_xlmr_hidden: torch.Tensor | None = None,
                subword_clip_pooled: torch.Tensor | None = None,
                subword_mask: torch.Tensor | None = None):
        """Produce token-level embeddings for cross-attention plus a sentence embedding.

        Two modes:
        - Subword (2-B, preferred): pass ``subword_xlmr_hidden``
          [B, S_sub, xlmr_dim], ``subword_clip_pooled`` [B, S_sub, clip_dim]
          (CLIP pool of each subword's parent morpheme, already broadcast at
          cache time), and ``subword_mask`` [B, S_sub].
        - Morpheme-pooled (legacy): pass ``morpheme_clip_pooled``,
          ``morpheme_xlmr_cls``, ``morpheme_mask``. Retained for backward
          compatibility with caches that lack subword tensors.

        Returns:
            token_embs: [B, S, output_dim]
            sentence_emb: [B, output_dim]
            token_mask: [B, S]
        """
        # Sentence embedding
        clip_sent = self.clip_proj(sentence_clip_pooled)
        xlmr_sent = self.xlmr_proj(sentence_xlmr_cls)
        sentence_emb = self.sentence_proj(torch.cat([clip_sent, xlmr_sent], dim=-1))

        if subword_xlmr_hidden is not None:
            # Subword-level fusion: project each subword's XLM-R hidden and
            # its parent morpheme's CLIP pool, then fuse.
            B, S, _ = subword_xlmr_hidden.shape
            xlmr_tok = self.xlmr_proj(subword_xlmr_hidden)       # [B, S, D]
            clip_tok = self.clip_proj(subword_clip_pooled)        # [B, S, D]
            token_embs = self.fusion(torch.cat([xlmr_tok, clip_tok], dim=-1))
            token_mask = subword_mask if subword_mask is not None else \
                torch.ones(B, S, device=token_embs.device)
            return token_embs, sentence_emb, token_mask

        # Legacy morpheme-pooled path
        B, M, _ = morpheme_clip_pooled.shape
        clip_morph = self.clip_proj(morpheme_clip_pooled.view(-1, morpheme_clip_pooled.shape[-1]))
        xlmr_morph = self.xlmr_proj(morpheme_xlmr_cls.view(-1, morpheme_xlmr_cls.shape[-1]))
        morph_embs = self.sentence_proj(torch.cat([clip_morph, xlmr_morph], dim=-1))
        morpheme_embs = morph_embs.view(B, M, self.output_dim)

        return morpheme_embs, sentence_emb, morpheme_mask

    @classmethod
    def from_morpheme_text_encoder(cls, encoder: "MorphemeTextEncoder"):
        """Create a TextProjectionHead by extracting weights from a full MorphemeTextEncoder."""
        dual = encoder.dual_encoder
        head = cls(
            clip_dim=dual.clip_proj.in_features,
            xlmr_dim=dual.xlmr_proj.in_features,
            output_dim=dual.output_dim,
        )
        head.clip_proj.load_state_dict(dual.clip_proj.state_dict())
        head.xlmr_proj.load_state_dict(dual.xlmr_proj.state_dict())
        head.sentence_proj.load_state_dict(dual.sentence_proj.state_dict())
        # fusion is used for subword-level token embeddings (2-B). Transfer
        # from DualTextEncoder.fusion (token-level fusion MLP).
        head.fusion.load_state_dict(dual.fusion.state_dict())
        return head

    @classmethod
    def from_checkpoint(cls, state_dict: dict, clip_dim: int = 512,
                        xlmr_dim: int = 768, output_dim: int = 512):
        """Load from a full MorphemeTextEncoder checkpoint, extracting only projection weights."""
        head = cls(clip_dim, xlmr_dim, output_dim)
        # Map from MorphemeTextEncoder keys to TextProjectionHead keys
        mapping = {
            "dual_encoder.clip_proj.weight": "clip_proj.weight",
            "dual_encoder.clip_proj.bias": "clip_proj.bias",
            "dual_encoder.xlmr_proj.weight": "xlmr_proj.weight",
            "dual_encoder.xlmr_proj.bias": "xlmr_proj.bias",
        }
        # sentence_proj is a Sequential with sub-modules
        for key in state_dict:
            if key.startswith("dual_encoder.sentence_proj."):
                new_key = key.replace("dual_encoder.sentence_proj.", "sentence_proj.")
                mapping[key] = new_key

        new_state = {}
        for old_key, new_key in mapping.items():
            if old_key in state_dict:
                new_state[new_key] = state_dict[old_key]

        head.load_state_dict(new_state)
        return head


class MorphemeTextEncoder(nn.Module):
    """Encode individual morpheme tokens for span-based cross-attention.

    Instead of encoding the full sentence, this encodes each morpheme
    separately and produces one embedding per morpheme segment.
    """

    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32",
                 xlmr_model_name: str = "xlm-roberta-base",
                 output_dim: int = 512,
                 freeze_clip: bool = True,
                 freeze_xlmr: bool = False):
        super().__init__()
        self.dual_encoder = DualTextEncoder(
            clip_model_name, xlmr_model_name, output_dim,
            freeze_clip, freeze_xlmr
        )
        self.output_dim = output_dim

    def forward(self, morpheme_lists: list[list[str]],
                full_texts: list[str],
                device: torch.device | None = None):
        """
        Args:
            morpheme_lists: list of morpheme token lists per sample.
                e.g. [["왼쪽", "사과", "먹다"], ["오른쪽", "물"]]
            full_texts: full sentence for each sample (for sentence embedding)
            device: target device

        Returns:
            morpheme_embs: [B, max_morphemes, output_dim]
            sentence_emb: [B, output_dim]
            morpheme_mask: [B, max_morphemes] — 1=valid, 0=pad
        """
        if device is None:
            device = next(self.parameters()).device

        B = len(morpheme_lists)
        max_morphemes = max(len(m) for m in morpheme_lists)

        # Get sentence embeddings
        _, sentence_emb, _ = self.dual_encoder(full_texts, device)

        # Encode each morpheme individually
        all_morphemes = []
        morph_to_sample = []
        morph_indices = []
        for b, morphemes in enumerate(morpheme_lists):
            for mi, morph in enumerate(morphemes):
                all_morphemes.append(morph)
                morph_to_sample.append(b)
                morph_indices.append(mi)

        if not all_morphemes:
            morpheme_embs = torch.zeros(B, 1, self.output_dim, device=device)
            morpheme_mask = torch.ones(B, 1, device=device)
            return morpheme_embs, sentence_emb, morpheme_mask

        # Batch encode all morphemes
        _, morph_sent_embs, _ = self.dual_encoder(all_morphemes, device)
        # morph_sent_embs: [total_morphemes, output_dim]

        # Scatter into [B, max_morphemes, output_dim]
        morpheme_embs = torch.zeros(B, max_morphemes, self.output_dim, device=device)
        morpheme_mask = torch.zeros(B, max_morphemes, device=device)

        for k, (b, mi) in enumerate(zip(morph_to_sample, morph_indices)):
            morpheme_embs[b, mi] = morph_sent_embs[k]
            morpheme_mask[b, mi] = 1.0

        return morpheme_embs, sentence_emb, morpheme_mask
