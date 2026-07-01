"""
fusion.py
CLS-token cross-modal attention fusion.
average_attn_weights=False — required for per-head explainability.
"""

import torch
import torch.nn as nn


class CrossModalFusion(nn.Module):
    """
    Fuses 5 modality embeddings via CLS-token self-attention.

    Input:  list of 5 tensors, each [B, 128]
    Output: [B, 128] fused embedding
            attn_weights [B, 4, 6, 6] — per-head attention matrix

    Token layout (after prepending CLS):
      Index 0: CLS token
      Index 1: RNA
      Index 2: miRNA
      Index 3: Methylation
      Index 4: Mutation
      Index 5: Clinical

    For explainability:
      attn_weights[:, :, 0, 1:]  →  [B, 4_heads, 5_modalities]
      = CLS→modality attention per head per sample
    """

    def __init__(
        self,
        embed_dim:   int = 128,
        num_heads:   int = 4,
        attn_dropout: float = 0.1,
        n_modalities: int = 5,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.embed_dim    = embed_dim
        self.n_modalities = n_modalities

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Multi-head self-attention
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, modality_embeddings: list):
        """
        modality_embeddings: list of n_modalities tensors, each [B, embed_dim]
        Returns:
            fused:        [B, embed_dim]
            attn_weights: [B, num_heads, n_tokens, n_tokens]
                          where n_tokens = n_modalities + 1 (CLS)
        """
        assert len(modality_embeddings) == self.n_modalities, \
            f"Expected {self.n_modalities} modalities, " \
            f"got {len(modality_embeddings)}"

        B = modality_embeddings[0].shape[0]

        # Stack modalities: [B, n_modalities, embed_dim]
        modalities = torch.stack(modality_embeddings, dim=1)

        # Prepend CLS token: [B, 1+n_modalities, embed_dim]
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, modalities], dim=1)

        # Self-attention
        # average_attn_weights=False → returns [B, num_heads, seq, seq]
        # CRITICAL: do not average across heads — needed for per-head explainability
        attn_out, attn_weights = self.attn(
            tokens, tokens, tokens,
            need_weights=True,
            average_attn_weights=False,
        )

        # Residual + norm on full sequence
        tokens = self.norm(tokens + attn_out)

        # Extract CLS output
        fused = tokens[:, 0, :]   # [B, embed_dim]

        return fused, attn_weights


def modality_dropout(
    embeddings: list,
    p: float = 0.15,
    training: bool = True,
) -> list:
    """
    Randomly zeros modality embeddings per sample during training.
    Guarantee: at least one modality survives per sample.

    Args:
        embeddings: list of n tensors, each [B, D]
        p:          probability of dropping each modality per sample
        training:   only applies during training

    Returns:
        embeddings with some entries zeroed (in-place on clones)
    """
    if not training:
        return embeddings

    B = embeddings[0].shape[0]
    n = len(embeddings)

    for s in range(B):
        mask = torch.rand(n) < p          # True = drop this modality

        # Guarantee: at least one modality survives
        if mask.all():
            survivor = torch.randint(n, (1,)).item()
            mask[survivor] = False

        for i, drop in enumerate(mask):
            if drop:
                embeddings[i] = embeddings[i].clone()
                embeddings[i][s] = 0.0

    return embeddings
