"""
omicsfusion.py
Full OmicsFusion-BRCA model.
Integrates RNA GATv2 + miRNA GATv2 + Meth MLP + Mut MLP + Clin MLP
via CLS-token cross-modal attention fusion.
"""

import torch
import torch.nn as nn
from models.gat_encoder  import RNAGATEncoder, MiRNAGATEncoder
from models.mlp_encoder  import MethylationEncoder, MutationEncoder, ClinicalEncoder
from models.fusion       import CrossModalFusion, modality_dropout


class OmicsFusionBRCA(nn.Module):
    """
    Full multimodal GNN for breast cancer subtype classification.

    Forward pass inputs:
        rna_x, rna_ei, rna_ew, rna_batch   — RNA graph
        mir_x, mir_ei, mir_ew, mir_batch    — miRNA graph
        meth_x                               — [B, 1000] methylation
        mut_x                                — [B, 119]  mutations
        clin_x                               — [B, ~18]  clinical

    Returns:
        logits:       [B, 5]
        attn_weights: [B, 4, 6, 6]  (for explainability)
    """

    def __init__(
        self,
        clin_in_dim:      int   = 18,
        embed_dim:        int   = 128,
        n_classes:        int   = 5,
        dropout_cls:      float = 0.4,
        modal_dropout_p:  float = 0.15,
        # RNA encoder
        rna_in_dim:       int   = 54,
        rna_hidden:       int   = 64,
        rna_heads:        list  = [4, 4, 2],
        rna_dropout:      float = 0.4,
        # miRNA encoder
        mir_in_dim:       int   = 25,
        mir_hidden:       int   = 32,
        mir_heads:        list  = [4, 2],
        mir_dropout:      float = 0.4,
        # Fusion
        n_attn_heads:     int   = 4,
        attn_dropout:     float = 0.1,
    ):
        super().__init__()

        self.modal_dropout_p = modal_dropout_p

        # ── Encoders ───────────────────────────────────────────────
        self.rna_encoder  = RNAGATEncoder(
            in_dim=rna_in_dim, hidden=rna_hidden,
            out_dim=embed_dim, heads=rna_heads, dropout=rna_dropout
        )
        self.mir_encoder  = MiRNAGATEncoder(
            in_dim=mir_in_dim, hidden=mir_hidden,
            out_dim=embed_dim, heads=mir_heads, dropout=mir_dropout
        )
        self.meth_encoder = MethylationEncoder(in_dim=1000)
        self.mut_encoder  = MutationEncoder(in_dim=119)
        self.clin_encoder = ClinicalEncoder(in_dim=clin_in_dim)

        # ── Fusion ─────────────────────────────────────────────────
        self.fusion = CrossModalFusion(
            embed_dim=embed_dim,
            num_heads=n_attn_heads,
            attn_dropout=attn_dropout,
            n_modalities=5,
        )

        # ── Classifier ─────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_cls),
            nn.Linear(64, n_classes),
        )

    def forward(
        self,
        # RNA graph
        rna_x,   rna_ei,   rna_ew,   rna_batch,
        # miRNA graph
        mir_x,   mir_ei,   mir_ew,   mir_batch,
        # Tabular
        meth_x, mut_x, clin_x,
        training: bool = None,
    ):
        if training is None:
            training = self.training

        # ── Encode each modality ───────────────────────────────────
        h_rna  = self.rna_encoder(rna_x,  rna_ei,  rna_ew,  rna_batch)
        h_mir  = self.mir_encoder(mir_x,  mir_ei,  mir_ew,  mir_batch)
        h_meth = self.meth_encoder(meth_x)
        h_mut  = self.mut_encoder(mut_x)
        h_clin = self.clin_encoder(clin_x)

        # ── Modality dropout (training only) ───────────────────────
        embeddings = modality_dropout(
            [h_rna, h_mir, h_meth, h_mut, h_clin],
            p=self.modal_dropout_p,
            training=training,
        )

        # ── Cross-modal fusion ─────────────────────────────────────
        fused, attn_weights = self.fusion(embeddings)

        # ── Classification ─────────────────────────────────────────
        logits = self.classifier(fused)

        return logits, attn_weights

    def get_modality_importance(self, attn_weights):
        """
        Extract per-sample modality importance from CLS attention.
        attn_weights: [B, 4, 6, 6]
        Returns:      [B, 5] — mean across heads, CLS→modality attention
        Modality order: RNA, miRNA, Methylation, Mutation, Clinical
        """
        # CLS is token 0; modalities are tokens 1-5
        cls_to_mod = attn_weights[:, :, 0, 1:]   # [B, 4, 5]
        return cls_to_mod.mean(dim=1)             # [B, 5]

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                        if p.requires_grad)
        print(f"Total parameters:     {total:,}")
        print(f"Trainable parameters: {trainable:,}")
        return total, trainable
