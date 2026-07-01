"""
mlp_encoder.py
MLP encoders for tabular branches: methylation, mutation, clinical.
LayerNorm throughout — NOT BatchNorm (batch_size=32 too small for stable BN).
All produce [B, 128] embeddings.
"""

import torch
import torch.nn as nn


class MethylationEncoder(nn.Module):
    """
    Input:  [B, 1000] — top-1000 M-value CpG sites
    Output: [B, 128]
    """
    def __init__(self, in_dim=1000, dropout=(0.4, 0.3)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout[0]),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout[1]),

            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)   # [B, 128]


class MutationEncoder(nn.Module):
    """
    Input:  [B, 119] — 28 COSMIC SBS + 40 pathway binary + 1 log-TMB + 50 drivers
    Output: [B, 128]
    RUNTIME CHECK: assert input.shape[1] == 119 in dataset.py __getitem__
    """
    def __init__(self, in_dim=119, dropout=0.4):
        super().__init__()
        assert in_dim == 119, \
            f"MutationEncoder expects 119-dim input (28+40+1+50), got {in_dim}"
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

    def forward(self, x):
        assert x.shape[1] == 119, \
            f"MutationEncoder: expected 119 features, got {x.shape[1]}"
        return self.net(x)   # [B, 128]


class ClinicalEncoder(nn.Module):
    """
    Input:  [B, ~18] — clinical features (NO ER/PR/HER2)
    Output: [B, 128]
    in_dim is set dynamically from preprocess_clinical.py output.
    """
    def __init__(self, in_dim=18, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)   # [B, 128]
