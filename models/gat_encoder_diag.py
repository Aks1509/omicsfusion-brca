"""
gat_encoder_diag.py
Shallow (2-layer) RNA GAT encoder for decisive go/no-go diagnostic, mirroring
MiRNAGATEncoder's structure exactly (in_dim -> hidden*heads concat -> out_dim//2
no-concat -> mean+max pool -> project). Used only by train_rna_gat_only_diag.py.

If this + LR scheduler fix doesn't meaningfully close the gap to the RNA-seq
MLP baseline (0.8248), depth/LR were not the bottleneck and gene-PPI-graph
encoding itself is the wrong architecture for this modality.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class RNAGATEncoderShallow(nn.Module):
    """
    2-layer GATv2 encoder for RNA gene co-expression graph -- structurally
    identical pattern to MiRNAGATEncoder, applied to RNA's 54-dim node features.
    Output: [B, 128] graph-level embedding
    """

    def __init__(
        self,
        in_dim:    int = 54,
        hidden:    int = 64,
        out_dim:   int = 128,
        heads:     list = [4, 2],
        dropout:   float = 0.4,
    ):
        super().__init__()

        # Layer 1: 54 -> 64*4 = 256
        self.conv1 = GATv2Conv(
            in_dim, hidden, heads=heads[0],
            concat=True, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn1 = nn.BatchNorm1d(hidden * heads[0])

        # Layer 2: 256 -> out_dim//2 (mean aggregation across heads)
        self.conv2 = GATv2Conv(
            hidden * heads[0], out_dim // 2, heads=heads[1],
            concat=False, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn2 = nn.BatchNorm1d(out_dim // 2)

        # Readout projection: mean+max -> out_dim -> out_dim
        self.project = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU()
        )

        self.dropout = nn.Dropout(dropout)
        self.act     = nn.ELU()

    def forward(self, x, edge_index, edge_weight, batch):
        if edge_weight is not None and edge_weight.dim() == 1:
            edge_weight = edge_weight.unsqueeze(-1)

        x1 = self.conv1(x, edge_index, edge_attr=edge_weight)
        x1 = self.bn1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)

        x2 = self.conv2(x1, edge_index, edge_attr=edge_weight)
        x2 = self.bn2(x2)
        x2 = self.act(x2)

        h_mean = global_mean_pool(x2, batch)
        h_max  = global_max_pool(x2, batch)
        h      = torch.cat([h_mean, h_max], dim=1)

        return self.project(h)
