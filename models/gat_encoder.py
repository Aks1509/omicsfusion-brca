"""
gat_encoder.py
GATv2 encoders for RNA (3-layer, 54-dim input) and
miRNA (2-layer, 25-dim input) graph branches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class RNAGATEncoder(nn.Module):
    """
    3-layer GATv2 encoder for RNA gene co-expression graph.
    Input node dim: 54
      [0]    VST expression (patient-specific)
      [1]    Gene mean (training split)
      [2]    Gene MAD (training split)
      [3-52] MSigDB Hallmark pathway one-hot (50 dims)
      [53]   DepMap CERES essentiality score
    Output: [B, 128] graph-level embedding
    """

    def __init__(
        self,
        in_dim:    int = 54,
        hidden:    int = 64,
        out_dim:   int = 128,
        heads:     list = [4, 4, 2],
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

        # Layer 2: 256 -> 64*4 = 256 (with residual)
        self.conv2 = GATv2Conv(
            hidden * heads[0], hidden, heads=heads[1],
            concat=True, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn2      = nn.BatchNorm1d(hidden * heads[1])
        self.residual = nn.Linear(hidden * heads[0], hidden * heads[1])

        # Layer 3: 256 -> 128 (mean aggregation across heads)
        self.conv3 = GATv2Conv(
            hidden * heads[1], out_dim, heads=heads[2],
            concat=False, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn3 = nn.BatchNorm1d(out_dim)

        # Readout projection: mean+max -> 256 -> 128
        self.project = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU()
        )

        self.dropout = nn.Dropout(dropout)
        self.act     = nn.ELU()

    def forward(self, x, edge_index, edge_weight, batch):
        """
        x:           [N_nodes, 54]
        edge_index:  [2, E]
        edge_weight: [E] or [E, 1] or None
        batch:       [N_nodes] -- PyG batch vector
        Returns:     [B, 128]
        """
        if edge_weight is not None and edge_weight.dim() == 1:
            edge_weight = edge_weight.unsqueeze(-1)

        # Layer 1
        x1 = self.conv1(x, edge_index, edge_attr=edge_weight)
        x1 = self.bn1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)

        # Layer 2 + residual
        x2 = self.conv2(x1, edge_index, edge_attr=edge_weight)
        x2 = self.bn2(x2)
        x2 = x2 + self.residual(x1)   # residual connection
        x2 = self.act(x2)
        x2 = self.dropout(x2)

        # Layer 3
        x3 = self.conv3(x2, edge_index, edge_attr=edge_weight)
        x3 = self.bn3(x3)
        x3 = self.act(x3)

        # Readout: mean + max pooling
        h_mean = global_mean_pool(x3, batch)   # [B, 128]
        h_max  = global_max_pool(x3, batch)    # [B, 128]
        h      = torch.cat([h_mean, h_max], dim=1)  # [B, 256]

        return self.project(h)                 # [B, 128]


class MiRNAGATEncoder(nn.Module):
    """
    2-layer GATv2 encoder for miRNA regulatory graph.
    Input node dim: 25
      [0]    VST expression (patient-specific)
      [1]    miRNA mean (training split)
      [2]    miRNA MAD (training split)
      [3-22] miRBase family PCA embedding (20 dims)
      [23]   log1p(miRTarBase target count)
      [24]   PhyloP conservation score
    Output: [B, 128] graph-level embedding
    """

    def __init__(
        self,
        in_dim:  int = 25,
        hidden:  int = 32,
        out_dim: int = 128,
        heads:   list = [4, 2],
        dropout: float = 0.4,
    ):
        super().__init__()

        # Layer 1: 25 -> 32*4 = 128
        self.conv1 = GATv2Conv(
            in_dim, hidden, heads=heads[0],
            concat=True, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn1 = nn.BatchNorm1d(hidden * heads[0])

        # Layer 2: 128 -> 64 (mean across heads)
        self.conv2 = GATv2Conv(
            hidden * heads[0], out_dim // 2, heads=heads[1],
            concat=False, add_self_loops=True, dropout=dropout,
            edge_dim=1,
        )
        self.bn2 = nn.BatchNorm1d(out_dim // 2)

        # Readout projection: mean+max -> 128 -> 128
        self.project = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU()
        )

        self.dropout = nn.Dropout(dropout)
        self.act     = nn.ELU()

    def forward(self, x, edge_index, edge_weight, batch):
        """
        x:           [N_nodes, 25]
        edge_index:  [2, E]
        edge_weight: [E] or [E, 1] or None
        batch:       [N_nodes]
        Returns:     [B, 128]
        """
        if edge_weight is not None and edge_weight.dim() == 1:
            edge_weight = edge_weight.unsqueeze(-1)

        # Layer 1
        x1 = self.conv1(x, edge_index, edge_attr=edge_weight)
        x1 = self.bn1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)

        # Layer 2
        x2 = self.conv2(x1, edge_index, edge_attr=edge_weight)
        x2 = self.bn2(x2)
        x2 = self.act(x2)

        # Readout: mean + max pooling
        h_mean = global_mean_pool(x2, batch)        # [B, 64]
        h_max  = global_max_pool(x2, batch)         # [B, 64]
        h      = torch.cat([h_mean, h_max], dim=1)  # [B, 128]

        return self.project(h)                      # [B, 128]
