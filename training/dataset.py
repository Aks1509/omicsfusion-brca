"""
dataset.py (v2 — handles partial missingness)
PyG dataset class for OmicsFusion-BRCA.
Uses modality_presence.pkl to zero-embed absent modalities per patient,
sharing the same mechanism as modality dropout at training time.
"""

import pickle
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch


class OmicsDataset(Dataset):
    """
    Per-sample multimodal dataset with partial-missingness support.

    For each patient, modalities present in modality_presence.pkl are loaded
    normally; absent modalities are zero-filled. This mirrors training-time
    modality dropout, so the model has already learned to handle this pattern.

    Args:
        samples:         list of patient IDs (the 978-patient cohort)
        rnaseq_df:       pd.DataFrame [present_samples x 2000] — fold-specific
        mirna_df:        pd.DataFrame [present_samples x 500]
        meth_df:         pd.DataFrame [present_samples x 1000]
        mut_df:          pd.DataFrame [present_samples x 119]
        clin_df:         pd.DataFrame [samples x ~18]  — clinical assumed always present
        labels:          pd.Series [samples] — integer PAM50 labels
        presence_df:     pd.DataFrame [samples x 4] bool — rnaseq/mirna/methylation/mutations
        rna_edge_index, rna_edge_weight, mir_edge_index, mir_edge_weight: fixed graph topology
        rna_static:      [2000, 51] FloatTensor — pathway one-hot + essentiality
        mir_static:      [500, 22]  FloatTensor — family pca + count + conservation
        mode:            'train' or 'val'
    """

    def __init__(
        self,
        samples,
        rnaseq_df,
        mirna_df,
        meth_df,
        mut_df,
        clin_df,
        labels,
        presence_df,
        rna_edge_index,
        rna_edge_weight,
        mir_edge_index,
        mir_edge_weight,
        rna_static,
        mir_static,
        mode='train',
    ):
        self.mode    = mode
        self.samples = [s for s in samples if s in labels.index]
        self.y       = labels.loc[self.samples]
        self.presence = presence_df.loc[self.samples]

        # Store raw per-modality DataFrames as-is — they only contain
        # PRESENT samples. Lookups for absent samples are intercepted
        # in __getitem__ before ever touching these.
        self.rna  = rnaseq_df
        self.mir  = mirna_df
        self.meth = meth_df
        self.mut  = mut_df
        self.clin = clin_df.loc[self.samples]   # clinical assumed always present

        self.rna_ei = rna_edge_index
        self.rna_ew = rna_edge_weight
        self.mir_ei = mir_edge_index
        self.mir_ew = mir_edge_weight

        self.rna_static = rna_static    # [2000, 51]
        self.mir_static = mir_static    # [500, 22]

        # Precompute per-feature mean/MAD only from PRESENT training samples
        # (these DataFrames already only contain present samples by construction)
        self.mir_mean = torch.tensor(mirna_df.mean(axis=0).values, dtype=torch.float32)
        self.mir_mad  = torch.tensor(
            mirna_df.apply(lambda x: np.median(np.abs(x - np.median(x)))).values,
            dtype=torch.float32)
        self.rna_mean = torch.tensor(rnaseq_df.mean(axis=0).values, dtype=torch.float32)
        self.rna_mad  = torch.tensor(
            rnaseq_df.apply(lambda x: np.median(np.abs(x - np.median(x)))).values,
            dtype=torch.float32)

        self.n_genes  = rna_static.shape[0]    # 2000
        self.n_mirnas = mir_static.shape[0]    # 500
        self.n_meth   = 1000
        self.n_mut    = 119

        assert mut_df.shape[1] == 119, \
            f"Mutation matrix has {mut_df.shape[1]} features, expected 119"

        n_present_mut  = self.presence["mutations"].sum()
        n_present_meth = self.presence["methylation"].sum()
        print(f"  Dataset [{mode}]: {len(self.samples)} samples | "
              f"mutations present: {n_present_mut} "
              f"({100*n_present_mut/len(self.samples):.1f}%), "
              f"methylation present: {n_present_meth} "
              f"({100*n_present_meth/len(self.samples):.1f}%)")

    def __len__(self):
        return len(self.samples)

    def _is_present(self, sid, modality):
        return bool(self.presence.loc[sid, modality])

    def __getitem__(self, idx):
        sid = self.samples[idx]

        # ── RNA graph (mandatory anchor — always present) ─────────
        rna_expr = torch.tensor(self.rna.loc[sid].values, dtype=torch.float32).unsqueeze(1)
        rna_node_x = torch.cat([
            rna_expr,
            self.rna_mean.unsqueeze(1),
            self.rna_mad.unsqueeze(1),
            self.rna_static,
        ], dim=1)   # [2000, 54]
        rna_data = Data(x=rna_node_x, edge_index=self.rna_ei, edge_attr=self.rna_ew)

        # ── miRNA graph (zero-embed if absent) ─────────────────────
        if self._is_present(sid, "mirna"):
            mir_expr = torch.tensor(self.mir.loc[sid].values, dtype=torch.float32).unsqueeze(1)
        else:
            mir_expr = torch.zeros(self.n_mirnas, 1)

        mir_node_x = torch.cat([
            mir_expr,
            self.mir_mean.unsqueeze(1),
            self.mir_mad.unsqueeze(1),
            self.mir_static,
        ], dim=1)   # [500, 25]
        mir_data = Data(x=mir_node_x, edge_index=self.mir_ei, edge_attr=self.mir_ew)

        # ── Methylation (zero-embed if absent) ──────────────────────
        if self._is_present(sid, "methylation"):
            meth_x = torch.tensor(self.meth.loc[sid].values, dtype=torch.float32)
        else:
            meth_x = torch.zeros(self.n_meth)

        # ── Mutation (zero-embed if absent) ──────────────────────────
        if self._is_present(sid, "mutations"):
            mut_x = torch.tensor(self.mut.loc[sid].values, dtype=torch.float32)
        else:
            mut_x = torch.zeros(self.n_mut)

        assert mut_x.shape[0] == 119, \
            f"Sample {sid}: mut_x has {mut_x.shape[0]} features, expected 119"

        # ── Clinical (always present in this design) ────────────────
        clin_x = torch.tensor(self.clin.loc[sid].values, dtype=torch.float32)

        # ── Presence flags — available for diagnostics/explainability ──
        presence_flags = torch.tensor([
            1.0,  # rna always present
            float(self._is_present(sid, "mirna")),
            float(self._is_present(sid, "methylation")),
            float(self._is_present(sid, "mutations")),
            1.0,  # clinical always present
        ], dtype=torch.float32)

        label = torch.tensor(int(self.y.loc[sid]), dtype=torch.long)

        return rna_data, mir_data, meth_x, mut_x, clin_x, label, presence_flags


def collate_fn(batch):
    """Custom collate for mixed graph + tabular batch + presence flags."""
    rna_list, mir_list = [], []
    meth_list, mut_list, clin_list, label_list, presence_list = [], [], [], [], []

    for rna_data, mir_data, meth_x, mut_x, clin_x, label, presence in batch:
        rna_list.append(rna_data)
        mir_list.append(mir_data)
        meth_list.append(meth_x)
        mut_list.append(mut_x)
        clin_list.append(clin_x)
        label_list.append(label)
        presence_list.append(presence)

    rna_batch  = Batch.from_data_list(rna_list)
    mir_batch  = Batch.from_data_list(mir_list)
    meth_batch = torch.stack(meth_list)
    mut_batch  = torch.stack(mut_list)
    clin_batch = torch.stack(clin_list)
    labels     = torch.stack(label_list)
    presence   = torch.stack(presence_list)   # [B, 5] — for diagnostics

    return rna_batch, mir_batch, meth_batch, mut_batch, clin_batch, labels, presence
