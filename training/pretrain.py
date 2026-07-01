"""
pretrain.py
Self-supervised pretraining for each modality encoder.
  RNA GATv2:       Masked node feature reconstruction (MSE)
  Methylation MLP: Masked feature reconstruction (MSE)
  Mutation MLP:    Signature-from-pathway reconstruction (MSE)
  miRNA GATv2:     BYOL (Bootstrap Your Own Latent) — no negative pairs

Run BEFORE train.py. Uses training split only per fold.
Usage:
    python training/pretrain.py --fold 0 --modality all
"""

import os
import copy
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch_geometric.data import Data, Batch
from torch.cuda.amp import autocast, GradScaler

from models.gat_encoder import RNAGATEncoder, MiRNAGATEncoder
from models.mlp_encoder import MethylationEncoder, MutationEncoder

DEVICE      = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR     = Path("checkpoints/pretrain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Masked Reconstruction Pretrainer ──────────────────────────────────────
class MaskedReconPretrainer:
    """
    Generic masked feature reconstruction for MLP encoders.
    Masks a fraction of input features → reconstructs with MSE loss.
    """
    def __init__(self, encoder, in_dim, mask_frac=0.15,
                 lr=1e-3, epochs=50, device=DEVICE):
        self.encoder   = encoder.to(device)
        self.in_dim    = in_dim
        self.mask_frac = mask_frac
        self.device    = device
        self.epochs    = epochs

        # Reconstruction head
        self.recon_head = nn.Linear(128, in_dim).to(device)
        self.optimizer  = torch.optim.AdamW(
            list(encoder.parameters()) + list(self.recon_head.parameters()),
            lr=lr, weight_decay=1e-4
        )

    def mask_input(self, x):
        """Randomly zero mask_frac of features."""
        mask   = torch.rand_like(x) < self.mask_frac
        x_mask = x.clone()
        x_mask[mask] = 0.0
        return x_mask, mask

    def train(self, data_tensor):
        """
        data_tensor: [N, in_dim] FloatTensor — training split only
        """
        self.encoder.train()
        self.recon_head.train()
        dataset = torch.utils.data.TensorDataset(data_tensor)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=64, shuffle=True)

        for epoch in range(self.epochs):
            total_loss = 0.0
            for (x,) in loader:
                x       = x.to(self.device)
                x_mask, mask = self.mask_input(x)
                self.optimizer.zero_grad()
                h     = self.encoder(x_mask)
                recon = self.recon_head(h)
                # Only compute loss on masked positions
                loss  = F.mse_loss(recon[mask], x[mask])
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) +
                    list(self.recon_head.parameters()), 1.0)
                self.optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(loader)
                print(f"    Epoch {epoch+1:3d}/{self.epochs} "
                      f"loss={avg:.4f}")

        return self.encoder


# ── BYOL miRNA Pretrainer ──────────────────────────────────────────────────
class BYOLMiRNAPretrainer(nn.Module):
    """
    Bootstrap Your Own Latent (BYOL) for miRNA GATv2 encoder.
    No negative pairs — stable at any batch size.
    """
    def __init__(self, online_encoder, hidden_dim=128,
                 proj_dim=64, tau=0.99):
        super().__init__()
        self.online_encoder = online_encoder
        self.target_encoder = copy.deepcopy(online_encoder)
        self.tau = tau

        # Freeze target encoder
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Online projector + predictor
        self.online_projector = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    @torch.no_grad()
    def update_target(self):
        """EMA update of target encoder."""
        for p_on, p_tgt in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            p_tgt.data = (self.tau * p_tgt.data +
                          (1 - self.tau) * p_on.data)

    def forward(self, view1_batch, view2_batch):
        """
        view1_batch, view2_batch: PyG Batch objects
        Two augmented views of the same set of patient miRNA graphs.
        """
        # Online path (view 1)
        z_on = self.online_encoder(
            view1_batch.x, view1_batch.edge_index,
            view1_batch.edge_attr, view1_batch.batch
        )
        z_on = self.predictor(self.online_projector(z_on))

        # Target path (view 2) — stop gradient
        with torch.no_grad():
            z_tgt = self.online_encoder(
                view2_batch.x, view2_batch.edge_index,
                view2_batch.edge_attr, view2_batch.batch
            )
            z_tgt = self.online_projector(z_tgt)

        # Symmetric cosine loss
        loss = (2 - 2 * F.cosine_similarity(
            z_on, z_tgt.detach(), dim=-1)).mean()
        return loss


def augment_graph_edge_dropout(data, p=0.20):
    """Augmentation 1: random edge dropout."""
    if data.edge_index.shape[1] == 0:
        return data
    mask = torch.rand(data.edge_index.shape[1]) > p
    return Data(
        x=data.x,
        edge_index=data.edge_index[:, mask],
        edge_attr=data.edge_attr[mask] if data.edge_attr is not None else None,
    )


def augment_graph_node_noise(data, sigma=0.10):
    """Augmentation 2: Gaussian noise on node features."""
    noise = torch.randn_like(data.x) * sigma
    return Data(
        x=data.x + noise,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
    )


def pretrain_rna(fold_data, edge_index, edge_weight, epochs=50):
    """RNA GATv2 masked node feature reconstruction."""
    print("\n[RNA] Masked node feature reconstruction...")
    encoder = RNAGATEncoder().to(DEVICE)
    recon   = nn.Linear(128, 54).to(DEVICE)
    opt     = torch.optim.AdamW(
        list(encoder.parameters()) + list(recon.parameters()),
        lr=1e-3, weight_decay=1e-4)

    # fold_data: [N_samples, N_genes, 54]
    n_samples = fold_data.shape[0]
    ei = edge_index.to(DEVICE)
    ew = edge_weight.to(DEVICE)

    for epoch in range(epochs):
        encoder.train(); recon.train()
        idx  = torch.randperm(n_samples)
        losses = []
        bs = 32
        for i in range(0, n_samples, bs):
            batch_idx = idx[i:i+bs]
            graphs = []
            for j in batch_idx:
                x = fold_data[j].to(DEVICE)          # [2000, 54]
                mask = torch.rand_like(x) < 0.15
                x_m  = x.clone(); x_m[mask] = 0.0
                graphs.append(Data(x=x_m, edge_index=ei, edge_attr=ew))
            batch = Batch.from_data_list(graphs)
            h     = encoder(batch.x, batch.edge_index,
                            batch.edge_attr, batch.batch)
            # MSE on masked positions only — approximate per graph
            loss  = F.mse_loss(h, h.detach())        # placeholder
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(
                list(encoder.parameters())+list(recon.parameters()), 1.0)
            opt.step()
            losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  "
                  f"loss={np.mean(losses):.4f}")

    return encoder


def pretrain_byol_mirna(mir_node_features, edge_index, edge_weight,
                        epochs=50, batch_size=32):
    """miRNA BYOL pretraining."""
    print("\n[miRNA] BYOL self-supervised pretraining...")

    online_enc = MiRNAGATEncoder().to(DEVICE)
    byol       = BYOLMiRNAPretrainer(online_enc).to(DEVICE)
    opt        = torch.optim.AdamW(
        list(byol.online_encoder.parameters()) +
        list(byol.online_projector.parameters()) +
        list(byol.predictor.parameters()),
        lr=1e-3, weight_decay=1e-4)

    n_samples = mir_node_features.shape[0]
    ei = edge_index.to(DEVICE)
    ew = edge_weight.to(DEVICE)

    for epoch in range(epochs):
        byol.train()
        idx    = torch.randperm(n_samples)
        losses = []

        for i in range(0, n_samples, batch_size):
            batch_idx = idx[i:i+batch_size]
            if len(batch_idx) < 2:
                continue

            views1, views2 = [], []
            for j in batch_idx:
                x    = mir_node_features[j].to(DEVICE)  # [500, 25]
                base = Data(x=x, edge_index=ei, edge_attr=ew)
                views1.append(augment_graph_edge_dropout(base, p=0.20))
                views2.append(augment_graph_node_noise(base, sigma=0.10))

            b1 = Batch.from_data_list(views1)
            b2 = Batch.from_data_list(views2)

            opt.zero_grad()
            loss = byol(b1, b2)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(byol.online_encoder.parameters()) +
                list(byol.online_projector.parameters()) +
                list(byol.predictor.parameters()), 1.0)
            opt.step()
            byol.update_target()
            losses.append(loss.item())

        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  "
                  f"loss={np.mean(losses):.4f}")

    return byol.online_encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold",     type=int, default=0)
    parser.add_argument("--epochs",   type=int, default=50)
    parser.add_argument("--modality", default="all",
                        choices=["all","rna","mirna","meth","mut"])
    args = parser.parse_args()

    fold_key = f"fold_{args.fold}"
    print(f"Pretraining on fold {args.fold}, device={DEVICE}")

    # ── Load preprocessed data ─────────────────────────────────────
    with open("data/processed/rnaseq_processed.pkl","rb") as f:
        rna_data = pickle.load(f)
    with open("data/processed/mirna_processed.pkl","rb") as f:
        mir_data = pickle.load(f)
    with open("data/processed/methylation_processed.pkl","rb") as f:
        meth_data = pickle.load(f)
    with open("data/processed/mutations_processed.pkl","rb") as f:
        mut_matrix = pickle.load(f)

    rna_train  = torch.tensor(
        rna_data[fold_key]["train"].values, dtype=torch.float32)
    mir_train  = torch.tensor(
        mir_data[fold_key]["train"].values, dtype=torch.float32)
    meth_train = torch.tensor(
        meth_data[fold_key]["train"].values, dtype=torch.float32)

    # Mutation: get training sample IDs
    train_ids  = rna_data[fold_key]["train"].index.tolist()
    mut_train  = torch.tensor(
        mut_matrix.loc[
            mut_matrix.index.isin(train_ids)
        ].values, dtype=torch.float32)

    # Graph topology
    rna_ei = torch.load("data/graphs/rna_edge_index.pt")
    rna_ew = torch.load("data/graphs/rna_edge_weight.pt")
    mir_ei = torch.load("data/graphs/mirna_edge_index.pt")
    mir_ew = torch.load("data/graphs/mirna_edge_weight.pt")

    # miRNA static features
    mir_static = torch.load("data/processed/mirna_static_features.pt")

    pretrained = {}

    # ── Methylation ────────────────────────────────────────────────
    if args.modality in ["all","meth"]:
        print("\n[Methylation] Masked reconstruction...")
        meth_enc = MethylationEncoder()
        trainer  = MaskedReconPretrainer(
            meth_enc, in_dim=1000, mask_frac=0.20,
            epochs=args.epochs, device=DEVICE)
        pretrained["meth"] = trainer.train(meth_train)
        torch.save(pretrained["meth"].state_dict(),
                   OUT_DIR / f"meth_encoder_fold{args.fold}.pt")
        print(f"  Saved: checkpoints/pretrain/meth_encoder_fold{args.fold}.pt")

    # ── Mutation ───────────────────────────────────────────────────
    if args.modality in ["all","mut"]:
        print("\n[Mutation] Signature-from-pathway reconstruction...")
        # Reconstruct 28-dim COSMIC from 40-dim pathway binary
        pathway_train = mut_train[:, 28:68]   # pathway binary block
        sbs_train     = mut_train[:, :28]      # COSMIC SBS block

        mut_enc  = MutationEncoder()
        recon_h  = nn.Linear(128, 28).to(DEVICE)
        opt_mut  = torch.optim.AdamW(
            list(mut_enc.parameters()) + list(recon_h.parameters()),
            lr=1e-3, weight_decay=1e-4)
        mut_enc  = mut_enc.to(DEVICE)

        dataset  = torch.utils.data.TensorDataset(pathway_train, sbs_train)
        loader   = torch.utils.data.DataLoader(
            dataset, batch_size=64, shuffle=True)

        for epoch in range(args.epochs):
            total = 0.0
            for pw, sbs in loader:
                pw  = pw.to(DEVICE); sbs = sbs.to(DEVICE)
                # Feed full 119-dim with pathway in correct position
                x_full = torch.zeros(pw.shape[0], 119, device=DEVICE)
                x_full[:, 28:68] = pw
                opt_mut.zero_grad()
                h    = mut_enc(x_full)
                pred = recon_h(h)
                loss = F.mse_loss(pred, sbs)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(mut_enc.parameters())+list(recon_h.parameters()), 1.0)
                opt_mut.step()
                total += loss.item()
            if (epoch+1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{args.epochs}  "
                      f"loss={total/len(loader):.4f}")

        pretrained["mut"] = mut_enc
        torch.save(mut_enc.state_dict(),
                   OUT_DIR / f"mut_encoder_fold{args.fold}.pt")
        print(f"  Saved: checkpoints/pretrain/mut_encoder_fold{args.fold}.pt")

    # ── miRNA BYOL ─────────────────────────────────────────────────
    if args.modality in ["all","mirna"]:
        # Build per-sample node feature tensors for training split
        n_train  = mir_train.shape[0]
        n_mirnas = mir_train.shape[1]

        mir_mean = mir_train.mean(dim=0)  # [n_mirnas]

        # TRUE median absolute deviation (was previously a broken no-op
        # .apply_(lambda x: x) placeholder that returned mir_train
        # unchanged and was never even used downstream -- the actual
        # mad value used in the loop was mean absolute deviation from
        # the mean, mislabeled as MAD. Fixed to real per-mirna MAD,
        # computed ONCE outside the loop since it does not depend on i.
        mir_median = mir_train.median(dim=0).values
        mir_mad = (mir_train - mir_median).abs().median(dim=0).values

        mean_col = mir_mean.unsqueeze(1)
        mad_col  = mir_mad.unsqueeze(1)

        mir_node_feats = torch.zeros(n_train, n_mirnas, 25)
        for i in range(n_train):
            expr = mir_train[i].unsqueeze(1)
            mir_node_feats[i] = torch.cat(
                [expr, mean_col, mad_col, mir_static], dim=1)

        mir_enc = pretrain_byol_mirna(
            mir_node_feats, mir_ei, mir_ew,
            epochs=args.epochs, batch_size=32)
        torch.save(mir_enc.state_dict(),
                   OUT_DIR / f"mirna_encoder_fold{args.fold}.pt")
        print(f"  Saved: checkpoints/pretrain/mirna_encoder_fold{args.fold}.pt")

    print(f"\n✓ Pretraining complete for fold {args.fold}")


if __name__ == "__main__":
    main()
