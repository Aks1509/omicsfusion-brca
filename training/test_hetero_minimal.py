"""
test_hetero_minimal.py
Smallest viable heterogeneous-graph test: 2 node types (gene, cpg), 2 edge
types (gene-gene PPI, cpg-gene promoter-proximity), basic HeteroConv with
GATv2Conv per relation, mean-pool readout over gene nodes only, simple
classifier head. No mutations, no two-level attention, no graph
regularization yet -- this tests whether the foundation (PPI + CpG edges
combined) carries any signal at all before investing in those refinements.

Reference comparisons:
  rnaseq_only (flat MLP)         : 0.8433 +/- 0.0411 (5-fold mean)
  gated_fusion (5 modalities)    : 0.8340 +/- 0.0329 (5-fold mean)
  fold 0 specific numbers (more relevant single-fold comparison):
    rnaseq_only fold 0           : 0.8324
    gated_fusion fold 0          : 0.8513
"""
import pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report
from torch_geometric.data import HeteroData, Batch
from torch_geometric.nn import HeteroConv, GATv2Conv, global_mean_pool

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FOLD = 0


class MiniHeteroEncoder(nn.Module):
    def __init__(self, hidden=64, out_dim=128, dropout=0.4):
        super().__init__()
        self.gene_lin = nn.Linear(1, hidden)
        self.cpg_lin = nn.Linear(1, hidden)
        self.conv1 = HeteroConv({
            ('gene', 'ppi', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                add_self_loops=True, dropout=dropout),
            ('cpg', 'promoter', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                    add_self_loops=False, dropout=dropout),
        }, aggr='sum')
        self.bn_gene = nn.BatchNorm1d(hidden)
        self.act = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Linear(hidden, out_dim)

    def forward(self, x_dict, edge_index_dict, gene_batch):
        x_dict = {
            'gene': self.act(self.gene_lin(x_dict['gene'])),
            'cpg': self.act(self.cpg_lin(x_dict['cpg'])),
        }
        out = self.conv1(x_dict, edge_index_dict)
        gene_emb = self.dropout(self.act(self.bn_gene(out['gene'])))
        pooled = global_mean_pool(gene_emb, gene_batch)
        return self.project(pooled)


class MiniHeteroClassifier(nn.Module):
    def __init__(self, hidden=64, embed_dim=128, n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.encoder = MiniHeteroEncoder(hidden=hidden, out_dim=embed_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes)
        )

    def forward(self, x_dict, edge_index_dict, gene_batch):
        emb = self.encoder(x_dict, edge_index_dict, gene_batch)
        return self.classifier(emb)


def build_hetero_data(gene_expr_row, cpg_mval_row, gene_ppi_ei, cpg_gene_ei):
    data = HeteroData()
    data['gene'].x = torch.tensor(gene_expr_row, dtype=torch.float32).unsqueeze(1)
    data['cpg'].x = torch.tensor(cpg_mval_row, dtype=torch.float32).unsqueeze(1)
    data['gene', 'ppi', 'gene'].edge_index = gene_ppi_ei
    data['cpg', 'promoter', 'gene'].edge_index = cpg_gene_ei
    return data


def make_batches(data_list, labels_arr, bs, shuffle):
    idx = np.arange(len(data_list))
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, len(idx), bs):
        batch_idx = idx[i:i + bs]
        batch = Batch.from_data_list([data_list[j] for j in batch_idx])
        y = torch.tensor(labels_arr[batch_idx], dtype=torch.long)
        yield batch, y, batch_idx


def main():
    print(f"Device: {DEVICE}\n")

    with open("data/processed/rnaseq_processed.pkl", "rb") as f:
        rna = pickle.load(f)[f"fold_{FOLD}"]
    with open(f"data/processed/graph_methylation_processed_fold{FOLD}.pkl", "rb") as f:
        meth = pickle.load(f)
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)

    gene_ppi_ei = torch.load("data/graphs/rna_edge_index.pt")
    gene_cpg_ei_raw = torch.load(f"data/graphs/gene_cpg_edge_index_fold{FOLD}.pt")
    # saved as [gene_idx_row, cpg_idx_row]; HeteroConv relation is (cpg -> gene),
    # so source=cpg (row 1), target=gene (row 0)
    cpg_gene_ei = torch.stack([gene_cpg_ei_raw[1], gene_cpg_ei_raw[0]])

    train_samples = sorted(set(rna["train"].index) & set(meth["train"].index))
    val_samples = sorted(set(rna["val"].index) & set(meth["val"].index))
    print(f"Train: {len(train_samples)} (rna={len(rna['train'])}, meth={len(meth['train'])})")
    print(f"Val: {len(val_samples)} (rna={len(rna['val'])}, meth={len(meth['val'])})")

    y_train = labels.loc[train_samples].values.astype(np.int64)
    y_val = labels.loc[val_samples].values.astype(np.int64)

    print("\nBuilding HeteroData objects...")
    train_data = [build_hetero_data(rna["train"].loc[s].values, meth["train"].loc[s].values,
                                     gene_ppi_ei, cpg_gene_ei) for s in train_samples]
    val_data = [build_hetero_data(rna["val"].loc[s].values, meth["val"].loc[s].values,
                                   gene_ppi_ei, cpg_gene_ei) for s in val_samples]

    model = MiniHeteroClassifier().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")

    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )

    batch_size = 16
    n_epochs = 100
    patience = 15
    best_f1 = -1
    best_state = None
    epochs_no_improve = 0

    print(f"\nTraining for up to {n_epochs} epochs (patience={patience})...")
    for epoch in range(n_epochs):
        model.train()
        for batch, y, _ in make_batches(train_data, y_train, batch_size, shuffle=True):
            batch, y = batch.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds, val_idx_all = [], []
        with torch.no_grad():
            for batch, y, batch_idx in make_batches(val_data, y_val, batch_size, shuffle=False):
                batch = batch.to(DEVICE)
                logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
                val_idx_all.append(batch_idx)
        val_preds = np.concatenate(val_preds)
        val_idx_all = np.concatenate(val_idx_all)
        val_f1 = f1_score(y_val[val_idx_all], val_preds, average="macro", zero_division=0)
        scheduler.step(val_f1)

        print(f"  Epoch {epoch+1:3d}/{n_epochs}  val_f1={val_f1:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    model.eval()
    final_preds, final_idx_all = [], []
    with torch.no_grad():
        for batch, y, batch_idx in make_batches(val_data, y_val, batch_size, shuffle=False):
            batch = batch.to(DEVICE)
            logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
            final_preds.append(logits.argmax(dim=1).cpu().numpy())
            final_idx_all.append(batch_idx)
    final_preds = np.concatenate(final_preds)
    final_idx_all = np.concatenate(final_idx_all)
    final_labels = y_val[final_idx_all]

    print(f"\n{'='*60}")
    print(f"FINAL RESULT: Minimal Hetero Graph (gene PPI + CpG promoter), fold {FOLD}")
    print(f"{'='*60}")
    print(f"  Best val macro-F1: {best_f1:.4f}")
    print(f"  Reference: rnaseq_only fold 0  = 0.8324")
    print(f"  Reference: gated_fusion fold 0 = 0.8513")
    print(f"\nPer-class report:")
    print(classification_report(
        final_labels, final_preds,
        labels=list(CLASS_NAMES.keys()), target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
