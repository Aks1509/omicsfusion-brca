"""
test_hetero_v2.py
Bounded final iteration on the minimal hetero graph, applying the same
fixes that took the single-relation RNA-seq GAT from 0.30 to 0.65:
  1. Richer 54-dim gene node features (expr + mean + MAD + Hallmark
     one-hot + DepMap essentiality), not a bare scalar.
  2. Masked mean pooling over genes with >=1 edge only (PPI or CpG),
     not full mean over all 2000 genes regardless of connectivity.
  3. 2 conv layers instead of 1.

STOPPING CRITERION (locked in before running): if concatenated
MLP+hetero-v2 does not at least match this run's own MLP score, drop the
heterogeneous-graph direction for this paper. Ship RNA-seq MLP + miRNA GAT
+ gated fusion instead (already validated, reproduces moBRCA-net's 0.835
almost exactly).
"""
import pickle
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, classification_report
from torch_geometric.data import HeteroData, Batch
from torch_geometric.nn import HeteroConv, GATv2Conv, global_mean_pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rna_concat import MLPEmbed, train_mlp, ConcatHead, train_concat_head

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FOLD = 0


class MiniHeteroEncoderV2(nn.Module):
    def __init__(self, gene_in_dim=54, cpg_in_dim=1, hidden=64, out_dim=128, dropout=0.4):
        super().__init__()
        self.gene_lin = nn.Linear(gene_in_dim, hidden)
        self.cpg_lin = nn.Linear(cpg_in_dim, hidden)
        self.conv1 = HeteroConv({
            ('gene', 'ppi', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                add_self_loops=True, dropout=dropout),
            ('cpg', 'promoter', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                    add_self_loops=False, dropout=dropout),
        }, aggr='sum')
        self.conv2 = HeteroConv({
            ('gene', 'ppi', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                add_self_loops=True, dropout=dropout),
            ('cpg', 'promoter', 'gene'): GATv2Conv(hidden, hidden, heads=2, concat=False,
                                                    add_self_loops=False, dropout=dropout),
        }, aggr='sum')
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.act = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Linear(hidden, out_dim)

    def forward(self, x_dict, edge_index_dict, gene_batch, connected_mask):
        gene_x = self.act(self.gene_lin(x_dict['gene']))
        cpg_x = self.act(self.cpg_lin(x_dict['cpg']))

        out1 = self.conv1({'gene': gene_x, 'cpg': cpg_x}, edge_index_dict)
        gene_x1 = self.dropout(self.act(self.bn1(out1['gene'])))

        out2 = self.conv2({'gene': gene_x1, 'cpg': cpg_x}, edge_index_dict)
        gene_x2 = self.dropout(self.act(self.bn2(out2['gene'])))

        n_graphs = int(gene_batch.max().item()) + 1
        full_mask = connected_mask.repeat(n_graphs)
        pooled = global_mean_pool(gene_x2[full_mask], gene_batch[full_mask])
        return self.project(pooled)


class MiniHeteroClassifierV2(nn.Module):
    def __init__(self, gene_in_dim=54, hidden=64, embed_dim=128, n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.encoder = MiniHeteroEncoderV2(gene_in_dim=gene_in_dim, hidden=hidden,
                                            out_dim=embed_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes)
        )

    def forward(self, x_dict, edge_index_dict, gene_batch, connected_mask):
        emb = self.encoder(x_dict, edge_index_dict, gene_batch, connected_mask)
        return self.classifier(emb)


def build_hetero_data_v2(expr_row, rna_mean, rna_mad, rna_static, cpg_mval_row,
                          gene_ppi_ei, cpg_gene_ei):
    expr = torch.tensor(expr_row, dtype=torch.float32).unsqueeze(1)
    gene_x = torch.cat([expr, rna_mean.unsqueeze(1), rna_mad.unsqueeze(1), rna_static], dim=1)
    data = HeteroData()
    data['gene'].x = gene_x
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


def train_hetero_v2(train_data, y_train, val_data, y_val, connected_mask,
                     n_genes, n_epochs=100, patience=15, bs=16):
    model = MiniHeteroClassifierV2().to(DEVICE)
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
    connected_mask = connected_mask.to(DEVICE)
    best_f1, best_state, epochs_no_improve = -1, None, 0
    for epoch in range(n_epochs):
        model.train()
        for batch, y, _ in make_batches(train_data, y_train, bs, shuffle=True):
            batch, y = batch.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch, connected_mask)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        model.eval()
        val_preds, val_idx_all = [], []
        with torch.no_grad():
            for batch, y, batch_idx in make_batches(val_data, y_val, bs, shuffle=False):
                batch = batch.to(DEVICE)
                logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch, connected_mask)
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
                val_idx_all.append(batch_idx)
        val_preds = np.concatenate(val_preds)
        val_idx_all = np.concatenate(val_idx_all)
        val_f1 = f1_score(y_val[val_idx_all], val_preds, average="macro", zero_division=0)
        scheduler.step(val_f1)
        if val_f1 > best_f1:
            best_f1, epochs_no_improve = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    print(f"  Hetero-v2 best val macro-F1: {best_f1:.4f} (epochs trained: {epoch+1})")
    return model, connected_mask


def extract_hetero_embeddings(model, data_list, connected_mask, bs=16):
    model.eval()
    embs, order = [], []
    dummy_y = np.zeros(len(data_list), dtype=np.int64)
    with torch.no_grad():
        for batch, _, batch_idx in make_batches(data_list, dummy_y, bs, shuffle=False):
            batch = batch.to(DEVICE)
            emb = model.encoder(batch.x_dict, batch.edge_index_dict, batch['gene'].batch, connected_mask)
            embs.append(emb.cpu())
            order.append(batch_idx)
    embs = torch.cat(embs, dim=0)
    order = np.concatenate(order)
    inverse = np.argsort(order)
    return embs[inverse]


def main():
    print(f"Device: {DEVICE}\n")

    with open("data/processed/rnaseq_processed.pkl", "rb") as f:
        rna = pickle.load(f)[f"fold_{FOLD}"]
    with open(f"data/processed/graph_methylation_processed_fold{FOLD}.pkl", "rb") as f:
        meth = pickle.load(f)
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)

    rna_static = torch.load("data/processed/rna_static_features.pt")
    gene_ppi_ei = torch.load("data/graphs/rna_edge_index.pt")
    gene_cpg_ei_raw = torch.load(f"data/graphs/gene_cpg_edge_index_fold{FOLD}.pt")
    cpg_gene_ei = torch.stack([gene_cpg_ei_raw[1], gene_cpg_ei_raw[0]])

    train_samples = sorted(set(rna["train"].index) & set(meth["train"].index))
    val_samples = sorted(set(rna["val"].index) & set(meth["val"].index))
    y_train = labels.loc[train_samples].values.astype(np.int64)
    y_val = labels.loc[val_samples].values.astype(np.int64)

    n_genes = rna_static.shape[0]
    connected_genes = set(gene_ppi_ei[0].tolist()) | set(gene_ppi_ei[1].tolist()) | set(gene_cpg_ei_raw[0].tolist())
    connected_mask = torch.zeros(n_genes, dtype=torch.bool)
    connected_mask[list(connected_genes)] = True
    print(f"Connected genes (PPI or CpG): {connected_mask.sum().item()}/{n_genes}")

    rna_mean = torch.tensor(rna["train"].mean(axis=0).values, dtype=torch.float32)
    rna_mad = torch.tensor(
        rna["train"].apply(lambda x: np.median(np.abs(x - np.median(x)))).values, dtype=torch.float32)

    X_train = rna["train"].loc[train_samples].values.astype(np.float32)
    X_val = rna["val"].loc[val_samples].values.astype(np.float32)

    print(f"\nTrain: {len(train_samples)}, Val: {len(val_samples)}\n")

    print("Step 1: training MLP...")
    mlp_model = train_mlp(X_train, y_train, X_val, y_val, X_train.shape[1])
    with torch.no_grad():
        _, mlp_emb_train = mlp_model(torch.tensor(X_train, dtype=torch.float32, device=DEVICE), return_embedding=True)
        _, mlp_emb_val = mlp_model(torch.tensor(X_val, dtype=torch.float32, device=DEVICE), return_embedding=True)
    mlp_emb_train, mlp_emb_val = mlp_emb_train.cpu(), mlp_emb_val.cpu()

    print("\nStep 2: training hetero-v2 (richer features + masked pooling + 2 layers)...")
    train_data = [build_hetero_data_v2(rna["train"].loc[s].values, rna_mean, rna_mad, rna_static,
                                        meth["train"].loc[s].values, gene_ppi_ei, cpg_gene_ei) for s in train_samples]
    val_data = [build_hetero_data_v2(rna["val"].loc[s].values, rna_mean, rna_mad, rna_static,
                                      meth["val"].loc[s].values, gene_ppi_ei, cpg_gene_ei) for s in val_samples]
    hetero_model, mask_dev = train_hetero_v2(train_data, y_train, val_data, y_val, connected_mask, n_genes)
    hetero_emb_train = extract_hetero_embeddings(hetero_model, train_data, mask_dev)
    hetero_emb_val = extract_hetero_embeddings(hetero_model, val_data, mask_dev)

    print("\nStep 3: training small head on CONCATENATED frozen embeddings...")
    concat_train = torch.cat([mlp_emb_train, hetero_emb_train], dim=1)
    concat_val = torch.cat([mlp_emb_val, hetero_emb_val], dim=1)
    concat_f1, concat_pred = train_concat_head(concat_train, y_train, concat_val, y_val, concat_train.shape[1])

    print(f"\n{'='*60}")
    print(f"FINAL COMPARISON (fold 0) -- STOPPING CRITERION CHECK")
    print(f"{'='*60}")
    print(f"  MLP alone (this run)              : see Step 1 best val macro-F1 above")
    print(f"  Hetero-v2 alone                   : see Step 2 best val macro-F1 above")
    print(f"  Concatenated MLP+hetero-v2 -> head: {concat_f1:.4f}")
    print(f"\nPer-class report (concatenated):")
    print(classification_report(
        y_val, concat_pred, labels=list(CLASS_NAMES.keys()), target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
