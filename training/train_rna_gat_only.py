"""
train_rna_gat_only.py
Diagnostic: isolate whether RNAGATEncoder (real graph, real static
features) is competitive with the plain RNA-seq-only MLP baseline
(macro-F1 0.8248, from baseline_mlp.py), independent of multimodal
fusion or other modalities.

Purpose: the full OmicsFusionBRCA model underperformed badly (best
macro-F1 0.4710-0.5165 across 3 configs tested), all far below the
RNA-seq-only MLP baseline. A no-graph ablation (GATv2Conv -> per-node
linear) scored slightly BETTER than using real graphs, suggesting graph
sparsity may hurt. This test isolates: does the GAT encoder itself,
using REAL RNA graph + REAL static features, on RNA-seq ALONE (no other
modalities, no fusion), match the simple MLP baseline? If not, the GAT
architecture itself -- not just fusion or graph sparsity -- may be the
underperforming component.
"""
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.gat_encoder import RNAGATEncoder
from torch_geometric.data import Data, Batch

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}


class RNAGATClassifier(nn.Module):
    """RNAGATEncoder + simple classifier head, RNA-seq only."""
    def __init__(self, rna_in_dim=54, embed_dim=128, n_classes=N_CLASSES,
                 dropout=0.4):
        super().__init__()
        self.encoder = RNAGATEncoder(in_dim=rna_in_dim, out_dim=embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x, edge_index, edge_weight, batch):
        h = self.encoder(x, edge_index, edge_weight, batch)
        return self.classifier(h)


def build_rna_graph_data(rna_df, rna_static, rna_mean, rna_mad, samples,
                          rna_ei, rna_ew):
    """Returns a list of PyG Data objects, one per sample."""
    data_list = []
    for sid in samples:
        expr = torch.tensor(rna_df.loc[sid].values, dtype=torch.float32).unsqueeze(1)
        node_x = torch.cat([
            expr,
            rna_mean.unsqueeze(1),
            rna_mad.unsqueeze(1),
            rna_static,
        ], dim=1)
        data_list.append(Data(x=node_x, edge_index=rna_ei, edge_attr=rna_ew))
    return data_list


def run_fold(fold_idx, device):
    fold_key = f"fold_{fold_idx}"

    print(f"\nLoading fold {fold_idx} RNA-seq data...")
    with open("data/processed/rnaseq_processed.pkl", "rb") as f:
        rna = pickle.load(f)[fold_key]
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)

    rna_static = torch.load("data/processed/rna_static_features.pt")
    rna_ei = torch.load("data/graphs/rna_edge_index.pt")
    rna_ew = torch.load("data/graphs/rna_edge_weight.pt")

    train_samples = list(rna["train"].index)
    val_samples = list(rna["val"].index)

    rna_mean = torch.tensor(rna["train"].mean(axis=0).values, dtype=torch.float32)
    rna_mad = torch.tensor(
        rna["train"].apply(lambda x: np.median(np.abs(x - np.median(x)))).values,
        dtype=torch.float32,
    )

    print(f"  Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_data = build_rna_graph_data(rna["train"], rna_static, rna_mean, rna_mad,
                                       train_samples, rna_ei, rna_ew)
    val_data = build_rna_graph_data(rna["val"], rna_static, rna_mean, rna_mad,
                                     val_samples, rna_ei, rna_ew)

    y_train = labels.loc[train_samples].values.astype(np.int64)
    y_val = labels.loc[val_samples].values.astype(np.int64)

    print("\nInstantiating RNAGATClassifier...")
    model = RNAGATClassifier().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {n_params:,}")

    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    batch_size = 16
    n_epochs = 100
    patience = 15
    best_val_f1 = -1
    best_state = None
    epochs_no_improve = 0

    def make_batches(data_list, labels_arr, bs, shuffle):
        idx = np.arange(len(data_list))
        if shuffle:
            np.random.shuffle(idx)
        for i in range(0, len(idx), bs):
            batch_idx = idx[i:i+bs]
            batch = Batch.from_data_list([data_list[j] for j in batch_idx])
            y = torch.tensor(labels_arr[batch_idx], dtype=torch.long)
            yield batch, y

    print(f"\nTraining for up to {n_epochs} epochs (patience={patience})...")
    for epoch in range(n_epochs):
        t0 = time.time()
        model.train()
        train_preds, train_labels_list = [], []
        train_loss_sum = 0.0
        for batch, y in make_batches(train_data, y_train, batch_size, shuffle=True):
            batch = batch.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * y.size(0)
            train_preds.append(logits.argmax(dim=1).cpu().numpy())
            train_labels_list.append(y.cpu().numpy())

        train_preds = np.concatenate(train_preds)
        train_labels_arr = np.concatenate(train_labels_list)
        train_f1 = f1_score(train_labels_arr, train_preds, average="macro", zero_division=0)
        train_loss = train_loss_sum / len(train_labels_arr)

        model.eval()
        val_preds, val_labels_list = [], []
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch, y in make_batches(val_data, y_val, batch_size, shuffle=False):
                batch = batch.to(device)
                y = y.to(device)
                logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = criterion(logits, y)
                val_loss_sum += loss.item() * y.size(0)
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
                val_labels_list.append(y.cpu().numpy())

        val_preds = np.concatenate(val_preds)
        val_labels_arr = np.concatenate(val_labels_list)
        val_f1 = f1_score(val_labels_arr, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(val_labels_arr, val_preds)
        val_loss = val_loss_sum / len(val_labels_arr)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch+1:3d}/{n_epochs}  "
              f"train_loss={train_loss:.4f} train_f1={train_f1:.4f}  "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)

    Path("checkpoints").mkdir(exist_ok=True)
    ckpt_path = f"checkpoints/rna_gat_only_fold{fold_idx}.pt"
    torch.save({
        "model_state_dict": best_state,
        "fold": fold_idx,
        "best_val_f1": best_val_f1,
    }, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    model.eval()
    final_preds, final_labels_list = [], []
    with torch.no_grad():
        for batch, y in make_batches(val_data, y_val, batch_size, shuffle=False):
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            final_preds.append(logits.argmax(dim=1).cpu().numpy())
            final_labels_list.append(y.numpy())
    final_preds = np.concatenate(final_preds)
    final_labels_arr = np.concatenate(final_labels_list)

    print(f"\n{'='*60}")
    print(f"FOLD {fold_idx} RESULT: RNA-seq-only GAT")
    print(f"{'='*60}")
    print(f"  Best val macro-F1: {best_val_f1:.4f}")
    if fold_idx == 0:
        print(f"\nPer-class report (fold 0):")
        print(classification_report(
            final_labels_arr, final_preds,
            labels=list(CLASS_NAMES.keys()),
            target_names=list(CLASS_NAMES.values()),
            zero_division=0,
        ))
    return best_val_f1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    torch.manual_seed(42)

    fold_scores = []
    for fold_idx in range(5):
        print(f"\n{'='*60}\nFold {fold_idx}\n{'='*60}")
        f1 = run_fold(fold_idx, device)
        fold_scores.append(f1)

    fold_scores = np.array(fold_scores)
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  RNA-GAT-only (5-fold) macro-F1: {fold_scores.mean():.4f} +/- {fold_scores.std():.4f}")
    print(f"  Per-fold: {[round(s, 4) for s in fold_scores]}")
    print(f"  Comparison: RNA-seq-only MLP baseline = 0.8248 +/- 0.0234")


if __name__ == "__main__":
    main()
