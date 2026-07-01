"""
test_rna_concat.py
Decisive test for "should we keep both MLP and GAT for RNA-seq, or drop one?"

Trains the MLP (matching baseline_mlp.py's architecture/protocol exactly,
should reproduce ~0.8248) and the shallow 2-layer GAT (matching
train_rna_gat_only_diag.py, should reproduce ~0.6455) independently on the
SAME fold-0 patients. Freezes both, extracts their learned embeddings,
concatenates, and trains a small classifier head on the concatenation alone.

Three possible outcomes:
  concat_f1 > 0.8248  -> GAT embedding carries complementary signal.
                         Keep both; consider patient-similarity graph next.
  concat_f1 ~= 0.8248 -> GAT embedding is redundant with MLP. Drop GAT for
                         RNA-seq, use MLP only, move to full-model retrain.
  concat_f1 < 0.8248  -> GAT embedding actively interferes. Same conclusion
                         as above: drop it.
"""
import pickle
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.gat_encoder_diag import RNAGATEncoderShallow
from torch_geometric.data import Data, Batch

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- MLP ----
class MLPEmbed(nn.Module):
    """Matches baseline_mlp.py's MLP architecture exactly. forward() can
    optionally also return the 64-dim pre-classifier embedding."""
    def __init__(self, in_dim, hidden=128, n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x, return_embedding=False):
        emb = self.net[:8](x)
        logits = self.net[8](emb)
        if return_embedding:
            return logits, emb
        return logits


def train_mlp(X_train, y_train, X_val, y_val, in_dim,
              n_epochs=100, lr=1e-3, patience=15, seed=42):
    torch.manual_seed(seed)
    model = MLPEmbed(in_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)

    best_f1 = -1
    best_state = None
    epochs_no_improve = 0
    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).argmax(dim=1).cpu().numpy()
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    print(f"  MLP best val macro-F1: {best_f1:.4f} (epochs trained: {epoch+1})")
    return model


# ---------------------------------------------------------------- GAT ----
class RNAGATClassifierShallow(nn.Module):
    def __init__(self, rna_in_dim=54, embed_dim=128, n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.encoder = RNAGATEncoderShallow(in_dim=rna_in_dim, out_dim=embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x, edge_index, edge_weight, batch, return_embedding=False):
        emb = self.encoder(x, edge_index, edge_weight, batch)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits


def build_rna_graph_data(rna_df, rna_static, rna_mean, rna_mad, samples, rna_ei, rna_ew):
    data_list = []
    for sid in samples:
        expr = torch.tensor(rna_df.loc[sid].values, dtype=torch.float32).unsqueeze(1)
        node_x = torch.cat([expr, rna_mean.unsqueeze(1), rna_mad.unsqueeze(1), rna_static], dim=1)
        data_list.append(Data(x=node_x, edge_index=rna_ei, edge_attr=rna_ew))
    return data_list


def make_batches(data_list, labels_arr, bs, shuffle):
    idx = np.arange(len(data_list))
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, len(idx), bs):
        batch_idx = idx[i:i + bs]
        batch = Batch.from_data_list([data_list[j] for j in batch_idx])
        y = torch.tensor(labels_arr[batch_idx], dtype=torch.long)
        yield batch, y, batch_idx


def train_gat(train_data, y_train, val_data, y_val, n_epochs=100, patience=15, bs=16):
    model = RNAGATClassifierShallow().to(DEVICE)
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
    best_f1 = -1
    best_state = None
    epochs_no_improve = 0
    for epoch in range(n_epochs):
        model.train()
        for batch, y, _ in make_batches(train_data, y_train, bs, shuffle=True):
            batch, y = batch.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        model.eval()
        val_preds, val_idx_all = [], []
        with torch.no_grad():
            for batch, y, batch_idx in make_batches(val_data, y_val, bs, shuffle=False):
                batch = batch.to(DEVICE)
                logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
                val_idx_all.append(batch_idx)
        val_preds = np.concatenate(val_preds)
        val_idx_all = np.concatenate(val_idx_all)
        val_f1 = f1_score(y_val[val_idx_all], val_preds, average="macro", zero_division=0)
        scheduler.step(val_f1)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    print(f"  GAT best val macro-F1: {best_f1:.4f} (epochs trained: {epoch+1})")
    return model


def extract_gat_embeddings(model, data_list, bs=16):
    model.eval()
    embs, order = [], []
    dummy_y = np.zeros(len(data_list), dtype=np.int64)
    with torch.no_grad():
        for batch, _, batch_idx in make_batches(data_list, dummy_y, bs, shuffle=False):
            batch = batch.to(DEVICE)
            emb = model.encoder(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            embs.append(emb.cpu())
            order.append(batch_idx)
    embs = torch.cat(embs, dim=0)
    order = np.concatenate(order)
    inverse = np.argsort(order)
    return embs[inverse]


# ------------------------------------------------------------ concat head
class ConcatHead(nn.Module):
    def __init__(self, in_dim, n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_concat_head(X_train, y_train, X_val, y_val, in_dim,
                       n_epochs=100, lr=1e-3, patience=15, seed=42):
    torch.manual_seed(seed)
    model = ConcatHead(in_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    X_train_t = X_train.to(DEVICE)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
    X_val_t = X_val.to(DEVICE)
    best_f1 = -1
    best_state = None
    epochs_no_improve = 0
    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        loss = criterion(model(X_train_t), y_train_t)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).argmax(dim=1).cpu().numpy()
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_pred = model(X_val_t).argmax(dim=1).cpu().numpy()
    return best_f1, final_pred


def main():
    print(f"Device: {DEVICE}\n")
    fold_idx = 0
    fold_key = f"fold_{fold_idx}"

    with open("data/processed/rnaseq_processed.pkl", "rb") as f:
        rna = pickle.load(f)[fold_key]
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)

    rna_static = torch.load("data/processed/rna_static_features.pt")
    rna_ei = torch.load("data/graphs/rna_edge_index.pt")
    rna_ew = torch.load("data/graphs/rna_edge_weight.pt")

    train_samples = list(rna["train"].index)
    val_samples = list(rna["val"].index)
    y_train = labels.loc[train_samples].values.astype(np.int64)
    y_val = labels.loc[val_samples].values.astype(np.int64)

    X_train = rna["train"].values.astype(np.float32)
    X_val = rna["val"].values.astype(np.float32)
    in_dim = X_train.shape[1]

    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}, RNA features: {in_dim}\n")

    print("Step 1: training MLP (should reproduce ~0.8248)...")
    mlp_model = train_mlp(X_train, y_train, X_val, y_val, in_dim)
    with torch.no_grad():
        mlp_X_train_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        mlp_X_val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
        _, mlp_emb_train = mlp_model(mlp_X_train_t, return_embedding=True)
        _, mlp_emb_val = mlp_model(mlp_X_val_t, return_embedding=True)
    mlp_emb_train, mlp_emb_val = mlp_emb_train.cpu(), mlp_emb_val.cpu()

    print("\nStep 2: training shallow GAT (should reproduce ~0.6455)...")
    rna_mean = torch.tensor(rna["train"].mean(axis=0).values, dtype=torch.float32)
    rna_mad = torch.tensor(
        rna["train"].apply(lambda x: np.median(np.abs(x - np.median(x)))).values,
        dtype=torch.float32,
    )
    train_graph_data = build_rna_graph_data(rna["train"], rna_static, rna_mean, rna_mad,
                                             train_samples, rna_ei, rna_ew)
    val_graph_data = build_rna_graph_data(rna["val"], rna_static, rna_mean, rna_mad,
                                           val_samples, rna_ei, rna_ew)
    gat_model = train_gat(train_graph_data, y_train, val_graph_data, y_val)
    gat_emb_train = extract_gat_embeddings(gat_model, train_graph_data)
    gat_emb_val = extract_gat_embeddings(gat_model, val_graph_data)

    print(f"\nMLP embedding dim: {mlp_emb_train.shape[1]}, GAT embedding dim: {gat_emb_train.shape[1]}")

    print("\nStep 3: training small head on CONCATENATED frozen embeddings...")
    concat_train = torch.cat([mlp_emb_train, gat_emb_train], dim=1)
    concat_val = torch.cat([mlp_emb_val, gat_emb_val], dim=1)
    concat_f1, concat_pred = train_concat_head(
        concat_train, y_train, concat_val, y_val, concat_train.shape[1]
    )

    print(f"\n{'='*60}")
    print("FINAL COMPARISON (fold 0, RNA-seq only)")
    print(f"{'='*60}")
    print(f"  MLP alone (reference, baseline_mlp.py)   : 0.8248 +/- 0.0234")
    print(f"  Shallow GAT alone (reference, prior run) : 0.6455")
    print(f"  Concatenated MLP+GAT embedding -> head   : {concat_f1:.4f}")
    print(f"\nPer-class report (concatenated):")
    print(classification_report(
        y_val, concat_pred,
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
