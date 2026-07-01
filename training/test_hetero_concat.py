"""
test_hetero_concat.py
Decisive test, same logic as the earlier RNA-GAT concatenation test: train
MLP (flat features, global view) and the minimal hetero graph (PPI+CpG,
local/sparse view) independently on fold 0, freeze both, concatenate their
embeddings, train a small head on the concatenation. Isolates whether the
heterogeneous graph structure adds complementary signal on top of what the
flat MLP already captures, rather than asking the graph to fully replace
global context it was never given access to (the confound in the standalone
hetero-only test, which scored 0.4823 vs MLP's 0.8324).

Reuses MLPEmbed, train_mlp, ConcatHead, train_concat_head from
test_rna_concat.py, and MiniHeteroClassifier, build_hetero_data, make_batches
from test_hetero_minimal.py -- no duplicated architecture code.
"""
import pickle
import sys
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rna_concat import MLPEmbed, train_mlp, ConcatHead, train_concat_head
from test_hetero_minimal import MiniHeteroClassifier, build_hetero_data, make_batches

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FOLD = 0


def train_hetero(train_data, y_train, val_data, y_val, n_epochs=100, patience=15, bs=16):
    import torch.nn as nn
    from sklearn.metrics import f1_score

    model = MiniHeteroClassifier().to(DEVICE)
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
            logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        model.eval()
        val_preds, val_idx_all = [], []
        with torch.no_grad():
            for batch, y, batch_idx in make_batches(val_data, y_val, bs, shuffle=False):
                batch = batch.to(DEVICE)
                logits = model(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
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
    print(f"  Hetero best val macro-F1: {best_f1:.4f} (epochs trained: {epoch+1})")
    return model


def extract_hetero_embeddings(model, data_list, bs=16):
    model.eval()
    embs, order = [], []
    dummy_y = np.zeros(len(data_list), dtype=np.int64)
    with torch.no_grad():
        for batch, _, batch_idx in make_batches(data_list, dummy_y, bs, shuffle=False):
            batch = batch.to(DEVICE)
            emb = model.encoder(batch.x_dict, batch.edge_index_dict, batch['gene'].batch)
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

    gene_ppi_ei = torch.load("data/graphs/rna_edge_index.pt")
    gene_cpg_ei_raw = torch.load(f"data/graphs/gene_cpg_edge_index_fold{FOLD}.pt")
    cpg_gene_ei = torch.stack([gene_cpg_ei_raw[1], gene_cpg_ei_raw[0]])

    train_samples = sorted(set(rna["train"].index) & set(meth["train"].index))
    val_samples = sorted(set(rna["val"].index) & set(meth["val"].index))
    y_train = labels.loc[train_samples].values.astype(np.int64)
    y_val = labels.loc[val_samples].values.astype(np.int64)

    X_train = rna["train"].loc[train_samples].values.astype(np.float32)
    X_val = rna["val"].loc[val_samples].values.astype(np.float32)
    in_dim = X_train.shape[1]

    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}\n")

    print("Step 1: training MLP (should reproduce ~0.8324 for fold 0)...")
    mlp_model = train_mlp(X_train, y_train, X_val, y_val, in_dim)
    with torch.no_grad():
        mlp_X_train_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        mlp_X_val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
        _, mlp_emb_train = mlp_model(mlp_X_train_t, return_embedding=True)
        _, mlp_emb_val = mlp_model(mlp_X_val_t, return_embedding=True)
    mlp_emb_train, mlp_emb_val = mlp_emb_train.cpu(), mlp_emb_val.cpu()

    print("\nStep 2: training minimal hetero graph (should reproduce ~0.4823)...")
    train_hetero_data = [build_hetero_data(rna["train"].loc[s].values, meth["train"].loc[s].values,
                                            gene_ppi_ei, cpg_gene_ei) for s in train_samples]
    val_hetero_data = [build_hetero_data(rna["val"].loc[s].values, meth["val"].loc[s].values,
                                          gene_ppi_ei, cpg_gene_ei) for s in val_samples]
    hetero_model = train_hetero(train_hetero_data, y_train, val_hetero_data, y_val)
    hetero_emb_train = extract_hetero_embeddings(hetero_model, train_hetero_data)
    hetero_emb_val = extract_hetero_embeddings(hetero_model, val_hetero_data)

    print(f"\nMLP embedding dim: {mlp_emb_train.shape[1]}, Hetero embedding dim: {hetero_emb_train.shape[1]}")

    print("\nStep 3: training small head on CONCATENATED frozen embeddings...")
    concat_train = torch.cat([mlp_emb_train, hetero_emb_train], dim=1)
    concat_val = torch.cat([mlp_emb_val, hetero_emb_val], dim=1)
    concat_f1, concat_pred = train_concat_head(
        concat_train, y_train, concat_val, y_val, concat_train.shape[1]
    )

    print(f"\n{'='*60}")
    print("FINAL COMPARISON (fold 0)")
    print(f"{'='*60}")
    print(f"  MLP alone (reference)                    : 0.8324")
    print(f"  Minimal hetero graph alone (reference)    : 0.4823")
    print(f"  Concatenated MLP+hetero embedding -> head : {concat_f1:.4f}")
    print(f"\nPer-class report (concatenated):")
    print(classification_report(
        y_val, concat_pred,
        labels=list(CLASS_NAMES.keys()), target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
