"""
baseline_mlp.py
Non-graph baseline for OmicsFusion-BRCA: plain MLPs on concatenated and
per-modality features, evaluated across all 5 CV folds.

Purpose: establish whether GATv2 message-passing earns its complexity
over a no-graph baseline, given empirically poor RNA/miRNA graph
connectivity found this session (RNA: 65-80% isolated depending on
STRING confidence; miRNA: 40.8% isolated even after a statistically
justified threshold). Also reports per-modality performance to see
which modalities carry independent signal.

Uses the SAME 5-fold CV splits already established for rnaseq/
methylation/mirna/clinical preprocessing, so results are directly
comparable to the eventual full GNN model -- no split-related confound.

Modalities: rnaseq (2000), mirna (500), methylation (1000), mutations
(119, presence-gated), clinical (18). Missing mutations/methylation/mirna
per patient are zero-filled (matching the same mechanism as dataset.py's
modality_presence-driven zero-embedding), not silently imputed with real-
looking values.

PRIMARY METRIC: macro-F1, not accuracy -- PAM50 class distribution is
known to be imbalanced (confirmed empirically: LumA=497/978 (50.8%),
LumB=196, Basal=171, Her2=78, Normal=36 (3.7%)). A trivial "always
predict LumA" classifier would score 50.8% accuracy, making raw accuracy
a misleading headline number.
"""

import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}

MODALITY_DIMS = {
    "rnaseq": 2000,
    "mirna": 500,
    "methylation": 1000,
    "mutations": 119,
    "clinical": 18,
}


def load_fold_data(fold_idx):
    """Loads all 5 modalities + labels + presence for one fold.
    Returns dict with train/val DataFrames per modality, label Series,
    and presence DataFrame, all aligned to the same patient index."""
    fold_key = f"fold_{fold_idx}"

    with open("data/processed/rnaseq_processed.pkl", "rb") as f:
        rna = pickle.load(f)[fold_key]
    with open("data/processed/mirna_processed.pkl", "rb") as f:
        mir = pickle.load(f)[fold_key]
    with open("data/processed/methylation_processed.pkl", "rb") as f:
        meth = pickle.load(f)[fold_key]
    with open("data/processed/clinical_processed.pkl", "rb") as f:
        clin = pickle.load(f)[fold_key]
    with open("data/processed/mutations_processed.pkl", "rb") as f:
        mut_full = pickle.load(f)  # flat DataFrame, not fold-split
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)
    with open("data/modality_presence.pkl", "rb") as f:
        presence = pickle.load(f)

    train_idx = rna["train"].index
    val_idx = rna["val"].index

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "rnaseq": {"train": rna["train"], "val": rna["val"]},
        "mirna": {"train": mir["train"], "val": mir["val"]},
        "methylation": {"train": meth["train"], "val": meth["val"]},
        "clinical": {"train": clin["train"], "val": clin["val"]},
        "mutations_full": mut_full,  # not fold-split, index into it directly
        "labels": labels,
        "presence": presence,
    }


def build_feature_matrix(fold_data, split, modalities):
    """Builds [N, sum(dims)] feature matrix for the given modalities,
    zero-filling absent mutations/methylation/mirna per modality_presence.
    Returns (X, y) as numpy arrays."""
    idx = fold_data[f"{split}_idx"]
    presence = fold_data["presence"].loc[idx]
    labels = fold_data["labels"].loc[idx]

    parts = []
    for mod in modalities:
        dim = MODALITY_DIMS[mod]
        if mod == "mutations":
            # not fold-split -- look up directly, zero-fill if absent
            mut_full = fold_data["mutations_full"]
            rows = []
            for sid in idx:
                if presence.loc[sid, "mutations"] and sid in mut_full.index:
                    rows.append(mut_full.loc[sid].values)
                else:
                    rows.append(np.zeros(dim))
            arr = np.stack(rows).astype(np.float32)
        elif mod == "clinical":
            # always present by design -- no zero-fill branch needed
            arr = fold_data["clinical"][split].loc[idx].values.astype(np.float32)
        else:
            # rnaseq (always present, mandatory anchor), mirna, methylation
            mod_df = fold_data[mod][split]
            rows = []
            for sid in idx:
                if mod == "rnaseq" or presence.loc[sid, mod]:
                    rows.append(mod_df.loc[sid].values)
                else:
                    rows.append(np.zeros(dim))
            arr = np.stack(rows).astype(np.float32)
        parts.append(arr)

    X = np.concatenate(parts, axis=1)
    y = labels.values.astype(np.int64)
    return X, y


class MLP(nn.Module):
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

    def forward(self, x):
        return self.net(x)


def train_and_eval(X_train, y_train, X_val, y_val, in_dim,
                    n_epochs=100, lr=1e-3, patience=15, seed=42):
    torch.manual_seed(seed)
    model = MLP(in_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # class-weighted loss given known PAM50 imbalance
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
            val_logits = model(X_val_t)
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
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
        val_pred = model(X_val_t).argmax(dim=1).cpu().numpy()

    return {
        "macro_f1": f1_score(y_val, val_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_val, val_pred),
        "y_val": y_val,
        "y_pred": val_pred,
        "n_epochs_trained": epoch + 1,
    }


def main():
    all_modalities = list(MODALITY_DIMS.keys())

    configs = {
        "ALL_CONCAT": all_modalities,
        "rnaseq_only": ["rnaseq"],
        "mirna_only": ["mirna"],
        "methylation_only": ["methylation"],
        "mutations_only": ["mutations"],
        "clinical_only": ["clinical"],
    }

    results = {name: [] for name in configs}

    for fold_idx in range(5):
        print(f"\n{'='*60}\nFold {fold_idx}\n{'='*60}")
        fold_data = load_fold_data(fold_idx)

        for name, modalities in configs.items():
            X_train, y_train = build_feature_matrix(fold_data, "train", modalities)
            X_val, y_val = build_feature_matrix(fold_data, "val", modalities)
            in_dim = X_train.shape[1]

            res = train_and_eval(X_train, y_train, X_val, y_val, in_dim)
            results[name].append(res)
            print(f"  [{name:18s}] macro-F1={res['macro_f1']:.4f}  "
                  f"acc={res['accuracy']:.4f}  "
                  f"epochs={res['n_epochs_trained']}  "
                  f"in_dim={in_dim}")

    print(f"\n{'='*60}\nSUMMARY (mean +/- std across 5 folds)\n{'='*60}")
    for name in configs:
        f1s = [r["macro_f1"] for r in results[name]]
        accs = [r["accuracy"] for r in results[name]]
        print(f"  {name:18s}  macro-F1: {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}  "
              f"acc: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    print(f"\n{'='*60}\nPer-class report (ALL_CONCAT, fold 0, for reference)\n{'='*60}")
    r0 = results["ALL_CONCAT"][0]
    print(classification_report(
        r0["y_val"], r0["y_pred"],
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    Path("results").mkdir(exist_ok=True)
    with open("results/baseline_mlp_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print("\nSaved: results/baseline_mlp_results.pkl")


if __name__ == "__main__":
    main()
