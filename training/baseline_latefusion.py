"""
baseline_latefusion.py
Late-fusion baseline: small per-modality encoder MLPs -> concatenate
learned embeddings -> shared classifier head.

Purpose: isolate whether ALL_CONCAT's failure to beat rnaseq_only
(confirmed empirically: ALL_CONCAT macro-F1=0.8166 vs rnaseq_only=0.8248
across 5 folds) is due to (a) the other modalities genuinely carrying no
independent signal for PAM50, or (b) naive flat-concatenation being a
poor fusion method for heterogeneous-scale features. This sits between
the flat-MLP baseline and the full cross-modal-attention GNN in
complexity -- a clean intermediate test before committing to the full
architecture.

Reuses load_fold_data/build_feature_matrix from baseline_mlp.py (same
fold splits, same zero-fill mechanism, same modality dims) so results
are directly comparable -- no split-related confound.
"""

import pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_mlp import (
    load_fold_data, build_feature_matrix, MODALITY_DIMS,
    N_CLASSES, CLASS_NAMES, DEVICE
)

EMBED_DIM = 64


class ModalityEncoder(nn.Module):
    """Small per-modality encoder -> fixed-size embedding."""
    def __init__(self, in_dim, embed_dim=EMBED_DIM, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class LateFusionModel(nn.Module):
    """One small encoder per modality, concatenate embeddings, shared
    classifier head. Simpler than cross-modal attention, but learns
    per-modality representations before fusion -- unlike flat concat."""
    def __init__(self, modality_dims, embed_dim=EMBED_DIM,
                 n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        self.encoders = nn.ModuleDict({
            mod: ModalityEncoder(dim, embed_dim)
            for mod, dim in modality_dims.items()
        })
        fused_dim = embed_dim * len(modality_dims)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, modality_inputs):
        """modality_inputs: dict {mod_name: [B, dim] tensor}"""
        embeddings = [self.encoders[mod](modality_inputs[mod])
                      for mod in self.modalities]
        fused = torch.cat(embeddings, dim=1)
        return self.classifier(fused)


def build_modality_dict(fold_data, split, modalities):
    """Like build_feature_matrix but returns a dict of separate arrays
    per modality instead of one concatenated matrix."""
    idx = fold_data[f"{split}_idx"]
    presence = fold_data["presence"].loc[idx]
    labels = fold_data["labels"].loc[idx]

    out = {}
    for mod in modalities:
        dim = MODALITY_DIMS[mod]
        if mod == "mutations":
            mut_full = fold_data["mutations_full"]
            rows = []
            for sid in idx:
                if presence.loc[sid, "mutations"] and sid in mut_full.index:
                    rows.append(mut_full.loc[sid].values)
                else:
                    rows.append(np.zeros(dim))
            out[mod] = np.stack(rows).astype(np.float32)
        elif mod == "clinical":
            out[mod] = fold_data["clinical"][split].loc[idx].values.astype(np.float32)
        else:
            mod_df = fold_data[mod][split]
            rows = []
            for sid in idx:
                if mod == "rnaseq" or presence.loc[sid, mod]:
                    rows.append(mod_df.loc[sid].values)
                else:
                    rows.append(np.zeros(dim))
            out[mod] = np.stack(rows).astype(np.float32)

    y = labels.values.astype(np.int64)
    return out, y


def train_and_eval_latefusion(train_dict, y_train, val_dict, y_val,
                                n_epochs=100, lr=1e-3, patience=15, seed=42):
    torch.manual_seed(seed)
    model = LateFusionModel(MODALITY_DIMS).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_tensors = {k: torch.tensor(v, dtype=torch.float32, device=DEVICE)
                      for k, v in train_dict.items()}
    val_tensors = {k: torch.tensor(v, dtype=torch.float32, device=DEVICE)
                    for k, v in val_dict.items()}
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=DEVICE)

    best_f1 = -1
    best_state = None
    epochs_no_improve = 0

    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        logits = model(train_tensors)
        loss = criterion(logits, y_train_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(val_tensors).argmax(dim=1).cpu().numpy()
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
        val_pred = model(val_tensors).argmax(dim=1).cpu().numpy()

    return {
        "macro_f1": f1_score(y_val, val_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_val, val_pred),
        "y_val": y_val,
        "y_pred": val_pred,
        "n_epochs_trained": epoch + 1,
    }


def main():
    all_modalities = list(MODALITY_DIMS.keys())
    results = []

    for fold_idx in range(5):
        print(f"\n{'='*60}\nFold {fold_idx}\n{'='*60}")
        fold_data = load_fold_data(fold_idx)

        train_dict, y_train = build_modality_dict(fold_data, "train", all_modalities)
        val_dict, y_val = build_modality_dict(fold_data, "val", all_modalities)

        res = train_and_eval_latefusion(train_dict, y_train, val_dict, y_val)
        results.append(res)
        print(f"  [LATE_FUSION] macro-F1={res['macro_f1']:.4f}  "
              f"acc={res['accuracy']:.4f}  epochs={res['n_epochs_trained']}")

    f1s = [r["macro_f1"] for r in results]
    accs = [r["accuracy"] for r in results]
    print(f"\n{'='*60}\nSUMMARY (mean +/- std across 5 folds)\n{'='*60}")
    print(f"  LATE_FUSION  macro-F1: {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}  "
          f"acc: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    print(f"\nComparison to flat-concat baseline (from baseline_mlp.py):")
    print(f"  ALL_CONCAT (flat):   macro-F1 0.8166 +/- 0.0162")
    print(f"  rnaseq_only:         macro-F1 0.8248 +/- 0.0234")
    print(f"  LATE_FUSION (this):  macro-F1 {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

    print(f"\n{'='*60}\nPer-class report (fold 0, for reference)\n{'='*60}")
    r0 = results[0]
    print(classification_report(
        r0["y_val"], r0["y_pred"],
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    Path("results").mkdir(exist_ok=True)
    with open("results/baseline_latefusion_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print("\nSaved: results/baseline_latefusion_results.pkl")


if __name__ == "__main__":
    main()
