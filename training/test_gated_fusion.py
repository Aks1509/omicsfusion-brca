"""
test_gated_fusion.py
Decisive test: can learned per-modality gating extract real value from
miRNA/methylation while suppressing near-chance clinical/mutations signal,
beating rnaseq_only (0.8433)? Naive concatenation could not (ALL_CONCAT
0.8101, 3-modality subset 0.8194 -- both below rnaseq_only).

Architecture: each modality gets its own small MLP encoder -> shared
embed_dim. A single shared gate (Linear(embed_dim,1)) scores each modality's
embedding per-sample; softmax across modalities gives per-sample, per-
modality weights; fused = weighted sum of modality embeddings; classifier
head on top. This also yields a free interpretability artifact -- learned
modality importance weights per sample/class -- at no extra build cost.

Missing-modality handling matches the existing baseline (zero-fill via
build_feature_matrix's existing logic) -- deliberately not adding
presence-awareness here, to isolate the effect of gating vs concatenation
without an extra confound.

Reuses load_fold_data, build_feature_matrix, MODALITY_DIMS directly from
baseline_mlp.py -- no duplicated feature-construction logic.
"""
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_mlp import load_fold_data, build_feature_matrix, MODALITY_DIMS

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALL_MODALITIES = list(MODALITY_DIMS.keys())


class GatedFusionMLP(nn.Module):
    def __init__(self, modality_dims, hidden=128, embed_dim=64,
                 n_classes=N_CLASSES, dropout=0.4):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        self.encoders = nn.ModuleDict({
            mod: nn.Sequential(
                nn.Linear(dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for mod, dim in modality_dims.items()
        })
        self.gate = nn.Linear(embed_dim, 1)
        self.classifier = nn.Linear(embed_dim, n_classes)

    def forward(self, x_dict, return_weights=False):
        embs = [self.encoders[mod](x_dict[mod]) for mod in self.modalities]
        stacked = torch.stack(embs, dim=1)              # [B, n_mod, embed_dim]
        scores = self.gate(stacked)                      # [B, n_mod, 1]
        weights = torch.softmax(scores, dim=1)            # [B, n_mod, 1]
        fused = (weights * stacked).sum(dim=1)             # [B, embed_dim]
        logits = self.classifier(fused)
        if return_weights:
            return logits, weights.squeeze(-1)
        return logits


def build_modality_tensors(fold_data, split, device):
    """Returns dict {modality: [N, dim] tensor}, each built via the existing
    per-modality build_feature_matrix (so zero-fill/missing-handling matches
    the baseline exactly), plus the shared labels array."""
    x_dict = {}
    y = None
    for mod in ALL_MODALITIES:
        X, y_mod = build_feature_matrix(fold_data, split, [mod])
        x_dict[mod] = torch.tensor(X, dtype=torch.float32, device=device)
        y = y_mod  # identical across modalities, same patient order
    return x_dict, y


def train_and_eval_gated(x_train, y_train, x_val, y_val, fold_idx,
                          n_epochs=150, lr=1e-3, patience=20, seed=42):
    torch.manual_seed(seed)
    model = GatedFusionMLP(MODALITY_DIMS).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    class_counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = torch.tensor(
        (1.0 / np.maximum(class_counts, 1)) * len(y_train) / N_CLASSES,
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=DEVICE)

    best_f1 = -1
    best_state = None
    epochs_no_improve = 0
    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        logits = model(x_train)
        loss = criterion(logits, y_train_t)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val).argmax(dim=1).cpu().numpy()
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

    Path("checkpoints").mkdir(exist_ok=True)
    ckpt_path = f"checkpoints/gated_fusion_fold{fold_idx}.pt"
    torch.save({
        "model_state_dict": best_state,
        "fold": fold_idx,
        "best_val_f1": best_f1,
        "n_epochs_trained": epoch + 1,
    }, ckpt_path)
    print(f"  Saved checkpoint: {ckpt_path}")

    model.eval()
    with torch.no_grad():
        val_logits, val_weights = model(x_val, return_weights=True)
        val_pred = val_logits.argmax(dim=1).cpu().numpy()
    return {
        "macro_f1": best_f1,
        "accuracy": accuracy_score(y_val, val_pred),
        "y_pred": val_pred,
        "n_epochs_trained": epoch + 1,
        "modality_weights_mean": val_weights.mean(dim=0).cpu().numpy(),
    }


def main():
    print(f"Device: {DEVICE}")
    print(f"Modalities (in gate order): {ALL_MODALITIES}\n")

    fold_results = []
    weight_history = []
    for fold_idx in range(5):
        print(f"{'='*60}\nFold {fold_idx}\n{'='*60}")
        fold_data = load_fold_data(fold_idx)
        x_train, y_train = build_modality_tensors(fold_data, "train", DEVICE)
        x_val, y_val = build_modality_tensors(fold_data, "val", DEVICE)

        res = train_and_eval_gated(x_train, y_train, x_val, y_val, fold_idx)
        fold_results.append(res["macro_f1"])
        weight_history.append(res["modality_weights_mean"])
        print(f"  [gated_fusion] macro-F1={res['macro_f1']:.4f}  "
              f"acc={res['accuracy']:.4f}  epochs={res['n_epochs_trained']}")
        print(f"  Mean modality weights: " +
              ", ".join(f"{m}={w:.3f}" for m, w in zip(ALL_MODALITIES, res["modality_weights_mean"])))

        if fold_idx == 0:
            print("\n  Per-class report (fold 0):")
            print(classification_report(
                y_val, res["y_pred"],
                labels=list(CLASS_NAMES.keys()),
                target_names=list(CLASS_NAMES.values()),
                zero_division=0,
            ))

    mean_f1 = np.mean(fold_results)
    std_f1 = np.std(fold_results)
    mean_weights = np.mean(weight_history, axis=0)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  gated_fusion (5 modalities) macro-F1: {mean_f1:.4f} +/- {std_f1:.4f}")
    print(f"\n  Mean learned modality weights across all 5 folds:")
    for m, w in zip(ALL_MODALITIES, mean_weights):
        print(f"    {m:15s}: {w:.3f}")
    print(f"\nReference comparisons:")
    print(f"  ALL_CONCAT (naive, 5 modalities)        : 0.8101 +/- 0.0305")
    print(f"  rna_mirna_meth_concat (naive, 3 mod)    : 0.8194 +/- 0.0169")
    print(f"  rnaseq_only                             : 0.8433 +/- 0.0411")
    print(f"\nVerdict: ", end="")
    if mean_f1 > 0.8433:
        print("Gated fusion BEATS rnaseq_only -- the gating mechanism extracts "
              "real complementary value while suppressing noise modalities. "
              "Use this architecture (5 modalities, learned gating) for the "
              "full retrain.")
    elif mean_f1 > 0.8194:
        print("Gated fusion beats naive concatenation but still trails "
              "rnaseq_only -- gating helps somewhat but does not fully solve "
              "the dilution problem. Consider rnaseq_only as the safer choice "
              "unless the gap is small enough to accept for the multi-omics "
              "narrative.")
    else:
        print("Gated fusion does NOT beat naive concatenation either -- fusion "
              "sophistication (in any form tested) does not help for this "
              "task. Use rnaseq_only as the final model. This is a legitimate, "
              "citable negative result: naive concat, modality subsetting, "
              "and learned gating all failed to beat single-modality RNA-seq, "
              "consistent with PAM50 being defined directly from expression.")


if __name__ == "__main__":
    main()
