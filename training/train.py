"""
train.py
Full OmicsFusionBRCA training loop.

Supports:
  --imbalance_mode {weighted_loss, weighted_sampler}  -- compare both
  --fold {0,1,2,3,4}  -- single fold for now, loop externally for full CV
  --smoke_test  -- tiny subset, few epochs, CPU-friendly, for fast
                   sanity-checking before a real PBS GPU submission

Reuses OmicsDataset/collate_fn (re-verified against real data this
session) and OmicsFusionBRCA (verified via synthetic forward/backward
pass, edge_dim bug fixed this session).
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score, classification_report

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.dataset import OmicsDataset, collate_fn
from models.omicsfusion import OmicsFusionBRCA

N_CLASSES = 5
CLASS_NAMES = {0: "Normal", 1: "LumA", 2: "LumB", 3: "Her2", 4: "Basal"}


def load_fold(fold_idx, smoke_test=False, no_graph_ablation=False):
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
        mut_full = pickle.load(f)
    with open("data/labels.pkl", "rb") as f:
        labels = pickle.load(f)
    with open("data/modality_presence.pkl", "rb") as f:
        presence = pickle.load(f)

    rna_static = torch.load("data/processed/rna_static_features.pt")
    mir_static = torch.load("data/processed/mirna_static_features.pt")
    rna_ei = torch.load("data/graphs/rna_edge_index.pt")
    rna_ew = torch.load("data/graphs/rna_edge_weight.pt")
    mir_ei = torch.load("data/graphs/mirna_edge_index.pt")
    mir_ew = torch.load("data/graphs/mirna_edge_weight.pt")

    if no_graph_ablation:
        print("  [ABLATION] Replacing RNA/miRNA edges with EMPTY graphs "
              "-- GATv2Conv degenerates to per-node linear transform")
        rna_ei = torch.zeros((2, 0), dtype=torch.long)
        rna_ew = torch.zeros(0, dtype=torch.float)
        mir_ei = torch.zeros((2, 0), dtype=torch.long)
        mir_ew = torch.zeros(0, dtype=torch.float)

    train_samples = list(rna["train"].index)
    val_samples = list(rna["val"].index)

    if smoke_test:
        train_samples = train_samples[:24]
        val_samples = val_samples[:16]
        print(f"  [SMOKE TEST] truncated to {len(train_samples)} train / "
              f"{len(val_samples)} val samples")

    common_kwargs = dict(
        rnaseq_df=rna["train"], mirna_df=mir["train"],
        meth_df=meth["train"], mut_df=mut_full, clin_df=clin["train"],
        labels=labels, presence_df=presence,
        rna_edge_index=rna_ei, rna_edge_weight=rna_ew,
        mir_edge_index=mir_ei, mir_edge_weight=mir_ew,
        rna_static=rna_static, mir_static=mir_static,
    )

    train_ds = OmicsDataset(samples=train_samples, mode="train", **common_kwargs)

    # NOTE: val split must use the VAL dataframes, not train -- separate
    # kwargs dict to avoid silently evaluating on train-split values.
    val_kwargs = dict(common_kwargs)
    val_kwargs["rnaseq_df"] = rna["val"]
    val_kwargs["mirna_df"] = mir["val"]
    val_kwargs["meth_df"] = meth["val"]
    val_kwargs["clin_df"] = clin["val"]
    val_ds = OmicsDataset(samples=val_samples, mode="val", **val_kwargs)

    return train_ds, val_ds


def make_dataloaders(train_ds, val_ds, batch_size, imbalance_mode):
    if imbalance_mode == "weighted_sampler":
        labels_arr = train_ds.y.values
        class_counts = np.bincount(labels_arr, minlength=N_CLASSES)
        class_weights_per_sample = (1.0 / np.maximum(class_counts, 1))[labels_arr]
        sampler = WeightedRandomSampler(
            weights=class_weights_per_sample,
            num_samples=len(labels_arr),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn,
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def get_class_weights(train_ds, device):
    labels_arr = train_ds.y.values
    class_counts = np.bincount(labels_arr, minlength=N_CLASSES)
    weights = (1.0 / np.maximum(class_counts, 1)) * len(labels_arr) / N_CLASSES
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for rna_b, mir_b, meth_b, mut_b, clin_b, labels_b, presence_b in loader:
            rna_b = rna_b.to(device)
            mir_b = mir_b.to(device)
            meth_b = meth_b.to(device)
            mut_b = mut_b.to(device)
            clin_b = clin_b.to(device)
            labels_b = labels_b.to(device)

            if train:
                optimizer.zero_grad()

            logits, _ = model(
                rna_b.x, rna_b.edge_index, rna_b.edge_attr, rna_b.batch,
                mir_b.x, mir_b.edge_index, mir_b.edge_attr, mir_b.batch,
                meth_b, mut_b, clin_b,
                training=train,
            )
            loss = criterion(logits, labels_b)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels_b.size(0)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels_b.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    avg_loss = total_loss / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, macro_f1, acc, all_labels, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--imbalance_mode", choices=["weighted_loss", "weighted_sampler"],
                        default="weighted_loss")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout_cls", type=float, default=0.4)
    parser.add_argument("--modal_dropout_p", type=float, default=0.15)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--no_graph_ablation", action="store_true",
                        help="Replace RNA/miRNA edges with empty graphs "
                             "(GATv2Conv degenerates to per-node linear) "
                             "to isolate whether sparse graph structure "
                             "is helping or hurting, independent of "
                             "regularization changes.")
    args = parser.parse_args()

    if args.smoke_test:
        args.n_epochs = 3
        args.batch_size = 4
        print("=== SMOKE TEST MODE: 3 epochs, batch_size=4, truncated data ===")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"\nLoading fold {args.fold} data...")
    t0 = time.time()
    train_ds, val_ds = load_fold(args.fold, smoke_test=args.smoke_test,
                                   no_graph_ablation=args.no_graph_ablation)
    print(f"  Loaded in {time.time()-t0:.1f}s "
          f"(train={len(train_ds)}, val={len(val_ds)})")

    train_loader, val_loader = make_dataloaders(
        train_ds, val_ds, args.batch_size, args.imbalance_mode
    )

    print(f"\nInstantiating OmicsFusionBRCA...")
    model = OmicsFusionBRCA(
        clin_in_dim=18,
        dropout_cls=args.dropout_cls,
        modal_dropout_p=args.modal_dropout_p,
    ).to(device)
    model.count_parameters()

    if args.imbalance_mode == "weighted_loss":
        class_weights = get_class_weights(train_ds, device)
        print(f"  Class weights: {class_weights.cpu().numpy()}")
    else:
        class_weights = None
        print(f"  Using weighted sampler instead of weighted loss "
              f"(uniform class weights in loss)")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1 = -1
    best_state = None
    epochs_no_improve = 0

    print(f"\nTraining for up to {args.n_epochs} epochs "
          f"(patience={args.patience})...")
    for epoch in range(args.n_epochs):
        t0 = time.time()
        train_loss, train_f1, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_f1, val_acc, val_labels, val_preds = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )
        elapsed = time.time() - t0

        print(f"  Epoch {epoch+1:3d}/{args.n_epochs}  "
              f"train_loss={train_loss:.4f} train_f1={train_f1:.4f}  "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    _, final_f1, final_acc, final_labels, final_preds = run_epoch(
        model, val_loader, criterion, optimizer, device, train=False
    )

    print(f"\n{'='*60}")
    print(f"FINAL RESULT (fold {args.fold}, {args.imbalance_mode})")
    print(f"{'='*60}")
    print(f"  Best val macro-F1: {final_f1:.4f}")
    print(f"  Best val accuracy: {final_acc:.4f}")
    print(f"\nPer-class report:")
    print(classification_report(
        final_labels, final_preds,
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    if not args.smoke_test:
        Path("results").mkdir(exist_ok=True)
        out_path = f"results/train_fold{args.fold}_{args.imbalance_mode}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump({
                "fold": args.fold, "imbalance_mode": args.imbalance_mode,
                "best_val_f1": final_f1, "best_val_acc": final_acc,
                "y_val": final_labels, "y_pred": final_preds,
            }, f)
        print(f"\nSaved: {out_path}")

        Path("checkpoints").mkdir(exist_ok=True)
        ckpt_path = f"checkpoints/fold{args.fold}_{args.imbalance_mode}.pt"
        torch.save({
            "model_state_dict": best_state,
            "fold": args.fold,
            "imbalance_mode": args.imbalance_mode,
            "best_val_f1": final_f1,
            "best_val_acc": final_acc,
            "args": vars(args),
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
