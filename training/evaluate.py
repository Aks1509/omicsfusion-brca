"""
evaluate.py
Evaluation metrics: macro-F1, per-class F1, AUC-ROC, ECE.
"""

import torch
import numpy as np
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score,
    classification_report
)


CLASS_NAMES = ["Normal", "LumA", "LumB", "HER2", "TNBC"]


def compute_ece(probs, labels, n_bins=10):
    """
    Expected Calibration Error (ECE).
    probs:  [N, C] softmax probabilities
    labels: [N] integer ground truth
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct     = (predictions == labels).astype(float)

    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        acc  = correct[mask].mean()
        conf = confidences[mask].mean()
        ece += mask.mean() * abs(acc - conf)

    return float(ece)


def evaluate(model, loader, device, return_preds=False):
    """
    Run evaluation on a DataLoader.
    Returns dict of metrics.
    """
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            rna_b, mir_b, meth, mut, clin, labels = batch

            # Move to device
            rna_b  = rna_b.to(device)
            mir_b  = mir_b.to(device)
            meth   = meth.to(device)
            mut    = mut.to(device)
            clin   = clin.to(device)
            labels = labels.to(device)

            logits, _ = model(
                rna_b.x, rna_b.edge_index, rna_b.edge_attr, rna_b.batch,
                mir_b.x, mir_b.edge_index, mir_b.edge_attr, mir_b.batch,
                meth, mut, clin,
                training=False,
            )

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    probs  = torch.softmax(all_logits, dim=1).numpy()
    preds  = all_logits.argmax(dim=1).numpy()
    labels = all_labels.numpy()

    # ── Metrics ───────────────────────────────────────────────────
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    accuracy = accuracy_score(labels, preds)
    per_class_f1 = f1_score(labels, preds, average=None,
                             zero_division=0, labels=list(range(5)))
    ece = compute_ece(probs, labels)

    # AUC-ROC (one-vs-rest)
    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr",
                            average="macro")
    except ValueError:
        auc = float("nan")   # fails if a class has no samples

    metrics = {
        "macro_f1":    macro_f1,
        "accuracy":    accuracy,
        "auc_roc":     auc,
        "ece":         ece,
        "per_class_f1": {
            CLASS_NAMES[i]: float(per_class_f1[i])
            for i in range(len(per_class_f1))
        }
    }

    if return_preds:
        metrics["probs"]  = probs
        metrics["preds"]  = preds
        metrics["labels"] = labels

    return metrics


def print_metrics(metrics, prefix=""):
    print(f"\n{prefix}Results:")
    print(f"  Macro F1:  {metrics['macro_f1']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
    print(f"  ECE:       {metrics['ece']:.4f}")
    print(f"  Per-class F1:")
    for cls, f1 in metrics["per_class_f1"].items():
        bar = "█" * int(f1 * 20)
        print(f"    {cls:10s}: {f1:.4f}  {bar}")
