"""
test_modality_subset.py
Cheap ablation: ALL_CONCAT scored worse than rnaseq_only in 4/5 folds
(0.8101 vs 0.8433 mean). clinical_only (0.2202) and mutations_only (0.2691)
are near-chance for 5-class PAM50 -- likely diluting the strong RNA-seq
signal when naively concatenated. This test drops both and checks whether
RNA-seq + miRNA + methylation alone beats rnaseq_only.

Reuses load_fold_data, build_feature_matrix, train_and_eval directly from
baseline_mlp.py -- no duplicated logic, no changes to the original file.
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_mlp import load_fold_data, build_feature_matrix, train_and_eval, MODALITY_DIMS

CONFIG_NAME = "rna_mirna_meth_concat"
MODALITIES = ["rnaseq", "mirna", "methylation"]


def main():
    print(f"Testing config: {CONFIG_NAME} = {MODALITIES}\n")
    results = []
    for fold_idx in range(5):
        print(f"{'='*60}\nFold {fold_idx}\n{'='*60}")
        fold_data = load_fold_data(fold_idx)
        X_train, y_train = build_feature_matrix(fold_data, "train", MODALITIES)
        X_val, y_val = build_feature_matrix(fold_data, "val", MODALITIES)
        res = train_and_eval(X_train, y_train, X_val, y_val, in_dim=X_train.shape[1])
        results.append(res["macro_f1"])
        print(f"  [{CONFIG_NAME}] macro-F1={res['macro_f1']:.4f}  "
              f"acc={res['accuracy']:.4f}  epochs={res['n_epochs_trained']}  "
              f"in_dim={X_train.shape[1]}")

    mean_f1 = np.mean(results)
    std_f1 = np.std(results)
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  {CONFIG_NAME:20s} macro-F1: {mean_f1:.4f} +/- {std_f1:.4f}")
    print(f"\nReference comparisons (from baseline_mlp.py full sweep):")
    print(f"  ALL_CONCAT (all 5 modalities) : 0.8101 +/- 0.0305")
    print(f"  rnaseq_only                   : 0.8433 +/- 0.0411")
    print(f"\nVerdict: ", end="")
    if mean_f1 > 0.8433:
        print("3-modality concat BEATS rnaseq_only -- naive concatenation is "
              "fine once noise modalities are dropped. No need for attention "
              "fusion. Use this 3-modality concat architecture for the retrain.")
    elif mean_f1 > 0.8101:
        print("3-modality concat beats ALL_CONCAT but still trails rnaseq_only "
              "-- dropping clinical/mutations helped, but miRNA/methylation "
              "still dilute RNA-seq signal under naive concatenation. "
              "Attention/gating fusion is justified to test next.")
    else:
        print("3-modality concat does not beat ALL_CONCAT either -- the "
              "dilution problem is not just about which modalities are "
              "included, naive concatenation itself is the issue. "
              "Attention/gating fusion is the next test.")


if __name__ == "__main__":
    main()
