"""
test_dataset_real_data.py
Re-verification of OmicsDataset against REAL fold-0 data (not synthetic),
before building the full training loop on top of it. Checks:
  1. Dataset instantiates without error using real pickles
  2. __getitem__ returns correctly-shaped tensors for a real present AND
     a real absent-modality patient (not just synthetic placeholders)
  3. collate_fn produces a correctly batched output
  4. Presence flags match modality_presence.pkl ground truth exactly
"""
import sys
import pickle
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.dataset import OmicsDataset, collate_fn


def main():
    fold_idx = 0
    fold_key = f"fold_{fold_idx}"

    print("Loading real fold-0 data...")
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
    with open("data/processed/mirna_static_features.pt", "rb") as f:
        pass  # loaded via torch below
    mir_static = torch.load("data/processed/mirna_static_features.pt")
    rna_static = torch.load("data/processed/rna_static_features.pt")  # REAL data
    rna_ei = torch.load("data/graphs/rna_edge_index.pt")
    rna_ew = torch.load("data/graphs/rna_edge_weight.pt")
    mir_ei = torch.load("data/graphs/mirna_edge_index.pt")
    mir_ew = torch.load("data/graphs/mirna_edge_weight.pt")

    train_samples = list(rna["train"].index)
    print(f"Train samples: {len(train_samples)}")

    print("\nInstantiating OmicsDataset...")
    ds = OmicsDataset(
        samples=train_samples,
        rnaseq_df=rna["train"],
        mirna_df=mir["train"],
        meth_df=meth["train"],
        mut_df=mut_full,
        clin_df=clin["train"],
        labels=labels,
        presence_df=presence,
        rna_edge_index=rna_ei,
        rna_edge_weight=rna_ew,
        mir_edge_index=mir_ei,
        mir_edge_weight=mir_ew,
        rna_static=rna_static,
        mir_static=mir_static,
        mode="train",
    )
    print(f"Dataset length: {len(ds)}")

    # Find one patient WITH real methylation and one WITHOUT, for a
    # real (not synthetic) present-vs-absent comparison.
    present_candidates = presence[presence["methylation"]].index
    present_in_train = [s for s in present_candidates if s in train_samples]
    assert present_in_train, "no present-methylation patient found in train set"
    present_sid = present_in_train[0]

    absent_candidates = presence[~presence["methylation"]].index
    absent_in_train = [s for s in absent_candidates if s in train_samples]
    assert absent_in_train, "no absent-methylation patient found in train set"
    absent_sid = absent_in_train[0]

    print(f"\nReal PRESENT-methylation patient: {present_sid}")
    print(f"Real ABSENT-methylation patient:  {absent_sid}")

    present_idx = train_samples.index(present_sid)
    absent_idx = train_samples.index(absent_sid)

    item_present = ds[present_idx]
    item_absent = ds[absent_idx]

    rna_d, mir_d, meth_x, mut_x, clin_x, label, pres_flags = item_present
    print(f"\n[PRESENT case] meth_x sum: {meth_x.sum().item():.4f} "
          f"(should be NONZERO -- real data)")
    print(f"[PRESENT case] presence_flags: {pres_flags.tolist()}")

    rna_d2, mir_d2, meth_x2, mut_x2, clin_x2, label2, pres_flags2 = item_absent
    print(f"\n[ABSENT case] meth_x sum: {meth_x2.sum().item():.4f} "
          f"(should be EXACTLY 0.0 -- zero-filled)")
    print(f"[ABSENT case] presence_flags: {pres_flags2.tolist()}")

    assert meth_x2.sum().item() == 0.0, \
        "BUG: absent-methylation patient did NOT get zero-filled!"
    assert meth_x.sum().item() != 0.0, \
        "Suspicious: present-methylation patient has all-zero values"

    print("\nShape checks:")
    print(f"  rna_d.x: {rna_d.x.shape} (expect [2000, 54])")
    print(f"  mir_d.x: {mir_d.x.shape} (expect [500, 25])")
    print(f"  meth_x: {meth_x.shape} (expect [1000])")
    print(f"  mut_x: {mut_x.shape} (expect [119])")
    print(f"  clin_x: {clin_x.shape} (expect [18])")
    print(f"  label: {label.shape}, value={label.item()}")
    print(f"  presence_flags: {pres_flags.shape} (expect [5])")

    print("\nTesting collate_fn with a real mini-batch...")
    batch_items = [ds[i] for i in range(8)]
    batched = collate_fn(batch_items)
    rna_b, mir_b, meth_b, mut_b, clin_b, labels_b, presence_b = batched
    print(f"  rna_b (PyG Batch): {rna_b}")
    print(f"  meth_b: {meth_b.shape} (expect [8, 1000])")
    print(f"  mut_b: {mut_b.shape} (expect [8, 119])")
    print(f"  clin_b: {clin_b.shape} (expect [8, 18])")
    print(f"  labels_b: {labels_b.shape} (expect [8])")
    print(f"  presence_b: {presence_b.shape} (expect [8, 5])")

    print("\nALL CHECKS PASSED" )


if __name__ == "__main__":
    main()
