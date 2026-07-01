"""
check_partial_missingness.py
Diagnostic only — does NOT write final dataset files.
Computes how many patients are recoverable under a "≥K of 5 modalities"
relaxation, for K = 5, 4, 3, 2, so we can see the real trade-off curve
before committing to a missingness threshold.

Modalities counted: rnaseq, mirna, methylation, mutations, PAM50(clinical label)
PAM50 label is treated as mandatory in all scenarios — a sample with no
label cannot be used for supervised training regardless of modality coverage.
"""

import pandas as pd
from pathlib import Path

PAM50_MAP = {
    "BRCA_Normal": 0, "BRCA_LumA": 1, "BRCA_LumB": 2,
    "BRCA_Her2": 3, "BRCA_Basal": 4,
}

def to_patient_id(tcga_sample_id):
    parts = tcga_sample_id.split("-")
    return "-".join(parts[:3])

def main():
    mapping_df = pd.read_csv("data/uuid_to_sample.csv")

    modality_patients = {}
    for mod in mapping_df["modality"].unique():
        sub = mapping_df[mapping_df["modality"] == mod]
        tumor_sub = sub[sub["sample_type"] == "Primary Tumor"]
        if len(tumor_sub) > 0:
            sub = tumor_sub
        modality_patients[mod] = set(
            to_patient_id(s) for s in sub["sample_id"].unique())

    pam50_df  = pd.read_csv("data/raw/clinical_pam50/pam50_labels.csv",
                            index_col="patient_id")
    pam50_ids = set(pam50_df.index)

    # Universe: every patient with a PAM50 label (mandatory)
    # plus their per-modality presence flags
    all_patients = pam50_ids
    print(f"Universe (PAM50-labeled patients): {len(all_patients)}")

    rows = []
    for p in all_patients:
        row = {"patient_id": p}
        n_present = 0
        for mod in ["rnaseq", "mirna", "methylation", "mutations"]:
            present = p in modality_patients.get(mod, set())
            row[mod] = present
            n_present += int(present)
        row["n_omics_present"] = n_present
        row["subtype"] = pam50_df.loc[p, "subtype"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("patient_id")
    df["label"] = df["subtype"].map(PAM50_MAP)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    names = {0:"Normal",1:"LumA",2:"LumB",3:"HER2",4:"TNBC"}

    print("\n" + "=" * 70)
    print("Recoverable N under '≥K of 4 omics modalities present' relaxation")
    print("(PAM50 label always required; clinical/IHC not counted here)")
    print("=" * 70)

    for k in [4, 3, 2, 1]:
        subset = df[df["n_omics_present"] >= k]
        vc = subset["label"].value_counts().sort_index()
        min_n = vc.min() if len(vc) == 5 else 0
        min_class = names.get(vc.idxmin(), "MISSING_CLASS") if len(vc) == 5 else "N/A"
        val_fold_n = min_n / 5

        print(f"\n  K >= {k}  (at least {k} of 4 omics modalities)")
        print(f"    Total patients: {len(subset)}")
        for cls in range(5):
            n = vc.get(cls, 0)
            print(f"      {names[cls]:10s}: {n:>4d}")
        print(f"    Rarest class: {min_class} (N={min_n})  "
              f"-> val-fold N = {val_fold_n:.1f}  "
              f"{'PASS' if val_fold_n >= 30 else 'FAIL'}")

    # Which modality combination is most limiting at K>=3?
    print("\n" + "=" * 70)
    print("Modality presence breakdown (all PAM50-labeled patients)")
    print("=" * 70)
    for mod in ["rnaseq", "mirna", "methylation", "mutations"]:
        n = df[mod].sum()
        print(f"  {mod:15s}: {n}/{len(df)} patients ({100*n/len(df):.1f}%)")

if __name__ == "__main__":
    main()
