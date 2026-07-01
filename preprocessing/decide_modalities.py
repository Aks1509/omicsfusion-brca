"""
decide_modalities.py
Definitive comparison: which modality-set + K threshold gives the best
sample size, run on the ACTUAL downloaded data (not estimates).

Scenarios tested:
  A) 5 modalities (rna, mirna, meth, mut), K>=4 (strict, current default)
  B) 5 modalities, K>=3
  C) 5 modalities, K>=2
  D) 4 modalities WITHOUT mutations (rna, mirna, meth only), K>=3 (i.e. all 3 required)
  E) 4 modalities WITHOUT mutations, K>=2
  F) MOGONET-equivalent: rna, mirna, meth only, ALL 3 required (closest replication)
"""

import pandas as pd
from pathlib import Path

PAM50_MAP = {
    "BRCA_Normal": 0, "BRCA_LumA": 1, "BRCA_LumB": 2,
    "BRCA_Her2": 3, "BRCA_Basal": 4,
}
NAMES = {0:"Normal",1:"LumA",2:"LumB",3:"HER2",4:"TNBC"}

def to_patient_id(s):
    return "-".join(s.split("-")[:3])

def main():
    mapping_df = pd.read_csv("data/uuid_to_sample.csv")
    modality_patients = {}
    for mod in mapping_df["modality"].unique():
        sub = mapping_df[mapping_df["modality"] == mod]
        tumor = sub[sub["sample_type"] == "Primary Tumor"]
        if len(tumor) > 0:
            sub = tumor
        modality_patients[mod] = set(to_patient_id(s) for s in sub["sample_id"].unique())

    pam50_df = pd.read_csv("data/raw/clinical_pam50/pam50_labels.csv", index_col="patient_id")
    pam50_ids = set(pam50_df.index)

    rna   = modality_patients.get("rnaseq", set())
    mirna = modality_patients.get("mirna", set())
    meth  = modality_patients.get("methylation", set())
    mut   = modality_patients.get("mutations", set())

    def report(name, patient_set):
        common = patient_set & pam50_ids
        labels_raw = pam50_df.loc[list(common), "subtype"]
        labels_int = labels_raw.map(PAM50_MAP).dropna().astype(int)
        vc = labels_int.value_counts().sort_index()

        print(f"\n{'='*70}")
        print(f"  {name}")
        print(f"{'='*70}")
        print(f"  Total patients: {len(labels_int)}")
        for cls in range(5):
            n = vc.get(cls, 0)
            print(f"    {NAMES[cls]:10s}: {n:>4d}")
        if len(vc) == 5:
            min_n = vc.min()
            min_class = NAMES[vc.idxmin()]
            val_fold = min_n / 5
            print(f"  Rarest (5-class): {min_class} N={min_n} -> val-fold={val_fold:.1f}")
        # 4-class view (excluding Normal)
        vc4 = labels_int[labels_int != 0].value_counts().sort_index()
        if len(vc4) > 0:
            min_n4 = vc4.min()
            min_class4 = NAMES[vc4.idxmin()]
            val_fold4 = min_n4 / 5
            print(f"  Rarest (4-class, no Normal): {min_class4} N={min_n4} -> val-fold={val_fold4:.1f}")
        return len(labels_int), vc

    # ── Scenario A: 5 modalities, K>=4 (strict — current) ──────────
    strict5 = rna & mirna & meth & mut
    report("A) 5 modalities, ALL required (K=4) [current default]", strict5)

    # ── Scenario D: 4 modalities, mutations DROPPED entirely ───────
    strict4 = rna & mirna & meth
    report("D) 4 modalities, mutations DROPPED, ALL 3 required (K=3 of 3)", strict4)

    # ── Scenario F: MOGONET replication (rna+mirna+meth, all 3) ────
    # Same as D — MOGONET requires exactly these 3
    print(f"\n  NOTE: Scenario D above IS the MOGONET-equivalent cohort definition")
    print(f"  (MOGONET uses only mRNA + methylation + miRNA, all 3 required)")

    # ── Partial missingness within 4-omics universe (incl. mutations) ──
    all_patients = pam50_ids
    rows = []
    for p in all_patients:
        n = sum([p in rna, p in mirna, p in meth, p in mut])
        rows.append({"patient_id": p, "n_present": n})
    df = pd.DataFrame(rows).set_index("patient_id")

    for k in [2, 3]:
        subset_ids = set(df[df["n_present"] >= k].index)
        report(f"5-modality universe, K>={k} of 4 (partial missingness)", subset_ids)

    # ── Partial missingness WITHOUT mutations in the universe at all ──
    rows2 = []
    for p in all_patients:
        n = sum([p in rna, p in mirna, p in meth])
        rows2.append({"patient_id": p, "n_present": n})
    df2 = pd.DataFrame(rows2).set_index("patient_id")

    for k in [2]:
        subset_ids = set(df2[df2["n_present"] >= k].index)
        report(f"3-modality universe (no mutations), K>={k} of 3", subset_ids)

if __name__ == "__main__":
    main()
