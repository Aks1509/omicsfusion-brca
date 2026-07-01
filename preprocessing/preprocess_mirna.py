"""
preprocess_mirna.py (v2 — uses uuid_to_sample.csv + real pydeseq2 0.4.12 API)
Fold-wise VST + MAD selection + z-score for miRNA-seq.
Output: data/processed/mirna_processed.pkl
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference

warnings.filterwarnings("ignore")

N_MIRNAS         = 500
MIN_NONZERO_FRAC = 0.20
OUT_DIR          = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def to_patient_id(tcga_sample_id):
    return "-".join(tcga_sample_id.split("-")[:3])

def load_filename_to_patient_map(modality, mapping_path="data/uuid_to_sample.csv"):
    mapping_df = pd.read_csv(mapping_path)
    sub = mapping_df[mapping_df["modality"] == modality]
    tumor = sub[sub["sample_type"] == "Primary Tumor"]
    if len(tumor) > 0:
        sub = tumor
    return {row["file_name"]: to_patient_id(row["sample_id"])
            for _, row in sub.iterrows()}

def load_mirna_counts(raw_dir, target_samples):
    print("Loading miRNA count files...")
    fname_to_patient = load_filename_to_patient_map("mirna")
    target_set = set(target_samples)

    frames = {}
    files = list(Path(raw_dir).glob("*.txt")) + \
            list(Path(raw_dir).glob("*.tsv")) + \
            list(Path(raw_dir).glob("*.txt.gz"))

    n_skipped_no_map = n_skipped_not_target = n_skipped_dup = 0

    for f in files:
        patient_id = fname_to_patient.get(f.name)
        if patient_id is None:
            n_skipped_no_map += 1
            continue
        if patient_id not in target_set:
            n_skipped_not_target += 1
            continue
        if patient_id in frames:
            n_skipped_dup += 1
            continue
        try:
            df = pd.read_csv(f, sep="\t", index_col=0)
            if "read_count" in df.columns:
                frames[patient_id] = df["read_count"].astype(int)
            else:
                frames[patient_id] = df.iloc[:, 0].astype(int)
        except Exception as e:
            print(f"  Warning: {f.name}: {e}")

    print(f"  Files loaded: {len(frames)}")
    print(f"  Skipped (no UUID mapping): {n_skipped_no_map}")
    print(f"  Skipped (not in target cohort): {n_skipped_not_target}")
    print(f"  Skipped (duplicate patient): {n_skipped_dup}")

    missing = target_set - set(frames.keys())
    if missing:
        print(f"  NOTE: {len(missing)} target patients have NO miRNA file "
              f"(expected -- 1.3% missingness per gate check)")

    matrix = pd.DataFrame(frames).T
    print(f"  Final matrix: {matrix.shape[0]} samples x {matrix.shape[1]} miRNAs")
    return matrix

def filter_low_expression(counts, min_nonzero_frac=0.20):
    nonzero_frac = (counts > 0).mean(axis=0)
    keep = nonzero_frac >= min_nonzero_frac
    filtered = counts.loc[:, keep]
    print(f"  After filter: {filtered.shape[1]} miRNAs "
          f"(removed {counts.shape[1] - filtered.shape[1]})")
    return filtered

def vst_transform_fold(train_counts, val_counts):
    n_train = train_counts.shape[0]
    dummy_labels = (["A"] * (n_train // 2)) + (["B"] * (n_train - n_train // 2))
    condition = pd.Series(dummy_labels, index=train_counts.index)

    inference = DefaultInference(n_cpus=4)
    dds = DeseqDataSet(
        counts=train_counts,
        metadata=pd.DataFrame({"condition": condition}),
        design_factors="condition",
        inference=inference,
        quiet=True
    )
    dds.fit_size_factors()
    dds.fit_genewise_dispersions()
    dds.fit_dispersion_trend()
    dds.fit_MAP_dispersions()
    dds.vst_fit(use_design=False)

    train_vst_arr = dds.vst_transform()
    val_vst_arr   = dds.vst_transform(val_counts.values)

    train_vst = pd.DataFrame(train_vst_arr, index=train_counts.index, columns=train_counts.columns)
    val_vst   = pd.DataFrame(val_vst_arr, index=val_counts.index, columns=val_counts.columns)
    return train_vst, val_vst

def select_top_mad(train_vst, n=500):
    mad = train_vst.apply(lambda x: np.median(np.abs(x - np.median(x))), axis=0)
    return mad.nlargest(n).index.tolist()

def zscore_fold(train_vst, val_vst, feature_list):
    scaler  = StandardScaler()
    train_z = pd.DataFrame(scaler.fit_transform(train_vst[feature_list]),
                           index=train_vst.index, columns=feature_list)
    val_z   = pd.DataFrame(scaler.transform(val_vst[feature_list]),
                           index=val_vst.index, columns=feature_list)
    return train_z, val_z, scaler

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",     default="data/raw/mirna")
    parser.add_argument("--fold_file",   default="data/cv_folds.pkl")
    parser.add_argument("--sample_file", default="data/intersection_samples.txt")
    args = parser.parse_args()

    intersection = [l.strip() for l in open(args.sample_file)]
    print(f"Target cohort: {len(intersection)} patients")

    matrix = load_mirna_counts(args.raw_dir, intersection)
    matrix = filter_low_expression(matrix, MIN_NONZERO_FRAC)

    with open(args.fold_file, "rb") as f:
        folds = pickle.load(f)

    # Reindex to full cohort order; missing miRNA patients (1.3%) get
    # filled with column means -- this is a TEMPORARY placeholder row.
    # dataset.py's modality_presence mask ensures these rows are actually
    # zero-embedded at training time, not these mean-filled values.
    # We keep a real row here only so positional fold indices align.
    matrix_full = matrix.reindex(intersection)
    n_missing = matrix_full.isna().all(axis=1).sum()
    if n_missing > 0:
        print(f"\n  Filling {n_missing} missing-miRNA patients with column means "
              f"(placeholder only -- actual zero-embedding happens in dataset.py "
              f"via modality_presence.pkl)")
        matrix_full = matrix_full.fillna(matrix_full.mean()).round().astype(int)
    matrix_full = matrix_full.astype(int)  # safety cast, reindex/fillna can upcast to float

    print(f"\nProcessing {len(folds)} folds...")
    results = {}
    for i, (train_idx, val_idx) in enumerate(folds):
        print(f"\n  Fold {i}:")
        train_vst, val_vst = vst_transform_fold(
            matrix_full.iloc[train_idx], matrix_full.iloc[val_idx])
        mirna_list = select_top_mad(train_vst, N_MIRNAS)
        train_z, val_z, scaler = zscore_fold(train_vst, val_vst, mirna_list)
        results[f"fold_{i}"] = {
            "train": train_z, "val": val_z,
            "mirnas": mirna_list, "scaler": scaler
        }

    out_path = OUT_DIR / "mirna_processed.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved: {out_path}")

    with open(OUT_DIR / "mirna_list_fold0.txt", "w") as f:
        f.write("\n".join(results["fold_0"]["mirnas"]))

    print("\n--- QC ---")
    for i in range(len(folds)):
        tr = results[f"fold_{i}"]["train"]
        print(f"  Fold {i}: {tr.shape}, mean={tr.values.mean():.3f}, std={tr.values.std():.3f}")

if __name__ == "__main__":
    main()
