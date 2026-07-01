"""
preprocess_clinical.py (v2 — matches real GDC clinical_patient_brca schema)
Clinical feature extraction. ER/PR/HER2 EXCLUDED from training features
(Blocker 1 — IHC circular dependency with PAM50 label) but retained
separately for the mandatory IHC-only sanity-check ablation.

PAM50 labels come from data/raw/clinical_pam50/pam50_labels.csv
(cBioPortal SUBTYPE attribute), NOT from this file — this file has
no PAM50 column.

Output:
  data/processed/clinical_processed.pkl   — fold-wise features, NO ER/PR/HER2
  data/processed/clinical_ihc_only.pkl    — ER/PR/HER2 only, for ablation
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_FILE = "data/raw/clinical/nationwidechildrens.org_clinical_patient_brca.txt"

# ── Features for TRAINING (NO ER/PR/HER2 — Blocker 1) ──────────────────────
CONTINUOUS_COLS = ["age_at_diagnosis", "lymph_nodes_examined_count"]
CATEGORICAL_COLS = ["ajcc_pathologic_tumor_stage", "menopause_status"]

# ── IHC features — SEPARATE, for ablation only, never in training ─────────
IHC_COLS = ["er_status_by_ihc", "pr_status_by_ihc", "her2_status_by_ihc"]

NOT_AVAILABLE_TOKENS = [
    "[Not Available]", "[Not Evaluated]", "[Unknown]",
    "[Discrepancy]", "Indeterminate", "[Not Applicable]",
]

def load_clinical(path=CLINICAL_FILE):
    """
    TCGA clinical_patient files have 2 header rows after the real header:
      row 0: column labels (human readable)
      row 1: controlled vocabulary codes
      row 2+: real data
    skiprows=[1,2] skips both, keeping row 0 as the pandas header.
    """
    print(f"Loading clinical file: {path}")
    df = pd.read_csv(path, sep="\t", low_memory=False, skiprows=[1, 2])
    df = df.set_index("bcr_patient_barcode")
    print(f"  Loaded: {df.shape}")
    return df

def clean_numeric(series):
    """Convert TCGA not-available tokens to NaN, coerce to float."""
    s = series.replace(NOT_AVAILABLE_TOKENS, np.nan)
    return pd.to_numeric(s, errors="coerce")

def clean_categorical(series):
    """Normalize not-available tokens to a single NaN-like category."""
    s = series.copy()
    for tok in NOT_AVAILABLE_TOKENS:
        s = s.replace(tok, np.nan)
    return s

def extract_training_features(clin_df, intersection_samples):
    """Build feature matrix WITHOUT ER/PR/HER2."""
    print("\nExtracting training features (ER/PR/HER2 excluded — Blocker 1)...")
    clin = clin_df.loc[clin_df.index.isin(intersection_samples)].copy()
    print(f"  Intersection samples found in clinical file: {len(clin)}")

    frames = []

    # Continuous
    for col in CONTINUOUS_COLS:
        cleaned = clean_numeric(clin[col])
        frames.append(cleaned.rename(col))
        n_missing = cleaned.isna().sum()
        print(f"  {col:30s}: {n_missing} missing / {len(cleaned)}")

    # Categorical -> one-hot
    for col in CATEGORICAL_COLS:
        cleaned = clean_categorical(clin[col])
        dummies = pd.get_dummies(cleaned, prefix=col, drop_first=False, dummy_na=False)
        frames.append(dummies)
        print(f"  {col:30s}: {dummies.shape[1]} categories -> "
              f"{list(dummies.columns)}")

    feat_df = pd.concat(frames, axis=1)
    feat_df = feat_df.reindex(clin.index)
    print(f"\n  Final training feature matrix: {feat_df.shape}")
    return feat_df

def extract_ihc_features(clin_df, intersection_samples):
    """Build IHC-only feature matrix for the sanity-check ablation."""
    print("\nExtracting IHC features (ablation-only, never used in main training)...")
    clin = clin_df.loc[clin_df.index.isin(intersection_samples)].copy()

    frames = []
    for col in IHC_COLS:
        cleaned = clean_categorical(clin[col])
        # Binary encode: Positive=1, Negative=0, else NaN
        binary = cleaned.map({"Positive": 1.0, "Negative": 0.0})
        frames.append(binary.rename(col))
        vc = cleaned.value_counts()
        print(f"  {col:25s}: {dict(vc)}")

    ihc_df = pd.concat(frames, axis=1)
    print(f"\n  IHC feature matrix: {ihc_df.shape}")
    print(f"  Missing rate: {ihc_df.isna().mean().mean()*100:.1f}%")
    return ihc_df

def preprocess_fold(feat_df, train_idx, val_idx, fold_i):
    """Fold-wise imputation + standardisation."""
    train = feat_df.iloc[train_idx].copy()
    val   = feat_df.iloc[val_idx].copy()

    cont_cols = [c for c in feat_df.columns if feat_df[c].nunique(dropna=True) > 2]
    bin_cols  = [c for c in feat_df.columns if feat_df[c].nunique(dropna=True) <= 2]

    if cont_cols:
        train_medians = train[cont_cols].median()
        train[cont_cols] = train[cont_cols].fillna(train_medians)
        val[cont_cols]   = val[cont_cols].fillna(train_medians)

        scaler = StandardScaler()
        train[cont_cols] = scaler.fit_transform(train[cont_cols])
        val[cont_cols]   = scaler.transform(val[cont_cols])
    else:
        scaler = None

    if bin_cols:
        train_modes = train[bin_cols].mode().iloc[0] if len(train) > 0 else 0
        train[bin_cols] = train[bin_cols].fillna(train_modes).astype(float)
        val[bin_cols]   = val[bin_cols].fillna(train_modes).astype(float)

    print(f"  Fold {fold_i}: train={train.shape}, val={val.shape}, "
          f"NaNs remaining: train={train.isna().sum().sum()}, "
          f"val={val.isna().sum().sum()}")

    return train, val, scaler

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_file", default=CLINICAL_FILE)
    parser.add_argument("--fold_file",     default="data/cv_folds.pkl")
    parser.add_argument("--sample_file",   default="data/intersection_samples.txt")
    args = parser.parse_args()

    intersection = [l.strip() for l in open(args.sample_file)]
    print(f"Target cohort: {len(intersection)} patients")

    clin_df = load_clinical(args.clinical_file)

    # Check coverage
    found = sum(1 for s in intersection if s in clin_df.index)
    print(f"Clinical records found for cohort: {found}/{len(intersection)}")
    if found < len(intersection):
        missing = [s for s in intersection if s not in clin_df.index][:5]
        print(f"  Sample missing IDs: {missing}")

    # ── Training features (no IHC) ──────────────────────────────────
    feat_df = extract_training_features(clin_df, intersection)

    # Reindex to exact intersection order, fill any totally-missing
    # patients (not in clinical file at all) with NaN row -> imputed later
    feat_df = feat_df.reindex(intersection)
    n_fully_missing = feat_df.isna().all(axis=1).sum()
    if n_fully_missing > 0:
        print(f"  ⚠ {n_fully_missing} patients have NO clinical record at all "
              f"— will be imputed with training median/mode per fold")

    # ── IHC features (ablation only) ────────────────────────────────
    ihc_df = extract_ihc_features(clin_df, intersection)
    ihc_df = ihc_df.reindex(intersection)

    with open(OUT_DIR / "clinical_ihc_only.pkl", "wb") as f:
        pickle.dump(ihc_df, f)
    print(f"\nSaved: {OUT_DIR}/clinical_ihc_only.pkl")

    # ── Fold-wise preprocessing of training features ──────────────────
    with open(args.fold_file, "rb") as f:
        folds = pickle.load(f)

    print(f"\nProcessing {len(folds)} folds...")
    results = {}
    for i, (train_idx, val_idx) in enumerate(folds):
        train_z, val_z, scaler = preprocess_fold(feat_df, train_idx, val_idx, i)
        results[f"fold_{i}"] = {
            "train": train_z,
            "val":   val_z,
            "scaler": scaler,
            "columns": list(feat_df.columns),
            "input_dim": feat_df.shape[1],
        }

    out_path = OUT_DIR / "clinical_processed.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved: {out_path}")

    print("\n─── QC ───")
    fd0 = results["fold_0"]
    print(f"  Input dim: {fd0['input_dim']}  "
          f"(update config.yaml clinical.input_dim if different from current value)")
    print(f"  Columns: {fd0['columns']}")

if __name__ == "__main__":
    main()
