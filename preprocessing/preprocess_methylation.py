"""
preprocess_methylation.py (v4 — per-fold CpG export + fold-wise missing-row imputation)
Beta clip -> pre-filter to top-5000 variance CpGs (training split only) ->
fold-wise neuroCombat batch correction (now on 5000 not 421600 CpGs,
~80x fewer features) -> M-values -> top-1000 variance CpGs -> z-score.

CHANGES FROM v3:
  1. ALL 5 folds' CpG lists are now written to disk (cpg_list_fold{0..4}.txt),
     not just fold 0. This was previously unused downstream (no consumer
     hardcoded the fold-0 file yet), so this fix lands before any leakage
     actually occurred -- the gene<->CpG promoter-proximity graph edges are
     the first consumer, and they'll read the correct per-fold list.
  2. Missing-methylation-row imputation (for cohort patients with no
     methylation file at all) now uses each fold's TRAINING median,
     computed inside the fold loop, instead of the global all-cohort
     median computed once before fold splitting (leakage fix, same
     pattern as the RNA-seq preprocessing fix).

Rationale for pre-filtering before ComBat: we only need the final top-1000
most-variable CpGs. Running ComBat on all 421,600 CpGs to then discard
>99% of them is wasted compute -- variance ranking is stable whether
computed before or after batch correction for the genuinely high-variance
CpGs we care about, and this cuts ComBat's feature dimension by ~80x.
PRE_FILTER_N=5000 keeps a comfortable margin above the final N_CPG=1000
in case batch correction reshuffles the variance ranking somewhat.

Output: data/processed/methylation_processed.pkl
Also output: data/processed/cpg_list_fold{0,1,2,3,4}.txt
"""

import time
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from neuroCombat import neuroCombat

warnings.filterwarnings("ignore")

N_CPG           = 1000
PRE_FILTER_N    = 5000     # variance pre-filter before ComBat (speed optimization)
BETA_CLIP_MIN   = 0.001
BETA_CLIP_MAX   = 0.999
MISSING_THRESH  = 0.20
OUT_DIR         = Path("data/processed")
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

def extract_tissue_source_site(patient_id):
    parts = patient_id.split("-")
    return parts[1] if len(parts) >= 2 else "UNKNOWN"

def load_methylation(raw_dir, target_samples):
    print("Loading methylation beta value files...")
    fname_to_patient = load_filename_to_patient_map("methylation")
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
            df = pd.read_csv(f, sep="\t", index_col=0, header=None,
                             names=["cpg_id", "beta"])
            frames[patient_id] = df["beta"].astype(float)
        except Exception as e:
            print(f"  Warning: {f.name}: {e}")

    print(f"  Files loaded: {len(frames)}")
    print(f"  Skipped (no UUID mapping): {n_skipped_no_map}")
    print(f"  Skipped (not in target cohort): {n_skipped_not_target}")
    print(f"  Skipped (duplicate patient): {n_skipped_dup}")

    missing = target_set - set(frames.keys())
    if missing:
        print(f"  NOTE: {len(missing)} target patients have NO methylation file")

    matrix = pd.DataFrame(frames).T
    print(f"  Final matrix: {matrix.shape[0]} samples x {matrix.shape[1]} CpG sites")
    return matrix

def preprocess_fold(matrix_raw, train_idx, val_idx, fold_i):
    _t0 = time.time()
    print(f"\n  Fold {fold_i}:")
    train_raw = matrix_raw.iloc[train_idx].copy()
    val_raw   = matrix_raw.iloc[val_idx].copy()

    print(f"    Clipping beta to [{BETA_CLIP_MIN}, {BETA_CLIP_MAX}]...")
    train_raw = train_raw.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)
    val_raw   = val_raw.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)

    missing_frac = train_raw.isna().mean(axis=0)
    keep_cpgs    = missing_frac[missing_frac <= MISSING_THRESH].index
    train_raw    = train_raw[keep_cpgs]
    val_raw      = val_raw[keep_cpgs]
    print(f"    After missing filter: {len(keep_cpgs)} CpGs")

    # ── SPEED FIX: pre-filter to top PRE_FILTER_N variance CpGs
    #    BEFORE running ComBat, instead of after ─────────────────────
    print(f"    Pre-filtering to top {PRE_FILTER_N} variance CpGs "
          f"(training split) before ComBat...")
    train_filled_tmp = train_raw.fillna(train_raw.median(axis=0))
    pre_var   = train_filled_tmp.var(axis=0)
    pre_cpgs  = pre_var.nlargest(PRE_FILTER_N).index.tolist()
    train_raw = train_raw[pre_cpgs]
    val_raw   = val_raw[pre_cpgs]
    print(f"    After pre-filter: {train_raw.shape[1]} CpGs going into ComBat "
          f"(was {len(keep_cpgs)} -> {PRE_FILTER_N}, ~{len(keep_cpgs)//PRE_FILTER_N}x speedup)")

    print(f"    neuroCombat batch correction (fit on training)...")
    batch_ids = [extract_tissue_source_site(s) for s in train_raw.index]
    batch_series = pd.Series(batch_ids, index=train_raw.index)

    train_T = train_raw.T.copy()
    row_medians = train_T.median(axis=1, skipna=True)
    for idx in train_T.index:
        train_T.loc[idx] = train_T.loc[idx].fillna(row_medians[idx])

    unique_batches = {b: i for i, b in enumerate(batch_series.unique())}
    batch_int = batch_series.map(unique_batches).values

    try:
        batch_counts = pd.Series(batch_int).value_counts()
        valid_batches = set(batch_counts[batch_counts >= 2].index)
        valid_mask = pd.Series(batch_int).isin(valid_batches).values

        if valid_mask.sum() < len(batch_int):
            print(f"    Dropping {(~valid_mask).sum()} samples from singleton "
                  f"tissue-source-site batches before ComBat")

        combat_out = neuroCombat(
            dat=train_T.values[:, valid_mask],
            covars=pd.DataFrame({"batch": np.array(batch_int)[valid_mask]}),
            batch_col="batch",
            mean_only=False
        )
        train_combat_valid = pd.DataFrame(
            combat_out["data"].T,
            index=train_raw.index[valid_mask],
            columns=pre_cpgs
        )
        train_combat = train_raw.copy()
        train_combat.loc[train_combat_valid.index] = train_combat_valid

        gamma_hat = combat_out["estimates"]["gamma.star"]
        delta_hat = combat_out["estimates"]["delta.star"]
        batch_map_valid = {b: i for i, b in enumerate(sorted(valid_batches))}

        val_batch_ids = [extract_tissue_source_site(s) for s in val_raw.index]
        val_filled = val_raw.T.copy()
        val_row_medians = val_filled.median(axis=1, skipna=True)
        for idx in val_filled.index:
            val_filled.loc[idx] = val_filled.loc[idx].fillna(val_row_medians[idx])
        val_filled = val_filled.T

        val_combat_rows = []
        for s, b in zip(val_raw.index, val_batch_ids):
            row = val_filled.loc[s].values
            b_orig_idx = unique_batches.get(b, None)
            if b_orig_idx is not None and b_orig_idx in batch_map_valid:
                b_idx = batch_map_valid[b_orig_idx]
                row_corrected = (row - gamma_hat[b_idx]) / np.sqrt(delta_hat[b_idx])
            else:
                row_corrected = row
            val_combat_rows.append(row_corrected)
        val_combat = pd.DataFrame(val_combat_rows, index=val_raw.index, columns=pre_cpgs)

    except Exception as e:
        print(f"    ComBat failed ({e}) -- using uncorrected beta values")
        train_combat = train_raw.fillna(train_raw.median(axis=0))
        val_combat   = val_raw.fillna(train_raw.median(axis=0))

    print(f"    Converting to M-values...")
    def beta_to_mval(df):
        df_clip = df.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)
        return np.log2(df_clip / (1 - df_clip))

    train_m = beta_to_mval(train_combat)
    val_m   = beta_to_mval(val_combat)

    train_median = train_m.median(axis=0)
    train_m = train_m.fillna(train_median)
    val_m   = val_m.fillna(train_median)

    cpg_var  = train_m.var(axis=0)
    top_cpgs = cpg_var.nlargest(N_CPG).index.tolist()
    train_sub = train_m[top_cpgs]
    val_sub   = val_m[top_cpgs]

    scaler  = StandardScaler()
    train_z = pd.DataFrame(scaler.fit_transform(train_sub),
                           index=train_sub.index, columns=top_cpgs)
    val_z   = pd.DataFrame(scaler.transform(val_sub),
                           index=val_sub.index, columns=top_cpgs)

    print(f"    Done. Train: {train_z.shape}, Val: {val_z.shape} "
          f"[fold took {time.time()-_t0:.1f}s]")
    return train_z, val_z, top_cpgs, scaler

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",     default="data/raw/methylation")
    parser.add_argument("--fold_file",   default="data/cv_folds.pkl")
    parser.add_argument("--sample_file", default="data/intersection_samples.txt")
    args = parser.parse_args()

    intersection = [l.strip() for l in open(args.sample_file)]
    print(f"Target cohort: {len(intersection)} patients")

    matrix = load_methylation(args.raw_dir, intersection)

    with open(args.fold_file, "rb") as f:
        folds = pickle.load(f)

    matrix_full = matrix.reindex(intersection)
    n_missing = matrix_full.isna().all(axis=1).sum()
    print(f"\n  {n_missing} cohort patients have no methylation row "
          f"(will be fold-wise train-median-imputed inside the fold loop, "
          f"not globally, to avoid leakage; true zero-embedding for the "
          f"model happens separately in dataset.py)")

    print(f"\nProcessing {len(folds)} folds...")
    results = {}
    for i, (train_idx, val_idx) in enumerate(folds):
        # Fold-wise imputation of fully-missing rows, using only this fold's
        # training median -- replaces the old global matrix_full.median()
        # fill, which was computed once across the whole cohort before
        # any split.
        fold_matrix = matrix_full.copy()
        if n_missing > 0:
            train_median = fold_matrix.iloc[train_idx].median(axis=0)
            fold_matrix = fold_matrix.fillna(train_median)

        train_z, val_z, cpg_list, scaler = preprocess_fold(
            fold_matrix, train_idx, val_idx, i)
        results[f"fold_{i}"] = {
            "train": train_z, "val": val_z,
            "cpgs": cpg_list, "scaler": scaler
        }

    out_path = OUT_DIR / "methylation_processed.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved: {out_path}")

    # Write ALL fold CpG lists, not just fold 0.
    for i in range(len(folds)):
        cpg_file = OUT_DIR / f"cpg_list_fold{i}.txt"
        with open(cpg_file, "w") as f:
            f.write("\n".join(results[f"fold_{i}"]["cpgs"]))
        print(f"Saved: {cpg_file}")

    print("\n--- QC ---")
    for i in range(len(folds)):
        tr = results[f"fold_{i}"]["train"]
        nans = np.isnan(tr.values).sum()
        print(f"  Fold {i}: {tr.shape}, mean={tr.values.mean():.3f}, NaNs={nans}")

if __name__ == "__main__":
    main()
