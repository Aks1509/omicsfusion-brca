"""
preprocess_rnaseq.py (v4 — biotype-aware MAD selection + per-fold gene export)
Fold-wise VST normalisation + MAD gene selection + z-score standardisation.
VST fitted on training split only; vst_transform() applied to both train
and val using those fitted parameters -- proper fold-wise protocol, no
manual log2 approximation needed.

CHANGES FROM v3:
  1. select_top_mad_genes() now restricts candidate genes to gene_type ==
     "protein_coding" (GENCODE v46 biotype map) before MAD ranking. This
     fixes the STRING-PPI-graph sparsity problem traced to lncRNA/pseudogene/
     IG-gene contamination in the unfiltered top-2000 MAD selection (only
     61.8% of genes were STRING-mappable before this fix).
  2. ALL 5 folds' gene lists are now written to disk
     (rnaseq_gene_list_fold{0..4}.txt), not just fold 0. Every downstream
     script that consumes "rnaseq_gene_list_fold0.txt" as a hardcoded
     default (build_graphs.py, extract_depmap_essentiality.py,
     extract_phylop_scores.py, build_rna_static_features.py,
     build_ensg_to_symbol_map.py, jaccard_permutation_test.py) MUST be
     updated to take a --fold argument and load the matching fold-specific
     file, or this fix has no effect downstream. See NEXT STEPS at bottom.
  3. Missing-RNA-seq-row imputation now uses each fold's TRAINING mean,
     computed inside the fold loop, instead of the global all-cohort mean
     computed once before fold splitting (minor leakage fix).

Output: data/processed/rnaseq_processed.pkl
    Dictionary: {fold_i: {train: df, val: df, genes: list, scaler: obj}}
Also output: data/processed/rnaseq_gene_list_fold{0,1,2,3,4}.txt
Also output (cached): data/processed/gencode_v46_biotype_map.pkl
"""

import pickle
import argparse
import warnings
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference

warnings.filterwarnings("ignore")

N_GENES          = 2000
MIN_NONZERO_FRAC = 0.20
OUT_DIR          = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GTF_PATH        = "data/external/gencode.v46.annotation.gtf"
BIOTYPE_CACHE   = OUT_DIR / "gencode_v46_biotype_map.pkl"


def load_or_build_biotype_map(gtf_path=GTF_PATH, cache_path=BIOTYPE_CACHE):
    """
    Returns dict: unversioned Ensembl gene_id -> gene_type (biotype string).
    Cached to disk after first build (parsing the GTF takes a few seconds;
    this avoids redoing it on every preprocessing rerun).
    """
    cache = Path(cache_path)
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    print(f"  Building biotype map from {gtf_path} (first run, will cache)...")
    biotype_map = {}
    with open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            attrs = fields[8]
            gid_match = re.search(r'gene_id "([^"]+)"', attrs)
            gtype_match = re.search(r'gene_type "([^"]+)"', attrs)
            if gid_match is None or gtype_match is None:
                continue
            gid = gid_match.group(1).split(".")[0]
            biotype_map[gid] = gtype_match.group(1)

    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(biotype_map, f)
    print(f"  Cached biotype map: {len(biotype_map)} genes -> {cache}")
    return biotype_map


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

def load_star_counts(raw_dir, target_samples):
    print("Loading STAR count files...")
    fname_to_patient = load_filename_to_patient_map("rnaseq")
    target_set = set(target_samples)

    frames = {}
    files  = list(Path(raw_dir).glob("*.tsv")) + list(Path(raw_dir).glob("*.tsv.gz"))
    if len(files) == 0:
        raise FileNotFoundError(f"No TSV files found in {raw_dir}")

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
            df = pd.read_csv(f, sep="\t", comment="#", index_col=0)
            df = df[~df.index.str.startswith("N_")]
            if "unstranded" in df.columns:
                frames[patient_id] = df["unstranded"].astype(int)
            else:
                frames[patient_id] = df.iloc[:, 0].astype(int)
        except Exception as e:
            print(f"  Warning: could not load {f.name}: {e}")

    print(f"  Files loaded: {len(frames)}")
    print(f"  Skipped (no UUID mapping): {n_skipped_no_map}")
    print(f"  Skipped (not in target cohort): {n_skipped_not_target}")
    print(f"  Skipped (duplicate patient): {n_skipped_dup}")

    missing = target_set - set(frames.keys())
    if missing:
        print(f"  WARNING: {len(missing)} target patients have NO RNA-seq file found")

    count_matrix = pd.DataFrame(frames).T
    print(f"  Final matrix: {count_matrix.shape[0]} samples x {count_matrix.shape[1]} genes")
    return count_matrix

def filter_low_expression(counts, min_nonzero_frac=0.20):
    nonzero_frac = (counts > 0).mean(axis=0)
    keep = nonzero_frac >= min_nonzero_frac
    filtered = counts.loc[:, keep]
    print(f"  After low-expression filter: {filtered.shape[1]} genes "
          f"(removed {counts.shape[1] - filtered.shape[1]})")
    return filtered

def vst_transform_fold(train_counts, val_counts):
    """
    Proper fold-wise VST using pydeseq2 0.4.12's real API:
      1. Fit DeseqDataSet on training counts only (size factors, dispersions, trend)
      2. vst_fit() to fit the variance-stabilizing transform itself
      3. vst_transform() with no args -> transforms the training data
      4. vst_transform(val_counts.values) -> applies SAME fitted transform to val
    """
    n_train = train_counts.shape[0]
    # Dummy 2-level factor required by pydeseq2 API; not used for any
    # real comparison, VST depends on size factors + dispersion trend only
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

    train_vst_arr = dds.vst_transform()                    # transforms training data
    val_vst_arr   = dds.vst_transform(val_counts.values)    # applies SAME fit to val

    train_vst = pd.DataFrame(train_vst_arr,
                             index=train_counts.index,
                             columns=train_counts.columns)
    val_vst = pd.DataFrame(val_vst_arr,
                           index=val_counts.index,
                           columns=val_counts.columns)
    return train_vst, val_vst

def select_top_mad_genes(train_vst, biotype_map, n_genes=2000):
    """
    Selects top-N genes by MAD, restricted to protein_coding biotype.

    This restriction is the key fix: the RNA-seq graph (build_graphs.py)
    queries STRING for protein-protein interactions, which by definition
    cannot represent lncRNAs, pseudogenes, or immunoglobulin genes. Without
    this filter, ~38% of MAD-selected genes were biologically incapable of
    mapping to STRING regardless of confidence threshold, producing a graph
    with 65-73% isolated nodes.
    """
    protein_coding_ids = {g for g, bt in biotype_map.items() if bt == "protein_coding"}
    candidates = [c for c in train_vst.columns if c.split(".")[0] in protein_coding_ids]

    n_dropped = train_vst.shape[1] - len(candidates)
    print(f"    Biotype filter: {len(candidates)}/{train_vst.shape[1]} genes "
          f"are protein_coding ({n_dropped} non-coding genes excluded from MAD ranking)")

    if len(candidates) < n_genes:
        raise ValueError(
            f"Only {len(candidates)} protein_coding genes survived low-expression "
            f"filtering, but n_genes={n_genes} were requested. Silently returning "
            f"fewer genes than expected would corrupt fixed-size assumptions "
            f"downstream (graph construction, model input dims). Lower n_genes, "
            f"loosen low-expression filtering, or investigate why so few "
            f"protein-coding genes remain."
        )

    mad = train_vst[candidates].apply(lambda x: np.median(np.abs(x - np.median(x))), axis=0)
    return mad.nlargest(n_genes).index.tolist()

def zscore_fold(train_vst, val_vst, gene_list):
    train_sub = train_vst[gene_list]
    val_sub   = val_vst[gene_list]
    scaler = StandardScaler()
    train_z = pd.DataFrame(scaler.fit_transform(train_sub),
                           index=train_sub.index, columns=gene_list)
    val_z = pd.DataFrame(scaler.transform(val_sub),
                         index=val_sub.index, columns=gene_list)
    return train_z, val_z, scaler

def preprocess_fold(counts_filtered, train_idx, val_idx, fold_i, biotype_map):
    print(f"\n  Fold {fold_i}:")
    train_counts = counts_filtered.iloc[train_idx]
    val_counts   = counts_filtered.iloc[val_idx]

    print(f"    VST fitting on {len(train_idx)} training samples...")
    train_vst, val_vst = vst_transform_fold(train_counts, val_counts)

    print(f"    Selecting top {N_GENES} MAD genes (protein_coding only)...")
    gene_list = select_top_mad_genes(train_vst, biotype_map, N_GENES)

    print(f"    Z-score standardisation...")
    train_z, val_z, scaler = zscore_fold(train_vst, val_vst, gene_list)
    return train_z, val_z, gene_list, scaler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw/rnaseq")
    parser.add_argument("--fold_file", default="data/cv_folds.pkl")
    parser.add_argument("--sample_file", default="data/intersection_samples.txt")
    parser.add_argument("--gtf_path", default=GTF_PATH)
    args = parser.parse_args()

    biotype_map = load_or_build_biotype_map(gtf_path=args.gtf_path)

    intersection = [l.strip() for l in open(args.sample_file)]
    print(f"Target cohort: {len(intersection)} patients")

    counts_raw  = load_star_counts(Path(args.raw_dir), intersection)
    counts_filt = filter_low_expression(counts_raw, MIN_NONZERO_FRAC)

    if not Path(args.fold_file).exists():
        raise FileNotFoundError(f"Fold file not found: {args.fold_file}")
    with open(args.fold_file, "rb") as f:
        folds = pickle.load(f)

    counts_filt = counts_filt.reindex(intersection)
    n_missing_rows = counts_filt.isna().all(axis=1).sum()
    if n_missing_rows > 0:
        print(f"\n  WARNING: {n_missing_rows} cohort patients have no RNA-seq row "
              f"(will be fold-wise train-mean-imputed inside the fold loop, not "
              f"globally, to avoid leakage)")

    print(f"\nProcessing {len(folds)} folds...")
    results = {}
    for i, (train_idx, val_idx) in enumerate(folds):
        # Fold-wise imputation of fully-missing rows, using only this fold's
        # training mean -- replaces the old global counts_filt.mean() fill,
        # which was computed once across the whole cohort before any split.
        fold_counts = counts_filt.copy()
        if n_missing_rows > 0:
            train_mean = fold_counts.iloc[train_idx].mean()
            fold_counts = fold_counts.fillna(train_mean)

        train_z, val_z, gene_list, scaler = preprocess_fold(
            fold_counts, train_idx, val_idx, i, biotype_map)
        results[f"fold_{i}"] = {
            "train": train_z, "val": val_z,
            "genes": gene_list, "scaler": scaler
        }

    out_path = OUT_DIR / "rnaseq_processed.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved: {out_path}")

    # Write ALL fold gene lists, not just fold 0. Downstream scripts that
    # default to "rnaseq_gene_list_fold0.txt" still need updating to pass
    # --gene_file data/processed/rnaseq_gene_list_fold{i}.txt per fold --
    # see module docstring NEXT STEPS.
    for i in range(len(folds)):
        gene_file = OUT_DIR / f"rnaseq_gene_list_fold{i}.txt"
        with open(gene_file, "w") as f:
            f.write("\n".join(results[f"fold_{i}"]["genes"]))
        print(f"Saved: {gene_file}")

    print("\n--- QC Report ---")
    for i in range(len(folds)):
        tr = results[f"fold_{i}"]["train"]
        print(f"  Fold {i}: train={tr.shape}, "
              f"mean={tr.values.mean():.3f}, std={tr.values.std():.3f}")

if __name__ == "__main__":
    main()
