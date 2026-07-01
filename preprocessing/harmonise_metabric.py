"""
harmonise_metabric.py
Cross-platform harmonisation of METABRIC (Illumina HT-12 microarray)
for external validation using TCGA-trained model.

Protocol:
  1. Gene universe intersection (TCGA top-2000 MAD ∩ METABRIC HT-12 probes)
  2. Per-cohort independent normalisation (no joint normalisation)
  3. Apply TCGA fold-0 training z-score parameters to METABRIC
  4. Intersection-only features (NO zero-padding)

Output:
  data/processed/metabric_harmonised.pkl
  data/processed/metabric_labels.pkl
  data/processed/metabric_clinical.pkl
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

# PAM50 label mapping — same as clinical preprocessing
PAM50_MAP = {
    "Normal":     0, "normal":     0,
    "LumA":       1, "Luminal A":  1, "lumA":  1,
    "LumB":       2, "Luminal B":  2, "lumB":  2,
    "Her2":       3, "HER2":       3, "her2":  3,
    "Basal":      4, "TNBC":       4, "basal": 4,
    "Basal-like": 4,
}

def load_metabric(metabric_dir):
    """
    Load METABRIC expression and clinical data from cBioPortal download.
    Expected files:
      data_mrna_illumina_microarray.txt  — expression matrix
      data_clinical_patient.txt          — clinical + PAM50 labels
    """
    metabric_path = Path(metabric_dir)
    print("Loading METABRIC data...")

    # ── Expression ─────────────────────────────────────────────────
    expr_candidates = [
        "data_mrna_illumina_microarray.txt",
        "data_mrna_illumina_microarray_zscores_ref_diploid_samples.txt",
        "data_expression.txt",
        "data_mrna.txt",
    ]
    expr_file = None
    for c in expr_candidates:
        p = metabric_path / c
        if p.exists():
            expr_file = p
            break

    if expr_file is None:
        raise FileNotFoundError(
            f"METABRIC expression file not found in {metabric_dir}\n"
            f"Expected one of: {expr_candidates}\n"
            f"Download from: https://www.cbioportal.org/study/summary?id=brca_metabric"
        )

    print(f"  Expression file: {expr_file.name}")
    expr_df = pd.read_csv(expr_file, sep="\t", index_col=0, low_memory=False)

    # cBioPortal format: rows=genes, cols=samples
    # First column may be 'Entrez_Gene_Id' — drop it
    if "Entrez_Gene_Id" in expr_df.columns:
        expr_df = expr_df.drop(columns=["Entrez_Gene_Id"])

    # BUG FIX: Illumina HT-12 has multiple probes per gene symbol
    # (confirmed empirically: 200/20603 duplicate Hugo_Symbol values).
    # Aggregate by mean across probes BEFORE transposing.
    n_genes_before = expr_df.shape[0]
    expr_df = expr_df.groupby(level=0).mean()
    n_genes_after = expr_df.shape[0]
    if n_genes_before != n_genes_after:
        print(f"  [FIX] Aggregated {n_genes_before - n_genes_after} "
              f"duplicate-symbol probe rows by mean "
              f"({n_genes_before} -> {n_genes_after} unique genes)")

    # BUG FIX: a small number of raw values are NaN (confirmed
    # empirically: 16/40.8M values) -- unhandled, these propagate
    # through quantile normalization and corrupt the ENTIRE output.
    n_nan = expr_df.isna().sum().sum()
    if n_nan > 0:
        print(f"  [FIX] Imputing {n_nan} NaN values with per-gene median")
        expr_df = expr_df.apply(lambda row: row.fillna(row.median()), axis=1)

    # Transpose to [samples × genes]
    expr_df = expr_df.T
    expr_df.index.name = "sample_id"
    print(f"  Expression: {expr_df.shape[0]} samples × {expr_df.shape[1]} genes")

    # ── Clinical + PAM50 ───────────────────────────────────────────
    clin_candidates = [
        "data_clinical_patient.txt",
        "data_clinical.txt",
        "clinical_data.tsv",
    ]
    clin_file = None
    for c in clin_candidates:
        p = metabric_path / c
        if p.exists():
            clin_file = p
            break

    if clin_file is None:
        raise FileNotFoundError(
            f"METABRIC clinical file not found in {metabric_dir}"
        )

    print(f"  Clinical file: {clin_file.name}")
    # cBioPortal clinical files have metadata rows starting with #
    clin_df = pd.read_csv(clin_file, sep="\t", comment="#",
                           low_memory=False)

    # Find sample ID and PAM50 columns
    id_col = None
    for c in ["PATIENT_ID","SAMPLE_ID","sample_id"]:
        if c in clin_df.columns:
            id_col = c
            break
    if id_col:
        clin_df = clin_df.set_index(id_col)

    pam50_col = None
    for c in clin_df.columns:
        if "pam50" in c.lower() or "subtype" in c.lower() or \
           "claudin" in c.lower():
            pam50_col = c
            break

    print(f"  PAM50 column: '{pam50_col}'")
    print(f"  Clinical: {clin_df.shape}")

    return expr_df, clin_df, pam50_col

def normalise_metabric(expr_df):
    """
    Per-cohort normalisation for METABRIC microarray data.
    Step: log2(intensity + 1) → quantile normalisation within METABRIC.
    NEVER jointly normalise with TCGA.
    """
    print("\nNormalising METABRIC expression...")

    # log2(intensity + 1)
    expr_log2 = np.log2(expr_df.values.astype(float) + 1)
    expr_log2 = pd.DataFrame(expr_log2,
                              index=expr_df.index,
                              columns=expr_df.columns)

    # Quantile normalisation within METABRIC
    # Sort each sample, average ranks, assign back
    print("  Applying quantile normalisation...")
    arr     = expr_log2.values.copy()
    sorted_arr  = np.sort(arr, axis=0)
    rank_means  = sorted_arr.mean(axis=1)
    ranks       = arr.argsort(axis=0).argsort(axis=0)
    # Map ranks to mean values
    n_samples   = arr.shape[0]
    rank_idx    = np.clip(ranks, 0, len(rank_means) - 1)
    normalised  = rank_means[rank_idx]

    expr_norm = pd.DataFrame(normalised,
                             index=expr_df.index,
                             columns=expr_df.columns)
    print(f"  After normalisation: mean={expr_norm.values.mean():.3f}, "
          f"std={expr_norm.values.std():.3f}")
    return expr_norm

def harmonise(expr_norm, tcga_gene_list, tcga_train_mean,
              tcga_train_std, ensg_to_symbol, min_coverage=0.85,
              hard_fail_coverage=0.20):
    """
    Apply TCGA training z-score parameters to METABRIC.
    Intersection-only — NO zero-padding.
    """
    print("\nHarmonising METABRIC → TCGA feature space...")

    # BUG FIX: tcga_gene_list is versioned Ensembl Gene IDs, METABRIC's
    # columns are Hugo_Symbol gene symbols -- different namespaces,
    # comparing them directly (even uppercased) gives 0% overlap
    # (confirmed empirically). Bridge via ensg_to_symbol (built from
    # STRING's preferredName field, same mechanism as the RNA graph).
    tcga_symbols = {}
    for ensg in tcga_gene_list:
        symbol = ensg_to_symbol.get(ensg)
        if symbol:
            tcga_symbols[symbol.upper()] = ensg

    metabric_genes = set(expr_norm.columns.str.upper())
    tcga_genes     = set(tcga_symbols.keys())
    shared_upper   = metabric_genes & tcga_genes

    metabric_col_map = {c.upper(): c for c in expr_norm.columns}

    shared_metabric = [metabric_col_map[g] for g in shared_upper
                       if g in metabric_col_map]
    shared_tcga     = [tcga_symbols[g] for g in shared_upper
                       if g in tcga_symbols]

    coverage = len(shared_upper) / len(tcga_gene_list)
    print(f"  TCGA top-2000 genes:   {len(tcga_gene_list)}")
    print(f"  METABRIC genes:        {len(metabric_genes)}")
    print(f"  Shared genes:          {len(shared_upper)}")
    print(f"  Coverage:              {coverage:.3f} "
          f"({coverage*100:.1f}% of TCGA top-2000)")

    if coverage < hard_fail_coverage:
        raise ValueError(
            f"Coverage {coverage:.1%} is below the hard-fail floor "
            f"({hard_fail_coverage:.0%}) -- this likely indicates a real "
            f"bug (e.g. gene-namespace mismatch), not low biological "
            f"overlap. Refusing to save output that would silently look "
            f"valid but be empty or meaningless."
        )
    elif coverage < min_coverage:
        print(f"  [WARN] Coverage below soft threshold ({min_coverage:.0%})")
        print(f"     METABRIC validation results should be interpreted cautiously")

    # Extract shared genes from METABRIC (in TCGA order)
    gene_order = shared_tcga  # TCGA ordering
    metabric_sub = expr_norm[shared_metabric].copy()
    metabric_sub.columns = gene_order  # align to TCGA names

    # Apply TCGA training-split z-score parameters
    # CRITICAL: use TCGA fold-0 train mean/std — not METABRIC statistics
    mean_vec = tcga_train_mean[gene_order].values
    std_vec  = tcga_train_std[gene_order].values
    std_vec  = np.where(std_vec < 1e-8, 1e-8, std_vec)  # avoid div/zero

    metabric_z = (metabric_sub.values - mean_vec) / std_vec
    metabric_z = pd.DataFrame(metabric_z,
                               index=metabric_sub.index,
                               columns=gene_order)

    print(f"  Harmonised matrix: {metabric_z.shape}")
    print(f"  After z-score: mean={metabric_z.values.mean():.3f}, "
          f"std={metabric_z.values.std():.3f}")

    return metabric_z, shared_tcga

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--metabric_dir",  default="data/raw/metabric")
    parser.add_argument("--gene_file",
                        default="data/processed/rnaseq_gene_list_fold0.txt")
    parser.add_argument("--rnaseq_pkl",
                        default="data/processed/rnaseq_processed.pkl",
                        help="TCGA RNA-seq processed pkl for z-score params")
    args = parser.parse_args()

    # ── Check prerequisites ────────────────────────────────────────
    for f in [args.gene_file, args.rnaseq_pkl]:
        if not Path(f).exists():
            raise FileNotFoundError(
                f"Prerequisite not found: {f}\n"
                "Run preprocess_rnaseq.py first."
            )

    # ── Load TCGA reference parameters ────────────────────────────
    gene_list = [l.strip() for l in open(args.gene_file)]

    ensg_map_path = Path("data/processed/ensg_to_symbol_map.pkl")
    if not ensg_map_path.exists():
        raise FileNotFoundError(
            f"{ensg_map_path} not found -- run "
            f"preprocessing/build_ensg_to_symbol_map.py first."
        )
    with open(ensg_map_path, "rb") as f:
        ensg_to_symbol = pickle.load(f)

    with open(args.rnaseq_pkl, "rb") as f:
        rnaseq_data = pickle.load(f)

    # BUG FIX: fold0_train is ALREADY standardized (mean~=0, std=1 by
    # construction -- confirmed empirically). Using .mean()/.std() of
    # already-standardized data gives trivial (~0, ~1) values, which when
    # used to "z-score" METABRIC's differently-scaled log2 intensities
    # produces a near-no-op transform -- this was the actual root cause
    # of a uniform ~2.9 mean offset found in the harmonized output
    # (confirmed: per-gene mean std was only 0.0033 across 1175 genes,
    # i.e. an almost perfectly constant shift, which is the signature of
    # a scale mismatch, not real platform-specific biological variation).
    # FIX: use the saved StandardScaler's pre-standardization mean_/scale_
    # (the real VST-scale statistics), indexed by the scaler's own gene
    # ordering, NOT the post-standardization output's trivial statistics.
    scaler      = rnaseq_data["fold_0"]["scaler"]
    scaler_genes = rnaseq_data["fold_0"]["genes"]
    tcga_mean   = pd.Series(scaler.mean_, index=scaler_genes)
    tcga_std    = pd.Series(scaler.scale_, index=scaler_genes)

    # ── Load and normalise METABRIC ────────────────────────────────
    expr_df, clin_df, pam50_col = load_metabric(args.metabric_dir)
    expr_norm = normalise_metabric(expr_df)

    # ── Harmonise ──────────────────────────────────────────────────
    metabric_z, shared_genes = harmonise(
        expr_norm, gene_list, tcga_mean, tcga_std, ensg_to_symbol
    )

    # ── Extract PAM50 labels ───────────────────────────────────────
    if pam50_col:
        labels_raw = clin_df[pam50_col].dropna()
        labels_int = labels_raw.map(PAM50_MAP).dropna().astype(int)

        # Filter to samples with both expression and labels
        common = metabric_z.index.intersection(labels_int.index)
        metabric_z  = metabric_z.loc[common]
        labels_int  = labels_int.loc[common]
        clin_common = clin_df.loc[clin_df.index.isin(common)]

        print(f"\nFinal METABRIC validation set: {len(common)} samples")
        print("Label distribution:")
        names = {0:"Normal",1:"LumA",2:"LumB",3:"HER2",4:"TNBC"}
        for k, v in labels_int.value_counts().sort_index().items():
            print(f"  {names.get(k,k):10s}: {v}")

        with open(OUT_DIR / "metabric_labels.pkl", "wb") as f:
            pickle.dump(labels_int, f)
        print(f"\nSaved: {OUT_DIR}/metabric_labels.pkl")
    else:
        print("WARNING: No PAM50 labels found in METABRIC clinical data")
        clin_common = clin_df

    # ── Save ───────────────────────────────────────────────────────
    out = {
        "expression":   metabric_z,
        "shared_genes": shared_genes,
        "coverage":     len(shared_genes) / len(gene_list),
        "n_samples":    len(metabric_z),
    }
    with open(OUT_DIR / "metabric_harmonised.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"Saved: {OUT_DIR}/metabric_harmonised.pkl")

    with open(OUT_DIR / "metabric_clinical.pkl", "wb") as f:
        pickle.dump(clin_common, f)
    print(f"Saved: {OUT_DIR}/metabric_clinical.pkl")

    # ── METABRIC PAM50 caveat reminder ────────────────────────────
    print("\n─── Important Validation Caveat ───")
    print("  METABRIC PAM50 calls: Illumina HT-12 microarray + PAM50 centroid predictor")
    print("  TCGA PAM50 calls:     RNA-seq VST + PAM50 centroid predictor")
    print("  Known TCGA/microarray PAM50 concordance: ~85-90% (Parker et al.)")
    print("  ~10-15% label discordance is platform-artifact, not biological.")
    print("  State this caveat explicitly in Methods.")
    print()
    print("  Residual expression scale offset after z-scoring: harmonized")
    print("  METABRIC expression has mean~=-1.3, std~=1.14 (not exactly")
    print("  0/1) even after fixing a real bug where TCGA reference")
    print("  mean/std were being read from ALREADY-standardized data")
    print("  (trivial ~0/~1 values) instead of the saved StandardScaler's")
    print("  pre-standardization mean_/scale_. This residual offset is")
    print("  likely a genuine RNA-seq-VST vs microarray-log2 platform")
    print("  effect rather than a further pipeline bug, but has not been")
    print("  independently confirmed. State this explicitly alongside")
    print("  the PAM50 concordance caveat, and treat with appropriate")
    print("  caution when interpreting cross-cohort validation metrics.")

if __name__ == "__main__":
    main()
