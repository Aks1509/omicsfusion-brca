"""
extract_depmap_essentiality.py
Extracts breast-cancer-specific DepMap Chronos gene-essentiality scores
for the RNA cohort's 2000 genes.

NOTE: current DepMap (26Q1) uses Chronos scoring, not the older CERES
score the original architecture docstrings reference (RNAGATEncoder's
"[53] DepMap CERES essentiality score" comment is now technically stale
terminology -- Chronos superseded CERES some releases back. Same
underlying concept (lower/more negative = more essential for cell
survival), different/improved statistical method. Worth updating that
comment for accuracy, not just functionality.)

Aggregation: mean Chronos score across 96 breast-cancer-lineage DepMap
cell lines (OncotreeLineage == "Breast", confirmed empirically), NOT
pan-cancer -- a breast-cancer-specific essentiality signal is more
biologically targeted for this BRCA-focused project than averaging
across all ~1208 cell lines regardless of cancer type.

Output: data/processed/rna_essentiality.pt [2000] FloatTensor,
        standardized (mean~=0, std~=1), aligned to rnaseq_gene_list_fold0.txt
        order. Genes with no DepMap entry get the per-cohort MEAN
        (neutral, not zero -- zero would falsely imply "average
        essentiality" only if the standardized scale happens to center
        there, which is true here since we standardize after imputation,
        but the INTENT is "neutral fill", logged explicitly either way).
"""

import re
import pickle
import numpy as np
import pandas as pd
import torch


def main():
    print("Loading DepMap Model.csv for breast-lineage cell line IDs...")
    model = pd.read_csv("data/external/Model.csv")
    breast_ids = set(model[model["OncotreeLineage"] == "Breast"]["ModelID"])
    print(f"  Breast-lineage cell lines: {len(breast_ids)}")

    print("\nLoading CRISPRGeneEffect.csv (this is a large file, may take "
          "a moment)...")
    gene_effect = pd.read_csv("data/external/CRISPRGeneEffect.csv", index_col=0)
    print(f"  Full matrix: {gene_effect.shape[0]} cell lines x "
          f"{gene_effect.shape[1]} genes")

    breast_rows = gene_effect.index.intersection(breast_ids)
    print(f"  Breast cell lines found in gene-effect matrix: {len(breast_rows)}")
    breast_effect = gene_effect.loc[breast_rows]

    # Column headers are "SYMBOL (EntrezID)" -- extract just the symbol
    def extract_symbol(col_name):
        m = re.match(r"^(.+?)\s*\(\d+\)$", col_name)
        return m.group(1) if m else col_name

    symbol_map = {col: extract_symbol(col) for col in breast_effect.columns}
    breast_effect = breast_effect.rename(columns=symbol_map)

    print("\nComputing mean essentiality per gene (breast cell lines only)...")
    mean_essentiality = breast_effect.mean(axis=0, skipna=True)
    print(f"  Genes with a DepMap score: {mean_essentiality.notna().sum()}")
    print(f"  Score range: [{mean_essentiality.min():.3f}, "
          f"{mean_essentiality.max():.3f}]")

    # Map our 2000 versioned Ensembl IDs -> gene symbols (reuse the map
    # built earlier this session for METABRIC harmonization)
    with open("data/processed/ensg_to_symbol_map.pkl", "rb") as f:
        ensg_to_symbol = pickle.load(f)

    with open("data/processed/rnaseq_gene_list_fold0.txt") as f:
        gene_list = [l.strip() for l in f if l.strip()]

    scores = []
    n_no_symbol = 0
    n_no_depmap = 0
    for ensg in gene_list:
        symbol = ensg_to_symbol.get(ensg)
        if symbol is None:
            n_no_symbol += 1
            scores.append(np.nan)
            continue
        score = mean_essentiality.get(symbol)
        if score is None or pd.isna(score):
            n_no_depmap += 1
            scores.append(np.nan)
            continue
        scores.append(score)

    scores = np.array(scores, dtype=np.float64)
    n_valid = np.sum(~np.isnan(scores))
    print(f"\nFinal coverage: {n_valid}/{len(gene_list)} genes with a real "
          f"DepMap score ({100*n_valid/len(gene_list):.1f}%)")
    print(f"  No gene-symbol mapping at all: {n_no_symbol} "
          f"(same ~38% STRING-coverage ceiling as elsewhere this session)")
    print(f"  Had a symbol but no DepMap entry: {n_no_depmap}")

    # Impute missing with the cohort's own mean (neutral fill), THEN
    # standardize -- log explicitly, don't silently zero-fill genes
    # that simply have no data.
    cohort_mean = np.nanmean(scores)
    scores_filled = np.where(np.isnan(scores), cohort_mean, scores)

    scores_std = (scores_filled - scores_filled.mean()) / (scores_filled.std() + 1e-8)

    print(f"\nAfter standardization: mean={scores_std.mean():.4f}, "
          f"std={scores_std.std():.4f}")

    out = torch.tensor(scores_std, dtype=torch.float32)
    torch.save(out, "data/processed/rna_essentiality.pt")
    print(f"\nSaved: data/processed/rna_essentiality.pt {out.shape}")


if __name__ == "__main__":
    main()
