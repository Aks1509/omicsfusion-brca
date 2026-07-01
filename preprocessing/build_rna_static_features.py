"""
build_rna_static_features.py
Builds the RNA node static features tensor expected by RNAGATEncoder:
  [0-49]  MSigDB Hallmark pathway membership (50-dim multi-hot)
  [50]    DepMap breast-lineage Chronos essentiality (already extracted
           via extract_depmap_essentiality.py)

Output: data/processed/rna_static_features.pt [2000, 51]
(matches RNAGATEncoder's docstring: "[3-52] MSigDB Hallmark pathway
one-hot (50 dims)" + "[53] DepMap CERES essentiality score" -- note:
"CERES" in the original docstring is stale terminology, current DepMap
uses Chronos scoring, see extract_depmap_essentiality.py header.)
"""

import pickle
import numpy as np
import torch


def parse_gmt(path):
    """Returns dict: pathway_name -> set of gene symbols."""
    pathways = {}
    with open(path) as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            pathway_name = fields[0]
            genes = set(fields[2:])
            pathways[pathway_name] = genes
    return pathways


def main():
    print("Loading MSigDB Hallmark gene sets...")
    pathways = parse_gmt("data/external/h.all.v2024.1.Hs.symbols.gmt")
    pathway_names = sorted(pathways.keys())
    print(f"  Loaded {len(pathway_names)} Hallmark pathways "
          f"(expect 50)")
    assert len(pathway_names) == 50, \
        f"Expected 50 Hallmark pathways, got {len(pathway_names)}"

    with open("data/processed/ensg_to_symbol_map.pkl", "rb") as f:
        ensg_to_symbol = pickle.load(f)

    with open("data/processed/rnaseq_gene_list_fold0.txt") as f:
        gene_list = [l.strip() for l in f if l.strip()]

    print(f"\nBuilding {len(gene_list)} x {len(pathway_names)} "
          f"multi-hot pathway matrix...")
    onehot = np.zeros((len(gene_list), len(pathway_names)), dtype=np.float32)
    n_no_symbol = 0
    n_in_any_pathway = 0

    for i, ensg in enumerate(gene_list):
        symbol = ensg_to_symbol.get(ensg)
        if symbol is None:
            n_no_symbol += 1
            continue
        in_any = False
        for j, pname in enumerate(pathway_names):
            if symbol in pathways[pname]:
                onehot[i, j] = 1.0
                in_any = True
        if in_any:
            n_in_any_pathway += 1

    print(f"  Genes with no symbol mapping: {n_no_symbol} (zero-row, "
          f"same STRING-coverage ceiling as elsewhere)")
    print(f"  Genes in >=1 Hallmark pathway: {n_in_any_pathway}/{len(gene_list)} "
          f"({100*n_in_any_pathway/len(gene_list):.1f}%)")
    print(f"  Mean pathways per gene: {onehot.sum(axis=1).mean():.2f}")

    print("\nLoading DepMap essentiality scores...")
    essentiality = torch.load("data/processed/rna_essentiality.pt").numpy()
    assert essentiality.shape[0] == len(gene_list), \
        f"essentiality length {essentiality.shape[0]} != gene_list length {len(gene_list)}"

    static = np.concatenate([
        onehot,
        essentiality.reshape(-1, 1),
    ], axis=1)

    assert static.shape == (len(gene_list), 51), \
        f"Expected ({len(gene_list)}, 51), got {static.shape}"

    out = torch.tensor(static, dtype=torch.float32)
    torch.save(out, "data/processed/rna_static_features.pt")
    print(f"\nSaved: data/processed/rna_static_features.pt {out.shape}")

    print("\n--- QC ---")
    print(f"  Hallmark one-hot: range [{onehot.min():.1f}, {onehot.max():.1f}]")
    print(f"  Essentiality: range [{essentiality.min():.3f}, {essentiality.max():.3f}]")
    print(f"  NaNs in static: {np.isnan(static).sum()}")


if __name__ == "__main__":
    main()
