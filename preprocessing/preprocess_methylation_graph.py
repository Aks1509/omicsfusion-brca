"""
preprocess_methylation_graph.py
Builds a SEPARATE CpG node set for the heterogeneous graph only -- the
existing flat methylation_only MLP branch (methylation_processed.pkl,
genome-wide top-1000-variance CpGs) is untouched.

Redesign rationale: genome-wide top-1000-variance CpG selection produced
only 79 gene-CpG edges (97.1% isolated genes) because CpGs and genes were
selected independently with no regard for genomic proximity. The fix:
select CpGs FROM each gene's promoter-proximal candidate pool (13,592
candidates covering 90.4% of genes, confirmed in find_promoter_proximal_cpgs.py),
capped at the top PER_GENE_TOP_K most-variable CpGs per gene, instead of
ranking genome-wide.

Pipeline per fold:
  1. Find promoter-proximal candidate CpGs for this fold's gene panel
  2. Load only those candidate probes' beta values (not the full 485K panel)
  3. Clip, missing-filter, fold-wise ComBat (train-fit), M-value conversion
     -- same protocol as preprocess_methylation.py, restricted candidate set
  4. Per-gene cap: for each gene, keep its top PER_GENE_TOP_K candidates by
     TRAINING M-value variance (not genome-wide ranking)
  5. Union of all per-gene selections = final graph CpG list for this fold
  6. z-score (train-fit)
  7. Directly build gene<->CpG edges using the same gene-probe mapping
     already computed in step 1/4 (no separate edge-matching pass needed)

Output (per fold): data/processed/graph_methylation_processed_fold{N}.pkl,
data/processed/graph_cpg_list_fold{N}.txt, data/graphs/gene_cpg_edge_index_fold{N}.pt
"""
import argparse
import re
import time
import pickle
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from neuroCombat import neuroCombat

warnings.filterwarnings("ignore")

PER_GENE_TOP_K = 3
BETA_CLIP_MIN = 0.001
BETA_CLIP_MAX = 0.999
MISSING_THRESH = 0.20
OUT_DIR = Path("data/processed")
GRAPH_DIR = Path("data/graphs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def parse_gene_tss(gtf_path, gene_ids_stripped_set):
    gene_info = {}
    with open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            gid_match = re.search(r'gene_id "([^"]+)"', fields[8])
            if gid_match is None:
                continue
            gid = gid_match.group(1).split(".")[0]
            if gid not in gene_ids_stripped_set:
                continue
            chrom = fields[0]
            start, end, strand = int(fields[3]), int(fields[4]), fields[6]
            tss = start if strand == "+" else end
            gene_info[gid] = (chrom, tss, strand)
    return gene_info


def build_promoter_window(tss, strand, upstream, downstream):
    if strand == "+":
        return tss - upstream, tss + downstream
    return tss - downstream, tss + upstream


def find_candidate_pool(gene_ids_versioned, gtf_path, manifest_path, upstream, downstream):
    """Returns gene_to_probes: dict {gene_versioned: [probe_id, ...]}"""
    gene_ids_stripped_set = {g.split(".")[0] for g in gene_ids_versioned}
    stripped_to_versioned = {g.split(".")[0]: g for g in gene_ids_versioned}

    gene_info = parse_gene_tss(gtf_path, gene_ids_stripped_set)
    gene_windows_by_chrom = defaultdict(list)
    for gid_stripped, (chrom, tss, strand) in gene_info.items():
        win_start, win_end = build_promoter_window(tss, strand, upstream, downstream)
        gene_windows_by_chrom[chrom].append((win_start, win_end, stripped_to_versioned[gid_stripped]))

    gene_to_probes = defaultdict(list)
    with open(manifest_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        chrm_idx, beg_idx, probe_idx = (header.index("CpG_chrm"),
                                        header.index("CpG_beg"),
                                        header.index("Probe_ID"))
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(chrm_idx, beg_idx, probe_idx):
                continue
            chrom = fields[chrm_idx]
            windows = gene_windows_by_chrom.get(chrom)
            if not windows:
                continue
            try:
                pos = int(fields[beg_idx])
            except ValueError:
                continue
            probe_id = fields[probe_idx]
            for win_start, win_end, gene_id in windows:
                if win_start <= pos <= win_end:
                    gene_to_probes[gene_id].append(probe_id)
    return gene_to_probes


def load_filename_to_patient_map(modality, mapping_path="data/uuid_to_sample.csv"):
    mapping_df = pd.read_csv(mapping_path)
    sub = mapping_df[mapping_df["modality"] == modality]
    tumor = sub[sub["sample_type"] == "Primary Tumor"]
    if len(tumor) > 0:
        sub = tumor
    return {row["file_name"]: "-".join(row["sample_id"].split("-")[:3])
            for _, row in sub.iterrows()}


def extract_tissue_source_site(patient_id):
    parts = patient_id.split("-")
    return parts[1] if len(parts) >= 2 else "UNKNOWN"


def load_methylation_subset(raw_dir, target_samples, candidate_probe_set):
    print(f"Loading methylation beta values for {len(candidate_probe_set)} candidate probes...")
    fname_to_patient = load_filename_to_patient_map("methylation")
    target_set = set(target_samples)
    frames = {}
    files = list(Path(raw_dir).glob("*.txt")) + list(Path(raw_dir).glob("*.tsv"))
    for f in files:
        patient_id = fname_to_patient.get(f.name)
        if patient_id is None or patient_id not in target_set or patient_id in frames:
            continue
        try:
            df = pd.read_csv(f, sep="\t", index_col=0, header=None, names=["cpg_id", "beta"])
            df = df[df.index.isin(candidate_probe_set)]
            frames[patient_id] = df["beta"].astype(float)
        except Exception as e:
            print(f"  Warning: {f.name}: {e}")
    matrix = pd.DataFrame(frames).T
    print(f"  Loaded matrix: {matrix.shape[0]} samples x {matrix.shape[1]} candidate CpGs")
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--gtf_path", default="data/external/gencode.v46.annotation.gtf")
    parser.add_argument("--manifest_path", default="data/external/HM450.hg38.manifest.tsv")
    parser.add_argument("--raw_dir", default="data/raw/methylation")
    parser.add_argument("--fold_file", default="data/cv_folds.pkl")
    parser.add_argument("--sample_file", default="data/intersection_samples.txt")
    parser.add_argument("--upstream", type=int, default=2000)
    parser.add_argument("--downstream", type=int, default=500)
    args = parser.parse_args()
    _t0 = time.time()

    gene_file = f"data/processed/rnaseq_gene_list_fold{args.fold}.txt"
    gene_ids_versioned = [l.strip() for l in open(gene_file) if l.strip()]
    gene_idx_map = {g: i for i, g in enumerate(gene_ids_versioned)}
    print(f"Fold {args.fold}: {len(gene_ids_versioned)} genes")

    print("\nFinding promoter-proximal candidate CpGs...")
    gene_to_probes = find_candidate_pool(gene_ids_versioned, args.gtf_path,
                                          args.manifest_path, args.upstream, args.downstream)
    candidate_probe_set = set(p for probes in gene_to_probes.values() for p in probes)
    print(f"  {len(candidate_probe_set)} distinct candidate probes, "
          f"{len(gene_to_probes)} genes with >=1 candidate")

    intersection = [l.strip() for l in open(args.sample_file)]
    matrix = load_methylation_subset(args.raw_dir, intersection, candidate_probe_set)
    matrix_full = matrix.reindex(intersection)
    n_missing = matrix_full.isna().all(axis=1).sum()
    print(f"  {n_missing} cohort patients have no methylation row")

    with open(args.fold_file, "rb") as f:
        folds = pickle.load(f)
    train_idx, val_idx = folds[args.fold]

    if n_missing > 0:
        train_median = matrix_full.iloc[train_idx].median(axis=0)
        matrix_full = matrix_full.fillna(train_median)

    train_raw = matrix_full.iloc[train_idx].copy()
    val_raw = matrix_full.iloc[val_idx].copy()

    print("\nClipping, missing-filter...")
    train_raw = train_raw.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)
    val_raw = val_raw.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)
    missing_frac = train_raw.isna().mean(axis=0)
    keep_probes = missing_frac[missing_frac <= MISSING_THRESH].index
    train_raw, val_raw = train_raw[keep_probes], val_raw[keep_probes]
    print(f"  {len(keep_probes)} probes survive missing-filter")

    print("\nFold-wise neuroCombat batch correction...")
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
        combat_out = neuroCombat(
            dat=train_T.values[:, valid_mask],
            covars=pd.DataFrame({"batch": np.array(batch_int)[valid_mask]}),
            batch_col="batch", mean_only=False
        )
        train_combat_valid = pd.DataFrame(combat_out["data"].T,
                                           index=train_raw.index[valid_mask], columns=keep_probes)
        train_combat = train_raw.copy()
        train_combat.loc[train_combat_valid.index] = train_combat_valid

        gamma_hat, delta_hat = combat_out["estimates"]["gamma.star"], combat_out["estimates"]["delta.star"]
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
            b_orig_idx = unique_batches.get(b)
            if b_orig_idx is not None and b_orig_idx in batch_map_valid:
                b_idx = batch_map_valid[b_orig_idx]
                row = (row - gamma_hat[b_idx]) / np.sqrt(delta_hat[b_idx])
            val_combat_rows.append(row)
        val_combat = pd.DataFrame(val_combat_rows, index=val_raw.index, columns=keep_probes)
    except Exception as e:
        print(f"  ComBat failed ({e}) -- using uncorrected beta values")
        train_combat = train_raw.fillna(train_raw.median(axis=0))
        val_combat = val_raw.fillna(train_raw.median(axis=0))

    print("\nConverting to M-values...")
    def beta_to_mval(df):
        return np.log2(df.clip(BETA_CLIP_MIN, BETA_CLIP_MAX) / (1 - df.clip(BETA_CLIP_MIN, BETA_CLIP_MAX)))
    train_m = beta_to_mval(train_combat)
    val_m = beta_to_mval(val_combat)
    train_median_m = train_m.median(axis=0)
    train_m, val_m = train_m.fillna(train_median_m), val_m.fillna(train_median_m)

    print(f"\nPer-gene cap: keeping top {PER_GENE_TOP_K} CpGs per gene by training M-value variance...")
    train_var = train_m.var(axis=0)
    selected_probes = set()
    gene_to_selected = {}
    for gene, probes in gene_to_probes.items():
        available = [p for p in probes if p in train_var.index]
        if not available:
            continue
        ranked = sorted(available, key=lambda p: train_var[p], reverse=True)[:PER_GENE_TOP_K]
        gene_to_selected[gene] = ranked
        selected_probes.update(ranked)

    final_probes = sorted(selected_probes)
    print(f"  Final graph CpG count: {len(final_probes)} "
          f"(from {len(gene_to_selected)} genes, capped at {PER_GENE_TOP_K} each)")

    train_sub, val_sub = train_m[final_probes], val_m[final_probes]
    scaler = StandardScaler()
    train_z = pd.DataFrame(scaler.fit_transform(train_sub), index=train_sub.index, columns=final_probes)
    val_z = pd.DataFrame(scaler.transform(val_sub), index=val_sub.index, columns=final_probes)

    out_pkl = OUT_DIR / f"graph_methylation_processed_fold{args.fold}.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({"train": train_z, "val": val_z, "cpgs": final_probes, "scaler": scaler}, f)
    print(f"\nSaved: {out_pkl}")

    cpg_file = OUT_DIR / f"graph_cpg_list_fold{args.fold}.txt"
    with open(cpg_file, "w") as f:
        f.write("\n".join(final_probes))
    print(f"Saved: {cpg_file}")

    print("\nBuilding gene<->CpG edges from per-gene selection...")
    cpg_idx_map = {c: i for i, c in enumerate(final_probes)}
    edges_gene, edges_cpg = [], []
    for gene, probes in gene_to_selected.items():
        for p in probes:
            edges_gene.append(gene_idx_map[gene])
            edges_cpg.append(cpg_idx_map[p])

    n_edges = len(edges_gene)
    n_genes = len(gene_ids_versioned)
    n_cpgs = len(final_probes)
    genes_with_edge = len(set(edges_gene))
    cpgs_with_edge = len(set(edges_cpg))

    print(f"\n{'='*55}")
    print(f"Gene<->CpG Graph Statistics (fold {args.fold}, gene-conditioned)")
    print(f"{'='*55}")
    print(f"  Genes: {n_genes}, CpGs: {n_cpgs}, Edges: {n_edges}")
    print(f"  Genes with >=1 edge: {genes_with_edge}/{n_genes} ({100*genes_with_edge/n_genes:.1f}%)")
    print(f"  CpGs with >=1 edge:  {cpgs_with_edge}/{n_cpgs} ({100*cpgs_with_edge/n_cpgs:.1f}%)")

    edge_index = torch.tensor([edges_gene, edges_cpg], dtype=torch.long)
    edge_path = GRAPH_DIR / f"gene_cpg_edge_index_fold{args.fold}.pt"
    torch.save(edge_index, edge_path)
    print(f"\nSaved: {edge_path}")
    print(f"\nTotal runtime: {time.time()-_t0:.1f}s")


if __name__ == "__main__":
    main()
