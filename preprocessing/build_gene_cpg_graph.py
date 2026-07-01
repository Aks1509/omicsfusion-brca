"""
build_gene_cpg_graph.py
Builds bipartite gene<->CpG promoter-proximity edges: a CpG probe is linked
to a gene if it falls within that gene's promoter window (default: TSS-2000bp
to TSS+500bp upstream, TSS-500bp to TSS+2000bp downstream depending on
strand -- the same window used by GCOA-Net, the strongest published result
on this exact benchmark).

Gene and CpG node indices match the existing per-fold node ordering:
  gene_idx -> position in data/processed/rnaseq_gene_list_fold{N}.txt
  cpg_idx  -> position in data/processed/cpg_list_fold{N}.txt
This lets these edges plug directly into the same gene-node space already
used by the STRING PPI graph, for the eventual heterogeneous graph build.

Run fold 0 first as a density check before extending to all 5 folds --
same discipline as the STRING graph density diagnostic earlier in this
project. If isolated-node fraction is too high here too, the promoter
window or gene/CpG selection needs revisiting before any GNN is built on
top of it.
"""
import argparse
import re
import pickle
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np

OUT_DIR = Path("data/graphs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_gene_tss(gtf_path, gene_ids_stripped_set):
    """Returns dict: stripped_gene_id -> (chrom, tss, strand) for genes in
    gene_ids_stripped_set, parsed from a GENCODE GTF 'gene' feature lines."""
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


def parse_cpg_coords(manifest_path, cpg_id_set):
    """Returns dict: probe_id -> (chrom, pos) for probes in cpg_id_set,
    parsed from the Zhou-lab HM450 hg38 manifest."""
    cpg_info = {}
    with open(manifest_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        chrm_idx = header.index("CpG_chrm")
        beg_idx = header.index("CpG_beg")
        probe_idx = header.index("Probe_ID")
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(chrm_idx, beg_idx, probe_idx):
                continue
            probe_id = fields[probe_idx]
            if probe_id not in cpg_id_set:
                continue
            chrom = fields[chrm_idx]
            try:
                pos = int(fields[beg_idx])
            except ValueError:
                continue
            cpg_info[probe_id] = (chrom, pos)
    return cpg_info


def build_promoter_window(tss, strand, upstream, downstream):
    if strand == "+":
        return tss - upstream, tss + downstream
    else:
        return tss - downstream, tss + upstream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--gtf_path", default="data/external/gencode.v46.annotation.gtf")
    parser.add_argument("--manifest_path", default="data/external/HM450.hg38.manifest.tsv")
    parser.add_argument("--upstream", type=int, default=2000)
    parser.add_argument("--downstream", type=int, default=500)
    args = parser.parse_args()

    gene_file = f"data/processed/rnaseq_gene_list_fold{args.fold}.txt"
    cpg_file = f"data/processed/cpg_list_fold{args.fold}.txt"

    gene_ids_versioned = [l.strip() for l in open(gene_file) if l.strip()]
    cpg_ids = [l.strip() for l in open(cpg_file) if l.strip()]

    gene_idx_map = {g: i for i, g in enumerate(gene_ids_versioned)}
    cpg_idx_map = {c: i for i, c in enumerate(cpg_ids)}

    gene_ids_stripped_set = {g.split(".")[0] for g in gene_ids_versioned}
    stripped_to_versioned = {}
    for g in gene_ids_versioned:
        stripped_to_versioned.setdefault(g.split(".")[0], g)

    print(f"Fold {args.fold}: {len(gene_ids_versioned)} genes, {len(cpg_ids)} CpGs")

    print(f"\nParsing gene TSS coordinates from {args.gtf_path}...")
    gene_info = parse_gene_tss(args.gtf_path, gene_ids_stripped_set)
    print(f"  Matched {len(gene_info)}/{len(gene_ids_versioned)} genes to TSS coordinates")

    print(f"\nParsing CpG coordinates from {args.manifest_path}...")
    cpg_id_set = set(cpg_ids)
    cpg_info = parse_cpg_coords(args.manifest_path, cpg_id_set)
    print(f"  Matched {len(cpg_info)}/{len(cpg_ids)} CpGs to genomic coordinates")

    print(f"\nBuilding promoter windows (-{args.upstream}/+{args.downstream}bp, strand-aware)...")
    gene_windows_by_chrom = defaultdict(list)
    for gid_stripped, (chrom, tss, strand) in gene_info.items():
        win_start, win_end = build_promoter_window(tss, strand, args.upstream, args.downstream)
        gid_versioned = stripped_to_versioned[gid_stripped]
        gene_windows_by_chrom[chrom].append((win_start, win_end, gene_idx_map[gid_versioned]))

    print(f"\nMatching CpGs to gene promoter windows...")
    edges_gene, edges_cpg = [], []
    for probe_id, (chrom, pos) in cpg_info.items():
        cpg_idx = cpg_idx_map[probe_id]
        for win_start, win_end, gene_idx in gene_windows_by_chrom.get(chrom, []):
            if win_start <= pos <= win_end:
                edges_gene.append(gene_idx)
                edges_cpg.append(cpg_idx)

    n_edges = len(edges_gene)
    n_genes = len(gene_ids_versioned)
    n_cpgs = len(cpg_ids)
    genes_with_edge = len(set(edges_gene))
    cpgs_with_edge = len(set(edges_cpg))

    print(f"\n{'='*55}")
    print(f"Gene<->CpG Promoter-Proximity Graph Statistics (fold {args.fold})")
    print(f"{'='*55}")
    print(f"  Genes:                {n_genes}")
    print(f"  CpGs:                 {n_cpgs}")
    print(f"  Edges:                {n_edges}")
    print(f"  Genes with >=1 edge:  {genes_with_edge}/{n_genes} "
          f"({100*genes_with_edge/n_genes:.1f}%)")
    print(f"  CpGs with >=1 edge:   {cpgs_with_edge}/{n_cpgs} "
          f"({100*cpgs_with_edge/n_cpgs:.1f}%)")
    print(f"  Isolated genes:       {n_genes - genes_with_edge}/{n_genes} "
          f"({100*(n_genes-genes_with_edge)/n_genes:.1f}%)")
    print(f"  Isolated CpGs:        {n_cpgs - cpgs_with_edge}/{n_cpgs} "
          f"({100*(n_cpgs-cpgs_with_edge)/n_cpgs:.1f}%)")
    if n_edges > 0:
        print(f"  Mean edges per gene (of those with >=1): "
              f"{n_edges/max(genes_with_edge,1):.2f}")
        print(f"  Mean edges per CpG (of those with >=1):  "
              f"{n_edges/max(cpgs_with_edge,1):.2f}")

    edge_index = torch.tensor([edges_gene, edges_cpg], dtype=torch.long)
    out_path = OUT_DIR / f"gene_cpg_edge_index_fold{args.fold}.pt"
    torch.save(edge_index, out_path)
    print(f"\nSaved: {out_path}")

    stats_path = OUT_DIR / f"gene_cpg_stats_fold{args.fold}.txt"
    with open(stats_path, "w") as f:
        f.write(f"Gene-CpG Promoter-Proximity Graph (fold {args.fold})\n")
        f.write(f"  n_genes: {n_genes}\n")
        f.write(f"  n_cpgs: {n_cpgs}\n")
        f.write(f"  n_edges: {n_edges}\n")
        f.write(f"  genes_with_edge: {genes_with_edge}\n")
        f.write(f"  cpgs_with_edge: {cpgs_with_edge}\n")
    print(f"Saved: {stats_path}")


if __name__ == "__main__":
    main()
