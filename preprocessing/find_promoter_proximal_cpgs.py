"""
find_promoter_proximal_cpgs.py
Stage A of the gene-conditioned CpG redesign: scans the FULL HM450 manifest
(~485K probes) for ones falling within the fold's 2000-gene promoter windows
(same -2000/+500bp strand-aware window as build_gene_cpg_graph.py). This is
pure coordinate matching, no beta-value loading -- establishes the realistic
candidate pool size before any variance-based final selection or ComBat
batch correction is run on the actual measured values.
"""
import argparse
import re
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np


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
    gene_ids_versioned = [l.strip() for l in open(gene_file) if l.strip()]
    gene_ids_stripped_set = {g.split(".")[0] for g in gene_ids_versioned}
    stripped_to_versioned = {g.split(".")[0]: g for g in gene_ids_versioned}

    print(f"Fold {args.fold}: {len(gene_ids_versioned)} genes")
    print(f"\nParsing gene TSS coordinates from {args.gtf_path}...")
    gene_info = parse_gene_tss(args.gtf_path, gene_ids_stripped_set)
    print(f"  Matched {len(gene_info)}/{len(gene_ids_versioned)} genes to TSS coordinates")

    print(f"\nBuilding promoter windows (-{args.upstream}/+{args.downstream}bp, strand-aware)...")
    gene_windows_by_chrom = defaultdict(list)
    for gid_stripped, (chrom, tss, strand) in gene_info.items():
        win_start, win_end = build_promoter_window(tss, strand, args.upstream, args.downstream)
        gene_windows_by_chrom[chrom].append((win_start, win_end, stripped_to_versioned[gid_stripped]))

    print(f"\nScanning FULL HM450 manifest ({args.manifest_path}) for promoter-proximal probes...")
    candidate_probes = []
    genes_per_probe = defaultdict(list)
    with open(args.manifest_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        chrm_idx = header.index("CpG_chrm")
        beg_idx = header.index("CpG_beg")
        probe_idx = header.index("Probe_ID")
        n_lines = 0
        for line in f:
            n_lines += 1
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
                    candidate_probes.append(probe_id)
                    genes_per_probe[probe_id].append(gene_id)

    n_candidates = len(set(candidate_probes))
    gene_coverage = Counter()
    for probe_id, genes in genes_per_probe.items():
        for g in set(genes):
            gene_coverage[g] += 1

    genes_with_candidate = len(gene_coverage)
    cpgs_per_gene = list(gene_coverage.values())

    print(f"\n{'='*55}")
    print(f"Promoter-Proximal Candidate Pool (fold {args.fold})")
    print(f"{'='*55}")
    print(f"  Total HM450 probes scanned:        {n_lines}")
    print(f"  Distinct candidate CpGs found:     {n_candidates}")
    print(f"  Genes with >=1 candidate CpG:      {genes_with_candidate}/{len(gene_ids_versioned)} "
          f"({100*genes_with_candidate/len(gene_ids_versioned):.1f}%)")
    if cpgs_per_gene:
        print(f"  CpGs per covered gene: mean={np.mean(cpgs_per_gene):.2f}, "
              f"median={np.median(cpgs_per_gene):.1f}, max={max(cpgs_per_gene)}")
    print(f"\nThis is the ceiling on graph CpG node count before any variance-based "
          f"selection or ComBat is applied to actual beta values.")


if __name__ == "__main__":
    main()
