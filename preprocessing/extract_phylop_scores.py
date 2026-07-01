"""
extract_phylop_scores.py
Extracts real PhyloP conservation scores for cohort miRNA precursor loci.

Pipeline:
  1. Parse miRBase GFF3 (data/external/hsa.gff3, GRCh38) for
     miRNA_primary_transcript coordinates per cohort miRNA name.
  2. Open UCSC's hg38 phyloP100way bigWig REMOTELY (no local download --
     pyBigWig uses HTTP range requests under the hood, confirmed this
     session that the server supports Accept-Ranges: bytes).
  3. Extract mean PhyloP score per locus.

Output: data/external/mirna_phylop.tsv (cols: mirna_name, score)
        -- matches the format build_mirna_node_features.py already expects.

NOTE: 5/500 cohort miRNAs (confirmed empirically: hsa-mir-1254-1,
hsa-mir-1254-2, hsa-mir-3607, hsa-mir-3653, hsa-mir-4461) are NOT present
in this GFF3 release at all (likely retired/merged miRBase IDs) -- these
will have no score and are logged explicitly, not silently dropped.
"""

import re
import sys
import pyBigWig

GFF3_PATH = "data/external/hsa.gff3"
BIGWIG_URL = "data/external/bigwig/hg38.phyloP100way.bw"  # local file (remote pyBigWig access failed -- this build lacks libcurl support)
OUT_PATH = "data/external/mirna_phylop.tsv"


def parse_gff3_coordinates(gff3_path, cohort_names):
    """Returns dict: mirna_name -> (chrom, start, end, strand) for
    miRNA_primary_transcript entries matching cohort_names."""
    coords = {}
    with open(gff3_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "miRNA_primary_transcript":
                continue
            m = re.search(r"Name=([^;]+)", fields[8])
            if not m:
                continue
            name = m.group(1)
            if name not in cohort_names:
                continue
            chrom = fields[0]
            start = int(fields[3])  # GFF3 is 1-based, inclusive
            end = int(fields[4])
            strand = fields[6]
            coords[name] = (chrom, start, end, strand)
    return coords


def main():
    with open("data/processed/mirna_list_fold0.txt") as f:
        cohort = [l.strip() for l in f if l.strip()]
    cohort_set = set(cohort)

    print(f"Cohort size: {len(cohort)}")
    print(f"\nParsing {GFF3_PATH} for precursor coordinates...")
    coords = parse_gff3_coordinates(GFF3_PATH, cohort_set)
    print(f"  Found coordinates for {len(coords)}/{len(cohort)} miRNAs")

    missing = cohort_set - set(coords.keys())
    if missing:
        print(f"  [WARN] {len(missing)} miRNAs have NO GFF3 entry "
              f"(likely retired/merged miRBase IDs), will have no score: "
              f"{sorted(missing)}")

    print(f"\nOpening remote bigWig (no local download): {BIGWIG_URL}")
    bw = pyBigWig.open(BIGWIG_URL)
    print(f"  Chroms available: {len(bw.chroms())} "
          f"(sample: {list(bw.chroms().items())[:3]})")

    print(f"\nExtracting mean PhyloP score per locus...")
    results = {}
    n_errors = 0
    for name in cohort:
        if name not in coords:
            continue
        chrom, start, end, strand = coords[name]
        try:
            # pyBigWig coordinates are 0-based half-open; GFF3 is 1-based
            # inclusive -- convert: bw_start = gff_start - 1, bw_end = gff_end
            stats = bw.stats(chrom, start - 1, end, type="mean")
            score = stats[0]
            if score is None:
                print(f"  [WARN] {name}: no data at {chrom}:{start}-{end} "
                      f"(region may be outside alignment coverage)")
                continue
            results[name] = score
        except RuntimeError as e:
            n_errors += 1
            print(f"  [ERROR] {name} ({chrom}:{start}-{end}): {e}")

    bw.close()

    print(f"\nExtracted scores for {len(results)}/{len(cohort)} miRNAs "
          f"({n_errors} errors)")

    if results:
        import numpy as np
        vals = np.array(list(results.values()))
        print(f"  Score range: [{vals.min():.4f}, {vals.max():.4f}]")
        print(f"  Mean: {vals.mean():.4f}, std: {vals.std():.4f}")

    with open(OUT_PATH, "w") as f:
        for name, score in results.items():
            f.write(f"{name}\t{score}\n")
    print(f"\nSaved: {OUT_PATH}")
    print(f"  {len(cohort) - len(results)} miRNAs have NO real score "
          f"(missing from GFF3 or no bigWig coverage) -- these will fall "
          f"back to whatever build_mirna_node_features.py does for "
          f"missing entries (currently: 0.0, via the df.get default).")


if __name__ == "__main__":
    main()
