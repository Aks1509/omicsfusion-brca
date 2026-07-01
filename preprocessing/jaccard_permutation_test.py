"""
jaccard_permutation_test.py
Statistically justifies the miRNA-miRNA Jaccard similarity threshold used
in build_graphs.py's build_mirna_graph().

NULL MODEL (v2, corrected): for a random pair of miRNAs with real
target-set sizes |T1|, |T2|, draw two random subsets of those sizes from
a FREQUENCY-WEIGHTED background pool (each gene appears once per real
(miRNA, target) edge it participates in, so popular "hub" target genes
are proportionally more likely to be drawn -- this matches real target
popularity skew). Compute Jaccard of the two random subsets.

v1 of this test used a UNIFORM background pool (just the set of all
target genes, no frequency weighting) and produced an implausible result
(~37% of all real pairs "significant" at p<0.01, implying a near-complete
graph) -- this was diagnostic of a too-weak null, not a real biological
signal. Real miRNA target sets share popular hub genes more often than a
uniform draw predicts; the null must preserve that marginal popularity
to isolate genuine co-regulatory signal from baseline hub-gene sharing.
"""

import sys
import random
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graphs import load_mirtarbase


def build_weighted_pool(targets):
    """Each gene appears once per (miRNA, target) edge -- preserves real
    target-gene popularity/degree distribution for the null draws."""
    counter = Counter()
    for t in targets.values():
        for gene in t:
            counter[gene] += 1
    weighted_pool = []
    for gene, count in counter.items():
        weighted_pool.extend([gene] * count)
    return weighted_pool, counter


def build_null_distribution(targets, weighted_pool, n_draws=10000, seed=42):
    rng = random.Random(seed)
    mirnas_with_targets = [m for m, t in targets.items() if t]

    null_jaccards = np.empty(n_draws)
    for i in range(n_draws):
        m1, m2 = rng.sample(mirnas_with_targets, 2)
        size1, size2 = len(targets[m1]), len(targets[m2])

        # sample WITHOUT replacement for each subset individually, but
        # the POOL itself has duplicates (frequency weighting) -- so use
        # random.sample on the weighted list, then dedupe to a set (a
        # gene drawn multiple times just collapses, which is fine and
        # expected -- it mimics "popular genes are likely to be in any
        # given random subset", not "a gene appears twice in one set")
        idx1 = rng.sample(range(len(weighted_pool)), min(size1, len(weighted_pool)))
        idx2 = rng.sample(range(len(weighted_pool)), min(size2, len(weighted_pool)))
        sample1 = {weighted_pool[k] for k in idx1}
        sample2 = {weighted_pool[k] for k in idx2}

        union = len(sample1 | sample2)
        intersection = len(sample1 & sample2)
        null_jaccards[i] = intersection / union if union > 0 else 0.0

    return null_jaccards


def compute_real_jaccards(mirna_list, targets):
    real_jaccards = []
    for i, m1 in enumerate(mirna_list):
        t1 = targets.get(m1, set())
        if not t1:
            continue
        for j, m2 in enumerate(mirna_list):
            if j <= i:
                continue
            t2 = targets.get(m2, set())
            if not t2:
                continue
            union = len(t1 | t2)
            intersection = len(t1 & t2)
            jacc = intersection / union if union > 0 else 0.0
            real_jaccards.append(jacc)
    return np.array(real_jaccards)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirna_file", default="data/processed/mirna_list_fold0.txt")
    parser.add_argument("--mirtarbase", default="data/external/miRTarBase_MTI.csv")
    parser.add_argument("--n_draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mirna_list = [l.strip() for l in open(args.mirna_file) if l.strip()]
    print(f"miRNA list: {len(mirna_list)} miRNAs")

    targets = load_mirtarbase(mirna_list, args.mirtarbase)

    weighted_pool, gene_freq = build_weighted_pool(targets)
    print(f"\nBackground pool: {len(set(weighted_pool))} unique genes, "
          f"{len(weighted_pool)} total (miRNA,target) edges")
    print(f"  Most targeted genes: {gene_freq.most_common(5)}")

    print(f"\nBuilding null distribution ({args.n_draws} random draws, "
          f"size-matched, FREQUENCY-WEIGHTED background)...")
    null_dist = build_null_distribution(
        targets, weighted_pool, n_draws=args.n_draws, seed=args.seed
    )

    print("\nReal observed pairwise Jaccard distribution...")
    real_dist = compute_real_jaccards(mirna_list, targets)
    print(f"  Real pairs computed: {len(real_dist)}")

    print("\n--- Null distribution percentiles (frequency-weighted) ---")
    percentiles = [50, 75, 90, 95, 99, 99.9]
    null_thresholds = {}
    for p in percentiles:
        val = np.percentile(null_dist, p)
        null_thresholds[p] = val
        print(f"  p{p}: Jaccard = {val:.4f}")

    print("\n--- Fraction of REAL pairs exceeding each null percentile ---")
    for p in percentiles:
        thresh = null_thresholds[p]
        n_exceeding = (real_dist >= thresh).sum()
        frac = n_exceeding / len(real_dist)
        print(f"  Threshold from null p{p} ({thresh:.4f}): "
              f"{n_exceeding}/{len(real_dist)} real pairs exceed it "
              f"({100*frac:.2f}%)")

    print("\n--- Comparison to fixed thresholds already tested ---")
    for fixed_thresh in [0.15, 0.20, 0.30]:
        n_exceeding = (real_dist >= fixed_thresh).sum()
        null_percentile_equiv = (null_dist < fixed_thresh).mean() * 100
        print(f"  Fixed threshold {fixed_thresh}: {n_exceeding} real pairs "
              f"exceed it; corresponds to null percentile "
              f"~{null_percentile_equiv:.1f}")

    print("\n--- Recommendation ---")
    p99_thresh = null_thresholds[99]
    p95_thresh = null_thresholds[95]
    n_at_p99 = (real_dist >= p99_thresh).sum()
    n_at_p95 = (real_dist >= p95_thresh).sum()
    print(f"  p<0.01 threshold: {p99_thresh:.4f} -> {n_at_p99} edges")
    print(f"  p<0.05 threshold: {p95_thresh:.4f} -> {n_at_p95} edges")
    print(f"  Sanity check: a HEALTHY result here is a small minority of "
          f"real pairs clearing the bar, not ~37% as in the first "
          f"(uniform-null, since-corrected) version of this test.")


if __name__ == "__main__":
    main()
