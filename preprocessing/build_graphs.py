"""
build_graphs.py
Constructs split-independent graph edge indices from:
  - STRING v12 PPI (confidence >= 900) for RNA gene graph
  - miRTarBase v9 Jaccard similarity (>= 0.3) for miRNA graph
Outputs:
  data/graphs/rna_edge_index.pt      -- [2, E] LongTensor
  data/graphs/rna_edge_weight.pt     -- [E] FloatTensor
  data/graphs/mirna_edge_index.pt
  data/graphs/mirna_edge_weight.pt
  data/graphs/graph_stats.txt        -- isolated nodes, mean degree, edge counts
"""
import torch
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

GRAPH_DIR = Path("data/graphs")
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

STRING_CONFIDENCE = 900
# Derived via permutation test (preprocessing/jaccard_permutation_test.py):
# null model = degree-preserving random target-set draws from a
# frequency-weighted background gene pool (10,000 draws). This value
# corresponds to p<0.01 against that null -- i.e. real miRNA pairs at or
# above this Jaccard similarity show target-set overlap unlikely to arise
# from chance given target-set sizes and real target-gene popularity
# skew alone. Original ad-hoc default was 0.3 (corresponded to ~100th
# null percentile, far stricter than intended, isolated 75.4% of nodes).
JACCARD_THRESHOLD = 0.1327


# ---- STRING v12 PPI --------------------------------------------------------

def download_string(query_ids, confidence=900):
    """
    Query STRING v12 API for PPI edges among query_ids.
    NOTE: query_ids must already be STRING-compatible identifiers
    (e.g. version-stripped Ensembl Gene IDs, not "ENSG...13" with a
    version suffix -- STRING's API 404s on a large batch of dotted
    versioned IDs; confirmed empirically this session).
    Returns DataFrame with columns: gene1, gene2, score
    """
    print(f"\nQuerying STRING v12 API (confidence >= {confidence})...")
    print(f"  Gene list size: {len(query_ids)}")

    STRING_API = "https://string-db.org/api"
    SPECIES = "9606"  # human

    url = f"{STRING_API}/json/get_string_ids"
    params = {
        "identifiers": "\r".join(query_ids),
        "species": SPECIES,
        "limit": 1,
        "echo_query": 1,
    }
    r = requests.post(url, data=params, timeout=180)
    r.raise_for_status()
    id_map_raw = r.json()

    gene_to_string = {}
    string_to_gene = {}
    for entry in id_map_raw:
        gene = entry.get("queryItem", "")
        sid = entry.get("stringId", "")
        if gene and sid and gene not in gene_to_string:
            gene_to_string[gene] = sid
            string_to_gene[sid] = gene
    mapped = len(gene_to_string)
    print(f"  Mapped {mapped}/{len(query_ids)} genes to STRING IDs "
          f"({100 * mapped / len(query_ids):.1f}%)")
    if mapped == 0:
        raise ValueError("No genes mapped to STRING -- check gene symbol format")
    if mapped / len(query_ids) < 0.70:
        print(f"  [WARN] STRING mapping rate below 70% -- this caps the "
              f"achievable non-isolated-node fraction independent of the "
              f"confidence threshold. Report this rate explicitly in "
              f"Methods, distinct from the isolated-node-after-confidence-"
              f"filtering statistic.")

    url2 = f"{STRING_API}/json/network"
    params2 = {
        "identifiers": "\r".join(gene_to_string.values()),
        "species": SPECIES,
        "required_score": confidence,
    }
    r2 = requests.post(url2, data=params2, timeout=300)
    r2.raise_for_status()
    interactions = r2.json()
    if not interactions:
        print("  WARNING: No interactions returned from STRING API")
        return pd.DataFrame(columns=["gene1", "gene2", "score"])

    edges = []
    for item in interactions:
        g1 = string_to_gene.get(item.get("stringId_A", ""), "")
        g2 = string_to_gene.get(item.get("stringId_B", ""), "")
        sc = item.get("score", 0)
        if g1 and g2 and g1 != g2:
            edges.append({"gene1": g1, "gene2": g2, "score": sc / 1000.0})

    df = pd.DataFrame(edges)
    print(f"  STRING edges found: {len(df)}")
    return df


def build_rna_graph(gene_list, confidence=900):
    """
    Build RNA gene graph from STRING PPI.

    gene_list may contain VERSIONED Ensembl Gene IDs (e.g. "ENSG...13").
    These are stripped to query STRING, but gene_to_idx (the canonical
    node ordering used everywhere downstream) stays keyed on the
    ORIGINAL versioned gene_list entries -- only the STRING query/response
    handling is version-agnostic, the rest of the pipeline is untouched.
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    n_genes = len(gene_list)

    query_ids = [g.split(".")[0] for g in gene_list]
    stripped_to_original = {}
    for original, stripped in zip(gene_list, query_ids):
        if stripped in stripped_to_original:
            print(f"  [WARN] duplicate stripped ID {stripped} "
                  f"(from {original} and {stripped_to_original[stripped]}) "
                  f"-- keeping first occurrence, second node will be isolated")
            continue
        stripped_to_original[stripped] = original

    edges_df = download_string(query_ids, confidence)

    src, dst, weights = [], [], []
    for _, row in edges_df.iterrows():
        g1_stripped, g2_stripped, sc = row["gene1"], row["gene2"], row["score"]
        g1 = stripped_to_original.get(g1_stripped, g1_stripped)
        g2 = stripped_to_original.get(g2_stripped, g2_stripped)
        if g1 in gene_to_idx and g2 in gene_to_idx:
            i, j = gene_to_idx[g1], gene_to_idx[g2]
            src += [i, j]
            dst += [j, i]
            weights += [sc, sc]

    if not src:
        print("  WARNING: No edges built -- using empty graph with self-loops only")
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros(0, dtype=torch.float)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float)

    degree = defaultdict(int)
    for i in range(edge_index.shape[1]):
        degree[edge_index[0, i].item()] += 1

    n_edges = edge_index.shape[1] // 2
    isolated = sum(1 for i in range(n_genes) if degree[i] == 0)
    mean_deg = np.mean([degree[i] for i in range(n_genes)])

    print(f"\n  RNA Graph Statistics:")
    print(f"    Nodes:          {n_genes}")
    print(f"    Edges (undir):  {n_edges}")
    print(f"    Mean degree:    {mean_deg:.2f}")
    print(f"    Isolated nodes: {isolated} / {n_genes} "
          f"({100 * isolated / n_genes:.1f}%)")
    if isolated / n_genes > 0.30:
        print(f"    [WARN] >30% isolated -- RNA branch is partially MLP-like "
              f"for these nodes. State in Methods, and separately report "
              f"the STRING-mapping-rate cause vs confidence-threshold cause.")

    return edge_index, edge_weight, {
        "n_nodes": n_genes, "n_edges": n_edges,
        "mean_degree": mean_deg, "isolated": isolated,
        "isolated_frac": isolated / n_genes,
    }


# ---- miRTarBase v9 Jaccard graph -------------------------------------------

def _find_column(df, exact_names, substring_fallback, exclude_substrings=()):
    cols_lower = {c.lower(): c for c in df.columns}
    for name in exact_names:
        if name in cols_lower:
            return cols_lower[name]
    candidates = [c for c in df.columns
                  if substring_fallback in c.lower()
                  and not any(ex in c.lower() for ex in exclude_substrings)]
    if not candidates:
        raise ValueError(f"No column found matching {exact_names} or "
                          f"substring '{substring_fallback}'")
    return candidates[0]


def load_mirtarbase(mirna_list, mirtarbase_path=None):
    """
    Load miRTarBase experimentally validated interactions.
    Returns dict: {mirna: set_of_target_genes}

    IMPORTANT naming-convention bridge: mirna_list uses miRBase PRECURSOR
    naming (e.g. "hsa-mir-1269a", lowercase "mir", no arm suffix), but
    miRTarBase's miRNA column uses MATURE STRAND naming (e.g.
    "hsa-miR-1269a-5p", capital "miR", plus -5p/-3p arm suffix) -- these
    are different biological entities (one precursor hairpin can yield two
    distinct mature strands with different target genes). A direct string
    match between these conventions recovers almost nothing (confirmed
    empirically: 2/500 cohort miRNAs matched naively, vs 439/500 (87.8%)
    after stripping the arm suffix and matching at the precursor level).

    This aggregates target genes ACROSS both arms of each precursor into
    one combined target set per precursor node -- a real modeling choice
    (5p and 3p arms can have substantially different target profiles),
    made here because the graph's node list is precursor-level and this
    is the natural way to assign a precursor a target set. State this
    explicitly in Methods.
    """
    print("\nBuilding miRNA-target graph from miRTarBase...")

    if mirtarbase_path and Path(mirtarbase_path).exists():
        print(f"  Loading from: {mirtarbase_path}")
        path_str = str(mirtarbase_path)
        if path_str.endswith(".xlsx"):
            df = pd.read_excel(mirtarbase_path)
        else:
            df = pd.read_csv(mirtarbase_path)

        print(f"  [CHECK] real columns found: {df.columns.tolist()}")

        mirna_col = _find_column(df, exact_names=["mirna"], substring_fallback="mirna")
        target_col = _find_column(df, exact_names=["target gene"],
                                   substring_fallback="target",
                                   exclude_substrings=["entrez"])
        species_col = _find_column(df, exact_names=["species (mirna)"],
                                    substring_fallback="species")
        print(f"  [CHECK] using mirna_col='{mirna_col}', "
              f"target_col='{target_col}', species_col='{species_col}'")

        n_before = len(df)
        df = df[df[species_col].str.lower() == "hsa"]
        print(f"  Filtered to human (hsa) rows: {len(df)} / {n_before}")

        def to_precursor_name(mature_name):
            name = str(mature_name).lower()
            if name.endswith("-5p") or name.endswith("-3p"):
                name = name.rsplit("-", 1)[0]
            return name

        df["precursor_name"] = df[mirna_col].apply(to_precursor_name)

        mirna_set = set(mirna_list)
        df_filtered = df[df["precursor_name"].isin(mirna_set)]
        grouped = df_filtered.groupby("precursor_name")[target_col].apply(set)
        targets = defaultdict(set, grouped.to_dict())
    else:
        print("  miRTarBase file not found locally.")
        print("  Download from: https://mirtarbase.cuhk.edu.cn/")
        print("  Place at: data/external/miRTarBase_MTI.csv")
        print("  Using empty target sets -- graph will have no edges.")
        print("  [WARN] Run build_graphs.py again after downloading miRTarBase.")
        targets = {m: set() for m in mirna_list}

    covered = sum(1 for m in mirna_list if m in targets and targets[m])
    print(f"  miRNAs with targets: {covered}/{len(mirna_list)} "
          f"({100*covered/len(mirna_list):.1f}%)")
    return targets

def build_mirna_graph(mirna_list, mirtarbase_path=None, jaccard_thresh=0.3):
    """Build miRNA graph using shared-target Jaccard similarity."""
    targets = load_mirtarbase(mirna_list, mirtarbase_path)
    n_mirnas = len(mirna_list)
    mir_to_idx = {m: i for i, m in enumerate(mirna_list)}

    src, dst, weights = [], [], []
    pairs_checked = 0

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
            pairs_checked += 1
            intersection = len(t1 & t2)
            union = len(t1 | t2)
            jaccard = intersection / union if union > 0 else 0.0
            if jaccard >= jaccard_thresh:
                src += [i, j]
                dst += [j, i]
                weights += [jaccard, jaccard]

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros(0, dtype=torch.float)

    degree = defaultdict(int)
    for i in range(edge_index.shape[1]):
        degree[edge_index[0, i].item()] += 1

    n_edges = edge_index.shape[1] // 2
    isolated = sum(1 for i in range(n_mirnas) if degree[i] == 0)
    mean_deg = np.mean([degree[i] for i in range(n_mirnas)])

    print(f"\n  miRNA Graph Statistics:")
    print(f"    Nodes:          {n_mirnas}")
    print(f"    Edges (undir):  {n_edges}")
    print(f"    Mean degree:    {mean_deg:.2f}")
    print(f"    Isolated nodes: {isolated} / {n_mirnas} "
          f"({100 * isolated / n_mirnas:.1f}%)")

    return edge_index, edge_weight, {
        "n_nodes": n_mirnas, "n_edges": n_edges,
        "mean_degree": mean_deg, "isolated": isolated,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gene_file",
                        default="data/processed/rnaseq_gene_list_fold0.txt",
                        help="Fold-0 gene list from preprocess_rnaseq.py")
    parser.add_argument("--mirna_file",
                        default="data/processed/mirna_list_fold0.txt",
                        help="Fold-0 miRNA list from preprocess_mirna.py")
    parser.add_argument("--mirtarbase",
                        default="data/external/miRTarBase_MTI.csv",
                        help="miRTarBase v9 file (download separately)")
    parser.add_argument("--string_confidence", type=int, default=900)
    parser.add_argument("--jaccard_threshold", type=float, default=0.1327)
    args = parser.parse_args()

    print("=" * 55)
    print("Building RNA Gene Graph (STRING v12)")
    print("=" * 55)

    if not Path(args.gene_file).exists():
        raise FileNotFoundError(
            f"Gene list not found: {args.gene_file}\n"
            "Run preprocess_rnaseq.py first."
        )
    gene_list = [l.strip() for l in open(args.gene_file) if l.strip()]
    print(f"Gene list: {len(gene_list)} genes")

    rna_ei, rna_ew, rna_stats = build_rna_graph(gene_list, args.string_confidence)

    torch.save(rna_ei, GRAPH_DIR / "rna_edge_index.pt")
    torch.save(rna_ew, GRAPH_DIR / "rna_edge_weight.pt")
    print(f"Saved: {GRAPH_DIR}/rna_edge_index.pt")

    print("\n" + "=" * 55)
    print("Building miRNA Graph (miRTarBase v9 Jaccard)")
    print("=" * 55)

    if not Path(args.mirna_file).exists():
        raise FileNotFoundError(
            f"miRNA list not found: {args.mirna_file}\n"
            "Run preprocess_mirna.py first."
        )
    mirna_list = [l.strip() for l in open(args.mirna_file) if l.strip()]
    print(f"miRNA list: {len(mirna_list)} miRNAs")

    mir_ei, mir_ew, mir_stats = build_mirna_graph(
        mirna_list,
        mirtarbase_path=args.mirtarbase,
        jaccard_thresh=args.jaccard_threshold,
    )

    torch.save(mir_ei, GRAPH_DIR / "mirna_edge_index.pt")
    torch.save(mir_ew, GRAPH_DIR / "mirna_edge_weight.pt")
    print(f"Saved: {GRAPH_DIR}/mirna_edge_index.pt")

    stats_path = GRAPH_DIR / "graph_stats.txt"
    with open(stats_path, "w") as f:
        f.write("RNA Graph\n")
        for k, v in rna_stats.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nmiRNA Graph\n")
        for k, v in mir_stats.items():
            f.write(f"  {k}: {v}\n")
    print(f"\nStats saved: {stats_path}")

    print("\n--- Sensitivity Analysis (run separately) ---")
    print("  RNA graph:   --string_confidence 700")
    print("  RNA graph:   --string_confidence 800")
    print("  miRNA graph: --jaccard_threshold 0.2")
    print("  miRNA graph: --jaccard_threshold 0.4")


if __name__ == "__main__":
    main()
