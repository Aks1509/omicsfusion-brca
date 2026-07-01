"""
build_mirna_node_features.py
Builds split-independent miRNA node feature components:
  - miRBase family PCA embedding (20-dim)
  - miRTarBase target count (log1p, scalar)
  - PhyloP conservation score (scalar)
These are combined with per-patient expression in the dataset class.

Output:
  data/processed/mirna_family_pca.pt      [n_mirnas x 20]
  data/processed/mirna_target_count.pt    [n_mirnas]
  data/processed/mirna_conservation.pt    [n_mirnas]
  data/processed/mirna_static_features.pt [n_mirnas x 22]  (pca+count+conservation)

REVISION HISTORY / FIXES vs original draft:
  1. Family assignment now uses the REAL miRBase 3-table join (mirna.txt /
     mirna_2_prefam.txt / mirna_prefam.txt), validated this session against
     5 known human miRNAs incl. the non-trivial hsa-mir-200a -> mir-8
     cross-species check. The old miFam.dat single-file parser and the
     name-heuristic fallback are REMOVED -- miFam.dat does not exist at the
     URL the old code pointed to (404, confirmed), and the heuristic
     fallback was actively wrong (blind suffix-stripping of "-1"/"-2"/"-3"
     can merge or split families incorrectly with no anchoring to real
     isoform/arm nomenclature).
  2. miRNAs with NO resolved family (959/1984 in our validated run) are no
     longer given a unique "unknown_{name}" singleton one-hot column each.
     That created ~959 spurious orthogonal PCA dimensions that would
     dominate variance structure alongside ~1025 real shared-family
     dimensions. They now share a SINGLE "no_family_assigned" bucket
     column instead, which is the defensible choice: "no family info" is
     itself a real, shared piece of information, not ~959 unique signals.
  3. PhyloP conservation: the old fallback fabricated a "conservation
     score" purely from the numeric ID embedded in the miRNA's name
     (lower ID -> higher fake score). This conflates miRBase
     discovery/naming order with evolutionary conservation -- there is no
     causal relationship between them, and shipping this into training
     data risks teaching the model a spurious signal mislabeled as
     biological conservation. This script now REFUSES to run past this
     step without a real PhyloP file unless --allow_stub_phylop is passed
     explicitly, in which case the stub is clearly logged as fake and
     zero-filled (not a disguised proxy).
  4. miRTarBase column detection is unchanged pending an actual downloaded
     file to verify real column names against (substring matching on
     "mirna"/"target" is fragile against the real MTI.xlsx schema, which
     has columns like "Target Gene (Entrez ID)" that can collide with a
     naive "target" substring match) -- FLAGGED, not yet fixed, see
     TODO in build_target_counts().
"""

import re
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from collections import defaultdict

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXTERNAL_DIR = Path("data/external")
NO_FAMILY_BUCKET = "no_family_assigned"


# ============================================================================
# Real miRBase 3-table join (validated this session, ported in directly so
# this script has no fragile import-path dependency on a sibling script)
# ============================================================================

def _read_records(path, boundary_pattern, n_fields_expected):
    """
    miRBase mirna.txt / mirna_2_prefam.txt / mirna_prefam.txt have NO real
    line terminators -- records are tab-delimited fields back-to-back, with
    record boundaries only identifiable via regex over the whole file
    content (confirmed against real bytes on this cluster, not assumed).
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        data = fh.read()

    starts = [m.start() for m in re.finditer(boundary_pattern, data)]
    if not starts:
        print(f"  [WARN] no record boundaries found in {path}", file=sys.stderr)
        return

    n_total = len(starts)
    n_bad = 0
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < n_total else len(data)
        fields = data[start:end].split("\t")
        if fields:
            fields[-1] = re.sub(r"(<br>|<p>)+$", "", fields[-1]).strip()
        if len(fields) < n_fields_expected:
            n_bad += 1
            continue
        yield fields

    if n_bad:
        print(f"  [WARN] {path}: {n_bad}/{n_total} records skipped "
              f"(fewer than {n_fields_expected} fields)", file=sys.stderr)


def _parse_mirna_table(path):
    out = {}
    for fields in _read_records(path, r"\d+\tMI\d{7}\t", 9):
        internal_id, accession, name = fields[0], fields[1], fields[2]
        out[internal_id] = (accession, name)
    return out


def _parse_prefam_table(path):
    out = {}
    for fields in _read_records(path, r"\d+\tMIPF\d+\t", 3):
        internal_id, fam_acc, fam_name = fields[0], fields[1], fields[2]
        out[internal_id] = (fam_acc, fam_name)
    return out


def _parse_join_table(path):
    out = defaultdict(list)
    for fields in _read_records(path, r"\d+\t\d+", 2):
        mirna_id, prefam_id = fields[0], fields[1]
        out[mirna_id].append(prefam_id)
    return out


def build_real_family_lookup(human_only=True):
    """Returns dict: mirna_name -> family_name (validated join, see header)."""
    mirna_path = EXTERNAL_DIR / "mirna.txt"
    prefam_path = EXTERNAL_DIR / "mirna_prefam.txt"
    join_path = EXTERNAL_DIR / "mirna_2_prefam.txt"

    for p in (mirna_path, prefam_path, join_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required miRBase table not found: {p}\n"
                f"This script requires the real 3-table miRBase schema "
                f"(mirna.txt, mirna_2_prefam.txt, mirna_prefam.txt), not "
                f"the deprecated single-file miFam.dat (which 404s at the "
                f"old URL). See data/external/README.md."
            )

    mirna_table = _parse_mirna_table(mirna_path)
    prefam_table = _parse_prefam_table(prefam_path)
    join_table = _parse_join_table(join_path)

    name_to_family = {}
    n_total, n_no_family = 0, 0
    for internal_id, (accession, name) in mirna_table.items():
        if human_only and not name.startswith("hsa-"):
            continue
        n_total += 1
        prefam_ids = join_table.get(internal_id, [])
        fam_record = prefam_table.get(prefam_ids[0]) if prefam_ids else None
        if fam_record is None:
            n_no_family += 1
            continue
        name_to_family[name] = fam_record[1]

    print(f"  Real miRBase join: {n_total} human miRNAs scanned, "
          f"{n_total - n_no_family} resolved to a family, "
          f"{n_no_family} unresolved -> '{NO_FAMILY_BUCKET}' bucket")
    return name_to_family


# ============================================================================
# miRBase family PCA embedding
# ============================================================================

def build_family_embedding(mirna_list, n_components=20):
    """
    Build miRBase family PCA embedding using the REAL validated 3-table join.
    miRNAs with no resolved family share a single NO_FAMILY_BUCKET column
    rather than each getting a unique singleton column (see header notes).
    Returns: [n_mirnas x n_components] numpy array
    """
    print("\nBuilding miRBase family PCA embedding...")

    name_to_family = build_real_family_lookup(human_only=True)

    mirna_families = []
    n_unresolved = 0
    for m in mirna_list:
        fam = name_to_family.get(m)
        if fam is None:
            fam = NO_FAMILY_BUCKET
            n_unresolved += 1
        mirna_families.append(fam)

    if n_unresolved:
        print(f"  {n_unresolved}/{len(mirna_list)} miRNAs in your cohort "
              f"had no resolved family -> bucketed as '{NO_FAMILY_BUCKET}'")

    unique_fams = sorted(set(mirna_families))
    fam_to_idx = {f: i for i, f in enumerate(unique_fams)}

    onehot = np.zeros((len(mirna_list), len(unique_fams)), dtype=np.float32)
    for i, fam in enumerate(mirna_families):
        onehot[i, fam_to_idx[fam]] = 1.0

    print(f"  miRNA families: {len(unique_fams)} unique "
          f"(including the shared no-family bucket)")
    print(f"  One-hot matrix: {onehot.shape}")

    assert onehot.max() <= 1.0 and onehot.min() >= 0.0, \
        "Family matrix contains non-binary values -- check input"

    n_comp = min(n_components, onehot.shape[1] - 1, onehot.shape[0] - 1)
    if n_comp < n_components:
        print(f"  [WARN] only {n_comp} PCA components possible "
              f"(requested {n_components}) -- will zero-pad")

    pca = PCA(n_components=max(n_comp, 1), random_state=42)
    embedding = pca.fit_transform(onehot)

    if n_comp < n_components:
        padding = np.zeros((len(mirna_list), n_components - n_comp))
        embedding = np.concatenate([embedding, padding], axis=1)

    var_explained = pca.explained_variance_ratio_.sum()
    print(f"  PCA: {n_components} components, "
          f"variance explained: {var_explained:.3f}")

    return embedding.astype(np.float32)


# ============================================================================
# miRTarBase target count
# ============================================================================

def build_target_counts(mirna_list, mirtarbase_path=None):
    """
    log1p(number of experimentally validated targets) per miRNA.
    Returns: [n_mirnas] numpy array

    TODO (flagged, not fixed): column auto-detection via substring matching
    on "mirna"/"target" is fragile against the real miRTarBase MTI.xlsx
    schema. The real file is known to have columns including "miRNA",
    "Target Gene", and "Target Gene (Entrez ID)" -- naive substring matching
    on "target" could grab the Entrez ID column instead of the gene symbol
    column depending on column order. DO NOT TRUST THIS until verified
    against the actual downloaded file's df.columns.tolist() output.
    """
    print("\nBuilding miRTarBase target counts...")

    target_counts = defaultdict(int)

    if mirtarbase_path and Path(mirtarbase_path).exists():
        try:
            if str(mirtarbase_path).endswith(".xlsx"):
                df = pd.read_excel(mirtarbase_path)
            else:
                # BUG FIX: real miRTarBase 2025 release is comma-delimited,
                # not tab-delimited (confirmed empirically -- same fix
                # already applied in build_graphs.py's load_mirtarbase()).
                df = pd.read_csv(mirtarbase_path)

            print(f"  [CHECK] real columns found: {df.columns.tolist()}")
            print(f"  [CHECK] verify mirna_col/target_col below are correct "
                  f"before trusting output -- substring matching is fragile")

            mirna_col = [c for c in df.columns if "mirna" in c.lower()][0]
            target_candidates = [c for c in df.columns
                                  if "target" in c.lower() or "gene" in c.lower()]
            # Prefer a column literally named "Target Gene" over anything
            # with "Entrez" in it, since Entrez ID columns would also match
            # the "gene" substring and silently produce nonsense counts.
            target_col = next(
                (c for c in target_candidates if "entrez" not in c.lower()),
                target_candidates[0] if target_candidates else None,
            )
            print(f"  [CHECK] using mirna_col='{mirna_col}', "
                  f"target_col='{target_col}'")

            # BUG FIX: same naming-convention mismatch already found and
            # fixed in build_graphs.py's load_mirtarbase() -- mirna_list
            # uses miRBase PRECURSOR naming (e.g. "hsa-mir-1269a"), but
            # miRTarBase's miRNA column uses MATURE STRAND naming (e.g.
            # "hsa-miR-1269a-5p"). Direct string match recovers almost
            # nothing (confirmed: 2/500). Strip the arm suffix to match
            # at the precursor level (confirmed empirically: recovers
            # 439/500, 87.8%, in build_graphs.py's equivalent fix).
            # Also filters to human (hsa) rows explicitly and uses
            # vectorized groupby instead of iterrows() -- file is ~4.67M
            # rows, iterrows() at that scale is impractically slow.
            species_candidates = [c for c in df.columns
                                   if "species" in c.lower()
                                   and "mirna" in c.lower()]
            if species_candidates:
                species_col = species_candidates[0]
                n_before = len(df)
                df = df[df[species_col].str.lower() == "hsa"]
                print(f"  [CHECK] filtered to human rows: {len(df)}/{n_before}")

            def to_precursor_name(mature_name):
                name = str(mature_name).lower()
                if name.endswith("-5p") or name.endswith("-3p"):
                    name = name.rsplit("-", 1)[0]
                return name

            df["precursor_name"] = df[mirna_col].apply(to_precursor_name)
            mirna_set = set(mirna_list)
            df_filtered = df[df["precursor_name"].isin(mirna_set)]
            counts_series = df_filtered.groupby("precursor_name").size()
            target_counts = defaultdict(int, counts_series.to_dict())

            covered = sum(1 for m in mirna_list if target_counts[m] > 0)
            print(f"  miRNAs with targets: {covered}/{len(mirna_list)} "
                  f"({100*covered/len(mirna_list):.1f}%)")
            print(f"  Max targets: {max(target_counts.values()) if target_counts else 0}")
        except Exception as e:
            print(f"  [WARN] {e} -- using zero target counts")
    else:
        print("  miRTarBase not found -- using zero target counts")
        print("  Download: https://mirtarbase.cuhk.edu.cn/")

    counts = np.array([target_counts.get(m, 0)
                       for m in mirna_list], dtype=np.float32)
    counts_log = np.log1p(counts)

    if counts_log.max() > 0:
        counts_log = counts_log / counts_log.max()

    return counts_log


# ============================================================================
# PhyloP conservation scores
# ============================================================================

def build_conservation_scores(mirna_list, phylop_path=None, allow_stub=False):
    """
    PhyloP conservation score per miRNA (46-vertebrate alignment).

    NO FABRICATED PROXY. The original draft derived a fake "conservation"
    score from the numeric ID in the miRNA's name (lower ID -> higher fake
    score), which conflates miRBase discovery/naming order with actual
    evolutionary conservation -- there is no causal link between them, and
    shipping this into training data risks teaching the model a spurious
    signal mislabeled as biology.

    This function now REQUIRES a real PhyloP file. If absent, it raises
    unless allow_stub=True, in which case it returns an explicit all-zero
    stub (clearly logged as fake placeholder data, not disguised as a
    real signal) so the pipeline can still be exercised end-to-end before
    the real download is in place.

    Returns: [n_mirnas] numpy array
    """
    print("\nBuilding PhyloP conservation scores...")

    if phylop_path and Path(phylop_path).exists():
        df = pd.read_csv(phylop_path, sep="\t", names=["mirna", "phylop_score"])
        df = df.set_index("mirna")
        scores = np.array([df["phylop_score"].get(m, 0.0)
                           for m in mirna_list], dtype=np.float32)
        print(f"  Loaded REAL PhyloP scores: "
              f"mean={scores.mean():.3f}, std={scores.std():.3f}")
        scores = (scores - scores.mean()) / (scores.std() + 1e-8)
        return scores

    if not allow_stub:
        raise FileNotFoundError(
            f"PhyloP file not found: {phylop_path}\n"
            "Refusing to fabricate a 'conservation' proxy from miRNA naming "
            "order -- that was the old behavior and it silently encodes a "
            "spurious signal as biology. Download real PhyloP scores from "
            "UCSC (46-way vertebrate alignment bigWig, extracted per miRNA "
            "locus) and place at data/external/mirna_phylop.tsv "
            "(cols: mirna_name, score). To run a placeholder pass anyway "
            "(e.g. for an early end-to-end pipeline smoke test), pass "
            "--allow_stub_phylop explicitly."
        )

    print("  [STUB] --allow_stub_phylop set: PhyloP file not found, "
          "returning EXPLICIT ZERO STUB (not a disguised proxy). "
          "DO NOT USE FOR REAL TRAINING OR ANY PUBLICATION-TRACK RESULT.")
    return np.zeros(len(mirna_list), dtype=np.float32)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirna_file",
                        default="data/processed/mirna_list_fold0.txt")
    parser.add_argument("--mirtarbase",
                        default="data/external/miRTarBase_MTI.csv")
    parser.add_argument("--phylop",
                        default="data/external/mirna_phylop.tsv")
    parser.add_argument("--allow_stub_phylop", action="store_true",
                        help="Allow an explicit zero-stub for PhyloP if the "
                             "real file is missing. NOT for real training.")
    args = parser.parse_args()

    if not Path(args.mirna_file).exists():
        raise FileNotFoundError(
            f"miRNA list not found: {args.mirna_file}\n"
            "Run preprocess_mirna.py first."
        )

    mirna_list = [l.strip() for l in open(args.mirna_file)]
    print(f"miRNA list: {len(mirna_list)} miRNAs")

    family_emb = build_family_embedding(mirna_list)          # [N x 20]

    target_cnt = build_target_counts(
        mirna_list,
        mirtarbase_path=args.mirtarbase if Path(args.mirtarbase).exists() else None
    )                                                          # [N]

    conservation = build_conservation_scores(
        mirna_list,
        phylop_path=args.phylop if Path(args.phylop).exists() else None,
        allow_stub=args.allow_stub_phylop,
    )                                                          # [N]

    torch.save(torch.tensor(family_emb), OUT_DIR / "mirna_family_pca.pt")
    torch.save(torch.tensor(target_cnt), OUT_DIR / "mirna_target_count.pt")
    torch.save(torch.tensor(conservation), OUT_DIR / "mirna_conservation.pt")

    static = np.concatenate([
        family_emb,
        target_cnt.reshape(-1, 1),
        conservation.reshape(-1, 1),
    ], axis=1)

    assert static.shape[1] == 22, \
        f"Expected 22 static dims, got {static.shape[1]}"

    torch.save(torch.tensor(static), OUT_DIR / "mirna_static_features.pt")
    print(f"\nSaved: {OUT_DIR}/mirna_static_features.pt  "
          f"{static.shape} (22-dim static; +3 dynamic = 25-dim total)")

    print("\n--- QC ---")
    print(f"  Family PCA:   {family_emb.shape}, "
          f"range [{family_emb.min():.3f}, {family_emb.max():.3f}]")
    print(f"  Target count: {target_cnt.shape}, "
          f"range [{target_cnt.min():.3f}, {target_cnt.max():.3f}]")
    print(f"  Conservation: {conservation.shape}, "
          f"mean={conservation.mean():.3f}")
    print(f"  NaNs in static: {np.isnan(static).sum()}")

    print("\n--- External Files Needed ---")
    for path, url in [
        ("data/external/miRTarBase_MTI.csv", "https://mirtarbase.cuhk.edu.cn/"),
        ("data/external/mirna_phylop.tsv",
         "UCSC PhyloP bigWig -- extract per miRNA locus"),
    ]:
        status = "found" if Path(path).exists() else "MISSING"
        print(f"  [{status}]  {path}")
        if not Path(path).exists():
            print(f"           -> {url}")


if __name__ == "__main__":
    main()
