"""
preprocess_mutations.py (v3 — per-patient SigProfiler runs, robust ID handling)
MAF -> COSMIC SBS v3.3 decomposition (exome=True) + 40-pathway binary
burden + log1p(TMB) + 50 driver gene binary flags.
Output: data/processed/mutations_processed.pkl
        [N_samples x 119]  (28 SBS + 40 pathway + 1 TMB + 50 drivers)

KEY FIX (v3): SigProfilerMatrixGenerator was found to silently rewrite or
fabricate sample barcodes during batched VCF-style parsing rather than
reliably using our supplied Tumor_Sample_Barcode values, making batched
output unjoinable back to our patient IDs. Fix: run ONE PATIENT AT A TIME,
tag each single-row result with OUR patient_id directly. SBS decomposition
(NNLS against COSMIC reference) is mathematically independent per sample,
so this is equivalent to a batched run, at the cost of ~3-4s overhead per
patient from repeated matrix-generation setup.
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DRIVER_GENES = [
    "TP53","PIK3CA","CDH1","GATA3","MAP3K1","MLL3","PTEN","MAP2K4",
    "RB1","CBFB","RUNX1","AKT1","CDKN1B","SF3B1","TBX3","NCOR1",
    "CTCF","FOXA1","BRCA1","BRCA2","ERBB2","ERBB3","KRAS","NRAS",
    "BRAF","MYC","CCND1","CDK4","CDK6","CDKN2A","FGFR1","FGFR2",
    "EGFR","MET","NOTCH1","NOTCH2","SMAD4","SMAD2","ARID1A","KDM6A",
    "NF1","TSC1","TSC2","VHL","ATM","CHEK2","PALB2","RAD51C",
    "MUTYH","MLH1"
]
assert len(DRIVER_GENES) == 50

CANCER_PATHWAYS = {
    "PI3K_AKT":      ["PIK3CA","PIK3R1","AKT1","AKT2","PTEN","PIK3CB"],
    "RAS_MAPK":      ["KRAS","NRAS","HRAS","BRAF","RAF1","MAP2K1","MAP2K2"],
    "CELL_CYCLE":    ["CDKN2A","CDK4","CDK6","CCND1","RB1","E2F1","CDKN1B"],
    "DNA_REPAIR":    ["BRCA1","BRCA2","PALB2","RAD51C","ATM","CHEK2","CHEK1"],
    "ER_SIGNALING":  ["ESR1","FOXA1","GATA3","TBX3","NCOR1","NCOR2"],
    "HER2_ERBB":     ["ERBB2","ERBB3","ERBB4","EGFR","GRB7"],
    "WNT":           ["APC","CTNNB1","AXIN1","AXIN2","RNF43","TCF7L2"],
    "NOTCH":         ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","FBXW7","MAML1"],
    "TGF_BETA":      ["SMAD2","SMAD3","SMAD4","TGFBR1","TGFBR2"],
    "APOPTOSIS":     ["TP53","BCL2","MCL1","BAX","CASP3","CASP8","FAS"],
    "MYC":           ["MYC","MYCN","MAX","MXD1"],
    "CHROMATIN":     ["ARID1A","ARID1B","SMARCA4","SMARCB1","KDM6A","EZH2"],
    "SPLICING":      ["SF3B1","U2AF1","SRSF2","ZRSR2"],
    "HIPPO":         ["NF2","LATS1","LATS2","YAP1","WWTR1"],
    "FGFR":          ["FGFR1","FGFR2","FGFR3","FGFR4","FGF3","FGF4"],
    "MET_HGF":       ["MET","HGF","EGFR"],
    "VEGF":          ["VEGFA","VEGFB","KDR","FLT1","NRP1"],
    "MTOR":          ["MTOR","RPTOR","RICTOR","TSC1","TSC2","DEPDC5"],
    "JAK_STAT":      ["JAK1","JAK2","STAT3","STAT5A","STAT5B","SOCS1"],
    "NF_KB":         ["NFKB1","NFKBIA","RELA","IKBKA","IKBKB","TRAF2"],
    "HORMONE_AR":    ["AR","KLK3","FOXA1","HOXB13"],
    "TELOMERE":      ["TERT","ATRX","DAXX"],
    "IMMUNE_EVADE":  ["CD274","PDCD1LG2","B2M","HLA-A","HLA-B"],
    "ANGIOGENESIS":  ["HIF1A","EPAS1","VHL","VEGFA","ANGPT1"],
    "METABOLISM":    ["IDH1","IDH2","SDH8","FH","CS"],
    "INVASION":      ["CDH1","VIM","TWIST1","ZEB1","SNAI1","MMP2"],
    "STEM_CELL":     ["SOX2","OCT4","NANOG","KLF4","MYC"],
    "PROTEOSTASIS":  ["HSP90AA1","HSPA5","UBB","MDM2"],
    "RNA_PROCESS":   ["DICER1","DROSHA","XPO5","AGO2"],
    "COHESIN":       ["STAG2","SMC1A","SMC3","RAD21"],
    "SWI_SNF":       ["SMARCA4","SMARCA2","ARID1A","ARID2","PBRM1"],
    "POLYCOMB":      ["EZH2","EED","SUZ12","BMI1","RING1"],
    "MMR":           ["MLH1","MSH2","MSH6","PMS2","EPCAM"],
    "NER":           ["ERCC1","ERCC2","ERCC3","XPA","XPC"],
    "BER":           ["OGG1","MUTYH","APEX1","XRCC1","PARP1"],
    "FANCONI":       ["FANCA","FANCC","FANCD2","FANCE","FANCF","BRCA2"],
    "REPLICATION":   ["POLE","POLD1","RFC1","PCNA","MCM2"],
    "OXIDATIVE":     ["NFE2L2","KEAP1","SOD1","SOD2","CAT"],
    "LIPID":         ["FASN","ACACA","SREBF1","HMGCR","LDLR"],
    "GLYCOLYSIS":    ["HK2","PKM","LDHA","G6PD","PFKL"],
}
assert len(CANCER_PATHWAYS) == 40

NONSYNONYMOUS = [
    "Missense_Mutation","Nonsense_Mutation","Frame_Shift_Del",
    "Frame_Shift_Ins","Splice_Site","In_Frame_Del","In_Frame_Ins",
    "Translation_Start_Site","Nonstop_Mutation"
]

def to_patient_id(tcga_sample_id):
    return "-".join(tcga_sample_id.split("-")[:3])

def load_filename_to_patient_map(modality, mapping_path="data/uuid_to_sample.csv"):
    mapping_df = pd.read_csv(mapping_path)
    sub = mapping_df[mapping_df["modality"] == modality]
    tumor = sub[sub["sample_type"] == "Primary Tumor"]
    if len(tumor) > 0:
        sub = tumor
    return {row["file_name"]: to_patient_id(row["sample_id"])
            for _, row in sub.iterrows()}

def load_maf(raw_dir, target_samples):
    print("Loading MAF files...")
    fname_to_patient = load_filename_to_patient_map("mutations")
    target_set = set(target_samples)

    raw_path = Path(raw_dir)
    files = list(raw_path.glob("*.maf")) + list(raw_path.glob("*.maf.gz"))
    if not files:
        raise FileNotFoundError(f"No MAF files found in {raw_dir}")

    mafs = []
    n_skipped_no_map = n_skipped_not_target = n_loaded = 0

    for f in files:
        patient_id = fname_to_patient.get(f.name)
        if patient_id is None:
            n_skipped_no_map += 1
            continue
        if patient_id not in target_set:
            n_skipped_not_target += 1
            continue
        try:
            df = pd.read_csv(f, sep="\t", comment="#", low_memory=False)
            df["patient_id"] = patient_id
            mafs.append(df)
            n_loaded += 1
        except Exception as e:
            print(f"  Warning: could not load {f.name}: {e}")

    print(f"  MAF files loaded: {n_loaded}")
    print(f"  Skipped (no UUID mapping): {n_skipped_no_map}")
    print(f"  Skipped (not in target cohort): {n_skipped_not_target}")

    if not mafs:
        raise ValueError("No MAF files matched the target cohort")

    maf = pd.concat(mafs, ignore_index=True)
    print(f"  Total mutations loaded: {len(maf)}")

    maf = maf[maf["Variant_Classification"].isin(NONSYNONYMOUS)]
    print(f"  After nonsynonymous filter: {len(maf)} mutations, "
          f"{maf['patient_id'].nunique()} patients")
    return maf

def run_sigprofiler(maf, output_dir, sample_col="patient_id"):
    """
    Run SigProfilerAssignment ONE PATIENT AT A TIME -- see module docstring
    for why batched runs are unsafe with this library version.
    """
    print("\nRunning SigProfilerAssignment (COSMIC SBS v3.3), one patient at a time...")
    print("  NOTE: First run downloads ~15GB reference genome -- may take 1-2 hours")

    from SigProfilerAssignment import Analyzer as Analyze
    import glob

    sig_dir = Path(output_dir) / "sigprofiler_tmp"
    sig_dir.mkdir(parents=True, exist_ok=True)

    patients = maf[sample_col].unique()
    print(f"  Total patients to process: {len(patients)}")

    all_sbs_rows = {}
    failed_patients = []

    for i, patient_id in enumerate(patients):
        patient_maf = maf[maf[sample_col] == patient_id].copy()
        patient_maf = patient_maf.drop(columns=["Tumor_Sample_Barcode"], errors="ignore")
        patient_maf["Tumor_Sample_Barcode"] = patient_id

        patient_dir = sig_dir / f"patient_{i}"
        maf_input_dir = patient_dir / "maf_input"
        maf_input_dir.mkdir(parents=True, exist_ok=True)
        maf_out = maf_input_dir / f"{patient_id}.maf"
        patient_maf.to_csv(maf_out, sep="\t", index=False)

        out_path = str(patient_dir / "assignment_output")
        try:
            Analyze.cosmic_fit(
                samples=str(maf_input_dir),
                output=out_path,
                input_type="vcf",
                context_type="96",
                cosmic_version=3.3,
                exome=True,
                genome_build="GRCh38",
                nnls_remove_penalty=0.05,
                make_plots=False,
                verbose=False,
            )
            candidates = glob.glob(str(Path(out_path) / "**" / "*Activities*.txt"),
                                   recursive=True)
            if not candidates:
                failed_patients.append(patient_id)
                continue

            result = pd.read_csv(candidates[0], sep="\t", index_col=0)
            row = result.iloc[0]
            row_sum = row.sum()
            all_sbs_rows[patient_id] = row / row_sum if row_sum > 0 else row

        except Exception as e:
            print(f"    [{i+1}/{len(patients)}] {patient_id}: FAILED ({e})")
            failed_patients.append(patient_id)
            continue

        if (i + 1) % 25 == 0 or (i + 1) == len(patients):
            print(f"    Progress: {i+1}/{len(patients)} processed "
                  f"({len(failed_patients)} failed so far)")

    if failed_patients:
        print(f"\n  WARNING: {len(failed_patients)} patients failed SBS decomposition. "
              f"These will be excluded here and zero-embedded at training time "
              f"via modality_presence.pkl")

    sbs_df = pd.DataFrame(all_sbs_rows).T
    sbs_cols = [c for c in sbs_df.columns if c.startswith("SBS")]
    sbs_df = sbs_df[sbs_cols]

    print(f"\n  SigProfiler complete: {sbs_df.shape[0]} patients x {sbs_df.shape[1]} signatures")
    return sbs_df

def compute_pathway_burden(maf, sample_col="patient_id"):
    print("\nComputing pathway mutation burden...")
    samples = maf[sample_col].unique()
    rows = {}
    for s in samples:
        s_genes = set(maf[maf[sample_col] == s]["Hugo_Symbol"].tolist())
        rows[s] = {pw: 1 if s_genes & set(genes) else 0
                   for pw, genes in CANCER_PATHWAYS.items()}
    df = pd.DataFrame(rows).T
    print(f"  Pathway burden: {df.shape}")
    return df

def compute_tmb(maf, exome_mb=35.0, sample_col="patient_id"):
    print("Computing TMB...")
    tmb = maf.groupby(sample_col).size() / exome_mb
    tmb = np.log1p(tmb).rename("log1p_TMB")
    return tmb.to_frame()

def compute_driver_flags(maf, sample_col="patient_id"):
    print("Computing driver gene flags...")
    samples = maf[sample_col].unique()
    rows = {}
    for s in samples:
        s_genes = set(maf[maf[sample_col] == s]["Hugo_Symbol"].tolist())
        rows[s] = {g: 1 if g in s_genes else 0 for g in DRIVER_GENES}
    df = pd.DataFrame(rows).T
    print(f"  Driver flags: {df.shape}")
    return df

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir",     default="data/raw/mutations")
    parser.add_argument("--sample_file", default="data/intersection_samples.txt")
    parser.add_argument("--output_dir",  default="data/processed")
    parser.add_argument("--test_subset", type=int, default=0,
                        help="If >0, only process this many patients (for testing)")
    args = parser.parse_args()

    intersection = [l.strip() for l in open(args.sample_file)]
    print(f"Target cohort: {len(intersection)} patients")

    maf = load_maf(args.raw_dir, intersection)

    if args.test_subset > 0:
        subset_patients = maf["patient_id"].unique()[:args.test_subset]
        maf = maf[maf["patient_id"].isin(subset_patients)]
        print(f"\n  TEST MODE: subset to {len(subset_patients)} patients, "
              f"{len(maf)} mutations")

    sbs_df = run_sigprofiler(maf, args.output_dir, "patient_id")

    target_sbs = [f"SBS{i}" for i in
                  [1,2,3,4,5,6,8,9,10,11,13,15,17,18,20,
                   22,23,24,26,28,29,30,31,33,35,37,38,40]]
    for col in target_sbs:
        if col not in sbs_df.columns:
            sbs_df[col] = 0.0
    sbs_df = sbs_df[target_sbs]

    pathway_df = compute_pathway_burden(maf, "patient_id")
    tmb_df     = compute_tmb(maf, sample_col="patient_id")
    driver_df  = compute_driver_flags(maf, "patient_id")

    all_samples = sorted(set(sbs_df.index) & set(pathway_df.index) &
                         set(tmb_df.index) & set(driver_df.index))
    print(f"\n  Samples with ALL components present: {len(all_samples)} "
          f"(sbs={len(sbs_df.index)}, pathway={len(pathway_df.index)}, "
          f"tmb={len(tmb_df.index)}, driver={len(driver_df.index)})")

    mut_matrix = pd.concat([
        sbs_df.loc[all_samples],
        pathway_df.loc[all_samples],
        tmb_df.loc[all_samples],
        driver_df.loc[all_samples],
    ], axis=1)

    assert mut_matrix.shape[1] == 119, f"Expected 119 cols, got {mut_matrix.shape[1]}"
    print(f"  Mutation matrix: {mut_matrix.shape}  (28+40+1+50=119)")

    mut_matrix = mut_matrix.fillna(0.0)

    suffix = f"_test{args.test_subset}" if args.test_subset > 0 else ""
    out_path = OUT_DIR / f"mutations_processed{suffix}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(mut_matrix, f)
    print(f"Saved: {out_path}")

    print("\n--- QC ---")
    print(f"  Samples: {mut_matrix.shape[0]}")
    if len(tmb_df) > 0:
        print(f"  TMB range: {tmb_df['log1p_TMB'].min():.2f} - {tmb_df['log1p_TMB'].max():.2f}")
    print(f"  Driver gene sparsity: {(driver_df==0).values.mean()*100:.1f}% zeros")
    print(f"  Pathway sparsity: {(pathway_df==0).values.mean()*100:.1f}% zeros")

if __name__ == "__main__":
    main()
