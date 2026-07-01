# OmicsFusion-BRCA

> **Does graph structure help in multi-omics breast cancer subtyping?**
> A systematic ablation study. The answer is no.

A rigorous ablation pipeline for PAM50 breast cancer subtype classification using TCGA-BRCA (n=978) across five modalities: RNA-seq, miRNA, DNA methylation, somatic mutations, and clinical features.

---

## Results

5-fold stratified cross-validation, macro-F1:

| Model | Macro-F1 | Std |
|---|---|---|
| RNA-seq MLP (baseline) | **0.8433** | ±0.0411 |
| Gated fusion (5 modalities) | 0.8375 | ±0.0463 |
| RNA + miRNA + methylation concat | 0.8194 | ±0.0169 |
| All-modality concat | 0.8101 | ±0.0305 |
| RNA-GAT encoder only | 0.6328 | ±0.0930 |
| Original GNN (pre-leakage fix) | 0.5165 | — |

The gated fusion model independently learns to weight RNA-seq at 69.4% — four additional modalities share the remaining 30.6% without improving performance.

---

## Key Findings

**Graph structure consistently hurts.** RNA-GAT-only scores 0.6328 ± 0.0930, well below the MLP. High fold variance (0.47–0.72) indicates the graph encodes split-dependent noise rather than stable biology.

**Five leakage and bug classes were identified and fixed** before final evaluation:

- Gene-list leakage (MAD feature selection computed on fold 0, applied globally)
- CpG-list leakage (same pattern for methylation)
- Biotype contamination (38.2% non-coding genes before GENCODE v46 filtering)
- Pre-split global median imputation
- GATv2Conv `edge_dim` silently discarding edge weights

Fixing these improved STRING mapping from 61.8% → 99.2% and reduced graph isolation from 73% → 40.4% of nodes.

**Open direction:** Heterogeneous gene-CpG + miRNA edges (GCOA-Net architecture, literature ceiling 0.852 macro-F1) remain untested with the corrected gene universe.

---

## Repository Structure
You're right, that's ugly — inline comments after filenames is not how READMEs look. Let me write a clean, properly formatted one:
bashcat > README.md << 'READMEEOF'
# OmicsFusion-BRCA

> **Does graph structure help in multi-omics breast cancer subtyping?**
> A systematic ablation study. The answer is no.

A rigorous ablation pipeline for PAM50 breast cancer subtype classification using TCGA-BRCA (n=978) across five modalities: RNA-seq, miRNA, DNA methylation, somatic mutations, and clinical features.

---

## Results

5-fold stratified cross-validation, macro-F1:

| Model | Macro-F1 | Std |
|---|---|---|
| RNA-seq MLP (baseline) | **0.8433** | ±0.0411 |
| Gated fusion (5 modalities) | 0.8375 | ±0.0463 |
| RNA + miRNA + methylation concat | 0.8194 | ±0.0169 |
| All-modality concat | 0.8101 | ±0.0305 |
| RNA-GAT encoder only | 0.6328 | ±0.0930 |
| Original GNN (pre-leakage fix) | 0.5165 | — |

The gated fusion model independently learns to weight RNA-seq at 69.4% — four additional modalities share the remaining 30.6% without improving performance.

---

## Key Findings

**Graph structure consistently hurts.** RNA-GAT-only scores 0.6328 ± 0.0930, well below the MLP. High fold variance (0.47–0.72) indicates the graph encodes split-dependent noise rather than stable biology.

**Five leakage and bug classes were identified and fixed** before final evaluation:

- Gene-list leakage (MAD feature selection computed on fold 0, applied globally)
- CpG-list leakage (same pattern for methylation)
- Biotype contamination (38.2% non-coding genes before GENCODE v46 filtering)
- Pre-split global median imputation
- GATv2Conv `edge_dim` silently discarding edge weights

Fixing these improved STRING mapping from 61.8% → 99.2% and reduced graph isolation from 73% → 40.4% of nodes.

**Open direction:** Heterogeneous gene-CpG + miRNA edges (GCOA-Net architecture, literature ceiling 0.852 macro-F1) remain untested with the corrected gene universe.

---

## Repository Structure
.

├── models/

│   ├── omicsfusion.py          # Full OmicsFusionBRCA GNN

│   ├── gat_encoder.py          # RNAGATEncoder (GATv2Conv)

│   ├── fusion.py               # GatedFusionMLP

│   └── mlp_encoder.py          # Modality MLP encoders

├── preprocessing/

│   ├── preprocess_rnaseq.py    # TCGA RNA-seq + GENCODE v46 biotype filtering

│   ├── preprocess_methylation.py

│   ├── preprocess_mirna.py

│   ├── preprocess_mutations.py

│   ├── preprocess_clinical.py

│   ├── build_graphs.py         # STRING PPI (confidence ≥700) + miRTarBase

│   ├── build_mirna_node_features.py

│   └── harmonise_metabric.py   # Cross-platform validation cohort

├── training/

│   ├── train.py                # Full GNN (5-fold)

│   ├── test_gated_fusion.py    # Gated fusion ablation (5-fold)

│   ├── train_rna_gat_only.py   # RNA-GAT isolated ablation (5-fold)

│   ├── baseline_mlp.py         # RNA-seq MLP baseline

│   └── baseline_latefusion.py  # Late fusion baseline

├── pbs_jobs/                   # PBS scripts for NVIDIA A100 (JIIT HPC)

├── data/

│   ├── external/README.md      # Download instructions for all external files

│   ├── download_tcga.py

│   └── download_metabric.py

├── config/config.yaml

├── tests/

├── environment.yml

└── checkpoints/                # Model weights (not tracked, gitignored)

---

## Quickstart

```bash
conda env create -f environment.yml
conda activate omicsfusion
```

Download data (see [`data/external/README.md`](data/external/README.md) for full instructions):

```bash
python3 data/download_tcga.py
python3 data/download_metabric.py
```

Reproduce results:

```bash
"$CONDA_PREFIX/bin/python3" training/test_gated_fusion.py
"$CONDA_PREFIX/bin/python3" training/train_rna_gat_only.py
```

---

## Data

| Cohort | Source | Samples | Role |
|---|---|---|---|
| TCGA-BRCA | GDC open-access | 978 | Training (5-fold CV) |
| METABRIC | cBioPortal `brca_metabric` | 1,904 | Validation |

Raw and processed files are excluded from version control (29GB total). See [`data/external/README.md`](data/external/README.md) for per-file download instructions.

---

## Environment

- Python 3.9 · PyTorch 2.3.0+cu121 · PyG 2.5.3
- NVIDIA A100-SXM4-80GB · CUDA 12.1
- JIIT HPC cluster · PBS scheduler

---

*Genomics Laboratory, Jaypee University of Information Technology (JUIT), Solan*
