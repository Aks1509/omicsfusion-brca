"""
download_tcga.py — updated for GDC 2024 data model
RNA-seq: STAR - Counts (replaces HTSeq - Counts, migrated 2022)
All other modalities unchanged.
"""

import json
import requests
import time
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR  = BASE_DIR / "raw"
GDC_API  = "https://api.gdc.cancer.gov"

for d in ["rnaseq","mirna","methylation","mutations","clinical"]:
    (RAW_DIR / d).mkdir(parents=True, exist_ok=True)

FIELDS = ["file_id","file_name","cases.submitter_id"]

def gdc_query(filters, size=2000):
    params = {
        "filters": json.dumps(filters),
        "fields":  ",".join(FIELDS),
        "format":  "JSON",
        "size":    str(size)
    }
    r = requests.get(f"{GDC_API}/files", params=params, timeout=60)
    r.raise_for_status()
    hits = r.json()["data"]["hits"]
    total = r.json()["data"]["pagination"]["total"]
    if total > size:
        print(f"  WARNING: {total} files exist but only {size} fetched — increase size param")
    return hits

def download_file(file_id, file_name, out_path, retries=3):
    if out_path.exists():
        return
    url = f"{GDC_API}/data/{file_id}"
    for attempt in range(retries):
        try:
            r = requests.get(url, stream=True, timeout=120)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
            return
        except Exception as e:
            print(f"  Retry {attempt+1}/{retries} for {file_name}: {e}")
            time.sleep(5)
    print(f"  FAILED: {file_name}")

def make_filter(data_type, extra=None):
    must = [
        {"op":"=","content":{"field":"cases.project.project_id","value":"TCGA-BRCA"}},
        {"op":"=","content":{"field":"data_type","value":data_type}},
        {"op":"=","content":{"field":"access","value":"open"}},
    ]
    if extra:
        must.extend(extra)
    return {"op":"and","content":must}

# ── 1. RNA-seq (STAR - Counts) ─────────────────────────────────────────────
print("\n[1/5] RNA-seq (STAR - Counts)")
hits = gdc_query(make_filter(
    "Gene Expression Quantification",
    extra=[{"op":"=","content":{
        "field":"analysis.workflow_type","value":"STAR - Counts"}}]
))
print(f"  Found {len(hits)} files")
for h in tqdm(hits, desc="  RNA-seq"):
    download_file(h["file_id"], h["file_name"],
                  RAW_DIR / "rnaseq" / h["file_name"])

# ── 2. miRNA-seq ───────────────────────────────────────────────────────────
print("\n[2/5] miRNA-seq")
hits = gdc_query(make_filter("miRNA Expression Quantification"))
print(f"  Found {len(hits)} files")
for h in tqdm(hits, desc="  miRNA"):
    download_file(h["file_id"], h["file_name"],
                  RAW_DIR / "mirna" / h["file_name"])

# ── 3. DNA Methylation 450K ────────────────────────────────────────────────
print("\n[3/5] DNA Methylation 450K")
hits = gdc_query(make_filter(
    "Methylation Beta Value",
    extra=[{"op":"=","content":{
        "field":"platform","value":"Illumina Human Methylation 450"}}]
))
print(f"  Found {len(hits)} files")
for h in tqdm(hits, desc="  Methylation"):
    download_file(h["file_id"], h["file_name"],
                  RAW_DIR / "methylation" / h["file_name"])

# ── 4. Somatic Mutations (MAF) ─────────────────────────────────────────────
print("\n[4/5] Somatic Mutations (MAF)")
hits = gdc_query(make_filter(
    "Masked Somatic Mutation",
    extra=[{"op":"=","content":{"field":"data_format","value":"MAF"}}]
))
print(f"  Found {len(hits)} files")
for h in tqdm(hits, desc="  Mutations"):
    download_file(h["file_id"], h["file_name"],
                  RAW_DIR / "mutations" / h["file_name"])

# ── 5. Clinical ────────────────────────────────────────────────────────────
print("\n[5/5] Clinical data")
hits = gdc_query(make_filter("Clinical Supplement"))
print(f"  Found {len(hits)} files")
for h in tqdm(hits, desc="  Clinical"):
    download_file(h["file_id"], h["file_name"],
                  RAW_DIR / "clinical" / h["file_name"])

# ── Summary ────────────────────────────────────────────────────────────────
print("\n─── Download complete ───")
for d in ["rnaseq","mirna","methylation","mutations","clinical"]:
    files = list((RAW_DIR / d).glob("*"))
    size  = sum(f.stat().st_size for f in files) / 1e9
    print(f"  {d:15s}: {len(files):5d} files  ({size:.2f} GB)")
