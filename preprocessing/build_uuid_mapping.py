"""
build_uuid_mapping.py
GDC filename prefixes are NOT the file_id — they're a different
internal UUID. The reliable join key is the full file_name string.
Queries GDC API by file_name (POST, batched) to recover:
    file_name -> TCGA submitter_id + sample_type

Output: data/uuid_to_sample.csv
        columns: file_name, sample_id, sample_type, modality
"""

import json
import requests
import pandas as pd
from pathlib import Path

GDC_API = "https://api.gdc.cancer.gov"
RAW_DIR = Path("data/raw")

def get_filenames(directory):
    return [f.name for f in Path(directory).iterdir() if f.is_file()]

def query_by_filename(filenames, batch_size=100):
    """Query GDC API via POST, batched by file_name."""
    mapping = {}
    n_batches = (len(filenames) + batch_size - 1) // batch_size

    for i in range(0, len(filenames), batch_size):
        batch = filenames[i:i+batch_size]
        payload = {
            "filters": {
                "op": "in",
                "content": {
                    "field": "file_name",
                    "value": batch
                }
            },
            "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type",
            "format": "JSON",
            "size": str(batch_size),
        }

        r = requests.post(
            f"{GDC_API}/files",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=60
        )
        r.raise_for_status()
        hits = r.json()["data"]["hits"]

        for h in hits:
            fname = h["file_name"]
            cases = h.get("cases", [])
            if cases:
                submitter = cases[0].get("submitter_id", None)
                samples   = cases[0].get("samples", [])
                stype     = samples[0].get("sample_type", "Unknown") \
                            if samples else "Unknown"
                if submitter:
                    mapping[fname] = (submitter, stype)

        batch_num = i // batch_size + 1
        print(f"  Batch {batch_num}/{n_batches}: "
              f"{len(hits)} files queried, "
              f"{sum(1 for f in batch if f in mapping)} mapped")

    return mapping

def main():
    modalities = ["rnaseq", "mirna", "methylation", "mutations"]
    all_mappings = []

    for mod in modalities:
        mod_dir = RAW_DIR / mod
        if not mod_dir.exists():
            print(f"Skipping {mod} — directory not found")
            continue

        print(f"\n[{mod}] Extracting filenames...")
        filenames = get_filenames(mod_dir)
        print(f"  Found {len(filenames)} files")

        print(f"  Querying GDC API by file_name (POST, batch=100)...")
        mapping = query_by_filename(filenames, batch_size=100)

        for fname, (sample_id, sample_type) in mapping.items():
            all_mappings.append({
                "file_name": fname,
                "sample_id": sample_id,
                "sample_type": sample_type,
                "modality": mod
            })

        print(f"  Mapped: {len(mapping)}/{len(filenames)} "
              f"({100*len(mapping)/max(len(filenames),1):.1f}%)")

    df = pd.DataFrame(all_mappings)

    if len(df) == 0:
        print("\n⚠ ERROR: No mappings recovered. Check GDC API connectivity.")
        return

    out_path = Path("data/uuid_to_sample.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(f"Total mappings: {len(df)}")

    print("\n─── Summary ───")
    for mod in modalities:
        sub = df[df["modality"] == mod]
        n_files   = len(sub)
        n_samples = sub["sample_id"].nunique()
        n_tumor   = (sub["sample_type"] == "Primary Tumor").sum()
        print(f"  {mod:15s}: {n_files} files → {n_samples} unique samples "
              f"({n_tumor} primary tumor)")

if __name__ == "__main__":
    main()
