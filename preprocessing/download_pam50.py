"""
download_pam50.py (v2)
Downloads TCGA-BRCA PAM50/SUBTYPE labels via cBioPortal API.
Extracts SUBTYPE attribute directly — no full pivot needed.
Output: data/raw/clinical_pam50/pam50_labels.csv
"""

import requests
import pandas as pd
from pathlib import Path

OUT_DIR = Path("data/raw/clinical_pam50")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CBIOPORTAL_API = "https://www.cbioportal.org/api"
STUDY_ID = "brca_tcga_pan_can_atlas_2018"

def fetch_attribute(study_id, attribute_id, page_size=2000):
    """Fetch a single clinical attribute for all patients, paginated."""
    print(f"Fetching attribute '{attribute_id}'...")
    all_data  = []
    page_num  = 0

    while True:
        url = f"{CBIOPORTAL_API}/studies/{study_id}/clinical-data"
        params = {
            "clinicalDataType":   "PATIENT",
            "attributeId":        attribute_id,
            "projection":         "SUMMARY",
            "pageSize":           page_size,
            "pageNumber":         page_num,
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()

        if not data:
            break

        all_data.extend(data)
        page_num += 1

        if len(data) < page_size:
            break

    print(f"  Total records: {len(all_data)}")
    return all_data

def main():
    raw = fetch_attribute(STUDY_ID, "SUBTYPE")

    if not raw:
        print("ERROR: No SUBTYPE data returned")
        return

    rows = []
    for entry in raw:
        rows.append({
            "patient_id": entry.get("patientId"),
            "subtype":    entry.get("value"),
        })

    df = pd.DataFrame(rows).drop_duplicates(subset="patient_id")
    df = df.set_index("patient_id")
    df = df.dropna()

    print(f"\nUnique patients with SUBTYPE: {len(df)}")
    print(f"\nRaw SUBTYPE value distribution:")
    print(df["subtype"].value_counts())

    out_path = OUT_DIR / "pam50_labels.csv"
    df.to_csv(out_path)
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()
