"""
download_metabric.py
Downloads METABRIC dataset from cBioPortal.
Output: data/raw/metabric/
"""

import requests
import zipfile
import io
from pathlib import Path

OUT_DIR = Path("data/raw/metabric")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STUDY_ID = "brca_metabric"
BASE_URL = "https://cbioportal-datahub.s3.amazonaws.com"

print("Downloading METABRIC from cBioPortal datahub...")

url = f"{BASE_URL}/{STUDY_ID}.tar.gz"
print(f"URL: {url}")

try:
    r = requests.get(url, stream=True, timeout=300)
    r.raise_for_status()

    # Stream to file
    out_file = OUT_DIR / "brca_metabric.tar.gz"
    total = 0
    with open(out_file, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024*1024):
            f.write(chunk)
            total += len(chunk)
            print(f"\r  Downloaded: {total/1e6:.1f} MB", end="", flush=True)
    print()

    # Extract
    print("Extracting...")
    import tarfile
    with tarfile.open(out_file, "r:gz") as tar:
        tar.extractall(OUT_DIR)

    # Move extracted files to OUT_DIR root
    extracted = list(OUT_DIR.glob(f"{STUDY_ID}/*"))
    for f in extracted:
        f.rename(OUT_DIR / f.name)

    # Cleanup
    out_file.unlink()
    try:
        (OUT_DIR / STUDY_ID).rmdir()
    except:
        pass

    print(f"\nExtracted files:")
    for f in sorted(OUT_DIR.glob("*")):
        print(f"  {f.name}")

except Exception as e:
    print(f"\nDirect download failed: {e}")
    print("\nManual download instructions:")
    print("1. Go to: https://www.cbioportal.org/study/summary?id=brca_metabric")
    print("2. Click 'Download' → 'Compressed Data'")
    print(f"3. Extract to: {OUT_DIR.resolve()}")
    print("\nRequired files:")
    print("  data_mrna_illumina_microarray.txt")
    print("  data_clinical_patient.txt")

if __name__ == "__main__":
    pass
