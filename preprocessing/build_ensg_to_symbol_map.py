"""
build_ensg_to_symbol_map.py
One-time build of {versioned ENSG ID -> Hugo gene symbol} for the TCGA
gene list, using STRING's get_string_ids API (preferredName field).
Reuses the exact mechanism validated earlier this session for the RNA
graph's STRING-querying code in build_graphs.py.

Output: data/processed/ensg_to_symbol_map.pkl
"""
import pickle
import requests
from pathlib import Path

OUT_PATH = Path("data/processed/ensg_to_symbol_map.pkl")


def main():
    with open("data/processed/rnaseq_gene_list_fold0.txt") as f:
        gene_list = [l.strip() for l in f if l.strip()]

    query_ids = [g.split(".")[0] for g in gene_list]
    print(f"Querying STRING for {len(query_ids)} gene symbols...")

    url = "https://string-db.org/api/json/get_string_ids"
    params = {
        "identifiers": "\r".join(query_ids),
        "species": "9606",
        "limit": 1,
        "echo_query": 1,
    }
    r = requests.post(url, data=params, timeout=180)
    r.raise_for_status()
    results = r.json()

    stripped_to_symbol = {}
    for entry in results:
        query_item = entry.get("queryItem", "")
        symbol = entry.get("preferredName", "")
        if query_item and symbol:
            stripped_to_symbol[query_item] = symbol

    ensg_versioned_to_symbol = {}
    n_mapped = 0
    for original, stripped in zip(gene_list, query_ids):
        symbol = stripped_to_symbol.get(stripped)
        if symbol:
            ensg_versioned_to_symbol[original] = symbol
            n_mapped += 1

    print(f"Mapped {n_mapped}/{len(gene_list)} TCGA genes to symbols "
          f"({100*n_mapped/len(gene_list):.1f}%)")

    with open(OUT_PATH, "wb") as f:
        pickle.dump(ensg_versioned_to_symbol, f)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
