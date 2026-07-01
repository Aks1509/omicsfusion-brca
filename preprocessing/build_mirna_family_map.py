"""
Build {mirna_name -> family_name} and {mirna_name -> family_accession} lookups
from the 3 relational miRBase tables (post-miFam.dat schema).

CONFIRMED FILE FORMAT (verified against raw bytes on the actual cluster data,
not assumed -- see session notes):
  - NO real line terminators (`\n`) anywhere in any of the 3 files.
  - Fields within a record ARE tab-delimited (`\t`).
  - Records are back-to-back with no delimiter between them other than the
    next record's own leading digits -- i.e. record boundaries must be found
    via regex over the whole file content, not via line iteration.
  - Files appear to carry literal leftover `<p>` (file start) and `<br>`-like
    text between records, consistent with having been scraped from an HTML
    table/pre dump. This is ignored by construction since we anchor on the
    field-content regex, not on these tags.

mirna.txt        9 tab-fields per record:
                   [0] internal_id
                   [1] accession (MI#######)
                   [2] name              <-- canonical short name, USE THIS
                   [3] alt/legacy name (often empty)
                   [4] description (organism + type)
                   [5] sequence
                   [6] free-text comment (often empty)
                   [7] length
                   [8] flag (trailing boundary artifact stripped)

mirna_2_prefam.txt   2 tab-fields: [0] mirna_internal_id  [1] prefam_internal_id

mirna_prefam.txt     3 tab-fields (+ trailing empty 4th before boundary):
                       [0] internal_id
                       [1] family_accession (MIPF#######)
                       [2] family_name
"""

import re
import sys
from collections import defaultdict

EXTERNAL_DIR = "data/external"


def _read_records(path, boundary_pattern, n_fields_expected):
    with open(path, encoding="utf-8", errors="replace") as fh:
        data = fh.read()

    starts = [m.start() for m in re.finditer(boundary_pattern, data)]
    if not starts:
        print(f"[WARN] no record boundaries found in {path} -- "
              f"pattern may not match this file's actual format", file=sys.stderr)
        return

    n_total = len(starts)
    n_bad_field_count = 0

    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < n_total else len(data)
        raw_record = data[start:end]
        fields = raw_record.split("\t")

        if fields:
            fields[-1] = re.sub(r"(<br>|<p>)+$", "", fields[-1]).strip()

        if len(fields) < n_fields_expected:
            n_bad_field_count += 1
            continue

        yield fields

    if n_bad_field_count:
        print(f"[WARN] {path}: {n_bad_field_count}/{n_total} records had "
              f"fewer than {n_fields_expected} fields and were skipped",
              file=sys.stderr)


def parse_mirna_table(path):
    internal_to_record = {}
    n = 0
    for fields in _read_records(path, r"\d+\tMI\d{7}\t", n_fields_expected=9):
        n += 1
        internal_id, accession, name = fields[0], fields[1], fields[2]
        internal_to_record[internal_id] = (accession, name)
    print(f"[mirna.txt] parsed {n} records", file=sys.stderr)
    return internal_to_record


def parse_prefam_table(path):
    prefam_id_to_record = {}
    n = 0
    for fields in _read_records(path, r"\d+\tMIPF\d+\t", n_fields_expected=3):
        n += 1
        internal_id, fam_acc, fam_name = fields[0], fields[1], fields[2]
        prefam_id_to_record[internal_id] = (fam_acc, fam_name)
    print(f"[mirna_prefam.txt] parsed {n} records", file=sys.stderr)
    return prefam_id_to_record


def parse_join_table(path):
    mirna_id_to_prefam_ids = defaultdict(list)
    n = 0
    for fields in _read_records(path, r"\d+\t\d+", n_fields_expected=2):
        n += 1
        mirna_id, prefam_id = fields[0], fields[1]
        mirna_id_to_prefam_ids[mirna_id].append(prefam_id)
    print(f"[mirna_2_prefam.txt] parsed {n} records", file=sys.stderr)
    return mirna_id_to_prefam_ids


def build_family_lookup(human_only=True):
    mirna_table = parse_mirna_table(f"{EXTERNAL_DIR}/mirna.txt")
    prefam_table = parse_prefam_table(f"{EXTERNAL_DIR}/mirna_prefam.txt")
    join_table = parse_join_table(f"{EXTERNAL_DIR}/mirna_2_prefam.txt")

    name_to_family_name = {}
    name_to_family_accession = {}

    n_total = 0
    n_no_family = 0
    n_multi_family = 0

    for internal_id, (accession, name) in mirna_table.items():
        if human_only and not name.startswith("hsa-"):
            continue
        n_total += 1
        prefam_ids = join_table.get(internal_id, [])
        if not prefam_ids:
            n_no_family += 1
            continue
        if len(prefam_ids) > 1:
            n_multi_family += 1
        prefam_id = prefam_ids[0]
        fam_record = prefam_table.get(prefam_id)
        if fam_record is None:
            n_no_family += 1
            continue
        fam_acc, fam_name = fam_record
        name_to_family_name[name] = fam_name
        name_to_family_accession[name] = fam_acc

    print(f"[summary] human miRNAs scanned={n_total} "
          f"with_family={n_total - n_no_family} "
          f"without_family={n_no_family} "
          f"multi_family_mappings={n_multi_family}", file=sys.stderr)

    return name_to_family_name, name_to_family_accession


if __name__ == "__main__":
    fam_name_map, fam_acc_map = build_family_lookup(human_only=True)

    print("\n--- sanity checks against well-characterized human miRNAs ---")
    for test_name in ["hsa-mir-21", "hsa-let-7a-1", "hsa-mir-155",
                       "hsa-mir-17", "hsa-mir-200a"]:
        print(test_name, "->",
              fam_name_map.get(test_name, "NOT FOUND"),
              fam_acc_map.get(test_name, ""))

    print(f"\nTotal human miRNAs with resolved family: {len(fam_name_map)}")
