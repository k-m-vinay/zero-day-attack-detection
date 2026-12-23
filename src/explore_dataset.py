"""
explore_dataset.py
==================
Zero-Day Attack Detection — BCA Final Year Project
---------------------------------------------------
Dataset Exploration Script for CIC-IDS2017

What this script does:
  1. Loads all eight CIC-IDS2017 CSV files (memory-efficiently).
  2. Reports rows / columns per file.
  3. Lists column names and flags schema mismatches.
  4. Detects missing values per file and overall.
  5. Detects duplicate rows per file and overall.
  6. Identifies the target label column.
  7. Shows the distribution of BENIGN vs attack traffic.
  8. Combines all files into one unified DataFrame (if schemas match).
  9. Saves a full dataset report → results/dataset_report.txt

Usage:
    python src/explore_dataset.py
"""

import os
import sys
import gc
import time
from io import StringIO
from datetime import datetime

import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORT_PATH = os.path.join(RESULTS_DIR, "dataset_report.txt")

# CIC-IDS2017 expected CSV files (in chronological order)
CSV_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# CIC-IDS2017 label column (may have leading/trailing spaces — handled below)
LABEL_CANDIDATES = [" Label", "Label", "label", " label"]

# Chunk size for memory-efficient reading (rows per chunk)
CHUNK_SIZE = 100_000


# ── Helpers ──────────────────────────────────────────────────────────────────

class Tee:
    """Write to both stdout and an in-memory buffer simultaneously."""
    def __init__(self):
        self._buf = StringIO()

    def write(self, text: str):
        sys.stdout.write(text)
        sys.stdout.flush()
        self._buf.write(text)

    def getvalue(self) -> str:
        return self._buf.getvalue()


def hr(char: str = "─", width: int = 72) -> str:
    return char * width


def section(title: str, out: Tee):
    out.write(f"\n{hr('═')}\n  {title}\n{hr('═')}\n")


def subsection(title: str, out: Tee):
    out.write(f"\n{hr('─')}\n  {title}\n{hr('─')}\n")


def find_label_col(columns: list) -> str | None:
    """Return the label column name, normalising whitespace."""
    for col in columns:
        if col.strip().lower() == "label":
            return col
    return None


def human_size(path: str) -> str:
    size = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


# ── Per-file analysis (chunked for large files) ───────────────────────────────

def analyse_file(filepath: str, filename: str, out: Tee) -> dict:
    """
    Read the CSV in chunks to stay memory-efficient.
    Returns a summary dict for later aggregation.
    """
    subsection(filename, out)

    if not os.path.exists(filepath):
        out.write(f"  ⚠  File NOT FOUND: {filepath}\n")
        return {"file": filename, "found": False}

    file_size = human_size(filepath)
    out.write(f"  File size : {file_size}\n")

    t0 = time.perf_counter()

    # ── Pass 1: collect stats chunk-by-chunk ──────────────────────────────
    total_rows       = 0
    total_dupes      = 0
    missing_per_col  = None   # pd.Series accumulator
    columns          = None
    n_cols           = 0
    label_col        = None
    label_counts     = {}     # {label_value: count}
    dtypes           = None
    seen_hashes      = set()  # for duplicate detection across chunks

    try:
        reader = pd.read_csv(
            filepath,
            encoding="utf-8",
            low_memory=False,
            chunksize=CHUNK_SIZE,
            on_bad_lines="skip",   # skip malformed rows gracefully
        )

        for chunk_idx, chunk in enumerate(reader):
            # Strip whitespace from column names (once, on first chunk)
            if chunk_idx == 0:
                chunk.columns = chunk.columns.str.strip()
                columns   = list(chunk.columns)
                n_cols    = len(columns)
                label_col = find_label_col(columns)
                dtypes    = chunk.dtypes
                missing_per_col = pd.Series(0, index=columns, dtype="int64")
            else:
                chunk.columns = chunk.columns.str.strip()

            # Replace infinity with NaN so it counts as missing
            chunk.replace([np.inf, -np.inf], np.nan, inplace=True)

            # Missing values
            missing_per_col = missing_per_col.add(chunk.isnull().sum(), fill_value=0)

            # Duplicates (hash each row for cross-chunk detection)
            row_hashes = pd.util.hash_pandas_object(chunk, index=False)
            dupes_in_chunk = row_hashes.isin(seen_hashes).sum()
            total_dupes   += int(dupes_in_chunk)
            seen_hashes.update(row_hashes.tolist())

            # Label distribution
            if label_col and label_col in chunk.columns:
                vc = chunk[label_col].astype(str).str.strip().value_counts()
                for lbl, cnt in vc.items():
                    label_counts[lbl] = label_counts.get(lbl, 0) + int(cnt)

            total_rows += len(chunk)

    except Exception as exc:
        out.write(f"  ✗ Error reading file: {exc}\n")
        return {"file": filename, "found": True, "error": str(exc)}

    elapsed = time.perf_counter() - t0
    del seen_hashes
    gc.collect()

    # ── Print results ──────────────────────────────────────────────────────
    out.write(f"  Rows      : {total_rows:,}\n")
    out.write(f"  Columns   : {n_cols}\n")
    out.write(f"  Load time : {elapsed:.2f}s\n")

    # Column names
    out.write(f"\n  Column Names ({n_cols}):\n")
    for i, col in enumerate(columns, 1):
        out.write(f"    {i:>3}. {col}\n")

    # Data types summary
    out.write(f"\n  Data Types:\n")
    dtype_summary = dtypes.astype(str).value_counts()
    for dtype, cnt in dtype_summary.items():
        out.write(f"    {dtype:<20} → {cnt} column(s)\n")

    # Missing values
    total_missing = int(missing_per_col.sum())
    out.write(f"\n  Missing Values  : {total_missing:,} total\n")
    cols_with_missing = missing_per_col[missing_per_col > 0]
    if cols_with_missing.empty:
        out.write("    ✔  No missing values found.\n")
    else:
        out.write(f"    Affected columns ({len(cols_with_missing)}):\n")
        for col, cnt in cols_with_missing.sort_values(ascending=False).items():
            pct = cnt / total_rows * 100 if total_rows else 0
            out.write(f"      {col:<45} {cnt:>8,}  ({pct:.2f}%)\n")

    # Duplicate rows
    out.write(f"\n  Duplicate Rows  : {total_dupes:,}\n")
    if total_dupes == 0:
        out.write("    ✔  No duplicate rows found.\n")
    else:
        pct = total_dupes / total_rows * 100 if total_rows else 0
        out.write(f"    ⚠  {total_dupes:,} duplicates ({pct:.2f}% of rows).\n")

    # Label column & distribution
    out.write(f"\n  Label Column    : '{label_col}'\n" if label_col
              else "\n  Label Column    : ⚠  NOT FOUND\n")

    if label_counts:
        out.write(f"\n  Traffic Label Distribution ({len(label_counts)} unique labels):\n")
        # Identify BENIGN
        sorted_labels = sorted(label_counts.items(), key=lambda x: -x[1])
        for lbl, cnt in sorted_labels:
            tag   = "🟢 BENIGN" if lbl.upper() == "BENIGN" else "🔴 ATTACK"
            pct   = cnt / total_rows * 100 if total_rows else 0
            bar   = "█" * int(pct / 2)
            out.write(f"    {tag:<12} {lbl:<45} {cnt:>9,}  {pct:5.1f}%  {bar}\n")

        benign_cnt = label_counts.get("BENIGN", 0)
        attack_cnt = total_rows - benign_cnt
        out.write(f"\n  Summary  →  BENIGN: {benign_cnt:,}  |  ATTACK: {attack_cnt:,}\n")

    return {
        "file"           : filename,
        "found"          : True,
        "rows"           : total_rows,
        "cols"           : n_cols,
        "columns"        : columns,
        "missing_total"  : total_missing,
        "duplicates"     : total_dupes,
        "label_col"      : label_col,
        "label_counts"   : label_counts,
    }


# ── Schema compatibility check ────────────────────────────────────────────────

def check_schema_compatibility(summaries: list[dict], out: Tee) -> bool:
    """Compare column sets across all successfully loaded files."""
    section("SCHEMA COMPATIBILITY CHECK", out)

    valid = [s for s in summaries if s.get("found") and "columns" in s]
    if not valid:
        out.write("  No files loaded successfully.\n")
        return False

    reference     = valid[0]
    ref_cols      = set(reference["columns"])
    ref_file      = reference["file"]
    compatible    = True
    all_col_sets  = [set(s["columns"]) for s in valid]

    out.write(f"  Reference file  : {ref_file}\n")
    out.write(f"  Reference cols  : {len(ref_cols)}\n\n")

    for s in valid[1:]:
        this_cols = set(s["columns"])
        only_in_ref  = ref_cols  - this_cols
        only_in_this = this_cols - ref_cols
        if only_in_ref or only_in_this:
            compatible = False
            out.write(f"  ⚠  {s['file']} differs:\n")
            if only_in_ref:
                out.write(f"      Columns missing here   : {sorted(only_in_ref)}\n")
            if only_in_this:
                out.write(f"      Extra columns here     : {sorted(only_in_this)}\n")
        else:
            out.write(f"  ✔  {s['file']} — schema matches.\n")

    # Union of all columns
    union_cols = set().union(*all_col_sets)
    out.write(f"\n  Total unique columns across all files : {len(union_cols)}\n")
    out.write(f"\n  Schema Compatible : {'✔  YES — safe to merge' if compatible else '⚠  NO  — column mismatch detected'}\n")
    return compatible


# ── Merge datasets ────────────────────────────────────────────────────────────

def merge_datasets(summaries: list[dict], out: Tee, compatible: bool) -> pd.DataFrame | None:
    """Reload and concatenate all files; use outer-join columns if schemas differ."""
    section("MERGING DATASETS", out)

    valid_files = [
        s for s in summaries
        if s.get("found") and "rows" in s and s["rows"] > 0
    ]

    if not valid_files:
        out.write("  No valid files to merge.\n")
        return None

    if not compatible:
        out.write("  ⚠  Schemas differ — merging with outer join (missing columns filled with NaN).\n\n")
    else:
        out.write("  ✔  Schemas match — performing a clean concatenation.\n\n")

    frames = []
    for s in valid_files:
        filepath = os.path.join(DATASET_DIR, s["file"])
        out.write(f"  Reading {s['file']} ...")
        try:
            df = pd.read_csv(
                filepath,
                encoding="utf-8",
                low_memory=False,
                on_bad_lines="skip",
            )
            df.columns = df.columns.str.strip()
            df["__source_file__"] = s["file"]   # provenance column
            frames.append(df)
            out.write(f"  {len(df):,} rows loaded.\n")
        except Exception as exc:
            out.write(f"  ✗ Failed: {exc}\n")

    if not frames:
        out.write("  No data loaded.\n")
        return None

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.columns = combined.columns.str.strip()
    combined.replace([np.inf, -np.inf], np.nan, inplace=True)

    out.write(f"\n  Combined shape  : {combined.shape[0]:,} rows × {combined.shape[1]} columns\n")

    # Overall missing
    total_missing = int(combined.isnull().sum().sum())
    out.write(f"  Total missing   : {total_missing:,}\n")

    # Overall duplicates (excluding source column)
    check_cols = [c for c in combined.columns if c != "__source_file__"]
    total_dupes = int(combined.duplicated(subset=check_cols).sum())
    out.write(f"  Total duplicates: {total_dupes:,}\n")

    # Overall label distribution
    label_col = find_label_col(list(combined.columns))
    if label_col:
        out.write(f"\n  Overall Label Distribution (combined):\n")
        vc = combined[label_col].astype(str).str.strip().value_counts()
        for lbl, cnt in vc.items():
            tag = "🟢 BENIGN" if lbl.upper() == "BENIGN" else "🔴 ATTACK"
            pct = cnt / len(combined) * 100
            bar = "█" * int(pct / 2)
            out.write(f"    {tag:<12} {lbl:<45} {cnt:>9,}  {pct:5.1f}%  {bar}\n")

        benign_cnt = int(vc.get("BENIGN", 0))
        attack_cnt = len(combined) - benign_cnt
        ratio      = attack_cnt / benign_cnt if benign_cnt else float("inf")
        out.write(f"\n  BENIGN : {benign_cnt:,}\n")
        out.write(f"  ATTACK : {attack_cnt:,}\n")
        out.write(f"  Imbalance ratio (Attack/Benign) : {ratio:.3f}\n")

    return combined


# ── Overall summary table ─────────────────────────────────────────────────────

def print_summary_table(summaries: list[dict], out: Tee):
    section("OVERALL SUMMARY TABLE", out)
    header = f"  {'File':<55} {'Rows':>10} {'Cols':>5} {'Missing':>10} {'Dupes':>8} {'Labels':>7}"
    out.write(header + "\n")
    out.write("  " + "─" * (len(header) - 2) + "\n")
    for s in summaries:
        if not s.get("found"):
            out.write(f"  {s['file']:<55} {'NOT FOUND':>10}\n")
            continue
        if "error" in s:
            out.write(f"  {s['file']:<55} {'ERROR':>10}\n")
            continue
        n_labels = len(s.get("label_counts", {}))
        out.write(
            f"  {s['file']:<55} "
            f"{s['rows']:>10,} "
            f"{s['cols']:>5} "
            f"{s['missing_total']:>10,} "
            f"{s['duplicates']:>8,} "
            f"{n_labels:>7}\n"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    out = Tee()

    out.write(hr("═") + "\n")
    out.write("  ZERO-DAY ATTACK DETECTION — CIC-IDS2017 DATASET EXPLORATION\n")
    out.write(f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    out.write(f"  Dataset   : {DATASET_DIR}\n")
    out.write(hr("═") + "\n")

    # ── 1. Per-file analysis ─────────────────────────────────────────────────
    section("PER-FILE ANALYSIS", out)
    summaries = []
    for filename in CSV_FILES:
        filepath = os.path.join(DATASET_DIR, filename)
        summary  = analyse_file(filepath, filename, out)
        summaries.append(summary)

    # ── 2. Summary table ─────────────────────────────────────────────────────
    print_summary_table(summaries, out)

    # ── 3. Schema compatibility ───────────────────────────────────────────────
    compatible = check_schema_compatibility(summaries, out)

    # ── 4. Merge ─────────────────────────────────────────────────────────────
    combined = merge_datasets(summaries, out, compatible)

    # ── 5. Final advice ───────────────────────────────────────────────────────
    section("NEXT STEPS", out)
    out.write(
        "  1. Review dataset_report.txt for missing values and duplicates.\n"
        "  2. Run src/preprocess.py to clean, encode and split the data.\n"
        "  3. Address class imbalance (SMOTE / undersampling) before training.\n"
        "  4. Use the combined DataFrame for feature engineering in notebooks/.\n"
        "  5. Train anomaly detectors: Isolation Forest, Autoencoder, One-Class SVM.\n"
    )

    out.write(f"\n{hr('═')}\n  Report saved → {REPORT_PATH}\n{hr('═')}\n")

    # ── Save report ───────────────────────────────────────────────────────────
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(out.getvalue())

    return combined


if __name__ == "__main__":
    combined_df = main()

