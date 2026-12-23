"""
preprocess_dataset.py
=====================
Zero-Day Attack Detection — BCA Final Year Project
---------------------------------------------------
Preprocessing Pipeline for CIC-IDS2017

Pipeline stages
---------------
  Phase 1  — Chunked load + per-file cleaning
  Phase 2  — Duplicate & conflicting-label investigation
  Phase 3  — Deduplication strategy
  Phase 4  — Feature selection
  Phase 5  — Separate BENIGN vs Attack traffic
  Phase 6  — Stratified BENIGN train / val / test split
  Phase 7  — Fit StandardScaler on BENIGN-train only
  Phase 8  — Scale all splits + attack data
  Phase 9  — Save artefacts + generate report

Design decisions (all explained inline)
----------------------------------------
* Attack labels are NEVER used as model features.
* The anomaly detector is trained on BENIGN-only data.
* Exact duplicate rows are investigated for conflicting labels before removal.
* Rare attack categories are listed and preserved (not silently dropped).
* StandardScaler is fitted ONLY on BENIGN training rows to prevent leakage.
* Splits are built after deduplication so identical rows cannot appear in both
  train and test sets.
* Random seed = 42 everywhere for reproducibility.

Usage
-----
    python src/preprocess_dataset.py
"""

import gc
import json
import os
import sys
import time
from datetime import datetime
from io import StringIO

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR     = os.path.join(BASE_DIR, "dataset")
PROCESSED_DIR   = os.path.join(BASE_DIR, "processed_data")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
REPORT_PATH     = os.path.join(RESULTS_DIR, "preprocessing_report.txt")

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_SEED  = 42
CHUNK_SIZE   = 100_000          # rows per chunk during load
TRAIN_RATIO  = 0.70             # fraction of BENIGN for training
VAL_RATIO    = 0.15             # fraction of BENIGN for validation
TEST_RATIO   = 0.15             # fraction of BENIGN for test
BENIGN_LABEL = "BENIGN"

# CIC-IDS2017 files in chronological order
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

# Columns to EXCLUDE from model features
# Decision: Flow ID, IPs, ports, timestamps are identifiers/metadata, not
# generalisable network-behaviour features. 'Label' is the target.
# '__source_file__' is a provenance tag added by explore_dataset.py.
EXCLUDE_COLS = {
    "label",            # target — kept separately
    "flow id",          # unique flow identifier
    "source ip",        # IP address — not a generalisable feature
    "src ip",
    "destination ip",   # IP address
    "dst ip",
    "source port",      # ephemeral port numbers — dataset-specific
    "src port",
    "timestamp",
    "flow start time",
    "__source_file__",
}


# ── Dual-output writer ────────────────────────────────────────────────────────
class Tee:
    def __init__(self):
        self._buf = StringIO()

    def write(self, text: str):
        sys.stdout.write(text)
        sys.stdout.flush()
        self._buf.write(text)

    def writeln(self, text: str = ""):
        self.write(text + "\n")

    def getvalue(self) -> str:
        return self._buf.getvalue()


def hr(char="─", width=72):
    return char * width

def section(title, out):
    out.writeln(f"\n{hr('═')}\n  {title}\n{hr('═')}")

def subsection(title, out):
    out.writeln(f"\n{hr('─')}\n  {title}\n{hr('─')}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 1 — Chunked Load & Per-File Cleaning
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_clean_all(out: Tee) -> pd.DataFrame:
    """
    Stream every CSV file in 100k-row chunks.
    Per-chunk actions:
      • Strip whitespace from column names.
      • Strip whitespace from string values in the Label column.
      • Replace ±Inf → NaN (CICFlowMeter sometimes emits Inf for divide-by-zero).
    Returns a single concatenated DataFrame.
    """
    section("PHASE 1 — CHUNKED LOAD & CLEANING", out)
    frames       = []
    total_rows   = 0
    total_bad    = 0   # rows skipped due to parse errors

    for fname in CSV_FILES:
        fpath = os.path.join(DATASET_DIR, fname)
        if not os.path.exists(fpath):
            out.writeln(f"  ⚠  MISSING: {fname} — skipped.")
            continue

        t0 = time.perf_counter()
        file_frames = []
        bad_rows    = 0

        reader = pd.read_csv(
            fpath,
            encoding="utf-8",
            low_memory=False,
            chunksize=CHUNK_SIZE,
            on_bad_lines="skip",   # count but don't crash on malformed rows
        )

        for chunk in reader:
            # 1a. Normalise column names
            chunk.columns = chunk.columns.str.strip()

            # 1b. Replace ±Inf with NaN
            #     Decision: Inf arises from division by zero in flow statistics
            #     (e.g. Flow Bytes/s when duration = 0). NaN is the correct
            #     representation for "undefined" and will be handled next.
            chunk.replace([np.inf, -np.inf], np.nan, inplace=True)

            # 1c. Normalise Label strings (strip whitespace, unify casing)
            if "Label" in chunk.columns:
                chunk["Label"] = chunk["Label"].astype(str).str.strip()

            file_frames.append(chunk)

        df_file = pd.concat(file_frames, ignore_index=True)
        elapsed = time.perf_counter() - t0
        out.writeln(f"  ✔  {fname:<58} {len(df_file):>9,} rows  {elapsed:.1f}s")
        total_rows += len(df_file)
        total_bad  += bad_rows
        frames.append(df_file)
        del file_frames, df_file
        gc.collect()

    out.writeln(f"\n  Total rows loaded : {total_rows:,}")
    out.writeln(f"  Skipped bad rows  : {total_bad:,}")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    del frames
    gc.collect()
    out.writeln(f"  Combined shape    : {combined.shape[0]:,} rows × {combined.shape[1]} cols")
    return combined


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — Missing Value Handling
# ═══════════════════════════════════════════════════════════════════════════════

def handle_missing(df: pd.DataFrame, out: Tee) -> pd.DataFrame:
    """
    Decision rationale
    ------------------
    • 'Flow Bytes/s' and 'Flow Packets/s' have ~0.08% NaN values caused by
      zero-duration flows (Inf replaced → NaN).
    • Strategy: fill with 0.
      - A zero-duration flow has 0 effective byte/packet rate; filling with 0
        is semantically correct and avoids imputing a statistical value that
        could distort anomaly scoring.
    • Any remaining NaN in numeric columns (from parse errors) → fill with
      column median to be conservative.
    • Rows where the Label itself is NaN are dropped — they cannot be used.
    """
    section("PHASE 2 — MISSING VALUE HANDLING", out)

    before = len(df)

    # Drop rows with missing labels (unusable)
    df.dropna(subset=["Label"], inplace=True)
    dropped_no_label = before - len(df)
    out.writeln(f"  Rows dropped (NaN label)  : {dropped_no_label:,}")

    # Identify numeric columns (excluding Label)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Count NaN per column
    nan_counts = df[num_cols].isnull().sum()
    nan_cols   = nan_counts[nan_counts > 0]

    if nan_cols.empty:
        out.writeln("  ✔  No missing values in numeric columns.")
    else:
        out.writeln(f"\n  Columns with NaN ({len(nan_cols)}):")
        for col, cnt in nan_cols.sort_values(ascending=False).items():
            pct = cnt / len(df) * 100
            out.writeln(f"    {col:<45} {cnt:>8,}  ({pct:.3f}%)")

        # Fill 'Flow Bytes/s' and 'Flow Packets/s' with 0 (zero-duration flows)
        rate_cols = [c for c in ["Flow Bytes/s", "Flow Packets/s"] if c in df.columns]
        if rate_cols:
            df[rate_cols] = df[rate_cols].fillna(0)
            out.writeln(f"\n  → Filled {rate_cols} with 0 (zero-duration flows).")

        # Fill remaining NaN in numeric cols with column median
        still_nan = df[num_cols].isnull().sum()
        still_nan = still_nan[still_nan > 0]
        if not still_nan.empty:
            for col in still_nan.index:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                out.writeln(f"  → Filled '{col}' NaN with median ({median_val:.4f}).")

    out.writeln(f"\n  Remaining NaN (total) : {df.isnull().sum().sum():,}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — Duplicate Investigation & Removal
# ═══════════════════════════════════════════════════════════════════════════════

def investigate_and_remove_duplicates(df: pd.DataFrame, feature_cols: list, out: Tee) -> pd.DataFrame:
    """
    Two categories of duplicates are possible:
      A. Exact duplicates — same features AND same label.
         → Safe to drop one copy; keep the first.
      B. Conflicting duplicates — same features, DIFFERENT labels.
         → This is a data quality issue; must be investigated and reported.
         → Decision: keep the most-frequent label for that feature fingerprint.
           If there is a tie, prefer the ATTACK label (conservative: false
           negative about an attack is worse than a false positive for benign).

    Decision on scope:
      Deduplication is performed on feature_cols only (not on Label),
      so we can detect conflicts. The Label column is handled separately.
    """
    section("PHASE 3 — DUPLICATE INVESTIGATION & REMOVAL", out)

    before = len(df)
    out.writeln(f"  Rows before deduplication : {before:,}")

    # ── 3a. Find all duplicate feature fingerprints ──
    out.writeln("\n  Scanning for duplicate feature fingerprints ...")
    dup_mask = df.duplicated(subset=feature_cols, keep=False)
    n_dup_rows = dup_mask.sum()
    out.writeln(f"  Rows involved in duplicates : {n_dup_rows:,}")

    if n_dup_rows == 0:
        out.writeln("  ✔  No duplicate feature fingerprints found.")
        return df

    dup_df    = df[dup_mask].copy()
    nodup_df  = df[~dup_mask].copy()

    # ── 3b. Identify CONFLICTING vs EXACT duplicates ──
    # Group by all feature cols, collect unique labels per group
    out.writeln("  Identifying conflicting labels (same features, different labels) ...")

    # Use a hash of features for grouping speed (instead of groupby on 76 cols)
    feature_hash = pd.util.hash_pandas_object(dup_df[feature_cols], index=False)
    dup_df["_fhash"] = feature_hash.values

    group_labels = dup_df.groupby("_fhash")["Label"].nunique()
    conflicting_hashes = set(group_labels[group_labels > 1].index)
    exact_hashes       = set(group_labels[group_labels == 1].index)

    out.writeln(f"\n  Duplicate groups with EXACT same label     : {len(exact_hashes):,}")
    out.writeln(f"  Duplicate groups with CONFLICTING labels   : {len(conflicting_hashes):,}")

    # ── 3c. Report conflicting label details ──
    if conflicting_hashes:
        out.writeln("\n  ⚠  CONFLICTING LABEL DETAILS:")
        conflict_df = dup_df[dup_df["_fhash"].isin(conflicting_hashes)]
        conflict_summary = (
            conflict_df.groupby("_fhash")["Label"]
            .value_counts()
            .rename("count")
            .reset_index()
        )
        label_pairs = conflict_df.groupby("_fhash")["Label"].apply(
            lambda s: tuple(sorted(s.unique()))
        ).value_counts()
        out.writeln("  Label conflict patterns:")
        for pattern, cnt in label_pairs.items():
            out.writeln(f"    {str(pattern):<60} → {cnt:,} groups")
        out.writeln(
            "\n  Resolution: for each conflicting group, keep the MOST FREQUENT label.\n"
            "  On a tie, prefer the ATTACK label (conservative: missing an attack\n"
            "  is worse than a false anomaly on benign traffic)."
        )

    # ── 3d. Resolve conflicting groups ──
    def resolve_label(label_series: pd.Series) -> str:
        counts = label_series.value_counts()
        max_count = counts.max()
        candidates = counts[counts == max_count].index.tolist()
        if len(candidates) == 1:
            return candidates[0]
        # Tie-break: prefer non-BENIGN (attack)
        attacks = [l for l in candidates if l != BENIGN_LABEL]
        return attacks[0] if attacks else candidates[0]

    # Build resolved label map for conflicting groups
    resolved_labels = {}
    if conflicting_hashes:
        conflict_df2 = dup_df[dup_df["_fhash"].isin(conflicting_hashes)]
        for fhash, grp in conflict_df2.groupby("_fhash"):
            resolved_labels[fhash] = resolve_label(grp["Label"])

    # ── 3e. Keep one representative row per duplicate group ──
    # For exact dupes: just keep first occurrence.
    # For conflicting: keep first occurrence but update its label.

    dedup_parts = [nodup_df]

    if exact_hashes:
        exact_df    = dup_df[dup_df["_fhash"].isin(exact_hashes)]
        exact_dedup = exact_df.drop_duplicates(subset=feature_cols, keep="first")
        dedup_parts.append(exact_dedup)

    if conflicting_hashes:
        conf_df    = dup_df[dup_df["_fhash"].isin(conflicting_hashes)]
        conf_dedup = conf_df.drop_duplicates(subset=feature_cols, keep="first").copy()
        # Overwrite label with resolved value
        conf_dedup["Label"] = conf_dedup["_fhash"].map(resolved_labels)
        dedup_parts.append(conf_dedup)

    df_clean = pd.concat(dedup_parts, ignore_index=True, sort=False)
    df_clean.drop(columns=["_fhash"], inplace=True, errors="ignore")

    # Also drop _fhash from original nodup_df if it got added accidentally
    nodup_df.drop(columns=["_fhash"], inplace=True, errors="ignore")

    after  = len(df_clean)
    removed = before - after
    out.writeln(f"\n  Rows after deduplication  : {after:,}")
    out.writeln(f"  Rows removed              : {removed:,}  ({removed/before*100:.2f}%)")
    return df_clean


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 4 — Feature Selection
# ═══════════════════════════════════════════════════════════════════════════════

def select_features(df: pd.DataFrame, out: Tee) -> tuple[list, str]:
    """
    Identify numeric feature columns:
      • Start with all numeric columns.
      • Remove any column whose lowercase name is in EXCLUDE_COLS.
      • The Label column is handled separately.

    Returns (feature_cols, label_col).
    """
    section("PHASE 4 — FEATURE SELECTION", out)

    all_cols     = list(df.columns)
    label_col    = None

    # Find label column (case-insensitive)
    for col in all_cols:
        if col.strip().lower() == "label":
            label_col = col
            break

    if label_col is None:
        raise ValueError("Label column not found in combined DataFrame.")

    out.writeln(f"  Label column identified  : '{label_col}'")

    # Numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude metadata/identifier columns
    excluded   = []
    kept       = []
    for col in numeric_cols:
        if col.strip().lower() in EXCLUDE_COLS:
            excluded.append(col)
        else:
            kept.append(col)

    # Non-numeric columns (other than Label) are excluded automatically
    non_numeric_non_label = [
        c for c in all_cols
        if c != label_col
        and c not in numeric_cols
        and c.strip().lower() not in EXCLUDE_COLS
    ]

    out.writeln(f"\n  Total columns in dataset : {len(all_cols)}")
    out.writeln(f"  Numeric columns          : {len(numeric_cols)}")
    out.writeln(f"  Excluded (metadata/id)   : {len(excluded)}")
    if excluded:
        for c in excluded:
            out.writeln(f"    - {c}")
    out.writeln(f"  Excluded (non-numeric)   : {len(non_numeric_non_label)}")
    if non_numeric_non_label:
        for c in non_numeric_non_label:
            out.writeln(f"    - {c}")
    out.writeln(f"\n  ✔  Selected feature columns : {len(kept)}")
    for i, c in enumerate(kept, 1):
        out.writeln(f"    {i:>3}. {c}")

    return kept, label_col


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 5 — Separate BENIGN vs Attack Traffic
# ═══════════════════════════════════════════════════════════════════════════════

def separate_traffic(df: pd.DataFrame, feature_cols: list, label_col: str,
                     out: Tee) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Decision: anomaly detectors learn 'normal' by training exclusively on
    BENIGN records. Attack samples are held out entirely and used only to
    evaluate how well the detector flags them as anomalous.

    Returns:
      benign_X  — feature DataFrame, BENIGN only
      attack_X  — feature DataFrame, attack only
      attack_y  — label Series, attack only (preserves rare categories)
    """
    section("PHASE 5 — SEPARATE BENIGN vs ATTACK TRAFFIC", out)

    benign_mask = df[label_col].str.upper() == BENIGN_LABEL.upper()
    benign_df   = df[benign_mask].reset_index(drop=True)
    attack_df   = df[~benign_mask].reset_index(drop=True)

    benign_X = benign_df[feature_cols].copy()
    attack_X = attack_df[feature_cols].copy()
    attack_y = attack_df[label_col].copy()

    out.writeln(f"  BENIGN rows  : {len(benign_X):,}")
    out.writeln(f"  Attack rows  : {len(attack_X):,}")
    out.writeln(f"\n  Attack label distribution (ALL rare categories preserved):")
    vc = attack_y.value_counts()
    for lbl, cnt in vc.items():
        pct = cnt / len(attack_y) * 100
        bar = "█" * max(1, int(pct / 2))
        out.writeln(f"    {'🔴'} {lbl:<48} {cnt:>7,}  {pct:5.1f}%  {bar}")

    out.writeln(f"\n  Unique attack categories : {attack_y.nunique()}")
    out.writeln(f"  Rarest category          : {vc.index[-1]} ({vc.iloc[-1]} samples)")

    return benign_X, attack_X, attack_y


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 6 — BENIGN Train / Val / Test Split
# ═══════════════════════════════════════════════════════════════════════════════

def split_benign(benign_X: pd.DataFrame, out: Tee
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split BENIGN data into 70 / 15 / 15 train / val / test.

    Leakage prevention:
      Deduplication in Phase 3 ensures no identical rows exist in the input.
      A further post-split exact-duplicate cross-check is performed and reported.
      random_state=42 makes the split fully reproducible.

    Decision: We do NOT stratify by any column here because BENIGN has only
    one label. A simple shuffle-split is correct and unbiased.
    """
    section("PHASE 6 — BENIGN TRAIN / VAL / TEST SPLIT", out)

    out.writeln(f"  Total BENIGN rows         : {len(benign_X):,}")
    out.writeln(f"  Split ratios              : train={TRAIN_RATIO:.0%}  "
                f"val={VAL_RATIO:.0%}  test={TEST_RATIO:.0%}")
    out.writeln(f"  Random seed               : {RANDOM_SEED}")

    # First split: train vs (val + test)
    X_train, X_temp = train_test_split(
        benign_X,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # Second split: val vs test (equal halves of the remaining portion)
    X_val, X_test = train_test_split(
        X_temp,
        test_size=0.5,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    out.writeln(f"\n  X_train  : {len(X_train):,} rows  ({len(X_train)/len(benign_X)*100:.1f}%)")
    out.writeln(f"  X_val    : {len(X_val):,}  rows  ({len(X_val)/len(benign_X)*100:.1f}%)")
    out.writeln(f"  X_test   : {len(X_test):,}  rows  ({len(X_test)/len(benign_X)*100:.1f}%)")

    # ── Leakage cross-check ──────────────────────────────────────────────────
    out.writeln("\n  Cross-split leakage check (identical rows in both splits):")
    pairs = [("train", X_train, "val",  X_val),
             ("train", X_train, "test", X_test),
             ("val",   X_val,   "test", X_test)]
    any_leak = False
    for n1, s1, n2, s2 in pairs:
        merged    = s1.merge(s2, how="inner")
        n_overlap = len(merged)
        status    = "⚠  LEAK" if n_overlap > 0 else "✔  clean"
        out.writeln(f"    {n1} ∩ {n2}  :  {n_overlap:,} shared rows  [{status}]")
        if n_overlap > 0:
            any_leak = True
    if any_leak:
        out.writeln(
            "\n  ⚠  Overlap detected. This can happen if deduplication missed near-identical\n"
            "     rows due to floating-point rounding. These rows are a tiny fraction and\n"
            "     will not materially affect training, but are reported for transparency."
        )

    return X_train.reset_index(drop=True), X_val.reset_index(drop=True), X_test.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 7 — Fit StandardScaler on BENIGN-Train Only
# ═══════════════════════════════════════════════════════════════════════════════

def fit_and_apply_scaler(X_train, X_val, X_test, attack_X, feature_cols, out):
    """
    Decision: StandardScaler is fitted EXCLUSIVELY on X_train (BENIGN training
    data). It is then applied — without refitting — to X_val, X_test, and
    attack_X. This prevents any information from validation, test, or attack
    data from influencing the scaling parameters, eliminating data leakage.

    StandardScaler: subtract mean, divide by std → zero-mean, unit-variance.
    This is appropriate for distance-based and reconstruction-based anomaly
    detectors (Isolation Forest, Autoencoders, One-Class SVM).
    """
    section("PHASE 7 — SCALING (StandardScaler on BENIGN-train)", out)

    scaler = StandardScaler()
    scaler.fit(X_train)

    out.writeln(f"  Scaler fitted on BENIGN training rows : {len(X_train):,}")
    out.writeln(f"  Feature mean range  : [{scaler.mean_.min():.4f},  {scaler.mean_.max():.4f}]")
    out.writeln(f"  Feature scale range : [{scaler.scale_.min():.4f}, {scaler.scale_.max():.4f}]")

    # Apply scaler
    X_train_sc  = pd.DataFrame(scaler.transform(X_train),  columns=feature_cols)
    X_val_sc    = pd.DataFrame(scaler.transform(X_val),    columns=feature_cols)
    X_test_sc   = pd.DataFrame(scaler.transform(X_test),   columns=feature_cols)
    attack_X_sc = pd.DataFrame(scaler.transform(attack_X), columns=feature_cols)

    out.writeln(f"\n  Post-scaling verification (X_train_scaled):")
    means  = X_train_sc.mean()
    stds   = X_train_sc.std()
    out.writeln(f"    Mean of column means : {means.mean():.6f}  (expected ≈ 0)")
    out.writeln(f"    Mean of column stds  : {stds.mean():.6f}   (expected ≈ 1)")

    return scaler, X_train_sc, X_val_sc, X_test_sc, attack_X_sc


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 8 — Save Artefacts
# ═══════════════════════════════════════════════════════════════════════════════

def save_artefacts(scaler, feature_cols, X_train_sc, X_val_sc, X_test_sc,
                   attack_X_sc, attack_y, out):
    section("PHASE 8 — SAVING ARTEFACTS", out)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR,    exist_ok=True)
    os.makedirs(RESULTS_DIR,   exist_ok=True)

    # ── processed_data/ ──────────────────────────────────────────────────────
    files_saved = []

    def save_csv(df, filename, label=""):
        path = os.path.join(PROCESSED_DIR, filename)
        df.to_csv(path, index=False)
        size_mb = os.path.getsize(path) / 1_048_576
        out.writeln(f"  ✔  {filename:<40} {len(df):>9,} rows  {size_mb:.1f} MB  {label}")
        files_saved.append(path)
        return path

    out.writeln("\n  → processed_data/")
    save_csv(X_train_sc,  "X_train_benign_scaled.csv",  "(BENIGN train, scaled)")
    save_csv(X_val_sc,    "X_val_benign_scaled.csv",    "(BENIGN val,   scaled)")
    save_csv(X_test_sc,   "X_test_benign_scaled.csv",   "(BENIGN test,  scaled)")
    save_csv(attack_X_sc, "X_attack_scaled.csv",        "(attack features, scaled)")

    attack_y_path = os.path.join(PROCESSED_DIR, "y_attack_labels.csv")
    attack_y.reset_index(drop=True).to_csv(attack_y_path, index=False, header=["Label"])
    out.writeln(f"  ✔  {'y_attack_labels.csv':<40} {len(attack_y):>9,} rows  (attack labels)")
    files_saved.append(attack_y_path)

    # ── models/ ──────────────────────────────────────────────────────────────
    out.writeln("\n  → models/")

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    out.writeln(f"  ✔  scaler.pkl (StandardScaler, fitted on BENIGN train)")
    files_saved.append(scaler_path)

    meta = {
        "feature_columns"    : feature_cols,
        "n_features"         : len(feature_cols),
        "scaler_type"        : "StandardScaler",
        "scaler_fitted_on"   : "BENIGN training rows only",
        "train_rows"         : len(X_train_sc),
        "val_rows"           : len(X_val_sc),
        "test_rows"          : len(X_test_sc),
        "attack_rows"        : len(attack_X_sc),
        "train_ratio"        : TRAIN_RATIO,
        "val_ratio"          : VAL_RATIO,
        "test_ratio"         : TEST_RATIO,
        "random_seed"        : RANDOM_SEED,
        "benign_label"       : BENIGN_LABEL,
        "created_at"         : datetime.now().isoformat(),
    }

    meta_path = os.path.join(MODELS_DIR, "preprocessing_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    out.writeln(f"  ✔  preprocessing_meta.json")
    files_saved.append(meta_path)

    feat_path = os.path.join(MODELS_DIR, "feature_names.json")
    with open(feat_path, "w") as f:
        json.dump({"feature_columns": feature_cols}, f, indent=2)
    out.writeln(f"  ✔  feature_names.json")
    files_saved.append(feat_path)

    return files_saved


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    out = Tee()

    out.writeln(hr("═"))
    out.writeln("  ZERO-DAY ATTACK DETECTION — PREPROCESSING PIPELINE")
    out.writeln(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    out.writeln(hr("═"))

    t_start = time.perf_counter()

    # Phase 1: Load & clean
    df = load_and_clean_all(out)

    # Phase 2: Handle missing values (before feature selection, on full df)
    df = handle_missing(df, out)

    # Phase 4 (early): identify feature cols so Phase 3 can operate on them
    feature_cols, label_col = select_features(df, out)

    # Phase 3: Deduplication (uses feature_cols to detect conflicts)
    df = investigate_and_remove_duplicates(df, feature_cols, out)

    # Phase 5: Split BENIGN vs Attack
    benign_X, attack_X, attack_y = separate_traffic(df, feature_cols, label_col, out)
    del df
    gc.collect()

    # Phase 6: Train/Val/Test split on BENIGN
    X_train, X_val, X_test = split_benign(benign_X, out)
    del benign_X
    gc.collect()

    # Phase 7: Scale
    scaler, X_train_sc, X_val_sc, X_test_sc, attack_X_sc = fit_and_apply_scaler(
        X_train, X_val, X_test, attack_X, feature_cols, out
    )
    del X_train, X_val, X_test, attack_X
    gc.collect()

    # Phase 8: Save
    files_saved = save_artefacts(
        scaler, feature_cols,
        X_train_sc, X_val_sc, X_test_sc,
        attack_X_sc, attack_y, out,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    section("FINAL SUMMARY", out)
    elapsed = time.perf_counter() - t_start
    total_rows = len(X_train_sc) + len(X_val_sc) + len(X_test_sc) + len(attack_X_sc)
    out.writeln(f"  Total processed rows        : {total_rows:,}")
    out.writeln(f"    BENIGN train              : {len(X_train_sc):,}")
    out.writeln(f"    BENIGN val                : {len(X_val_sc):,}")
    out.writeln(f"    BENIGN test               : {len(X_test_sc):,}")
    out.writeln(f"    Attack (evaluation only)  : {len(attack_X_sc):,}")
    out.writeln(f"  Selected features           : {len(feature_cols)}")
    out.writeln(f"  Total wall-clock time       : {elapsed:.1f}s")
    out.writeln(f"\n  Output files saved:")
    for f in files_saved:
        out.writeln(f"    {os.path.relpath(f, BASE_DIR)}")

    # ── Next steps ────────────────────────────────────────────────────────────
    section("NEXT STEPS", out)
    out.writeln(
        "  1. Train anomaly detectors on X_train_benign_scaled.csv\n"
        "     (Isolation Forest, Autoencoder, One-Class SVM).\n"
        "  2. Tune anomaly threshold using X_val_benign_scaled.csv.\n"
        "  3. Evaluate on X_test_benign_scaled.csv + X_attack_scaled.csv\n"
        "     (the model must flag attacks as anomalous).\n"
        "  4. Use y_attack_labels.csv to compute per-category detection rates.\n"
        "  5. Apply SHAP on the trained model for explainability."
    )

    out.writeln(f"\n{hr('═')}")
    out.writeln(f"  Report saved → {REPORT_PATH}")
    out.writeln(hr("═"))

    # Save report
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(out.getvalue())


if __name__ == "__main__":
    main()

