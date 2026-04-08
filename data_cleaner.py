"""
╔══════════════════════════════════════════════════════════╗
║           DATA CLEANING UTILITY  - Project 3             ║
║  Handles: Missing Values | dtypes | Duplicates | Names   ║
╚══════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import re
import os
from datetime import datetime


# ─────────────────────────────────────────────
#  CONFIGURATION  — tweak these per dataset
# ─────────────────────────────────────────────
CONFIG = {
    "input_file":        "sample_dirty_data.csv",
    "output_file":       "cleaned_data.csv",
    "log_file":          "cleaning_log.txt",

    # Missing-value strategy per column  ('drop' | 'fill:<value>' | 'impute:<mean|median|mode>')
    "missing_strategy": {
        "full_name":      "drop",           # rows with no name are dropped
        "age":            "impute:median",  # fill missing ages with median
        "email":          "fill:unknown",   # placeholder for unknown emails
        "phone":          "fill:not_provided",
        "purchase_date":  "fill:2024-01-01",# default date
        "amount_spent":   "impute:mean",    # fill missing spend with mean
        "category":       "impute:mode",    # most common category
        "rating":         "impute:mean",    # fill missing ratings with mean
    },

    # Columns that should be parsed as dates
    "date_columns": ["purchase_date"],

    # Columns that should be numeric
    "numeric_columns": ["age", "amount_spent", "rating"],
}


# ─────────────────────────────────────────────
#  CLEANING LOG
# ─────────────────────────────────────────────
log_entries = []

def log(message: str, *, section: bool = False):
    """Append a message to the cleaning log and print it."""
    if section:
        entry = f"\n{'─'*55}\n  {message}\n{'─'*55}"
    else:
        entry = f"  • {message}"
    log_entries.append(entry)
    print(entry)


def save_log(path: str):
    header = (
        "╔══════════════════════════════════════════════════════╗\n"
        "║              DATA CLEANING LOG                       ║\n"
        f"║  Generated : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}                     ║\n"
        "╚══════════════════════════════════════════════════════╝\n"
    )
    with open(path, "w") as f:
        f.write(header + "\n".join(log_entries))
    print(f"\n  Log saved → {path}")


# ─────────────────────────────────────────────
#  STEP 1 – LOAD
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    log("STEP 1 — LOAD DATA", section=True)
    df = pd.read_csv(path)
    log(f"Loaded '{path}'  →  {df.shape[0]} rows × {df.shape[1]} columns")
    log(f"Columns detected: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
#  STEP 2 – STANDARDISE COLUMN NAMES
# ─────────────────────────────────────────────
def standardise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    log("STEP 2 — STANDARDISE COLUMN NAMES", section=True)
    original = list(df.columns)

    new_cols = []
    for col in df.columns:
        # strip whitespace → lowercase → replace spaces/special chars with _
        cleaned = col.strip().lower()
        cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)  # non-alphanumeric → _
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")  # collapse multiple _
        new_cols.append(cleaned)

    df.columns = new_cols
    changed = [(o, n) for o, n in zip(original, new_cols) if o != n]
    if changed:
        for old, new in changed:
            log(f"Renamed  '{old}'  →  '{new}'")
    else:
        log("All column names were already clean.")
    return df


# ─────────────────────────────────────────────
#  STEP 3 – NORMALISE NULL SENTINELS
# ─────────────────────────────────────────────
NULL_PATTERNS = re.compile(
    r"^\s*(null|none|na|n/a|nan|-|--|unknown|not available|)\s*$",
    re.IGNORECASE,
)

def normalise_nulls(df: pd.DataFrame) -> pd.DataFrame:
    log("STEP 3 — NORMALISE NULL SENTINELS", section=True)
    count_before = df.isna().sum().sum()
    df = df.apply(
        lambda col: col.map(
            lambda x: np.nan if isinstance(x, str) and NULL_PATTERNS.match(x) else x
        )
    )
    count_after = df.isna().sum().sum()
    log(f"Null sentinels converted to NaN: {count_after - count_before} extra cells")
    log(f"Total NaN cells after normalisation: {count_after}")
    return df


# ─────────────────────────────────────────────
#  STEP 4 – FIX DTYPES  (numeric + dates)
# ─────────────────────────────────────────────
def fix_dtypes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    log("STEP 4 — FIX DATA TYPES", section=True)

    # 4a. Numeric columns
    for col in cfg.get("numeric_columns", []):
        if col not in df.columns:
            continue
        before = df[col].dtype
        df[col] = pd.to_numeric(df[col], errors="coerce")   # non-numeric → NaN
        coerced = df[col].isna().sum()
        log(f"[numeric] '{col}': {before} → {df[col].dtype}  "
            f"({coerced} non-numeric value(s) coerced to NaN)")

    # 4b. Date columns — try multiple common formats
    date_formats = [
        "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y",
        "%B %d %Y", "%b %d %Y", "%m-%d-%Y",
    ]
    for col in cfg.get("date_columns", []):
        if col not in df.columns:
            continue
        parsed = None
        for fmt in date_formats:
            try:
                parsed = pd.to_datetime(df[col], format=fmt, errors="coerce")
                if parsed.notna().sum() > 0:
                    break
            except Exception:
                continue
        # Fallback: pandas infer
        if parsed is None or parsed.isna().all():
            parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")

        coerced = parsed.isna().sum()
        df[col] = parsed
        log(f"[date]    '{col}': parsed to datetime  ({coerced} unparseable value(s) → NaN)")

    return df


# ─────────────────────────────────────────────
#  STEP 5 – HANDLE MISSING VALUES
# ─────────────────────────────────────────────
def handle_missing(df: pd.DataFrame, strategies: dict) -> pd.DataFrame:
    log("STEP 5 — HANDLE MISSING VALUES", section=True)

    rows_before = len(df)

    for col, strategy in strategies.items():
        if col not in df.columns:
            continue
        missing_count = df[col].isna().sum()
        if missing_count == 0:
            log(f"'{col}': no missing values — skipped")
            continue

        if strategy == "drop":
            df = df[df[col].notna()].reset_index(drop=True)
            log(f"'{col}': DROPPED {missing_count} row(s) with missing values")

        elif strategy.startswith("fill:"):
            fill_val = strategy.split(":", 1)[1]
            # Try to cast fill value to column dtype
            try:
                if df[col].dtype == "float64":
                    fill_val = float(fill_val)
                elif df[col].dtype == "int64":
                    fill_val = int(fill_val)
                elif "datetime" in str(df[col].dtype):
                    fill_val = pd.to_datetime(fill_val)
            except (ValueError, TypeError):
                pass
            df[col] = df[col].fillna(fill_val)
            log(f"'{col}': FILLED {missing_count} missing value(s) with '{fill_val}'")

        elif strategy.startswith("impute:"):
            method = strategy.split(":", 1)[1].lower()
            if method == "mean":
                value = df[col].mean()
            elif method == "median":
                value = df[col].median()
            elif method == "mode":
                value = df[col].mode()[0]
            else:
                log(f"'{col}': Unknown impute method '{method}' — skipped")
                continue
            df[col] = df[col].fillna(value)
            log(f"'{col}': IMPUTED {missing_count} missing value(s) using {method} → {round(value, 4) if isinstance(value, float) else value}")

    rows_dropped = rows_before - len(df)
    log(f"Rows removed during missing-value handling: {rows_dropped}")
    return df


# ─────────────────────────────────────────────
#  STEP 6 – REMOVE DUPLICATES
# ─────────────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    log("STEP 6 — REMOVE DUPLICATES", section=True)
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    log(f"Duplicate rows removed: {removed}  (from {before} → {len(df)} rows)")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
#  STEP 7 – STANDARDISE STRING VALUES
# ─────────────────────────────────────────────
def standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Title-case names; Title-case category."""
    log("STEP 7 — STANDARDISE STRING VALUES", section=True)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # Specific column clean-ups
    if "full_name" in df.columns:
        df["full_name"] = df["full_name"].str.title()
        log("'full_name': applied Title Case")

    if "category" in df.columns:
        df["category"] = df["category"].str.title()
        log("'category': standardised to Title Case")

    if "email" in df.columns:
        df["email"] = df["email"].str.lower()
        log("'email': converted to lowercase")

    return df


# ─────────────────────────────────────────────
#  STEP 8 – SUMMARY
# ─────────────────────────────────────────────
def print_summary(original_shape, df: pd.DataFrame):
    log("CLEANING SUMMARY", section=True)
    log(f"Original shape  : {original_shape[0]} rows × {original_shape[1]} cols")
    log(f"Final shape     : {df.shape[0]} rows × {df.shape[1]} cols")
    log(f"Rows removed    : {original_shape[0] - df.shape[0]}")
    log(f"Remaining NaNs  : {df.isna().sum().sum()}")

    null_breakdown = df.isna().sum()
    null_breakdown = null_breakdown[null_breakdown > 0]
    if not null_breakdown.empty:
        log(f"Columns still with NaN:")
        for col, cnt in null_breakdown.items():
            log(f"    {col}: {cnt}")
    else:
        log("No NaN values remain in the dataset ✓")

    log(f"\nColumn dtypes:")
    for col, dtype in df.dtypes.items():
        log(f"    {col:<20} {dtype}")


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────
def clean(config: dict) -> pd.DataFrame:
    print("\n" + "═"*57)
    print("   DATA CLEANING UTILITY  |  Project 3")
    print("═"*57)

    df = load_data(config["input_file"])
    original_shape = df.shape

    df = standardise_column_names(df)
    df = normalise_nulls(df)
    df = fix_dtypes(df, config)
    df = handle_missing(df, config["missing_strategy"])
    df = remove_duplicates(df)
    df = standardise_strings(df)

    print_summary(original_shape, df)

    # Save outputs
    df.to_csv(config["output_file"], index=False)
    log(f"\nCleaned dataset saved → '{config['output_file']}'")
    save_log(config["log_file"])

    print("\n" + "═"*57)
    print("   Cleaning complete!")
    print("═"*57 + "\n")
    return df


# ─────────────────────────────────────────────
if __name__ == "__main__":
    cleaned_df = clean(CONFIG)
    print(cleaned_df.to_string(index=False))
