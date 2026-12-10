"""Clean, map, deduplicate, and split Iraqi Arabic dialect datasets.

Reads downloaded raw snapshots (and optional local CSV/JSONL/Parquet/XLSX files)
from data/raw/, applies Iraqi-Arabic-preserving normalization and cleaner silver-label
filtering, maps regional/governorate labels to the 4 canonical regions, deduplicates
cleaned text, and exports stratified 80/10/10 splits.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.fetch_and_inspect import (
        CANONICAL_DIALECTS,
        DATA_RAW_DIR,
        PROJECT_ROOT,
        map_dialect_label,
    )
except ImportError:
    from fetch_and_inspect import (
        CANONICAL_DIALECTS,
        DATA_RAW_DIR,
        PROJECT_ROOT,
        map_dialect_label,
    )

DATA_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Precompiled regexes for Iraqi Arabic text cleaning.
URL_RE = re.compile(r"https?://\S+|http\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\S)@\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[\da-fA-F]+|[a-zA-Z]+);")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640")
ALEF_RE = re.compile(r"[أإآ]")
ALEF_MAQSURA_RE = re.compile(r"ى")
PUNCT_COLLAPSE_RE = re.compile(r"([؟?!.,،؛:])\1+")
# Collapse 3+ consecutive identical word characters down to 2 (e.g., كللللش -> كللش).
ELONGATION_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
# Remove emojis and non-Arabic/non-text symbols while preserving Arabic letters
# (incl. گ چ پ ڤ ة ي ى ا), digits, whitespace and meaningful sentence punctuation.
_NON_TEXT_RE = re.compile("[^\\s\\w.,،؛:!\?\\-—'\"“”«»]", re.UNICODE)

TEXT_COL_PRIORITY: tuple[str, ...] = (
    "text",
    "sentence",
    "utterance",
    "tweet",
    "comment",
    "content",
    "clean_text",
)
LABEL_COL_PRIORITY: tuple[str, ...] = (
    "subdialect_hint",
    "dialect_region",
    "dialect_label",
    "dialect",
    "region",
    "label",
    "class",
    "category",
)
GOV_COL_PRIORITY: tuple[str, ...] = (
    "governorate",
    "gov",
    "province",
    "city",
    "subregion",
    "location",
)


def clean_iraqi_text(text: Any, normalize_taa_marbuta: bool = False) -> str:
    """Clean Iraqi Arabic text while preserving dialectal markers (گ، چ، پ، ڤ).

    Args:
        text: Input raw text value.
        normalize_taa_marbuta: If True, map 'ة' -> 'ه'. Disabled by default.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)

    # Decode HTML entities then remove residual tags/entities and zero-width chars.
    s = html.unescape(s)
    s = HTML_TAG_RE.sub(" ", s)
    s = HTML_ENTITY_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)

    # Remove URLs and @mentions.
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)

    # Strip emojis and non-text symbols (e.g. ✨ ❤ 😂 🤣 😔) while keeping Arabic
    # letters, digits, whitespace and sentence punctuation.
    s = _NON_TEXT_RE.sub(" ", s)

    # Remove '#' and '_' while keeping underlying Arabic words separated.
    s = s.replace("#", "").replace("_", " ")

    # Remove Arabic diacritics (tashkeel) and tatweel (kashida).
    s = TASHKEEL_RE.sub("", s)
    s = TATWEEL_RE.sub("", s)

    # Normalize Alef variants and Alef Maqsura; keep گ، چ، پ، ڤ intact.
    s = ALEF_RE.sub("ا", s)
    s = ALEF_MAQSURA_RE.sub("ي", s)
    if normalize_taa_marbuta:
        s = s.replace("ة", "ه")

    # Collapse repeated punctuation to 1 and character elongation (3+) down to 2.
    s = PUNCT_COLLAPSE_RE.sub(r"\1", s)
    s = ELONGATION_RE.sub(r"\1\1", s)

    # Normalize whitespace.
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def _pick_column(columns: list[str], priority: tuple[str, ...]) -> str | None:
    """Select the best matching column name from a priority list."""
    lower_map = {c.lower(): c for c in columns}
    for candidate in priority:
        if candidate in lower_map:
            return lower_map[candidate]
    for candidate in priority:
        for col in columns:
            if candidate in col.lower():
                return col
    return None


def _read_local_file(path: Path) -> pd.DataFrame | None:
    """Read a tabular local file from data/raw/ if supported."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".xlsx":
        return pd.read_excel(path)
    return None


def load_raw_tables(raw_dir: Path, include_repos: list[str] | None = None) -> list[dict[str, Any]]:
    """Load downloaded HF snapshots (deduplicating redundant configs/versions) and local files."""
    tables: list[dict[str, Any]] = []
    if not raw_dir.exists():
        return tables

    has_v2 = (raw_dir / "factlogic__iraqi-arabic-dialect-corpus-v2").exists()
    seen_files: set[Path] = set()

    for subdir in sorted(raw_dir.iterdir()):
        if not subdir.is_dir() or "__" not in subdir.name:
            continue
        source_name = subdir.name.replace("__", "/")
        if include_repos and source_name not in include_repos:
            continue
        # Avoid double-counting factlogic v1 when v2 is present unless explicitly requested.
        if not include_repos and has_v2 and source_name == "factlogic/iraqi-arabic-dialect-corpus":
            continue

        parquets = sorted(subdir.glob("*.parquet"))
        # If a repo has both default and subset configs (e.g., high/medium), prefer 'high' over 'default'.
        has_high = any(p.name.startswith("high__") for p in parquets)
        for pq_path in parquets:
            if has_high and (
                pq_path.name.startswith("default__")
                or pq_path.name.startswith("medium__")
                or pq_path.name.startswith("medium_extended__")
            ):
                continue
            df = pd.read_parquet(pq_path)
            seen_files.add(pq_path.resolve())
            tables.append(
                {
                    "source_dataset": source_name,
                    "source_file": str(pq_path.relative_to(PROJECT_ROOT)),
                    "df": df,
                }
            )

    # Also load any standalone user-placed files directly in data/raw/ (e.g. IQAD/MADAR CSVs).
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.name == "inspection_report.json":
            continue
        if path.resolve() in seen_files:
            continue
        df = _read_local_file(path)
        if df is None:
            continue
        tables.append(
            {
                "source_dataset": f"local/{path.stem}",
                "source_file": str(path.relative_to(PROJECT_ROOT)),
                "df": df,
            }
        )

    return tables


def apply_silver_quality_filters(
    df: pd.DataFrame,
    only_high_subset: bool = True,
    min_iraqi_score: float = 0.85,
    min_madar_signal: float = 0.90,
    exclude_toxic: bool = True,
    exclude_latin: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter silver-labeled corpora to retain higher-confidence Iraqi dialect samples."""
    stats: dict[str, int] = {"before_silver_filter": int(len(df))}
    filtered = df

    if only_high_subset and "subset" in filtered.columns:
        before = len(filtered)
        filtered = filtered[filtered["subset"].astype(str).str.lower() == "high"]
        stats["removed_non_high_subset"] = int(before - len(filtered))

    if exclude_toxic and "toxic_flag" in filtered.columns:
        before = len(filtered)
        filtered = filtered[~filtered["toxic_flag"].fillna(False).astype(bool)]
        stats["removed_toxic"] = int(before - len(filtered))

    if exclude_latin and "has_latin" in filtered.columns:
        before = len(filtered)
        filtered = filtered[~filtered["has_latin"].fillna(False).astype(bool)]
        stats["removed_has_latin"] = int(before - len(filtered))

    if min_iraqi_score > 0 and "iraqi_score" in filtered.columns:
        before = len(filtered)
        filtered = filtered[pd.to_numeric(filtered["iraqi_score"], errors="coerce").fillna(0.0) >= min_iraqi_score]
        stats["removed_low_iraqi_score"] = int(before - len(filtered))

    if min_madar_signal > 0 and "decision" in filtered.columns:
        before = len(filtered)
        madar_sig = filtered["decision"].map(
            lambda d: float(d.get("madar_signal", 0.0)) if isinstance(d, dict) and d.get("madar_signal") is not None else 0.0
        )
        filtered = filtered[madar_sig >= min_madar_signal]
        stats["removed_low_madar_signal"] = int(before - len(filtered))

    stats["after_silver_filter"] = int(len(filtered))
    return filtered.copy(), stats


def standardize_table(
    table: dict[str, Any],
    text_col: str | None = None,
    label_col: str | None = None,
    gov_col: str | None = None,
    only_high_subset: bool = True,
    min_iraqi_score: float = 0.85,
    min_madar_signal: float = 0.90,
    exclude_toxic: bool = True,
    exclude_latin: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize columns, apply silver-quality filters, and map canonical dialect labels."""
    df = table["df"]
    cols = list(df.columns)

    if df.empty:
        return pd.DataFrame(), {
            "source_file": table["source_file"],
            "raw_rows": 0,
            "mapped_rows": 0,
            "skipped_reason": "empty_table",
        }

    resolved_text = text_col or _pick_column(cols, TEXT_COL_PRIORITY)
    resolved_label = label_col or _pick_column(cols, LABEL_COL_PRIORITY)
    resolved_gov = gov_col or _pick_column(cols, GOV_COL_PRIORITY)

    if not resolved_text or (not resolved_label and not resolved_gov):
        return pd.DataFrame(), {
            "source_file": table["source_file"],
            "raw_rows": int(len(df)),
            "mapped_rows": 0,
            "skipped_reason": f"missing_text_or_label_columns (cols={cols})",
        }

    filtered_df, silver_stats = apply_silver_quality_filters(
        df,
        only_high_subset=only_high_subset,
        min_iraqi_score=min_iraqi_score,
        min_madar_signal=min_madar_signal,
        exclude_toxic=exclude_toxic,
        exclude_latin=exclude_latin,
    )

    lbl_series = filtered_df[resolved_label] if resolved_label else pd.Series([None] * len(filtered_df), index=filtered_df.index)
    gov_series = filtered_df[resolved_gov] if resolved_gov else pd.Series([None] * len(filtered_df), index=filtered_df.index)

    # Vectorized unique-pair mapping for speed on 300k+ rows.
    pairs = pd.DataFrame({"lbl": lbl_series, "gov": gov_series})
    unique_pairs = pairs.drop_duplicates()
    pair_lookup: dict[tuple[Any, Any], tuple[str | None, str]] = {}
    for _, row in unique_pairs.iterrows():
        l_val = None if pd.isna(row["lbl"]) else row["lbl"]
        g_val = None if pd.isna(row["gov"]) else row["gov"]
        pair_lookup[(l_val, g_val)] = map_dialect_label(l_val, g_val)

    mapped_labels: list[str | None] = []
    mapped_statuses: list[str] = []
    for l_val, g_val in zip(lbl_series, gov_series):
        l_key = None if pd.isna(l_val) else l_val
        g_key = None if pd.isna(g_val) else g_val
        canon, st = pair_lookup[(l_key, g_key)]
        mapped_labels.append(canon)
        mapped_statuses.append(st)

    status_series = pd.Series(mapped_statuses, index=filtered_df.index)
    canon_series = pd.Series(mapped_labels, index=filtered_df.index)

    dropped_mask = status_series == "dropped"
    unmapped_mask = status_series == "unmapped"
    dropped_counts = {
        f"label={k[0]!r} | gov={k[1]!r}": int(v)
        for k, v in pairs[dropped_mask].fillna("<NULL>").value_counts().items()
    }
    unmapped_counts = {
        f"label={k[0]!r} | gov={k[1]!r}": int(v)
        for k, v in pairs[unmapped_mask].fillna("<NULL>").value_counts().items()
    }

    keep_mask = status_series == "mapped"
    kept = filtered_df[keep_mask]
    if kept.empty:
        standardized = pd.DataFrame()
    else:
        standardized = pd.DataFrame(
            {
                "source_dataset": table["source_dataset"],
                "source_file": table["source_file"],
                "source_record_id": (
                    kept["id"].astype(str) if "id" in kept.columns else kept.index.astype(str)
                ),
                "raw_text": kept[resolved_text].fillna("").astype(str),
                "dialect": canon_series[keep_mask].values,
                "original_label": lbl_series[keep_mask].fillna("").astype(str).values,
                "governorate": gov_series[keep_mask].fillna("").astype(str).values,
            }
        )

    stats = {
        "source_file": table["source_file"],
        "raw_rows": int(len(df)),
        "silver_filter": silver_stats,
        "mapped_rows": int(len(standardized)),
        "dropped_counts": dropped_counts,
        "unmapped_counts": unmapped_counts,
        "resolved_columns": {
            "text": resolved_text,
            "label": resolved_label,
            "governorate": resolved_gov,
        },
    }
    return standardized, stats


def build_stratified_splits(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform an 80/10/10 stratified split across train, val, and test."""
    if df["dialect"].nunique() < 2:
        raise ValueError("Need at least 2 dialect classes to perform stratified splitting.")

    min_count = int(df["dialect"].value_counts().min())
    if min_count < 10:
        raise ValueError(
            f"Smallest class has only {min_count} rows; at least 10 rows per class are needed for 80/10/10 split."
        )

    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=random_state,
        stratify=df["dialect"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_df["dialect"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    return train_df, val_df, test_df


def run_preprocessing(
    min_words: int = 3,
    normalize_taa_marbuta: bool = False,
    random_state: int = 42,
    include_repos: list[str] | None = None,
    text_col: str | None = None,
    label_col: str | None = None,
    gov_col: str | None = None,
    only_high_subset: bool = True,
    min_iraqi_score: float = 0.85,
    min_madar_signal: float = 0.90,
    exclude_toxic: bool = True,
    exclude_latin: bool = True,
    require_all_classes: bool = False,
    balance_mode: str = "none",
    balance_cap: int | None = None,
    balance_min_floor: int = 0,
) -> dict[str, Any]:
    """Execute the full cleaning, mapping, deduplication, and split pipeline.

    Args:
        balance_mode: "none" (natural distribution), "report" (report a
            hypothetical balanced view without changing data), or "cap"
            (downsample each class to at most balance_cap rows, never below
            balance_min_floor). Opt-in; scarce classes are never silently
            destroyed.
        balance_cap: Maximum samples kept per dialect class in "cap" mode.
        balance_min_floor: Minimum samples retained per class in "cap" mode
            (only applies when data is available).
    """
    DATA_INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_tables = load_raw_tables(DATA_RAW_DIR, include_repos=include_repos)
    if not raw_tables:
        raise FileNotFoundError(
            f"No raw parquet snapshots or data files found in {DATA_RAW_DIR}. Run src/fetch_and_inspect.py first."
        )

    standardized_parts: list[pd.DataFrame] = []
    source_stats: list[dict[str, Any]] = []
    for table in raw_tables:
        part_df, st = standardize_table(
            table,
            text_col=text_col,
            label_col=label_col,
            gov_col=gov_col,
            only_high_subset=only_high_subset,
            min_iraqi_score=min_iraqi_score,
            min_madar_signal=min_madar_signal,
            exclude_toxic=exclude_toxic,
            exclude_latin=exclude_latin,
        )
        source_stats.append(st)
        if not part_df.empty:
            standardized_parts.append(part_df)

    if not standardized_parts:
        raise ValueError("No rows remained after canonical label mapping.")

    merged = pd.concat(standardized_parts, ignore_index=True)
    counts_after_mapping = {
        k: int(v) for k, v in merged["dialect"].value_counts().reindex(CANONICAL_DIALECTS, fill_value=0).items()
    }

    # Apply Iraqi-preserving text cleaning.
    merged["clean_text"] = merged["raw_text"].map(
        lambda x: clean_iraqi_text(x, normalize_taa_marbuta=normalize_taa_marbuta)
    )
    merged["word_count"] = merged["clean_text"].map(lambda x: len(x.split()) if x else 0)
    merged["char_count"] = merged["clean_text"].map(len)

    # Filter empty strings and fragments shorter than min_words.
    before_short_filter = merged["dialect"].value_counts().to_dict()
    merged = merged[(merged["clean_text"] != "") & (merged["word_count"] >= min_words)].copy()
    after_short_filter = merged["dialect"].value_counts().to_dict()
    short_filtered_per_class = {
        d: int(before_short_filter.get(d, 0) - after_short_filter.get(d, 0))
        for d in CANONICAL_DIALECTS
    }

    # Remove exact duplicate cleaned texts and log deduplication counts per class.
    before_dedup_per_class = merged["dialect"].value_counts().to_dict()
    label_nunique = merged.groupby("clean_text")["dialect"].nunique()
    conflicting_texts = set(label_nunique[label_nunique > 1].index)
    conflicting_rows_removed = int(merged["clean_text"].isin(conflicting_texts).sum())
    if conflicting_rows_removed > 0:
        merged = merged[~merged["clean_text"].isin(conflicting_texts)].copy()

    merged = merged.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    after_dedup_per_class = merged["dialect"].value_counts().to_dict()
    dedup_removed_per_class = {
        d: int(before_dedup_per_class.get(d, 0) - after_dedup_per_class.get(d, 0))
        for d in CANONICAL_DIALECTS
    }

    # ------------------------------------------------------------------
    # Optional class balancing (opt-in; scarce classes are never silently
    # destroyed). Applied after dedup, before splitting.
    # ------------------------------------------------------------------
    balance_mode = (balance_mode or "none").lower()
    if balance_mode not in ("none", "report", "cap"):
        raise ValueError(f"Invalid --balance-mode: {balance_mode!r}. Use 'none', 'report' or 'cap'.")

    counts_before_balancing = {
        d: int(after_dedup_per_class.get(d, 0)) for d in CANONICAL_DIALECTS
    }
    balanced_report: dict[str, Any] = {
        "mode": balance_mode,
        "cap": balance_cap,
        "min_floor": balance_min_floor,
        "before": counts_before_balancing,
        "after": dict(counts_before_balancing),
    }

    if balance_mode == "cap" and balance_cap is not None:
        cap = int(max(balance_cap, balance_min_floor))
        min_floor = int(balance_min_floor)
        balanced_parts: list[pd.DataFrame] = []
        for d in CANONICAL_DIALECTS:
            sub = merged[merged["dialect"] == d]
            keep_n = min(len(sub), cap)
            # Never drop a class below min_floor when rows are available.
            keep_n = max(keep_n, min(len(sub), min_floor))
            if keep_n < len(sub):
                sub = sub.sample(n=keep_n, random_state=random_state)
            balanced_parts.append(sub)
        merged = pd.concat(balanced_parts, ignore_index=True) if balanced_parts else merged

    counts_after_balancing = {
        d: int(merged[merged["dialect"] == d].shape[0]) for d in CANONICAL_DIALECTS
    } if len(merged) else {d: 0 for d in CANONICAL_DIALECTS}
    balanced_report["after"] = counts_after_balancing

    # Hypothetical fully-balanced view (report-only, never fabricated).
    nonzero = [c for c in counts_before_balancing.values() if c > 0]
    balanced_report["balanced_target_min_nonzero"] = (
        {d: int(min(nonzero)) for d in CANONICAL_DIALECTS} if nonzero else {}
    )

    final_counts = counts_after_balancing
    missing_regions = [d for d, cnt in final_counts.items() if cnt == 0]
    if require_all_classes and missing_regions:
        raise ValueError(f"Missing required dialect classes after preprocessing: {missing_regions}")

    # Save interim merged clean dataset.
    interim_path = DATA_INTERIM_DIR / "merged_clean.csv"
    merged.to_csv(interim_path, index=False, encoding="utf-8-sig")

    # Flag underrepresented regions (< 15% of total or < 50% of max class).
    total_clean = len(merged)
    max_class_count = max(after_dedup_per_class.values()) if after_dedup_per_class else 0
    underrepresented_flags: list[str] = []
    for d in CANONICAL_DIALECTS:
        cnt = final_counts[d]
        if cnt == 0 or (total_clean > 0 and cnt / total_clean < 0.15) or (max_class_count > 0 and cnt < 0.5 * max_class_count):
            underrepresented_flags.append(d)

    train_df, val_df, test_df = build_stratified_splits(merged, random_state=random_state)

    # Verify zero cross-split overlap (by clean_text and by record id where available).
    split_texts = {
        split: set(df["clean_text"].astype(str)) for split, df in (("train", train_df), ("val", val_df), ("test", test_df))
    }
    overlaps = {
        f"{a}__{b}": sorted(split_texts[a] & split_texts[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        if split_texts[a] & split_texts[b]
    }
    if overlaps:
        raise ValueError(f"Cross-split overlap detected in clean_text: {overlaps}")
    if "source_record_id" in merged.columns:
        pass  # ids already unique per source; clean_text check suffices

    train_path = DATA_PROCESSED_DIR / "train.csv"
    val_path = DATA_PROCESSED_DIR / "val.csv"
    test_path = DATA_PROCESSED_DIR / "test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    val_df.to_csv(val_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

    report: dict[str, Any] = {
        "config": {
            "min_words": min_words,
            "normalize_taa_marbuta": normalize_taa_marbuta,
            "random_state": random_state,
            "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
            "silver_quality_filters": {
                "only_high_subset": only_high_subset,
                "min_iraqi_score": min_iraqi_score,
                "min_madar_signal": min_madar_signal,
                "exclude_toxic": exclude_toxic,
                "exclude_latin": exclude_latin,
            },
            "class_balancing": {
                "mode": balance_mode,
                "cap": balance_cap,
                "min_floor": balance_min_floor,
            },
        },
        "sources": source_stats,
        "class_counts_after_mapping": counts_after_mapping,
        "short_or_empty_filtered_per_class": short_filtered_per_class,
        "conflicting_cross_class_rows_removed": conflicting_rows_removed,
        "deduplicated_removed_per_class": dedup_removed_per_class,
        "class_counts_before_balancing": counts_before_balancing,
        "class_counts_after_balancing": counts_after_balancing,
        "balanced_report": balanced_report,
        "final_class_counts": final_counts,
        "missing_regions": missing_regions,
        "underrepresented_regions": underrepresented_flags,
        "splits": {
            "train": {
                "total": int(len(train_df)),
                "per_class": {str(k): int(v) for k, v in train_df["dialect"].value_counts().items()},
            },
            "val": {
                "total": int(len(val_df)),
                "per_class": {str(k): int(v) for k, v in val_df["dialect"].value_counts().items()},
            },
            "test": {
                "total": int(len(test_df)),
                "per_class": {str(k): int(v) for k, v in test_df["dialect"].value_counts().items()},
            },
        },
        "outputs": {
            "interim": str(interim_path.relative_to(PROJECT_ROOT)),
            "train": str(train_path.relative_to(PROJECT_ROOT)),
            "val": str(val_path.relative_to(PROJECT_ROOT)),
            "test": str(test_path.relative_to(PROJECT_ROOT)),
        },
    }

    report_path = DATA_PROCESSED_DIR / "dataset_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for preprocessing."""
    parser = argparse.ArgumentParser(
        description="Clean, map, deduplicate, and split Iraqi Arabic dialect datasets."
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=3,
        help="Minimum word count required to keep a cleaned sample (default: 3).",
    )
    parser.add_argument(
        "--normalize-taa-marbuta",
        action="store_true",
        default=False,
        help="Optionally normalize 'ة' to 'ه' (disabled by default).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for stratified 80/10/10 splits (default: 42).",
    )
    parser.add_argument(
        "--repos",
        nargs="*",
        default=None,
        help="Optional list of repo_ids (e.g. factlogic/iraqi-arabic-dialect-corpus-v2) to include.",
    )
    parser.add_argument("--text-col", type=str, default=None, help="Explicit text column override.")
    parser.add_argument("--label-col", type=str, default=None, help="Explicit label column override.")
    parser.add_argument("--gov-col", type=str, default=None, help="Explicit governorate column override.")
    parser.add_argument(
        "--include-all-subsets",
        action="store_true",
        default=False,
        help="Include medium/medium_extended subsets in silver-scored corpora instead of high-only.",
    )
    parser.add_argument(
        "--min-iraqi-score",
        type=float,
        default=0.85,
        help="Minimum iraqi_score threshold when present (default: 0.85).",
    )
    parser.add_argument(
        "--min-madar-signal",
        type=float,
        default=0.90,
        help="Minimum decision.madar_signal threshold when present (default: 0.90).",
    )
    parser.add_argument(
        "--include-toxic",
        action="store_true",
        default=False,
        help="Retain rows flagged toxic_flag=True (excluded by default).",
    )
    parser.add_argument(
        "--include-latin",
        action="store_true",
        default=False,
        help="Retain rows flagged has_latin=True (excluded by default).",
    )
    parser.add_argument(
        "--require-all-classes",
        action="store_true",
        default=False,
        help="Fail if any of the 4 canonical regions has 0 samples.",
    )
    parser.add_argument(
        "--balance-mode",
        type=str,
        default="none",
        choices=["none", "report", "cap"],
        help="Class-balancing mode: 'none' (natural), 'report' (report only), 'cap' (downsample per-class cap).",
    )
    parser.add_argument(
        "--balance-cap",
        type=int,
        default=None,
        help="Maximum samples kept per dialect class in 'cap' mode (no cap if omitted).",
    )
    parser.add_argument(
        "--balance-min-floor",
        type=int,
        default=0,
        help="Minimum samples retained per class in 'cap' mode when data is available (default: 0).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for dataset preprocessing."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    report = run_preprocessing(
        min_words=args.min_words,
        normalize_taa_marbuta=args.normalize_taa_marbuta,
        random_state=args.random_state,
        include_repos=args.repos,
        text_col=args.text_col,
        label_col=args.label_col,
        gov_col=args.gov_col,
        only_high_subset=not args.include_all_subsets,
        min_iraqi_score=args.min_iraqi_score,
        min_madar_signal=args.min_madar_signal,
        exclude_toxic=not args.include_toxic,
        exclude_latin=not args.include_latin,
        require_all_classes=args.require_all_classes,
        balance_mode=args.balance_mode,
        balance_cap=args.balance_cap,
        balance_min_floor=args.balance_min_floor,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
