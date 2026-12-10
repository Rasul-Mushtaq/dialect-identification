"""Fetch and inspect Iraqi Arabic dialect datasets from Hugging Face and local files.

Inspects dataset accessibility, gated/license metadata, columns, splits, sample rows,
and raw label / governorate distributions before preprocessing.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"

HF_DATASETS: list[dict[str, Any]] = [
    {
        "repo_id": "hussainhadi/Iraqi-Arabic-NLP-Toolkit-IANLP",
        "url": "https://huggingface.co/datasets/hussainhadi/Iraqi-Arabic-NLP-Toolkit-IANLP",
        "role": "primary",
        "configs": None,
    },
    {
        "repo_id": "factlogic/iraqi-arabic-dialect-corpus-v2",
        "url": "https://huggingface.co/datasets/factlogic/iraqi-arabic-dialect-corpus-v2",
        "role": "secondary_v2",
        "configs": ["high"],
    },
    {
        "repo_id": "factlogic/iraqi-arabic-dialect-corpus",
        "url": "https://huggingface.co/datasets/factlogic/iraqi-arabic-dialect-corpus",
        "role": "secondary_v1",
        "configs": ["high"],
    },
    {
        "repo_id": "ArSyra/arsyra-iraqi",
        "url": "https://huggingface.co/datasets/ArSyra/arsyra-iraqi",
        "role": "secondary",
        "configs": None,
    },
]

CANONICAL_DIALECTS: tuple[str, ...] = (
    "baghdad",
    "mosul",
    "southern",
    "middle_euphrates",
)

# Lowercased, whitespace-normalized lookup for canonical dialect mapping.
RAW_LABEL_MAP: dict[str, str] = {
    # Baghdad
    "baghdad": "baghdad",
    "بغداد": "baghdad",
    "بغدادي": "baghdad",
    # Mosul / Northern
    "northern": "mosul",
    "north": "mosul",
    "mosul": "mosul",
    "nineveh": "mosul",
    "ninawa": "mosul",
    "نينوى": "mosul",
    "الموصل": "mosul",
    "موصل": "mosul",
    # Southern Iraq
    "southern": "southern",
    "south": "southern",
    "basra": "southern",
    "basrah": "southern",
    "dhi qar": "southern",
    "dhi_qar": "southern",
    "thi qar": "southern",
    "maysan": "southern",
    "missan": "southern",
    "wasit": "southern",  # Note: verify Wasit mapping if present in data
    "البصرة": "southern",
    "ذي قار": "southern",
    "ميسان": "southern",
    # Middle Euphrates
    "middle euphrates": "middle_euphrates",
    "middle_euphrates": "middle_euphrates",
    "middle-euphrates": "middle_euphrates",
    "karbala": "middle_euphrates",
    "najaf": "middle_euphrates",
    "babil": "middle_euphrates",
    "babylon": "middle_euphrates",
    "al-qadisiyah": "middle_euphrates",
    "al qadisiyah": "middle_euphrates",
    "qadisiyah": "middle_euphrates",
    "diwaniyah": "middle_euphrates",
    "al-diwaniyah": "middle_euphrates",
    "كربلاء": "middle_euphrates",
    "النجف": "middle_euphrates",
    "بابل": "middle_euphrates",
    "القادسية": "middle_euphrates",
    "الديوانية": "middle_euphrates",
}

DROP_LABELS: set[str] = {
    "msa",
    "modern standard arabic",
    "mixed",
    "unknown",
    "other",
    "none",
    "null",
    "nan",
    "",
}

LOCAL_EXTENSIONS: tuple[str, ...] = (".csv", ".json", ".jsonl", ".parquet", ".xlsx")
EXCLUDED_LOCAL_DIRS: set[str] = {"interim", "processed", ".git", ".venv", "venv", "__pycache__"}


def _normalize_key(value: Any) -> str:
    """Normalize raw label text for dictionary lookup."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def map_dialect_label(raw_label: Any, governorate: Any = None) -> tuple[str | None, str]:
    """Map raw dialect and/or governorate values to a canonical dialect label.

    Returns:
        (canonical_label_or_none, status) where status is one of:
        'mapped', 'dropped', 'unmapped'.
    """
    gov_key = _normalize_key(governorate)
    lbl_key = _normalize_key(raw_label)

    # Prefer specific governorate if it maps cleanly (e.g., Southern vs Middle Euphrates).
    if gov_key and gov_key in RAW_LABEL_MAP:
        return RAW_LABEL_MAP[gov_key], "mapped"
    if lbl_key and lbl_key in RAW_LABEL_MAP:
        return RAW_LABEL_MAP[lbl_key], "mapped"

    if (lbl_key in DROP_LABELS and (not gov_key or gov_key in DROP_LABELS)) or (
        not lbl_key and gov_key in DROP_LABELS
    ):
        return None, "dropped"

    return None, "unmapped"


def sanitize_repo_name(repo_id: str) -> str:
    """Convert a Hugging Face repo_id into a safe folder name."""
    return repo_id.replace("/", "__")


def detect_candidate_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Identify likely text, dialect/label, and governorate/region columns."""
    cols = list(df.columns)
    text_cols = [
        c
        for c in cols
        if any(tok in c.lower() for tok in ("text", "sentence", "tweet", "comment", "utterance", "content", "arabic"))
    ]
    label_cols = [
        c
        for c in cols
        if any(tok in c.lower() for tok in ("dialect", "label", "region", "class", "category", "city", "gov"))
    ]
    return {"text_candidates": text_cols, "label_candidates": label_cols}


def summarize_dataframe(df: pd.DataFrame, max_samples: int = 3) -> dict[str, Any]:
    """Summarize shape, columns, candidate label value counts, and sample records."""
    candidates = detect_candidate_columns(df)
    label_distributions: dict[str, dict[str, int]] = {}
    for col in candidates["label_candidates"]:
        vc = df[col].fillna("<NULL>").astype(str).value_counts(dropna=False)
        label_distributions[col] = {str(k): int(v) for k, v in vc.items()}

    # If no obvious label column matched by name, still inspect low-cardinality object columns.
    if not label_distributions:
        for col in df.columns:
            if df[col].nunique(dropna=False) <= 30:
                vc = df[col].fillna("<NULL>").astype(str).value_counts(dropna=False)
                label_distributions[col] = {str(k): int(v) for k, v in vc.items()}

    samples: list[dict[str, Any]] = []
    for rec in df.head(max_samples).to_dict(orient="records"):
        clean_rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        samples.append(clean_rec)

    return {
        "num_rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(dt) for c, dt in df.dtypes.items()},
        "candidate_columns": candidates,
        "label_distributions": label_distributions,
        "sample_rows": samples,
    }


def inspect_hf_dataset(entry: dict[str, str], api: HfApi, raw_dir: Path) -> dict[str, Any]:
    """Inspect metadata and download splits (if accessible) for a Hugging Face dataset."""
    repo_id = entry["repo_id"]
    url = entry["url"]
    result: dict[str, Any] = {
        "repo_id": repo_id,
        "url": url,
        "role": entry["role"],
        "status": "unknown",
        "gated": None,
        "private": None,
        "license": None,
        "configs": [],
        "splits": {},
        "error": None,
    }

    try:
        info = api.dataset_info(repo_id=repo_id)
        result["gated"] = getattr(info, "gated", False)
        result["private"] = getattr(info, "private", False)
        card_data = getattr(info, "card_data", None)
        if card_data is not None:
            result["license"] = getattr(card_data, "license", None)
        if not result["license"] and getattr(info, "tags", None):
            lic_tags = [t.split("license:", 1)[1] for t in info.tags if t.startswith("license:")]
            result["license"] = lic_tags or None
    except GatedRepoError as exc:
        result["status"] = "gated_auth_required"
        result["gated"] = True
        result["error"] = f"Gated repository: {exc}"
        return result
    except RepositoryNotFoundError as exc:
        result["status"] = "not_found_or_private"
        result["error"] = f"Repository not found or private (404/401): {exc}"
        return result
    except HfHubHTTPError as exc:
        code = getattr(exc.response, "status_code", None)
        result["status"] = f"http_error_{code}" if code else "http_error"
        result["error"] = str(exc)
        return result
    except Exception as exc:  # noqa: BLE001
        result["status"] = "metadata_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    # Also check HF Hub API endpoint directly for gated/card clarity if needed.
    try:
        resp = requests.get(f"https://huggingface.co/api/datasets/{repo_id}", timeout=20)
        if resp.status_code == 200:
            payload = resp.json()
            if result["gated"] is None:
                result["gated"] = payload.get("gated", False)
    except requests.RequestException:
        pass

    # Discover configs and load splits.
    try:
        available_configs = list(get_dataset_config_names(repo_id))
    except Exception as exc:  # noqa: BLE001
        err_str = str(exc)
        if "401" in err_str or "403" in err_str or "gated" in err_str.lower():
            result["status"] = "gated_auth_required"
        else:
            result["status"] = "config_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    requested_configs = entry.get("configs")
    configs = (
        [c for c in available_configs if c in requested_configs]
        if requested_configs
        else available_configs
    )
    result["available_configs"] = available_configs
    result["configs"] = configs
    repo_raw_dir = raw_dir / sanitize_repo_name(repo_id)
    repo_raw_dir.mkdir(parents=True, exist_ok=True)

    loaded_any = False
    for cfg in configs:
        cfg_key = cfg or "default"
        try:
            split_names = get_dataset_split_names(repo_id, config_name=cfg)
        except Exception:  # noqa: BLE001
            split_names = []

        try:
            ds_dict = load_dataset(repo_id, name=cfg)
        except Exception as exc:  # noqa: BLE001
            result["splits"][cfg_key] = {
                "expected_splits": split_names,
                "error": f"{type(exc).__name__}: {exc}",
            }
            continue

        cfg_splits: dict[str, Any] = {}
        for split_name, ds in ds_dict.items():
            df = ds.to_pandas()
            out_path = repo_raw_dir / f"{cfg_key}__{split_name}.parquet"
            df.to_parquet(out_path, index=False)
            cfg_splits[split_name] = {
                "saved_path": str(out_path.relative_to(PROJECT_ROOT)),
                **summarize_dataframe(df),
            }
            loaded_any = True
        result["splits"][cfg_key] = cfg_splits

    # Fallback: if load_dataset failed (e.g. toolkit repo with multiple heterogeneous CSV/JSON files),
    # inspect repository files directly and download tabular corpus files.
    if not loaded_any:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            result["repo_files"] = repo_files
            data_files = [
                f
                for f in repo_files
                if (f.startswith("corpus/") or f.startswith("data/"))
                and f.lower().endswith((".csv", ".json", ".jsonl", ".parquet"))
            ]
            fallback_files: dict[str, Any] = {}
            for rel_file in data_files:
                try:
                    local_dl = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename=rel_file,
                            repo_type="dataset",
                            local_dir=repo_raw_dir / "files",
                        )
                    )
                    ext = local_dl.suffix.lower()
                    if ext == ".csv":
                        df = pd.read_csv(local_dl)
                    elif ext == ".jsonl":
                        df = pd.read_json(local_dl, lines=True)
                    elif ext == ".json":
                        try:
                            with local_dl.open("r", encoding="utf-8") as jfh:
                                obj = json.load(jfh)
                            if isinstance(obj, list):
                                df = pd.DataFrame(obj)
                            elif isinstance(obj, dict):
                                fallback_files[rel_file] = {
                                    "type": "json_dict",
                                    "keys": list(obj.keys()),
                                    "saved_path": str(local_dl.relative_to(PROJECT_ROOT)),
                                }
                                continue
                            else:
                                continue
                        except json.JSONDecodeError:
                            df = pd.read_json(local_dl, lines=True)
                    elif ext == ".parquet":
                        df = pd.read_parquet(local_dl)
                    else:
                        continue

                    out_stem = rel_file.replace("/", "__").rsplit(".", 1)[0]
                    pq_path = repo_raw_dir / f"file__{out_stem}.parquet"
                    df.to_parquet(pq_path, index=False)
                    fallback_files[rel_file] = {
                        "saved_path": str(pq_path.relative_to(PROJECT_ROOT)),
                        "raw_file_path": str(local_dl.relative_to(PROJECT_ROOT)),
                        **summarize_dataframe(df),
                    }
                    loaded_any = True
                except Exception as file_exc:  # noqa: BLE001
                    fallback_files[rel_file] = {
                        "error": f"{type(file_exc).__name__}: {file_exc}",
                    }
            if fallback_files:
                result["fallback_files"] = fallback_files
        except Exception as exc:  # noqa: BLE001
            result["fallback_error"] = f"{type(exc).__name__}: {exc}"

    result["status"] = "accessible" if loaded_any else "load_failed"
    return result


def inspect_local_files(project_root: Path, raw_dir: Path) -> list[dict[str, Any]]:
    """Scan workspace and data/raw for existing local tabular/json datasets."""
    found: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    for search_root in (project_root, raw_dir):
        if not search_root.exists():
            continue
        for path in search_root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in LOCAL_EXTENSIONS:
                continue
            # Skip generated artifacts, report JSONs, and snapshots already saved by this script.
            if any(part in EXCLUDED_LOCAL_DIRS for part in path.parts):
                continue
            if path.name == "inspection_report.json":
                continue
            # Skip snapshots already downloaded inside data/raw/<repo_sanitized>/...
            if raw_dir in path.parents and any("__" in part for part in path.relative_to(raw_dir).parts):
                continue
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            entry: dict[str, Any] = {
                "path": str(path.relative_to(project_root)),
                "extension": path.suffix.lower(),
                "status": "unknown",
            }
            try:
                ext = path.suffix.lower()
                if ext == ".csv":
                    df = pd.read_csv(path)
                elif ext == ".jsonl":
                    df = pd.read_json(path, lines=True)
                elif ext == ".json":
                    df = pd.read_json(path)
                elif ext == ".parquet":
                    df = pd.read_parquet(path)
                elif ext == ".xlsx":
                    df = pd.read_excel(path)
                else:
                    continue
                entry["status"] = "readable"
                entry.update(summarize_dataframe(df))
            except Exception as exc:  # noqa: BLE001
                entry["status"] = "read_error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            found.append(entry)

    return found


def print_console_report(report: dict[str, Any]) -> None:
    """Print a concise human-readable inspection summary to stdout."""
    print("=" * 72)
    print("IRAQI ARABIC DIALECT DATASET INSPECTION REPORT")
    print("=" * 72)

    for ds in report["huggingface_datasets"]:
        print(f"\n[HF] {ds['repo_id']} ({ds['role']})")
        print(f"  URL     : {ds['url']}")
        print(f"  Status  : {ds['status']} | Gated: {ds['gated']} | License: {ds['license']}")
        if ds["error"]:
            print(f"  Error   : {ds['error']}")
            continue
        print(f"  Configs : {ds['configs']}")
        for cfg_name, splits in ds["splits"].items():
            if isinstance(splits, dict) and "error" in splits:
                print(f"  Config '{cfg_name}' error: {splits['error']}")
                continue
            for split_name, info in splits.items():
                print(f"  -> {cfg_name}/{split_name}: {info['num_rows']} rows | cols={info['columns']}")
                for lcol, dist in info["label_distributions"].items():
                    print(f"     {lcol}: {dist}")
                if info["sample_rows"]:
                    print(f"     Sample[0]: {info['sample_rows'][0]}")
        for rel_file, info in ds.get("fallback_files", {}).items():
            if "error" in info:
                print(f"  -> [file] {rel_file} error: {info['error']}")
                continue
            if info.get("type") == "json_dict":
                print(f"  -> [file] {rel_file}: dict keys={info['keys']}")
                continue
            print(f"  -> [file] {rel_file}: {info['num_rows']} rows | cols={info['columns']}")
            for lcol, dist in info["label_distributions"].items():
                print(f"     {lcol}: {dist}")
            if info["sample_rows"]:
                print(f"     Sample[0]: {info['sample_rows'][0]}")

    print("\n" + "-" * 72)
    print(f"LOCAL FILES FOUND: {len(report['local_files'])}")
    for lf in report["local_files"]:
        print(f"  [Local] {lf['path']} | status={lf['status']}")
        if lf.get("num_rows") is not None:
            print(f"    Rows={lf['num_rows']} | Cols={lf['columns']}")
            for lcol, dist in lf["label_distributions"].items():
                print(f"    {lcol}: {dist}")
        if lf.get("error"):
            print(f"    Error: {lf['error']}")
    print("=" * 72)


def main() -> int:
    """Run dataset inspection across Hugging Face targets and local workspace files."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    hf_results = [inspect_hf_dataset(entry, api, DATA_RAW_DIR) for entry in HF_DATASETS]
    local_results = inspect_local_files(PROJECT_ROOT, DATA_RAW_DIR)

    report = {
        "huggingface_datasets": hf_results,
        "local_files": local_results,
    }
    report_path = DATA_RAW_DIR / "inspection_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)

    print_console_report(report)
    print(f"\nSaved full inspection report to: {report_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
