# Iraqi Arabic Dialect Identification

Data ingestion, inspection, preprocessing, and relational database schema for identifying Iraqi Arabic dialects across four target regions:
- `baghdad` (Baghdad)
- `mosul` (Mosul / Northern)
- `southern` (Southern Iraq)
- `middle_euphrates` (Middle Euphrates)

## Project Overview & Team Roles

This project began as a Data Structures & Algorithms **"Sort & search · n-grams"** assignment and is expanding into a full-stack application for Iraqi Arabic dialect identification. The pipeline downloads raw corpora, cleans and maps them to four canonical dialect regions, exports stratified train/val/test splits, and (next stage) feeds them into n-gram extraction/sorting, baseline model training, error analysis, and an inference interface.

### Team hand-off

| Member | Role |
|---|---|
| **Rasul** | Data & database (raw ingestion, preprocessing, splits, SQL schema) |
| **Mohammed** | Model & n-gram pipeline (n-gram extraction/sorting, baseline training, confusion-matrix error analysis, inference interface) |
| **Ali** | Backend API & integration |
| **Teba** | Frontend UI |

Repository layout:

```text
./
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            # Downloaded HF snapshots & local raw datasets (gitignored)
│   ├── interim/        # Standardized, merged, deduplicated intermediate dataset (gitignored)
│   └── processed/      # Final train.csv, val.csv, test.csv + dataset_report.json (csv/gitignored; report.json tracked)
├── src/
│   ├── fetch_and_inspect.py  # Fetch metadata/data, inspect columns & label counts
│   ├── preprocess.py         # Clean, map labels, deduplicate, and export stratified splits
│   └── schema.sql            # Relational SQL schema (samples, ngrams_lexicon, predictions_log, game_rounds)
└── .venv/                  # Local virtual environment (gitignored)
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Current Data Status & Audit Findings

Latest verified preprocessing run (natural 80/10/10 stratified split, `random_state=42`, `factlogic/iraqi-arabic-dialect-corpus-v2` `high`/`train` subset):

| Split | Total | baghdad | southern | mosul | middle_euphrates |
|---|---:|---:|---:|---:|---:|
| **train** | 181,683 | 113,935 | 47,637 | 20,111 | 0 |
| **val** | 22,710 | 14,242 | 5,954 | 2,514 | 0 |
| **test** | 22,711 | 14,242 | 5,955 | 2,514 | 0 |
| **Total** | **227,104** | **142,419** | **59,546** | **25,139** | **0** |

### Audit findings
- **`middle_euphrates`: 0 rows.** No governorate-labeled rows exist in `./data/raw/` for this region, so it is not representable in the current split. It remains a canonical target for future data collection.
- **Source used:** `factlogic/iraqi-arabic-dialect-corpus-v2`, `high__train.parquet` (332,576 raw rows → 227,182 after silver-quality filters → 227,182 mapped). The `default`/`medium`/`medium_extended` configs are de-duplicated away in favor of `high`.
- **IANLP corpus (`hussainhadi/Iraqi-Arabic-NLP-Toolkit-IANLP`):** corpus CSVs/parquets are currently empty headers in v0.9 (0 raw rows); the local `sentiment_dataset` (sentiment labels `negative`/`positive`/`neutral` with `NULL` governorate) could not be mapped to an Iraqi dialect and was dropped.
- **`NULL` `subdialect_hint` rows:** correspond to non-Iraqi MADAR cities / unmappable labels and were excluded during canonical label mapping.
- **Zero cross-split overlap:** verified by `clean_text` across train/val/test (no duplicate cleaned text appears in more than one split).

## Usage

### 1. Fetch & Inspect Target Datasets
```powershell
python src/fetch_and_inspect.py
```
Inspects accessibility, gated/license status, columns, splits, sample rows, and raw label/governorate counts across target Hugging Face repositories and local workspace files. Saves raw snapshots and `data/raw/inspection_report.json`.

### 2. Preprocess & Generate Stratified Splits
Default run (natural class distribution, 80/10/10 stratified split):
```powershell
python src/preprocess.py --min-words 3
```

Optional flags:
- `--min-words 3`: Minimum word count after cleaning (default `3`).
- `--normalize-taa-marbuta`: Collapse `ة` -> `ه` (off by default; Iraqi `ة` is preserved otherwise).
- `--random-state 42`: Seed for the stratified 80/10/10 split (default `42`).
- `--repos ...`: Filter specific raw repositories to include (e.g. `--repos factlogic/iraqi-arabic-dialect-corpus-v2`).
- `--text-col`, `--label-col`, `--gov-col`: Override automatic column detection.
- `--include-all-subsets`: Include `medium` / `medium_extended` subsets instead of `high`-only.
- `--min-iraqi-score 0.85`: Minimum `iraqi_score` threshold (default `0.85`).
- `--min-madar-signal 0.90`: Minimum `decision.madar_signal` threshold (default `0.90`).
- `--include-toxic` / `--include-latin`: Retain toxic or Latin-containing rows (excluded by default).
- `--require-all-classes`: Fail if any of the 4 canonical regions has 0 samples.

### Class balancing (opt-in; scarce classes are never silently destroyed)
- `--balance-mode {none,report,cap}`: `"none"` (natural distribution), `"report"` (report a hypothetical balanced view without changing data), or `"cap"` (downsample each class to at most `--balance-cap` rows, never below `--balance-min-floor`). Default `none`.
- `--balance-cap N`: Maximum samples kept per dialect class in `cap` mode.
- `--balance-min-floor N`: Minimum samples retained per class in `cap` mode when data is available (default `0`).

Example capped run:
```powershell
python src/preprocess.py --balance-mode cap --balance-cap 50000 --balance-min-floor 1000
```

### Outputs
All outputs are written under `data/`:
- `data/interim/merged_clean.csv` — merged, cleaned, deduplicated full dataset (gitignored).
- `data/processed/train.csv`, `data/processed/val.csv`, `data/processed/test.csv` — stratified splits (csv gitignored).
- `data/processed/dataset_report.json` — full run report (tracked; see `.gitignore` exceptions).

## Handoff Notes for Mohammed (model & n-gram pipeline)

The data stage is complete and verified. The next stage is yours: n-gram extraction/sorting, baseline model training, confusion-matrix error analysis, and the inference interface.

### Expected inputs
Read from `data/processed/`:
- `train.csv` (181,683 rows)
- `val.csv` (22,710 rows)
- `test.csv` (22,711 rows)

Each split CSV contains at least: `clean_text`, `dialect`, `raw_text`, `source_dataset`, `source_file`, `source_record_id`, `governorate`, `word_count`, `char_count`, `split`.

### Canonical label names
Use exactly these four dialect labels (case-sensitive, snake_case):
- `baghdad`
- `mosul`
- `southern`
- `middle_euphrates`

Note: `middle_euphrates` currently has **0 samples** in this release (no governorate-labeled rows in `data/raw/`). Plan for class imbalance (baghdad ≈ 63%, southern ≈ 26%, mosul ≈ 11%).

### Preserved Iraqi characters
The cleaner deliberately preserves Iraqi Arabic dialectal markers and does **not** strip them:
- `گ` (gaf), `چ` (che), `پ` (pe), `ڤ` (vef)
- `ة` (taa marbuta) — preserved unless `--normalize-taa-marbuta` is passed

Do not re-normalize or strip these characters in the n-gram/model stage.

### Next steps
1. Extract and sort character/word n-grams from `data/processed/train.csv` (the originating DSA "Sort & search · n-grams" work).
2. Train a baseline dialect classifier on `train.csv`, validate on `val.csv`.
3. Run confusion-matrix error analysis on `test.csv` (especially mosul vs. baghdad/southern confusions).
4. Build the inference interface for the backend (Ali) / frontend (Teba) integration.
