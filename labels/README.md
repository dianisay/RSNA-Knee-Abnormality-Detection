# RSNA Knee Label Engineering

Offline label extraction pipeline for the [RSNA Knee Abnormality Detection 2026](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) competition. Converts multilingual radiology reports into graded pseudo-labels for 12 binary targets, then ensembles and builds leakage-proof CV folds.

## Targets

ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture

## Setup

```powershell
pip install pandas pyarrow scikit-learn scipy tqdm
pip install openai anthropic   # only for LLM extraction
```

## 1. Rule-based extraction (fast, no API cost)

```powershell
cd rsna-knee
python -m labels.rule_extractor --input path\to\train.csv --output labels_rules.parquet --validate
python -m labels.rule_extractor --self-test
```

## 2. LLM extraction (~$10–30 for 4,407 reports)

Set environment variables:

```powershell
$env:LLM_PROVIDER = "openai"          # or "anthropic"
$env:OPENAI_API_KEY = "sk-..."
# $env:ANTHROPIC_API_KEY = "sk-ant-..."
```

Run:

```powershell
python -m labels.llm_extractor --input path\to\train.csv --output labels_llm.parquet --batch-size 30 --validate
```

Options: `--provider`, `--model`, `--limit N` (debug subset), `--batch-size 20-50`.

## 3. Ensemble + folds

Rank-averages LLM and rule scores, assigns `gold_weight=8.0` to the 58 annotated studies, and builds 5-fold GroupKFold splits by `report_hash`:

```powershell
python -m labels.ensemble `
  --llm labels_llm.parquet `
  --rules labels_rules.parquet `
  --train path\to\train.csv `
  --output-labels labels_ensemble.parquet `
  --output-folds folds.parquet
```

## Output schema

Each label file contains per-target columns:

| Column pattern | Description |
|---|---|
| `score_<Target>` | Graded score in [0, 1] |
| `conf_<Target>` | Extraction confidence in [0, 1] |
| `mentioned_<Target>` | Whether the finding was explicitly discussed |

`labels_ensemble.parquet` also includes `gold_weight`.  
`folds.parquet` contains `StudyInstanceUID`, `fold`, `report_hash`, `language`.

## Python API

```python
from labels import extract_report, batch_extract, extract_reports, run_ensemble

# Single report (rules)
labels = extract_report("Complete tear of the ACL.")

# Batch (rules)
import pandas as pd
df = pd.read_csv("train.csv")
rules_df = batch_extract(df)

# Batch (LLM) — requires API keys
llm_df = extract_reports(df, provider="openai", batch_size=30)

# Ensemble
from pathlib import Path
run_ensemble(
    Path("labels_llm.parquet"),
    Path("labels_rules.parquet"),
    Path("train.csv"),
    Path("labels_ensemble.parquet"),
    Path("folds.parquet"),
)
```

## Validation

Both extractors support `--validate`, which computes per-target AUC against the ~58 gold-labeled studies in `train.csv`. This is a **sanity gauge only** — do not tune hyperparameters on it.

## Design notes

- **Graded scores**, not thresholds — the competition metric is macro-averaged AUC (rank-based).
- **Silence ≠ negative** — unmentioned findings get score 0.0 with low confidence.
- **Leakage-proof folds** — studies sharing identical report text (by SHA-1 hash) stay in the same fold.
- **Multilingual** — rule extractor covers English, Spanish, French, Dutch, German, Turkish, Croatian/Serbian, Greek, and Bulgarian/Russian.
