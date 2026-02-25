# Multi-Agent LLM Pipeline for Automatic Survey Inference

This project predicts survey response distributions and supporting document IDs from a corpus of Reddit-style documents.

The pipeline combines:
- sparse retrieval (Whoosh BM25),
- optional dense retrieval (FAISS over precomputed embeddings),
- multi-agent LLM steps (query planning, reranking, stance classification, calibration),
- CSV generation for submission/evaluation.

## What the pipeline does

For each question, the system:
1. Generates search queries.
2. Retrieves candidate documents (sparse + optional dense hybrid).
3. Reranks retrieved documents.
4. Classifies document stance against survey options.
5. Calibrates final option probabilities.
6. Produces support document IDs.

Output is written as a CSV with header:

```csv
question,distribution,supports
```

- `distribution`: JSON object mapping exact option strings to probabilities.
- `supports`: JSON array of document IDs.

## Project structure

```text
.
├── artifacts/
│   ├── prediction_csv/
│   └── score_screenshots/
├── data/
│   ├── dev/
│   ├── mini_documents.jsonl
│   ├── ir_probe_set_15.jsonl
│   └── classifier_probe_set_15.jsonl
├── index/
│   └── build.py
├── mas_survey/
│   ├── agents.py
│   └── run.py
├── config.yaml
├── eval_local.py
├── run_intrinsic_eval.py
└── requirements.txt
```

## Requirements

- Python 3.9+ (recommended: 3.9)
- CPU-only environment
- Optional Together API key for LLM-backed stages

Install dependencies:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Main configuration file: `config.yaml`

Important fields:
- `data.documents_path`: path to corpus JSONL.
- `data.questions_path`: one or more question JSON files.
- `data.embeddings_path`: NPZ file with `ids` and `embeddings` arrays (optional for dense retrieval).
- `index.output_dir`: where index artifacts are written.
- `run.output_csv`: submission output path.
- `run.llm_model`, `run.embedding_model`: models used in runtime.

### Important note about default `questions_path`

Current `config.yaml` includes:
- `./data/dev/mini_dev.json` (exists)
- `./data/test/test.json` (not in this repo)

Either create `data/test/test.json` or remove that entry before running.

## Quick start (mini dataset)

### 1) Build retrieval artifacts

```bash
python -m index.build --config config.yaml --api_key dummy_api
```

This creates sparse index artifacts in `artifacts/index/` and dense artifacts only if `data.embeddings_path` exists.

### 2) Run the pipeline

```bash
python -m mas_survey.run --config config.yaml --api_key <YOUR_TOGETHER_API_KEY>
```

If no API key is provided, some components fall back to non-LLM behavior.

### 3) Check output

Default output:
- `artifacts/submission_js.csv`

## Evaluation

### Local extrinsic evaluation

```bash
python eval_local.py --submission artifacts/submission_js.csv --ground data/dev/dev.json
```

This computes distribution and support metrics (including S_0.3 and MAP@100 style reporting).

### Intrinsic evaluation (IR + classifier variants)

```bash
python run_intrinsic_eval.py --config config.yaml --api_key <YOUR_TOGETHER_API_KEY>
```

Optional probe-set arguments:

```bash
python run_intrinsic_eval.py \
  --config config.yaml \
  --api_key <YOUR_TOGETHER_API_KEY> \
  --ir_probe_set data/ir_probe_set_15.jsonl \
  --classifier_probe_set data/classifier_probe_set_15.jsonl
```

## Input/Output data formats

### Documents (`*.jsonl`)

Each line is a JSON object with at least:
- `id` (required)

Useful text fields used by indexing/retrieval:
- `title`
- `description`
- `post_content`
- `content`

### Questions (`*.json`)

A JSON object keyed by full question string, where each value contains:
- `distribution` object with option labels as keys
- optional `supports` list

### Submission CSV requirements

- Exact header: `question,distribution,supports`
- `distribution` probabilities should be non-negative and sum to ~1.0
- `supports` should be document IDs

## Reproducibility notes

- `seed` is set in `config.yaml`.
- Retrieval and LLM outputs may still vary across runs depending on model behavior and external API responses.

## Troubleshooting

- `No questions loaded`: verify `data.questions_path` entries exist.
- `Failed to open Whoosh index`: run build step first (`python -m index.build ...`).
- Dense index not found: ensure `data.embeddings_path` points to a valid NPZ, or run sparse-only.
- Together API errors: verify API key and model names.

## Notes

- This repo includes mini/dev data and experiment artifacts.
- Large full-competition datasets should be kept out of git.
