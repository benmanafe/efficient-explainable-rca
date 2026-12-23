# Explainable-RCA

Thesis project (BINUS): explainable root-cause analysis (RCA) for microservice incidents on the
[OpenRCA](https://github.com/microsoft/OpenRCA) Market dataset (`cloudbed-1`, `cloudbed-2`,
2022-03-20/21).

The pipeline turns raw logs, metrics and traces into a per-incident evidence graph, ranks candidate
root-cause components with a Random Forest, and asks an LLM to name and explain the root cause from
the ranked evidence (optionally with SHAP feature attributions). Five LLM input configurations are
compared, from raw telemetry up to ranked evidence with SHAP.

## Pipeline

```
raw telemetry -> evidence graph -> node features -> Random Forest ranker (+ SHAP)
                                                          |
                                         ranked evidence context -> LLM -> root cause + explanation
```

| Experiment | LLM input |
|---|---|
| Exp1 | Raw telemetry |
| Exp2 | Evidence graph (8K context) |
| Exp3 | Evidence graph (4K context), no ranking |
| Exp4 | Ranked evidence, no SHAP |
| Exp5 | Ranked evidence + SHAP |

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Core library: `data`, `graph`, `ranking`, `llm`, `experiments`, `visualization`, `utils` |
| `scripts/` | Stage entry points (build dataset, train, evaluate, stats, single-incident inference) |
| `experiments/run_experiments.py` | Exp1-5 runner |
| `cross_infra/` | Out-of-sample two-fold cross-infrastructure evaluation and step 2 prompt/context variants |
| `tests/` | pytest suite with small fixtures |
| `output/results/`, `output/cross_infra/` | Result tables, statistical tests and `REPORT.md` |
| `config.yaml` | Paths, preprocessing, ranker and LLM settings |
| `DATASET_ANALYSIS.md`, `SHAP_CONTEXT_NOTES.md`, `RUN_GUIDE.md` | Dataset notes, SHAP context notes, detailed run guide |

Large generated artifacts (training dataset, models, figures, LLM context dumps) are not committed;
regenerate them with the commands below.

## Setup

Python 3.12.

```
pip install -r requirements.txt
```

1. Download the OpenRCA Market dataset and set `paths.dataset_root` in `config.yaml`.
2. Choose an LLM backend in `config.yaml`:
   - Google AI Studio: set the `GOOGLE_API_KEY` environment variable, or
   - a local Ollama server (`http://localhost:11434/v1`), by passing `--ollama` to the runner.

## Usage

Run all commands from the repository root.

```
python -m scripts.build_dataset
python -m scripts.train_model --model-type random_forest --tune --drop-zero-importance
python -m experiments.run_experiments --ollama --tag <tag>
python -m scripts.run_stats --tag <tag>
python -m scripts.infer_incident --incident cloudbed-1_2022-03-20_0900 --llm --shap --viz
```

For the out-of-sample evaluation (Fold A: train on cloudbed-1, rank cloudbed-2; Fold B: the
reverse):

```
python -m cross_infra.run_cross_infra
```

This writes `output/cross_infra/REPORT.md`. `scripts/evaluate_model.py` scores on training
incidents (in-sample), so do not report its numbers as held-out results. See
[RUN_GUIDE.md](RUN_GUIDE.md) for all flags and for the mapping between file stems in
`output/results/` and the experiment numbers above.

## Tests

```
python -m pytest -q
```

The full suite takes about 4 minutes.

## Results

Summary of the latest runs (74 incidents, local `llama3.1:8b-instruct-q4_K_M` via Ollama). Full
tables are in [`output/results/summary.csv`](output/results/summary.csv),
[`output/cross_infra/REPORT.md`](output/cross_infra/REPORT.md) (Exp1-5, out-of-sample two-fold
evaluation) and [`output/cross_infra/step2/REPORT2.md`](output/cross_infra/step2/REPORT2.md)
(R1-R3 candidate-constrained variants).

| Experiment | Configuration | Accuracy | Cloudbed-1 | Cloudbed-2 | Valid | Mean tokens | Mean latency (ms) |
|---|---|---|---|---|---|---|---|
| Exp1 | Raw telemetry | 0.1081 | 0.1143 | 0.1026 | 0.9595 | 472.0 | 3344.2 |
| Exp2 | Evidence graph, 8K | 0.1081 | 0.1143 | 0.1026 | 1.0000 | 491.9 | 3554.9 |
| Exp3 | Evidence graph, 4K, no ranking | 0.1081 | 0.1143 | 0.1026 | 1.0000 | 491.9 | 3574.9 |
| Exp4 | Ranked evidence, no SHAP | 0.1081 | 0.0286 | 0.1795 | 0.7162 | 3986.9 | 29516.5 |
| Exp5 | Ranked evidence + SHAP | 0.0811 | 0.0000 | 0.1538 | 0.7703 | 3987.2 | 29495.9 |
| R1 | Candidate-constrained + positive SHAP (guarded) | 0.4595 | 0.4286 | 0.4872 | 1.0000 | 4748.3 | 25520.2 |
| R2 | Candidate-constrained + positive SHAP (anchored) | 0.4459 | 0.4286 | 0.4615 | 1.0000 | 4319.7 | 20510.8 |
| R3 | Candidate-constrained, no SHAP (anchored) | 0.4595 | 0.4286 | 0.4872 | 1.0000 | 4470.6 | 23096.2 |

Ranking results (latest two-fold out-of-sample, pooled over 74 incidents): Top-1 33/74 (44.59%),
Top-3 39/74 (52.70%), Top-5 42/74 (56.76%), MRR 0.3673, ROC-AUC 0.8619; see
[`output/cross_infra/ranking_metrics.csv`](output/cross_infra/ranking_metrics.csv).

## Data

The OpenRCA dataset is not included. See `DATASET_ANALYSIS.md` for its structure and how it is used
here.
