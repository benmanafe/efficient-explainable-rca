# RUN_GUIDE.md

How to run the pipeline. Run all commands from the project root.

## Prerequisites

- Python 3.12 with: polars, pandas, numpy, scikit-learn, networkx, joblib, pyyaml,
  matplotlib, shap, scipy, openai, sentence-transformers, pytest.
- OpenRCA Market dataset at `D:/BINUS/Thesis/OpenRCA` (see `paths.dataset_root` in `config.yaml`).
- LLM backend (see `llm:` in `config.yaml`): Google AI Studio (`GOOGLE_API_KEY`, Gemma) or a
  local Ollama server at `http://localhost:11434/v1` (`--ollama`).

## Pipeline

| Stage | Command | Output |
|---|---|---|
| 1. Build node-level dataset | `python -m scripts.build_dataset` | `output/datasets/training_dataset.csv` |
| 2. Train Random Forest ranker | `python -m scripts.train_model --model-type random_forest --tune --drop-zero-importance` | `output/models/` |
| 3. Evaluate ranker (see warning) | `python -m scripts.evaluate_model` | `output/results/evaluation_metrics.csv` |
| 4. Run LLM experiments Exp1-5 | `python -m experiments.run_experiments --ollama --tag <tag>` | `output/results/per_incident_<tag>_*.csv` |
| 5. Statistical tests | `python -m scripts.run_stats --tag <tag>` | `output/results/statistical_tests*.csv` |
| 6. Single incident demo | `python -m scripts.infer_incident --incident cloudbed-1_2022-03-20_0900 --llm --shap --viz` | console / `output/figures/` |

Useful flags: `--incidents N` (limit for smoke tests), `--skip-dataset`, `--skip-training`,
`--run-experiments exp1 exp2 ... | all`.

### Warning: stage 3 is in-sample

`scripts/evaluate_model.py` scores the model on every incident in the dataset, including the
cloudbed it was trained on. Do not report its numbers as held-out results. Use stage 7.

## Out-of-sample (valid) evaluation

| Stage | Command | Output |
|---|---|---|
| 7. Two-fold cross-infrastructure ranking + LLM rerun + report | `python -m cross_infra.run_cross_infra` | `output/cross_infra/REPORT.md` |

Flags: `--skip-ranking`, `--skip-llm`, `--skip-report`, `--optional-seeds 42 43 44`, `--no-resume`.

Fold A trains on cloudbed-1 and ranks cloudbed-2. Fold B trains on cloudbed-2 and ranks cloudbed-1.

## Step 2 (candidate-constrained LLM variants R1/R2/R3)

```
python -m cross_infra.step2.build_contexts
python -m cross_infra.step2.run_llm --config all
python -m cross_infra.step2.analyze
```

Outputs go to `output/cross_infra/step2/` (`PLAN.md` records the protocol).

## Experiment numbering

The file stems in `output/results/` do not match the manuscript order.

| Manuscript / cross_infra name | File stem |
|---|---|
| Exp1 raw telemetry | `exp1_raw_telemetry_llm` |
| Exp2 graph, 8K | `exp2_evidence_graph_llm` |
| Exp3 graph, 4K, no ranking | `exp4_graph_no_rank_4k` |
| Exp4 ranked, no SHAP | `exp5_ranked_no_shap` |
| Exp5 ranked + SHAP | `exp3_ranked_evidence_llm` |

## Tests

```
python -m pytest -q
```

On Windows, if tests fail with `PermissionError` on the pytest temp folder, add
`--basetemp=<writable dir>`. The full suite takes about 4 minutes.

## Layout

- `src/` core library (data, graph, ranking, llm, experiments, visualization, utils)
- `scripts/` stage entry points
- `experiments/run_experiments.py` Exp1-5 runner
- `cross_infra/` out-of-sample evaluation and step 2 variants
- `output/` datasets, models, results, figures (generated)
- `_archive/` retired docs, diagrams and backups
