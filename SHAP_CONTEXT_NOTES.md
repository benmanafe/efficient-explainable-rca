# SHAP & Feature Importance — Context Notes

## Purpose
Reference notes on how SHAP values, feature importances, and the feature count work in the
Evidence Graph RCA pipeline. Intended as context for further analysis or paper writing.

---

## 1. Feature Count: Where 239 Comes From

| Quantity | Value |
|----------|:-----:|
| `training_dataset.csv` total columns | 470 |
| Metadata columns (incident_id, cloudbed, node_id, is_root_cause, root_cause_reason) | 5 |
| **Feature columns in dataset** | **465** (462 numeric + 3 categorical) |
| Features with zero RF importance (dropped) | 226 |
| **Features in final trained model** | **239** |

- The dataset was built 2026-07-27 10:35 AM; the model was trained 10:58 AM on the same dataset.
- During training with `--drop-zero-importance`, the initial Random Forest assigned **exactly `0.0`**
  importance to 226 features (never selected in any tree split).
- `_filter_to_kept_features()` dropped them, the pipeline was rebuilt, and the model retrained on the
  remaining **239 features**.
- Verification: all 239 model features are a subset of the 465 dataset features; exactly 226 dataset
  features are unused by the model.
- Dropped features come in whole-KPI groups (e.g., all 7 variants of
  `container_cpu_load_average_10s`: mean/std/trend/changepoint/spectral_entropy/autocorr_lag1/peak_to_mean).
- At inference, the `ColumnTransformer` selects only its expected 239 columns, silently ignoring the
  other 226. SHAP and `feature_importance.csv` reflect the final 239-feature model.

**File references**
- Dataset: `output/datasets/training_dataset.csv`
- Model: `output/models/evidence_ranker.joblib`
- Pipeline: `output/models/feature_scaler.joblib`
- Feature list: `output/models/feature_importance.csv` (239 rows)

---

## 2. SHAP Value Space and Range

The `TreeExplainer` was created with `model_output="raw"`. For this sklearn Random Forest classifier,
the SHAP values are in **probability space**, verified by the identity:

```
sum(SHAP over features) = predicted_probability − base_value
```

| Property | Value |
|----------|-------|
| `expected_value` (base, class 1) | **0.4923** |
| SHAP array shape | `(1000, 239, 2)` → positive-class slice used |
| Raw SHAP value range (practical) | ~[−0.5, +0.5] |
| Signed sum (all 239 features, averaged) | **−0.4657** |
| Absolute sum (all 239 features) | **+0.5241** |
| Top-1 `mean|SHAP|` | **0.0130** |
| Top-20 `mean|SHAP|` sum | **0.1747** |
| Mean of all 239 `mean|SHAP|` | **0.002193** |

### Why values are small
1. **Probability space, not log-odds** — values are bounded probability deltas.
2. **Signal spread across 239 features** — per-sample shift (~0.48) ÷ 239 ≈ 0.002 per feature.
3. **Class imbalance dilution** — only 11 of 1,000 sampled nodes are positive; `mean|SHAP|` averages
   over the 989 negatives, dragging values down.
4. **Correlated features share importance** — many features are variants of the same KPI, so no single
   feature dominates.

### The 0.4923 base value
- Inflated by `class_weight="balanced"` (trees calibrated to a ~50/50 prior).
- The real dataset is ~1.2–2.7% positive, so `mean(prediction) = 0.0267`.
- Hence the signed total = `0.0267 − 0.4923 = −0.4657`.
- This negative total is a **calibration artifact** of balanced weighting, not a bug.

---

## 3. The Global SHAP Plot (`output/figures/evaluation/shap_summary.png`)

- Computed in `plot_shap_summary()` (`src/visualization/ranking_viz.py`).
- Formula: `mean_shap = np.mean(np.abs(shap_values), axis=0)` → **absolute** values, so all bars ≥ 0.
- Displays the **top 20** features (`max_display=20`) out of 239.
- It is a **global** aggregate over 1,000 sampled nodes (first 1,000 rows of `X_t`), not per-incident.
- Top-20 values do **not** sum to 0.5 (they sum to 0.1747) — they are a subset + absolute transform.
- Only the full 239-feature absolute sum (~0.524) lands near 0.5, coincidentally.

### Local vs Global SHAP
| View | Scope | Where used |
|------|-------|-----------|
| **Local** (per-node) | One incident's suspect nodes | `Evidence:` lines in LLM context; evidence-graph figures |
| **Global** (`mean|SHAP|`) | All sampled nodes across all incidents | `shap_summary.png` bar chart |

Local values **differ per incident**; the global plot is **one fixed ranking**.

---

## 4. Signed vs Absolute Totals — Meaning

| Total | Value | Meaning |
|-------|:-----:|---------|
| **Signed** (pos + neg cancel) | **−0.4657** | Average net shift from base to real predictions; equals `mean(pred) − base` |
| **Absolute** (no cancellation) | **+0.5241** | Total variation; average per-sample magnitude of all feature contributions |

- The **0.5 bound** applies per-sample to the *signed* sum (`pred − base`), not to the plot's column of
  absolute means.
- Per-sample signed sums range from ≈ **−0.49** (confident negatives) to ≈ **+0.33** (a positive node
  at prob 0.8246).

---

## 5. Top Global Features (by `mean|SHAP|`)

1. `container_memory_rss_spectral_entropy` — 0.0130
2. `container_cpu_system_seconds_autocorr_lag1` — 0.0122
3. `container_memory_failures.container.pgfault_std` — 0.0105
4. `container_cpu_usage_seconds_std` — 0.0101
5. `container_memory_usage_MB_trend` — 0.0099

Note: the advanced temporal features (spectral entropy, autocorrelation lag-1, changepoint,
peak-to-mean) rank among the top discriminators, validating their inclusion.

---

## 6. Optional Interpretability Improvements (not applied)

| Option | Effect |
|--------|--------|
| Plot SHAP in log-odds space | Larger, unbounded values |
| Compute `mean|SHAP|` over positive samples only | Larger values, noisier (only ~34 positives) |
| Normalize to relative importance (share of total) | Values sum to 1, more readable |
| Use `shap.summary_plot` (built-in) | Shows direction via color (feature value) |

**Recommendation for the paper:** keep the current probability-space plot but add a sentence noting
values are probability-space and averaged over a 2%-positive dataset, so absolute magnitudes are small
while relative ordering is meaningful.

---

## 7. Key Files

| File | Role |
|------|------|
| `src/visualization/ranking_viz.py` | `plot_shap_summary()` and `plot_shap_waterfall()` |
| `scripts/evaluate_model.py` | Extracts SHAP values and generates the summary plot |
| `src/ranking/train.py` | Saves `shap_explainer.joblib`; feature selection logic |
| `src/ranking/ranker.py` | `explain_predictions()` → per-node SHAP for LLM context |
| `output/models/feature_importance.csv` | 239 features sorted by importance |
| `output/figures/evaluation/shap_summary.png` | Global SHAP bar chart |
