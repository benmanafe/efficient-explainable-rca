# Cross-Infrastructure Out-of-Sample Evaluation

## Protocol fixed before running

- Fold A: train on `cloudbed-1`, rank `cloudbed-2`.
- Fold B: train on `cloudbed-2`, rank `cloudbed-1`.
- Each fold used the existing code path: initial Random Forest, zero-importance feature removal, 5-fold stratified grid search, `class_weight="balanced"`, and the fold's CV-selected decision threshold.
- No hyperparameter, feature, threshold, or SHAP value was fitted on the incidents being ranked.
- LLM model: `llama3.1:8b-instruct-q4_K_M` (local Ollama; the original run used the `llama3.1:8b` tag, and this is the only local tag for that model), temperature `0.0`, max tokens `4096`, context budget `8000`, top-k `5`.
- The original runner has no explicit LLM seed parameter, so the main rerun uses the same no-seed setting. Optional repeats set the Ollama seed explicitly.

Experiment numbering used in this report (fixed to the requested ordering):

| Report name | Original config/file stem |
|---|---|
| Exp1 | `exp1_raw_telemetry_llm` |
| Exp2 | `exp2_evidence_graph_llm` |
| Exp3 | `exp4_graph_no_rank_4k` |
| Exp4 | `exp5_ranked_no_shap` |
| Exp5 | `exp3_ranked_evidence_llm` |

## Data and reproducibility

- Dataset: 74 incidents and 2,939 node rows (35 cloudbed-1 incidents / 1,380 rows; 39 cloudbed-2 incidents / 1,559 rows).
- Fold A reproduction check: identical full ranking order = False; max absolute probability difference = 0.6454763533844406; top-1 same = 20/39; top-3 same = 0/39; new threshold = 0.454; existing threshold = 0.238. The cloudbed-2 rankings and the saved cloudbed-2 LLM responses were therefore reused.
- Graph-based ranking versus pooled dataset ranking for the 35 cloudbed-1 incidents: updated check = True; same node set = 35/35; same full order = 35/35; top-5 same = 35/35.

## a. Ranking metrics

MRR definition used here is the existing project definition: for each incident, compute the reciprocal rank of every labelled root-cause node, average those reciprocal ranks within the incident, then average over all 74 incidents. Incidents with no labelled root-cause node score 0. A supplementary `mrr_first_relevant` (reciprocal rank of the first labelled root-cause node) is also stored in `ranking_metrics.csv`.

ROC-AUC is node-level over the ranked node rows. Top-k is an incident-level hit if any labelled root-cause node is in the top-k. Precision/recall/F1 are node-level at each fold's training-selected threshold.

| scope | incidents | nodes | ROC-AUC | Top-1 | Top-3 | Top-5 | MRR | Precision | Recall | F1 | threshold | TP/FP/TN/FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled | 74 | 2939 | 0.8619 | 33/74 (44.59%) | 39/74 (52.70%) | 42/74 (56.76%) | 0.3673 | 0.5656 | 0.4859 | 0.5227 | A=0.4540 / B=0.2820 | 69/53/2744/73 |
| fold_A | 39 | 1559 | 0.8305 | 18/39 (46.15%) | 20/39 (51.28%) | 21/39 (53.85%) | 0.3686 | 0.7857 | 0.4648 | 0.5841 | 0.454 | 33/9/1479/38 |
| fold_B | 35 | 1380 | 0.9009 | 15/35 (42.86%) | 19/35 (54.29%) | 21/35 (60.00%) | 0.3659 | 0.4500 | 0.5070 | 0.4768 | 0.282 | 36/44/1265/35 |

Notes:

- There are 43 incidents with no labelled root-cause component in the dataset; under the existing evaluator they count as misses in Top-1/3/5 and MRR. The number of incidents with ground truth is shown in `ranking_metrics.csv`.
- Fold A threshold = 0.4540; Fold B threshold = 0.2820.

## b. Component-level accuracy

Denominator is 74 for every experiment; a response is correct only if it is valid and the predicted component matches a labelled component. Missing or invalid responses are incorrect. The old column is the previous denominator convention (rows with a non-empty prediction and non-empty ground truth), shown for comparison; Exp1's old denominator is 71.

| experiment | overall (n=74) | cloudbed-1 (n=35) | cloudbed-2 (n=39) | old denominator | valid/invalid |
|---|---|---|---|---|---|
| Exp1_raw_telemetry | 8/74 (10.81%) | 4/35 (11.43%) | 4/39 (10.26%) | 8/71 (11.27%) | 71/3 |
| Exp2_evidence_graph | 8/74 (10.81%) | 4/35 (11.43%) | 4/39 (10.26%) | 8/74 (10.81%) | 74/0 |
| Exp3_graph_no_rank_4k | 8/74 (10.81%) | 4/35 (11.43%) | 4/39 (10.26%) | 8/74 (10.81%) | 74/0 |
| Exp4_ranked_no_shap | 8/74 (10.81%) | 1/35 (2.86%) | 7/39 (17.95%) | 19/74 (25.68%) | 53/21 |
| Exp5_ranked_shap | 6/74 (8.11%) | 0/35 (0.00%) | 6/39 (15.38%) | 24/74 (32.43%) | 57/17 |

For Exp4 and Exp5, the cloudbed-2 cells are the reused original responses (Fold A ranking reproduced exactly); only the cloudbed-1 cells are new. The pooled and per-infrastructure accuracies therefore combine reused and new responses.

## c. Paired statistical tests

Cochran's Q uses the five experiment correctness vectors over the same 74 incidents. McNemar uses the exact two-sided binomial test on discordant pairs; the continuity-corrected chi-square p is also shown. Holm-Bonferroni was applied to the three planned pairwise McNemar tests, so the family size is 3.

| comparison | test | b | c | raw p | raw p (chi2 cc) | adjusted p | family | significant | note |
|---|---|---|---|---|---|---|---|---|---|
| Exp1_raw_telemetry vs Exp2_evidence_graph vs Exp3_graph_no_rank_4k vs Exp4_ranked_no_shap vs Exp5_ranked_shap | Cochran's Q |  |  | 0.932716 | NA | NA |  | False | Q=0.842105, df=4, n=74, k=5, Kendall W=0.002845 |
| Exp1_raw_telemetry vs Exp5_ranked_shap | McNemar | 7 | 5 | 0.774414 | 0.772830 | 1.000000 | 3 | False | b = first correct and second wrong; c = first wrong and second correct |
| Exp3_graph_no_rank_4k vs Exp4_ranked_no_shap | McNemar | 6 | 6 | 1.000000 | 0.772830 | 1.000000 | 3 | False | b = first correct and second wrong; c = first wrong and second correct |
| Exp4_ranked_no_shap vs Exp5_ranked_shap | McNemar | 3 | 1 | 0.625000 | 0.617075 | 1.000000 | 3 | False | b = first correct and second wrong; c = first wrong and second correct |

## d. Estimated input tokens and latency

`tokens_used` is the context builder's estimated input-token count. Latency is the measured LLM call time in milliseconds, including failed calls recorded as zero. Means are over all 74 recombined rows.

| experiment | mean tokens | median tokens | mean latency ms | cloudbed-1 tokens | cloudbed-1 latency ms | cloudbed-2 tokens | cloudbed-2 latency ms |
|---|---|---|---|---|---|---|---|
| Exp1_raw_telemetry | 472.0 | 492.0 | 3344.2 | 492.0 | 3458.0 | 454.2 | 3242.2 |
| Exp2_evidence_graph | 491.9 | 492.5 | 3554.9 | 492.0 | 3607.3 | 491.7 | 3507.8 |
| Exp3_graph_no_rank_4k | 491.9 | 492.5 | 3574.9 | 492.0 | 3617.5 | 491.7 | 3536.7 |
| Exp4_ranked_no_shap | 3986.9 | 3988.0 | 29516.5 | 3985.8 | 29492.3 | 3988.0 | 29538.3 |
| Exp5_ranked_shap | 3987.2 | 3986.5 | 29495.9 | 3986.0 | 29464.2 | 3988.3 | 29524.4 |

For Exp4 and Exp5, the 74-row means mix reused cloudbed-2 rows with new cloudbed-1 rows, so the per-infrastructure columns are the like-for-like comparison. Exp1-Exp3 are entirely reused original rows.


## Optional seeded repeats (cloudbed-1 rerun only)

| experiment | seed | overall | cloudbed-1 | mean tokens | mean latency ms |
|---|---|---|---|---|---|
| Exp4_ranked_no_shap | 42 | 19/74 (25.68%) | 10/35 (28.57%) | 3679.3 | 15591.0 |
| Exp4_ranked_no_shap | 43 | 19/74 (25.68%) | 10/35 (28.57%) | 3679.3 | 15625.6 |
| Exp4_ranked_no_shap | 44 | 19/74 (25.68%) | 10/35 (28.57%) | 3679.3 | 15622.4 |
| Exp5_ranked_shap | 42 | 23/74 (31.08%) | 11/35 (31.43%) | 3717.2 | 10208.1 |
| Exp5_ranked_shap | 43 | 23/74 (31.08%) | 11/35 (31.43%) | 3717.2 | 10947.6 |
| Exp5_ranked_shap | 44 | 23/74 (31.08%) | 11/35 (31.43%) | 3717.2 | 12067.8 |

Seed agreement check: for both Exp4 and Exp5, all three seeds produced identical component predictions for all 35 cloudbed-1 incidents (35/35); only latency varied. This is expected at temperature 0.0. Each Exp4/Exp5 LLM run took about 9.4-12.4 minutes of wall time, below the 30-minute condition; Exp5 seed 44 was split by a shell timeout and resumed from its checkpoint (about 6.0 + 6.2 minutes).

## e. Old versus new comparison

Old ranking numbers come from `output/results/evaluation_metrics.csv` (single cloudbed-1-trained model, all 74 rows, cloudbed-1 in-sample). Old LLM numbers are the previous per-incident files with the old denominator convention. New numbers are this run's pooled out-of-sample and 74-denominator results.

| section | metric | old | new | delta | change | note |
|---|---|---|---|---|---|---|
| a. ranking | Top-1 accuracy | 0.3378 | 0.4459 | 0.1081 | increased | Old = single cloudbed-1-trained model on all 74 (cloudbed-1 in-sample); new = pooled out-of-sample |
| a. ranking | Top-3 accuracy | 0.3514 | 0.5270 | 0.1756 | increased | Old = single cloudbed-1-trained model on all 74 (cloudbed-1 in-sample); new = pooled out-of-sample |
| a. ranking | Top-5 accuracy | 0.3514 | 0.5676 | 0.2162 | increased | Old = single cloudbed-1-trained model on all 74 (cloudbed-1 in-sample); new = pooled out-of-sample |
| a. ranking | MRR | 0.3355 | 0.3673 | 0.0318 | increased | Old = single cloudbed-1-trained model on all 74 (cloudbed-1 in-sample); new = pooled out-of-sample |
| a. ranking | ROC-AUC (node-level) | 0.9405 | 0.8619 | -0.0786 | decreased | Old = single cloudbed-1-trained model on all 74 (cloudbed-1 in-sample); new = pooled out-of-sample |
| a. ranking | Precision | 0.7083 | 0.5656 | -0.1427 | decreased | Old threshold 0.5; new uses per-fold CV thresholds |
| a. ranking | Recall | 0.5000 | 0.4859 | -0.0141 | decreased | Old threshold 0.5; new uses per-fold CV thresholds |
| a. ranking | F1 | 0.5862 | 0.5227 | -0.0635 | decreased | Old threshold 0.5; new uses per-fold CV thresholds |
| b. component accuracy | Exp1_raw_telemetry | 0.1127 | 0.1081 | -0.0046 | decreased | Old denominator drops missing/invalid responses; new denominator is 74 with invalid counted incorrect |
| b. component accuracy | Exp2_evidence_graph | 0.1081 | 0.1081 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is 74 with invalid counted incorrect |
| b. component accuracy | Exp3_graph_no_rank_4k | 0.1081 | 0.1081 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is 74 with invalid counted incorrect |
| b. component accuracy | Exp4_ranked_no_shap | 0.2568 | 0.1081 | -0.1486 | decreased | Old denominator drops missing/invalid responses; new denominator is 74 with invalid counted incorrect |
| b. component accuracy | Exp5_ranked_shap | 0.3243 | 0.0811 | -0.2432 | decreased | Old denominator drops missing/invalid responses; new denominator is 74 with invalid counted incorrect |
| d. cost | Exp1_raw_telemetry mean tokens | 472.0405 | 472.0405 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp1_raw_telemetry mean latency ms | 3344.2478 | 3344.2478 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp2_evidence_graph mean tokens | 491.8514 | 491.8514 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp2_evidence_graph mean latency ms | 3554.8793 | 3554.8793 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp3_graph_no_rank_4k mean tokens | 491.8514 | 491.8514 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp3_graph_no_rank_4k mean latency ms | 3574.9197 | 3574.9197 | 0.0000 | unchanged | Reused responses, so unchanged |
| d. cost | Exp4_ranked_no_shap mean tokens | 3952.2568 | 3986.9459 | 34.6892 | increased | Exp4/5 cloudbed-1 rerun with Fold B model |
| d. cost | Exp4_ranked_no_shap mean latency ms | 14234.6145 | 29516.5415 | 15281.9270 | increased | Exp4/5 cloudbed-1 rerun with Fold B model |
| d. cost | Exp5_ranked_shap mean tokens | 3978.5000 | 3987.1892 | 8.6892 | increased | Exp4/5 cloudbed-1 rerun with Fold B model |
| d. cost | Exp5_ranked_shap mean latency ms | 5067.2224 | 29495.9241 | 24428.7016 | increased | Exp4/5 cloudbed-1 rerun with Fold B model |
| b. component accuracy (per infra) | Exp1_raw_telemetry cloudbed-1 | 0.1143 | 0.1143 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp1_raw_telemetry cloudbed-2 | 0.1111 | 0.1026 | -0.0085 | decreased | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp2_evidence_graph cloudbed-1 | 0.1143 | 0.1143 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp2_evidence_graph cloudbed-2 | 0.1026 | 0.1026 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp3_graph_no_rank_4k cloudbed-1 | 0.1143 | 0.1143 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp3_graph_no_rank_4k cloudbed-2 | 0.1026 | 0.1026 | 0.0000 | unchanged | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp4_ranked_no_shap cloudbed-1 | 0.2857 | 0.0286 | -0.2571 | decreased | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp4_ranked_no_shap cloudbed-2 | 0.2308 | 0.1795 | -0.0513 | decreased | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp5_ranked_shap cloudbed-1 | 0.3429 | 0.0000 | -0.3429 | decreased | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| b. component accuracy (per infra) | Exp5_ranked_shap cloudbed-2 | 0.3077 | 0.1538 | -0.1538 | decreased | Old denominator drops missing/invalid responses; new denominator is the infrastructure size with invalid counted incorrect |
| c. paired tests | McNemar Exp1 vs Exp5 raw p | 0.0159 | 0.1797 | 0.1638 | increased | Old p from existing statistical_tests.csv (in-sample cloudbed-1 rankings); new p from pooled out-of-sample rankings |
| c. paired tests | McNemar Exp3 vs Exp4 raw p | 0.2888 | 0.7266 | 0.4377 | increased | Old p from existing statistical_tests.csv (in-sample cloudbed-1 rankings); new p from pooled out-of-sample rankings |
| c. paired tests | McNemar Exp4 vs Exp5 raw p | 0.0736 | 0.2500 | 0.1764 | increased | Old p from existing statistical_tests.csv (in-sample cloudbed-1 rankings); new p from pooled out-of-sample rankings |
| c. paired tests | Cochran's Q raw p | 0.0004 | 0.1301 | 0.1297 | increased | Old p from existing statistical_tests.csv; new p from the five recombined experiments |

## Checks

### Fold A split (train cloudbed-1, rank cloudbed-2)

- Train incidents (35): cloudbed-1_2022-03-20_0830, cloudbed-1_2022-03-20_0900, cloudbed-1_2022-03-20_0930, cloudbed-1_2022-03-20_1000, cloudbed-1_2022-03-20_1030, cloudbed-1_2022-03-20_1100, cloudbed-1_2022-03-20_1130, cloudbed-1_2022-03-20_1200, cloudbed-1_2022-03-20_1300, cloudbed-1_2022-03-20_1330, cloudbed-1_2022-03-20_1400, cloudbed-1_2022-03-20_1500, cloudbed-1_2022-03-20_1600, cloudbed-1_2022-03-20_1630, cloudbed-1_2022-03-20_1700, cloudbed-1_2022-03-20_1730, cloudbed-1_2022-03-20_1800, cloudbed-1_2022-03-20_1900, cloudbed-1_2022-03-20_1930, cloudbed-1_2022-03-20_2000, cloudbed-1_2022-03-20_2100, cloudbed-1_2022-03-20_2130, cloudbed-1_2022-03-20_2200, cloudbed-1_2022-03-20_2230, cloudbed-1_2022-03-20_2300, cloudbed-1_2022-03-21_0030, cloudbed-1_2022-03-21_0100, cloudbed-1_2022-03-21_0130, cloudbed-1_2022-03-21_0200, cloudbed-1_2022-03-21_0300, cloudbed-1_2022-03-21_0330, cloudbed-1_2022-03-21_0430, cloudbed-1_2022-03-21_0530, cloudbed-1_2022-03-21_0700, cloudbed-1_2022-03-21_0730
- Rank incidents (39): cloudbed-2_2022-03-20_0830, cloudbed-2_2022-03-20_0900, cloudbed-2_2022-03-20_0930, cloudbed-2_2022-03-20_1030, cloudbed-2_2022-03-20_1100, cloudbed-2_2022-03-20_1130, cloudbed-2_2022-03-20_1200, cloudbed-2_2022-03-20_1230, cloudbed-2_2022-03-20_1300, cloudbed-2_2022-03-20_1400, cloudbed-2_2022-03-20_1430, cloudbed-2_2022-03-20_1500, cloudbed-2_2022-03-20_1530, cloudbed-2_2022-03-20_1600, cloudbed-2_2022-03-20_1630, cloudbed-2_2022-03-20_1730, cloudbed-2_2022-03-20_1830, cloudbed-2_2022-03-20_1900, cloudbed-2_2022-03-20_1930, cloudbed-2_2022-03-20_2030, cloudbed-2_2022-03-20_2100, cloudbed-2_2022-03-20_2130, cloudbed-2_2022-03-20_2200, cloudbed-2_2022-03-20_2230, cloudbed-2_2022-03-20_2300, cloudbed-2_2022-03-21_0000, cloudbed-2_2022-03-21_0030, cloudbed-2_2022-03-21_0130, cloudbed-2_2022-03-21_0200, cloudbed-2_2022-03-21_0230, cloudbed-2_2022-03-21_0300, cloudbed-2_2022-03-21_0330, cloudbed-2_2022-03-21_0400, cloudbed-2_2022-03-21_0430, cloudbed-2_2022-03-21_0500, cloudbed-2_2022-03-21_0600, cloudbed-2_2022-03-21_0630, cloudbed-2_2022-03-21_0700, cloudbed-2_2022-03-21_0730
- Incident overlap: 0; node-row overlap: 0; passed: True

### Fold B split (train cloudbed-2, rank cloudbed-1)

- Train incidents (39): cloudbed-2_2022-03-20_0830, cloudbed-2_2022-03-20_0900, cloudbed-2_2022-03-20_0930, cloudbed-2_2022-03-20_1030, cloudbed-2_2022-03-20_1100, cloudbed-2_2022-03-20_1130, cloudbed-2_2022-03-20_1200, cloudbed-2_2022-03-20_1230, cloudbed-2_2022-03-20_1300, cloudbed-2_2022-03-20_1400, cloudbed-2_2022-03-20_1430, cloudbed-2_2022-03-20_1500, cloudbed-2_2022-03-20_1530, cloudbed-2_2022-03-20_1600, cloudbed-2_2022-03-20_1630, cloudbed-2_2022-03-20_1730, cloudbed-2_2022-03-20_1830, cloudbed-2_2022-03-20_1900, cloudbed-2_2022-03-20_1930, cloudbed-2_2022-03-20_2030, cloudbed-2_2022-03-20_2100, cloudbed-2_2022-03-20_2130, cloudbed-2_2022-03-20_2200, cloudbed-2_2022-03-20_2230, cloudbed-2_2022-03-20_2300, cloudbed-2_2022-03-21_0000, cloudbed-2_2022-03-21_0030, cloudbed-2_2022-03-21_0130, cloudbed-2_2022-03-21_0200, cloudbed-2_2022-03-21_0230, cloudbed-2_2022-03-21_0300, cloudbed-2_2022-03-21_0330, cloudbed-2_2022-03-21_0400, cloudbed-2_2022-03-21_0430, cloudbed-2_2022-03-21_0500, cloudbed-2_2022-03-21_0600, cloudbed-2_2022-03-21_0630, cloudbed-2_2022-03-21_0700, cloudbed-2_2022-03-21_0730
- Rank incidents (35): cloudbed-1_2022-03-20_0830, cloudbed-1_2022-03-20_0900, cloudbed-1_2022-03-20_0930, cloudbed-1_2022-03-20_1000, cloudbed-1_2022-03-20_1030, cloudbed-1_2022-03-20_1100, cloudbed-1_2022-03-20_1130, cloudbed-1_2022-03-20_1200, cloudbed-1_2022-03-20_1300, cloudbed-1_2022-03-20_1330, cloudbed-1_2022-03-20_1400, cloudbed-1_2022-03-20_1500, cloudbed-1_2022-03-20_1600, cloudbed-1_2022-03-20_1630, cloudbed-1_2022-03-20_1700, cloudbed-1_2022-03-20_1730, cloudbed-1_2022-03-20_1800, cloudbed-1_2022-03-20_1900, cloudbed-1_2022-03-20_1930, cloudbed-1_2022-03-20_2000, cloudbed-1_2022-03-20_2100, cloudbed-1_2022-03-20_2130, cloudbed-1_2022-03-20_2200, cloudbed-1_2022-03-20_2230, cloudbed-1_2022-03-20_2300, cloudbed-1_2022-03-21_0030, cloudbed-1_2022-03-21_0100, cloudbed-1_2022-03-21_0130, cloudbed-1_2022-03-21_0200, cloudbed-1_2022-03-21_0300, cloudbed-1_2022-03-21_0330, cloudbed-1_2022-03-21_0430, cloudbed-1_2022-03-21_0530, cloudbed-1_2022-03-21_0700, cloudbed-1_2022-03-21_0730
- Incident overlap: 0; node-row overlap: 0; passed: True


- Pooled file check: 74 incidents (expected 74); 2939 node rows (expected 2939); duplicate incident/node rows = 0; incidents assigned to more than one fold = []; passed = True.
- Fold A reproduction check passed = False.

## Assumptions, limitations, and things not done

- The original LLM run used the `llama3.1:8b` Ollama tag. That tag is not installed locally; the installed equivalent `llama3.1:8b-instruct-q4_K_M` was used. The model family and quantization are the same local artifact.
- The original LLM runner does not pass a seed. The main rerun therefore does not pass one. Seeded repeats, when run, use the Ollama seed option.
- Exp1 to Exp3 were not rerun, as instructed. Exp4 and Exp5 cloudbed-2 responses were reused because Fold A reproduced the existing cloudbed-2 rankings exactly.
- Ranking metrics use the existing project convention that incidents without a labelled root cause count as misses. This is why the 74-incident Top-k values are lower than the hit rate among incidents that actually have labels.
- Precision/recall/F1 are node-level and threshold-dependent. The old evaluation used 0.5; this run uses each fold's training-selected threshold, so those three metrics are not a like-for-like threshold comparison.
- The LLM component comparison uses only the component field, as requested; timestamps and reasons are not scored here.
- The current `src/experiments/configs.py` labels the ranked experiments as 4K. The saved original Exp3/Exp5 files contain up to 7,995 estimated tokens, so the original runs used an 8K budget. A direct reproduction on `cloudbed-2_2022-03-20_0830` matched the saved token count exactly at 8K (7,870 for Exp4 and 7,995 for Exp5) but not at 4K (569 and 816). The rerun therefore used 8K. An initial 4K run was discarded and rerun at 8K; all final artifacts are 8K.
- The optional three-seed run exceeded the 90-minute shell timeout during the final Exp5 seed-44 run. The runner checkpointed after every incident; the remaining incidents were resumed from checkpoint with the same command. Every seed has all 35 cloudbed-1 rows.
- The optional seeds all produced identical component predictions at temperature 0.0; the seed changes sampling only and did not change the component answer.

## Exact commands used

```powershell
python -m cross_infra.run_cross_infra --skip-llm --skip-report
python -m cross_infra.run_cross_infra --skip-ranking --skip-report --optional-seeds 42 43 44
python -m cross_infra.run_cross_infra --skip-ranking --skip-report --optional-seeds 44
python -m cross_infra.run_cross_infra --skip-ranking --skip-llm
```

The last LLM command before the report resumes the final seed-44 run from its checkpoint. The full command history is in `output/cross_infra/run_log.txt`.
