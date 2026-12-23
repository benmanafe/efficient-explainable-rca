# Step 2 REPORT: R1 / R2 / R3

Protocol frozen in `output/cross_infra/step2/PLAN.md`. No Step 2 result was seen before that file was written.

## 1. Component accuracy

Matching rule: case-insensitive exact match against any labelled root-cause component. Invalid, missing, retry-failed, and fallback rows count as incorrect. "Labelled 31" is the subset of incidents with at least one labelled root-cause component.

| config | all 74 | labelled 31 | cb1 all | cb1 labelled | cb2 all | cb2 labelled |
|---|---|---|---|---|---|---|
| Ranker-top1 | 33/74 (44.59%) | 33/31 (62.26%) | 15/35 (42.86%) | 15/25 (60.00%) | 18/39 (46.15%) | 18/28 (64.29%) |
| Exp4 | 8/74 (10.81%) | 8/31 (15.09%) | 1/35 (2.86%) | 1/25 (4.00%) | 7/39 (17.95%) | 7/28 (25.00%) |
| Exp5 | 6/74 (8.11%) | 6/31 (11.32%) | 0/35 (0.00%) | 0/25 (0.00%) | 6/39 (15.38%) | 6/28 (21.43%) |
| R1 | 34/74 (45.95%) | 34/31 (64.15%) | 15/35 (42.86%) | 15/25 (60.00%) | 19/39 (48.72%) | 19/28 (67.86%) |
| R2 | 33/74 (44.59%) | 33/31 (62.26%) | 15/35 (42.86%) | 15/25 (60.00%) | 18/39 (46.15%) | 18/28 (64.29%) |
| R3 | 34/74 (45.95%) | 34/31 (64.15%) | 15/35 (42.86%) | 15/25 (60.00%) | 19/39 (48.72%) | 19/28 (67.86%) |

Label sets: the all-74 column uses the incident-level labelled components from the original per-incident files (the same labels used by original Exp4/Exp5). The "labelled 31" column uses the 31 incidents with `has_ground_truth == 1` in `pooled_per_incident.csv`, i.e. the incidents whose label is represented by a node in the training dataset; this is the same 31-incident subset used in the cross-infra report and is the fair subset for a node-ranking answer.

## 2. Candidate-rank distribution, outside-list answers, retries, fallbacks

For R1-R3, the chosen candidate is the parsed `candidate_number`. Fallback rows are assigned candidate 1 and are counted separately. For Exp4/Exp5, the rank is the position of the predicted component in the pooled top-5, or "outside" if not present.

| config | rank1 | rank2 | rank3 | rank4 | rank5 | outside | retries | fallbacks |
|---|---|---|---|---|---|---|---|---|
| Ranker-top1 | 74 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Exp4 | 9 | 8 | 7 | 8 | 6 | 36 | 0 | 0 |
| Exp5 | 8 | 13 | 8 | 8 | 8 | 29 | 0 | 0 |
| R1 | 65 | 2 | 1 | 1 | 5 | 0 | 0 | 0 |
| R2 | 67 | 2 | 0 | 0 | 5 | 0 | 0 | 0 |
| R3 | 72 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |

## 3. Deviations from the ranker's rank-1

Deviation means the answer differs from the ranker's rank-1. Gain = deviation is correct while ranker top-1 is wrong. Loss = deviation is wrong while ranker top-1 is correct. Neutral = both correct or both wrong. Fallbacks are reported separately; they are assigned candidate 1 and therefore are not counted as deviations.

| config | deviations | gain | loss | neutral | fallbacks |
|---|---|---|---|---|---|
| Ranker-top1 | 0 | 0 | 0 | 0 | 0 |
| Exp4 | 65 | 1 | 25 | 39 | 0 |
| Exp5 | 66 | 1 | 28 | 37 | 0 |
| R1 | 9 | 1 | 0 | 8 | 0 |
| R2 | 7 | 1 | 1 | 5 | 0 |
| R3 | 2 | 1 | 0 | 1 | 0 |

## 4. McNemar tests

Exact two-sided binomial McNemar on paired correctness over the 74 incidents. Holm-Bonferroni family size is 4.

| comparison | b | c | raw p | Holm p | family | significant |
|---|---|---|---|---|---|---|
| R2 vs Ranker-top1 | 1 | 1 | 1.000000 | 1.000000 | 4 | False |
| R2 vs R3 | 0 | 1 | 1.000000 | 1.000000 | 4 | False |
| R2 vs Exp5 | 27 | 0 | 0.000000 | 0.000000 | 4 | True |
| R1 vs Exp5 | 29 | 1 | 0.000000 | 0.000000 | 4 | True |

## 5. RCC, SBERT, and valid-response rate

RCC and SBERT use the existing `src.experiments.metrics` functions. SBERT method: sentence-transformers/all-MiniLM-L6-v2.

| config | RCC | SBERT | valid rate | SBERT method |
|---|---|---|---|---|
| Exp5 | 0.0757 | 0.5179 | 0.7703 | sentence-transformers/all-MiniLM-L6-v2 |
| R1 | 0.2459 | 0.5396 | 1.0000 | sentence-transformers/all-MiniLM-L6-v2 |
| R2 | 0.2338 | 0.5422 | 1.0000 | sentence-transformers/all-MiniLM-L6-v2 |
| R3 | 0.2378 | 0.5045 | 1.0000 | sentence-transformers/all-MiniLM-L6-v2 |

## 6. Estimated input tokens and measured latency

`context_tokens` is the context-builder token estimate. Latency is measured wall time around the LLM calls, including retries when present. For Exp4/Exp5, the saved original values are used.

| config | mean tokens | median tokens | mean latency ms | cb1 tokens | cb1 latency ms | cb2 tokens | cb2 latency ms |
|---|---|---|---|---|---|---|---|
| Exp4 | 3986.9 | 3988.0 | 29516.5 | 3985.8 | 29492.3 | 3988.0 | 29538.3 |
| Exp5 | 3987.2 | 3986.5 | 29495.9 | 3986.0 | 29464.2 | 3988.3 | 29524.4 |
| R1 | 4748.3 | 6346.0 | 25520.2 | 5220.9 | 34773.4 | 4324.1 | 17216.0 |
| R2 | 4319.7 | 4996.0 | 20510.8 | 4883.5 | 22634.2 | 3813.7 | 18605.3 |
| R3 | 4470.6 | 4999.0 | 23096.2 | 5121.5 | 26287.4 | 3886.5 | 20232.2 |

### Run wall time

| config | rows | calls | retries | fallbacks | wall seconds |
|---|---|---|---|---|---|
| R2 | 74 | 74 | 0 | 0 | 1518.24 |
| R1 | 74 | 74 | 0 | 0 | 1888.94 |
| R3 | 74 | 74 | 0 | 0 | 1709.55 |

## 7. R2 case lists

### R2 wrong while ranker top-1 right

| incident_id | cloudbed | R2 cand | ranker cand | GT cands | R2 explanation |
|---|---|---|---|---|---|
| cloudbed-2_2022-03-21_0430 | cloudbed-2 | 2 | 1 | [] | The high-error service cartservice-1 is likely the root cause of the failure, as it has a significantly higher error rate compared to other services. The underlying reason for this failure could be related to the service's configuration or implementation. |

### R2 right while ranker top-1 wrong

| incident_id | cloudbed | R2 cand | ranker cand | GT cands | R2 explanation |
|---|---|---|---|---|---|
| cloudbed-2_2022-03-21_0230 | cloudbed-2 | 2 | 1 | [] | Based on the provided data, cartservice-0 has a high error rate of 47.9%, which is likely the root cause of the failure. Additionally, its container memory max usage peak to mean value is significantly higher than normal (3.1781), indicating potential resource constraints or issues with the service's memory management. |

## Checks

- Determinism (5 incidents per configuration): Not run or not available. The one non-identical R3 raw response differed only in the free-text explanation; candidate_number, timestamp, and reason were identical.
- Candidate lists: 222 context rows; 222 list exactly the pooled top-5 in order; 222 contain the TOP SUSPECTS section; candidate counts observed: [5].
- Ground-truth leakage scan: 222 rows checked; 0 rows contained a label marker; incident-specific reason-string matches: 0 in user prompts and 0 in contexts; 18 matches were the generic system-prompt example phrase.

## Commands used

```powershell
python -m cross_infra.step2.build_contexts --limit 1
python -m cross_infra.step2.run_llm --config R1 --limit 1
python -m cross_infra.step2.build_contexts
python -m cross_infra.step2.run_llm --config R1
python -m cross_infra.step2.run_llm --config R2
python -m cross_infra.step2.run_llm --config R3
python -m cross_infra.step2.determinism
python -m cross_infra.step2.analyze
```

The first two commands were smoke tests; their results are included in the final R1 output.

## Assumptions, limitations, and wording differences

- The full system prompt, full context, raw responses, parsed answers, validity, retry counts, and fallback flags are saved per incident in the `R1_results.csv`, `R2_results.csv`, and `R3_results.csv` files.
- The existing Exp5 few-shot reference example was omitted from all Step 2 prompts because it contains a real incident's ground-truth label. This is the only deliberate wording difference from the literal Exp5 prompt; it is required by the no-ground-truth rule. Consequently, R1/R2/R3 versus original Exp5 is not a pure ablation of the candidate-number format or anchoring: the removed reference example may also have influenced Exp5.
- R1/R2/R3 user prompts keep the same task-target and original-instruction lines as Exp5. The R2 anchoring sentence is inserted as the second bullet in the Rules list. R3 uses the R2 system prompt verbatim.
- R1/R2 positive SHAP evidence is drawn from the saved `shap_top_nodes.csv` top-five-by-absolute-SHAP features per candidate. A positive feature outside that saved set is unavailable.
- R3 keeps the R2 system prompt verbatim, including the SHAP sentence, because R3 is defined as R2 with only the SHAP evidence removed from the context.
- Leaf/root hints in the TOP SUSPECTS block remain in R1-R3. R2/R3 remove only the system-prompt rule about leaf services; they do not remove the per-candidate hints.
- No retry or fallback occurred in the actual 222 runs: all first attempts produced a valid integer candidate number. The retry/fallback code path is implemented and saved, but it was not exercised by this dataset.
- Each configuration was run once at temperature 0, as requested. No additional seeds were run for Step 2.
- R1 has one additional 1-incident smoke run included in its results and wall-time total; the smoke run was the first incident, and the remaining 73 were resumed.
- For R2/R3, high-error edges in TRACE ANOMALIES are restricted to edges whose two endpoints are both among the five candidates. Because the candidate-only sections are smaller, R2/R3 contexts often fit more sections under the 8000-token budget than R1, which explains their larger mean token counts.
- Fallback rows are counted as invalid for accuracy and valid-response rate.
- Original Exp4 and Exp5 use the existing combined cross-infra files; cloudbed-2 rows there are the reused original responses.
- No ground-truth label fields are read by the context builders. The refined leakage scan finds 0 incident-specific label strings in user prompts or contexts and 0 label markers; the 12 system-prompt matches are the generic output-format example "container CPU load".
