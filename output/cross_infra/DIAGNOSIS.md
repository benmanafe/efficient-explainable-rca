# Post-hoc Diagnosis: Ranker Baseline vs LLM Candidate Use

Read-only analysis only. No files were modified.

Sources used: `output/cross_infra/pooled_per_incident.csv`, `pooled_rankings.csv`, `combined_Exp4_ranked_no_shap.csv`, `combined_Exp5_ranked_shap.csv`, `fold_A/shap_top_nodes.csv`, `fold_B/shap_top_nodes.csv`, `output/datasets/training_dataset.csv`, and `src/llm/prompts.py`.

Definitions used throughout: component match is case-insensitive exact string match against any labelled root-cause component. "Invalid/unparseable" means `valid` is false or the predicted component is empty. "Labelled subset" means the 31 incidents that have at least one labelled root-cause component.

## 1. Ranker-only top-1 baseline

The ranker's top-1 node is scored with the same component-matching rule used for LLM answers.

| Scope | Correct / all 74-equivalent | Correct / labelled subset |
|---|---:|---:|
| Overall | **20/74 (27.03%)** | **20/31 (64.52%)** |
| cloudbed-1 | **9/35 (25.71%)** | **9/14 (64.29%)** |
| cloudbed-2 | **11/39 (28.21%)** | **11/17 (64.71%)** |

For comparison, LLM component accuracy on the same 31 labelled incidents is Exp4 `5/31` (16.13%) and Exp5 `8/31` (25.81%).

## 2. Exp4 / Exp5 candidate-list membership, all 74 incidents

The candidate list is the ranker's top-5 used to build the context. All 74 incidents had exactly 5 candidates.

| Experiment | rank-1 | rank-2 | rank-3 | rank-4 | rank-5 | In top-5 total | Not in top-5 | Invalid/unparseable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp4 ranked, no SHAP | 28 | 6 | 6 | 6 | 7 | **53** | **21** | **0** |
| Exp5 ranked + SHAP | 35 | 5 | 7 | 3 | 3 | **53** | **21** | **0** |

By infrastructure:

| Experiment | Infrastructure | rank-1..5 | Not in top-5 | Invalid | N |
|---|---|---|---:|---:|---:|
| Exp4 | cloudbed-1 | 14, 2, 1, 1, 3 | 14 | 0 | 35 |
| Exp4 | cloudbed-2 | 14, 4, 5, 5, 4 | 7 | 0 | 39 |
| Exp5 | cloudbed-1 | 17, 2, 1, 0, 1 | 14 | 0 | 35 |
| Exp5 | cloudbed-2 | 18, 3, 6, 3, 2 | 7 | 0 | 39 |

Exp4 incident IDs by candidate rank:

```text
rank1 (28): cloudbed-1_2022-03-20_0930, cloudbed-1_2022-03-20_1200,
cloudbed-1_2022-03-20_1330, cloudbed-1_2022-03-20_1400,
cloudbed-1_2022-03-20_1500, cloudbed-1_2022-03-20_1600,
cloudbed-1_2022-03-20_1700, cloudbed-1_2022-03-20_1730,
cloudbed-1_2022-03-20_1800, cloudbed-1_2022-03-20_1930,
cloudbed-1_2022-03-20_2000, cloudbed-1_2022-03-20_2100,
cloudbed-1_2022-03-21_0030, cloudbed-1_2022-03-21_0300,
cloudbed-2_2022-03-20_1200, cloudbed-2_2022-03-20_1230,
cloudbed-2_2022-03-20_1300, cloudbed-2_2022-03-20_1400,
cloudbed-2_2022-03-20_1430, cloudbed-2_2022-03-20_1730,
cloudbed-2_2022-03-20_2030, cloudbed-2_2022-03-20_2130,
cloudbed-2_2022-03-20_2200, cloudbed-2_2022-03-20_2300,
cloudbed-2_2022-03-21_0230, cloudbed-2_2022-03-21_0400,
cloudbed-2_2022-03-21_0500, cloudbed-2_2022-03-21_0630
rank2 (6): cloudbed-1_2022-03-20_1130, cloudbed-1_2022-03-21_0700,
cloudbed-2_2022-03-20_1630, cloudbed-2_2022-03-21_0330,
cloudbed-2_2022-03-21_0430, cloudbed-2_2022-03-21_0700
rank3 (6): cloudbed-1_2022-03-20_1030, cloudbed-2_2022-03-20_1100,
cloudbed-2_2022-03-20_1130, cloudbed-2_2022-03-20_1530,
cloudbed-2_2022-03-21_0000, cloudbed-2_2022-03-21_0200
rank4 (6): cloudbed-1_2022-03-20_1100, cloudbed-2_2022-03-20_0830,
cloudbed-2_2022-03-20_1600, cloudbed-2_2022-03-20_1830,
cloudbed-2_2022-03-20_1930, cloudbed-2_2022-03-21_0300
rank5 (7): cloudbed-1_2022-03-20_1000, cloudbed-1_2022-03-20_1630,
cloudbed-1_2022-03-20_2130, cloudbed-2_2022-03-20_0900,
cloudbed-2_2022-03-20_1900, cloudbed-2_2022-03-20_2230,
cloudbed-2_2022-03-21_0600
not in top-5 (21): cloudbed-1_2022-03-20_0830, cloudbed-1_2022-03-20_0900,
cloudbed-1_2022-03-20_1300, cloudbed-1_2022-03-20_1900,
cloudbed-1_2022-03-20_2200, cloudbed-1_2022-03-20_2230,
cloudbed-1_2022-03-20_2300, cloudbed-1_2022-03-21_0100,
cloudbed-1_2022-03-21_0130, cloudbed-1_2022-03-21_0200,
cloudbed-1_2022-03-21_0330, cloudbed-1_2022-03-21_0430,
cloudbed-1_2022-03-21_0530, cloudbed-1_2022-03-21_0730,
cloudbed-2_2022-03-20_0930, cloudbed-2_2022-03-20_1030,
cloudbed-2_2022-03-20_1500, cloudbed-2_2022-03-20_2100,
cloudbed-2_2022-03-21_0030, cloudbed-2_2022-03-21_0130,
cloudbed-2_2022-03-21_0730
```

Exp5 incident IDs by candidate rank:

```text
rank1 (35): cloudbed-1_2022-03-20_0930, cloudbed-1_2022-03-20_1000,
cloudbed-1_2022-03-20_1200, cloudbed-1_2022-03-20_1330,
cloudbed-1_2022-03-20_1400, cloudbed-1_2022-03-20_1500,
cloudbed-1_2022-03-20_1600, cloudbed-1_2022-03-20_1630,
cloudbed-1_2022-03-20_1700, cloudbed-1_2022-03-20_1730,
cloudbed-1_2022-03-20_1800, cloudbed-1_2022-03-20_1930,
cloudbed-1_2022-03-20_2000, cloudbed-1_2022-03-20_2100,
cloudbed-1_2022-03-21_0030, cloudbed-1_2022-03-21_0300,
cloudbed-1_2022-03-21_0700, cloudbed-2_2022-03-20_0900,
cloudbed-2_2022-03-20_1130, cloudbed-2_2022-03-20_1200,
cloudbed-2_2022-03-20_1230, cloudbed-2_2022-03-20_1300,
cloudbed-2_2022-03-20_1400, cloudbed-2_2022-03-20_1430,
cloudbed-2_2022-03-20_1730, cloudbed-2_2022-03-20_1830,
cloudbed-2_2022-03-20_1930, cloudbed-2_2022-03-20_2030,
cloudbed-2_2022-03-20_2130, cloudbed-2_2022-03-20_2200,
cloudbed-2_2022-03-20_2300, cloudbed-2_2022-03-21_0330,
cloudbed-2_2022-03-21_0400, cloudbed-2_2022-03-21_0500,
cloudbed-2_2022-03-21_0630
rank2 (5): cloudbed-1_2022-03-20_1130, cloudbed-1_2022-03-21_0200,
cloudbed-2_2022-03-20_1630, cloudbed-2_2022-03-20_2230,
cloudbed-2_2022-03-21_0700
rank3 (7): cloudbed-1_2022-03-20_1030, cloudbed-2_2022-03-20_1030,
cloudbed-2_2022-03-20_1100, cloudbed-2_2022-03-20_1530,
cloudbed-2_2022-03-21_0000, cloudbed-2_2022-03-21_0200,
cloudbed-2_2022-03-21_0430
rank4 (3): cloudbed-2_2022-03-20_0830, cloudbed-2_2022-03-20_1600,
cloudbed-2_2022-03-21_0300
rank5 (3): cloudbed-1_2022-03-20_2130, cloudbed-2_2022-03-20_1900,
cloudbed-2_2022-03-21_0600
not in top-5 (21): cloudbed-1_2022-03-20_0830, cloudbed-1_2022-03-20_0900,
cloudbed-1_2022-03-20_1100, cloudbed-1_2022-03-20_1300,
cloudbed-1_2022-03-20_1900, cloudbed-1_2022-03-20_2200,
cloudbed-1_2022-03-20_2230, cloudbed-1_2022-03-20_2300,
cloudbed-1_2022-03-21_0100, cloudbed-1_2022-03-21_0130,
cloudbed-1_2022-03-21_0330, cloudbed-1_2022-03-21_0430,
cloudbed-1_2022-03-21_0530, cloudbed-1_2022-03-21_0730,
cloudbed-2_2022-03-20_0930, cloudbed-2_2022-03-20_1500,
cloudbed-2_2022-03-20_2100, cloudbed-2_2022-03-21_0030,
cloudbed-2_2022-03-21_0130, cloudbed-2_2022-03-21_0230,
cloudbed-2_2022-03-21_0730
```

## 3. The 20 incidents where the ranker's top-1 is correct

"Candidate rank" is the LLM answer's position in the five-candidate list; `not5` means the answer was not among the five shown.

| Incident ID | CB | Ranker top-1 | Exp4 answer | Exp4 rank | Exp4 correct | Exp5 answer | Exp5 rank | Exp5 correct |
|---|---|---|---|---|---|---|---|---|
| cloudbed-1_2022-03-20_0900 | 1 | shippingservice-1 | cartservice-2 | not5 | No | cartservice-2 | not5 | No |
| cloudbed-1_2022-03-20_0930 | 1 | emailservice-0 | emailservice-0 | 1 | Yes | emailservice-0 | 1 | Yes |
| cloudbed-1_2022-03-20_1100 | 1 | shippingservice-1 | cartservice-2 | 4 | No | productcatalogservice-0 | not5 | No |
| cloudbed-1_2022-03-20_1600 | 1 | shippingservice-1 | shippingservice-1 | 1 | Yes | shippingservice-1 | 1 | Yes |
| cloudbed-1_2022-03-20_2000 | 1 | shippingservice2-0 | shippingservice2-0 | 1 | Yes | shippingservice2-0 | 1 | Yes |
| cloudbed-1_2022-03-20_2130 | 1 | cartservice-0 | emailservice-2 | 5 | No | emailservice-2 | 5 | No |
| cloudbed-1_2022-03-20_2300 | 1 | checkoutservice-2 | cartservice-2 | not5 | No | cartservice-2 | not5 | No |
| cloudbed-1_2022-03-21_0100 | 1 | productcatalogservice-2 | cartservice-1 | not5 | No | cartservice-1 | not5 | No |
| cloudbed-1_2022-03-21_0730 | 1 | productcatalogservice-0 | cartservice-0 | not5 | No | cartservice-0 | not5 | No |
| cloudbed-2_2022-03-20_0830 | 2 | recommendationservice2-0 | cartservice-1 | 4 | No | cartservice-1 | 4 | No |
| cloudbed-2_2022-03-20_0900 | 2 | cartservice2-0 | productcatalogservice2-0 | 5 | No | cartservice2-0 | 1 | Yes |
| cloudbed-2_2022-03-20_1030 | 2 | currencyservice-0 | cartservice-2 | not5 | No | paymentservice-2 | 3 | No |
| cloudbed-2_2022-03-20_1100 | 2 | frontend-0 | currencyservice-0 | 3 | No | currencyservice-0 | 3 | No |
| cloudbed-2_2022-03-20_1430 | 2 | emailservice-1 | emailservice-1 | 1 | Yes | emailservice-1 | 1 | Yes |
| cloudbed-2_2022-03-20_1500 | 2 | checkoutservice-0 | currencyservice-1 | not5 | No | currencyservice-1 | not5 | No |
| cloudbed-2_2022-03-20_1930 | 2 | recommendationservice-2 | cartservice-0 | 4 | No | recommendationservice-2 | 1 | Yes |
| cloudbed-2_2022-03-21_0030 | 2 | frontend-2 | cartservice-1 | not5 | No | cartservice-1 | not5 | No |
| cloudbed-2_2022-03-21_0130 | 2 | adservice-0 | cartservice-0 | not5 | No | cartservice-0 | not5 | No |
| cloudbed-2_2022-03-21_0330 | 2 | recommendationservice-1 | emailservice-2 | 2 | No | recommendationservice-1 | 1 | Yes |
| cloudbed-2_2022-03-21_0500 | 2 | productcatalogservice-0 | productcatalogservice-0 | 1 | Yes | productcatalogservice-0 | 1 | Yes |

Summary of the wrong choices in these 20 incidents:

- Exp4: 15 wrong. Chosen families: `cartservice` 10, `emailservice` 2, `currencyservice` 2, `productcatalogservice` 1.
- Exp5: 12 wrong. Chosen families: `cartservice` 7, `currencyservice` 2, `productcatalogservice` 1, `emailservice` 1, `paymentservice` 1.
- No wrong choice was a `frontend` service.
- No wrong choice had a higher `log_error_ratio` than the true top-1; in these cases both were `0.0`.
- The dominant alternative was `cartservice` (10/15 Exp4, 7/12 Exp5), whose trace `error_rate` was about `0.48` while the true top-1 had `0.0`. So the LLM appears to have been attracted to high **trace** error-rate services, not high log-error services. Those services also appear in the context's TRACE ANOMALIES section.
- 8/15 Exp4 and 8/12 Exp5 wrong answers were not among the five candidates shown, although they were real graph nodes (none were invented/non-graph).
- Only 2/15 (Exp4) and 1/12 (Exp5) were deeper in the call graph than the true top-1; 5/15 and 5/12 were leaf services. So "downstream/deeper" is not the main pattern.

## 4. Exp5 system prompt and Top Suspects sections

The full prompt was not saved verbatim; only a 200-character `context_snippet` was saved. The system prompt below is quoted directly from `src/llm/prompts.py`. The Top Suspects sections are reconstructed from the saved rankings and saved SHAP top-node evidence using the unchanged `_build_top_suspects` formatter. The reconstructed rankings match the pooled rankings, and Fold A was reproduced exactly, so these are the sections the formatter would have produced for the LLM.

System prompt, verbatim:

```text
You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the TOP SUSPECTS listed below.
  Do NOT invent components not in this list.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.
- Leaf services (deepest in the call graph) are more likely root causes
  than entry-point services.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "component": the root cause component name (service, pod, or node)
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion
```

### Incident `cloudbed-1_2022-03-20_0900`

Ranker top-1: `shippingservice-1` (correct). Exp5 answer: `cartservice-2` (not in top-5, wrong).

```text
=== TOP SUSPECTS ===

  1. shippingservice-1 (probability: 0.6615)
     Evidence: container_cpu_usage_seconds_peak_to_mean (+0.0292), container_cpu_user_seconds_peak_to_mean (+0.0268), container_cpu_cfs_periods_mean (-0.0204) (leaf service)
  2. emailservice2-0 (probability: 0.1199)
     Evidence: container_cpu_usage_seconds_peak_to_mean (-0.0179), container_cpu_user_seconds_peak_to_mean (-0.0178), container_cpu_user_seconds_trend (-0.0171) (leaf service)
  3. productcatalogservice2-0 (probability: 0.1185)
     Evidence: container_cpu_user_seconds_peak_to_mean (-0.0205), container_memory_failures.hierarchy.pgfault_peak_to_mean (-0.0161), container_cpu_cfs_throttled_seconds_std (-0.0142) (leaf service)
  4. shippingservice2-0 (probability: 0.1157)
     Evidence: container_cpu_user_seconds_trend (-0.0261), container_cpu_cfs_throttled_seconds_std (-0.0260), container_cpu_usage_seconds_trend (-0.0196) (leaf service)
  5. emailservice-1 (probability: 0.1009)
     Evidence: container_cpu_user_seconds_trend (-0.0231), container_cpu_usage_seconds_peak_to_mean (-0.0216), container_spec_memory_swap_limit_MB_trend (+0.0155) (leaf service)
```

### Incident `cloudbed-2_2022-03-20_0830`

Ranker top-1: `recommendationservice2-0` (correct). Exp5 answer: `cartservice-1` (rank 4, wrong).

```text
=== TOP SUSPECTS ===

  1. recommendationservice2-0 (probability: 0.4369)
     Evidence: container_network_receive_packets.eth0_trend (-0.0184), container_threads_changepoint (-0.0177), container_threads_mean (-0.0163)
  2. cartservice2-0 (probability: 0.0803)
     Evidence: container_memory_usage_MB_trend (-0.0301), container_fs_usage_MB./dev/vda1_mean (-0.0189), container_cpu_cfs_periods_peak_to_mean (-0.0166)
  3. shippingservice-0 (probability: 0.0347)
     Evidence: container_cpu_cfs_periods_autocorr_lag1 (-0.0150), container_cpu_system_seconds_changepoint (-0.0146), container_cpu_system_seconds_autocorr_lag1 (-0.0145) (leaf service)
  4. cartservice-1 (probability: 0.0292)
     Evidence: container_cpu_usage_seconds_std (-0.0156), container_fs_usage_MB./dev/vda1_mean (-0.0127), container_cpu_usage_seconds_peak_to_mean (-0.0125)
  5. currencyservice-1 (probability: 0.0290)
     Evidence: container_memory_usage_MB_trend (-0.0188), container_cpu_cfs_periods_peak_to_mean (-0.0149), container_cpu_user_seconds_std (-0.0149) (leaf service)
```

### Incident `cloudbed-2_2022-03-20_1030`

Ranker top-1: `currencyservice-0` (correct). Exp5 answer: `paymentservice-2` (rank 3, wrong).

```text
=== TOP SUSPECTS ===

  1. currencyservice-0 (probability: 0.3834)
     Evidence: container_memory_rss_spectral_entropy (-0.0298), container_network_receive_packets.eth0_trend (-0.0222), container_network_transmit_MB.eth0_changepoint (-0.0166) (leaf service)
  2. frontend2-0 (probability: 0.1398)
     Evidence: container_memory_usage_MB_trend (-0.0218), container_memory_rss_spectral_entropy (+0.0171), container_memory_failures.container.pgfault_peak_to_mean (-0.0164)
  3. paymentservice-2 (probability: 0.1254)
     Evidence: container_memory_rss_peak_to_mean (-0.0250), container_fs_reads./dev/vda_trend (-0.0191), container_fs_reads_MB./dev/vda_trend (-0.0191) (leaf service)
  4. frontend-1 (probability: 0.0772)
     Evidence: container_cpu_cfs_periods_peak_to_mean (-0.0246), container_cpu_usage_seconds_peak_to_mean (-0.0154), container_memory_rss_spectral_entropy (+0.0144)
  5. frontend-2 (probability: 0.0675)
     Evidence: container_cpu_cfs_periods_peak_to_mean (-0.0203), container_fs_usage_MB./dev/vda1_trend (-0.0123), container_cpu_usage_seconds_std (-0.0118)
```

## 5. Was the candidate list truncated by the token budget?

**No.** All 74 incidents had exactly 5 candidates shown. The reconstructed Top Suspects section is only 294-346 estimated tokens (max 346, incident `cloudbed-2_2022-03-20_1230`). Exp5 final context sizes were 788-7,995 estimated tokens. No incident had `Top Suspects section + 100 tokens > 8,000`. The context builder skips whole sections, not individual suspects, so the five-candidate list was never partially truncated.

## Things I could not determine / assumptions

- The full LLM context was not saved verbatim; only a 200-character snippet was stored. The Top Suspects quotations above are reconstructed from the saved rankings and saved SHAP evidence using the unchanged formatter. The system prompt is quoted directly from source.
- Candidate lists are taken from the saved pooled top-5, which is the ranker output used to build the context. For cloudbed-1 the graph ranking matched the pooled ranking 35/35; for cloudbed-2 Fold A reproduced the original model exactly.
- "Downstream/deeper" is approximated by `depth_from_root` from the dataset, not by a full edge-by-edge call-graph traversal.
- Exp4/Exp5 cloudbed-2 responses are the reused original responses; cloudbed-1 responses are the new Fold-B rerun.
- The service-type summary is descriptive. The strongest observed pattern is that the LLM often chose `cartservice` nodes with high trace `error_rate` (~0.48) over the true top-1, which had `error_rate` `0.0`; none of these wrong choices had higher log-error ratios than the true top-1.
