# Step 2 PLAN (frozen before any Step 2 result is seen)

This file records the existing pipeline behavior, the exact Step 2 protocol, the literal prompt texts, and every pre-run decision. It is written before R1/R2/R3 are run. No result from Step 2 has been seen at the time of writing.

## Existing LLM pipeline summary

- Sections: `LLMContextBuilder` emits, in this order, `INCIDENT SUMMARY`, `TOP SUSPECTS`, `SERVICE DEPENDENCY GRAPH`, `ANOMALOUS METRICS`, `ERROR LOGS`, `TRACE ANOMALIES`, `TOPOLOGICAL CONTEXT`.
- Token budget: sections are accumulated in that order. For each section, the builder estimates tokens as `ceil(len(text) / 3.5)`. A section is included only if the cumulative estimate is still at or below the budget, except `INCIDENT SUMMARY`, which is always included. At the first section that would exceed the budget, accumulation stops (whole-section truncation, never partial candidates).
- Candidate list: `TOP SUSPECTS` lists `ranked_nodes[:5]`, each as `  {rank}. {node_id} (probability: {prob:.4f})`. With SHAP, it appends the first three `shap_data[node_id]` entries (the original `explain_predictions` orders them by absolute SHAP) as `Evidence: feature (signed value), ...`, then appends `(leaf service)` and/or `(root service)` hints.
- Answer parsing: `ResponseParser.parse` strips `<think>`/`<thought>` blocks and code fences, extracts the first-to-last brace block, and tries `json.loads` with light repairs. `ResponseParser.validate` requires a non-empty component that exists in the graph, a non-empty reason, and a parseable timestamp inside the incident window.
- Runner: `ExperimentRunner` builds a graph from telemetry, obtains ranked nodes and optional SHAP, builds the context, calls the explainer, and records the predicted component/timestamp/reason, explanation, ground-truth lists, estimated context tokens, latency, validity, validation errors, and raw response. The cross-infra runs saved only a 200-character `context_snippet`, not the full context.

## Fixed settings (all configurations)

- Model: `llama3.1:8b-instruct-q4_K_M` via Ollama (`http://localhost:11434/v1`).
- Temperature `0.0`, max tokens `4096`, context budget `8000`, top-k `5`.
- Rankings: `output/cross_infra/pooled_rankings.csv` (out-of-sample two-fold rankings).
- SHAP: `output/cross_infra/fold_A/shap_top_nodes.csv` and `fold_B/shap_top_nodes.csv`.
- Ground truth: never placed in any system prompt, user prompt, or context. The existing Exp5 few-shot example is not used because it contains a real incident's label (`shippingservice-1`, `container read I/O load`, `2022-03-20 09:09:06`). This is a required consequence of the no-ground-truth rule.
- Incidents: all 74 incidents in the pooled rankings.

## Configurations

### R1 (guarded)

Same sections and general prompt as the current Exp5 (ranked + SHAP), with these changes:

1. `TOP SUSPECTS` evidence lists only each candidate's top three features with **positive** SHAP values. If the candidate has no positive SHAP value among its saved top-five-by-absolute-SHAP features, the entry is `Evidence: no positive evidence`.
2. The model outputs JSON with `candidate_number` (integer 1-5), `timestamp`, `reason`, and `explanation`. The component is looked up from the candidate number; the model never writes a component name.
3. Invalid JSON or a candidate number outside 1-5 gets exactly one retry with the same prompt. If the retry is still invalid, fall back to candidate 1 and set `fallback=True`.

### R2 (anchored; designated final configuration)

R1 plus:

1. Add this exact sentence to the system prompt: `Candidates are ordered by a validated ranking model. Keep candidate 1 unless the evidence clearly shows that a lower-ranked candidate is the origin of the failure rather than a downstream symptom.`
2. Remove the system-prompt rule that leaf services are more likely root causes than entry-point services.
3. Restrict `ANOMALOUS METRICS`, `ERROR LOGS`, and `TRACE ANOMALIES` to the five candidate services only. For trace anomalies, high-error edges are included only when both endpoints are among the five candidates.
4. Everything else is identical to R1.

### R3 (anchored, no SHAP)

R2 with SHAP evidence removed from the `TOP SUSPECTS` block. Probabilities and leaf/root hints remain. Everything else (including the R2 system prompt and the candidate-only section restrictions) is identical to R2.

## Exact system prompt texts

### R1 system prompt

```text
You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the five candidates listed under TOP SUSPECTS.
  Do NOT select a candidate outside 1-5.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.
- Leaf services (deepest in the call graph) are more likely root causes
  than entry-point services.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "candidate_number": the integer 1-5 of the candidate you select as the root cause
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion
```

### R2 system prompt

```text
You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the five candidates listed under TOP SUSPECTS.
  Do NOT select a candidate outside 1-5.
- Candidates are ordered by a validated ranking model. Keep candidate 1 unless the evidence clearly shows that a lower-ranked candidate is the origin of the failure rather than a downstream symptom.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "candidate_number": the integer 1-5 of the candidate you select as the root cause
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion
```

### R3 system prompt

R3 uses the R2 system prompt above verbatim. The phrase about positive SHAP values remains because R3 is defined as R2 with the SHAP evidence removed from the context, everything else identical.

## Exact user prompt template (R1, R2, R3)

```text
{context}

Task: {task_target}
Original instruction: {original_instruction}

Respond ONLY with valid JSON matching this schema:
{
  "candidate_number": 1,
  "timestamp": "YYYY-MM-DD HH:MM:SS",
  "reason": "...",
  "explanation": "..."
}
```

The `Original instruction` line is omitted when the incident has no original instruction. `task_target` uses the same task-type mapping as the existing pipeline. No reference example is included in any Step 2 prompt because the existing example contains ground-truth label information.

## Context construction rules

- Candidate list: exactly the pooled top-5 for the incident, in pooled rank order. The top suspects block numbers them 1-5.
- R1 `TOP SUSPECTS`: probability plus positive-only SHAP evidence (up to three positive features, taken from the saved top-five-by-absolute-SHAP features for that candidate). If none, `no positive evidence`. Leaf/root hints remain.
- R2 `TOP SUSPECTS`: same as R1.
- R3 `TOP SUSPECTS`: probability and leaf/root hints only; no SHAP evidence lines.
- R2/R3 `ANOMALOUS METRICS`: list anomalies only for the five candidates. Global means/stds may still be computed from all graph nodes, but no non-candidate node is listed.
- R2/R3 `ERROR LOGS`: list only the five candidates, including the fallback "no errors" listing.
- R2/R3 `TRACE ANOMALIES`: list only the five candidates for high-latency and high-error services; high-error edges require both endpoints to be among the five candidates.
- `INCIDENT SUMMARY`, `SERVICE DEPENDENCY GRAPH`, and `TOPOLOGICAL CONTEXT` keep their existing behavior. `TOPOLOGICAL CONTEXT` already uses the five ranked suspects.
- Token budget handling is unchanged: whole-section accumulation up to 8000 estimated tokens.

## Parsing, validity, retries, fallback

- JSON extraction uses the existing `ResponseParser.parse` behavior.
- A response is valid if JSON parsing succeeds and `candidate_number` is an integer (or integer-valued numeric string) in 1-5.
- Missing `timestamp`, `reason`, or `explanation` does not by itself trigger a retry; those fields are recorded and used for RCC. The retry rule is exactly invalid JSON or candidate number outside 1-5.
- On the first invalid response, the same system and user prompts are sent once more. If the second response is valid, `retry_count=1`, `fallback=False`. If it is still invalid, `retry_count=1`, `fallback=True`, and the answer is candidate 1.
- A fallback row is treated as an invalid response for accuracy and for the valid-response rate, even though its component is set to candidate 1.
- The predicted component is always the candidate node looked up from `candidate_number` (or candidate 1 on fallback).

## Saved artifacts per incident and configuration

Each result row saves: `incident_id`, `cloudbed`, `config`, `candidate_1..candidate_5`, `candidate_numbers`, `system_prompt`, `user_prompt`, full `context`, `context_tokens`, `task_target`, `raw_response_attempt1`, `raw_response_attempt2`, `raw_response_final`, `parsed_attempt1`, `parsed_attempt2`, `parsed_answer`, `candidate_number`, `predicted_component`, `predicted_timestamp`, `predicted_reason`, `explanation`, `valid`, `validation_errors`, `retry_count`, `fallback`, `latency_ms`, `latency_attempt1_ms`, `latency_attempt2_ms`, and `run_wall_time_seconds`.

## Run protocol

- Build contexts once for all 74 incidents and all three configurations; checkpoint after every incident in `contexts.jsonl`.
- Run R1, R2, R3 separately, one run each at temperature 0. Checkpoint each configuration after every incident.
- Record wall time per configuration.
- Rerun five incidents per configuration to check temperature-0 determinism.

## Analysis definitions

1. Accuracy: case-insensitive exact match of the predicted component against any labelled root-cause component. Invalid, missing, retry-failed, and fallback rows count as incorrect. Report all 74, the 31 labelled incidents, and per cloudbed. Also report ranker-only top-1, original Exp4, original Exp5, R1, R2, R3.
2. Candidate-rank distribution: chosen `candidate_number` 1-5, answers outside the candidate list (expected 0 for R1-R3), retry count, and fallback count.
3. Deviation analysis: deviation means the answer differs from the ranker's rank-1. Gain = deviation is correct while ranker top-1 is wrong; loss = deviation is wrong while ranker top-1 is correct; neutral = both correct or both wrong.
4. McNemar: exact two-sided binomial test on paired binary correctness over the 74 incidents. Tests: R2 vs ranker-only, R2 vs R3, R2 vs original Exp5, R1 vs original Exp5. Holm-Bonferroni family size is 4. Report b, c, raw p, Holm-adjusted p.
5. RCC and SBERT: use the existing `src.experiments.metrics.compute_rcc` and `compute_sbert_similarity` functions on the same fields used by the original run. Report valid-response rate.
6. Tokens and latency: mean estimated input tokens (`context_tokens`) and mean measured latency per incident, overall and per cloudbed. For original Exp5, use the saved combined file.
7. Case lists: for R2 wrong + ranker top-1 right, and R2 right + ranker top-1 wrong, list incident IDs, candidate numbers, and R2 explanation text.

## Checks

- Determinism: rerun five incidents per configuration and compare raw response and parsed candidate number.
- Candidate list: verify every context lists exactly the pooled top-5 in the same order.
- Ground-truth leakage: scan every system prompt, user prompt, and context for label fields (`is_root_cause`, `root_cause_reason`) and for the incident's ground-truth reason strings; report any matches.

## Assumptions and pre-run wording decisions

- The saved SHAP evidence contains only the top five features by absolute SHAP per top-5 node. R1/R2 positive evidence is therefore drawn from those five features; a positive feature outside the saved top five is unavailable.
- The existing Exp5 reference example is omitted from all Step 2 prompts because it contains real ground-truth label information. This is a deliberate wording difference from the literal Exp5 prompt, required by the no-ground-truth rule.
- R3 keeps the R2 system prompt verbatim, including the SHAP sentence, because R3 is specified as R2 with only the SHAP evidence removed from the context.
- The trace-anomaly "candidate-only" restriction requires both endpoints of a high-error edge to be among the five candidates.
- Fallback rows are counted as invalid for accuracy and valid-response rate.
- Original Exp4 and Exp5 use the existing combined cross-infra files; cloudbed-2 rows there are the reused original responses.

## Deviations

1. Label-set clarification (analysis only; no change to prompts, contexts, or runs). The all-74 accuracy uses the incident-level labelled components from the original per-incident files, matching original Exp4/Exp5 scoring. The "labelled 31" subset uses `has_ground_truth == 1` from `pooled_per_incident.csv`, i.e. the 31 incidents whose label is represented by a node in the training dataset. This is the same 31-incident subset used in the cross-infra report and is the fair subset for node-ranking answers.
2. Leakage-check refinement (analysis only). The initial scan concatenated system prompt and user prompt, producing 12 matches of the phrase `container CPU load`, all from the generic system-prompt output-format example. The refined check separates system prompt, user prompt, and context: 0 incident-specific reason-string matches in user prompts, 0 in contexts, and 0 label markers. The 12 system-prompt matches are the fixed generic example, not incident-specific label content.
3. No changes were made to the fixed model, temperature, max tokens, context budget, top-k, rankings, SHAP source, candidate lists, retry rule, or fallback rule after seeing results.
