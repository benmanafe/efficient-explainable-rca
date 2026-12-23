# OpenRCA Dataset Analysis

## Overview

The OpenRCA dataset contains telemetry data and root-cause-analysis (RCA) benchmarks for two
simulated cloud service systems (**cloudbed-1** and **cloudbed-2**). Each cloudbed has
incident queries, ground-truth records, and multi-modal telemetry (logs, metrics, traces)
spanning two calendar dates: **March 20–21, 2022**.

**Total size:** ~37 GB (telemetry) + ~70 KB (labels/queries).

```
OpenRCA/
├── cloudbed-1/
│   ├── query.csv                  # 70 task instances (7 task types)
│   ├── record.csv                 # 71 ground-truth incidents
│   └── telemetry/
│       ├── 2022_03_20/            # log/ (2), metric/ (5), trace/ (1)
│       └── 2022_03_21/            # log/ (2), metric/ (5), trace/ (1)
└── cloudbed-2/
    ├── query.csv                  # 78 task instances (7 task types)
    ├── record.csv                 # 79 ground-truth incidents
    └── telemetry/                 # identical sub-structure
```

---

## 1. File Schemas

### 1.1 query.csv

| Column          | Type | Description                                      |
|-----------------|------|--------------------------------------------------|
| `task_index`    | str  | Task type: `task_1` … `task_7`                   |
| `instruction`   | str  | NL problem statement with time window, failure count, target |
| `scoring_points`| str  | Gold answer (multi-line, embedded newlines)      |

**Task-type taxonomy** (what the model must predict):

| Task     | Predicts                   | Cloudbed-1 count | Cloudbed-2 count |
|----------|----------------------------|------------------|------------------|
| `task_1` | Root cause **time**        | 12               | 7                |
| `task_2` | Root cause **reason**      | 10               | 15               |
| `task_3` | Root cause **component**   | 8                | 11               |
| `task_4` | Time + Reason              | 7                | 11               |
| `task_5` | Time + Component           | 10               | 12               |
| `task_6` | Component + Reason         | 12               | 16               |
| `task_7` | Time + Component + Reason  | 11               | 6                |

Each query defines:
- A **date** (March 20 or 21, 2022)
- A **time window** (30-minute interval, e.g., `09:00–09:30`)
- A **failure count** (1 or 2 incidents in that window)
- A **prediction target** (the task type)

**Critical**: Many queries describe the **same underlying incident** but ask different
sub-questions (e.g., the same `09:00–09:30` window may appear as `task_3`, `task_6`, etc.).
Deduplication by `(date, time_window, failure_count)` is needed to avoid double-counting
during evaluation. Each unique incident yields 1–4 query variants depending on how the
prediction targets are combined.

The `scoring_points` field embeds newlines inside quoted CSV cells. Parsers must handle
multi-line quoted fields correctly (Python `csv.QUOTE_ALL` / `csv.QUOTE_NONNUMERIC`).

**Extracting structured labels from scoring_points**: The scoring text follows these
patterns:
- Component: `"The (only|N-th) predicted root cause component is <name>"`
- Reason: `"The (only|N-th) predicted root cause reason is <text>"`
- Time: `"The (only|N-th) root cause occurrence time is within 1 minutes (i.e., <=1min) of <YYYY-MM-DD HH:MM:SS>"`

### 1.2 record.csv

| Column      | Type | Description                                     |
|-------------|------|-------------------------------------------------|
| `timestamp` | int  | Unix epoch seconds of incident occurrence       |
| `level`     | str  | `pod`, `node`, or `service`                     |
| `component` | str  | Affected component (e.g., `shippingservice-1`)   |
| `reason`    | str  | Failure reason (e.g., `container read I/O load`) |
| `datetime`  | str  | Human-readable `YYYY-MM-DD HH:MM:SS`             |

- **cloudbed-1**: 71 incidents (34 on Mar 20, 37 on Mar 21)
- **cloudbed-2**: 79 incidents (32 on Mar 20, 46 on Mar 21, 1 ambiguous)
- Level distribution is roughly balanced: ~35% pod, ~35% node, ~30% service per cloudbed.

The `record.csv` is the **ground truth**. Each row is one failure. The `query.csv` tasks are
derived from subsets of these records grouped into 30-minute windows. The `datetime` column
provides the exact failure time for constructing per-incident telemetry windows.

### 1.3 Telemetry: Logs

| File             | Columns                                           | Typical size |
|------------------|---------------------------------------------------|-------------|
| `log_proxy.csv`  | `log_id, timestamp, cmdb_id, log_name, value`     | 3.0–3.8 GB  |
| `log_service.csv`| `log_id, timestamp, cmdb_id, log_name, value`     | 0.7–1.0 GB  |

Both log types share the same schema:
- `log_id`: Elasticsearch-style document ID
- `timestamp`: Unix epoch seconds
- `cmdb_id`: Component identifier (matches `record.component` naming)
- `log_name`: Log stream name, e.g. `log_adservice-envoy_gateway`
- `value`: Free-text log payload

**log_proxy details**: Envoy sidecar gateway access logs. The `value` field contains an
Envoy-format access log line with HTTP method, path, response code, upstream info, trace
IDs (`x-b3-traceid` equivalents embedded in the log), and peer addresses. Trace IDs found
here can link proxy logs to trace spans.

**log_service details**: Application-level logs. The `value` field typically contains
`severity: <level>, message: <text>`. Useful for extracting error signals correlated with
incidents.

### 1.4 Telemetry: Metrics

| File                 | Columns                                  | Typical size | cmdb_id format            |
|----------------------|------------------------------------------|-------------|---------------------------|
| `metric_container.csv`| `timestamp, cmdb_id, kpi_name, value`   | ~265 MB     | `node-X.service-Y`        |
| `metric_mesh.csv`    | `timestamp, cmdb_id, kpi_name, value`   | ~185–260 MB | Istio pod name (e.g., `istio-egressgateway-...`) |
| `metric_node.csv`    | `timestamp, cmdb_id, kpi_name, value`   | ~21 MB      | `node-X`                  |
| `metric_runtime.csv` | `timestamp, cmdb_id, kpi_name, value`   | ~88 MB      | `service.ts:port`         |
| `metric_service.csv` | `service, timestamp, rr, sr, mrt, count`| ~1 MB       | (bare service name)       |

**Note**: All files share a `timestamp, cmdb_id, kpi_name, value` schema **except**
`metric_service.csv`, which uses `service` (not `cmdb_id`), `rr` (request rate), `sr`
(success rate), `mrt` (mean response time), and `count`.

`cmdb_id` naming is **inconsistent** across metric files:
- `metric_node`: bare node name (`node-1`)
- `metric_container`: compound `node-X.service-Y` (must be parsed to match `record.component`)
- `metric_runtime`: `service.ts:8088` format (must strip `.ts:port` suffix)
- `metric_mesh`: full Kubernetes pod names
- `metric_service`: plain service name (`adservice-grpc`, `checkoutservice-grpc`)

A **name resolution layer** is required to map between these forms and the component names
used in `record.csv`.

**Sampling granularity**: All metric files use 60-second sampling intervals (`timestamp`
increments by 60 seconds within each `(cmdb_id, kpi_name)` series). Some series may have
gaps.

### 1.5 Telemetry: Traces

| File             | Columns                                                                           | Typical size |
|------------------|-----------------------------------------------------------------------------------|-------------|
| `trace_span.csv` | `timestamp, cmdb_id, span_id, trace_id, duration, type, status_code, operation_name, parent_span` | 1.3 GB |

- `timestamp`: Unix epoch **milliseconds** (not seconds like other files)
- `cmdb_id`: Component that executed this span
- `span_id`: Unique hex span identifier
- `trace_id`: Groups spans belonging to the same distributed trace (hex)
- `duration`: Span duration in **microseconds** (0 for short internal spans)
- `type`: Span type — `rpc`, `db`, `http`, `telemetry`, `local`
- `status_code`: `0` (OK) or non-zero (error)
- `operation_name`: e.g., `grpc.hipstershop.CurrencyService/Convert`, `HMSET`, `HTTP GET`
- `parent_span`: References `span_id` of the parent span (empty for root spans)

Traces form a **directed acyclic graph (DAG)** within each `trace_id` via `parent_span`
references. Multiple services communicate via RPC calls, forming the service dependency
topology.

---

## 2. Timestamp Alignment

### 2.1 Timezone

All timestamps are Unix epoch with an apparent **UTC+8** offset (China Standard Time).
Conversion reference:
- `1647705600` = `2022-03-20 00:00:00` (midnight, local time)
- `1647792000` = `2022-03-21 00:00:00` (midnight, local time)
- `1647878400` = `2022-03-22 00:00:00` (midnight, local time)

The `datetime` column in `record.csv` confirms this mapping.

### 2.2 Units

| Data type        | Timestamp unit     |
|------------------|--------------------|
| `record.csv`     | seconds            |
| All logs         | seconds            |
| All metrics      | seconds            |
| `trace_span.csv` | **milliseconds**   |

Trace timestamps must be divided by 1000 to align with other data sources.

### 2.3 Date Folder Boundaries

Metric files follow strict calendar-day boundaries:
- `2022_03_20/metric/*`: `1647705600` (00:00) to `1647791940` (23:59)
- `2022_03_21/metric/*`: `1647792000` (00:00) to `1647878340` (23:59)

Log files follow approximate 24-hour windows shifted from calendar days:
- `2022_03_20/log/*`: ~08:00 Mar 20 to ~08:00 Mar 21
- `2022_03_21/log/*`: ~08:00 Mar 21 to ~08:00 Mar 22 (partial)

Trace files:
- `2022_03_20/trace/*`: `1647705600000` (00:00:00.000) to `1647791999935` (23:59:59.935) — **full day**
- `2022_03_21/trace/*`: ~`1647792000000` (00:00) to `1647820797749` (~08:00) — **partial day**

### 2.4 Trace Coverage Gap (CRITICAL)

Traces for `2022_03_21` only cover the first ~8 hours of the day in **both** cloudbeds
(trace_span tails at `1647820797598` in cloudbed-2 and `1647820797749` in cloudbed-1).
However, `query.csv` contains March 21 incidents up to **15:30** (cloudbed-2) and **12:30**
(cloudbed-1). Incidents occurring after ~08:00 on March 21 will have **no trace data**.

Preprocessing must detect this boundary and either:
1. Skip trace-dependent tasks for these late March 21 incidents, or
2. Use only metrics + logs for those incidents during graph construction.

### 2.5 Incident Time Windows

Each query defines a 30-minute observation window. The ground-truth incident `timestamp` in
`record.csv` is the exact point of failure within that window (verified: all record
timestamps fall within their corresponding query windows).

**Recommended telemetry extraction window:** For each incident, extract telemetry from
`[window_start - 30min, window_end]` to capture both pre-failure baseline and failure-period
signals. For a 30-minute query window (e.g., 09:00–09:30), extract approximately
08:30–09:30 (60 minutes total).

---

## 3. Relationships Between Data Sources

### 3.1 query.csv ↔ record.csv

`record.csv` is the ground-truth label store. Queries in `query.csv` are views over these
records. Mapping works by:
1. Parse the date and time window from `instruction`
2. Convert to Unix epoch range
3. Find all `record.csv` rows with `timestamp` inside that range
4. Match the failure count (1 or 2) from the instruction

Many queries map to the same incident but ask different sub-questions. Deduplicate by the
tuple `(cloudbed, date, window_start)`. Each unique incident appears in **1–4 query
variants** depending on how many task types sample it.

### 3.2 record.csv ↔ Telemetry

The `component` field in `record.csv` maps to `cmdb_id` in telemetry, but with naming
variations:

| record.component       | log cmdb_id       | metric_container cmdb_id     | metric_runtime cmdb_id    | metric_service.service          |
|------------------------|-------------------|------------------------------|---------------------------|----------------------------------|
| `shippingservice-1`    | `shippingservice-1`| `node-X.shippingservice-1`  | n/a                       | `shippingservice` / `shippingservice-grpc` |
| `node-1`               | n/a (node not in logs) | n/a (node not in container) | n/a                       | n/a                              |
| `recommendationservice`| `recommendationservice` + `recommendationservice-X` | `node-X.recommendationservice-Y` | `recommendationservice.ts:8080` | `recommendationservice-grpc` |

**Mapping strategy**: Build a component alias table that normalizes all `cmdb_id` variants
to the canonical name used in `record.csv`. For container metrics, strip the `node-X.`
prefix. For runtime metrics, strip the `.ts:port` suffix. For service metrics, strip the
`-grpc` suffix.

### 3.3 Traces → Service Dependency Graph

Within each `trace_id`, spans are linked by `parent_span` forming a tree/DAG. The service
invocation topology is encoded in:
- `operation_name` (e.g., `grpc.hipstershop.CheckoutService/PlaceOrder`)
- `cmdb_id` (which service/pod executed the span)
- `parent_span` (who called whom)

Aggregating across many traces for an incident window reveals the **service dependency
graph** and the **abnormal subgraph** around the root cause component.

---

## 4. Graph Construction Strategy

### 4.1 One Graph Per Incident

**Recommendation**: Build **one graph per unique incident** (not per folder, not per query).

Rationale:
- Each query defines a specific 30-minute window with 1–2 failures
- Telemetry outside that window is irrelevant to the incident
- A per-folder graph would mix unrelated failures and be too large to process
- Per-incident graphs enable focused root cause localization

**Deduplication**: Queries sharing the same `(cloudbed, date, window_start, window_end)`
describe the same incident. Build the subgraph once and apply different task-specific labels.

### 4.2 Graph Construction Pipeline

For each unique incident:

```
1. Parse query → extract date, [t_start, t_end], failure_count
2. Determine which date folder(s) to read (handle cross-midnight windows)
3. Extract trace spans: trace_id groups where any span timestamp ∈ [t_start - 30min, t_end]
4. Build span trees: for each trace_id, construct DAG from parent_span references
5. Enrich nodes: join cmdb_id with metrics + logs in the same time window
6. Extract subgraph: nodes within k-hops of anomalous spans (or keep full trace DAG)
7. Label: mark root cause node(s) from record.csv ground truth
```

### 4.3 Node Features

Each node in the graph represents a (service, operation) pair. Node features should include:
- **Traces**: call count, avg duration, error rate (status_code ≠ 0), operation type
- **Metrics**: container KPIs (CPU, memory, network, I/O), node KPIs, runtime KPIs
- **Logs**: error/warning log count, log template anomaly scores
- **Topological**: in-degree, out-degree, depth from root, betweenness centrality

### 4.4 Edge Features

Edges represent `(caller → callee)` relationships derived from `parent_span` links.
Features:
- Call count, avg/max latency, error ratio
- Aggregated from all spans with the same `(parent_service, child_service,
  parent_operation, child_operation)` quadruple

---

## 5. Potential Issues and Mitigations

### 5.1 Memory Constraints

| Issue | Mitigation |
|-------|-----------|
| Single files up to 3.8 GB | Use chunked/streaming reads (pandas `chunksize`, Dask, or `csv.reader` with line iteration) |
| Full trace span file ~1.3 GB, 9M+ rows | Filter by timestamp range before loading; use `grep` or `rg` for pre-filtering by date |
| Multiple files loaded simultaneously | Process one incident at a time; release memory between incidents |

### 5.2 Timestamp Inconsistency

| Issue | Mitigation |
|-------|-----------|
| Trace timestamps are ms, others are seconds | Normalize all to seconds; `trace.timestamp // 1000` |
| Date folders may not align with incident windows | Read from both adjacent date folders when near midnight |
| March 21 traces are truncated at ~08:00 | Detect missing traces; fall back to metrics+logs only |

### 5.3 Component Name Inconsistency

| Issue | Mitigation |
|-------|-----------|
| `cmdb_id` uses different formats across telemetry files | Build a canonicalization function that strips prefixes/suffixes |
| `record.component` is at pod/service/node granularity | Build an alias mapping table from telemetry observations |
| `metric_service.service` uses `-grpc` suffix | Strip `-grpc` for matching |

### 5.4 Task Deduplication

Many queries describe the same incident with different task types. For graph construction:
- Group queries by `(cloudbed, date, window_start)`
- Build one subgraph per unique incident
- Apply different labels depending on which task type is being evaluated
- **Important**: Do NOT train on the same incident's duplicates; use one fold per unique
  incident for train/test splits to avoid data leakage.

### 5.5 Multi-Failure Incidents

Some windows contain 2 failures. The ground truth lists both components. When building the
graph:
- Both root cause components appear in the same window
- Both must be identified by the model (order may matter based on `N-th` in scoring)
- The subgraph may show two independent failure cascades or interacting faults

### 5.6 CSV Parsing Pitfalls

| Pitfall | Detail |
|---------|--------|
| `query.csv` multi-line fields | `scoring_points` contains `\n` within quoted cells; use `csv.QUOTE_ALL` mode |
| Log `value` embedded quotes | Some log values contain `""` (escaped quotes) within quoted fields |
| Large numeric counts | Some metric values exceed 32-bit integer range; use float64 |
| Missing values | Metric time series may have gaps (no interpolation assumed necessary initially) |

---

## 6. Preprocessing Checklist

1. **Canonicalize component names**: Build a mapping from all `cmdb_id` variants across
   telemetry files to `record.component` names.
2. **Parse query time windows**: Extract `(date, t_start, t_end, failure_count)` from each
   `instruction` field using regex or NLP.
3. **Deduplicate incidents**: Group queries by `(cloudbed, date, window_start)`. Assign a
   unique `incident_id` to each group.
4. **Normalize timestamps**: Convert all timestamps to Unix seconds. Divide trace
   timestamps by 1000.
5. **Check trace availability**: For each incident, verify whether trace data exists in the
   relevant date folder. Flag March 21 incidents after ~08:00 as trace-missing.
6. **Define train/val/test splits**: Split on unique incidents (not queries) to prevent
   data leakage from task variants of the same incident appearing in different splits.
7. **Extract per-incident telemetry windows**: For each incident, stream-filter telemetry
   files by timestamp range `[t_start - 30min, t_end]` and build the subgraph.
8. **Validate ground truth alignment**: Verify that every `record.csv` incident maps to at
   least one query, and that the component/reason/time in `scoring_points` matches the
   corresponding `record.csv` row.

---

## 7. Summary

| Property | Value |
|----------|-------|
| Cloudbeds | 2 (cloudbed-1, cloudbed-2) — independent systems |
| Dates | March 20–21, 2022 |
| Total incidents | 150 (71 + 79) |
| Total queries | 148 (70 + 78) |
| Unique incidents | ~80–90 (after deduplication) |
| Telemetry modalities | Logs (proxy + service), Metrics (5 types), Traces (span DAGs) |
| Total telemetry | ~37 GB across 32 CSV files |
| Graph type | Per-incident DAG from trace spans, enriched with metrics + logs |
| Timestamp unit | Seconds (logs, metrics), Milliseconds (traces) |
| Key risk | Missing traces for March 21 after ~08:00 |

The recommended approach is to build **one directed acyclic graph per unique incident**,
where nodes are `(component, operation)` pairs enriched with metric/log features, edges are
RPC calls from `parent_span` relationships, and the root cause node(s) are labeled from
`record.csv` ground truth.
