from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.trace_graph import TraceGraphBuilder


def _make_builder() -> TraceGraphBuilder:
    return TraceGraphBuilder(ComponentCanonicalizer())


class TestTraceGraphBuilder:
    def test_three_span_chain(self):
        spans = [
            {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
             "parent_span": "", "duration": "100", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
             "parent_span": "s1", "duration": "50", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s3", "cmdb_id": "svc-c",
             "parent_span": "s2", "duration": "25", "status_code": "0"},
        ]
        builder = _make_builder()
        edges, components = builder.build(spans)
        assert len(edges) == 2
        assert edges[0].source == "svc-a"
        assert edges[0].target == "svc-b"
        assert edges[1].source == "svc-b"
        assert edges[1].target == "svc-c"
        assert "svc-a" in components
        assert "svc-b" in components
        assert "svc-c" in components

    def test_no_parent_creates_no_edge(self):
        spans = [
            {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
             "parent_span": "", "duration": "0", "status_code": "0"},
        ]
        builder = _make_builder()
        edges, components = builder.build(spans)
        assert len(edges) == 0

    def test_aggregates_multiple_spans_between_same_pair(self):
        spans = [
            {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
             "parent_span": "", "duration": "0", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
             "parent_span": "s1", "duration": "100", "status_code": "0"},
            {"trace_id": "t2", "span_id": "s3", "cmdb_id": "svc-a",
             "parent_span": "", "duration": "0", "status_code": "0"},
            {"trace_id": "t2", "span_id": "s4", "cmdb_id": "svc-b",
             "parent_span": "s3", "duration": "200", "status_code": "1"},
        ]
        builder = _make_builder()
        edges, _ = builder.build(spans)
        assert len(edges) == 1
        assert edges[0].call_count == 2
        assert edges[0].avg_duration_us == 150.0
        assert edges[0].error_count == 1
        assert edges[0].error_rate == 0.5

    def test_canonicalizes_cmdb_ids(self):
        spans = [
            {"trace_id": "t1", "span_id": "s1", "cmdb_id": "node-1.shippingservice-1",
             "parent_span": "", "duration": "0", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s2", "cmdb_id": "adservice-0",
             "parent_span": "s1", "duration": "10", "status_code": "0"},
        ]
        builder = _make_builder()
        edges, components = builder.build(spans)
        assert len(edges) == 1
        assert edges[0].source == "shippingservice-1"
        assert edges[0].target == "adservice-0"
        assert "shippingservice-1" in components
        assert "adservice-0" in components

    def test_error_rate_computation(self):
        spans = [
            {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
             "parent_span": "", "duration": "0", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
             "parent_span": "s1", "duration": "100", "status_code": "0"},
            {"trace_id": "t1", "span_id": "s3", "cmdb_id": "svc-b",
             "parent_span": "s1", "duration": "200", "status_code": "1"},
        ]
        builder = _make_builder()
        edges, _ = builder.build(spans)
        assert len(edges) == 1
        assert edges[0].call_count == 2
        assert edges[0].error_count == 1
        assert edges[0].error_rate == 0.5
