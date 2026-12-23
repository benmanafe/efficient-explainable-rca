import pytest
from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.evidence_graph import EvidenceNode
from src.graph.metric_attacher import MetricAttacher


def _make_attacher() -> MetricAttacher:
    return MetricAttacher(ComponentCanonicalizer())


def _node(nid: str) -> EvidenceNode:
    return EvidenceNode(node_id=nid)


class TestMetricAttacher:
    def test_single_kpi_aggregation(self):
        node = _node("svc-a")
        nodes = {"svc-a": node}
        rows = [
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "100", "value": "1.0"},
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "200", "value": "2.0"},
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "300", "value": "3.0"},
        ]
        attacher = _make_attacher()
        attacher._attach_standard(nodes, rows)
        assert "cpu_mean" in node.metric_features
        assert node.metric_features["cpu_mean"] == 2.0
        assert node.metric_features["cpu_std"] == pytest.approx(0.8165, rel=0.01)

    def test_multiple_kpis_per_node(self):
        svc_a = _node("svc-a")
        nodes = {"svc-a": svc_a}
        rows = [
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "100", "value": "1.0"},
            {"cmdb_id": "svc-a", "kpi_name": "mem", "timestamp": "100", "value": "512.0"},
            {"cmdb_id": "svc-a", "kpi_name": "mem", "timestamp": "200", "value": "1024.0"},
        ]
        attacher = _make_attacher()
        attacher._attach_standard(nodes, rows)
        assert "cpu_mean" in svc_a.metric_features
        assert "mem_mean" in svc_a.metric_features
        assert svc_a.metric_features["cpu_mean"] == 1.0
        assert svc_a.metric_features["mem_mean"] == 768.0

    def test_no_matching_metrics_gives_empty(self):
        node = _node("svc-a")
        nodes = {"svc-a": node}
        rows = [
            {"cmdb_id": "svc-other", "kpi_name": "cpu", "timestamp": "100", "value": "1.0"},
        ]
        attacher = _make_attacher()
        attacher._attach_standard(nodes, rows)
        assert len(node.metric_features) == 0

    def test_service_metrics_handled(self):
        node = _node("adservice")
        nodes = {"adservice": node}
        rows = [
            {"service": "adservice-grpc", "timestamp": "100", "rr": "99.5",
             "sr": "100.0", "mrt": "2.5", "count": "60"},
            {"service": "adservice-grpc", "timestamp": "200", "rr": "98.0",
             "sr": "99.0", "mrt": "3.0", "count": "60"},
        ]
        attacher = _make_attacher()
        attacher._attach_service_metrics(nodes, rows)
        assert "service_rr_mean" in node.metric_features
        assert node.metric_features["service_rr_mean"] == 98.75
        assert "service_mrt_mean" in node.metric_features

    def test_canonicalized_cmdb_id_matched(self):
        node = _node("adservice-0")
        nodes = {"adservice-0": node}
        rows = [
            {"cmdb_id": "node-1.adservice-0", "kpi_name": "cpu",
             "timestamp": "100", "value": "0.5"},
        ]
        attacher = _make_attacher()
        attacher._attach_standard(nodes, rows)
        assert "cpu_mean" in node.metric_features
        assert node.metric_features["cpu_mean"] == 0.5

    def test_trend_computation(self):
        series = [(100, 1.0), (200, 2.0), (300, 3.0)]
        from src.graph.metric_attacher import MetricAttacher as MA
        trend = MA._compute_trend(series)
        assert trend == pytest.approx(0.01, rel=0.5)

    def test_trend_single_point(self):
        series = [(100, 1.0)]
        from src.graph.metric_attacher import MetricAttacher as MA
        trend = MA._compute_trend(series)
        assert trend == 0.0

    def test_empty_series_aggregation(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        result = MA._aggregate([])
        assert result == {}


class TestAdvancedTemporalFeatures:
    def test_changepoint_detected(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0]
        cp = MA._compute_changepoint(values)
        assert cp > 0.3

    def test_changepoint_constant_series(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [5.0, 5.0, 5.0, 5.0]
        cp = MA._compute_changepoint(values)
        assert cp == 0.0

    def test_changepoint_too_short(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 2.0]
        cp = MA._compute_changepoint(values)
        assert cp == 0.0

    def test_spectral_entropy_nonzero(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 0.1, 0.8, 0.2, 0.9, 0.05, 0.85, 0.15]
        se = MA._compute_spectral_entropy(values)
        assert 0.0 < se <= 1.0

    def test_spectral_entropy_constant(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [3.0, 3.0, 3.0]
        se = MA._compute_spectral_entropy(values)
        assert se == 0.0

    def test_spectral_entropy_too_short(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 2.0]
        se = MA._compute_spectral_entropy(values)
        assert se == 0.0

    def test_autocorr_lag1_positive(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 1.1, 1.2, 1.3, 1.4]
        ac = MA._compute_autocorr_lag1(values)
        assert ac > 0.8

    def test_autocorr_lag1_negative(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 5.0, 1.0, 5.0, 1.0]
        ac = MA._compute_autocorr_lag1(values)
        assert ac < -0.3

    def test_autocorr_lag1_too_short(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 2.0]
        ac = MA._compute_autocorr_lag1(values)
        assert ac == 0.0

    def test_peak_to_mean_ratio(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [1.0, 2.0, 10.0, 1.0]
        pm = MA._compute_peak_to_mean_ratio(values)
        assert pm == pytest.approx(10.0 / 3.5, rel=0.01)

    def test_peak_to_mean_constant(self):
        from src.graph.metric_attacher import MetricAttacher as MA
        values = [5.0, 5.0, 5.0]
        pm = MA._compute_peak_to_mean_ratio(values)
        assert pm == 1.0

    def test_aggregation_includes_new_features(self):
        node = _node("svc-a")
        nodes = {"svc-a": node}
        rows = [
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "100", "value": "1.0"},
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "200", "value": "5.0"},
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "300", "value": "2.0"},
            {"cmdb_id": "svc-a", "kpi_name": "cpu", "timestamp": "400", "value": "8.0"},
        ]
        attacher = _make_attacher()
        attacher._attach_standard(nodes, rows)
        assert "cpu_changepoint" in node.metric_features
        assert "cpu_spectral_entropy" in node.metric_features
        assert "cpu_autocorr_lag1" in node.metric_features
        assert "cpu_peak_to_mean" in node.metric_features
