import pytest

from src.utils.matching import any_component_match, component_matches, service_of


@pytest.mark.parametrize("pred,gt,expected", [
    ("cartservice-1", "cartservice-1", True),
    ("CartService-1", "cartservice-1", True),
    ("cartservice-0", "cartservice-1", False),      # pod label is exact
    ("cartservice-0", "cartservice", True),         # service label matches pods
    ("cartservice2-0", "cartservice", True),        # replica deployment
    ("frontend-2", "cartservice", False),
    ("cartservice", "cartservice-1", False),        # predicting service != pod
    ("node-6", "node-6", True),
    ("node-6", "node-4", False),
    ("cartservice-0", "node-6", False),
    ("", "cartservice", False),
    ("cartservice-0", "", False),
])
def test_component_matches(pred, gt, expected):
    assert component_matches(pred, gt) is expected


def test_any_component_match():
    assert any_component_match("adservice-1", ["node-2", "adservice"])
    assert not any_component_match("adservice-1", [])


def test_service_of():
    assert service_of("recommendationservice2-0") == "recommendationservice"
    assert service_of("node-3") == "node-3"
