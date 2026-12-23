from src.data.canonicalizer import ComponentCanonicalizer


class TestCanonicalizer:
    def setup_method(self):
        self.c = ComponentCanonicalizer()

    def test_node_passthrough(self):
        assert self.c.canonicalize("node-1") == "node-1"

    def test_strip_node_prefix(self):
        assert self.c.canonicalize("node-1.shippingservice-1") == "shippingservice-1"

    def test_strip_port_suffix(self):
        assert self.c.canonicalize("adservice.ts:8088") == "adservice"

    def test_strip_grpc_suffix(self):
        assert self.c.canonicalize("adservice-grpc") == "adservice"

    def test_multiple_transforms(self):
        result = self.c.canonicalize("node-5.adservice.ts:8088")
        assert result == "adservice"

    def test_unknown_kept_as_is(self):
        assert self.c.canonicalize("some_unknown_component") == "some_unknown_component"

    def test_caching(self):
        first = self.c.canonicalize("node-1.adservice-0")
        second = self.c.canonicalize("node-1.adservice-0")
        assert first == second
        assert len(self.c._mapping) > 0


class TestLevelInference:
    def setup_method(self):
        self.c = ComponentCanonicalizer()

    def test_node_level(self):
        assert self.c.get_level("node-1") == "node"

    def test_pod_level(self):
        assert self.c.get_level("shippingservice-1") == "pod"

    def test_service_level(self):
        assert self.c.get_level("adservice") == "service"

    def test_caching_level(self):
        self.c.get_level("node-1")
        self.c.get_level("node-1")
        assert "node-1" in self.c._level_cache


class TestRegisterKnown:
    def setup_method(self):
        self.c = ComponentCanonicalizer()

    def test_register_and_retrieve(self):
        self.c.register_known("node-6.adservice2-0", "adservice2-0", level="pod")
        assert self.c.canonicalize("node-6.adservice2-0") == "adservice2-0"
        assert self.c.get_level("adservice2-0") == "pod"
