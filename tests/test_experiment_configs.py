from src.experiments.configs import EXPERIMENT_CONFIGS, ExperimentConfig


class TestExperimentConfigs:
    def test_five_configs_exist(self):
        assert len(EXPERIMENT_CONFIGS) == 5

    def test_unique_names(self):
        names = [c.name for c in EXPERIMENT_CONFIGS]
        assert len(names) == len(set(names))

    def test_positive_token_budgets(self):
        for cfg in EXPERIMENT_CONFIGS:
            assert cfg.token_budget > 0

    def test_exp1_raw_config(self):
        cfg = EXPERIMENT_CONFIGS[0]
        assert cfg.use_graph is False
        assert cfg.use_ranking is False
        assert cfg.top_k_for_context == 0

    def test_exp2_graph_config(self):
        cfg = EXPERIMENT_CONFIGS[1]
        assert cfg.use_graph is True
        assert cfg.use_ranking is False

    def test_exp3_ranked_config(self):
        cfg = EXPERIMENT_CONFIGS[4]
        assert cfg.use_graph is True
        assert cfg.use_ranking is True
        assert cfg.top_k_for_context == 5
        assert cfg.token_budget == 4000

    def test_exp4_graph_no_rank_4k_config(self):
        cfg = EXPERIMENT_CONFIGS[2]
        assert cfg.name == "exp4_graph_no_rank_4k"
        assert cfg.use_graph is True
        assert cfg.use_ranking is False
        assert cfg.token_budget == 4000

    def test_exp5_ranked_no_shap_config(self):
        cfg = EXPERIMENT_CONFIGS[3]
        assert cfg.name == "exp5_ranked_no_shap"
        assert cfg.use_graph is True
        assert cfg.use_ranking is True
        assert cfg.token_budget == 4000
        assert cfg.use_shap is False

    def test_construct_custom(self):
        cfg = ExperimentConfig(
            name="custom", use_graph=True, use_ranking=True,
            token_budget=2000, top_k_for_context=3,
        )
        assert cfg.name == "custom"
        assert cfg.top_k_for_context == 3
